"""Facility forecasts and sampled ray searches."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np
import cupy as cp
from scipy.special import erf
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import detector as scan
em3d = scan.em3d
geo = scan.geo
rega = scan.rega

R_EARTH = 6371.0
R_DET = 6368.0
R_ATM = 6386.0
MT = 1.0e12
NA_PER_G = 6.02214076e23
SEC_PER_YR = 365.25 * 86400.0
dOMEGA = 2.0 * np.pi / 120.0
E_EDGE = np.geomspace(0.3, 100.0, 31)
E_AN = np.sqrt(E_EDGE[:-1] * E_EDGE[1:])
CZ_EDGE = np.linspace(-1.0, 0.0, 11)
C_3SIG = {1: 9.0, 2: 11.829158081900811, 3: 14.156413609126687, 5: 18.205314008384107}
COL_AB = [(0, 1, 0), (1, 1, 1), (2, 0, 0), (3, 0, 1)]


def xcc_linear(E, is_anti):
    return (0.034 + 0.34 * E) * 1e-38 if is_anti else (0.068 + 0.67 * E) * 1e-38


def migE_exact(sig_spec, E_sub_centers, E_th):
    """Exact probability-conserving Gaussian energy migration from fine sub-bins E_sub_centers
    to the 30 reconstructed log-energy bins truncated sharply below at E_th.
    sig_spec: float (constant frac) or tuple (sig_low, sig_high) for sub-GeV vs multi-GeV (ESSnuSB)."""
    n_true = len(E_sub_centers)
    M = np.zeros((30, n_true), dtype=np.float64)
    s2 = math.sqrt(2.0)
    for j, mu in enumerate(E_sub_centers):
        if isinstance(sig_spec, tuple):
            # ESSnuSB: 30% below 1 GeV, 10% above 1 GeV (smooth or step at 1 GeV)
            sig_frac = sig_spec[0] if mu < 1.0 else sig_spec[1]
        else:
            sig_frac = float(sig_spec)
        if sig_frac <= 0.0:
            # Delta-function migration into exact bin containing mu, if mu >= E_th
            if mu >= E_th:
                ib = int(np.searchsorted(E_EDGE, mu, side="right")) - 1
                ib = max(0, min(29, ib))
                M[ib, j] = 1.0
            continue
        sig = sig_frac * mu
        for i in range(30):
            lo = max(float(E_EDGE[i]), float(E_th))
            hi = float(E_EDGE[i + 1])
            if hi <= lo:
                continue
            M[i, j] = 0.5 * (erf((hi - mu) / (s2 * sig)) - erf((lo - mu) / (s2 * sig)))
        # Upper overflow (>100 GeV) into top bin
        M[29, j] += 0.5 * (1.0 - erf((float(E_EDGE[-1]) - mu) / (s2 * sig)))
    return M


def migZ_uniform(sigt_deg, seed=20260904, n=300000):
    """Isotropic 2D Gaussian PSF applied to true cos(theta_z) drawn uniformly across each 0.1 zenith bin.
    Zero <0.02 rad bug: any sigt_deg > 0 is genuinely smeared."""
    if sigt_deg <= 0.0:
        return np.eye(10, dtype=np.float64)
    s = math.radians(float(sigt_deg))
    rng = np.random.default_rng(seed)
    psi = s * np.sqrt(-2.0 * np.log(1.0 - rng.random(n)))
    eta = 2.0 * np.pi * rng.random(n)
    M = np.zeros((10, 10), dtype=np.float64)
    for it in range(10):
        # Bin it=0 is [-0.1, 0.0] (horizontal) ... it=9 is [-1.0, -0.9] (vertical core)
        # Verify indexing against scan.CZ_AN:
        lo = -0.1 * (it + 1)
        hi = -0.1 * it
        ct = lo + (hi - lo) * rng.random(n)
        st = np.sqrt(np.maximum(1.0 - ct * ct, 0.0))
        cr = ct * np.cos(psi) + st * np.sin(psi) * np.cos(eta)
        # Reconstructed bins: 0 is [-0.1, 0.0] ... 9 is [-1.0, -0.9] (events with cr > 0 are downgoing & discarded)
        hist, _ = np.histogram(cr, bins=CZ_EDGE)
        M[:, it] = hist[::-1] / float(n)
    return M


def interp_flux_180(flux_tab, E_sub):
    """Log-log interpolate site flux (10, 12, 30, 4) onto fine sub-energies E_sub (N_E,)."""
    E_sub = np.asarray(E_sub,dtype=float)
    if E_sub.ndim!=1 or not E_sub.size or (E_sub<0.3).any() or (E_sub>100.).any():
        raise ValueError("Energy outside the 0.3 to 100 GeV interpolation range")
    if (flux_tab.shape != (10, 12, 30, 4) or not np.isfinite(flux_tab).all()
            or np.any(flux_tab <= 0) or not np.isfinite(E_sub).all() or np.any(E_sub <= 0)
            or not np.allclose(flux_tab, flux_tab[:, :1], rtol=1e-12, atol=0.)):
        raise ValueError("Interpolation requires positive finite energies and a positive azimuth-independent flux table")
    E_orig = np.logspace(np.log10(0.3), np.log10(100.0), 30)
    logEo = np.log(E_orig)
    logEs = np.log(E_sub)
    out = np.zeros((10, len(E_sub), 4), dtype=np.float64)
    for iz in range(10):
        for col in range(4):
            y = np.log(flux_tab[iz, 0, :, col])
            out[iz, :, col] = np.exp(np.interp(logEs, logEo, y))
    return out


def profile_poisson_lr(r0_list, dr_list, zero_idx, f_true, *, diagnostics=None):
    """Exact damped Newton-Raphson profiled Poisson LR chi2/yr (Baker & Cousins 1984)."""
    n_t = len(f_true)
    free_idx = [k for k in range(n_t) if k not in zero_idx]
    f = np.zeros(n_t, dtype=np.float64)
    for k in free_idx:
        f[k] = f_true[k]

    blocks = []
    for r0, dr in zip(r0_list, dr_list, strict=True):
        data = r0 + np.tensordot(f_true, dr, axes=(0, 0))
        if not np.isfinite(data).all() or np.any(data < 0):
            raise ValueError("Invalid Asimov counts")
        blocks.append((r0, dr, data, data > 0))

    def val_grad_hess(fv):
        chi2 = 0.0
        g = np.zeros(len(free_idx))
        H = np.zeros((len(free_idx), len(free_idx)))
        min_rate = np.inf
        for r0, dr, data, pos in blocks:
            mu = r0 + np.tensordot(fv, dr, axes=(0, 0))
            if not np.isfinite(mu).all() or np.any(mu < 0) or np.any(mu[pos] == 0):
                return np.inf, g, H, np.nan
            Dm, mum = data[pos], mu[pos]
            min_rate = min(min_rate, float(mum.min(initial=np.inf)))
            delta = (mum - Dm) / Dm
            near = np.abs(delta) < 0.5
            dev = mum - Dm
            dev[near] = Dm[near] * (delta[near] - np.log1p(delta[near]))
            dev[~near] += Dm[~near] * (np.log(Dm[~near]) - np.log(mum[~near]))
            chi2 += 2.0 * float(dev.sum() + mu[~pos].sum())
            if free_idx:
                deriv = dr[free_idx]
                cols = deriv[:, pos]
                g += cols @ (2 * (1 - Dm / mum)) + 2 * deriv[:, ~pos].sum(axis=1)
                H += (cols * (2 * (Dm / mum) / mum)) @ cols.T
        return chi2, g, H, min_rate

    c2, g, H, min_mu = val_grad_hess(f)
    if not np.isfinite(c2):
        raise ValueError("Infeasible initial Poisson model")
    for _ in range(30):
        if np.linalg.norm(g) < 1e-13:
            break
        try:
            step = -np.linalg.solve(H + 1e-18 * np.eye(len(free_idx)), g)
        except np.linalg.LinAlgError:
            step = -np.linalg.pinv(H) @ g
        alpha = 1.0
        while alpha > 1e-6:
            f_try = f.copy()
            for idx_i, k in enumerate(free_idx):
                f_try[k] += alpha * step[idx_i]
            c2_try, g_try, H_try, min_try = val_grad_hess(f_try)
            if c2_try <= c2 + 1e-15:
                f, c2, g, H, min_mu = f_try, c2_try, g_try, H_try, min_try
                break
            alpha *= 0.5
        if np.linalg.norm(alpha * step) < 1e-12:
            break
    grad_norm = float(np.linalg.norm(g))
    converged = grad_norm < 1e-11
    if diagnostics is not None:
        diagnostics.update(min_mu_positive_data=min_mu if np.isfinite(min_mu) else None,
                           invalid_bins=0, gradient_norm=grad_norm, converged=converged)
    if not converged:
        raise RuntimeError(f"Poisson solver did not converge, gradient norm {grad_norm:g}")
    return max(c2, 0.0)


def compute_global_ray_extrema():
    """Sampled chord extrema of dtau/tau_earth and dPhi_osc across 3D SEMUCB-WM1 & S40RTS."""
    print("========== PART 1: SAMPLED ABSORPTION & PHASE EXTREMA ==========", flush=True)
    tm = np.load(ROOT / "outputs/earth_model_3d_templates.npz")
    prem = np.loadtxt(ROOT / "OscProb/PremTables/prem_425layers.txt")
    r_edges, rho_l, ye_l = prem[:, 0], prem[:, 1], prem[:, 2]

    def eval_ray(interp, clat, clon, az, b, lon_360=False, n_pts=4000):
        if b < 0.0 or b > R_DET - 5.0:
            return 0.0, 0.0, 0.0
        la_r, lo_r, az_r = math.radians(clat), math.radians(clon), math.radians(az)
        u = np.array([math.cos(la_r)*math.cos(lo_r), math.cos(la_r)*math.sin(lo_r), math.sin(la_r)])
        N_v = np.array([-math.sin(la_r)*math.cos(lo_r), -math.sin(la_r)*math.sin(lo_r), math.cos(la_r)])
        E_v = np.array([-math.sin(lo_r), math.cos(lo_r), 0.0])
        d_v = N_v * math.cos(az_r) + E_v * math.sin(az_r)
        t0 = -math.sqrt(R_ATM**2 - b**2)
        t1 = +math.sqrt(R_DET**2 - b**2)
        ts = np.linspace(t0, t1, n_pts + 1)
        tmids = 0.5 * (ts[:-1] + ts[1:])
        dl = ts[1] - ts[0]
        pts = b * u[None, :] + tmids[:, None] * d_v[None, :]
        rs = np.linalg.norm(pts, axis=1)
        ds = R_EARTH - rs
        las = np.rad2deg(np.arcsin(np.clip(pts[:, 2] / rs, -1.0, 1.0)))
        los = np.rad2deg(np.arctan2(pts[:, 1], pts[:, 0]))
        if lon_360:
            los = np.mod(los, 360.0)
        df = interp(np.column_stack([ds, las, los]))
        lidx = np.clip(np.searchsorted(r_edges, rs, side="left"), 0, len(r_edges) - 1)
        rhos = np.where(rs > R_EARTH, 0.001, rho_l[lidx])
        yes = np.where(rs > R_EARTH, 0.5, ye_l[lidx])
        dtau_tau = float(np.sum(rhos * df * dl) / np.sum(rhos * dl))
        dphi = float(3.86793e-4 * np.sum(rhos * yes * df * dl))
        L_anom = float(np.sum(np.abs(df) > 1e-6) * dl)
        return dtau_tau, dphi, L_anom

    def search_extremum(dep, lat, lon, vol, sign, lat_rng, lon_rng, b_vals, seed_rays=None):
        interp = RegularGridInterpolator((dep, lat, lon), vol, bounds_error=False, fill_value=0.0)
        lon_360 = bool(lon.max() > 180.0)
        best_dtau = (0.0, None)
        best_dphi = (0.0, None)
        # Coarse scan over turning points
        for clat in np.arange(lat_rng[0], lat_rng[1] + 0.1, 4.0):
            for clon in np.arange(lon_rng[0], lon_rng[1] + 0.1, 6.0):
                for az in np.arange(0.0, 180.0, 15.0):
                    for b in b_vals:
                        dt, dp, La = eval_ray(interp, clat, clon, az, b, lon_360=lon_360, n_pts=400)
                        if sign * dt > sign * best_dtau[0]:
                            best_dtau = (dt, (clat, clon, az, b))
                        if sign * dp > sign * best_dphi[0]:
                            best_dphi = (dp, (clat, clon, az, b))
        if seed_rays:
            for sr in seed_rays:
                dt, dp, La = eval_ray(interp, *sr, lon_360=lon_360, n_pts=1000)
                if sign * dt > sign * best_dtau[0]:
                    best_dtau = (dt, sr)
                if sign * dp > sign * best_dphi[0]:
                    best_dphi = (dp, sr)
        # Refine both extrema via Nelder-Mead
        res_out = {}
        for tag, start_p, obj_idx in [("max_dtau_tau", best_dtau[1], 0), ("max_dphi", best_dphi[1], 1)]:
            if start_p is None:
                continue
            def obj(x):
                dt, dp, _ = eval_ray(interp, x[0], x[1], x[2], x[3], lon_360=lon_360, n_pts=2000)
                return -sign * (dt if obj_idx == 0 else dp)
            opt = minimize(obj, np.array(start_p, dtype=float), method="Nelder-Mead",
                           options={"maxiter": 120, "xatol": 0.05, "fatol": 1e-6})
            dt, dp, La = eval_ray(interp, *opt.x, lon_360=lon_360, n_pts=20000)
            res_out[tag] = {"dtau_tau": dt, "dphi_rad": dp, "L_anom_km": La,
                            "turning_lat": float(opt.x[0]), "turning_lon": float(opt.x[1]),
                            "az_deg": float(opt.x[2] % 180.0), "b_km": float(opt.x[3])}
        return res_out

    extrema = {}
    s_dep, s_lat, s_lon = tm["semucb_depth"], tm["semucb_lat"], tm["semucb_lon"]
    r_dep, r_lat, r_lon = tm["s40rts_depth"], tm["s40rts_lat"], tm["s40rts_lon"]
    extrema["semucb_tuzo"] = search_extremum(
        s_dep, s_lat, s_lon, tm["semucb_templates"][0], +1.0, (-45, 25), (-20, 60), [3481.5, 3550.0, 3700.0],
        seed_rays=[(-26.551, 32.998, 122.903, 3481.2)])
    extrema["semucb_jason"] = search_extremum(
        s_dep, s_lat, s_lon, tm["semucb_templates"][1], +1.0, (-40, 20), (-180, -120), [3481.5, 3550.0, 3700.0],
        seed_rays=[(0.933, -172.521, 101.076, 3481.1)])
    extrema["semucb_unif_tuzo"] = search_extremum(
        s_dep, s_lat, s_lon, tm["semucb_llsvp_unif"][0], +1.0, (-45, 25), (-20, 60), [3481.5, 3600.0])
    extrema["s40rts_tuzo"] = search_extremum(
        r_dep, r_lat, r_lon, tm["s40rts_templates"][0], +1.0, (-45, 25), (-20, 60), [3481.5, 3550.0, 3700.0])
    extrema["s40rts_jason"] = search_extremum(
        r_dep, r_lat, r_lon, tm["s40rts_templates"][1], +1.0, (-40, 20), (-180, -120), [3481.5, 3550.0, 3700.0])
    extrema["semucb_hawaii"] = search_extremum(
        s_dep, s_lat, s_lon, tm["semucb_templates"][2], -1.0, (11, 27), (-163, -147), [4000.0, 5000.0, 5800.0, 6020.0])
    extrema["semucb_iceland"] = search_extremum(
        s_dep, s_lat, s_lon, tm["semucb_templates"][3], -1.0, (57, 73), (-27, -11), [4000.0, 5000.0, 5800.0, 6020.0])
    extrema["semucb_afar"] = search_extremum(
        s_dep, s_lat, s_lon, tm["semucb_templates"][4], -1.0, (3, 19), (34, 50), [4000.0, 5000.0, 5800.0, 6020.0],
        seed_rays=[(11.750, 39.448, 19.479, 6017.9)])

    for k, v in extrema.items():
        m1 = v["max_dtau_tau"]; m2 = v["max_dphi"]
        print(f"  {k:18s}: max|dtau/tau|={m1['dtau_tau']:+.5f} (b={m1['b_km']:.0f}km, L={m1['L_anom_km']:.0f}km) | max|dPhi|={m2['dphi_rad']:+.5f} rad (b={m2['b_km']:.0f}km, L={m2['L_anom_km']:.0f}km)", flush=True)
    return extrema


def compute_8facilities():
    print("\n========== PART 2: EXACT 8-FACILITY RECALCULATION (N_sub=6, FIXED s_mid/migZ/migE) ==========", flush=True)
    t0 = time.time()
    # Authoritative 8-facility configurations (identical detector parameters to Table I / Supp Table II)
    EXP_CFG = {
        "ORCA":     dict(lat=42.80,  lon=6.03,    mass=6.98,   eff=0.80, eth=2.0, sigE={"e": 0.275, "mu": 0.30},  sigZ=7.5,  cid=False, flux="KM3NeT-ORCA"),
        "Upgrade":  dict(lat=-89.99, lon=0.0,     mass=2.0,    eff=0.70, eth=1.0, sigE={"e": 0.125, "mu": 0.125}, sigZ=7.5,  cid=False, flux="IceCube-Upgrade"),
        "DeepCore": dict(lat=-89.99, lon=0.0,     mass=10.0,   eff=0.60, eth=5.0, sigE={"e": 0.25,  "mu": 0.25},  sigZ=15.0, cid=False, flux="IceCube-DeepCore"),
        "ESSnuSB":  dict(lat=58.10,  lon=15.10,   mass=0.54,   eff=0.80, eth=1.0, sigE={"e": (0.30, 0.10), "mu": (0.30, 0.10)}, sigZ=10.0, cid=False, flux="ESSnuSB"),
        "INO-ICAL": dict(lat=10.00,  lon=77.30,   mass=0.05,   eff=0.85, eth=1.0, sigE={"e": 0.10,  "mu": 0.10},  sigZ=1.0,  cid=True,  flux="INO-ICAL"),
        "Hyper-K":  dict(lat=36.42,  lon=137.31,  mass=0.187,  eff=0.80, eth=1.0, sigE={"e": 0.30,  "mu": 0.30},  sigZ=20.0, cid=False, flux="Hyper-K(2027)"),
        "DUNE":     dict(lat=44.35,  lon=-103.79, mass=0.04,   eff=0.85, eth=0.5, sigE={"e": 0.13,  "mu": 0.175}, sigZ=7.5,  cid=False, flux="DUNE"),
        "Super-K":  dict(lat=36.42,  lon=137.31,  mass=0.0225, eff=0.80, eth=0.3, sigE={"e": 0.30,  "mu": 0.30},  sigZ=20.0, cid=False, flux="Super-K"),
    }
    exps = list(EXP_CFG.keys())
    lats = [EXP_CFG[e]["lat"] for e in exps]
    lons = [EXP_CFG[e]["lon"] for e in exps]

    tmpl = em3d.build_and_cache(force=False)
    grids = {
        "semucb_weighted": geo.ExactGPUGrid(tmpl["semucb_depth"], tmpl["semucb_lat"], tmpl["semucb_lon"], tmpl["semucb_templates"]),
        "semucb_uniform":  geo.ExactGPUGrid(tmpl["semucb_depth"], tmpl["semucb_lat"], tmpl["semucb_lon"], tmpl["semucb_llsvp_unif"]),
        "s40rts_weighted": geo.ExactGPUGrid(tmpl["s40rts_depth"], tmpl["s40rts_lat"], tmpl["s40rts_lon"], tmpl["s40rts_templates"][:2]),
        "s40rts_uniform":  geo.ExactGPUGrid(tmpl["s40rts_depth"], tmpl["s40rts_lat"], tmpl["s40rts_lon"], tmpl["s40rts_templates"][2:4]),
    }

    # Build 6 sub-energies per true log bin (180 total)
    n_sub = 6
    sub_E = np.zeros((n_sub, 30)); sub_dE = np.zeros((n_sub, 30))
    for i in range(30):
        se = np.geomspace(E_EDGE[i], E_EDGE[i + 1], n_sub + 1)
        sub_E[:, i] = np.sqrt(se[:-1] * se[1:])
        sub_dE[:, i] = se[1:] - se[:-1]
    E_flat = sub_E.T.reshape(-1)   # (180,) grouped by bin
    dE_flat = sub_dE.T.reshape(-1) # (180,)

    # Load all 8 site fluxes interpolated onto 180 sub-energies
    flux_180 = {e: interp_flux_180(scan.load_flux(EXP_CFG[e]["flux"]), E_flat) for e in exps}

    # Precompute exact nonperturbative P0 and dP at 180 sub-energies using FIXED 16-pt CMB-split cache
    prem16 = np.load(ROOT / "outputs/prem_paths_split_16.npz")
    CZ_W16 = prem16["CZ_W"].reshape(10, 16)

    P0_180 = np.zeros((2, 10, 180, 2, 2), dtype=np.float64)
    dP_180 = {
        "semucb_weighted": np.zeros((len(exps), 6, 10, 12, 180, 2, 2, 2), dtype=np.float64),
        "semucb_uniform":  np.zeros((len(exps), 2, 10, 12, 180, 2, 2, 2), dtype=np.float64),
        "s40rts_weighted": np.zeros((len(exps), 2, 10, 12, 180, 2, 2, 2), dtype=np.float64),
        "s40rts_uniform":  np.zeros((len(exps), 2, 10, 12, 180, 2, 2, 2), dtype=np.float64),
    }

    for s in range(n_sub):
        Es = sub_E[s]
        rega.E_AN = Es
        Hvac_r, Hvac_i, tables = rega.build_prem_tables_ncz(prem16, 16)
        idx_e = np.arange(30) * n_sub + s
        for iz in range(10):
            ws = float(CZ_W16[iz].sum())
            for ic in range(16):
                p4 = cp.asnumpy(tables[(iz, ic)]["P0_sub"]).transpose(0, 2, 1).reshape(2, 30, 2, 2)
                P0_180[:, iz, idx_e] += (float(CZ_W16[iz, ic]) / ws) * p4
        for gname, gobj in grids.items():
            dP_s = cp.asnumpy(rega.eval_batch_ncz_gpu(lats, lons, prem16, 16, Hvac_r, Hvac_i, tables, gobj, ie_start=0))
            cp.cuda.Stream.null.synchronize()
            dP_180[gname][:, :, :, :, idx_e] = dP_s
        print(f"  [16-pt] sub-energy slice {s+1}/{n_sub} done ({time.time()-t0:.1f}s)", flush=True)

    # Precompute angular & exact-threshold energy migration matrices for each facility
    mig_cache = {}
    for e in exps:
        cfg = EXP_CFG[e]
        mig_cache[e] = {
            "mZ": migZ_uniform(cfg["sigZ"]),
            "mE_e": migE_exact(cfg["sigE"]["e"], E_flat, cfg["eth"]),
            "mE_mu": migE_exact(cfg["sigE"]["mu"], E_flat, cfg["eth"]),
        }

    def build_facility_rates(e_idx, e_name, dP_site, xcc_fn=xcc_linear):
        """Return list of (r0_sample, dr_sample) arrays in events/yr for facility e_name."""
        cfg = EXP_CFG[e_name]
        mZ = mig_cache[e_name]["mZ"]
        K = (cfg["mass"] * MT) * cfg["eff"] * NA_PER_G * SEC_PER_YR * dOMEGA * dE_flat # (180,)
        Phi = flux_180[e_name] # (10, 180, 4)
        n_t = dP_site.shape[0]
        r0_list, dr_list = [], []
        if cfg["cid"]:
            # INO-ICAL: magnetized mu- (nb=0) and mu+ (nb=1), beta=1
            mE = mig_cache[e_name]["mE_mu"]
            for nb in [0, 1]:
                r0_true = np.zeros((10, 180), dtype=np.float64)
                dr_true = np.zeros((n_t, 10, 12, 180), dtype=np.float64)
                sig = xcc_fn(E_flat, bool(nb))
                for col, alpha, nb_c in COL_AB:
                    if nb_c != nb:
                        continue
                    w = K[None, :] * Phi[:, :, col] * sig[None, :]
                    r0_true += w * P0_180[nb, :, :, alpha, 1]
                    dr_true += w[None, :, None, :] * dP_site[:, :, :, :, nb, alpha, 1]
                r0_sm = (mZ @ r0_true) @ mE.T # (10, 30)
                r0_sm = np.broadcast_to(r0_sm[:, None, :], (10, 12, 30)).copy()
                dr_sm = np.tensordot(np.tensordot(mZ, dr_true, axes=(1, 1)).transpose(1, 0, 2, 3), mE, axes=(3, 1))
                r0_list.append(r0_sm); dr_list.append(dr_sm)
        else:
            for beta, mE_key in [(0, "mE_e"), (1, "mE_mu")]:
                mE = mig_cache[e_name][mE_key]
                r0_true = np.zeros((10, 180), dtype=np.float64)
                dr_true = np.zeros((n_t, 10, 12, 180), dtype=np.float64)
                for col, alpha, nb in COL_AB:
                    sig = xcc_fn(E_flat, bool(nb))
                    w = K[None, :] * Phi[:, :, col] * sig[None, :]
                    r0_true += w * P0_180[nb, :, :, alpha, beta]
                    dr_true += w[None, :, None, :] * dP_site[:, :, :, :, nb, alpha, beta]
                r0_sm = (mZ @ r0_true) @ mE.T
                r0_sm = np.broadcast_to(r0_sm[:, None, :], (10, 12, 30)).copy()
                dr_sm = np.tensordot(np.tensordot(mZ, dr_true, axes=(1, 1)).transpose(1, 0, 2, 3), mE, axes=(3, 1))
                r0_list.append(r0_sm); dr_list.append(dr_sm)
        return r0_list, dr_list

    # Build rates for primary SEMUCB-WM1 (5+1 templates) & all 4 matched 2D models
    rates_5 = {}
    rates_all13 = {}
    rates_2d = {m: {} for m in grids}

    for i, e in enumerate(exps):
        r0, dr = build_facility_rates(i, e, dP_180["semucb_weighted"][i, :5])
        rates_5[e] = (r0, dr)
        r0_13, dr_13 = build_facility_rates(i, e, dP_180["semucb_weighted"][i, 5:6])
        rates_all13[e] = (r0_13, dr_13)
        for m in grids:
            r0m, drm = build_facility_rates(i, e, dP_180[m][i, :2])
            rates_2d[m][e] = (r0m, drm)

    # Evaluate per-facility & joint exact Poisson LR!
    f5_true = np.ones(5); f2_true = np.ones(2); f1_true = np.ones(1)
    per_fac = {}
    s_names = ["tuzo", "jason", "hawaii", "iceland", "afar"]
    for e in exps:
        r0, dr = rates_5[e]
        single = {}
        for k, sn in enumerate(s_names):
            ft = np.zeros(5); ft[k] = 1.0
            dc2 = profile_poisson_lr(r0, dr, [k], ft)
            single[sn] = {"dchi2_yr": dc2, "T3sigma_yr": C_3SIG[1] / dc2 if dc2 > 0 else float("inf")}
        # 13-plume single template
        dc2_13 = profile_poisson_lr(rates_all13[e][0], rates_all13[e][1], [0], f1_true)
        single["all13_plumes"] = {"dchi2_yr": dc2_13, "T3sigma_yr": C_3SIG[1] / dc2_13}

        # Group tests (5D profiled)
        dc2_ll5 = profile_poisson_lr(r0, dr, [0, 1], f5_true)
        dc2_pl3 = profile_poisson_lr(r0, dr, [2, 3, 4], f5_true)
        dc2_a5  = profile_poisson_lr(r0, dr, [0, 1, 2, 3, 4], f5_true)

        # Matched 2D model comparison
        cc_2d = {}
        for m in grids:
            dc2_m = profile_poisson_lr(rates_2d[m][e][0], rates_2d[m][e][1], [0, 1], f2_true)
            cc_2d[m] = {"dchi2_yr": dc2_m, "T3sigma_yr": C_3SIG[2] / dc2_m}

        events_yr = float(sum(np.sum(a) for a in r0))
        per_fac[e] = {
            "events_yr": events_yr,
            "single": single,
            "llsvp_q2": {"dchi2_yr": dc2_ll5, "T3sigma_yr": C_3SIG[2] / dc2_ll5},
            "plumes_q3": {"dchi2_yr": dc2_pl3, "T3sigma_yr": C_3SIG[3] / dc2_pl3},
            "all5_q5": {"dchi2_yr": dc2_a5, "T3sigma_yr": C_3SIG[5] / dc2_a5},
            "matched_2d_llsvp_q2": cc_2d,
            "crosscheck_llsvp_q2_T3sigma": {m: cc_2d[m]["T3sigma_yr"] for m in grids},
        }

    def eval_joint(subset_exps, rates_dict_5, rates_dict_13, rates_dict_2d):
        r0_j = sum((rates_dict_5[e][0] for e in subset_exps), [])
        dr_j = sum((rates_dict_5[e][1] for e in subset_exps), [])
        dc2_ll5 = profile_poisson_lr(r0_j, dr_j, [0, 1], f5_true)
        dc2_pl3 = profile_poisson_lr(r0_j, dr_j, [2, 3, 4], f5_true)
        dc2_a5  = profile_poisson_lr(r0_j, dr_j, [0, 1, 2, 3, 4], f5_true)
        # Individual Tuzo & Jason with all other 4 free
        dc2_tuzo_marg = profile_poisson_lr(r0_j, dr_j, [0], f5_true)
        dc2_jason_marg = profile_poisson_lr(r0_j, dr_j, [1], f5_true)

        r0_13 = sum((rates_dict_13[e][0] for e in subset_exps), [])
        dr_13 = sum((rates_dict_13[e][1] for e in subset_exps), [])
        dc2_13 = profile_poisson_lr(r0_13, dr_13, [0], f1_true)

        cc = {}
        for m in grids:
            r0m = sum((rates_dict_2d[m][e][0] for e in subset_exps), [])
            drm = sum((rates_dict_2d[m][e][1] for e in subset_exps), [])
            dc2m = profile_poisson_lr(r0m, drm, [0, 1], f2_true)
            cc[m] = {"dchi2_yr": dc2m, "T3sigma_yr": C_3SIG[2] / dc2m}
        return {
            "facilities": subset_exps,
            "llsvp_q2": {"dchi2_yr": dc2_ll5, "T3sigma_yr": C_3SIG[2] / dc2_ll5},
            "tuzo_marginal_q1": {"dchi2_yr": dc2_tuzo_marg, "T3sigma_yr": C_3SIG[1] / dc2_tuzo_marg},
            "jason_marginal_q1": {"dchi2_yr": dc2_jason_marg, "T3sigma_yr": C_3SIG[1] / dc2_jason_marg},
            "plumes_q3": {"dchi2_yr": dc2_pl3, "T3sigma_yr": C_3SIG[3] / dc2_pl3},
            "all5_q5": {"dchi2_yr": dc2_a5, "T3sigma_yr": C_3SIG[5] / dc2_a5},
            "all13_plumes_q1": {"dchi2_yr": dc2_13, "T3sigma_yr": C_3SIG[1] / dc2_13},
            "crosscheck_llsvp_q2": cc,
        }

    exps_7_upg = [e for e in exps if e != "DeepCore"]
    exps_7_dc  = [e for e in exps if e != "Upgrade"]
    joint_8 = eval_joint(exps, rates_5, rates_all13, rates_2d)
    joint_7_upg = eval_joint(exps_7_upg, rates_5, rates_all13, rates_2d)
    joint_7_dc  = eval_joint(exps_7_dc, rates_5, rates_all13, rates_2d)

    # 32-pt CMB-split angular quadrature convergence check on ORCA + Upgrade (at N_sub=6)
    prem32 = np.load(ROOT / "outputs/prem_paths_split_32.npz")
    CZ_W32 = prem32["CZ_W"].reshape(10, 32)
    P0_32 = np.zeros((2, 10, 180, 2, 2), dtype=np.float64)
    dP_32 = np.zeros((2, 5, 10, 12, 180, 2, 2, 2), dtype=np.float64)
    for s in range(n_sub):
        Es = sub_E[s]; rega.E_AN = Es
        Hvac_r32, Hvac_i32, tabs32 = rega.build_prem_tables_ncz(prem32, 32)
        idx_e = np.arange(30) * n_sub + s
        for iz in range(10):
            ws = float(CZ_W32[iz].sum())
            for ic in range(32):
                p4 = cp.asnumpy(tabs32[(iz, ic)]["P0_sub"]).transpose(0, 2, 1).reshape(2, 30, 2, 2)
                P0_32[:, iz, idx_e] += (float(CZ_W32[iz, ic]) / ws) * p4
        dP_s32 = cp.asnumpy(rega.eval_batch_ncz_gpu([42.80, -89.99], [6.03, 0.0], prem32, 32, Hvac_r32, Hvac_i32, tabs32, grids["semucb_weighted"], ie_start=0))
        cp.cuda.Stream.null.synchronize()
        dP_32[:, :, :, :, idx_e] = dP_s32[:, :5]

    conv_32 = {}
    for idx_c, en in enumerate(["ORCA", "Upgrade"]):
        # Temporarily swap P0_180 with P0_32
        P0_save = P0_180.copy(); P0_180[:] = P0_32
        r0c, drc = build_facility_rates(idx_c, en, dP_32[idx_c])
        P0_180[:] = P0_save
        dc2_32 = profile_poisson_lr(r0c, drc, [0, 1], f5_true)
        dc2_16 = per_fac[en]["llsvp_q2"]["dchi2_yr"]
        conv_32[en] = {"dc2_16": dc2_16, "dc2_32": dc2_32, "rel_diff_pct": 100.0 * (dc2_16 / dc2_32 - 1.0)}

    # N_sub=12 energy convergence check on ORCA + Upgrade (fixed 16-pt cache)
    n_sub12 = 12
    sub12_E = np.zeros((n_sub12, 30)); sub12_dE = np.zeros((n_sub12, 30))
    for i in range(30):
        se = np.geomspace(E_EDGE[i], E_EDGE[i + 1], n_sub12 + 1)
        sub12_E[:, i] = np.sqrt(se[:-1] * se[1:])
        sub12_dE[:, i] = se[1:] - se[:-1]
    E12_flat = sub12_E.T.reshape(-1); dE12_flat = sub12_dE.T.reshape(-1)
    P0_360 = np.zeros((2, 10, 360, 2, 2), dtype=np.float64)
    dP_360 = np.zeros((2, 5, 10, 12, 360, 2, 2, 2), dtype=np.float64)
    for s in range(n_sub12):
        Es = sub12_E[s]; rega.E_AN = Es
        Hvac_r, Hvac_i, tables = rega.build_prem_tables_ncz(prem16, 16)
        idx_e = np.arange(30) * n_sub12 + s
        for iz in range(10):
            ws = float(CZ_W16[iz].sum())
            for ic in range(16):
                p4 = cp.asnumpy(tables[(iz, ic)]["P0_sub"]).transpose(0, 2, 1).reshape(2, 30, 2, 2)
                P0_360[:, iz, idx_e] += (float(CZ_W16[iz, ic]) / ws) * p4
        dP_s = cp.asnumpy(rega.eval_batch_ncz_gpu([42.80, -89.99], [6.03, 0.0], prem16, 16, Hvac_r, Hvac_i, tables, grids["semucb_weighted"], ie_start=0))
        cp.cuda.Stream.null.synchronize()
        dP_360[:, :, :, :, idx_e] = dP_s[:, :5]

    conv_E12 = {}
    for idx_c, en in enumerate(["ORCA", "Upgrade"]):
        cfg = EXP_CFG[en]
        mZ = mig_cache[en]["mZ"]
        Phi = interp_flux_180(scan.load_flux(cfg["flux"]), E12_flat)
        K = (cfg["mass"] * MT) * cfg["eff"] * NA_PER_G * SEC_PER_YR * dOMEGA * dE12_flat
        r0_l, dr_l = [], []
        for beta, ek in [(0, "e"), (1, "mu")]:
            mE = migE_exact(cfg["sigE"][ek], E12_flat, cfg["eth"])
            r0_t = np.zeros((10, 360)); dr_t = np.zeros((5, 10, 12, 360))
            for col, alpha, nb in COL_AB:
                sig = xcc_linear(E12_flat, bool(nb))
                w = K[None, :] * Phi[:, :, col] * sig[None, :]
                r0_t += w * P0_360[nb, :, :, alpha, beta]
                dr_t += w[None, :, None, :] * dP_360[idx_c, :, :, :, :, nb, alpha, beta]
            r0_sm = np.broadcast_to(((mZ @ r0_t) @ mE.T)[:, None, :], (10, 12, 30)).copy()
            dr_sm = np.tensordot(np.tensordot(mZ, dr_t, axes=(1, 1)).transpose(1, 0, 2, 3), mE, axes=(3, 1))
            r0_l.append(r0_sm); dr_l.append(dr_sm)
        dc2_12 = profile_poisson_lr(r0_l, dr_l, [0, 1], f5_true)
        dc2_6 = per_fac[en]["llsvp_q2"]["dchi2_yr"]
        conv_E12[en] = {"dc2_6": dc2_6, "dc2_12": dc2_12, "rel_diff_pct": 100.0 * (dc2_6 / dc2_12 - 1.0)}

    # Print comprehensive summary
    print(f"\nDONE 8-facility recalculation in {time.time()-t0:.1f}s!", flush=True)
    print("\n--- Per-Facility T_3sigma (yr) [SEMUCB 5D profiled | matched 2D SEMUCB | matched 2D S40RTS] ---")
    for e in sorted(exps, key=lambda x: per_fac[x]["llsvp_q2"]["T3sigma_yr"]):
        pf = per_fac[e]
        print(f"  {e:10s}: ev={pf['events_yr']:8.1f}/yr | Tuzo={pf['single']['tuzo']['T3sigma_yr']:.2e} | Jason={pf['single']['jason']['T3sigma_yr']:.2e} | LLSVP(5D)={pf['llsvp_q2']['T3sigma_yr']:.2e} | LLSVP(2D)={pf['matched_2d_llsvp_q2']['semucb_weighted']['T3sigma_yr']:.2e} | S40(2D)={pf['matched_2d_llsvp_q2']['s40rts_weighted']['T3sigma_yr']:.2e} | 3pl={pf['plumes_q3']['T3sigma_yr']:.2e} | 13pl={pf['single']['all13_plumes']['T3sigma_yr']:.2e}")

    print("\n--- Joint Benchmarks ---")
    for lbl, jd in [("7-fac (Upgrade, no DeepCore)", joint_7_upg), ("7-fac (DeepCore, no Upgrade)", joint_7_dc), ("8-config idealized sum", joint_8)]:
        cc = jd["crosscheck_llsvp_q2"]
        print(f"  {lbl:30s}: LLSVP(5D)={jd['llsvp_q2']['T3sigma_yr']:.3e} | All5={jd['all5_q5']['T3sigma_yr']:.3e} | 3pl={jd['plumes_q3']['T3sigma_yr']:.3e} | 13pl={jd['all13_plumes_q1']['T3sigma_yr']:.3e}")
        print(f"     Matched 2D: SEMUCB_w={cc['semucb_weighted']['T3sigma_yr']:.3e}, SEMUCB_u={cc['semucb_uniform']['T3sigma_yr']:.3e}, S40_w={cc['s40rts_weighted']['T3sigma_yr']:.3e}, S40_u={cc['s40rts_uniform']['T3sigma_yr']:.3e}")
        print(f"     Marginal indiv: Tuzo={jd['tuzo_marginal_q1']['T3sigma_yr']:.3e}, Jason={jd['jason_marginal_q1']['T3sigma_yr']:.3e}")

    print(f"\n--- Quadrature Convergence ---")
    print("  16-pt vs 32-pt angular (at N_sub=6):", conv_32)
    print("  6-pt vs 12-pt energy (at 16-pt ang):", conv_E12)

    return {
        "response": "six_log_subintervals_exact_energy_cdf_uniform_zenith",
        "quadrature": {"n_cz": 16, "n_phi": 16, "cmb_split": True, "n_sub_E": 6},
        "per_facility": per_fac,
        "joint_7fac_upgrade": joint_7_upg,
        "joint_7fac_deepcore": joint_7_dc,
        "joint_8fac": joint_8,
        "convergence_checks": {"angular_16_vs_32": conv_32, "energy_6_vs_12": conv_E12},
    }


if __name__ == "__main__":
    extrema = compute_global_ray_extrema()
    res8 = compute_8facilities()
    res8["global_ray_extrema"] = extrema
    with open(ROOT / "outputs/semucb_8fac_results.json", "w") as fh:
        json.dump(res8, fh, indent=2)
    print("\nSaved authoritative outputs/semucb_8fac_results.json!", flush=True)
