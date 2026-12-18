"""Select sites from all grid points, then integrate their full response."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np
import cupy as cp
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import response as scan
import facilities as vc8
em3d = scan.em3d; geo = scan.geo; rega = scan.rega

t0 = time.time()
E_EDGE = vc8.E_EDGE
E_AN = vc8.E_AN
MT = vc8.MT; NA_PER_G = vc8.NA_PER_G; SEC_PER_YR = vc8.SEC_PER_YR; dOMEGA = vc8.dOMEGA
COL_AB = vc8.COL_AB; C_3SIG = vc8.C_3SIG

# Load fixed 16-pt CMB-split cache, templates, ETOPO1
prem16 = np.load(ROOT / "data/prem_paths_split_16.npz")
CZ_W16 = prem16["CZ_W"].reshape(10, 16)
tmpl = em3d.build_and_cache(force=False)
grid_sem = geo.ExactGPUGrid(tmpl["semucb_depth"], tmpl["semucb_lat"], tmpl["semucb_lon"], tmpl["semucb_templates"])
grid_s40 = geo.ExactGPUGrid(tmpl["s40rts_depth"], tmpl["s40rts_lat"], tmpl["s40rts_lon"], tmpl["s40rts_templates"][:2])

e_npz = np.load(ROOT / "data/etopo1_1deg.npz")
lat_g, lon_g, elev = e_npz["lat_grid"], e_npz["lon_grid"], e_npz["elevation_m"]
def get_elev(la, lo):
    il = int(np.argmin(np.abs(lat_g - la)))
    jl = int(np.argmin(np.abs(lon_g - lo)))
    return float(elev[il, jl])

# Build 6 sub-energies per bin (180 total)
n_sub = 6
sub_E = np.zeros((n_sub, 30)); sub_dE = np.zeros((n_sub, 30))
for i in range(30):
    se = np.geomspace(E_EDGE[i], E_EDGE[i + 1], n_sub + 1)
    sub_E[:, i] = np.sqrt(se[:-1] * se[1:])
    sub_dE[:, i] = se[1:] - se[:-1]
E_flat = sub_E.T.reshape(-1)
dE_flat = sub_dE.T.reshape(-1)

flux_mid = vc8.interp_flux_180(scan.load_flux("KM3NeT-ORCA"), E_flat)
flux_eq  = vc8.interp_flux_180(scan.load_flux("INO-ICAL"), E_flat)
flux_pol = vc8.interp_flux_180(scan.load_flux("IceCube-DeepCore"), E_flat)

z=np.load(ROOT/'results/semucb_global_grids.npz')
assert 'grid_llsvp_2d' in z and np.array_equal(lat_g,z['lat_grid']) and np.array_equal(lon_g,z['lon_grid'])
depth_ok=(elev>=-4500)&(elev<=-2500)
pacific=(lon_g[None,:]<-70)|(lon_g[None,:]>110)
somali=(lat_g[:,None]>0)&(lat_g[:,None]<=20)&(lon_g[None,:]>=45)&(lon_g[None,:]<=60)
southwest=(lat_g[:,None]<-15)&(lat_g[:,None]>=-40)&(lon_g[None,:]>=45)&(lon_g[None,:]<=80)
weights=np.diff(np.sin(np.deg2rad(np.clip(np.arange(-90.5,91),-90,90))))
area=float(weights@depth_ok.mean(axis=1)/weights.sum())
patch_sites=[]
def add_pt(la,lo):
    xy=(float(la),float(lo))
    if xy not in patch_sites: patch_sites.append(xy)
    return patch_sites.index(xy)
def peak(field='grid_llsvp',mask=depth_ok):
    g=z[field]
    assert np.any(mask) and np.isfinite(g).all()
    ij=np.unravel_index(np.argmax(np.where(mask,g,-np.inf)),g.shape)
    la,lo=lat_g[ij[0]],lon_g[ij[1]]
    vals=[float(g[ij])]
    if field=='grid_llsvp': vals.append(float(z['grid_llsvp_2d'][ij]))
    return (*vals,float(la),float(lo),float(elev[ij]),add_pt(la,lo))
b_unc=peak(mask=True); b_dep=peak(); b_4km=peak(mask=depth_ok&(elev>=-4000))
b_som=peak(mask=depth_ok&somali); b_sw=peak(mask=depth_ok&southwest)
b_s40=peak('s40_llsvp'); b_s40_u=peak('s40_llsvp',True)
b_pac=peak(mask=depth_ok&pacific)
b_p13=peak('grid_all13'); b_p3=peak('grid_plume')
# Special fixed sites
fixed_named = {
    "ORCA_site":          (42.80, 6.03),
    "SouthPole_site":     (-89.99, 0.0),
    "HyperK_site":        (36.42, 137.31),
    "DUNE_site":          (44.35, -103.79),
    "INO_site":           (10.00, 77.30),
    "ESSnuSB_site":       (58.10, 15.10),
    "South_Atlantic":     (-35.0, -25.0),
    "SW_Pacific_Jason1":  peak("grid_jason",True)[1:3],
    "SW_Pacific_Jason_o": peak("grid_jason")[1:3],
    "East_Africa_coast":  (10.0, 50.0),
    "East_Africa_inland": (10.0, 42.0),
    "Eq_W_Indian_Ocean":  (0.0, 60.0),
}
for la, lo in fixed_named.values():
    add_pt(la, lo)

n_pts = len(patch_sites)
plats = [p[0] for p in patch_sites]
plons = [p[1] for p in patch_sites]
print(f"Evaluating {n_pts} exact 6-pt nonperturbative sites (180 sub-energies) on GPU...", flush=True)

P0_180 = np.zeros((2, 10, 180, 2, 2), dtype=np.float64)
dP_sem = np.zeros((n_pts, 6, 10, 12, 180, 2, 2, 2), dtype=np.float64)
dP_s40 = np.zeros((n_pts, 2, 10, 12, 180, 2, 2, 2), dtype=np.float64)

for s in range(n_sub):
    Es = sub_E[s]; rega.E_AN = Es
    Hvac_r, Hvac_i, tables = rega.build_prem_tables_ncz(prem16, 16)
    idx_e = np.arange(30) * n_sub + s
    for iz in range(10):
        ws = float(CZ_W16[iz].sum())
        for ic in range(16):
            p4 = cp.asnumpy(tables[(iz, ic)]["P0_sub"]).transpose(0, 2, 1).reshape(2, 30, 2, 2)
            P0_180[:, iz, idx_e] += (float(CZ_W16[iz, ic]) / ws) * p4
    # Batch in chunks of 120 sites
    for b0 in range(0, n_pts, 120):
        b1 = min(b0 + 120, n_pts)
        dP_sem[b0:b1, :, :, :, idx_e] = cp.asnumpy(rega.eval_batch_ncz_gpu(plats[b0:b1], plons[b0:b1], prem16, 16, Hvac_r, Hvac_i, tables, grid_sem, ie_start=0))
        dP_s40[b0:b1, :, :, :, idx_e] = cp.asnumpy(rega.eval_batch_ncz_gpu(plats[b0:b1], plons[b0:b1], prem16, 16, Hvac_r, Hvac_i, tables, grid_s40, ie_start=0))
    cp.cuda.Stream.null.synchronize()
    print(f"  sub-energy {s+1}/{n_sub} done ({time.time()-t0:.1f}s)", flush=True)

def sample_spec(mode):
    # Each final flavor receives both initial flavors of the same charge.
    e = [('e-like', 0, range(4))]
    mu = [('mu-like', 1, range(4))]
    e_cid = [('e-', 0, (0, 2)), ('e+', 0, (1, 3))]
    mu_cid = [('mu-', 1, (0, 2)), ('mu+', 1, (1, 3))]
    return {'mu_only': mu, 'e_only': e, 'e+mu': e + mu, 'mu_cid': mu_cid,
            'e+mu_cid': e + mu_cid, 'full_cid': e_cid + mu_cid}[mode]
mZ_cache = {sz: vc8.migZ_uniform(sz) for sz in [0.0, 1.0, 2.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0]}

def eval_site(dP_site, flux, *, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu", xcc_fn=vc8.xcc_linear):
    samples = sample_spec(mode)
    n_t = dP_site.shape[0]
    mZ = mZ_cache[sigZ] if sigZ in mZ_cache else vc8.migZ_uniform(sigZ)
    K = (1.0 * MT) * eff * NA_PER_G * SEC_PER_YR * dOMEGA * dE_flat # (180,)
    F = np.zeros((n_t, n_t), dtype=np.float64)
    events_yr = 0.0
    # Also track energy & zenith bin contributions for LLSVP (unprofiled dN_0+dN_1 for diagnostics)
    contrib_ze = np.zeros((10, 30), dtype=np.float64)
    for lab, beta, cols in samples:
        sE = sigE[lab] if isinstance(sigE, dict) else sigE
        mE = vc8.migE_exact(sE, E_flat, thresh)
        r0_t = np.zeros((10, 180), dtype=np.float64)
        dr_t = np.zeros((n_t, 10, 12, 180), dtype=np.float64)
        for col, alpha, nb in COL_AB:
            if col not in cols:
                continue
            sig = xcc_fn(E_flat, bool(nb))
            w = K[None, :] * flux[:, :, col] * sig[None, :]
            r0_t += w * P0_180[nb, :, :, alpha, beta]
            dr_t += w[None, :, None, :] * dP_site[:, :, :, :, nb, alpha, beta]
        N0 = (mZ @ r0_t) @ mE.T # (10, 30)
        events_yr += 12.0 * float(np.sum(N0))
        dN = np.tensordot(np.tensordot(mZ, dr_t, axes=(1, 1)).transpose(1, 0, 2, 3), mE, axes=(3, 1)) # (n_t, 10, 12, 30)
        invN0 = np.divide(1.,N0,out=np.zeros_like(N0),where=N0>1e-30) # (10, 30)
        F += np.einsum("izpe,jzpe,ze->ij", dN, dN, invN0)
        if n_t >= 2:
            dN_ll = dN[0] + dN[1]
            contrib_ze += np.sum(dN_ll * dN_ll, axis=1) * invN0
    F5 = F[:5, :5] if n_t >= 5 else F
    ll_5d = scan.group_from_F(F5, [0, 1], 5) if n_t >= 5 else scan.group_from_F(F[:2, :2], [0, 1], 2)
    ll_2d = scan.group_from_F(F[:2, :2], [0, 1], 2)
    # Individual marginal (with all other 4 free) via F5^-1
    tuzo_marg = 1.0 / np.linalg.pinv(F5)[0, 0] if n_t >= 5 else 1.0 / np.linalg.pinv(F[:2, :2])[0, 0]
    jason_marg = 1.0 / np.linalg.pinv(F5)[1, 1] if n_t >= 5 else 1.0 / np.linalg.pinv(F[:2, :2])[1, 1]
    res = {
        "single": [float(F[k, k]) for k in range(n_t)],
        "F_matrix": F.tolist(),
        "llsvp_group": ll_5d,
        "llsvp_2d": ll_2d,
        "tuzo_marginal": float(tuzo_marg),
        "jason_marginal": float(jason_marg),
        "events_yr": events_yr,
        "e_bands_llsvp": {
            "0.3-2GeV": float(np.sum(contrib_ze[:, E_AN < 2.0])),
            "2-6GeV":   float(np.sum(contrib_ze[:, (E_AN >= 2.0) & (E_AN < 6.0)])),
            "6-12GeV":  float(np.sum(contrib_ze[:, (E_AN >= 6.0) & (E_AN < 12.0)])),
            "12-100GeV": float(np.sum(contrib_ze[:, E_AN >= 12.0])),
        },
        "z_bands_llsvp": {
            "mantle_only": float(np.sum(contrib_ze[:8, :])),
            "core_crossing": float(np.sum(contrib_ze[8:, :])),
        },
    }
    if n_t >= 5:
        res["plume_group"] = scan.group_from_F(F5, [2, 3, 4], 5)
        res["all5_group"] = scan.group_from_F(F5, [0, 1, 2, 3, 4], 5)
    if n_t >= 6:
        res["all13_plumes"] = float(F[5, 5])
    return res

# Build named special_sites map
idx_of = { (round(p[0],2), round(p[1],2)): i for i, p in enumerate(patch_sites) }
special_coords = {
    "SW_Indian_Ocean": b_sw[2:4],
    "Global_SEMUCB_Peak":    (b_unc[2], b_unc[3]),
    "Deep_IO_LLSVP_Peak":    (b_dep[2], b_dep[3]),
    "Deep_IO_4km_Cap":       (b_4km[2], b_4km[3]),
    "Global_S40RTS_Peak":    (b_s40[1], b_s40[2]),
    "Pacific_LLSVP_Peak":    (b_pac[2], b_pac[3]),
    "W_Indian_Ocean_Somali": (b_som[2], b_som[3]),
    "Plume3_Peak":           (b_p3[1], b_p3[2]),
    "Plume13_Peak":          (b_p13[1], b_p13[2]),
}
special_coords.update(fixed_named)

special_summary = {}
for name, (la, lo) in special_coords.items():
    ii = idx_of[(round(la, 2), round(lo, 2))]
    r_mid = eval_site(dP_sem[ii], flux_mid, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu")
    r_eq  = eval_site(dP_sem[ii], flux_eq,  eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu")
    r_pol = eval_site(dP_sem[ii], flux_pol, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu")
    r_orc = eval_site(dP_sem[ii], flux_mid, eff=0.80, thresh=2.0, sigE={"e-like": 0.275, "mu-like": 0.30}, sigZ=7.5, mode="e+mu")
    r_s40 = eval_site(dP_s40[ii], flux_mid, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu")
    special_summary[name] = {
        "lat": la, "lon": lo, "etopo1_elevation_m": get_elev(la, lo),
        "nextgen_mid": r_mid,
        "nextgen_eq_llsvp": r_eq["llsvp_group"],
        "nextgen_pol_llsvp": r_pol["llsvp_group"],
        "orca_class_mid_llsvp": r_orc["llsvp_group"],
        "s40rts_nextgen_mid_llsvp": r_s40["llsvp_2d"],
    }

# Detector levers at screened Indian Ocean peak
opt_idx = b_dep[5]
dP_opt = dP_sem[opt_idx]
opt_flux = flux_mid

lever_thresh = {str(eth): eval_site(dP_opt, opt_flux, eff=0.80, thresh=eth, sigE=0.12, sigZ=5.0, mode="e+mu")["llsvp_group"] for eth in [0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]}
lever_sigE   = {str(int(round(se*100))): eval_site(dP_opt, opt_flux, eff=0.80, thresh=1.0, sigE=se, sigZ=5.0, mode="e+mu")["llsvp_group"] for se in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]}
lever_sigZ   = {str(sz): eval_site(dP_opt, opt_flux, eff=0.80, thresh=1.0, sigE=0.12, sigZ=sz, mode="e+mu")["llsvp_group"] for sz in [0.0, 1.0, 2.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0]}
lever_mode   = {md: eval_site(dP_opt, opt_flux, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode=md)["llsvp_group"] for md in ["mu_only", "e_only", "e+mu", "mu_cid", "e+mu_cid", "full_cid"]}

orca_idx = idx_of[(42.80, 6.03)]
sp_idx   = idx_of[(-89.99, 0.0)]
pac_idx  = b_pac[5]
p3_idx   = b_p3[4]
p13_idx  = b_p13[4]

archetypes = {
    "ORCA_class_at_ORCA":        dict(dP=dP_sem[orca_idx], flux=flux_mid, eff=0.80, thresh=2.0, sigE={"e-like": 0.275, "mu-like": 0.30}, sigZ=7.5, mode="e+mu"),
    "ORCA_class_at_OptSite":     dict(dP=dP_opt,           flux=opt_flux, eff=0.80, thresh=2.0, sigE={"e-like": 0.275, "mu-like": 0.30}, sigZ=7.5, mode="e+mu"),
    "NextGen_Water_at_ORCA":     dict(dP=dP_sem[orca_idx], flux=flux_mid, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
    "NextGen_Ice_at_SouthPole":  dict(dP=dP_sem[sp_idx],   flux=flux_pol, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
    "NextGen_Water_at_SWPac":    dict(dP=dP_sem[pac_idx],  flux=flux_mid, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
    "NextGen_Water_at_OptSite":  dict(dP=dP_opt,           flux=opt_flux, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
    "HighRes_CID_at_OptSite":    dict(dP=dP_opt,           flux=opt_flux, eff=0.85, thresh=1.0, sigE=0.10, sigZ=2.0, mode="full_cid"),
    "HighRes_CID_eff80_OptSite": dict(dP=dP_opt,           flux=opt_flux, eff=0.80, thresh=1.0, sigE=0.10, sigZ=2.0, mode="full_cid"),
    "Ideal_0res_CID_at_OptSite": dict(dP=dP_opt,           flux=opt_flux, eff=1.00, thresh=0.3, sigE=0.0,  sigZ=0.0, mode="full_cid"),
    "NextGen_Water_at_PlumeOpt": dict(dP=dP_sem[p3_idx],   flux=flux_mid, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
    "HighRes_CID_at_PlumeOpt":   dict(dP=dP_sem[p3_idx],   flux=flux_mid, eff=0.85, thresh=1.0, sigE=0.10, sigZ=2.0, mode="full_cid"),
    "NextGen_Water_at_13Plume":  dict(dP=dP_sem[p13_idx],  flux=flux_mid, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
    "HighRes_CID_at_13Plume":    dict(dP=dP_sem[p13_idx],  flux=flux_mid, eff=0.85, thresh=1.0, sigE=0.10, sigZ=2.0, mode="full_cid"),
}
arch_out = {}
for aname, cfg in archetypes.items():
    r = eval_site(cfg["dP"], cfg["flux"], eff=cfg["eff"], thresh=cfg["thresh"], sigE=cfg["sigE"], sigZ=cfg["sigZ"], mode=cfg["mode"])
    tuzo, jason, ll, pl = r["single"][0], r["single"][1], r["llsvp_group"], r["plume_group"]
    best_sp, all13 = max(r["single"][2:5]), r["all13_plumes"]
    arch_out[aname] = {
        "dchi2_Mt_yr": {
            "tuzo": tuzo, "jason": jason, "llsvp_group": ll, "llsvp_2d": r["llsvp_2d"],
            "tuzo_marginal": r["tuzo_marginal"], "jason_marginal": r["jason_marginal"],
            "plume_group": pl, "best_single_plume": best_sp, "all13_plumes": all13, "all5_group": r["all5_group"],
        },
        "Mton_yr_3sigma": {
            "tuzo_q1": C_3SIG[1] / tuzo, "jason_q1": C_3SIG[1] / jason,
            "tuzo_marginal_q1": C_3SIG[1] / r["tuzo_marginal"], "jason_marginal_q1": C_3SIG[1] / r["jason_marginal"],
            "llsvp_q2": C_3SIG[2] / ll, "best_plume_q1": C_3SIG[1] / best_sp,
            "plumes_q3": C_3SIG[3] / pl, "all13_plumes_q1": C_3SIG[1] / all13,
        },
        "e_bands_llsvp": r["e_bands_llsvp"], "z_bands_llsvp": r["z_bands_llsvp"], "events_Mt_yr": r["events_yr"],
    }

# Dual-site 50/50 (Indian Ocean + S. Pac.)
F_io = np.array(special_summary["Deep_IO_LLSVP_Peak"]["nextgen_mid"]["F_matrix"])[:5, :5]
F_pa = np.array(special_summary["Pacific_LLSVP_Peak"]["nextgen_mid"]["F_matrix"])[:5, :5]
F_dual = 0.5 * F_io + 0.5 * F_pa
dual_ll = scan.group_from_F(F_dual, [0, 1], 5)
Finv_dual = np.linalg.pinv(F_dual)
dual_tuzo_m = 1.0 / Finv_dual[0, 0]
dual_jason_m = 1.0 / Finv_dual[1, 1]

for site,key,expected in [('Deep_IO_LLSVP_Peak','llsvp_group',b_dep[0]),('Pacific_LLSVP_Peak','llsvp_group',b_pac[0]),('Plume3_Peak','plume_group',b_p3[0]),('Plume13_Peak','all13_plumes',b_p13[0])]:
    np.testing.assert_allclose(special_summary[site]['nextgen_mid'][key],expected,rtol=1e-5)
assert lever_mode['e+mu']>=max(lever_mode['mu_only'],lever_mode['e_only'])
print(b_unc,b_dep,b_sw,b_som,b_pac,b_p13,b_p3,b_s40,b_s40_u)
# Save full roadmap JSON (preserving exact schema + new fields)
payload = {
    "pipeline_version": "vC_fixed_smid_6ptE_exactCDF_unifZ",
    "quadrature": "16_CMBsplit_x_16_exact_OscProb_6ptE_fixed_smid",
    "llsvp_domain": "bottom_two_thirds_0_667km_d_ge_2224km",
    "bathymetry_constraint": {
        "source": "NOAA_ETOPO1_1deg",
        "depth_window_km": [2.5, 4.5],
        "n_eligible_sites": int(((elev <= -2500.0) & (elev >= -4500.0)).sum()),
        "eligible_grid_fraction": float(((elev <= -2500.0) & (elev >= -4500.0)).mean()),
        "eligible_area_fraction": area,
        "unconstrained_semucb_coords": [b_unc[2], b_unc[3]],
        "unconstrained_semucb_depth_m": -b_unc[4],
        "unconstrained_semucb_dchi2": b_unc[0],
        "screened_semucb_coords": [b_dep[2], b_dep[3]],
        "screened_semucb_depth_m": -b_dep[4],
        "screened_semucb_dchi2": b_dep[0],
        "screened_fraction_of_unconstrained": b_dep[0] / b_unc[0],
        "screened_4km_cap_coords": [b_4km[2], b_4km[3]],
        "screened_4km_cap_depth_m": -b_4km[4],
        "screened_4km_cap_dchi2": b_4km[0],
        "screened_s40rts_coords": [b_s40[1], b_s40[2]],
        "screened_s40rts_depth_m": -b_s40[3],
        "screened_pacific_coords": [b_pac[2], b_pac[3]],
        "screened_pacific_depth_m": -b_pac[4],
        "screened_plume13_coords": [b_p13[1], b_p13[2]],
        "screened_plume13_depth_m": -b_p13[3],
        "screened_plume3_coords": [b_p3[1], b_p3[2]],
        "screened_plume3_depth_m": -b_p3[3],
    },
    "grid_shape": [181, 360], "grid_n_sites": 65160, "grid_spacing_deg": 1.0,
    "global_llsvp_coords": [b_unc[2], b_unc[3]],
    "best_llsvp_site": "Deep_IO_LLSVP_Peak",
    "best_llsvp_coords": [b_dep[2], b_dep[3]],
    "best_pacific_site": "Pacific_LLSVP_Peak",
    "best_pacific_coords": [b_pac[2], b_pac[3]],
    "best_plume3_site": "Plume3_Peak",
    "best_plume3_coords": [b_p3[1], b_p3[2]],
    "best_plume13_site": "Plume13_Peak",
    "best_plume13_coords": [b_p13[1], b_p13[2]],
    "thresholds_3sigma": C_3SIG,
    "special_sites": special_summary,
    "levers": {"threshold_GeV": lever_thresh, "sigE_pct": lever_sigE, "sigZ_deg": lever_sigZ, "mode": lever_mode},
    "archetypes": arch_out,
    "dual_site_50_50": {
        "sites": ["Deep_IO_LLSVP_Peak", "Pacific_LLSVP_Peak"],
        "llsvp_dchi2_Mt_yr": dual_ll,
        "Mton_yr_3sigma_llsvp_q2": C_3SIG[2] / dual_ll,
        "tuzo_marginal_dchi2_Mt_yr": float(dual_tuzo_m),
        "jason_marginal_dchi2_Mt_yr": float(dual_jason_m),
        "Mton_30yr_indiv_tuzo_Gt": float(C_3SIG[1] / dual_tuzo_m / 30e3),
        "Mton_30yr_indiv_jason_Gt": float(C_3SIG[1] / dual_jason_m / 30e3),
        "tuzo_dchi2_Mt_yr": float(F_dual[0, 0]),
        "jason_dchi2_Mt_yr": float(F_dual[1, 1]),
    },
}
with open(ROOT / "results/semucb_roadmap_results.json", "w") as fh:
    json.dump(payload, fh, indent=2)
print(f"\nSaved results/semucb_roadmap_results.json in {time.time()-t0:.1f}s!", flush=True)
