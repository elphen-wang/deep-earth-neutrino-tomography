"""Compare nominal rates with MINERvA CC central values in true energy, 2–12 GeV.
Propagation and rate assembly follow compute_8facilities, restricted to seven
facilities and the five SEMUCB-WM1 templates. Only the CC weights change.
"""
import json
import time
import cupy as cp
import numpy as np
from facilities import (ROOT, scan, em3d, geo, rega, MT, NA_PER_G,
    SEC_PER_YR, dOMEGA, E_EDGE, C_3SIG, COL_AB, xcc_linear, migE_exact,
    migZ_uniform, interp_flux_180, profile_poisson_lr)

SOURCE = 'J. Devan et al. (MINERvA), https://arxiv.org/pdf/1610.04746, Tables VI and VII'
EDGES = np.array([2,3,4,5,6,7,9,12])
# Isoscalar-corrected inclusive muon (anti)neutrino sigma/E, 1e-38 cm²/GeV/nucleon.
RATIOS = np.array([[.767,.730,.751,.726,.704,.720,.706],
                   [.365,.333,.334,.349,.331,.341,.320]])


def minerva(E, is_anti):
    idx = np.searchsorted(EDGES, E, side='right') - 1
    ratio = RATIOS[int(is_anti), idx.clip(0, len(EDGES)-2)]
    return np.where((E >= 2) & (E < 12), E * ratio * 1e-38, xcc_linear(E, is_anti))


def main():
    cp.get_default_memory_pool().set_limit(size=7*1024**3)
    for anti in (False, True):
        test = EDGES[:-1]
        np.testing.assert_allclose(minerva(test, anti)*1e38/test, RATIOS[int(anti)])
        out = np.array([1.9, 12., 100.])
        np.testing.assert_array_equal(minerva(out, anti), xcc_linear(out, anti))
    t0 = time.time()
    EXP_CFG = {
        "ORCA":     dict(lat=42.80,  lon=6.03,    mass=6.98,   eff=0.80, eth=2.0, sigE={"e": 0.275, "mu": 0.30},  sigZ=7.5,  cid=False, flux="KM3NeT-ORCA"),
        "Upgrade":  dict(lat=-89.99, lon=0.0,     mass=2.0,    eff=0.70, eth=1.0, sigE={"e": 0.125, "mu": 0.125}, sigZ=7.5,  cid=False, flux="IceCube-Upgrade"),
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
        "semucb_weighted": geo.ExactGPUGrid(tmpl["semucb_depth"], tmpl["semucb_lat"], tmpl["semucb_lon"], tmpl["semucb_templates"][:5]),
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

    # Load all 7 site fluxes interpolated onto 180 sub-energies
    flux_180 = {e: interp_flux_180(scan.load_flux(EXP_CFG[e]["flux"]), E_flat) for e in exps}

    # Precompute exact nonperturbative P0 and dP at 180 sub-energies using FIXED 16-pt CMB-split cache
    prem16 = np.load(ROOT / "outputs/prem_paths_split_16.npz")
    CZ_W16 = prem16["CZ_W"].reshape(10, 16)

    P0_180 = np.zeros((2, 10, 180, 2, 2), dtype=np.float64)
    dP_180 = {
        "semucb_weighted": np.zeros((len(exps), 5, 10, 12, 180, 2, 2, 2), dtype=np.float64),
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

    result = dict(source=SOURCE, true_energy_bin_edges_GeV=EDGES.tolist(),
                  sigma_over_E_1e38_scaled_cm2_per_GeV_per_nucleon_nu_antinu=RATIOS.tolist(),
                  method='Binwise constant sigma/E for e and mu CC, linear proxy outside [2,12) GeV. Central values only.',
                  facilities=exps, n_cz=16, n_sub_E=6, super_k=EXP_CFG['Super-K'])
    for name, fn in [('linear', xcc_linear), ('minerva', minerva)]:
        r0, dr = [], []
        for i, e in enumerate(exps):
            a, b = build_facility_rates(i, e, dP_180['semucb_weighted'][i], fn)
            r0.extend(a)
            dr.extend(b)
        q = profile_poisson_lr(r0, dr, [0,1], np.ones(5))
        result[name] = dict(llsvp_q2_dchi2_yr=q, T3sigma_yr=C_3SIG[2]/q,
                            prem_events_yr=float(np.sum(r0)))
    ref = json.loads((ROOT/'outputs/semucb_8fac_results.json').read_text())['joint_7fac_upgrade']
    assert exps == ref['facilities']
    np.testing.assert_allclose(result['linear']['llsvp_q2_dchi2_yr'],
                               ref['llsvp_q2']['dchi2_yr'], rtol=1e-7, atol=0.)
    print('Linear q2 vs existing reference:', result['linear']['llsvp_q2_dchi2_yr'], ref['llsvp_q2']['dchi2_yr'])
    result['relative_change_pct'] = {key: 100*(val/result['linear'][key]-1) for key,val in result['minerva'].items()}
    text = json.dumps(result, indent=2, allow_nan=False)
    (ROOT/'outputs/cc_check.json').write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    main()
