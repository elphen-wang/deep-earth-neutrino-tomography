"""Compare nominal rates with MINERvA CC central values in true energy, 2–12 GeV.
Propagation and rate assembly follow compute_8facilities, restricted to seven
facilities and the five SEMUCB-WM1 templates. Only the CC weights change.
"""

import json
import time
import cupy as cp
import numpy as np
from facilities import (
    ROOT,
    scan,
    em3d,
    geo,
    rega,
    EXP_CFG,
    build_facility_rates,
    E_EDGE,
    C_3SIG,
    xcc_linear,
    migE_exact,
    migZ_uniform,
    interp_flux_180,
    profile_poisson_lr,
)

SOURCE = "J. Devan et al. (MINERvA), https://arxiv.org/pdf/1610.04746, Tables VI and VII"
EDGES = np.array([2, 3, 4, 5, 6, 7, 9, 12])
# Isoscalar-corrected inclusive muon (anti)neutrino sigma/E, 1e-38 cm²/GeV/nucleon.
RATIOS = np.array(
    [[0.767, 0.730, 0.751, 0.726, 0.704, 0.720, 0.706], [0.365, 0.333, 0.334, 0.349, 0.331, 0.341, 0.320]]
)


def minerva(E, is_anti):
    idx = np.searchsorted(EDGES, E, side="right") - 1
    ratio = RATIOS[int(is_anti), idx.clip(0, len(EDGES) - 2)]
    return np.where((E >= 2) & (E < 12), E * ratio * 1e-38, xcc_linear(E, is_anti))


def main():
    cp.get_default_memory_pool().set_limit(size=7 * 1024**3)
    for anti in (False, True):
        test = EDGES[:-1]
        np.testing.assert_allclose(minerva(test, anti) * 1e38 / test, RATIOS[int(anti)])
        out = np.array([1.9, 12.0, 100.0])
        np.testing.assert_array_equal(minerva(out, anti), xcc_linear(out, anti))
    t0 = time.time()
    exps = [name for name in EXP_CFG if name != "DeepCore"]
    lats = [EXP_CFG[e]["lat"] for e in exps]
    lons = [EXP_CFG[e]["lon"] for e in exps]

    tmpl = em3d.build_and_cache(force=False)
    grids = {
        "semucb_weighted": geo.ExactGPUGrid(
            tmpl["semucb_depth"], tmpl["semucb_lat"], tmpl["semucb_lon"], tmpl["semucb_templates"][:5]
        ),
    }

    # Build 6 sub-energies per true log bin (180 total)
    n_sub = 6
    sub_E = np.zeros((n_sub, 30))
    sub_dE = np.zeros((n_sub, 30))
    for i in range(30):
        se = np.geomspace(E_EDGE[i], E_EDGE[i + 1], n_sub + 1)
        sub_E[:, i] = np.sqrt(se[:-1] * se[1:])
        sub_dE[:, i] = se[1:] - se[:-1]
    E_flat = sub_E.T.reshape(-1)  # (180,) grouped by bin
    dE_flat = sub_dE.T.reshape(-1)  # (180,)

    # Load all 7 site fluxes interpolated onto 180 sub-energies
    flux_180 = {e: interp_flux_180(scan.load_flux(EXP_CFG[e]["flux"]), E_flat) for e in exps}

    # Precompute exact nonperturbative P0 and dP at 180 sub-energies using FIXED 16-pt CMB-split cache
    prem16 = np.load(ROOT / "data/prem_paths_split_16.npz")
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
            dP_s = cp.asnumpy(
                rega.eval_batch_ncz_gpu(lats, lons, prem16, 16, Hvac_r, Hvac_i, tables, gobj, ie_start=0)
            )
            cp.cuda.Stream.null.synchronize()
            dP_180[gname][:, :, :, :, idx_e] = dP_s
        print(f"  [16-pt] sub-energy slice {s + 1}/{n_sub} done ({time.time() - t0:.1f}s)", flush=True)

    # Precompute angular & exact-threshold energy migration matrices for each facility
    mig_cache = {}
    for e in exps:
        cfg = EXP_CFG[e]
        mig_cache[e] = {
            "mZ": migZ_uniform(cfg["sigZ"]),
            "mE_e": migE_exact(cfg["sigE"]["e"], E_flat, cfg["eth"]),
            "mE_mu": migE_exact(cfg["sigE"]["mu"], E_flat, cfg["eth"]),
        }

    result = dict(
        source=SOURCE,
        true_energy_bin_edges_GeV=EDGES.tolist(),
        sigma_over_E_1e38_scaled_cm2_per_GeV_per_nucleon_nu_antinu=RATIOS.tolist(),
        method="Binwise constant sigma/E for e and mu CC, linear proxy outside [2,12) GeV. Central values only.",
        facilities=exps,
        n_cz=16,
        n_sub_E=6,
        super_k=EXP_CFG["Super-K"],
    )
    for name, fn in [("linear", xcc_linear), ("minerva", minerva)]:
        r0, dr = [], []
        for i, e in enumerate(exps):
            a, b = build_facility_rates(
                e, dP_180["semucb_weighted"][i], mig_cache, flux_180, E_flat, dE_flat, P0_180, fn
            )
            r0.extend(a)
            dr.extend(b)
        q = profile_poisson_lr(r0, dr, [0, 1], np.ones(5))
        result[name] = dict(llsvp_q2_dchi2_yr=q, T3sigma_yr=C_3SIG[2] / q, prem_events_yr=float(np.sum(r0)))
    ref = json.loads((ROOT / "results/semucb_8fac_results.json").read_text())["joint_7fac_upgrade"]
    assert exps == ref["facilities"]
    np.testing.assert_allclose(
        result["linear"]["llsvp_q2_dchi2_yr"], ref["llsvp_q2"]["dchi2_yr"], rtol=1e-6, atol=0
    )
    result["relative_change_pct"] = {
        key: 100 * (val / result["linear"][key] - 1) for key, val in result["minerva"].items()
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    (ROOT / "results/cc_check.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
