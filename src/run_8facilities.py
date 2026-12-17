#!/usr/bin/env python3
"""Reproduce the 8-facility profiled Poisson likelihood-ratio chi^2 sensitivity
table across SEMUCB-WM1 (weighted & uniform) and S40RTS (weighted & uniform)
at CMB-split 16 x 16 quadrature.
"""
from __future__ import annotations

import json
import time

import cupy as cp
import numpy as np

from detector_model import (
    C_3SIG,
    DATA_DIR,
    EXP_TABLE,
    RESULTS_DIR,
    build_reconstructed_rates,
    exact_poisson_deviance,
)
from earth_model_3d import build_and_cache
from exact_propagator_gpu import ExactGPUGrid, build_prem_tables_ncz, eval_batch_ncz_gpu


def main():
    t0 = time.time()
    n_cz = 16
    prem_npz = np.load(DATA_DIR / f"prem_paths_split_{n_cz}.npz")
    P0 = np.load(DATA_DIR / "pbase_refined.npz")["P0_FINE"]
    tmpl_npz = build_and_cache(force=False)

    Hvac_r, Hvac_i, tables = build_prem_tables_ncz(prem_npz, n_cz)

    grid_sem_w = ExactGPUGrid(tmpl_npz["semucb_depth"], tmpl_npz["semucb_lat"], tmpl_npz["semucb_lon"], tmpl_npz["semucb_templates"])
    grid_sem_u = ExactGPUGrid(tmpl_npz["semucb_depth"], tmpl_npz["semucb_lat"], tmpl_npz["semucb_lon"], tmpl_npz["semucb_llsvp_unif"])
    grid_s40 = ExactGPUGrid(tmpl_npz["s40rts_depth"], tmpl_npz["s40rts_lat"], tmpl_npz["s40rts_lon"], tmpl_npz["s40rts_templates"])

    names = list(EXP_TABLE.keys())
    lats = [EXP_TABLE[k]["lat"] for k in names]
    lons = [EXP_TABLE[k]["lon"] for k in names]

    dP_sem_w = cp.asnumpy(eval_batch_ncz_gpu(lats, lons, prem_npz, n_cz, Hvac_r, Hvac_i, tables, grid_sem_w, ie_start=0))
    dP_sem_u = cp.asnumpy(eval_batch_ncz_gpu(lats, lons, prem_npz, n_cz, Hvac_r, Hvac_i, tables, grid_sem_u, ie_start=0))
    dP_s40 = cp.asnumpy(eval_batch_ncz_gpu(lats, lons, prem_npz, n_cz, Hvac_r, Hvac_i, tables, grid_s40, ie_start=0))
    cp.cuda.Stream.null.synchronize()

    r0_all, rc_sem5_all, rc_sem13_all, rc_semu_all, rc_s40w_all, rc_s40u_all = [], [], [], [], [], []
    per_fac = {}
    f5_one, f2_one, f1_one = np.ones(5), np.ones(2), np.ones(1)
    names5 = ["tuzo", "jason", "hawaii", "iceland", "afar"]

    for i, nm in enumerate(names):
        cfg = EXP_TABLE[nm]
        r0, rc_w = build_reconstructed_rates(P0, dP_sem_w[i], cfg)
        _, rc_u = build_reconstructed_rates(P0, dP_sem_u[i], cfg)
        _, rc_4 = build_reconstructed_rates(P0, dP_s40[i], cfg)

        rc5 = rc_w[:, :5]
        rc13 = rc_w[:, 5:6]
        rc4w = rc_4[:, :2]
        rc4u = rc_4[:, 2:4]

        r0_all.append(r0)
        rc_sem5_all.append(rc5)
        rc_sem13_all.append(rc13)
        rc_semu_all.append(rc_u)
        rc_s40w_all.append(rc4w)
        rc_s40u_all.append(rc4u)

        single = {}
        for k, tk in enumerate(names5):
            f_inj = np.zeros(5)
            f_inj[k] = 1.0
            dc = exact_poisson_deviance([r0], [rc5], f_inj, [k])
            single[tk] = {"dchi2_yr": dc, "T3sigma_yr": C_3SIG[1] / dc if dc > 0 else float("inf")}
        dc13 = exact_poisson_deviance([r0], [rc13], f1_one, [0])
        single["all13_plumes"] = {"dchi2_yr": dc13, "T3sigma_yr": C_3SIG[1] / dc13 if dc13 > 0 else float("inf")}

        dc_ll = exact_poisson_deviance([r0], [rc5], f5_one, [0, 1])
        dc_pl = exact_poisson_deviance([r0], [rc5], f5_one, [2, 3, 4])
        dc_a5 = exact_poisson_deviance([r0], [rc5], f5_one, [0, 1, 2, 3, 4])
        dc_su = exact_poisson_deviance([r0], [rc_u], f2_one, [0, 1])
        dc_4w = exact_poisson_deviance([r0], [rc4w], f2_one, [0, 1])
        dc_4u = exact_poisson_deviance([r0], [rc4u], f2_one, [0, 1])

        per_fac[nm] = {
            "events_yr": float(np.sum(r0)),
            "single": single,
            "llsvp_q2": {"dchi2_yr": dc_ll, "T3sigma_yr": C_3SIG[2] / dc_ll},
            "plumes_q3": {"dchi2_yr": dc_pl, "T3sigma_yr": C_3SIG[3] / dc_pl},
            "all5_q5": {"dchi2_yr": dc_a5, "T3sigma_yr": C_3SIG[5] / dc_a5},
            "crosscheck_llsvp_q2_T3sigma": {
                "semucb_uniform": C_3SIG[2] / dc_su,
                "s40rts_weighted": C_3SIG[2] / dc_4w,
                "s40rts_uniform": C_3SIG[2] / dc_4u,
            },
        }

    per_fac = dict(sorted(per_fac.items(), key=lambda kv: kv[1]["llsvp_q2"]["T3sigma_yr"]))

    dc_j_ll = exact_poisson_deviance(r0_all, rc_sem5_all, f5_one, [0, 1])
    dc_j_pl = exact_poisson_deviance(r0_all, rc_sem5_all, f5_one, [2, 3, 4])
    dc_j_a5 = exact_poisson_deviance(r0_all, rc_sem5_all, f5_one, [0, 1, 2, 3, 4])
    dc_j_13 = exact_poisson_deviance(r0_all, rc_sem13_all, f1_one, [0])
    dc_j_su = exact_poisson_deviance(r0_all, rc_semu_all, f2_one, [0, 1])
    dc_j_4w = exact_poisson_deviance(r0_all, rc_s40w_all, f2_one, [0, 1])
    dc_j_4u = exact_poisson_deviance(r0_all, rc_s40u_all, f2_one, [0, 1])

    out_8fac = {
        "per_facility": per_fac,
        "joint_8fac": {
            "llsvp_q2": {"dchi2_yr": dc_j_ll, "T3sigma_yr": C_3SIG[2] / dc_j_ll},
            "plumes_q3": {"dchi2_yr": dc_j_pl, "T3sigma_yr": C_3SIG[3] / dc_j_pl},
            "all5_q5": {"dchi2_yr": dc_j_a5, "T3sigma_yr": C_3SIG[5] / dc_j_a5},
            "all13_plumes_q1": {"dchi2_yr": dc_j_13, "T3sigma_yr": C_3SIG[1] / dc_j_13},
            "crosscheck_llsvp_q2": {
                "semucb_uniform": {"dchi2_yr": dc_j_su, "T3sigma_yr": C_3SIG[2] / dc_j_su},
                "s40rts_weighted": {"dchi2_yr": dc_j_4w, "T3sigma_yr": C_3SIG[2] / dc_j_4w},
                "s40rts_uniform": {"dchi2_yr": dc_j_4u, "T3sigma_yr": C_3SIG[2] / dc_j_4u},
            },
        },
        "C_3sigma": {str(k): v for k, v in C_3SIG.items()},
        "quadrature": "16_CMBsplit_x_16",
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "semucb_8fac_results.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out_8fac, fh, indent=2)

    print(f"Saved {out_path} in {time.time() - t0:.1f}s")
    j = out_8fac["joint_8fac"]
    print(f"8-facility joint LLSVP (q=2): {j['llsvp_q2']['T3sigma_yr']:.3e} yr (S40RTS: {j['crosscheck_llsvp_q2']['s40rts_weighted']['T3sigma_yr']:.3e} yr)")


if __name__ == "__main__":
    main()
