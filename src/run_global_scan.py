#!/usr/bin/env python3
"""Reproduce the full-globe 1.0 deg x 1.0 deg (181 x 360 = 65,160 sites)
heterogeneous CPU+GPU siting scan, 19 candidate/existing site evaluations,
single-parameter detector sweeps, and detector archetype roadmap at CMB-split
16 x 16 quadrature.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time

import cupy as cp
import numpy as np

from detector_model import (
    C_3SIG,
    COL_AB,
    DATA_DIR,
    E_AN,
    EXP_TABLE,
    MT,
    NA_PER_G,
    RESULTS_DIR,
    SEC_PER_YR,
    dE_AN,
    dOMEGA,
    eval_detector,
    group_from_F,
    load_daemon_flux,
    migration_E,
    migration_Z,
    xcc,
)
from earth_model_3d import build_and_cache
from exact_propagator_gpu import (
    ExactCPUGrid,
    ExactGPUGrid,
    build_cpu_tables,
    build_prem_tables_ncz,
    eval_batch_ncz_cpu,
    eval_batch_ncz_gpu,
)


def main():
    t_start = time.time()
    n_cz = 16
    prem_npz = np.load(DATA_DIR / f"prem_paths_split_{n_cz}.npz")
    P0 = np.load(DATA_DIR / "pbase_refined.npz")["P0_FINE"]
    tmpl_npz = build_and_cache(force=False)

    Hvac_r, Hvac_i, tables = build_prem_tables_ncz(prem_npz, n_cz)
    Hvr_cpu, Hvi_cpu, tabs_cpu = build_cpu_tables(Hvac_r, Hvac_i, tables)

    grid_sem_gpu = ExactGPUGrid(tmpl_npz["semucb_depth"], tmpl_npz["semucb_lat"], tmpl_npz["semucb_lon"], tmpl_npz["semucb_templates"])
    grid_s40_gpu = ExactGPUGrid(tmpl_npz["s40rts_depth"], tmpl_npz["s40rts_lat"], tmpl_npz["s40rts_lon"], tmpl_npz["s40rts_templates"][:2])
    grid_sem_cpu = ExactCPUGrid(tmpl_npz["semucb_depth"], tmpl_npz["semucb_lat"], tmpl_npz["semucb_lon"], tmpl_npz["semucb_templates"])
    grid_s40_cpu = ExactCPUGrid(tmpl_npz["s40rts_depth"], tmpl_npz["s40rts_lat"], tmpl_npz["s40rts_lon"], tmpl_npz["s40rts_templates"][:2])

    flux_mid = load_daemon_flux("KM3NeT-ORCA")
    flux_eq = load_daemon_flux("INO-ICAL")
    flux_pol = load_daemon_flux("IceCube-DeepCore")

    def prep_det_ops(thresh, sigE, sigZ):
        mE_map = {0: migration_E(sigE[0]), 1: migration_E(sigE[1])} if isinstance(sigE, tuple) else {0: migration_E(sigE), 1: migration_E(sigE)}
        mZ = migration_Z(sigZ)
        keep = E_AN >= thresh
        K_const = (1.0 * MT) * 0.80 * NA_PER_G * dOMEGA * dE_AN
        R0 = np.zeros((2, 10, 12, 30))
        w_raw = np.zeros((2, 10, 30, 2, 2, 2))
        for col, alpha, nb in COL_AB:
            sig = xcc(E_AN, bool(nb))
            Phi = flux_mid[:, 0, :, col]
            w = K_const[None, :] * Phi * sig[None, :]
            for isam, beta in [(0, 0), (1, 1)]:
                R0[isam] += (w * P0[nb, :, :, alpha, beta])[:, None, :]
                w_raw[isam, :, :, nb, alpha, beta] += w
        N0 = np.zeros_like(R0)
        for isam in range(2):
            x0 = np.tensordot(mZ, R0[isam], axes=(1, 0))
            N0[isam] = np.moveaxis(np.tensordot(mE_map[isam], x0, axes=(1, 2)), 0, 2)
        N0 = N0[..., keep]
        invN0_np = np.where(N0 > 0, 1.0 / np.maximum(N0, 1e-300), 0.0) * SEC_PER_YR
        mE_k = np.stack([mE_map[0][keep, :], mE_map[1][keep, :]], axis=0)
        ops_cpu = (w_raw, mZ, mE_k, invN0_np)
        ops_gpu = (
            cp.asarray(w_raw, dtype=cp.float64),
            cp.asarray(mZ, dtype=cp.float64),
            cp.asarray(mE_k, dtype=cp.float64),
            cp.asarray(invN0_np, dtype=cp.float64),
        )
        return ops_gpu, ops_cpu

    ops_next_gpu, ops_next_cpu = prep_det_ops(1.0, 0.12, 5.0)
    ops_orca_gpu, ops_orca_cpu = prep_det_ops(2.0, (0.275, 0.30), 7.5)

    def fisher_gpu(dP_gpu, ops):
        w_raw, mZ, mE_k, invN0 = ops
        R = cp.einsum("mkzpenab,szenab->mkszpe", dP_gpu, w_raw)
        N_z = cp.einsum("rz,mkszpe->mksrpe", mZ, R)
        N = cp.einsum("sqe,mksrpe->mksrpq", mE_k, N_z)
        return cp.einsum("misrpq,mjsrpq,srpq->mij", N, N, invN0)

    def fisher_cpu(dP_np, ops):
        w_raw, mZ, mE_k, invN0 = ops
        R = np.einsum("mkzpenab,szenab->mkszpe", dP_np, w_raw, optimize=True)
        N_z = np.einsum("rz,mkszpe->mksrpe", mZ, R, optimize=True)
        N = np.einsum("sqe,mksrpe->mksrpq", mE_k, N_z, optimize=True)
        return np.einsum("misrpq,mjsrpq,srpq->mij", N, N, invN0, optimize=True)

    # Full-globe 1 deg x 1 deg grid: 181 latitudes in [-90, +90] x 360 longitudes in [-180, +180)
    ie_start_scan = 4
    lat_grid = np.arange(-90.0, 90.1, 1.0)
    lon_grid = np.arange(-180.0, 179.5, 1.0)
    all_lats = np.repeat(lat_grid, len(lon_grid))
    all_lons = np.tile(lon_grid, len(lat_grid))
    n_total = len(all_lats)
    chunk_size = 180

    F_sem_next = np.zeros((n_total, 6, 6), dtype=np.float64)
    F_sem_orca = np.zeros((n_total, 5, 5), dtype=np.float64)
    F_s40_next = np.zeros((n_total, 2, 2), dtype=np.float64)

    q_jobs: queue.Queue = queue.Queue()
    for b0 in range(0, n_total, chunk_size):
        q_jobs.put((b0, min(b0 + chunk_size, n_total)))
    n_chunks = q_jobs.qsize()

    lock = threading.Lock()
    stats = {"done_sites": 0, "done_chunks": 0, "gpu_chunks": 0, "cpu_chunks": 0, "err": None}
    t2 = time.time()

    def report(worker_name, b0, b1):
        with lock:
            stats["done_chunks"] += 1
            stats["done_sites"] += (b1 - b0)
            stats[f"{worker_name}_chunks"] += 1
            dc = stats["done_chunks"]
            ds = stats["done_sites"]
            if dc % 20 == 0 or dc == n_chunks:
                el = time.time() - t2
                rate = ds / max(el, 1e-6)
                eta = (n_total - ds) / max(rate, 1e-6)
                print(
                    f"  [CPU+GPU 1 deg] {ds:5d}/{n_total} sites ({100*ds/n_total:5.1f}%) | "
                    f"GPU={stats['gpu_chunks']} CPU={stats['cpu_chunks']} | "
                    f"{rate:4.1f} sites/s | elapsed {el:.0f}s, ETA {eta:.0f}s",
                    flush=True,
                )

    def gpu_worker():
        try:
            cp.cuda.Device(0).use()
            while True:
                try:
                    b0, b1 = q_jobs.get_nowait()
                except queue.Empty:
                    return
                dP_s = eval_batch_ncz_gpu(all_lats[b0:b1], all_lons[b0:b1], prem_npz, n_cz, Hvac_r, Hvac_i, tables, grid_sem_gpu, ie_start=ie_start_scan)
                dP_4 = eval_batch_ncz_gpu(all_lats[b0:b1], all_lons[b0:b1], prem_npz, n_cz, Hvac_r, Hvac_i, tables, grid_s40_gpu, ie_start=ie_start_scan)
                F_sem_next[b0:b1] = cp.asnumpy(fisher_gpu(dP_s, ops_next_gpu))
                F_sem_orca[b0:b1] = cp.asnumpy(fisher_gpu(dP_s[:, :5], ops_orca_gpu))
                F_s40_next[b0:b1] = cp.asnumpy(fisher_gpu(dP_4, ops_next_gpu))
                report("gpu", b0, b1)
                q_jobs.task_done()
        except Exception as exc:
            with lock:
                stats["err"] = f"GPU worker error: {exc!r}"

    def cpu_worker():
        try:
            while True:
                try:
                    b0, b1 = q_jobs.get_nowait()
                except queue.Empty:
                    return
                dP_s = eval_batch_ncz_cpu(all_lats[b0:b1], all_lons[b0:b1], prem_npz, n_cz, Hvr_cpu, Hvi_cpu, tabs_cpu, grid_sem_cpu, ie_start=ie_start_scan)
                dP_4 = eval_batch_ncz_cpu(all_lats[b0:b1], all_lons[b0:b1], prem_npz, n_cz, Hvr_cpu, Hvi_cpu, tabs_cpu, grid_s40_cpu, ie_start=ie_start_scan)
                F_sem_next[b0:b1] = fisher_cpu(dP_s, ops_next_cpu)
                F_sem_orca[b0:b1] = fisher_cpu(dP_s[:, :5], ops_orca_cpu)
                F_s40_next[b0:b1] = fisher_cpu(dP_4, ops_next_cpu)
                report("cpu", b0, b1)
                q_jobs.task_done()
        except Exception as exc:
            with lock:
                stats["err"] = f"CPU worker error: {exc!r}"

    print(f"[Global Scan] {len(lat_grid)} x {len(lon_grid)} = {n_total:,} sites (OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'auto')})", flush=True)
    th_gpu = threading.Thread(target=gpu_worker, name="GPU")
    th_cpu = threading.Thread(target=cpu_worker, name="CPU")
    th_gpu.start()
    th_cpu.start()
    th_gpu.join()
    th_cpu.join()
    if stats["err"]:
        raise RuntimeError(stats["err"])

    nlat, nlon = len(lat_grid), len(lon_grid)
    grid_tuzo = F_sem_next[:, 0, 0].reshape(nlat, nlon)
    grid_jason = F_sem_next[:, 1, 1].reshape(nlat, nlon)
    grid_llsvp = np.array([group_from_F(F_sem_next[k, :5, :5], [0, 1], 5) for k in range(n_total)]).reshape(nlat, nlon)
    grid_plume = np.array([group_from_F(F_sem_next[k, :5, :5], [2, 3, 4], 5) for k in range(n_total)]).reshape(nlat, nlon)
    grid_all13 = F_sem_next[:, 5, 5].reshape(nlat, nlon)
    grid_llsvp_orca = np.array([group_from_F(F_sem_orca[k], [0, 1], 5) for k in range(n_total)]).reshape(nlat, nlon)
    s40_tuzo = F_s40_next[:, 0, 0].reshape(nlat, nlon)
    s40_jason = F_s40_next[:, 1, 1].reshape(nlat, nlon)
    s40_llsvp = np.array([group_from_F(F_s40_next[k], [0, 1], 2) for k in range(n_total)]).reshape(nlat, nlon)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RESULTS_DIR / "semucb_global_grids.npz",
        lat_grid=lat_grid, lon_grid=lon_grid,
        grid_tuzo=grid_tuzo, grid_jason=grid_jason, grid_llsvp=grid_llsvp,
        grid_plume=grid_plume, grid_all13=grid_all13, grid_llsvp_orca=grid_llsvp_orca,
        s40_tuzo=s40_tuzo, s40_jason=s40_jason, s40_llsvp=s40_llsvp,
    )

    etopo = np.load(DATA_DIR / "etopo1_1deg.npz")
    elev = etopo["elevation_m"]
    ocean_mask = (elev <= -2500.0) & (elev >= -4500.0)
    ocean_4km = (elev <= -2500.0) & (elev >= -4000.0)
    pa_mask = ocean_mask & ((lon_grid[None, :] < -70) | (lon_grid[None, :] > 110))

    iy_ll, ix_ll = np.unravel_index(int(np.argmax(grid_llsvp)), grid_llsvp.shape)
    iy_io, ix_io = np.unravel_index(int(np.argmax(np.where(ocean_mask, grid_llsvp, -1.0))), grid_llsvp.shape)
    iy_4k, ix_4k = np.unravel_index(int(np.argmax(np.where(ocean_4km, grid_llsvp, -1.0))), grid_llsvp.shape)
    iy_40, ix_40 = np.unravel_index(int(np.argmax(np.where(ocean_mask, s40_llsvp, -1.0))), s40_llsvp.shape)
    iy_pa, ix_pa = np.unravel_index(int(np.argmax(np.where(pa_mask, grid_llsvp, -1.0))), grid_llsvp.shape)
    iy_p3, ix_p3 = np.unravel_index(int(np.argmax(np.where(ocean_mask, grid_plume, -1.0))), grid_plume.shape)
    iy_13, ix_13 = np.unravel_index(int(np.argmax(np.where(ocean_mask, grid_all13, -1.0))), grid_all13.shape)

    cand_sites = {
        "Global_SEMUCB_Peak":    (float(lat_grid[iy_ll]), float(lon_grid[ix_ll])),
        "Deep_IO_LLSVP_Peak":    (float(lat_grid[iy_io]), float(lon_grid[ix_io])),
        "Deep_IO_4km_Cap":       (float(lat_grid[iy_4k]), float(lon_grid[ix_4k])),
        "Global_S40RTS_Peak":    (float(lat_grid[iy_40]), float(lon_grid[ix_40])),
        "Pacific_LLSVP_Peak":    (float(lat_grid[iy_pa]), float(lon_grid[ix_pa])),
        "W_Indian_Ocean_Somali": (9.0, 52.0),
        "SW_Indian_Ocean":       (-28.0, 65.0),
        "Eq_W_Indian_Ocean":     (0.0, 60.0),
        "East_Africa_land":      (10.0, 42.0),
        "South_Atlantic":        (-35.0, -25.0),
        "SW_Pacific_SOcean":     (-55.0, -172.0),
        "East_Pacific":          (-15.0, -115.0),
        "Plume3_Peak":           (float(lat_grid[iy_p3]), float(lon_grid[ix_p3])),
        "Plume13_Peak":          (float(lat_grid[iy_13]), float(lon_grid[ix_13])),
        "ORCA_site":             (EXP_TABLE["ORCA"]["lat"], EXP_TABLE["ORCA"]["lon"]),
        "SouthPole_site":        (EXP_TABLE["DeepCore"]["lat"], EXP_TABLE["DeepCore"]["lon"]),
        "HyperK_site":           (EXP_TABLE["Hyper-K"]["lat"], EXP_TABLE["Hyper-K"]["lon"]),
        "DUNE_site":             (EXP_TABLE["DUNE"]["lat"], EXP_TABLE["DUNE"]["lon"]),
        "INO_site":              (EXP_TABLE["INO-ICAL"]["lat"], EXP_TABLE["INO-ICAL"]["lon"]),
        "ESSnuSB_site":          (EXP_TABLE["ESSnuSB"]["lat"], EXP_TABLE["ESSnuSB"]["lon"]),
    }
    cnames = list(cand_sites.keys())
    clats = [cand_sites[k][0] for k in cnames]
    clons = [cand_sites[k][1] for k in cnames]
    dP_c_sem = cp.asnumpy(eval_batch_ncz_gpu(clats, clons, prem_npz, n_cz, Hvac_r, Hvac_i, tables, grid_sem_gpu, ie_start=0))
    dP_c_s40 = cp.asnumpy(eval_batch_ncz_gpu(clats, clons, prem_npz, n_cz, Hvac_r, Hvac_i, tables, grid_s40_gpu, ie_start=0))
    cp.cuda.Stream.null.synchronize()
    dP_sem_c = {k: dP_c_sem[i] for i, k in enumerate(cnames)}
    dP_s40_c = {k: dP_c_s40[i] for i, k in enumerate(cnames)}

    mE_next = migration_E(0.12)
    mZ_next = migration_Z(5.0)
    mE_orca = {"e-like": migration_E(0.275), "mu-like": migration_E(0.30)}
    mZ_orca = migration_Z(7.5)

    special_summary = {}
    for k in cnames:
        la, lo = cand_sites[k]
        r_mid = eval_detector(P0, dP_sem_c[k], flux_mid, eff=0.80, thresh=1.0, mE=mE_next, mZ=mZ_next, mode="e+mu")
        r_eq = eval_detector(P0, dP_sem_c[k], flux_eq, eff=0.80, thresh=1.0, mE=mE_next, mZ=mZ_next, mode="e+mu")
        r_pol = eval_detector(P0, dP_sem_c[k], flux_pol, eff=0.80, thresh=1.0, mE=mE_next, mZ=mZ_next, mode="e+mu")
        r_orca = eval_detector(P0, dP_sem_c[k], flux_mid, eff=0.80, thresh=2.0, mE=mE_orca, mZ=mZ_orca, mode="e+mu")
        r_s40 = eval_detector(P0, dP_s40_c[k], flux_mid, eff=0.80, thresh=1.0, mE=mE_next, mZ=mZ_next, mode="e+mu")
        special_summary[k] = {
            "lat": la, "lon": lo, "nextgen_mid": r_mid,
            "nextgen_eq_llsvp": r_eq["llsvp_group"],
            "nextgen_pol_llsvp": r_pol["llsvp_group"],
            "orca_class_mid_llsvp": r_orca["llsvp_group"],
            "s40rts_nextgen_mid_llsvp": r_s40["llsvp_group"],
        }

    opt_ll_site = "Deep_IO_LLSVP_Peak"
    opt_pac_site = "Pacific_LLSVP_Peak"
    opt_pl3_site = "Plume3_Peak"
    opt_pl13_site = "Plume13_Peak"
    dP_opt = dP_sem_c[opt_ll_site]
    opt_flux = flux_eq if abs(cand_sites[opt_ll_site][0]) < 20.0 else flux_mid

    lever_thresh = {str(eth): eval_detector(P0, dP_opt, opt_flux, eff=0.80, thresh=eth, mE=mE_next, mZ=mZ_next, mode="e+mu")["llsvp_group"]
                    for eth in [0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]}
    lever_sigE = {str(int(round(se * 100))): eval_detector(P0, dP_opt, opt_flux, eff=0.80, thresh=1.0, mE=migration_E(se), mZ=mZ_next, mode="e+mu")["llsvp_group"]
                  for se in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]}
    lever_sigZ = {str(sz): eval_detector(P0, dP_opt, opt_flux, eff=0.80, thresh=1.0, mE=mE_next, mZ=migration_Z(sz), mode="e+mu")["llsvp_group"]
                  for sz in [0.0, 1.0, 2.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0]}
    lever_mode = {md: eval_detector(P0, dP_opt, opt_flux, eff=0.80, thresh=1.0, mE=mE_next, mZ=mZ_next, mode=md)["llsvp_group"]
                  for md in ["mu_only", "e_only", "e+mu", "mu_cid", "e+mu_cid", "full_cid"]}

    archetypes = {
        "ORCA_class_at_ORCA":        dict(dP=dP_sem_c["ORCA_site"],     flux=flux_mid, eff=0.80, thresh=2.0, sigE=(0.275, 0.30), sigZ=7.5, mode="e+mu"),
        "ORCA_class_at_OptSite":     dict(dP=dP_opt,                    flux=opt_flux, eff=0.80, thresh=2.0, sigE=(0.275, 0.30), sigZ=7.5, mode="e+mu"),
        "NextGen_Water_at_ORCA":     dict(dP=dP_sem_c["ORCA_site"],     flux=flux_mid, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
        "NextGen_Ice_at_SouthPole":  dict(dP=dP_sem_c["SouthPole_site"],flux=flux_pol, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
        "NextGen_Water_at_SWPac":    dict(dP=dP_sem_c[opt_pac_site],    flux=flux_mid, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
        "NextGen_Water_at_OptSite":  dict(dP=dP_opt,                    flux=opt_flux, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
        "HighRes_CID_at_OptSite":    dict(dP=dP_opt,                    flux=opt_flux, eff=0.85, thresh=1.0, sigE=0.10, sigZ=2.0, mode="full_cid"),
        "Ideal_0res_CID_at_OptSite": dict(dP=dP_opt,                    flux=opt_flux, eff=1.00, thresh=0.3, sigE=0.0,  sigZ=0.0, mode="full_cid"),
        "NextGen_Water_at_PlumeOpt": dict(dP=dP_sem_c[opt_pl3_site],    flux=flux_eq,  eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
        "HighRes_CID_at_PlumeOpt":   dict(dP=dP_sem_c[opt_pl3_site],    flux=flux_eq,  eff=0.85, thresh=1.0, sigE=0.10, sigZ=2.0, mode="full_cid"),
        "NextGen_Water_at_13Plume":  dict(dP=dP_sem_c[opt_pl13_site],   flux=flux_mid, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"),
        "HighRes_CID_at_13Plume":    dict(dP=dP_sem_c[opt_pl13_site],   flux=flux_mid, eff=0.85, thresh=1.0, sigE=0.10, sigZ=2.0, mode="full_cid"),
    }
    arch_out = {}
    for aname, cfg in archetypes.items():
        mE_cfg = {"e-like": migration_E(cfg["sigE"][0]), "mu-like": migration_E(cfg["sigE"][1])} if isinstance(cfg["sigE"], tuple) else migration_E(cfg["sigE"])
        r = eval_detector(P0, cfg["dP"], cfg["flux"], eff=cfg["eff"], thresh=cfg["thresh"],
                          mE=mE_cfg, mZ=migration_Z(cfg["sigZ"]), mode=cfg["mode"])
        tuzo, jason, ll, pl = r["single"][0], r["single"][1], r["llsvp_group"], r["plume_group"]
        best_sp, all13 = max(r["single"][2:5]), r["all13_plumes"]
        arch_out[aname] = {
            "dchi2_Mt_yr": {"tuzo": tuzo, "jason": jason, "llsvp_group": ll, "plume_group": pl,
                            "best_single_plume": best_sp, "all13_plumes": all13, "all5_group": r["all5_group"]},
            "Mton_yr_3sigma": {
                "tuzo_q1": C_3SIG[1] / tuzo if tuzo > 0 else float("inf"),
                "jason_q1": C_3SIG[1] / jason if jason > 0 else float("inf"),
                "llsvp_q2": C_3SIG[2] / ll if ll > 0 else float("inf"),
                "best_plume_q1": C_3SIG[1] / best_sp if best_sp > 0 else float("inf"),
                "plumes_q3": C_3SIG[3] / pl if pl > 0 else float("inf"),
                "all13_plumes_q1": C_3SIG[1] / all13 if all13 > 0 else float("inf"),
            },
            "e_bands_llsvp": r["e_bands_llsvp"], "z_bands_llsvp": r["z_bands_llsvp"], "events_Mt_yr": r["events_yr"],
        }

    F_io = np.array(special_summary[opt_ll_site]["nextgen_mid"]["F_matrix"])[:5, :5]
    F_pa = np.array(special_summary[opt_pac_site]["nextgen_mid"]["F_matrix"])[:5, :5]
    F_dual = 0.5 * F_io + 0.5 * F_pa
    dual_ll = group_from_F(F_dual, [0, 1], 5)

    payload = {
        "quadrature": "16_CMBsplit_x_16_exact_OscProb_CPU_GPU",
        "grid_shape": [int(nlat), int(nlon)],
        "grid_n_sites": int(n_total),
        "grid_spacing_deg": 1.0,
        "global_llsvp_coords": [float(lat_grid[iy_ll]), float(lon_grid[ix_ll])],
        "best_llsvp_site": opt_ll_site,
        "best_llsvp_coords": list(cand_sites[opt_ll_site]),
        "best_pacific_site": opt_pac_site,
        "best_pacific_coords": list(cand_sites[opt_pac_site]),
        "best_plume3_site": opt_pl3_site,
        "best_plume3_coords": list(cand_sites[opt_pl3_site]),
        "best_plume13_site": opt_pl13_site,
        "best_plume13_coords": list(cand_sites[opt_pl13_site]),
        "thresholds_3sigma": C_3SIG,
        "special_sites": special_summary,
        "levers": {"threshold_GeV": lever_thresh, "sigE_pct": lever_sigE, "sigZ_deg": lever_sigZ, "mode": lever_mode},
        "archetypes": arch_out,
        "dual_site_50_50": {
            "sites": [opt_ll_site, opt_pac_site],
            "llsvp_dchi2_Mt_yr": dual_ll,
            "Mton_yr_3sigma_llsvp_q2": C_3SIG[2] / dual_ll,
            "tuzo_dchi2_Mt_yr": float(F_dual[0, 0]),
            "jason_dchi2_Mt_yr": float(F_dual[1, 1]),
        },
    }
    with open(RESULTS_DIR / "semucb_roadmap_results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Completed full-globe {n_total:,}-site scan and roadmap in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
