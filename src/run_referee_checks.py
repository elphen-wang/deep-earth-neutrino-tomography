#!/usr/bin/env python3
"""Comprehensive GPU referee verification suite for deep-Earth neutrino tomography.

Runs six self-contained physical and numerical robustness checks using the exact
nonperturbative CuPy propagator:
  1. Radial-shell nuisance & zero-mean-per-shell (pure lateral) contrast tests
  2. Matched-response NO vs IO & CID isolation (no-CID / mu-CID / full-CID)
  3. Along-chord sub-stepping convergence (baseline vs ds_max = 50, 20 km)
  4. Azimuthal binning phase shift (0, 7.5, 15, 22.5 deg), 24-sector check,
     and full 2D (theta, phi) spherical angular migration
  5. Seismic model-mismatch cross-injection (SEMUCB <-> S40RTS) & Afar depth split
  6. Grid/matrix audits: single-site dual-province lower bound, optimal dual-site
     split curve, minimax SEMUCB/S40RTS site, 13-plume LLSVP profiling, and
     single- vs 5-template injection equivalence.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np
from scipy.stats import multivariate_normal, norm, qmc

THIS = Path(__file__).resolve()
ROOT = next((p for p in [THIS.parents[1], THIS.parents[2]] if (p / "scripts").exists() or (p / "src").exists()), THIS.parents[1])
if (ROOT / "scripts").exists():
    sys.path.insert(0, str(ROOT / "scripts"))
    import earth_model_3d as em3d
    import facilities_final as vc8
    import gpu_exact_oscprob as geo
    import run_exact_gpu_all as rega
    scan = vc8.scan
    DATA_DIR = ROOT / "outputs"
    OUT_DIR = ROOT / "outputs"
    ETOPO_PATH = ROOT / "data" / "etopo1_1deg.npz"
    if not ETOPO_PATH.exists():
        ETOPO_PATH = ROOT / "outputs" / "etopo1_1deg.npz"
    if not ETOPO_PATH.exists():
        ETOPO_PATH = next(ROOT.rglob("etopo1_1deg.npz"))
else:
    sys.path.insert(0, str(ROOT / "src"))
    import earth_model_3d as em3d
    import exact_propagator_gpu as rega
    import facilities as vc8
    import response as scan
    geo = scan.geo
    DATA_DIR = ROOT / "data"
    OUT_DIR = ROOT / "results"
    ETOPO_PATH = DATA_DIR / "etopo1_1deg.npz"

t0 = time.time()
E_EDGE = vc8.E_EDGE
MT = vc8.MT
NA_PER_G = vc8.NA_PER_G
SEC_PER_YR = vc8.SEC_PER_YR
dOMEGA = vc8.dOMEGA
COL_AB = vc8.COL_AB
C_3SIG = vc8.C_3SIG

# 6 sub-energies per bin (180 total), identical to roadmap.py & facilities.py
N_SUB = 6
sub_E = np.zeros((N_SUB, 30), dtype=np.float64)
sub_dE = np.zeros((N_SUB, 30), dtype=np.float64)
for i in range(30):
    se = np.geomspace(E_EDGE[i], E_EDGE[i + 1], N_SUB + 1)
    sub_E[:, i] = np.sqrt(se[:-1] * se[1:])
    sub_dE[:, i] = se[1:] - se[:-1]
E_FLAT = sub_E.T.reshape(-1)
dE_FLAT = sub_dE.T.reshape(-1)

PREM16_PATH = DATA_DIR / "prem_paths_split_16.npz"
prem16 = dict(np.load(PREM16_PATH))
CZ_W16 = prem16["CZ_W"].reshape(10, 16)

TMPL_PATH = OUT_DIR / "earth_model_3d_templates.npz"
if not TMPL_PATH.exists():
    TMPL_PATH = DATA_DIR / "earth_model_3d_templates.npz"
tmpl_npz = np.load(TMPL_PATH, allow_pickle=True)
sem_dep = tmpl_npz["semucb_depth"].astype(np.float64)
sem_lat = tmpl_npz["semucb_lat"].astype(np.float64)
sem_lon = tmpl_npz["semucb_lon"].astype(np.float64)
sem_tmpl = tmpl_npz["semucb_templates"].astype(np.float32)  # [6, nz, nlat, nlon]
s40_dep = tmpl_npz["s40rts_depth"].astype(np.float64)
s40_lat = tmpl_npz["s40rts_lat"].astype(np.float64)
s40_lon = tmpl_npz["s40rts_lon"].astype(np.float64)
s40_tmpl = tmpl_npz["s40rts_templates"].astype(np.float32)

EXP_CFG = {
    "ORCA": dict(lat=42.80, lon=6.03, mass=6.98, eff=0.80, eth=2.0, sigE={"e": 0.275, "mu": 0.30}, sigZ=7.5, cid=False, flux="KM3NeT-ORCA"),
    "Upgrade": dict(lat=-89.99, lon=0.0, mass=2.0, eff=0.70, eth=1.0, sigE={"e": 0.125, "mu": 0.125}, sigZ=7.5, cid=False, flux="IceCube-Upgrade"),
    "ESSnuSB": dict(lat=58.10, lon=15.10, mass=0.54, eff=0.80, eth=1.0, sigE={"e": (0.30, 0.10), "mu": (0.30, 0.10)}, sigZ=10.0, cid=False, flux="ESSnuSB"),
    "INO-ICAL": dict(lat=10.00, lon=77.30, mass=0.05, eff=0.85, eth=1.0, sigE={"e": 0.10, "mu": 0.10}, sigZ=1.0, cid=True, flux="INO-ICAL"),
    "Hyper-K": dict(lat=36.42, lon=137.31, mass=0.187, eff=0.80, eth=1.0, sigE={"e": 0.30, "mu": 0.30}, sigZ=20.0, cid=False, flux="Hyper-K(2027)"),
    "DUNE": dict(lat=44.35, lon=-103.79, mass=0.04, eff=0.85, eth=0.5, sigE={"e": 0.13, "mu": 0.175}, sigZ=7.5, cid=False, flux="DUNE"),
    "Super-K": dict(lat=36.42, lon=137.31, mass=0.0225, eff=0.80, eth=0.3, sigE={"e": 0.30, "mu": 0.30}, sigZ=20.0, cid=False, flux="Super-K"),
}
flux_orca = vc8.interp_flux_180(scan.load_flux("KM3NeT-ORCA"), E_FLAT)
FAC7_NAMES = ["ORCA", "Upgrade", "ESSnuSB", "INO-ICAL", "Hyper-K", "DUNE", "Super-K"]
FAC7_LATS = [EXP_CFG[k]["lat"] for k in FAC7_NAMES]
FAC7_LONS = [EXP_CFG[k]["lon"] for k in FAC7_NAMES]
flux_fac7 = {k: vc8.interp_flux_180(scan.load_flux(EXP_CFG[k]["flux"]), E_FLAT) for k in FAC7_NAMES}
mZ_cache = {sz: vc8.migZ_uniform(sz) for sz in [0.0, 1.0, 2.0, 5.0, 7.5, 10.0, 15.0, 20.0]}

CAND_SITES = [
    ("Somali_9N_52E", 9.0, 52.0),
    ("SWIO_28S_61E", -28.0, 61.0),
    ("SPac_58S_171W", -58.0, -171.0),
]


def build_pmns_custom(s12, s13, s23, dcp_deg):
    t12 = math.asin(math.sqrt(s12))
    t13 = math.asin(math.sqrt(s13))
    t23 = math.asin(math.sqrt(s23))
    c12, s12_ = math.cos(t12), math.sin(t12)
    c13, s13_ = math.cos(t13), math.sin(t13)
    c23, s23_ = math.cos(t23), math.sin(t23)
    ed = complex(math.cos(math.radians(dcp_deg)), math.sin(math.radians(dcp_deg)))
    edm = ed.conjugate()
    return np.array([
        [c12 * c13, s12_ * c13, s13_ * edm],
        [-s12_ * c23 - c12 * s23_ * s13_ * ed, c12 * c23 - s12_ * s23_ * s13_ * ed, s23_ * c13],
        [s12_ * s23_ - c12 * c23 * s13_ * ed, -c12 * s23_ - s12_ * c23 * s13_ * ed, c23 * c13],
    ], dtype=np.complex128)


K_GEV2EV = 1.0e9
K_KM2EV = 1.0 / 1.973269788e-10
K_NA = 6.022140857e23
K_K2 = 1.0e-3 * K_NA / (K_KM2EV ** 3)
K_GF = 1.1663787e-5
K_VAC_EXACT = K_KM2EV / (2.0 * K_GEV2EV)
K_MAT_EXACT = K_K2 * math.sqrt(2.0) * K_GF * K_KM2EV
KERN = geo if hasattr(geo, "_ensure_cuda_kernels") else rega


def build_prem_tables_custom(prem_d, n_cz, E_arr, s12=0.304, s13=0.0219, s23=0.514,
                             dcp_deg=0.0, dm21=7.53e-5, dm31=2.52e-3):
    """Exact PREM table builder allowing custom oscillation parameters and chord grids."""
    U = build_pmns_custom(s12, s13, s23, dcp_deg)
    M2 = np.diag([0.0, dm21, dm31]).astype(np.complex128)
    Hbase = U @ M2 @ U.conj().T
    Hbase_bar = Hbase.conj()
    K_VAC = K_VAC_EXACT
    K_MAT = K_MAT_EXACT

    Hvac_c = cp.empty((2, 30, 3, 3), dtype=cp.complex128)
    fac = cp.asarray(K_VAC / E_arr, dtype=cp.float64)[:, None, None]
    Hvac_c[0] = cp.asarray(Hbase, dtype=cp.complex128)[None, :, :] * fac
    Hvac_c[1] = cp.asarray(Hbase_bar, dtype=cp.complex128)[None, :, :] * fac
    Hvac_r = cp.ascontiguousarray(Hvac_c.real.reshape(2, 30, 9).transpose(0, 2, 1))
    Hvac_i = cp.ascontiguousarray(Hvac_c.imag.reshape(2, 30, 9).transpose(0, 2, 1))

    eye3 = cp.eye(3, dtype=cp.complex128)
    e00 = cp.zeros((3, 3), dtype=cp.complex128)
    e00[0, 0] = 1.0

    nseg_all = prem_d["nseg"].reshape(10, n_cz)
    L_all = prem_d["L"].reshape(10, n_cz, -1)
    s_mid_all = prem_d["s_mid"].reshape(10, n_cz, -1)
    rho_all = prem_d["rho"].reshape(10, n_cz, -1)
    zoa_all = prem_d["zoa"].reshape(10, n_cz, -1)

    tables = {}
    for iz in range(10):
        for ic in range(n_cz):
            ks = int(nseg_all[iz, ic])
            Lk = cp.asarray(L_all[iz, ic, :ks], dtype=cp.float64)
            smk = cp.asarray(s_mid_all[iz, ic, :ks], dtype=cp.float64)
            Vek = cp.asarray(K_MAT * rho_all[iz, ic, :ks] * zoa_all[iz, ic, :ks], dtype=cp.float64)
            U0_c = cp.empty((2, ks, 30, 3, 3), dtype=cp.complex128)
            F_c = cp.empty((2, ks, 30, 3, 3), dtype=cp.complex128)
            B_c = cp.empty((2, ks, 30, 3, 3), dtype=cp.complex128)
            P0_ic = np.zeros((2, 30, 4), dtype=np.float64)
            for nb, sgn in [(0, +1.0), (1, -1.0)]:
                H = Hvac_c[nb][None, :, :, :] + (sgn * Vek)[:, None, None, None] * e00[None, None, :, :]
                evals, evecs = cp.linalg.eigh(H)
                U_full = cp.einsum("keij,kej,kemj->keim", evecs, cp.exp(-1j * evals * Lk[:, None, None]), cp.conj(evecs))
                U0_c[nb] = U_full
                cur = cp.broadcast_to(eye3, (30, 3, 3)).copy()
                for k in range(ks):
                    F_c[nb, k] = cur
                    cur = cp.matmul(U_full[k], cur)
                S0 = cur
                cur = cp.broadcast_to(eye3, (30, 3, 3)).copy()
                for k in range(ks - 1, -1, -1):
                    B_c[nb, k] = cur
                    cur = cp.matmul(cur, U_full[k])
                P0_ic[nb] = cp.asnumpy(cp.abs(S0[:, :2, :2]) ** 2).transpose(0, 2, 1).reshape(30, 4)

            tables[(iz, ic)] = dict(
                ks=ks, L=Lk, sm=smk, Ve=Vek,
                U0_r=cp.ascontiguousarray(U0_c.real.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                U0_i=cp.ascontiguousarray(U0_c.imag.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                F_r=cp.ascontiguousarray(F_c.real.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                F_i=cp.ascontiguousarray(F_c.imag.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                B_r=cp.ascontiguousarray(B_c.real.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                B_i=cp.ascontiguousarray(B_c.imag.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                P0_sub=cp.ascontiguousarray(cp.asarray(P0_ic, dtype=cp.float64).transpose(0, 2, 1)),
            )
    cp.cuda.Stream.null.synchronize()
    return Hvac_r, Hvac_i, tables


def _eval_batch_12bins_gpu(lats, lons, prem_d, n_cz, Hvac_r, Hvac_i, tables, grid,
                           ph_centers_deg, sector_w_deg=30.0):
    """Exact 12-azimuth-bin GPU evaluator matching run_exact_gpu_all._KERNEL_PROP_FAST."""
    B = len(lats)
    K = grid.K
    CZ_SUB = prem_d["CZ_SUB"]
    CZ_W = prem_d["CZ_W"]
    offsets = ((np.arange(16) + 0.5) / 16.0 - 0.5) * sector_w_deg
    PH_SUB = np.asarray(ph_centers_deg, dtype=np.float64)[:, None] + offsets[None, :]
    ph_rad = cp.radians(cp.asarray(PH_SUB, dtype=cp.float64))
    sin_ph, cos_ph = cp.sin(ph_rad), cp.cos(ph_rad)

    lat_r = cp.radians(cp.asarray(lats, dtype=cp.float64))
    lon_r = cp.radians(cp.asarray(lons, dtype=cp.float64))
    cl, sl, co, so = cp.cos(lat_r), cp.sin(lat_r), cp.cos(lon_r), cp.sin(lon_r)
    up = cp.stack([cl * co, cl * so, sl], axis=-1)
    east = cp.stack([-so, co, cp.zeros_like(so)], axis=-1)
    north = cp.stack([-sl * co, -sl * so, cl], axis=-1)
    P_det = cp.ascontiguousarray(6368.0 * up)

    dP_all = cp.zeros((B, K, 10, 12, 30, 2, 2, 2), dtype=cp.float64)
    n_rays = B * 192
    blk = 256
    use_fast = hasattr(rega, "_KERNEL_PROP_FAST")
    if not use_fast:
        rega._ensure_cuda_kernels()

    for iz in range(10):
        dP_iz = cp.zeros((B, K, 12, 30, 2, 2, 2), dtype=cp.float64)
        for ic in range(n_cz):
            tab = tables[(iz, ic)]
            ks = tab["ks"]
            cosT = float(CZ_SUB[iz, ic])
            sinT = math.sqrt(max(0.0, 1.0 - cosT * cosT))
            w_dir = float(CZ_W[iz, ic]) / 16.0
            dv = cp.ascontiguousarray(
                sinT * (cos_ph[None, :, :, None] * north[:, None, None, :] + sin_ph[None, :, :, None] * east[:, None, None, :])
                - cosT * up[:, None, None, :]
            )
            df_buf = cp.empty((n_rays * K, ks), dtype=cp.float32)
            if use_fast:
                geo._KERNEL_LOOKUP(
                    ((n_rays * ks + blk - 1) // blk,), (blk,),
                    (n_rays, ks, K, grid.nz, grid.nlat, grid.nlon, grid.uniform_depth,
                     grid.d_min, grid.d_max, grid.dd, grid.depth, grid.lat0, grid.dlat,
                     grid.lon0, grid.dlon, grid.T_flat, P_det, dv, tab["sm"], df_buf),
                )
            else:
                rega._k_grid(
                    ((n_rays * ks + blk - 1) // blk,), (blk,),
                    (np.int32(n_rays), np.int32(ks), np.int32(K),
                     np.int32(grid.nz), np.int32(grid.nlat), np.int32(grid.nlon),
                     np.int32(grid.uniform_depth), np.float64(grid.d_min), np.float64(grid.d_max),
                     np.float64(grid.dd), grid.depth, np.float64(grid.lat0), np.float64(grid.dlat),
                     np.float64(grid.lon0), np.float64(grid.dlon), grid.T_flat, P_det, dv, tab["sm"], df_buf),
                )
            nz_mask = cp.abs(df_buf) >= 1e-6
            active_idx = cp.nonzero(cp.any(nz_mask, axis=1))[0]
            n_act = int(active_idx.size)
            if n_act == 0:
                continue
            act_df = cp.ascontiguousarray(df_buf[active_idx])
            act_nz = nz_mask[active_idx]
            k_start = cp.argmax(act_nz, axis=1).astype(cp.int32)
            k_end = (ks - 1 - cp.argmax(act_nz[:, ::-1], axis=1)).astype(cp.int32)
            ray_id = (active_idx // K).astype(cp.int32)
            ray_tmpl = (active_idx % K).astype(cp.int32)
            ray_site = (ray_id // 192).astype(cp.int32)
            ray_ip = ((ray_id % 192) // 16).astype(cp.int32)
            prop_k = rega._KERNEL_PROP_FAST if use_fast else rega._k_prop
            prop_k(
                ((n_act * 2 * 30 + blk - 1) // blk,), (blk,),
                (n_act, ks, 0, 30, ray_site, ray_tmpl, ray_ip, k_start, k_end, act_df,
                 tab["L"], tab["Ve"], Hvac_r, Hvac_i,
                 tab["U0_r"], tab["U0_i"], tab["F_r"], tab["F_i"],
                 tab["B_r"], tab["B_i"], tab["P0_sub"], w_dir, K, dP_iz),
            )
        dP_all[:, :, iz] = dP_iz
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(dP_all)


def eval_batch_az_gpu(lats, lons, prem_d, n_cz, Hvac_r, Hvac_i, tables, grid,
                      az_shift_deg=0.0, n_az_bins=12):
    """Exact GPU batch evaluation supporting arbitrary azimuth origin shift and 12 or 24 sectors
    (16 azimuth midpoints per sector: 192 rays for 12 sectors, 384 rays for 24 sectors)."""
    if n_az_bins == 12:
        ph_c = (np.arange(12) + 0.5) * 30.0 + az_shift_deg
        return _eval_batch_12bins_gpu(lats, lons, prem_d, n_cz, Hvac_r, Hvac_i, tables, grid, ph_c, 30.0)
    assert n_az_bins == 24
    ph_even = np.arange(0, 24, 2) * 15.0 + 7.5 + az_shift_deg
    ph_odd = np.arange(1, 24, 2) * 15.0 + 7.5 + az_shift_deg
    d_even = _eval_batch_12bins_gpu(lats, lons, prem_d, n_cz, Hvac_r, Hvac_i, tables, grid, ph_even, 15.0)
    d_odd = _eval_batch_12bins_gpu(lats, lons, prem_d, n_cz, Hvac_r, Hvac_i, tables, grid, ph_odd, 15.0)
    out = np.empty((len(lats), grid.K, 10, 24, 30, 2, 2, 2), dtype=np.float64)
    out[:, :, :, 0::2] = d_even
    out[:, :, :, 1::2] = d_odd
    return out


def fac_samples(cfg):
    """Exact facility sample definition matching facilities_final.py (INO-ICAL uses mu-/mu+ only)."""
    if cfg["cid"]:
        return [("mu-", 1, (0, 2), cfg["sigE"]["mu"]), ("mu+", 1, (1, 3), cfg["sigE"]["mu"])]
    return [("e", 0, (0, 1, 2, 3), cfg["sigE"]["e"]), ("mu", 1, (0, 1, 2, 3), cfg["sigE"]["mu"])]


def sample_spec(mode):
    e = [("e-like", 0, (0, 1, 2, 3))]
    mu = [("mu-like", 1, (0, 1, 2, 3))]
    e_cid = [("e-", 0, (0, 2)), ("e+", 0, (1, 3))]
    mu_cid = [("mu-", 1, (0, 2)), ("mu+", 1, (1, 3))]
    return {
        "e+mu": e + mu,
        "e+mu_cid": e + mu_cid,
        "full_cid": e_cid + mu_cid,
    }[mode]


def eval_fisher_site(P0_180, dP_site, flux, *, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0,
                     mode="e+mu", n_az_bins=12, remove_az_mean=False):
    """Compute exact Fisher matrix F[n_t, n_t] for one site (per Mt yr)."""
    samples = sample_spec(mode)
    n_t = dP_site.shape[0]
    mZ = mZ_cache[sigZ] if sigZ in mZ_cache else vc8.migZ_uniform(sigZ)
    dOmega_loc = 2.0 * np.pi / (10.0 * n_az_bins)
    K = (1.0 * MT) * eff * NA_PER_G * SEC_PER_YR * dOmega_loc * dE_FLAT
    F = np.zeros((n_t, n_t), dtype=np.float64)
    for lab, beta, cols in samples:
        mE = vc8.migE_exact(sigE, E_FLAT, thresh)
        r0_t = np.zeros((10, 180), dtype=np.float64)
        dr_t = np.zeros((n_t, 10, n_az_bins, 180), dtype=np.float64)
        for col, alpha, nb in COL_AB:
            if col not in cols:
                continue
            sig = vc8.xcc_linear(E_FLAT, bool(nb))
            w = K[None, :] * flux[:, :, col] * sig[None, :]
            r0_t += w * P0_180[nb, :, :, alpha, beta]
            dr_t += w[None, :, None, :] * dP_site[:, :, :, :, nb, alpha, beta]
        N0 = (mZ @ r0_t) @ mE.T
        dN = np.tensordot(np.tensordot(mZ, dr_t, axes=(1, 1)).transpose(1, 0, 2, 3), mE, axes=(3, 1))
        if remove_az_mean:
            dN = dN - dN.mean(axis=2, keepdims=True)
        invN0 = np.divide(1.0, N0, out=np.zeros_like(N0), where=N0 > 1e-30)
        F += np.einsum("izpe,jzpe,ze->ij", dN, dN, invN0)
    return F


def eval_fisher_fac7(P0_180, dP_fac7, remove_az_mean=False):
    """Compute summed Fisher matrix across the 7 non-overlapping facilities (per yr)."""
    n_t = dP_fac7.shape[1]
    F_tot = np.zeros((n_t, n_t), dtype=np.float64)
    for idx, name in enumerate(FAC7_NAMES):
        cfg = EXP_CFG[name]
        mZ = mZ_cache[cfg["sigZ"]]
        K = (cfg["mass"] * MT) * cfg["eff"] * NA_PER_G * SEC_PER_YR * dOMEGA * dE_FLAT
        fl = flux_fac7[name]
        for _, beta, cols, sE in fac_samples(cfg):
            mE = vc8.migE_exact(sE, E_FLAT, cfg["eth"])
            r0_t = np.zeros((10, 180), dtype=np.float64)
            dr_t = np.zeros((n_t, 10, 12, 180), dtype=np.float64)
            for col, alpha, nb in COL_AB:
                if col not in cols:
                    continue
                sig = vc8.xcc_linear(E_FLAT, bool(nb))
                w = K[None, :] * fl[:, :, col] * sig[None, :]
                r0_t += w * P0_180[nb, :, :, alpha, beta]
                dr_t += w[None, :, None, :] * dP_fac7[idx, :, :, :, :, nb, alpha, beta]
            N0 = (mZ @ r0_t) @ mE.T
            dN = np.tensordot(np.tensordot(mZ, dr_t, axes=(1, 1)).transpose(1, 0, 2, 3), mE, axes=(3, 1))
            if remove_az_mean:
                dN = dN - dN.mean(axis=2, keepdims=True)
            invN0 = np.divide(1.0, N0, out=np.zeros_like(N0), where=N0 > 1e-30)
            F_tot += np.einsum("izpe,jzpe,ze->ij", dN, dN, invN0)
    return F_tot


def joint_llsvp_stat(F, n_tot):
    """Profiled joint LLSVP (indices 0,1) Fisher statistic with indices 2..n_tot-1 free.
    Scales nuisance block to unit diagonal before Schur complement to avoid pinv scale loss."""
    M = np.asarray(F[:n_tot, :n_tot], dtype=np.float64)
    if n_tot == 2:
        return float(np.ones(2) @ M @ np.ones(2))
    F_zz = M[:2, :2]
    F_zu = M[:2, 2:]
    F_uu = M[2:, 2:]
    d_u = np.sqrt(np.maximum(np.diag(F_uu), 1e-300))
    inv_d = 1.0 / d_u
    C_uu = (F_uu * inv_d[:, None]) * inv_d[None, :]
    B_zu = F_zu * inv_d[None, :]
    # Exact Cholesky/LU solve on well-conditioned correlation matrix (fallback to rcond=1e-12 pinv if singular)
    try:
        sol = np.linalg.solve(C_uu, B_zu.T)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(C_uu, rcond=1e-12) @ B_zu.T
    S = F_zz - B_zu @ sol
    return float(np.ones(2) @ S @ np.ones(2))


def subdivide_prem(prem_d, ds_max_km):
    """Subdivide every PREM chord segment longer than ds_max_km while preserving exact PREM (rho, zoa)."""
    n_cz = prem_d["CZ_SUB"].shape[1]
    nseg_all = prem_d["nseg"].reshape(10, n_cz)
    L_all = prem_d["L"].reshape(10, n_cz, -1)
    s_mid_all = prem_d["s_mid"].reshape(10, n_cz, -1)
    rho_all = prem_d["rho"].reshape(10, n_cz, -1)
    zoa_all = prem_d["zoa"].reshape(10, n_cz, -1)
    max_seg = 0
    rows = {}
    for iz in range(10):
        for ic in range(n_cz):
            ks = int(nseg_all[iz, ic])
            L_new, sm_new, rho_new, zoa_new = [], [], [], []
            for k in range(ks):
                Lk = float(L_all[iz, ic, k])
                smk = float(s_mid_all[iz, ic, k])
                rhok = float(rho_all[iz, ic, k])
                zoak = float(zoa_all[iz, ic, k])
                nsub = max(1, int(math.ceil(Lk / ds_max_km)))
                dL = Lk / nsub
                s0 = smk - 0.5 * Lk
                for j in range(nsub):
                    L_new.append(dL)
                    sm_new.append(s0 + (j + 0.5) * dL)
                    rho_new.append(rhok)
                    zoa_new.append(zoak)
            rows[(iz, ic)] = (L_new, sm_new, rho_new, zoa_new)
            max_seg = max(max_seg, len(L_new))
    out = {
        "CZ_SUB": prem_d["CZ_SUB"].copy(),
        "CZ_W": prem_d["CZ_W"].copy(),
        "nseg": np.zeros((10, n_cz), dtype=np.int32),
        "L": np.zeros((10, n_cz, max_seg), dtype=np.float64),
        "s_mid": np.zeros((10, n_cz, max_seg), dtype=np.float64),
        "rho": np.zeros((10, n_cz, max_seg), dtype=np.float64),
        "zoa": np.zeros((10, n_cz, max_seg), dtype=np.float64),
    }
    for (iz, ic), (L_new, sm_new, rho_new, zoa_new) in rows.items():
        ks = len(L_new)
        out["nseg"][iz, ic] = ks
        out["L"][iz, ic, :ks] = L_new
        out["s_mid"][iz, ic, :ks] = sm_new
        out["rho"][iz, ic, :ks] = rho_new
        out["zoa"][iz, ic, :ks] = zoa_new
    return out


def eval_poisson_lr_fac7(P0_180, dP_fac7, test_idx=(0, 1), f_true=None, fac_indices=None):
    """Exact profiled Poisson likelihood-ratio statistic (per yr) on the identical 7-facility
    event model as facilities_final.py (INO-ICAL uses mu-/mu+ only)."""
    n_t = dP_fac7.shape[1]
    if f_true is None:
        f_true = np.ones(n_t, dtype=np.float64)
    if fac_indices is None:
        fac_indices = list(range(len(FAC7_NAMES)))
    r0_list, dr_list = [], []
    for idx in fac_indices:
        name = FAC7_NAMES[idx]
        cfg = EXP_CFG[name]
        mZ = mZ_cache[cfg["sigZ"]]
        K = (cfg["mass"] * MT) * cfg["eff"] * NA_PER_G * SEC_PER_YR * dOMEGA * dE_FLAT
        fl = flux_fac7[name]
        for _, beta, cols, sE in fac_samples(cfg):
            mE = vc8.migE_exact(sE, E_FLAT, cfg["eth"])
            r0_t = np.zeros((10, 180), dtype=np.float64)
            dr_t = np.zeros((n_t, 10, 12, 180), dtype=np.float64)
            for col, alpha, nb in COL_AB:
                if col not in cols:
                    continue
                sig = vc8.xcc_linear(E_FLAT, bool(nb))
                w = K[None, :] * fl[:, :, col] * sig[None, :]
                r0_t += w * P0_180[nb, :, :, alpha, beta]
                dr_t += w[None, :, None, :] * dP_fac7[idx, :, :, :, :, nb, alpha, beta]
            N0 = (mZ @ r0_t) @ mE.T
            dN = np.tensordot(np.tensordot(mZ, dr_t, axes=(1, 1)).transpose(1, 0, 2, 3), mE, axes=(3, 1))
            r0_list.append(np.broadcast_to(N0[:, None, :], (10, 12, 30)).copy())
            dr_list.append(dN.copy())
    return float(vc8.profile_poisson_lr(r0_list, dr_list, list(test_idx), np.asarray(f_true, dtype=np.float64)))


def run_prop_180(lats, lons, grid, prem_d=None, osc_kw=None, az_shift_deg=0.0, n_az_bins=12):
    if prem_d is None:
        prem_d = prem16
    if osc_kw is None:
        osc_kw = {}
    n_cz = prem_d["CZ_SUB"].shape[1]
    CZ_W = prem_d["CZ_W"].reshape(10, n_cz)
    B = len(lats)
    P0_180 = np.zeros((2, 10, 180, 2, 2), dtype=np.float64)
    dP_180 = np.zeros((B, grid.K, 10, n_az_bins, 180, 2, 2, 2), dtype=np.float64)
    for s in range(N_SUB):
        Es = sub_E[s]
        hr, hi, tabs = build_prem_tables_custom(prem_d, n_cz, Es, **osc_kw)
        idx_e = np.arange(30) * N_SUB + s
        for iz in range(10):
            ws = float(CZ_W[iz].sum())
            for ic in range(n_cz):
                p4 = cp.asnumpy(tabs[(iz, ic)]["P0_sub"]).transpose(0, 2, 1).reshape(2, 30, 2, 2)
                P0_180[:, iz, idx_e] += (float(CZ_W[iz, ic]) / ws) * p4
        dP_180[:, :, :, :, idx_e] = eval_batch_az_gpu(
            lats, lons, prem_d, n_cz, hr, hi, tabs, grid,
            az_shift_deg=az_shift_deg, n_az_bins=n_az_bins,
        )
    return P0_180, dP_180


def main():
    report = {}

    # =========================================================================
    # SUITE 1: Radial-shell nuisance & zero-mean-per-shell (pure lateral) tests
    # =========================================================================
    print("\n=== SUITE 1: Radial-shell nuisance & zero-mean lateral contrast ===", flush=True)
    nz, nlat, nlon = sem_tmpl.shape[1:]
    shell_basal = np.zeros((nz, nlat, nlon), dtype=np.float32)
    shell_mid = np.zeros((nz, nlat, nlon), dtype=np.float32)
    shell_basal[sem_dep >= 2224.0] = 0.005
    shell_mid[(sem_dep >= 660.0) & (sem_dep < 2224.0)] = 0.005

    # Zero-mean-per-shell templates: subtract area-weighted spherical-shell mean
    # with half-weight at duplicated periodic longitude endpoints (-180/+180 deg)
    w_lat = np.cos(np.deg2rad(sem_lat))
    w_lat = w_lat / w_lat.sum()
    w_lon = np.ones(nlon, dtype=np.float64)
    if abs(sem_lon[0] + 180.0) < 1e-6 and abs(sem_lon[-1] - 180.0) < 1e-6:
        w_lon[0] = 0.5
        w_lon[-1] = 0.5
    w_lon = w_lon / w_lon.sum()
    w_area = w_lat[:, None] * w_lon[None, :]

    tuzo_zm = sem_tmpl[0].copy()
    jason_zm = sem_tmpl[1].copy()
    for iz in range(nz):
        m_t = float(np.sum(w_area * tuzo_zm[iz]))
        m_j = float(np.sum(w_area * jason_zm[iz]))
        if m_t != 0.0:
            tuzo_zm[iz] -= m_t
        if m_j != 0.0:
            jason_zm[iz] -= m_j
    iz2800 = int(np.argmin(np.abs(sem_dep - 2800.0)))
    mean_2800 = float(np.sum(w_area * (sem_tmpl[0, iz2800] + sem_tmpl[1, iz2800])))
    print(f"  SEMUCB 2800 km global area mean (Tuzo+Jason, periodic endpoints): +{100*mean_2800:.4f}%", flush=True)

    # Volume-weighted normalization for illustrative vertically stratified alternative:
    # +1.500% exact volume-weighted mean in basal 100 km (2791-2891 km)
    # -0.500% exact volume-weighted mean in upper 567 km (2224-2791 km)
    r_km = 6371.0 - sem_dep
    dr_km = np.abs(np.gradient(sem_dep))
    w_vol = (r_km * r_km * dr_km)[:, None, None] * w_area[None, :, :]

    llsvp_mask = (sem_tmpl[0] + sem_tmpl[1]) > 0.0
    thin_basal = np.zeros((nz, nlat, nlon), dtype=np.float32)
    upper_llsvp = np.zeros((nz, nlat, nlon), dtype=np.float32)
    m_thin = llsvp_mask & (sem_dep >= 2791.0)[:, None, None]
    m_up = llsvp_mask & (sem_dep >= 2224.0)[:, None, None] & (sem_dep < 2791.0)[:, None, None]
    raw_ll = sem_tmpl[0] + sem_tmpl[1]
    if np.any(m_thin):
        vol_mean_thin = float(np.sum(w_vol[m_thin] * raw_ll[m_thin]) / np.sum(w_vol[m_thin]))
        thin_basal[m_thin] = raw_ll[m_thin] * (0.005 / vol_mean_thin)
    if np.any(m_up):
        vol_mean_up = float(np.sum(w_vol[m_up] * raw_ll[m_up]) / np.sum(w_vol[m_up]))
        upper_llsvp[m_up] = raw_ll[m_up] * (0.005 / vol_mean_up)
    strat_alt = (3.0 * thin_basal - 1.0 * upper_llsvp).astype(np.float32)
    strat_vol_mean_pct = 100.0 * float(np.sum(w_vol[llsvp_mask] * strat_alt[llsvp_mask]) / np.sum(w_vol[llsvp_mask]))
    strat_peak_pct = 100.0 * float(np.max(strat_alt))
    print(f"  Illustrative stratified template (vol-weighted +1.5%/-0.5%): net vol-mean={strat_vol_mean_pct:+.3f}%, peak=+{strat_peak_pct:.2f}%", flush=True)

    # Pack 11 templates:
    # [0:Tuzo, 1:Jason, 2:Haw, 3:Ice, 4:Afar, 5:shell_basal, 6:shell_mid, 7:Tuzo_zm, 8:Jason_zm, 9:thin_basal, 10:strat_alt]
    stack11 = np.concatenate([
        sem_tmpl[:5],
        shell_basal[None],
        shell_mid[None],
        tuzo_zm[None],
        jason_zm[None],
        thin_basal[None],
        strat_alt[None],
    ], axis=0)
    grid11 = geo.ExactGPUGrid(sem_dep, sem_lat, sem_lon, stack11)
    all_lats = FAC7_LATS + [s[1] for s in CAND_SITES]
    all_lons = FAC7_LONS + [s[2] for s in CAND_SITES]
    P0_base, dP_s1 = run_prop_180(all_lats, all_lons, grid11)

    F_fac7_11 = eval_fisher_fac7(P0_base, dP_s1[:7], remove_az_mean=False)
    F_fac7_az = eval_fisher_fac7(P0_base, dP_s1[:7, :5], remove_az_mean=True)
    F_fac7_zm = F_fac7_11[np.ix_([7, 8, 2, 3, 4], [7, 8, 2, 3, 4])]

    s1_fac7 = {
        "baseline_5param_T3sig_yr": C_3SIG[2] / joint_llsvp_stat(F_fac7_11, 5),
        "plus_basal_667km_shell_T3sig_yr": C_3SIG[2] / joint_llsvp_stat(F_fac7_11, 6),
        "plus_2_radial_shells_T3sig_yr": C_3SIG[2] / joint_llsvp_stat(F_fac7_11, 7),
        "zero_mean_per_shell_T3sig_yr": C_3SIG[2] / joint_llsvp_stat(F_fac7_zm, 5),
        "az_mean_subtracted_T3sig_yr": C_3SIG[2] / joint_llsvp_stat(F_fac7_az, 5),
    }
    print("  7-fac radial checks:", {k: round(v, 1) for k, v in s1_fac7.items()}, flush=True)

    s1_sites = {}
    s1_disc = {}
    F_az_cand = {}
    for idx, (sname, _, _) in enumerate(CAND_SITES):
        F11 = eval_fisher_site(P0_base, dP_s1[7 + idx], flux_orca)
        Faz = eval_fisher_site(P0_base, dP_s1[7 + idx, :5], flux_orca, remove_az_mean=True)
        F_az_cand[sname] = Faz
        Fzm = F11[np.ix_([7, 8, 2, 3, 4], [7, 8, 2, 3, 4])]
        d_base = joint_llsvp_stat(F11, 5)
        d_s1 = joint_llsvp_stat(F11, 6)
        d_s2 = joint_llsvp_stat(F11, 7)
        d_zm = joint_llsvp_stat(Fzm, 5)
        d_az = joint_llsvp_stat(Faz, 5)
        s1_sites[sname] = {
            "base": C_3SIG[2] / (30e3 * d_base),
            "plus_basal_shell": C_3SIG[2] / (30e3 * d_s1),
            "plus_2_shells": C_3SIG[2] / (30e3 * d_s2),
            "zero_mean": C_3SIG[2] / (30e3 * d_zm),
            "az_mean_sub": C_3SIG[2] / (30e3 * d_az),
            "dchi2_base": d_base,
            "dchi2_plus_basal_shell": d_s1,
            "dchi2_plus_2_shells": d_s2,
            "dchi2_zero_mean": d_zm,
            "dchi2_az_mean_sub": d_az,
            "retained_pct_plus_basal_shell": 100.0 * d_s1 / d_base,
            "retained_pct_zero_mean": 100.0 * d_zm / d_base,
            "retained_pct_az_mean_sub": 100.0 * d_az / d_base,
        }
        # Model discrimination along continuous 1-parameter interpolation
        # rho(alpha) = rho_A + alpha * (rho_B - rho_A) (1 d.o.f., q=1 => 9.0 for 3sigma):
        #   (a) Dense (+0.5%) vs Buoyant (-0.5%): diff = 2*(Tuzo+Jason)
        #   (b) Dense (+0.5%) vs illustrative stratified (+1.5% basal 100 km, -0.5% upper 567 km)
        #   (c) Dense (+0.5%) vs thin 100 km basal layer alone (+1.5%)
        def diff_dchi2(v_sig, nuis_idx=(2, 3, 4)):
            v = np.asarray(v_sig, dtype=np.float64)
            s_ss = float(v @ F11 @ v)
            if not nuis_idx:
                return s_ss
            c_sn = v @ F11[:, nuis_idx]
            F_nn = F11[np.ix_(nuis_idx, nuis_idx)]
            return float(s_ss - c_sn @ np.linalg.solve(F_nn, c_sn))

        v_dense = np.zeros(11); v_dense[0] = 1.0; v_dense[1] = 1.0
        v_buoy = -v_dense
        v_strat = np.zeros(11); v_strat[10] = 1.0
        v_thin3 = np.zeros(11); v_thin3[9] = 3.0
        d_dense_vs_null = diff_dchi2(v_dense)
        d_dense_vs_buoy = diff_dchi2(v_dense - v_buoy)
        d_dense_vs_strat = diff_dchi2(v_dense - v_strat)
        d_dense_vs_thin3 = diff_dchi2(v_dense - v_thin3)
        d_strat_vs_null = diff_dchi2(v_strat)
        d_dense_vs_buoy_sh = diff_dchi2(v_dense - v_buoy, (2, 3, 4, 5))
        d_dense_vs_strat_sh = diff_dchi2(v_dense - v_strat, (2, 3, 4, 5))
        d_dense_vs_thin3_sh = diff_dchi2(v_dense - v_thin3, (2, 3, 4, 5))
        s1_disc[sname] = {
            "dense_vs_null": C_3SIG[1] / (30e3 * d_dense_vs_null),
            "dense_vs_buoyant": C_3SIG[1] / (30e3 * d_dense_vs_buoy),
            "dense_vs_buoyant_plus_shell": C_3SIG[1] / (30e3 * d_dense_vs_buoy_sh),
            "dense_vs_stratified": C_3SIG[1] / (30e3 * d_dense_vs_strat),
            "dense_vs_stratified_plus_shell": C_3SIG[1] / (30e3 * d_dense_vs_strat_sh),
            "dense_vs_thin100km_1p5pct": C_3SIG[1] / (30e3 * d_dense_vs_thin3),
            "dense_vs_thin100km_1p5pct_plus_shell": C_3SIG[1] / (30e3 * d_dense_vs_thin3_sh),
            "stratified_vs_null": C_3SIG[1] / (30e3 * d_strat_vs_null),
        }
        print(f"  {sname}: base={s1_sites[sname]['base']:.2f} Gt, "
              f"+basal={s1_sites[sname]['plus_basal_shell']:.2f} Gt ({s1_sites[sname]['retained_pct_plus_basal_shell']:.1f}%), "
              f"zm={s1_sites[sname]['zero_mean']:.2f} Gt ({s1_sites[sname]['retained_pct_zero_mean']:.1f}%), "
              f"az_sub={s1_sites[sname]['az_mean_sub']:.2f} Gt ({s1_sites[sname]['retained_pct_az_mean_sub']:.1f}%)", flush=True)
        print(f"    disc (q=1, 30yr 3sig): +0.5/-0.5={s1_disc[sname]['dense_vs_buoyant']:.2f} (+sh {s1_disc[sname]['dense_vs_buoyant_plus_shell']:.2f}), "
              f"vs strat={s1_disc[sname]['dense_vs_stratified']:.2f} (+sh {s1_disc[sname]['dense_vs_stratified_plus_shell']:.2f}), "
              f"vs thin100={s1_disc[sname]['dense_vs_thin100km_1p5pct']:.2f} (+sh {s1_disc[sname]['dense_vs_thin100km_1p5pct_plus_shell']:.2f}) Gt", flush=True)

    # =========================================================================
    # SUITE 1B: Minimal systematics nuisance model (13x13 per site: 5 phys + 1 basal shell + 7 smooth syst)
    # =========================================================================
    print("\n=== SUITE 1B: Minimal systematics nuisance model ===", flush=True)
    def eval_with_systematics(P0_arr, dP_site, flux, eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu"):
        samples = sample_spec(mode)
        mZ = mZ_cache[sigZ]
        K = (1.0 * MT) * eff * NA_PER_G * SEC_PER_YR * dOMEGA * dE_FLAT
        lnE = np.log(E_FLAT / 5.0)
        cz_c = -0.1 * (np.arange(10) + 0.5)  # [-0.05 .. -0.95]
        ph_rad = np.deg2rad((np.arange(12) + 0.5) * 30.0)
        # 6 physical/radial templates [0..4 phys, 5 basal shell] + 7 smooth systematics [6..12] = 13 parameters
        F_13 = np.zeros((13, 13), dtype=np.float64)
        for lab, beta, cols in samples:
            mE = vc8.migE_exact(sigE, E_FLAT, thresh)
            r0_t = np.zeros((10, 180), dtype=np.float64)
            r_tilt = np.zeros((10, 180), dtype=np.float64)
            r_nubar = np.zeros((10, 180), dtype=np.float64)
            dr_t = np.zeros((6, 10, 12, 180), dtype=np.float64)
            for col, alpha, nb in COL_AB:
                if col not in cols:
                    continue
                sig = vc8.xcc_linear(E_FLAT, bool(nb))
                w = K[None, :] * flux[:, :, col] * sig[None, :]
                base_c = w * P0_arr[nb, :, :, alpha, beta]
                r0_t += base_c
                r_tilt += base_c * lnE[None, :]
                r_nubar += base_c * (+1.0 if nb == 1 else 0.0)
                dr_t += w[None, :, None, :] * dP_site[:6, :, :, :, nb, alpha, beta]
            N0 = (mZ @ r0_t) @ mE.T
            dN_phys = np.tensordot(np.tensordot(mZ, dr_t, axes=(1, 1)).transpose(1, 0, 2, 3), mE, axes=(3, 1))
            N_tilt = (mZ @ r_tilt) @ mE.T
            N_nubar = (mZ @ r_nubar) @ mE.T
            dN_all = np.zeros((13, 10, 12, 30), dtype=np.float64)
            dN_all[:6] = dN_phys
            dN_all[6] = N0[:, None, :]                                     # overall norm
            dN_all[7] = N_tilt[:, None, :]                                 # spectral tilt
            dN_all[8] = N_nubar[:, None, :]                                # antineutrino relative norm
            dN_all[9] = (N0[:, None, :] if beta == 0 else 0.0)             # e/mu ratio
            dN_all[10] = (N0 * (cz_c[:, None] + 0.5))[:, None, :]          # zenith slope
            dN_all[11] = N0[:, None, :] * np.sin(ph_rad)[None, :, None]    # East-West sin(phi)
            dN_all[12] = N0[:, None, :] * np.cos(ph_rad)[None, :, None]    # North-South cos(phi)
            invN0 = np.divide(1.0, N0, out=np.zeros_like(N0), where=N0 > 1e-30)
            F_13 += np.einsum("izpe,jzpe,ze->ij", dN_all, dN_all, invN0)
        # Extract 12x12 (5 phys + 7 syst, without basal shell)
        idx12 = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12]
        F_12 = F_13[np.ix_(idx12, idx12)]
        d_stat = joint_llsvp_stat(F_12, 5)
        d_free_no_ew = joint_llsvp_stat(F_12[:10, :10], 10)
        d_free_all7 = joint_llsvp_stat(F_12, 12)
        # Realistic Gaussian priors at 30 yr * 6.28 Gt = 188,400 Mt yr (per-Mt-yr scaling!)
        sig_p = np.array([0.10, 0.05, 0.05, 0.03, 0.05, 0.05, 0.05])
        exp_ref = 188400.0  # Mt yr = 6.28 Gt * 30 yr
        F_prior = F_12.copy()
        for k_s, sp in enumerate(sig_p):
            F_prior[5 + k_s, 5 + k_s] += 1.0 / (exp_ref * sp * sp)
        d_prior_all7 = joint_llsvp_stat(F_prior, 12)
        return F_13, {
            "stat": C_3SIG[2] / (30e3 * d_stat),
            "free5": C_3SIG[2] / (30e3 * d_free_no_ew),
            "free7_EW": C_3SIG[2] / (30e3 * d_free_all7),
            "prior7_at_188400Mtyr": C_3SIG[2] / (30e3 * d_prior_all7),
            "penalty_free5_pct": 100.0 * (d_stat / d_free_no_ew - 1.0),
            "penalty_free7_pct": 100.0 * (d_stat / d_free_all7 - 1.0),
            "penalty_prior7_pct": 100.0 * (d_stat / d_prior_all7 - 1.0),
        }

    s1_syst = {}
    F13_cand = {}
    for idx, (sname, _, _) in enumerate(CAND_SITES):
        F13_cand[sname], s1_syst[sname] = eval_with_systematics(P0_base, dP_s1[7 + idx], flux_orca)
        print(f"  Syst {sname}: stat={s1_syst[sname]['stat']:.2f} Gt -> "
              f"free5={s1_syst[sname]['free5']:.2f} Gt (+{s1_syst[sname]['penalty_free5_pct']:.1f}%) -> "
              f"free7(+EW)={s1_syst[sname]['free7_EW']:.2f} Gt (+{s1_syst[sname]['penalty_free7_pct']:.1f}%)", flush=True)

    report["suite1_radial_and_lateral"] = {
        "semucb_2800km_global_mean_pct": 100.0 * mean_2800,
        "stratified_template_vol_mean_pct": strat_vol_mean_pct,
        "stratified_template_peak_pct": strat_peak_pct,
        "fac7": s1_fac7,
        "candidate_sites_DW_M30_Gt": s1_sites,
        "model_discrimination_DW_1dof_M30_Gt": s1_disc,
        "minimal_systematics_DW_M30_Gt": s1_syst,
    }

    # =========================================================================
    # SUITE 2: Matched-response NO vs IO & CID isolation (PDG 2016 & PDG 2024)
    # Computes BOTH exact Poisson LR and Fisher on identical 7-fac (ICAL = mu+/- only)
    # =========================================================================
    print("\n=== SUITE 2: Matched-response NO vs IO & CID isolation ===", flush=True)
    grid5 = geo.ExactGPUGrid(sem_dep, sem_lat, sem_lon, sem_tmpl[:5])
    OSC_SETS = {
        "PDG2016_NO": dict(s12=0.304, s13=0.0219, s23=0.514, dcp_deg=0.0, dm21=7.53e-5, dm31=+2.52e-3),
        "PDG2016_IO": dict(s12=0.304, s13=0.0219, s23=0.514, dcp_deg=0.0, dm21=7.53e-5, dm31=-2.4447e-3),
        "PDG2024_NO": dict(s12=0.307, s13=0.0219, s23=0.558, dcp_deg=214.0, dm21=7.53e-5, dm31=+2.5303e-3),
        "PDG2024_IO_dm31_only": dict(s12=0.307, s13=0.0219, s23=0.558, dcp_deg=214.0, dm21=7.53e-5, dm31=-2.4537e-3),
        "PDG2024_IO": dict(s12=0.307, s13=0.0219, s23=0.553, dcp_deg=274.0, dm21=7.53e-5, dm31=-2.4537e-3),
    }
    s2_out = {}
    lats_s2 = FAC7_LATS + [9.0]
    lons_s2 = FAC7_LONS + [52.0]
    for oname, okw in OSC_SETS.items():
        P0_o, dP_o = run_prop_180(lats_s2, lons_s2, grid5, osc_kw=okw)
        F7 = eval_fisher_fac7(P0_o, dP_o[:7])
        d7_fish = joint_llsvp_stat(F7, 5)
        d7_lr = eval_poisson_lr_fac7(P0_o, dP_o[:7], test_idx=(0, 1))
        row = {
            "params": okw,
            "fac7_fisher_dchi2_yr": d7_fish,
            "fac7_T3sig_yr": C_3SIG[2] / d7_fish,
            "fac7_poisson_lr_dchi2_yr": d7_lr,
            "fac7_poisson_lr_T3sig_yr": C_3SIG[2] / d7_lr,
            "Somali_9N_52E_dchi2": {},
        }
        for dname, dkw in [
            ("DW_noCID", dict(eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu")),
            ("DW_muCID", dict(eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="e+mu_cid")),
            ("DW_fullCID", dict(eff=0.80, thresh=1.0, sigE=0.12, sigZ=5.0, mode="full_cid")),
            ("HR_noCID", dict(eff=0.85, thresh=1.0, sigE=0.10, sigZ=2.0, mode="e+mu")),
            ("HR_muCID", dict(eff=0.85, thresh=1.0, sigE=0.10, sigZ=2.0, mode="e+mu_cid")),
            ("HR_fullCID", dict(eff=0.85, thresh=1.0, sigE=0.10, sigZ=2.0, mode="full_cid")),
        ]:
            Fs = eval_fisher_site(P0_o, dP_o[7], flux_orca, **dkw)
            ds = joint_llsvp_stat(Fs, 5)
            row[dname] = C_3SIG[2] / (30e3 * ds)
            row["Somali_9N_52E_dchi2"][dname] = ds
        s2_out[oname] = row
        print(f"  {oname:22s}: 7fac Fisher={row['fac7_T3sig_yr']:8.0f} / LR={row['fac7_poisson_lr_T3sig_yr']:8.0f} yr | "
              f"DW={row['DW_noCID']:.2f}/{row['DW_muCID']:.2f}/{row['DW_fullCID']:.2f} Gt | "
              f"HR={row['HR_noCID']:.2f}/{row['HR_muCID']:.2f}/{row['HR_fullCID']:.2f} Gt", flush=True)
    report["suite2_ordering_and_cid"] = s2_out

    # =========================================================================
    # SUITE 3: Along-chord sub-stepping convergence (baseline vs 50 km vs 20 km)
    # =========================================================================
    print("\n=== SUITE 3: Along-chord sub-stepping convergence ===", flush=True)
    c_lats = [s[1] for s in CAND_SITES]
    c_lons = [s[2] for s in CAND_SITES]
    s3_out = {}
    for label, ds_max in [("baseline", None), ("ds_50km", 50.0), ("ds_20km", 20.0)]:
        pd = prem16 if ds_max is None else subdivide_prem(prem16, ds_max)
        P0_c, dP_c = run_prop_180(c_lats, c_lons, grid5, prem_d=pd)
        nseg_max = int(pd["nseg"].max())
        row = {"max_nseg": nseg_max}
        for idx, (sname, _, _) in enumerate(CAND_SITES):
            Fs = eval_fisher_site(P0_c, dP_c[idx], flux_orca)
            ds = joint_llsvp_stat(Fs, 5)
            row[sname] = {"dchi2_1e5": ds * 1e5, "M30_Gt": C_3SIG[2] / (30e3 * ds)}
        s3_out[f"{label}_nseg{nseg_max}"] = row
        print(f"  {label:8s} (max_nseg={nseg_max:4d}): "
              + ", ".join(f"{s[0]}={row[s[0]]['dchi2_1e5']:.4f} ({row[s[0]]['M30_Gt']:.2f} Gt)" for s in CAND_SITES), flush=True)
    report["suite3_chord_substepping"] = s3_out

    # =========================================================================
    # SUITE 4: Azimuth binning phase shift, 24-sector check, & 2D (theta, phi) smearing
    # =========================================================================
    print("\n=== SUITE 4: Azimuth phase shift, 24-sector, & 2D (theta, phi) smearing ===", flush=True)
    s4_shift = {}
    for sh in [0.0, 7.5, 15.0, 22.5]:
        P0_sh, dP_sh = run_prop_180(c_lats, c_lons, grid5, az_shift_deg=sh, n_az_bins=12)
        row = {}
        for idx, (sname, _, _) in enumerate(CAND_SITES):
            Fs = eval_fisher_site(P0_sh, dP_sh[idx], flux_orca, n_az_bins=12)
            ds = joint_llsvp_stat(Fs, 5)
            row[sname] = ds * 1e5
        s4_shift[f"{sh:.1f}deg"] = row
        print(f"  az_shift={sh:4.1f}deg (12 bins): "
              + ", ".join(f"{s[0]}={row[s[0]]:.4f}" for s in CAND_SITES), flush=True)

    # 24-sector azimuth binning (16 midpoints per 15-deg sector = 384 rays/site; 4 origin shifts over 15 deg)
    s4_24 = {}
    for sh in [0.0, 3.75, 7.5, 11.25]:
        P0_24, dP_24 = run_prop_180(c_lats, c_lons, grid5, az_shift_deg=sh, n_az_bins=24)
        row = {}
        for idx, (sname, _, _) in enumerate(CAND_SITES):
            Fs = eval_fisher_site(P0_24, dP_24[idx], flux_orca, n_az_bins=24)
            ds = joint_llsvp_stat(Fs, 5)
            row[sname] = ds * 1e5
        s4_24[f"{sh:g}deg"] = row
        print(f"  24 sectors shift={sh:5.2f}deg: "
              + ", ".join(f"{s[0]}={row[s[0]]:.4f}" for s in CAND_SITES), flush=True)

    # Full 2D spherical (theta, phi) deflection migration at node level (N-2D vs N-1D vs U-1D)
    print("  Computing exact 2D (theta, phi) spherical migration...", flush=True)
    CZ_SUB = prem16["CZ_SUB"]
    # Evaluate node-resolved dP_node[3, 5, 10, 16, 12, 180, 2, 2, 2]
    p0_node = np.zeros((10, 16, 180, 2, 2, 2), dtype=np.float64)
    dp_node = np.zeros((3, 5, 10, 16, 12, 180, 2, 2, 2), dtype=np.float64)
    for s in range(N_SUB):
        Es = sub_E[s]
        hr, hi, tabs = build_prem_tables_custom(prem16, 16, Es)
        idx_e = np.arange(30) * N_SUB + s
        for ic in range(16):
            sub_t = {(iz, 0): tabs[(iz, ic)] for iz in range(10)}
            for iz in range(10):
                prob = cp.asnumpy(sub_t[(iz, 0)]["P0_sub"]).transpose(2, 0, 1).reshape(30, 2, 2, 2)
                p0_node[iz, ic, s::N_SUB] = CZ_W16[iz, ic] * prob
            sub_p = {"CZ_SUB": CZ_SUB[:, ic:ic + 1], "CZ_W": CZ_W16[:, ic:ic + 1]}
            dp_node[:, :, :, ic, :, s::N_SUB] = eval_batch_az_gpu(c_lats, c_lons, sub_p, 1, hr, hi, sub_t, grid5)

    def build_2d_mig(sigma_deg):
        """Return M_1d[10, 10, 16] (zenith only, phi exact) and M_2d[10, 12, 10, 16] (delta-phi circulant)."""
        u, v = qmc.Sobol(2, scramble=True, seed=20261218).random_base2(17).T
        psi = np.deg2rad(sigma_deg) * np.sqrt(-2.0 * np.log1p(-u))
        eta = 2.0 * np.pi * v
        cpsi, spsi = np.cos(psi), np.sin(psi)
        ceta, seta = np.cos(eta), np.sin(eta)
        M1 = np.zeros((10, 10, 16), dtype=np.float64)
        M2 = np.zeros((10, 12, 10, 16), dtype=np.float64)  # [iz_rec, d_ip_rec, iz_true, ic]
        # True azimuth drawn uniformly across [-15, +15] deg around bin center 0
        rng = np.random.default_rng(20261218)
        phi0 = np.deg2rad(rng.uniform(-15.0, 15.0, size=len(u)))
        for iz in range(10):
            for ic in range(16):
                ct = float(CZ_SUB[iz, ic])
                st = math.sqrt(max(0.0, 1.0 - ct * ct))
                # Local tangent frame: e_r = (st*cos(0), st*sin(0), ct), e_th = (ct, 0, -st), e_ph = (0, 1, 0)
                vx = st * cpsi + ct * spsi * ceta
                vy = spsi * seta
                vz = ct * cpsi - st * spsi * ceta
                # 1D zenith histogram (same as check_response.py)
                h1, _ = np.histogram(vz, vc8.CZ_EDGE)
                M1[:, iz, ic] = h1[::-1] / float(len(u))
                # 2D (zenith, delta_phi) histogram for upgoing vz <= 0
                up_mask = (vz <= 0.0) & (vz >= -1.0)
                iz_r = np.clip(np.floor((-vz[up_mask]) * 10.0).astype(int), 0, 9)
                dphi = np.arctan2(vy[up_mask], vx[up_mask]) + phi0[up_mask]
                # Map dphi in [-pi, pi) to sector shift in 0..11 where sector 0 is [-15 deg, +15 deg)
                ip_r = np.floor(((dphi + np.deg2rad(15.0)) % (2.0 * np.pi)) / (2.0 * np.pi / 12.0)).astype(int) % 12
                np.add.at(M2[:, :, iz, ic], (iz_r, ip_r), 1.0 / float(len(u)))
        return M1, M2

    s4_2d = {}
    for cfg_name, sigZ, sigE, eff, mode in [
        ("DW_5deg", 5.0, 0.12, 0.80, "e+mu"),
        ("HR_CID_2deg", 2.0, 0.10, 0.85, "full_cid"),
    ]:
        M1, M2 = build_2d_mig(sigZ)
        # Build full [iz_r, ip_r, iz_t, ic, ip_t] circulant contraction cleanly via FFT or explicit roll
        samples = sample_spec(mode)
        K_vec = (1.0 * MT) * eff * NA_PER_G * SEC_PER_YR * dOMEGA * dE_FLAT
        mE = vc8.migE_exact(sigE, E_FLAT, 1.0)
        F_1d = np.zeros((3, 5, 5), dtype=np.float64)
        F_2d = np.zeros((3, 5, 5), dtype=np.float64)
        for _, beta, cols in samples:
            r0_node = np.zeros((10, 16, 180), dtype=np.float64)
            dr_node = np.zeros((3, 5, 10, 16, 12, 180), dtype=np.float64)
            for col, alpha, nb in COL_AB:
                if col not in cols:
                    continue
                w = K_vec[None, :] * flux_orca[:, :, col] * vc8.xcc_linear(E_FLAT, bool(nb))[None, :]
                r0_node += w[:, None, :] * p0_node[:, :, :, nb, alpha, beta]
                dr_node += w[None, None, :, None, None, :] * dp_node[:, :, :, :, :, :, nb, alpha, beta]
            # Energy migration first
            b_e = np.einsum("re,ije->ijr", mE, r0_node, optimize=True)        # (10, 16, 30)
            d_e = np.einsum("re,skijpe->skijpr", mE, dr_node, optimize=True)  # (3, 5, 10, 16, 12, 30)
            # 1D node migration
            N0_1 = np.einsum("rij,ije->re", M1, b_e)
            dN_1 = np.einsum("rij,skijpe->skpre", M1, d_e)
            inv1 = np.divide(1.0, N0_1, out=np.zeros_like(N0_1), where=N0_1 > 1e-30)
            F_1d += np.einsum("sapre,sbpre,re->sab", dN_1, dN_1, inv1)
            # 2D node migration (azimuth circulant convolution via shift index)
            N0_2 = np.einsum("rqij,ije->re", M2, b_e)  # sum over q reproduces 1D upgoing total
            dN_2 = np.zeros((3, 5, 12, 10, 30), dtype=np.float64)
            for dq in range(12):
                # True bin ip contributes to reconstructed bin (ip + dq) % 12 with weight M2[:, dq, :, :]
                tmp = np.einsum("rij,skijpe->skpre", M2[:, dq], d_e)
                dN_2 += np.roll(tmp, shift=dq, axis=2)
            inv2 = np.divide(1.0, N0_2, out=np.zeros_like(N0_2), where=N0_2 > 1e-30)
            F_2d += np.einsum("sapre,sbpre,re->sab", dN_2, dN_2, inv2)
        row = {}
        for idx, (sname, _, _) in enumerate(CAND_SITES):
            d1 = joint_llsvp_stat(F_1d[idx], 5)
            d2 = joint_llsvp_stat(F_2d[idx], 5)
            row[sname] = {
                "node_1d_dchi2": d1, "node_1d_M30_Gt": C_3SIG[2] / (30e3 * d1),
                "node_2d_dchi2": d2, "node_2d_M30_Gt": C_3SIG[2] / (30e3 * d2),
                "ratio_2d_over_1d": d2 / d1,
            }
        s4_2d[cfg_name] = row
        print(f"  2D vs 1D ({cfg_name}): " + ", ".join(
            f"{s[0]}: {row[s[0]]['node_1d_M30_Gt']:.2f}->{row[s[0]]['node_2d_M30_Gt']:.2f} Gt ({100*(row[s[0]]['ratio_2d_over_1d']-1):+.1f}%)"
            for s in CAND_SITES), flush=True)

    report["suite4_azimuth_and_2d_smearing"] = {
        "az_shift_12sec": s4_shift,
        "az_24sec": s4_24,
        "node_2d_vs_1d": s4_2d,
    }

    # =========================================================================
    # SUITE 5: Model-mismatch cross-injection (SEMUCB <-> S40RTS) & Afar depth split
    # =========================================================================
    print("\n=== SUITE 5: Model-mismatch cross-injection & Afar depth split ===", flush=True)
    mm_sites = CAND_SITES + [("Minimax_28S_62E", -28.0, 62.0)]
    mm_lats = [s[1] for s in mm_sites]
    mm_lons = [s[2] for s in mm_sites]
    grid_s40 = geo.ExactGPUGrid(s40_dep, s40_lat, s40_lon, s40_tmpl[:2])
    P0_mm, dP_sem_mm = run_prop_180(mm_lats, mm_lons, grid5)
    _, dP_s40_mm = run_prop_180(mm_lats, mm_lons, grid_s40)
    # Concatenate [sem_Tuzo, sem_Jason, s40_Tuzo, s40_Jason] to get exact cross-Fisher matrix
    dP_comb = np.concatenate([dP_sem_mm[:, :2], dP_s40_mm[:, :2]], axis=1)
    s5_mm = {}
    for idx, (sname, _, _) in enumerate(mm_sites):
        Fc = eval_fisher_site(P0_mm, dP_comb[idx], flux_orca)
        F_ss = Fc[:2, :2]
        F_rr = Fc[2:4, 2:4]
        F_sr = Fc[:2, 2:4]
        ones = np.ones(2)
        # Truth=SEMUCB, fit=S40RTS: fitted f_hat = F_rr^-1 F_rs * 1, dchi2_fit = 1^T F_sr F_rr^-1 F_rs 1
        f_sem_in_s40 = np.linalg.solve(F_rr, F_sr.T @ ones)
        dchi2_sem_matched = float(ones @ F_ss @ ones)
        dchi2_sem_in_s40 = float(ones @ F_sr @ f_sem_in_s40)
        # Truth=S40RTS, fit=SEMUCB:
        f_s40_in_sem = np.linalg.solve(F_ss, F_sr @ ones)
        dchi2_s40_matched = float(ones @ F_rr @ ones)
        dchi2_s40_in_sem = float(ones @ F_sr.T @ f_s40_in_sem)
        s5_mm[sname] = {
            "sem_matched_2d": dchi2_sem_matched,
            "sem_truth_s40_fit": dchi2_sem_in_s40,
            "sem_in_s40_retention": dchi2_sem_in_s40 / dchi2_sem_matched,
            "sem_in_s40_fhat": f_sem_in_s40.tolist(),
            "s40_matched_2d": dchi2_s40_matched,
            "s40_truth_sem_fit": dchi2_s40_in_sem,
            "s40_in_sem_retention": dchi2_s40_in_sem / dchi2_s40_matched,
            "s40_in_sem_fhat": f_s40_in_sem.tolist(),
        }
        print(f"  {sname:16s}: SEM->S40 ret={100*s5_mm[sname]['sem_in_s40_retention']:.1f}% fhat={np.round(f_sem_in_s40,2)} | "
              f"S40->SEM ret={100*s5_mm[sname]['s40_in_sem_retention']:.1f}% fhat={np.round(f_s40_in_sem,2)}", flush=True)

    # Plume depth decomposition (cutoffs 660, 1000, 1500 km) for Afar (at Somali) & Hawaii (at 24N, 157W)
    afar_full = sem_tmpl[4]
    haw_full = sem_tmpl[2]
    p_stack = [afar_full, haw_full]
    for zcut in [660.0, 1000.0, 1500.0]:
        p_stack.append(np.where((sem_dep >= zcut)[:, None, None], afar_full, 0.0).astype(np.float32))
        p_stack.append(np.where((sem_dep >= zcut)[:, None, None], haw_full, 0.0).astype(np.float32))
    grid_pl = geo.ExactGPUGrid(sem_dep, sem_lat, sem_lon, np.stack(p_stack, axis=0))
    P0_pl, dP_pl = run_prop_180([9.0, 24.0], [52.0, -157.0], grid_pl)
    F_af = eval_fisher_site(P0_pl, dP_pl[0], flux_orca)
    F_hw = eval_fisher_site(P0_pl, dP_pl[1], flux_orca)
    s5_plumes = {
        "Afar_at_9N_52E": {
            "full_dchi2": float(F_af[0, 0]),
            "ge_660km_frac": float(F_af[2, 2] / F_af[0, 0]),
            "ge_1000km_frac": float(F_af[4, 4] / F_af[0, 0]),
            "ge_1500km_frac": float(F_af[6, 6] / F_af[0, 0]),
        },
        "Hawaii_at_24N_157W": {
            "full_dchi2": float(F_hw[1, 1]),
            "ge_660km_frac": float(F_hw[3, 3] / F_hw[1, 1]),
            "ge_1000km_frac": float(F_hw[5, 5] / F_hw[1, 1]),
            "ge_1500km_frac": float(F_hw[7, 7] / F_hw[1, 1]),
        },
    }
    print(f"  Afar depth retention (>=660/1000/1500 km): {100*s5_plumes['Afar_at_9N_52E']['ge_660km_frac']:.1f}% / "
          f"{100*s5_plumes['Afar_at_9N_52E']['ge_1000km_frac']:.1f}% / {100*s5_plumes['Afar_at_9N_52E']['ge_1500km_frac']:.1f}%", flush=True)
    print(f"  Hawaii depth retention (>=660/1000/1500 km): {100*s5_plumes['Hawaii_at_24N_157W']['ge_660km_frac']:.1f}% / "
          f"{100*s5_plumes['Hawaii_at_24N_157W']['ge_1000km_frac']:.1f}% / {100*s5_plumes['Hawaii_at_24N_157W']['ge_1500km_frac']:.1f}%", flush=True)
    report["suite5_model_mismatch_and_plumes"] = {"cross_injection": s5_mm, "plume_depth_splits": s5_plumes}

    # =========================================================================
    # SUITE 6: Grid/matrix audits (dual-site optimum, single-site bound, 13-plume Schur)
    # =========================================================================
    print("\n=== SUITE 6: Grid & matrix audits ===", flush=True)
    g_npz = np.load(OUT_DIR / "semucb_global_grids.npz")
    e_npz = np.load(ETOPO_PATH)
    elev = e_npz["elevation_m"]
    lat_g, lon_g = g_npz["lat_grid"], g_npz["lon_grid"]
    depth_ok = (elev >= -4500.0) & (elev <= -2500.0)
    min_tj = np.minimum(g_npz["grid_tuzo"], g_npz["grid_jason"])
    masked_min = np.where(depth_ok, min_tj, -np.inf)
    ij_lb = np.unravel_index(np.argmax(masked_min), masked_min.shape)
    lb_dchi2 = float(masked_min[ij_lb])
    lb_M30 = C_3SIG[1] / (30e3 * lb_dchi2)

    # Minimax SEMUCB/S40RTS peak retention
    sem2_peak = float(np.max(np.where(depth_ok, g_npz["grid_llsvp_2d"], -np.inf)))
    s40_peak = float(np.max(np.where(depth_ok, g_npz["s40_llsvp"], -np.inf)))
    ret_min = np.minimum(g_npz["grid_llsvp_2d"] / sem2_peak, g_npz["s40_llsvp"] / s40_peak)
    ij_mm = np.unravel_index(np.argmax(np.where(depth_ok, ret_min, -np.inf)), ret_min.shape)

    # Dual-site optimal allocation curve + extended nuisance robustness (exact GPU Fisher matrices)
    rm = json.loads((OUT_DIR / "semucb_roadmap_results.json").read_text())
    F_som = np.array(rm["special_sites"]["Deep_IO_LLSVP_Peak"]["nextgen_mid"]["F_matrix"])[:5, :5]
    F_pac = np.array(rm["special_sites"]["Pacific_LLSVP_Peak"]["nextgen_mid"]["F_matrix"])[:5, :5]
    F13_som = F13_cand["Somali_9N_52E"]
    F13_pac = F13_cand["SPac_58S_171W"]
    Faz_som = F_az_cand["Somali_9N_52E"]
    Faz_pac = F_az_cand["SPac_58S_171W"]

    def _inv_2x2_cov(F_tot):
        """Return 2x2 marginal covariance of (Tuzo, Jason) using correlation-scaled Schur complement."""
        n = F_tot.shape[0]
        if n == 2:
            return np.linalg.inv(F_tot), F_tot
        F_zz = F_tot[:2, :2]
        F_zu = F_tot[:2, 2:]
        F_uu = F_tot[2:, 2:]
        d_u = np.sqrt(np.maximum(np.diag(F_uu), 1e-300))
        inv_d = 1.0 / d_u
        C_uu = (F_uu * inv_d[:, None]) * inv_d[None, :]
        B_zu = F_zu * inv_d[None, :]
        try:
            sol = np.linalg.solve(C_uu, B_zu.T)
        except np.linalg.LinAlgError:
            sol = np.linalg.pinv(C_uu, rcond=1e-12) @ B_zu.T
        S_zz = F_zz - B_zu @ sol
        return np.linalg.inv(S_zz), S_zz

    def _build_dual_F(x, scenario):
        x = float(x)
        if scenario == "5param_baseline":
            return x * F_som + (1.0 - x) * F_pac
        if scenario == "plus_shared_basal_shell":
            return x * F13_som[:6, :6] + (1.0 - x) * F13_pac[:6, :6]
        if scenario == "plus_shared_shell_and_shared_7syst":
            return x * F13_som + (1.0 - x) * F13_pac
        if scenario == "az_mean_subtracted":
            return x * Faz_som + (1.0 - x) * Faz_pac
        if scenario == "plus_per_site_7syst":
            idx12 = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12]
            Fa = F13_som[np.ix_(idx12, idx12)]
            Fc = F13_pac[np.ix_(idx12, idx12)]
            F = np.zeros((19, 19), dtype=np.float64)
            F[:5, :5] = x * Fa[:5, :5] + (1.0 - x) * Fc[:5, :5]
            F[:5, 5:12] = x * Fa[:5, 5:]; F[5:12, :5] = x * Fa[5:, :5]; F[5:12, 5:12] = x * Fa[5:, 5:]
            F[:5, 12:] = (1.0 - x) * Fc[:5, 5:]; F[12:, :5] = (1.0 - x) * Fc[5:, :5]; F[12:, 12:] = (1.0 - x) * Fc[5:, 5:]
            return F
        if scenario == "plus_shared_shell_and_per_site_7syst":
            F = np.zeros((20, 20), dtype=np.float64)
            F[:6, :6] = x * F13_som[:6, :6] + (1.0 - x) * F13_pac[:6, :6]
            F[:6, 6:13] = x * F13_som[:6, 6:]; F[6:13, :6] = x * F13_som[6:, :6]; F[6:13, 6:13] = x * F13_som[6:, 6:]
            F[:6, 13:] = (1.0 - x) * F13_pac[:6, 6:]; F[13:, :6] = (1.0 - x) * F13_pac[6:, :6]; F[13:, 13:] = (1.0 - x) * F13_pac[6:, 6:]
            return F
        raise ValueError(scenario)

    def _solve_dual_scenario(scenario):
        def eval_x(x):
            x_c = min(max(float(x), 1e-4), 1.0 - 1e-4)
            cov2, S2 = _inv_2x2_cov(_build_dual_F(x_c, scenario))
            mt = C_3SIG[1] / (30e3 / cov2[0, 0])
            mj = C_3SIG[1] / (30e3 / cov2[1, 1])
            mjoint = C_3SIG[2] / (30e3 * float(np.ones(2) @ S2 @ np.ones(2)))
            rho = float(cov2[0, 1] / math.sqrt(cov2[0, 0] * cov2[1, 1]))
            return mt, mj, mjoint, rho

        lo, hi = 0.10, 0.80
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            mt, mj, _, _ = eval_x(mid)
            if mt > mj:
                lo = mid
            else:
                hi = mid
        x_opt = 0.5 * (lo + hi)
        mt_o, mj_o, mjoint_o, rho_o = eval_x(x_opt)
        mt_50, mj_50, mjoint_50, _ = eval_x(0.5)
        xs_c = np.sort(np.unique(np.concatenate([np.linspace(0.02, 0.98, 97), [x_opt]])))
        mb_curve = [max(eval_x(x)[:2]) for x in xs_c]
        return {
            "x_somali_opt": x_opt,
            "M30_both_opt_Gt": max(mt_o, mj_o),
            "M30_joint_opt_Gt": mjoint_o,
            "rho_TJ_at_opt": rho_o,
            "M30_5050_tuzo_Gt": mt_50,
            "M30_5050_jason_Gt": mj_50,
            "M30_5050_joint_Gt": mjoint_50,
            "curve_x_pct": [round(float(x * 100.0), 4) for x in xs_c],
            "curve_M_both_Gt": [round(float(m), 4) for m in mb_curve],
        }

    dual_scenarios = [
        "5param_baseline",
        "plus_per_site_7syst",
        "plus_shared_basal_shell",
        "plus_shared_shell_and_shared_7syst",
        "plus_shared_shell_and_per_site_7syst",
        "az_mean_subtracted",
    ]
    dual_rob = {}
    for sc in dual_scenarios:
        dual_rob[sc] = _solve_dual_scenario(sc)
        print(f"  Dual-site [{sc:36s}]: x_opt={100*dual_rob[sc]['x_somali_opt']:.2f}%, "
              f"M_both={dual_rob[sc]['M30_both_opt_Gt']:.2f} Gt (joint={dual_rob[sc]['M30_joint_opt_Gt']:.2f} Gt)", flush=True)

    # Exact bivariate Gaussian joint passing probability P(Z_T >= 3 and Z_J >= 3) for 5param_baseline
    def _p_both_5param(x, M_Gt):
        cov2, _ = _inv_2x2_cov(_build_dual_F(x, "5param_baseline"))
        mt = C_3SIG[1] / (30e3 / cov2[0, 0])
        mj = C_3SIG[1] / (30e3 / cov2[1, 1])
        rho = float(cov2[0, 1] / math.sqrt(cov2[0, 0] * cov2[1, 1]))
        mu_t = 3.0 * math.sqrt(M_Gt / mt)
        mu_j = 3.0 * math.sqrt(M_Gt / mj)
        return float(multivariate_normal.cdf([mu_t - 3.0, mu_j - 3.0], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]))

    b5 = dual_rob["5param_baseline"]
    p_at_opt = _p_both_5param(b5["x_somali_opt"], b5["M30_both_opt_Gt"])
    biv_targets = {"at_nominal_3sig_cusp": {"x_somali": b5["x_somali_opt"], "M30_Gt": b5["M30_both_opt_Gt"], "P_both": p_at_opt}}
    for p_targ in [0.50, 0.90]:
        best_m, best_x = 1e9, 0.42
        for x in np.linspace(0.35, 0.55, 201):
            lo_m, hi_m = 10.0, 40.0
            for _ in range(35):
                mm = 0.5 * (lo_m + hi_m)
                if _p_both_5param(x, mm) < p_targ:
                    lo_m = mm
                else:
                    hi_m = mm
            if hi_m < best_m:
                best_m, best_x = hi_m, float(x)
        biv_targets[f"P_both_{int(100*p_targ)}pct"] = {"x_somali": best_x, "M30_Gt": best_m, "P_both": p_targ}
    print(f"  Dual-site bivariate P_both: at 10.63 Gt -> {100*p_at_opt:.2f}%, "
          f"50% -> {biv_targets['P_both_50pct']['M30_Gt']:.2f} Gt (x={100*biv_targets['P_both_50pct']['x_somali']:.1f}%), "
          f"90% -> {biv_targets['P_both_90pct']['M30_Gt']:.2f} Gt (x={100*biv_targets['P_both_90pct']['x_somali']:.1f}%)", flush=True)

    # 13-plume Schur complement profiling Tuzo & Jason at 26S, 146W
    F_p13_6 = np.array(rm["special_sites"]["Plume13_Peak"]["nextgen_mid"]["F_matrix"])
    F_p13_3 = F_p13_6[np.ix_([0, 1, 5], [0, 1, 5])]
    p13_fixed = float(F_p13_3[2, 2])
    p13_prof = float(1.0 / np.linalg.inv(F_p13_3)[2, 2])

    # Single-injection vs 5-template-injection exact Poisson LR check (per facility AND 7-fac combined, ICAL = mu+/- only)
    inj_diffs_7fac = {}
    for k, tname in enumerate(["Tuzo", "Jason", "Hawaii", "Iceland", "Afar"]):
        f_single = np.zeros(5); f_single[k] = 1.0
        f_five = np.ones(5)
        chi_1 = eval_poisson_lr_fac7(P0_base, dP_s1[:7, :5], test_idx=(k,), f_true=f_single)
        chi_5 = eval_poisson_lr_fac7(P0_base, dP_s1[:7, :5], test_idx=(k,), f_true=f_five)
        inj_diffs_7fac[tname] = {"single_inj": chi_1, "five_inj": chi_5, "rel_diff": abs(chi_5 - chi_1) / chi_1}

    inj_diffs_per_fac = {}
    for fidx, fname in enumerate(FAC7_NAMES):
        inj_diffs_per_fac[fname] = {}
        for k, tname in [(0, "Tuzo"), (1, "Jason")]:
            f_single = np.zeros(5); f_single[k] = 1.0
            f_five = np.ones(5)
            c1 = eval_poisson_lr_fac7(P0_base, dP_s1[:7, :5], test_idx=(k,), f_true=f_single, fac_indices=[fidx])
            c5 = eval_poisson_lr_fac7(P0_base, dP_s1[:7, :5], test_idx=(k,), f_true=f_five, fac_indices=[fidx])
            inj_diffs_per_fac[fname][tname] = {"single_inj": c1, "five_inj": c5, "rel_diff": abs(c5 - c1) / c1}
    max_per_fac_diff = max(v["rel_diff"] for d in inj_diffs_per_fac.values() for v in d.values())
    print(f"  Single vs 5-inj max rel diff: 7-fac={max(v['rel_diff'] for v in inj_diffs_7fac.values()):.3e}, "
          f"per-facility Tuzo/Jason={max_per_fac_diff:.3e}", flush=True)

    # Stratified global Hermite interpolation check across all stored integer-degree special_sites
    hermite_diffs = []
    for sname, sdict in rm["special_sites"].items():
        lat_s, lon_s = sdict["lat"], sdict["lon"]
        if abs(lat_s - round(lat_s)) > 1e-6 or abs(lon_s - round(lon_s)) > 1e-6:
            continue
        i_lat = int(np.argmin(np.abs(lat_g - lat_s)))
        i_lon = int(np.argmin(np.abs(lon_g - lon_s)))
        F6 = np.array(sdict["nextgen_mid"]["F_matrix"])
        checks = [
            ("tuzo", F6[0, 0], float(g_npz["grid_tuzo"][i_lat, i_lon])),
            ("jason", F6[1, 1], float(g_npz["grid_jason"][i_lat, i_lon])),
            ("llsvp_2d", float(np.ones(2) @ F6[:2, :2] @ np.ones(2)), float(g_npz["grid_llsvp_2d"][i_lat, i_lon])),
            ("llsvp_5d", joint_llsvp_stat(F6[:5, :5], 5), float(g_npz["grid_llsvp"][i_lat, i_lon])),
            ("all13", F6[5, 5], float(g_npz["grid_all13"][i_lat, i_lon])),
        ]
        for cname, v_dir, v_grid in checks:
            hermite_diffs.append({"site": sname, "stat": cname, "rel_diff": abs(v_grid - v_dir) / max(abs(v_dir), 1e-30)})
    max_hermite_rel = max(d["rel_diff"] for d in hermite_diffs) if hermite_diffs else 0.0
    print(f"  Stratified global Hermite check ({len(hermite_diffs)} stats across {len(hermite_diffs)//5} integer sites): "
          f"max rel diff = {max_hermite_rel:.4e}", flush=True)

    # Somali single-site Jason sigma at joint 6.28 Gt threshold
    cov_som, S_som = _inv_2x2_cov(F_som)
    m_som_joint = C_3SIG[2] / (30e3 * float(np.ones(2) @ S_som @ np.ones(2)))
    m_som_jason = C_3SIG[1] / (30e3 / cov_som[1, 1])

    report["suite6_audits"] = {
        "single_site_dual_province_lower_bound": {
            "n_screened": int(depth_ok.sum()),
            "M30_Gt": lb_M30,
            "lat": float(lat_g[ij_lb[0]]),
            "lon": float(lon_g[ij_lb[1]]),
            "elev_m": float(elev[ij_lb]),
        },
        "dual_site_Somali_SPac_optimal": {
            "x_somali_opt": b5["x_somali_opt"],
            "M30_both_opt_Gt": b5["M30_both_opt_Gt"],
            "M30_joint_opt_Gt": b5["M30_joint_opt_Gt"],
            "rho_TJ_at_opt": b5["rho_TJ_at_opt"],
            "M30_5050_tuzo_Gt": b5["M30_5050_tuzo_Gt"],
            "M30_5050_jason_Gt": b5["M30_5050_jason_Gt"],
            "M30_5050_joint_Gt": b5["M30_5050_joint_Gt"],
            "Somali_Jason_sigma_at_joint_6p28Gt": float(3.0 * math.sqrt(m_som_joint / m_som_jason)),
            "bivariate_joint_passing_prob": biv_targets,
        },
        "dual_site_robustness": dual_rob,
        "minimax_semucb_s40rts_site": {
            "lat": float(lat_g[ij_mm[0]]),
            "lon": float(lon_g[ij_mm[1]]),
            "elev_m": float(elev[ij_mm]),
            "min_retention_pct": 100.0 * float(ret_min[ij_mm]),
            "semucb_2d_1e5": 1e5 * float(g_npz["grid_llsvp_2d"][ij_mm]),
            "s40rts_2d_1e5": 1e5 * float(g_npz["s40_llsvp"][ij_mm]),
        },
        "plume13_llsvp_profiling": {
            "fixed_M30_Gt": C_3SIG[1] / (30e3 * p13_fixed),
            "profiled_M30_Gt": C_3SIG[1] / (30e3 * p13_prof),
            "info_loss_pct": 100.0 * (1.0 - p13_prof / p13_fixed),
        },
        "single_vs_five_injection_7fac": inj_diffs_7fac,
        "single_vs_five_injection_per_fac_max_rel_diff": max_per_fac_diff,
        "single_vs_five_injection_per_fac": inj_diffs_per_fac,
        "stratified_hermite_verification": {
            "n_sites": len(hermite_diffs) // 5,
            "n_stats": len(hermite_diffs),
            "max_rel_diff": max_hermite_rel,
        },
    }
    print(f"  Single-site lower bound: {lb_M30:.4f} Gt at ({lat_g[ij_lb[0]]}, {lon_g[ij_lb[1]]})", flush=True)
    print(f"  13-plume LLSVP profiling: {C_3SIG[1]/(30e3*p13_fixed):.2f} -> {C_3SIG[1]/(30e3*p13_prof):.2f} Gt "
          f"(-{100*(1-p13_prof/p13_fixed):.2f}%)", flush=True)

    out_path = OUT_DIR / "referee_checks.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nDone in {time.time() - t0:.1f}s -> wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
