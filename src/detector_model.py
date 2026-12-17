#!/usr/bin/env python3
"""Detector response, atmospheric neutrino flux loader, charged-current cross
sections, and exact damped Newton-Raphson Poisson likelihood-ratio profiler.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re

import numpy as np
from scipy.stats import chi2 as chi2_dist, norm

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

SEC_PER_YR = 3.156e7
NA_PER_G = 6.022e23
KT = 1e9
MT = 1e12

# Analysis binning: 30 log-spaced energy bins (0.3-100 GeV), 10 upgoing cos(theta_z), 12 azimuth
E_AN = np.logspace(np.log10(0.3), np.log10(100.0), 30)
_DLOGE = np.log(E_AN[1] / E_AN[0])
E_EDGE = np.exp(np.linspace(np.log(0.3) - 0.5 * _DLOGE, np.log(100.0) + 0.5 * _DLOGE, 31))
dE_AN = np.diff(E_EDGE)
CZ_AN = np.arange(-0.05, -1.0, -0.10)
CZ_EDGE = np.linspace(-1.0, 0.0, 11)
PH_AN = np.arange(15.0, 360.0, 30.0)
dOMEGA = 0.10 * np.radians(30.0)

ALPHAS = [0, 1]
BETAS = [0, 1]
# Flux table columns: (col_idx, flavor_alpha [0=e, 1=mu], is_nubar [0=nu, 1=nubar])
COL_AB = [(0, 1, 0), (1, 1, 1), (2, 0, 0), (3, 0, 1)]

P_3SIGMA = 2.0 * norm.sf(3.0)
C_3SIG = {q: float(chi2_dist.isf(P_3SIGMA, q)) for q in (1, 2, 3, 5)}

_erfv = np.vectorize(math.erf)

# Literature-aligned 8-facility specifications (Table I & Supplementary Table II)
EXP_TABLE = {
    "ORCA": dict(
        lat=42.80, lon=6.03, fluxdir="KM3NeT-ORCA", mass_g=6.98 * MT, eff=0.80, thresh=2.00,
        samples=[("e-like", 0, [0, 1, 2, 3]), ("mu-like", 1, [0, 1, 2, 3])],
        sigE={"e-like": (27.5, 0.0), "mu-like": (30.0, 0.0)}, sigt_deg=7.5,
    ),
    "Upgrade": dict(
        lat=-89.99, lon=0.00, fluxdir="IceCube-Upgrade", mass_g=2.0 * MT, eff=0.70, thresh=1.00,
        samples=[("e-like", 0, [0, 1, 2, 3]), ("mu-like", 1, [0, 1, 2, 3])],
        sigE={"e-like": (12.5, 0.0), "mu-like": (12.5, 0.0)}, sigt_deg=7.5,
    ),
    "DeepCore": dict(
        lat=-89.99, lon=0.00, fluxdir="IceCube-DeepCore", mass_g=10.0 * MT, eff=0.60, thresh=5.00,
        samples=[("e-like", 0, [0, 1, 2, 3]), ("mu-like", 1, [0, 1, 2, 3])],
        sigE={"e-like": (25.0, 0.0), "mu-like": (25.0, 0.0)}, sigt_deg=15.0,
    ),
    "ESSnuSB": dict(
        lat=58.10, lon=15.10, fluxdir="ESSnuSB", mass_g=540.0 * KT, eff=0.80, thresh=1.00,
        samples=[("e-like", 0, [0, 1, 2, 3]), ("mu-like", 1, [0, 1, 2, 3])],
        sigE={"e-like": "step30_10", "mu-like": "step30_10"}, sigt_deg=10.0,
    ),
    "INO-ICAL": dict(
        lat=10.00, lon=77.30, fluxdir="INO-ICAL", mass_g=50.0 * KT, eff=0.85, thresh=1.00,
        samples=[("mu-", 1, [0, 2]), ("mu+", 1, [1, 3])],
        sigE={"mu-": (10.0, 0.0), "mu+": (10.0, 0.0)}, sigt_deg=1.0,
    ),
    "Hyper-K": dict(
        lat=36.42, lon=137.31, fluxdir="Hyper-K(2027)", mass_g=187.0 * KT, eff=0.80, thresh=1.00,
        samples=[("e-like", 0, [0, 1, 2, 3]), ("mu-like", 1, [0, 1, 2, 3])],
        sigE={"e-like": (30.0, 0.0), "mu-like": (30.0, 0.0)}, sigt_deg=20.0,
    ),
    "DUNE": dict(
        lat=44.35, lon=-103.79, fluxdir="DUNE", mass_g=40.0 * KT, eff=0.85, thresh=0.50,
        samples=[("e-like", 0, [0, 1, 2, 3]), ("mu-like", 1, [0, 1, 2, 3])],
        sigE={"e-like": (13.0, 0.0), "mu-like": (17.5, 0.0)}, sigt_deg=7.5,
    ),
    "Super-K": dict(
        lat=36.42, lon=137.31, fluxdir="Super-K", mass_g=22.5 * KT, eff=0.80, thresh=0.30,
        samples=[("e-like", 0, [0, 1, 2, 3]), ("mu-like", 1, [0, 1, 2, 3])],
        sigE={"e-like": (30.0, 0.0), "mu-like": (30.0, 0.0)}, sigt_deg=20.0,
    ),
}


def xcc(E: np.ndarray, is_nu_bar: bool) -> np.ndarray:
    """Linear isoscalar CC cross-section parameterization [cm^2 / nucleon] (Formaggio & Zeller 2012)."""
    a, b = (0.034, 0.34) if is_nu_bar else (0.068, 0.67)
    return 1e-38 * (a + b * E)


def build_pmns(th12: float, th13: float, th23: float, dcp: float) -> np.ndarray:
    """Standard PDG 3-flavor PMNS unitary mixing matrix."""
    c12, s12 = math.cos(th12), math.sin(th12)
    c13, s13 = math.cos(th13), math.sin(th13)
    c23, s23 = math.cos(th23), math.sin(th23)
    ed = np.exp(-1j * dcp)
    R23 = np.array([[1.0, 0.0, 0.0], [0.0, c23, s23], [0.0, -s23, c23]], dtype=np.complex128)
    R13 = np.array([[c13, 0.0, s13 * ed], [0.0, 1.0, 0.0], [-s13 * np.conj(ed), 0.0, c13]], dtype=np.complex128)
    R12 = np.array([[c12, s12, 0.0], [-s12, c12, 0.0], [0.0, 0.0, 1.0]], dtype=np.complex128)
    return R23 @ R13 @ R12


def _parse_interval(s: str) -> tuple[float, float]:
    nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", s)
    return (float(nums[0]), float(nums[1]))


def load_daemon_flux(fluxdir: str) -> np.ndarray:
    """Load site-calibrated daemonflux atmospheric neutrino tables [cm^-2 s^-1 sr^-1 GeV^-1]."""
    sub = DATA_DIR / "daemonflux" / fluxdir
    fname = sorted(f for f in os.listdir(sub) if f.endswith(".d"))[0]
    blocks = []
    with open(sub / fname, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("average"):
                cs = line.split("cosZ =")[1].split(",")[0]
                ps = line.split("phi_Az =")[1].split(",")[0]
                blocks.append((_parse_interval(cs), _parse_interval(ps), []))
            elif line.startswith("Enu"):
                continue
            else:
                parts = line.split()
                if len(parts) == 5 and blocks:
                    blocks[-1][2].append([float(x) for x in parts])
    cz_e = np.array(sorted({b[0] for b in blocks}, reverse=True))
    ph_e = np.array(sorted({b[1] for b in blocks}))
    E_tab = np.array([r[0] for r in blocks[0][2]])
    flux_tab = np.zeros((len(cz_e), len(ph_e), len(E_tab), 4))
    for cz, ph, rows in blocks:
        iz = int(np.where((cz_e[:, 0] == cz[0]) & (cz_e[:, 1] == cz[1]))[0][0])
        ip = int(np.where((ph_e[:, 0] == ph[0]) & (ph_e[:, 1] == ph[1]))[0][0])
        flux_tab[iz, ip] = np.array(rows)[:, 1:5]
    lg_f = np.log(flux_tab[10:])  # upgoing bins cos(theta_z) < 0
    out = np.empty((10, 12, len(E_AN), 4))
    for iz in range(10):
        for ip in range(12):
            for c in range(4):
                out[iz, ip, :, c] = np.exp(np.interp(np.log(E_AN), np.log(E_tab), lg_f[iz, ip, :, c]))
    return out * 1e-4  # m^-2 -> cm^-2


def sigE_frac(spec, E: np.ndarray) -> np.ndarray:
    if isinstance(spec, str) and spec == "step30_10":
        return np.where(E < 1.0, 0.30, 0.10)
    a, b = spec
    return (a + b / np.sqrt(E)) / 100.0


def migration_E(sig_frac: float) -> np.ndarray:
    """Probability-conserving Gaussian energy migration matrix."""
    if sig_frac <= 0.0:
        return np.eye(len(E_AN))
    sig = sig_frac * E_AN
    cdf = lambda z: 0.5 * (1.0 + _erfv(z / np.sqrt(2.0)))
    hi = (E_EDGE[1:, None] - E_AN[None, :]) / sig[None, :]
    lo = (E_EDGE[:-1, None] - E_AN[None, :]) / sig[None, :]
    M = cdf(hi) - cdf(lo)
    M[0, :] += cdf((E_EDGE[0] - E_AN) / sig)
    M[-1, :] += 1.0 - cdf((E_EDGE[-1] - E_AN) / sig)
    return M


def migration_E_spec(spec) -> np.ndarray:
    sig = sigE_frac(spec, E_AN) * E_AN
    cdf = lambda z: 0.5 * (1.0 + _erfv(z / np.sqrt(2.0)))
    hi = (E_EDGE[1:, None] - E_AN[None, :]) / sig[None, :]
    lo = (E_EDGE[:-1, None] - E_AN[None, :]) / sig[None, :]
    M = cdf(hi) - cdf(lo)
    M[0, :] += cdf((E_EDGE[0] - E_AN) / sig)
    M[-1, :] += 1.0 - cdf((E_EDGE[-1] - E_AN) / sig)
    return M


def migration_Z(sigt_deg: float, seed: int = 20260904, n: int = 200000) -> np.ndarray:
    """Monte-Carlo zenith migration matrix for an isotropic Gaussian PSF of width sigt_deg."""
    s = np.radians(sigt_deg)
    if s < 0.02:
        return np.eye(10)
    rng = np.random.default_rng(seed)
    psi = s * np.sqrt(-2.0 * np.log(1.0 - rng.random(n)))
    eta = 2.0 * np.pi * rng.random(n)
    M = np.zeros((10, 10))
    for it in range(10):
        ct = CZ_AN[it]
        st = np.sqrt(1.0 - ct * ct)
        cr = ct * np.cos(psi) + st * np.sin(psi) * np.cos(eta)
        M[:, it] = np.histogram(cr, bins=CZ_EDGE)[0][::-1] / n
    return M


def sample_spec(mode: str):
    if mode == "e+mu":
        return [("e-like", 0, [0, 1, 2, 3]), ("mu-like", 1, [0, 1, 2, 3])]
    if mode == "mu_only":
        return [("mu-like", 1, [0, 1, 2, 3])]
    if mode == "e_only":
        return [("e-like", 0, [0, 1, 2, 3])]
    if mode == "mu_cid":
        return [("mu-", 1, [0, 2]), ("mu+", 1, [1, 3])]
    if mode == "e+mu_cid":
        return [("e-like", 0, [0, 1, 2, 3]), ("mu-", 1, [0, 2]), ("mu+", 1, [1, 3])]
    if mode == "full_cid":
        return [("e-", 0, [0, 2]), ("e+", 0, [1, 3]), ("mu-", 1, [0, 2]), ("mu+", 1, [1, 3])]
    raise ValueError(f"Unknown sample mode: {mode}")


def group_from_F(Fmat: np.ndarray, z_idx, n_tot: int) -> float:
    """Exact Schur-complement profiled group Fisher chi^2."""
    z = list(z_idx)
    u = [k for k in range(n_tot) if k not in z]
    Fzz = Fmat[np.ix_(z, z)]
    ones = np.ones(len(z))
    if not u:
        return max(float(ones @ Fzz @ ones), 0.0)
    Fzu = Fmat[np.ix_(z, u)]
    Fuu = Fmat[np.ix_(u, u)]
    return max(float(ones @ (Fzz - Fzu @ np.linalg.pinv(Fuu, rcond=1e-12) @ Fzu.T) @ ones), 0.0)


def build_reconstructed_rates(P0: np.ndarray, dP: np.ndarray, cfg: dict):
    """Build smeared annual baseline counts N0 and template differentials NC."""
    flux = load_daemon_flux(cfg["fluxdir"])
    samples = cfg["samples"]
    n_t = dP.shape[0]
    K_const = cfg["mass_g"] * cfg["eff"] * NA_PER_G * dOMEGA * dE_AN
    R0 = np.zeros((len(samples), 10, 12, len(E_AN)))
    RC = np.zeros((len(samples), n_t, 10, 12, len(E_AN)))
    for col, alpha, nb in COL_AB:
        ia = ALPHAS.index(alpha)
        sig = xcc(E_AN, bool(nb))
        Phi = flux[:, :, :, col]
        w = K_const[None, None, :] * Phi * sig[None, None, :]
        for isam, (_lab, beta, cols) in enumerate(samples):
            if col not in cols:
                continue
            ib = BETAS.index(beta)
            R0[isam] += w * P0[nb, :, :, ia, ib][:, None, :]
            for k in range(n_t):
                RC[isam, k] += w * dP[k, :, :, :, nb, ia, ib]

    mZ = migration_Z(cfg["sigt_deg"])
    N0 = np.zeros_like(R0)
    NC = np.zeros_like(RC)
    for isam, (lab, _beta, _cols) in enumerate(samples):
        mE = migration_E_spec(cfg["sigE"][lab])
        x0 = np.tensordot(mZ, R0[isam], axes=(1, 0))
        N0[isam] = np.moveaxis(np.tensordot(mE, x0, axes=(1, 2)), 0, 2)
        for k in range(n_t):
            xc = np.tensordot(mZ, RC[isam, k], axes=(1, 0))
            NC[isam, k] = np.moveaxis(np.tensordot(mE, xc, axes=(1, 2)), 0, 2)

    keep = E_AN >= cfg["thresh"]
    N0[..., ~keep] = 0.0
    NC[..., ~keep] = 0.0
    return N0 * SEC_PER_YR, NC * SEC_PER_YR


def exact_poisson_deviance(N0_list, NC_list, f_true: np.ndarray, zero_idx) -> float:
    """Profiled Poisson likelihood-ratio chi^2 per year via damped Newton-Raphson."""
    n_t = len(f_true)
    free_idx = [i for i in range(n_t) if i not in zero_idx]

    r0_all, dr_all = [], []
    for N0, NC in zip(N0_list, NC_list):
        m = N0 > 0
        r0_all.append(N0[m])
        dr_all.append(np.stack([NC[:, k][m] for k in range(n_t)], axis=0))
    r0 = np.concatenate(r0_all)
    dr = np.concatenate(dr_all, axis=1)
    D = r0 + np.tensordot(f_true, dr, axes=(0, 0))

    def eval_val(f_free):
        f = np.zeros(n_t, dtype=np.float64)
        for p, idx_f in enumerate(free_idx):
            f[idx_f] = f_free[p]
        mu = r0 + np.tensordot(f, dr, axes=(0, 0))
        if np.any(mu <= 0):
            return 1e30, mu
        return float(2.0 * np.sum(mu - D + D * np.log(D / mu))), mu

    if not free_idx:
        val, _ = eval_val([])
        return max(val, 0.0)

    F = (dr * (1.0 / r0)[None, :]) @ dr.T
    F_uu = F[np.ix_(free_idx, free_idx)]
    F_uz = F[np.ix_(free_idx, list(zero_idx))]
    f_z = np.array([f_true[i] for i in zero_idx], dtype=np.float64)
    f_cur = np.array([f_true[i] for i in free_idx], dtype=np.float64) + np.linalg.pinv(F_uu, rcond=1e-14) @ (F_uz @ f_z)

    dr_u = dr[free_idx]
    val, mu = eval_val(f_cur)
    if val >= 1e29:
        f_cur = np.array([f_true[i] for i in free_idx], dtype=np.float64)
        val, mu = eval_val(f_cur)

    for _ in range(30):
        grad = 2.0 * (dr_u @ (1.0 - D / mu))
        hess = 2.0 * ((dr_u * (D / (mu * mu))[None, :]) @ dr_u.T)
        step = -np.linalg.pinv(hess, rcond=1e-14) @ grad
        if np.linalg.norm(step) < 1e-13 * (1.0 + np.linalg.norm(f_cur)):
            break
        alpha = 1.0
        while alpha > 1e-8:
            cand = f_cur + alpha * step
            cval, cmu = eval_val(cand)
            if cval <= val + 1e-15:
                f_cur, val, mu = cand, cval, cmu
                break
            alpha *= 0.5
        else:
            break
    return max(float(val), 0.0)


def eval_detector(P0, dP, flux, *, mass_mt=1.0, eff=0.80, thresh=1.0, mE, mZ, mode="e+mu"):
    """Evaluate Fisher matrix and profiled group sensitivities for a generic detector design."""
    samples = sample_spec(mode)
    n_t = dP.shape[0]
    K_const = (mass_mt * MT) * eff * NA_PER_G * dOMEGA * dE_AN
    R0 = np.zeros((len(samples), 10, 12, len(E_AN)))
    RC = np.zeros((len(samples), n_t, 10, 12, len(E_AN)))
    for col, alpha, nb in COL_AB:
        ia = ALPHAS.index(alpha)
        sig = xcc(E_AN, bool(nb))
        Phi = flux[:, :, :, col]
        w = K_const[None, None, :] * Phi * sig[None, None, :]
        for isam, (_lab, beta, cols) in enumerate(samples):
            if col not in cols:
                continue
            ib = BETAS.index(beta)
            R0[isam] += w * P0[nb, :, :, ia, ib][:, None, :]
            for k in range(n_t):
                RC[isam, k] += w * dP[k, :, :, :, nb, ia, ib]
    N0 = np.zeros_like(R0)
    NC = np.zeros_like(RC)
    for isam, (lab, _beta, _cols) in enumerate(samples):
        mE_i = mE[lab] if isinstance(mE, dict) else mE
        x0 = np.tensordot(mZ, R0[isam], axes=(1, 0))
        N0[isam] = np.moveaxis(np.tensordot(mE_i, x0, axes=(1, 2)), 0, 2)
        for k in range(n_t):
            xc = np.tensordot(mZ, RC[isam, k], axes=(1, 0))
            NC[isam, k] = np.moveaxis(np.tensordot(mE_i, xc, axes=(1, 2)), 0, 2)
    keep = E_AN >= thresh
    N0[..., ~keep] = 0.0
    NC[..., ~keep] = 0.0
    pos = N0 > 0
    invN0 = np.zeros_like(N0)
    invN0[pos] = 1.0 / N0[pos]
    F = np.zeros((n_t, n_t))
    for i in range(n_t):
        for j in range(i, n_t):
            F[i, j] = F[j, i] = float(np.sum(NC[:, i] * NC[:, j] * invN0) * SEC_PER_YR)
    F5 = F[:5, :5] if n_t >= 5 else F
    dN_ll = NC[:, 0] + NC[:, 1]
    contrib = (dN_ll ** 2) * invN0 * SEC_PER_YR
    res = {
        "single": [float(F[i, i]) for i in range(n_t)],
        "F_matrix": F.tolist(),
        "llsvp_group": group_from_F(F5, [0, 1], F5.shape[0]),
        "events_yr": float(np.sum(N0) * SEC_PER_YR),
        "e_bands_llsvp": {
            "0.3-2GeV": float(np.sum(contrib[..., (E_AN >= 0.3) & (E_AN < 2.0)])),
            "2-6GeV": float(np.sum(contrib[..., (E_AN >= 2.0) & (E_AN < 6.0)])),
            "6-12GeV": float(np.sum(contrib[..., (E_AN >= 6.0) & (E_AN < 12.0)])),
            "12-100GeV": float(np.sum(contrib[..., E_AN >= 12.0])),
        },
        "z_bands_llsvp": {
            "mantle_only": float(np.sum(contrib[:, :8, :, :])),
            "core_crossing": float(np.sum(contrib[:, 8:, :, :])),
        },
    }
    if n_t >= 5:
        res["plume_group"] = group_from_F(F5, [2, 3, 4], 5)
        res["all5_group"] = group_from_F(F5, [0, 1, 2, 3, 4], 5)
    if n_t >= 6:
        res["all13_plumes"] = float(F[5, 5])
    return res
