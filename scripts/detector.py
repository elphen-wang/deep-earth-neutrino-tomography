"""Shared angular grid, flux lookup and profiled contrasts."""
from __future__ import annotations

import json, math, os, queue, sys, threading, time
from pathlib import Path
import cupy as cp
import numpy as np
from scipy.stats import chi2 as chi2_dist, norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from flux_inputs import read_flux
import earth_model_3d as em3d
import gpu_exact_oscprob as geo
import propagation as rega

SEC_PER_YR = 3.156e7; NA_PER_G = 6.022e23; MT = 1e12
# Flux/propagation sample points only. Event integrals use facilities.E_EDGE.
E_AN = np.logspace(np.log10(0.3), np.log10(100.0), 30)
CZ_AN = np.arange(-0.05, -1.0, -0.10); CZ_EDGE = np.linspace(-1.0, 0.0, 11)
dOMEGA = 0.10 * np.radians(30.0)
COL_AB = [(0, 1, 0), (1, 1, 1), (2, 0, 0), (3, 0, 1)]
C_3SIG = {q: float(chi2_dist.isf(2.0 * norm.sf(3.0), q)) for q in (1, 2, 3, 5)}
_erfv = np.vectorize(math.erf)

def load_flux(fluxdir):
    return read_flux(ROOT, fluxdir, E_AN)


def group_from_F(Fmat, z_idx, n_tot):
    z = list(z_idx); u = [k for k in range(n_tot) if k not in z]
    Fzz = Fmat[np.ix_(z, z)]; ones = np.ones(len(z))
    if not u: return max(float(ones @ Fzz @ ones), 0.0)
    Fzu = Fmat[np.ix_(z, u)]; Fuu = Fmat[np.ix_(u, u)]
    return max(float(ones @ (Fzz - Fzu @ np.linalg.pinv(Fuu, rcond=1e-12) @ Fzu.T) @ ones), 0.0)
