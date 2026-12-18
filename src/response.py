"""Flux tabulation and profiled Fisher information."""

import re
from pathlib import Path
import numpy as np
import earth_model_3d as em3d
import exact_propagator_gpu as geo
from detector_model import E_AN

__all__ = ["em3d", "geo", "rega", "load_flux", "group_from_F"]
rega = geo
ROOT = Path(__file__).resolve().parents[1]


def load_flux(fluxdir):
    fdir = sorted((ROOT / "data" / "daemonflux" / fluxdir).glob("*.d"))
    (fpath,) = fdir
    blocks = []
    with open(fpath) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("average"):
                cs = [
                    float(x)
                    for x in re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", line.split("cosZ =")[1].split(",")[0])
                ]
                ps = [
                    float(x)
                    for x in re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", line.split("phi_Az =")[1].split(",")[0])
                ]
                blocks.append(((cs[0], cs[1]), (ps[0], ps[1]), []))
            elif line.startswith("Enu"):
                continue
            else:
                parts = line.split()
                if len(parts) == 5 and blocks:
                    blocks[-1][2].append([float(x) for x in parts])
    cz_e = np.array(sorted({b[0] for b in blocks}, reverse=True))
    ph_e = np.array(sorted({b[1] for b in blocks}))
    E_tab = np.array([r[0] for r in blocks[0][2]])
    ft = np.zeros((len(cz_e), len(ph_e), len(E_tab), 4))
    for cz, ph, rows in blocks:
        iz = int(np.where((cz_e[:, 0] == cz[0]) & (cz_e[:, 1] == cz[1]))[0][0])
        ip = int(np.where((ph_e[:, 0] == ph[0]) & (ph_e[:, 1] == ph[1]))[0][0])
        ft[iz, ip] = np.array(rows)[:, 1:5]
    lg = np.log(ft[10:])
    out = np.empty((10, 12, len(E_AN), 4))
    for iz in range(10):
        for ip in range(12):
            for c in range(4):
                out[iz, ip, :, c] = np.exp(np.interp(np.log(E_AN), np.log(E_tab), lg[iz, ip, :, c]))
    return out * 1e-4


def group_from_F(Fmat, z_idx, n_tot):
    z = list(z_idx)
    u = [k for k in range(n_tot) if k not in z]
    Fzz = Fmat[np.ix_(z, z)]
    ones = np.ones(len(z))
    if not u:
        return max(float(ones @ Fzz @ ones), 0.0)
    Fzu = Fmat[np.ix_(z, u)]
    Fuu = Fmat[np.ix_(u, u)]
    return max(float(ones @ (Fzz - Fzu @ np.linalg.pinv(Fuu, rcond=1e-12) @ Fzu.T) @ ones), 0.0)
