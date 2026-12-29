"""Read the production 20 by 12 atmospheric flux format in its native units."""
import re
from pathlib import Path

import numpy as np


def read_flux(root, fluxdir, energies):
    fdir = sorted((Path(root) / "input_data" / "daemonflux" / fluxdir).glob("*.d"))
    if len(fdir) != 1:
        raise ValueError(f"Expected exactly one flux table for {fluxdir}, found {len(fdir)}")
    fpath = fdir[0]
    blocks = []
    header = re.compile(r"average flux in \[cosZ\s*=\s*(\S+)\s+--\s+(\S+),\s*phi_Az\s*=\s*(\S+)\s+--\s+(\S+)\]")
    need_columns = False
    with fpath.open(encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            match = header.fullmatch(line)
            if need_columns:
                if line.split() != "Enu(GeV) NuMu NuMubar NuE NuEbar (m^2 sec sr GeV)^-1".split():
                    raise ValueError(f"Unexpected flux columns at {fpath}:{number}")
                need_columns = False
            elif match:
                z1, z2, a1, a2 = map(float, match.groups())
                blocks.append(((z1, z2), (a1, a2), []))
                need_columns = True
            elif blocks and len(line.split()) == 5:
                blocks[-1][2].append(list(map(float, line.split())))
            else:
                raise ValueError(f"Malformed row at {fpath}:{number}")
    cz_e = np.array(sorted({b[0] for b in blocks}, reverse=True))
    ph_e = np.array(sorted({b[1] for b in blocks}))
    if (len(cz_e) != 20 or len(ph_e) != 12 or len(blocks) != 240
            or len({(z, a) for z, a, _ in blocks}) != 240):
        raise ValueError(f"Incomplete or duplicate direction blocks in {fpath}")
    if (not np.array_equal(cz_e, [(i/10, (i+1)/10) for i in range(9, -11, -1)])
            or not np.array_equal(ph_e, [(i, i+30) for i in range(0, 360, 30)])):
        raise ValueError(f"Incorrect zenith or azimuth grid in {fpath}")
    E_tab = np.array([r[0] for r in blocks[0][2]])
    if len(E_tab) < 2 or np.any(np.diff(E_tab) <= 0):
        raise ValueError(f"Invalid energy axis in {fpath}")
    energies = np.asarray(energies, dtype=float)
    if (energies.ndim != 1 or not np.isfinite(energies).all()
            or (energies < E_tab[0]).any() or (energies > E_tab[-1]).any()):
        raise ValueError(f"Invalid interpolation energies for {fpath}")
    ft = np.zeros((len(cz_e), len(ph_e), len(E_tab), 4))
    for cz, ph, rows in blocks:
        iz = int(np.where((cz_e[:,0]==cz[0])&(cz_e[:,1]==cz[1]))[0][0])
        ip = int(np.where((ph_e[:,0]==ph[0])&(ph_e[:,1]==ph[1]))[0][0])
        table = np.asarray(rows)
        # The distributed tables are strictly positive. A true zero would
        # need a different interpolant, never an implicit logarithmic floor.
        if (table.shape != (len(E_tab), 5) or not np.isfinite(table).all()
                or (table <= 0).any() or not np.array_equal(table[:, 0], E_tab)):
            raise ValueError(f"Invalid log-interpolation inputs at {cz}, {ph} in {fpath}")
        ft[iz, ip] = table[:, 1:5]
    lg = np.log(ft[10:])
    out = np.empty((10, 12, len(energies), 4))
    for iz in range(10):
        for ip in range(12):
            for c in range(4):
                out[iz, ip, :, c] = np.exp(np.interp(np.log(energies), np.log(E_tab), lg[iz, ip, :, c]))
    return out * 1e-4
