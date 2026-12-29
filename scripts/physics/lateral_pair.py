"""Propagate depth-demeaned provinces and test the fixed Somali-Pacific pair.
Run from the project root. Only the province fields are demeaned, leaving the
nuisance plumes unchanged. No subsequent amplitude renormalization is applied.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("scripts/physics").resolve()))
import response_studies as rc
from network_bounds import pair


def main():
    area = np.cos(np.deg2rad(rc.sem_lat))[:, None] * np.ones(len(rc.sem_lon))
    if np.isclose(rc.sem_lon[-1] - rc.sem_lon[0], 360.):
        area[:, [0, -1]] *= 0.5
    area /= area.sum()
    t = rc.sem_tmpl[:5].copy()
    means = np.einsum('ijkl,kl->ij', t[:2], area)
    t[:2] -= means[:, :, None, None]
    np.testing.assert_allclose(np.einsum('ijkl,kl->ij', t[:2], area), 0, atol=1e-9)
    grid = rc.geo.ExactGPUGrid(rc.sem_dep, rc.sem_lat, rc.sem_lon, t)
    names, lat, lon = zip(*rc.CAND_SITES)
    base, shifts = rc.run_prop_180(list(lat), list(lon), grid)
    matrices = [rc.eval_fisher_site(base, dp, rc.flux_orca) for dp in shifts]
    joint = [rc.C_3SIG[2] / (3e4 * rc.joint_llsvp_stat(f, 5)) for f in matrices]
    np.testing.assert_allclose(joint, [8.86, 8.81, 11.74], atol=.005)
    result = dict(mean_2800_pct=100*means[:, np.argmin(abs(rc.sem_dep-2800))].sum(),
                  joint_Gt=joint, fisher=dict(zip(names, np.asarray(matrices).tolist())),
                  pair=pair(matrices[0], matrices[2], power=True))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
