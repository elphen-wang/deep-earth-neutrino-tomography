"""Check the finite profile endpoints at fixed geometry with the production GPU.
Run from the DGX project root. The script prints JSON and writes no project files.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("scripts/physics").resolve()))
import response_studies as rc


def profiles():
    depth = rc.sem_dep[:, None, None]
    radius = 6371. - depth
    weight = radius**2 * np.abs(np.gradient(rc.sem_dep))[:, None, None]
    weight = weight * np.cos(np.deg2rad(rc.sem_lat))[None, :, None]
    lon = np.ones(len(rc.sem_lon))
    if np.isclose(rc.sem_lon[-1] - rc.sem_lon[0], 360.):
        lon[[0, -1]] = 0.5
    weight = weight * lon
    dense = rc.sem_tmpl[0] + rc.sem_tmpl[1]
    mask = dense > 0

    def layer(selection, mean):
        field = np.where(selection, dense, 0.)
        return field * (mean / np.average(dense[selection], weights=weight[selection]))

    thin = layer(mask & (depth >= 2791.), 0.015)
    strat = thin + layer(mask & (depth < 2791.), -0.005)
    shell = np.broadcast_to(0.005 * (depth >= 2224.), dense.shape)
    return np.stack([*rc.sem_tmpl[:5], shell, dense, -dense, strat, thin]).astype('f4')


def contrasts(fisher, free_shell):
    # Columns 6..9 contain simultaneous two-province propagation at each endpoint.
    nuisance = [2, 3, 4] + ([5] if free_shell else [])
    cross = fisher[:, nuisance]
    proj = fisher - cross @ np.linalg.solve(fisher[np.ix_(nuisance, nuisance)], cross.T)
    unit = np.eye(len(fisher))
    dense = unit[6]
    out = {}
    for name, v in [('zero', dense), ('negative', dense-unit[7]),
                    ('stratified', dense-unit[8]), ('thin', dense-unit[9]),
                    ('linear_zero', unit[0]+unit[1])]:
        out[name] = 9. / (30000 * (v @ proj @ v))
    # Squared residual of the positive shift projected off the thin response.
    # This is a shape diagnostic in rate space, without a discovery calibration.
    out['thin_fit_scale'] = proj[9, 6] / proj[9, 9]
    out['thin_residual_fraction'] = 1. - proj[9, 6]**2 / (proj[6, 6]*proj[9, 9])
    return out


def main():
    grid = rc.geo.ExactGPUGrid(rc.sem_dep, rc.sem_lat, rc.sem_lon, profiles())
    sites = rc.CAND_SITES + [('Hawaii_24N_157W', 24., -157.)]
    names, lat, lon = zip(*sites)
    base, shifts = rc.run_prop_180(list(lat), list(lon), grid)
    result = {}
    for name, shift in zip(names, shifts, strict=True):
        f = rc.eval_fisher_site(base, shift, rc.flux_orca)
        hr = rc.eval_fisher_site(base, shift, rc.flux_orca, sigE=0.10, sigZ=2.,
                                 eff=0.85, mode='full_cid')
        np.linalg.cholesky(f[:6, :6])
        row = dict(fixed=contrasts(f, False), shell=contrasts(f, True),
                   plume_dense_Gt=(0.0003/np.diag(f)[2:5]).tolist(),
                   plume_hr_Gt=(0.0003/np.diag(hr)[2:5]).tolist(),
                   fisher=f.tolist())
        result[name] = row
    np.testing.assert_allclose(result[names[0]]['fixed']['linear_zero'], 4.78, atol=.005)
    np.testing.assert_allclose(min(result[names[-1]]['plume_hr_Gt']), 76.8, atol=.05)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
