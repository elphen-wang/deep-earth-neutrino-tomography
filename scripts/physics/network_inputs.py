"""Direct GPU check of the A+C response, local dipoles and a lower-octant NO point."""
import json
import numpy as np
import response_studies as rc


def local_projection(blocks, split):
    # Whiten first. Project independent station modes before summing the
    # matrices of the six shared amplitudes (including the common shell).
    energy = np.sqrt(rc.E_EDGE[1:] * rc.E_EDGE[:-1])
    band = np.searchsorted([2., 5., 12.], energy)
    group = band[None, :] + 4 * (np.arange(10)[:, None] >= 8)
    columns = []
    for flavor, (d, inv) in enumerate(blocks):
        if split:
            cell = np.eye(16)[group + 8 * flavor]
            dipoles = np.einsum("izpe,zek->ikzpe", d[11:], cell).reshape(32, 10, 12, 30)
            d = np.concatenate([d[:11], dipoles])
        columns.append((d * np.sqrt(inv)[None, :, None, :]).reshape(len(d), -1))
    rows = np.hstack(columns)
    phys, nuisance = rows[:6].T, rows[6:].T
    nuisance /= np.linalg.norm(nuisance, axis=0)
    coeff, _, rank, _ = np.linalg.lstsq(nuisance, phys, rcond=1e-12)
    if rank != nuisance.shape[1]:
        raise ArithmeticError("Unexpected rank of local nuisance matrix")
    projected = phys - nuisance @ coeff
    return projected.T @ projected


def main():
    shell = np.zeros_like(rc.sem_tmpl[0])
    shell[rc.sem_dep >= 2224.] = 0.005
    grid = rc.geo.ExactGPUGrid(rc.sem_dep, rc.sem_lat, rc.sem_lon,
                               np.concatenate([rc.sem_tmpl[:5], shell[None]]))
    report = {}
    for name, params in [('baseline', {}), ('NO_low', dict(s23=0.470))]:
        base, dp = rc.run_prop_180(rc.FAC7_LATS + [9., -58.], rc.FAC7_LONS + [52., -171.],
                                   grid, osc_kw=params)
        fac = dp[:7, :5]
        log = {}
        lr = rc.eval_poisson_lr_fac7(base, fac, diagnostics=log)
        fisher = rc.joint_llsvp_stat(rc.eval_fisher_fac7(base, fac), 5)
        row = dict(params=params, fit=log, years_lr=rc.C_3SIG[2]/lr,
                   years_fisher=rc.C_3SIG[2]/fisher)
        print(name, row, flush=True)
        for site, shift in zip(('A', 'C'), dp[7:], strict=True):
            blocks = []
            full, _ = rc.eval_with_systematics(base, shift, rc.flux_orca, response_blocks=blocks)
            row[site] = dict(full=full.tolist(), smooth=local_projection(blocks, False).tolist(),
                             split=local_projection(blocks, True).tolist())
        report[name] = row
    (rc.OUT_DIR / 'network_inputs.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
