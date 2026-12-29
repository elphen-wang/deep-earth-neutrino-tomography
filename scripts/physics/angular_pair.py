"""Check the Somali-Pacific pair under node-level 2D angular migration.
Run from the project root. Use the same deflection draws as suite 4 and
contract each quadrature node directly into the reconstructed directions.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, str(Path("scripts/physics").resolve()))
import response_studies as rc
from network_bounds import pair


def migration():
    u, v = qmc.Sobol(2, scramble=True, seed=20261218).random_base2(17).T
    angle = np.deg2rad(5.) * np.sqrt(-2 * np.log1p(-u))
    forward = np.cos(angle)
    along = np.sin(angle) * np.cos(2*np.pi*v)
    across = np.sin(angle) * np.sin(2*np.pi*v)
    sector = np.pi/6
    offset = np.random.default_rng(20261218).uniform(0., sector, len(u))
    matrix = np.zeros((10, 16, 10, 12))
    for ij, c in np.ndenumerate(rc.prem16['CZ_SUB']):
        s = np.sqrt(1-c*c)
        z = c*forward - s*along
        az = np.arctan2(across, s*forward+c*along) + offset
        zen = np.floor(-10*z).astype(int)
        phi = np.floor(az / sector).astype(int) % 12
        keep = (zen >= 0) & (zen < 10)
        counts = np.bincount((12*zen+phi)[keep], minlength=120)
        matrix[ij] = counts.reshape(10, 12) / len(u)
    return matrix


def main():
    grid = rc.geo.ExactGPUGrid(rc.sem_dep, rc.sem_lat, rc.sem_lon, rc.sem_tmpl[:5])
    prem = rc.prem16
    response = migration()
    lat, lon = [9., -58.], [52., -171.]
    # Per sample and direction, retain the reference and five independent shifts.
    rates = np.zeros((2, 6, 2, 10, 12, 180))
    exposure = rc.MT * .80 * rc.NA_PER_G * rc.SEC_PER_YR * rc.dOMEGA
    for step, energies in enumerate(rc.sub_E):
        hr, hi, tables = rc.build_prem_tables_custom(prem, 16, energies)
        sl = slice(step, None, rc.N_SUB)
        w = rc.flux_orca[:, sl] * (exposure * rc.dE_FLAT[sl])[None, :, None]
        for node in range(16):
            local = {(i, 0): tables[i, node] for i in range(10)}
            p0 = np.stack([rc.cp.asnumpy(local[i, 0]['P0_sub']).transpose(2, 0, 1)
                           for i in range(10)]).reshape(10, 30, 2, 2, 2)
            p0 *= rc.CZ_W16[:, node, None, None, None, None]
            single = {k: prem[k][:, node:node+1] for k in ('CZ_W', 'CZ_SUB')}
            dp = rc.eval_batch_az_gpu(lat, lon, single, 1, hr, hi, local, grid)
            true = np.zeros((2, 6, 2, 10, 12, 30))
            for col, alpha, sign in rc.COL_AB:
                flux = w[:, :, col] * rc.vc8.xcc_linear(energies, bool(sign))
                for beta in (0, 1):
                    true[:, 0, beta] += (flux * p0[:, :, sign, alpha, beta])[:, None, :]
                    true[:, 1:, beta] += flux[:, None, :] * dp[..., sign, alpha, beta]
            for shift in range(12):
                part = np.einsum('iz,sabipe->sabzpe', response[:, node, :, shift], true,
                                 optimize=True)
                rates[..., sl] += np.roll(part, shift, axis=4)
    energy = rc.vc8.migE_exact(.12, rc.E_FLAT, 1.)
    matrices = []
    for station in rates:
        reco = (station @ energy.T).reshape(6, -1)
        valid = reco[0] > 1.e-30
        whitened = reco[1:, valid] / np.sqrt(reco[0, valid])
        matrices.append(whitened @ whitened.T)
    joint = [rc.C_3SIG[2]/(30000*rc.joint_llsvp_stat(f, 5)) for f in matrices]
    np.testing.assert_allclose(joint, [5.59, 7.59], atol=.005)
    result = dict(joint_Gt=joint, fisher=np.asarray(matrices).tolist(),
                  pair=pair(*matrices, power=True))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
