"""Fixed-threshold crossings, Hawaii-only null tails and frozen-kernel checks."""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
CAP = ROOT / 'network/frozen'
COLS = {'SEM': [0, 1, 2, 3, 4], 'S40': [5, 6, 2, 3, 4]}
TRIALS = 10000


def phi(x):
    return np.exp(-x*x/2) / np.sqrt(2*np.pi)


def simultaneous(z, rho):
    def integral(a, b):
        def pdf(t):
            return phi(t)*ndtr((b-3+rho*t)/np.sqrt(1-rho*rho))
        return quad(pdf, 3-a, np.inf, epsabs=1e-12, epsrel=1e-12)[0]
    p = integral(*z)
    assert abs(p-integral(*z[::-1])) < 1e-11
    return p


def paired_contrasts(data, gram, x, mass, rng):
    """Reuse each truth's Poisson samples across fits to isolate the fit change."""
    valid = data['base'] > 1e-30
    weight = 30000*mass*np.array([x, 1-x])
    base = (weight[:, None]*data['base'][valid]).ravel()
    shifts = (weight[:, None, None]*data['rates'][:, :, valid]).transpose(0, 2, 1).reshape(-1, 7)
    whitened = shifts/np.sqrt(base[:, None])
    np.testing.assert_allclose(whitened.T@whitened/(30000*mass), gram[:7, :7], atol=2e-16, rtol=1e-8)
    result = {}
    for truth, inject in COLS.items():
        mu = base + shifts[:, inject].sum(1)
        assert np.min(mu) > 0
        projections = []
        for fit, cols in COLS.items():
            # Work in rate space, and separately solve using the frozen Gram matrices.
            proj = np.linalg.pinv(whitened[:, cols])
            cov = proj@proj.T
            inv = np.linalg.inv(gram[np.ix_(cols, cols)])
            np.testing.assert_allclose(cov, inv/(30000*mass), rtol=2e-8, atol=1e-10)
            cross = inv@gram[np.ix_(cols, inject)]
            sd = np.sqrt(cov.diagonal())
            z = (proj@whitened[:, inject].sum(1)/sd)[:2]
            np.testing.assert_allclose(z, (cross.sum(1)/sd)[:2], rtol=1e-9)
            rho = cov[0, 1]/(sd[0]*sd[1])
            p = simultaneous(z, rho)
            m90 = brentq(lambda m: simultaneous(z*np.sqrt(m/mass), rho)-.9, 5, 60)
            # These are marginal tails at two specified nulls. With mismatched
            # templates, cross can mix the surviving province into the absent one.
            null_z = ((cross.sum(1)-cross.diagonal())/sd)[:2]
            if truth == fit:
                np.testing.assert_allclose(cross, np.eye(5), atol=1.e-10)
            for absent in (0, 1):
                amplitudes = np.ones(5)
                amplitudes[absent] = 0.
                mean = ((proj @ whitened[:, inject]) @ amplitudes / sd)[:2]
                np.testing.assert_allclose(mean[absent], null_z[absent], atol=1.e-10)
                both = simultaneous(mean, rho)
                assert both <= ndtr(mean[absent]-3) + 1.e-12
                if truth == fit:
                    assert both <= ndtr(-3.) + 1.e-12
            result[truth+'/'+fit] = dict(z=z.tolist(), rho=rho, power=p, fixed_share_m90=m90,
                                          local_null_tails=ndtr(null_z-3).tolist())
            projections.append((proj[:2]/sd[:2, None]/np.sqrt(base)).T)
        design = np.hstack(projections)
        hits = np.zeros(2, dtype=int)
        for _ in range(TRIALS//100):
            values = (rng.poisson(mu, (100, len(mu)))-base)@design
            hits += (values.reshape(100, 2, 2)>3).all(axis=2).sum(0)
        for fit, hit in zip(COLS, hits, strict=True):
            row = result[truth+'/'+fit]
            p = row['power']
            assert abs(hit/TRIALS-p) < 5*np.sqrt(p*(1-p)/TRIALS)
            row.update(trials=TRIALS, hits=int(hit))
    return result


def tail(r, mu):
    """Condition on the Gaussian residual of Hawaii given the tested coefficient."""
    d = 1-r*r
    def integrand(t):
        b = mu+np.sqrt(d)*t
        def residual(z):
            return z*z + min(0., b)**2/d - min(0., b+r*z)**2 - 9
        center = min(0., b)*r/d
        lo = brentq(residual, center-50, center)
        hi = brentq(residual, center, center+50)
        return phi(t)*(ndtr(lo)+ndtr(-hi))
    return quad(integrand, -10, 10, epsabs=1e-12, epsrel=1e-10, points=[-mu/np.sqrt(d)])[0]


def hawaii(fisher, rng):
    cov = np.linalg.inv(fisher)
    assert abs(tail(0., 0.)-2*ndtr(-3)) < 1e-12
    out = []
    for i in (0, 1):
        for f in (1., 0.):
            rho = cov[i, 2]/np.sqrt(cov[i, i]*cov[2, 2])
            p = tail(rho, f/np.sqrt(cov[2, 2]))
            # Independent five-dimensional simulation via distances to affine faces.
            def distance(y, indices):
                a = y[:, indices]
                return (a@np.linalg.inv(cov[np.ix_(indices, indices)])*a).sum(1)
            hits = 0
            for _ in range(40):
                y = rng.multivariate_normal(np.zeros(5), cov, 25000)
                y[:, 2] += f
                h0 = y[:, 2]-cov[2, i]*y[:, i]/cov[i, i]
                q = np.where(h0>=0, distance(y, [i]), distance(y, [i, 2]))
                q -= np.where(y[:, 2]>=0, 0., distance(y, [2]))
                assert q.min() > -1e-10
                hits += int((q>9).sum())
            assert abs(hits/1e6-p) < 5*np.sqrt(p*(1-p)/1e6)
            out.append(dict(null=i, truth_H=f, tail=p, hits=hits, trials=1000000))
    return out


def main():
    ref = json.loads((CAP/'sem.json').read_text())
    c = json.loads((CAP/'constraints.json').read_text())['nonnegative']
    prior = json.loads((ROOT/'power/results.json').read_text())
    grid = np.load(CAP/'grid.npz')
    coords, F = grid['coords'].tolist(), grid['F']
    data = np.load(ROOT/'power/pair_rates.npz')
    np.testing.assert_array_equal(data['coords'], ref['pair_xy'])
    i, j = [coords.index(site) for site in ref['pair_xy']]
    out = {}
    rng = np.random.default_rng(140731)
    for label, x, mass in [('nominal', ref['top'][0]['x'], ref['pair_upper']),
                           ('p90', ref['pair']['p90']['x'], ref['pair']['p90']['mass_Gt'])]:
        G = x*F[i]+(1-x)*F[j]
        rows = paired_contrasts(data, G, x, mass, rng)
        for key, old in [('SEM/SEM', 'matched'), ('S40/SEM', 'mismatch')]:
            assert abs(rows[key]['power']-prior[label][old]['power']) < 1.e-10
        out[label] = dict(share=x, mass=mass, rows=rows)
    ids = [coords.index(s) for s in c['sites']]
    out['hawaii'] = hawaii(30000*c['upper']*np.einsum('s,sij->ij', c['weights'], F[ids, :5, :5]), rng)
    t, u = np.load(ROOT/'network/comparison/step20.npz'), np.load(CAP/'control.npz')
    np.testing.assert_array_equal(t['coords'], u['coords'])
    sd = np.sqrt(t['F'].diagonal(axis1=1, axis2=2))
    out['scaled_difference'] = np.max(np.abs(u['b12_0']-t['F'])/sd[:, None, :]/sd[:, :, None])
    assert out['scaled_difference'] < 3.e-9
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
