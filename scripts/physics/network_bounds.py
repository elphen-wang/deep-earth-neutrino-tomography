"""Reproduce the screened network bounds and simultaneous power from saved inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
K = 9 / 30000  # nominal q=1 threshold divided by Mt yr per Gt over 30 yr
A, C = (9, 52), (-58, -171)


def optimize(fun):
    """Minimize on the unit interval, including both one-site limits."""
    result = minimize_scalar(fun, bounds=(0, 1), method="bounded", options={"xatol": 1e-12})
    if not result.success:
        raise ArithmeticError(result.message)
    x = min((0., result.x, 1.), key=fun)
    return dict(x=x, mass_Gt=fun(x))


def pair(left, right, power=False):
    def stats(x):
        cov = np.linalg.inv(x*left + (1-x)*right)[:2, :2]
        sd = np.sqrt(np.diag(cov))
        return K*sd**2, cov[0, 1]/np.prod(sd)

    result = optimize(lambda x: max(stats(x)[0]))
    if not power:
        return result
    masses, rho = stats(result['x'])
    result.update(rho=rho, marginal_Gt=masses.tolist(),
                  p_at_nominal=probability(result['mass_Gt'], masses, rho))
    for target in (.5, .9):
        def required(x):
            m, r = stats(x)
            return brentq(lambda v: probability(v, m, r)-target, 0., 10*max(m))
        optimum = optimize(required)
        if min(required(x) for x in np.linspace(0, 1, 101)) < optimum['mass_Gt']-1e-7:
            raise ArithmeticError("Power optimum failed grid check")
        result[f'p{int(100*target)}'] = optimum
    return result


def probability(mass, m, rho):
    # Integrate the conditional normal, avoiding randomized CDF quadrature.
    u, v = 3*(np.sqrt(mass/m)-1)
    scale = np.sqrt(1-rho*rho)
    return quad(lambda z: np.exp(-z*z/2)*ndtr((v-rho*z)/scale),
                -12., min(12., u), epsabs=1e-11)[0]/np.sqrt(2*np.pi)


def bounds(grid, etopo, prefix, joint):
    for k in ('lat_grid', 'lon_grid'):
        np.testing.assert_array_equal(grid[k], etopo[k])
    z = etopo['elevation_m']
    mask = (z >= -4500) & (z <= -2500)
    coords = list(zip(*[v[mask].astype(int).tolist() for v in
                        np.meshgrid(grid['lat_grid'], grid['lon_grid'], indexing='ij')]))
    a, b = [grid[prefix+k][mask] for k in ('tuzo', 'jason')]
    off = (grid[joint][mask]-a-b)/2
    if not np.all(a*b > off**2):
        raise ValueError("Non-positive two-parameter Fisher matrix")

    def matrix(site):
        i = coords.index(site)
        return np.array([[a[i], off[i]], [off[i], b[i]]])

    # The left/right derivatives of the convex upper envelope have opposite
    # signs at the minimum. Verify support and a matching diagonal allocation.
    slope = a-b
    lo, hi = 0., 1.
    for _ in range(60):
        mid = (lo+hi)/2
        if slope[np.argmax(b+mid*slope)] < 0:
            lo = mid
        else:
            hi = mid
    support = np.flatnonzero(np.isclose(b+mid*slope, (b+mid*slope).max(), rtol=1e-10, atol=0))
    i, j = sorted(support, key=lambda k: -slope[k])
    lam = (b[j]-b[i])/(slope[i]-slope[j])
    x = -slope[j]/(slope[i]-slope[j])
    if not (0 <= x <= 1 and 0 <= lam <= 1):
        raise ArithmeticError("Unsupported interior optimum")
    cap = (lam*a+(1-lam)*b).max()
    np.testing.assert_allclose([x*d[i]+(1-x)*d[j] for d in [a,b]], cap, rtol=1e-12, atol=0)
    best = np.minimum(a,b).argmax()
    single = K/min(a[best], b[best])
    return dict(count=len(coords), single_site=coords[best], single_Gt=single, weight=lam,
                cap=cap, bound_Gt=K/cap, support=[coords[i],coords[j]], diagonal_share=x,
                support_fit=pair(matrix(coords[i]), matrix(coords[j])), AC=pair(matrix(A),matrix(C)),
                single_p90_Gt=single*(1+ndtri(.9)/3)**2)


def main():
    files = [OUT/'semucb_global_grids.npz', ROOT/'input_data/etopo1_1deg.npz',
             OUT/'semucb_roadmap_results.json', OUT/'network_inputs.json']
    grid, etopo = map(np.load, files[:2])
    sem = bounds(grid, etopo, 'grid_', 'grid_llsvp_2d')
    s40 = bounds(grid, etopo, 's40_', 's40_llsvp')
    sites = json.loads(files[2].read_text())['special_sites']
    reference = [np.array(sites[k]['nextgen_mid']['F_matrix'])[:5,:5]
                 for k in ('Deep_IO_LLSVP_Peak','Pacific_LLSVP_Peak')]
    base = pair(*reference, power=True)
    report = dict(SEMUCB=sem, S40RTS=s40, baseline=base,
                  overhead_pct=100*(base['mass_Gt']/sem['bound_Gt']-1))
    if files[3].exists():
        for label, row in json.loads(files[3].read_text()).items():
            data = [row[k] for k in ['A','C']]
            full = [np.array(d['full']) for d in data]
            if label == 'baseline':
                np.testing.assert_allclose([m[:5,:5] for m in full], reference, rtol=1e-6, atol=1e-15)
            results = dict(five=pair(*(m[:5,:5] for m in full), power=True),
                           shell=pair(*(m[:6,:6] for m in full), power=True))
            for key in ('smooth','split'):
                results[key] = pair(*(np.array(d[key]) for d in data), power=True)
            report['direct_'+label] = results
    report['sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
