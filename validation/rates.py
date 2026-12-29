"""Independent PREM-weighted rate projections. No design or replay imports."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm, chi2, ncx2

A = Path(__file__).resolve().parents[1]
CAP = A/'network/frozen'
K = 9 / 30000


def reject(condition, message):
    if not condition:
        raise ValueError(message)


def residual(columns, nuisances):
    q, r = np.linalg.qr(nuisances, mode='reduced')
    reject(np.linalg.matrix_rank(r) == r.shape[0], "singular nuisance projection")
    return columns-q@(q.T@columns)


def whiten(rates, base):
    reject(np.all(np.isfinite(rates)) and np.all(np.isfinite(base)) and
           np.all(base >= 0), "invalid rates")
    mask = base > 1.e-30
    reject(np.all(rates[..., ~mask] == 0), "discarded shifts")
    return rates[..., mask]/np.sqrt(base[mask])


def diagnostics(x):
    # x has one column per amplitude, rows contain exposure-weighted bins.
    out = {}
    for i, name in enumerate(('T', 'J')):
        a, h = residual(x[:, [i, 2]], x[:, [1-i, 3, 4]]).T
        free = a - h * ((a@h)/(h@h))
        fixed_info, free_info = a@a, free@free
        loss = 1-free_info/fixed_info
        overlap = float(a@h / np.sqrt((a@a)*(h@h)))
        np.testing.assert_allclose(loss, overlap**2, atol=1e-13)
        out[name] = dict(fixed_Gt=K/fixed_info, free_Gt=K/free_info,
                         loss_pct=100*loss, residual_cosine=overlap)
    out["max_Gt"] = max(out[n]["free_Gt"] for n in ("T","J"))
    out["H_Z"] = float(np.linalg.norm(residual(x[:, 2], x[:, [0,1,3,4]]))
                       * np.sqrt(30000*out["max_Gt"]))
    return out


def check_batches(folder, grid):
    """Read the archived shifts directly. The on-disk files are read-only."""
    import hashlib
    token = (CAP/'batch_token.txt').read_text().strip()
    control = np.load(CAP/'control.npz')
    base = control['base']
    count, worst = 0, 0.
    records = (CAP/'batches.sha256').read_text().splitlines()
    for row in records:
        digest, name = row.split()
        with (folder/name).open('rb') as fh:
            reject(hashlib.file_digest(fh, 'sha256').hexdigest()==digest, name)
            fh.seek(0)
            with np.load(fh) as data:
                reject(str(data['token'])==token, name)
                shifts = data['rates']
                end = count+len(shifts)
                np.testing.assert_array_equal(data['coords'], grid['coords'][count:end])
        cols = whiten(shifts, base)
        h = np.einsum('nik,njk->nij',cols,cols)
        frozen = grid['F'][count:end,:7,:7]
        scale = np.sqrt(frozen.diagonal(axis1=1,axis2=2))
        reject(np.min(scale)>0, name)
        worst = max(worst, np.max(np.abs(h-frozen)/scale[:,:,None]/scale[:,None,:]))
        count = end
    reject(count==len(grid['coords']) and worst<3.e-12, "incomplete or inconsistent grid")
    return dict(batches=len(records), rows=count, max_scaled_difference=worst)


def check_unmixed_controls():
    """Unsubdivided U comparison. The denominator is each integrated direct value."""
    outputs = A / "outputs"
    direct = json.loads((outputs / "semucb_roadmap_results.json").read_text())
    audit = json.loads((outputs / "referee_checks.json").read_text())
    ref = audit["suite6_audits"]["stratified_hermite_verification"]
    keys = ("grid_tuzo", "grid_jason", "grid_llsvp_2d", "grid_llsvp", "grid_all13")
    with np.load(outputs / "semucb_global_grids.npz") as grid:
        lat, lon = grid["lat_grid"].tolist(), grid["lon_grid"].tolist()
        maps = [grid[k] for k in keys]
    errors = {}
    sites = {}
    for row in direct["special_sites"].values():
        x, y = row["lat"], row["lon"]
        if x not in lat or y not in lon or (x, y) in errors:
            continue
        i, j = lat.index(x), lon.index(y)
        f = np.array(row["nextgen_mid"]["F_matrix"])
        joint = f[:2, :2].sum()
        coupled = f[2:5, :2].sum(axis=1)
        profile = joint - coupled @ np.linalg.solve(f[2:5, 2:5], coupled)
        values = np.array([f[0, 0], f[1, 1], joint, profile, f[5, 5]])
        reject(np.all(values > 0), "nonpositive direct Fisher information")
        errors[x, y] = np.abs(np.array([m[i, j] for m in maps]) - values) / values
        sites[x, y] = (row, profile)
    delta = np.array(list(errors.values()))
    reject(len(errors) == ref["n_sites"] and delta.size == ref["n_stats"], "control coverage")
    np.testing.assert_allclose(delta.max(), ref["max_rel_diff"], rtol=1e-7, atol=1e-14)
    for xy, key, percent in (((9, 52), "nextgen_eq_llsvp", -0.22),
                             ((-58, -171), "nextgen_pol_llsvp", 1.24)):
        row, baseline = sites[xy]
        reject(round(100*(row[key]/baseline-1.), 2) == percent, "spectral weighting at "+str(xy))


def main():
    check_unmixed_controls()
    ref = json.loads((CAP/'sem.json').read_text())
    g = np.load(CAP/'grid.npz')
    z = np.load(CAP/'support.npz')
    rate = whiten(z['rates'], z['base'])
    pair = ref['top'][0]
    net = ref['network']
    third = next(c for c in net['sites'] if c not in pair['sites'])
    sites = pair['sites']+[third]
    x = rate[[z['coords'].tolist().index(c) for c in sites]]
    weights = np.array([net['weights'][net['sites'].index(c)] for c in sites])
    trial = weights.copy()
    trial[-1] = 0
    trial /= trial.sum()
    nominal = np.array([pair['x'], 1-pair['x'], 0.])
    result = dict(sites=sites)
    for label, w in [('pair',nominal), ('omit_third',trial), ('network',weights)]:
        fit = diagnostics((x*np.sqrt(w[:,None,None])).transpose(0,2,1).reshape(-1,5))
        result[label] = dict(weights=w.tolist(), **fit)
    for key, m in (('pair',ref['pair_upper']), ('network',net['upper_Gt'])):
        np.testing.assert_allclose(result[key]['max_Gt'], m, rtol=1.e-9)
    ctl = np.load(CAP/'control.npz')
    s = ctl['coords'].tolist().index([9,52])
    u = whiten(ctl['rates'][s,:5],ctl['base']).T
    joint = residual(u[:,:2].sum(1),u[:,2:])
    tail = 2*norm.sf(3)
    mass = chi2.isf(tail,2)/(30000*(joint@joint))
    loc = diagnostics(u)
    result['SB'] = dict(mass=mass, Z=[3*np.sqrt(mass/loc[k]['free_Gt']) for k in ('T','J')])
    result['power_at_threshold'] = {q:ncx2.sf(chi2.isf(tail,q),q,chi2.isf(tail,q))
                                    for q in (1,2,3,5)}
    for key in ('pair', 'network'):
        ids = [g['coords'].tolist().index(c) for c in sites]
        f = np.einsum('s,sij->ij', result[key]['weights'], g['F'][ids,:5,:5])
        v = np.linalg.inv(f)
        for i, name in enumerate(('T','J')):
            r = v[i,2]/np.sqrt(v[i,i]*v[2,2])
            np.testing.assert_allclose(result[key][name]['residual_cosine'], -r, atol=1.e-11, rtol=0)
    target = json.loads((CAP/'diagnostics.json').read_text())['joint'][0]
    np.testing.assert_allclose(result['SB']['Z'],target['sigma'],atol=1.e-10,rtol=0)
    if len(sys.argv)>1:
        result['batch_check']=check_batches(Path(sys.argv[1]),g)
    print(json.dumps(result,allow_nan=False,indent=2))


if __name__ == '__main__':
    main()
