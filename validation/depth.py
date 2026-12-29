"""Test feasibility of the frozen optima on nested depth domains."""
import json
import sys
from pathlib import Path

import numpy as np

A = Path(__file__).resolve().parents[1]
R = A / "network"
sys.path.insert(0, str(R))
from design import cases, elevation, optimize, sites
from verify import certify


def depth(xy):
    y, x = np.asarray(xy).T
    return -elevation[y+90, x+180]


def assess(f, xy, record):
    keep = depth(xy) >= 3000
    def layout(r):
        return dict(single=r['single_xy'], pair=r['pair_xy'], network=r['network']['sites'])
    def costs(r):
        return [r['single'], r['pair_upper'], r['network']['upper_Gt']]
    old = layout(record)
    shallow = {name:int(np.min(depth(points))) for name,points in old.items()}
    # If the original minimizer is still feasible, the nested problem has
    # the same optimum. Otherwise actually solve the restricted problem.
    solve_again = min(shallow.values()) < 3000
    reduced = optimize(f[keep], xy[keep]) if solve_again else record
    cert = certify(f[keep], xy[keep], reduced)
    if np.any(np.array(costs(reduced)) < np.array(costs(record))-1.e-7):
        raise ArithmeticError("restricted optimum below original")
    return dict(original_min_depth_m=shallow, recomputed=solve_again, count=int(keep.sum()),
                original=costs(record), restricted=costs(reduced),
                new_layout=layout(reduced), certificate=cert)


def main():
    c = R/'frozen'
    grid = np.load(c/'grid.npz')
    fine = np.load(c/'fine.npz')
    for d in (grid,fine):
        np.testing.assert_array_equal(d['coords'],sites)
    out = {name:assess(f,xy,json.loads((c/(name+'.json')).read_text()))
           for name,f,xy in cases(grid)}
    for name,r in json.loads((c/'binning.json').read_text()).items():
        out[name] = assess(fine[name],sites,r)
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
