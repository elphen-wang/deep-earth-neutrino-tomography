"""Fit all three path-matched angular responses of Table S7 with one optimizer."""
import json
from pathlib import Path

import numpy as np

from design import optimize, sites
from verify import certify

D = Path(__file__).resolve().parent / 'comparison'
with np.load(D/'sectors.npz') as sectors, np.load(D/'grid.npz') as ray:
    for x in (sectors,ray):
        np.testing.assert_array_equal(x['coords'],sites)
    fits = {}
    for label, f in [('unmixed',sectors['U']),('sector_average',sectors['F']),
                     ('individual_ray',ray['F'][:,:5,:5])]:
        v = optimize(f,sites)
        certify(f,sites,v)
        fits[label] = [v['single'], v['pair_upper'],v['network']['upper_Gt'],v['excess_pct']]
    print(json.dumps(fits,indent=2))
