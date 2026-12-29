"""Establish the second pair independently of the winner-only search threshold."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize_scalar
from design import K, solve, survivors, sites
from layout import read_nominal


def main(root):
    ref=read_nominal(root)
    data=np.load(root/'grid.npz')
    np.testing.assert_array_equal(data['coords'],sites)
    f=data['F'][:,:5,:5]
    # The best known pair and a distinct feasible pair set an upper bound on
    # the second mass. The diagonal screen includes *every* pair below it.
    a,b=ref['pair_xy']
    alt=[9,52]
    if alt in (a,b):
        alt=[10,53]
    A,B=[f[sites.tolist().index(v)] for v in [alt,b]]
    def cost(x):
        return K*np.diag(np.linalg.inv(x*A+(1-x)*B))[:2].max()
    cap=minimize_scalar(cost,bounds=(0,1),method='bounded',
                        options={'xatol':1.e-13}).fun+1.e-6
    i,j=survivors(f[:,:2,:2],cap)
    x,y,lo=[np.concatenate(v) for v in zip(
        *(solve(f[i[k:k+4096]],f[j[k:k+4096]]) for k in range(0,len(i),4096)))]
    best,second=np.argsort(y)[:2]
    unranked=np.ones(len(i),dtype=bool)
    unranked[[best,second]]=False
    assert lo[unranked].min()>y[second] and y[second]<cap
    assert lo[second]>y[best] and abs(y[best]-ref['pair_upper'])<1.e-7
    assert sites[[i[best],j[best]]].tolist()==[a,b]
    out=dict(limit=cap,tested=len(x),sites=sites[[i[second],j[second]]].tolist(),
             x=x[second],mass=y[second],gap=y[second]-y[best],
             percent=100*(y[second]/y[best]-1.))
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'frozen')
