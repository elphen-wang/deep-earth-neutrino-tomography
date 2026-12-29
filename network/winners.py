"""Direct 10 km propagation at finalists. Recheck the final support list after the scan."""
from pathlib import Path
import sys,json
import numpy as np
from design import K,sites,pair,optimize,mix
from control import integrate,response,fold
from layout import FROZEN, align_design

def finalists(root):
    fits=json.loads((root/'binning.json').read_text())
    reference=json.loads((FROZEN/'binning.json').read_text())
    return {k:align_design(fits[k], reference[k]) for k in ('b12_0','b48_0')}

def main(root):
    fits=finalists(root)
    requested=[]
    for r in fits.values():
        for xy in [r['single_xy'],*r['pair_xy'],*r['network']['sites']]:
            if xy not in requested:requested.append(xy)
    print('Finalist controls',requested,flush=True)
    hits={}
    for path in sorted(root.glob('winners_*.npz')):
        with np.load(path) as z:
            for i,xy in enumerate(z['coords']):
                hits[tuple(xy)]={k:z[k][i] for k in fits}
    missing=np.asarray([v for v in requested if tuple(v) not in hits])
    if len(missing):
        if '--gpu' not in sys.argv:raise ValueError(missing)
        data,ref,cz=integrate(missing,ds=10)
        vals={k:fold(data,ref,response(cz,bins=int(k[1:3])))[0] for k in fits}
        path=root/('winners_%d.npz'%len(hits))
        np.savez_compressed(path,coords=missing,**vals)
        for i,xy in enumerate(missing):
            hits[tuple(xy)]={k:vals[k][i] for k in fits}
    out={}
    for k,r in fits.items():
        def at(xy):return hits[tuple(xy)][k]
        single=K*np.diag(np.linalg.inv(at(r['single_xy'])))[:2].max()
        p=pair(*[at(s) for s in r['pair_xy']])
        g=r['network']
        M=mix(g['weights'],np.array([at(s) for s in g['sites']]))
        m=K*np.diag(np.linalg.inv(M))[:2].max()
        out[k]=dict(single=single,pair=p,network_fixed=m,
                 pct=(100*(np.array([single,p['mass_Gt'],m])/[r['single'],r['pair_upper'],g['upper_Gt']]-1)).tolist())
    print(out,flush=True)
    (root/'winners.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
