"""Check exact propagation at Poisson nulls and summarize diagnostic quantities."""
from pathlib import Path
import sys,json
import numpy as np
from design import K,indices,sites
from layout import FROZEN, ordered_layout

def main(root):
    a=json.loads((root/'endpoints.json').read_text())
    z=np.load(root/'nonlinear.npz')
    np.testing.assert_array_equal(z['coords'],a['coords'])
    np.testing.assert_allclose(z['params'],a['params'],atol=1.e-10)
    y=z['rates']
    ref=z['base']
    ok=ref>1.e-30
    out={}
    for label,g in a['info'].items():
        ids=[a['coords'].index(x) for x in g['sites']]
        rates=y[ids][:,:,ok]+ref[ok]
        assert rates.min()>0.
        alt=rates[:,0]
        tests=[]
        for fit in g['fits']:
            j=a['params'].index(fit['null_fit'])
            h=(rates[:,j]-alt)/alt
            dev=(2*alt*(h-np.log1p(h))).sum(axis=1)
            m=K/np.dot(g['w'],dev)
            tests.append(dict(mass=m,change_pct=100*(m/fit['mass_Gt']-1)))
        out[label]=tests
    f=np.load(root/'grid.npz')['F'][:,:5,:5]
    diag=np.diagonal(f,axis1=1,axis2=2)
    out['plumes']=[dict(mass=K/max(d),xy=sites[d.argmax()].tolist()) for d in diag.T[2:]]
    out['joint']=[]
    # This entry refers to the designated first station, even if the two
    # site/weight records in the fit were serialized in the opposite order.
    pair_order = json.loads((FROZEN / "sem.json").read_text())["pair_xy"]
    pair = ordered_layout(a["info"]["pair"], pair_order)
    for xy in [(9,52),(-28,61),(-58,-171),tuple(pair['sites'][0])]:
        v=np.linalg.inv(f[indices[xy]])[:2,:2]
        m=11.829158081900811/(30000*np.linalg.inv(v).sum())
        out['joint'].append(dict(xy=xy,m=m,single=(K*v.diagonal()).tolist(),
                                      sigma=(3*np.sqrt(m/(K*v.diagonal()))).tolist()))
    (root/'diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main(Path(sys.argv[1]))
