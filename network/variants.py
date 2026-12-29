"""Change one physics prescription at a time at the fixed nominal designs."""
import json
from pathlib import Path
import sys
import numpy as np
from design import D, K

PARAMETERS = dict(
    minerva={},
    lower=dict(s23=.470),
    mixed_NO=dict(s12=.307,s13=.0219,s23=.558,dcp_deg=214.,dm21=7.53e-5,dm31=2.5303e-3),
    inverted=dict(dm31=-2.4447e-3),
)


def propagate(path,xy):
    from control import integrate, fold, response
    from check_cc import minerva
    R=None
    for key,osc in PARAMETERS.items():
        print(key,osc,flush=True)
        data,ref,cz=integrate(xy,ds=20,osc=osc,cross_section=minerva if key=='minerva' else None)
        if R is None:
            R=response(cz)
        F,base,rates=fold(data,ref,R)
        del data
        np.savez_compressed(path/(key+'.npz'),coords=xy,step_km=20.,F=F,base=base,rates=rates,
            bin_order='zenith,azimuth,energy,sample',osc=json.dumps(osc),cc=key=='minerva')


def replay(path,ep):
    result={}
    for key,osc in PARAMETERS.items():
        with np.load(path/(key+'.npz')) as z:
            assert float(z['step_km'])==20. and json.loads(str(z['osc']))==osc
            assert bool(z['cc'])==(key=='minerva')
            assert str(z['bin_order'])=='zenith,azimuth,energy,sample'
            np.testing.assert_array_equal(z['coords'],ep['coords'])
            b=z['base']
            ok=b>1.e-30
            assert ok.sum()==5760 and np.all(b>=0)
            a=z['rates']
            assert np.all(a[:,:,~ok]==0)
            X=a[:,:,ok]/np.sqrt(b[ok])
            np.testing.assert_allclose(X@X.transpose(0,2,1),z['F'],atol=1.e-17)
        out={'events':float(b.sum())}
        for layout,r in ep['info'].items():
            idx=[ep['coords'].index(s) for s in r['sites']]
            Y=np.hstack([np.sqrt(w)*X[i] for i,w in zip(idx,r['w'],strict=True)])
            m=K*np.diag(np.linalg.inv(Y@Y.T))[:2]
            for k in (0,1):
                # Project out the four other templates separately.
                Q=np.linalg.qr(np.delete(Y,k,axis=0).T,mode='reduced')[0]
                np.testing.assert_allclose(m[k],K/np.linalg.norm(Y[k]-Q@(Q.T@Y[k]))**2,rtol=1.e-9)
            out[layout]=m.tolist()
        result[key]=out
    return result


if __name__=='__main__':
    path=Path(sys.argv[1])
    ep=json.loads((D/'frozen/endpoints.json').read_text())
    if '--replay' not in sys.argv:
        path.mkdir()
        propagate(path,np.array(ep['coords']))
    print(json.dumps(replay(path,ep),indent=2,allow_nan=False))
