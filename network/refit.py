"""Nonlinear fixed-layout Poisson profiles, repropagating all four free amplitudes."""
from pathlib import Path
import json
import sys
import numpy as np

from design import K


def deviance(truth, trial, weight):
    if np.any(trial <= 0.) or np.any(truth <= 0.):
        raise ValueError("Nonpositive predicted rate")
    z = (trial-truth)/truth
    return float(2*weight@(truth*(z-np.log1p(z))))


def direction(model, truth, weight, null, width):
    """Fisher scoring for the actual rate surface, using central differences."""
    mu = model[0]
    dev = deviance(truth, mu, weight)
    jac = (model[1::2]-model[2::2])/(2*width[:,None])
    score = jac@(weight*((mu-truth)/mu))
    curv = (jac*(weight*truth/mu**2))@jac.T
    delta = np.linalg.solve(curv,score)
    return np.insert(delta,null,0.),dict(deviance=dev, mass=K/dev,
        predicted_fraction=float(score@delta/dev), score=score.tolist(),
        curvature=curv.tolist(), width=width.tolist())


def propagate(root):
    from control import integrate,fold,response
    info=json.loads((root/'endpoints.json').read_text())
    coords=np.array(info['coords'])
    start=np.array(info['params'])
    cases=[(key,j,row) for key,row in info['info'].items() for j in (0,1)]
    x=start[1:].copy()
    for a,(_,j,row) in zip(x,cases,strict=True):
        np.testing.assert_allclose(a,row['fits'][j]['null_fit'])
    cache={}
    # With a fixed angular rule the response and all background evolution tables
    # are independent of the proposed fields. Only the perturbed rays are new.
    R=None
    records=[[] for _ in cases]
    for it in range(5):
        params=[start[0]]
        widths=[]
        for a,(_,j,row) in zip(x,cases,strict=True):
            free=np.delete(np.arange(5),j)
            h=np.maximum(1.,np.abs(a[free]))*(.025 if it==0 else .0125/(2**min(it-1,2)))
            widths.append(h)
            d=np.eye(5)[free]*h[:,None]
            params.extend([a,*np.stack([a+d,a-d],axis=1).reshape(-1,5)])
        data,ref,cz=integrate(coords,ds=20,params=params,cache=cache)
        if R is None:
            R=response(cz)
        F,base,rates=fold(data,ref,R)
        del data
        keep=[0,*range(1,len(params),9)]
        if it==0:
            centers=rates[:,keep]
            np.savez_compressed(root/'nonlinear.npz',coords=coords,params=start,rates=centers,
                                base=base,F=F[:,keep][:,:,keep],step_km=20.,bin_order='zenith,azimuth,energy,sample')
        ok=base>1.e-30
        updates=[]
        for b,(label,j,row) in enumerate(cases):
            ids=[info['coords'].index(s) for s in row['sites']]
            pred=(rates[ids][:,:,ok]+base[ok]).transpose(1,0,2).reshape(len(params),-1)
            wt=np.repeat(row['w'],ok.sum())
            shift,res=direction(pred[1+9*b:10+9*b],pred[0],wt,j,widths[b])
            res.update(f=x[b].tolist())
            records[b].append(res)
            updates.append(shift)
            print('iteration',it,label,j,'M',res['mass'],'fH',x[b,2],'relative decrement',
                  res['predicted_fraction'],'step',shift,flush=True)
        (root/'iterations.json').write_text(json.dumps(records,allow_nan=False))
        if it>=1 and max(r[-1]['predicted_fraction'] for r in records)<1.e-7:
            np.savez_compressed(root/'refitted.npz',coords=coords,params=np.vstack((start[0],x)),
                                rates=rates[:,keep],base=base,step_km=20.,bin_order='zenith,azimuth,energy,sample',
                                trace=json.dumps(records,allow_nan=False))
            break
        x-=np.array(updates)
    else:
        raise ArithmeticError("Nonlinear profiles did not converge")


def verify(root):
    ep=json.loads((root/'endpoints.json').read_text())
    out={}
    with np.load(root/'refitted.npz') as z, np.load(root/'nonlinear.npz') as initial:
        assert z['step_km']==initial['step_km']==20.
        for src in (z,initial):
            assert str(src['bin_order'])=='zenith,azimuth,energy,sample'
            assert np.flatnonzero(src['base']>1.e-30)[0]==12
        np.testing.assert_allclose(z['params'][0],np.ones(5))
        np.testing.assert_array_equal(z['coords'],ep['coords'])
        np.testing.assert_allclose(z['base'],initial['base'],rtol=1.e-11)
        np.testing.assert_allclose(z['rates'][:,0],initial['rates'][:,0],atol=2.e-11)
        base=z['base']
        ok=base>1.e-30
        history=json.loads(str(z['trace']))
        assert len(history)==6
        for b,seq in enumerate(history):
            key=('single','pair','multi')[b//2]
            row=ep['info'][key]
            null=b%2
            ids=[ep['coords'].index(s) for s in row['sites']]
            wt=np.repeat(row['w'],ok.sum())
            guess=np.array(row['fits'][null]['null_fit'])
            for step in seq:
                np.testing.assert_allclose(guess,step['f'],atol=1.e-9)
                assert guess[null]==0.
                score=np.array(step['score'])
                delta=np.linalg.solve(step['curvature'],score)
                np.testing.assert_allclose(score@delta/step['deviance'],step['predicted_fraction'],atol=1.e-14)
                guess-=np.insert(delta,null,0.)
            assert len(seq)>=2 and seq[-1]['predicted_fraction']<1.e-7
            np.testing.assert_allclose(z['params'][b+1],seq[-1]['f'])
            for block,pos in ((initial,0),(z,-1)):
                d=block['rates'][ids][:,:,ok]+base[ok]
                val=deviance(d[:,0].ravel(),d[:,b+1].ravel(),wt)
                np.testing.assert_allclose(val,seq[pos]['deviance'],rtol=2.e-9)
            m=seq[-1]['mass']
            assert m >= seq[0]['mass']*(1.-2.e-6)
            out.setdefault(key,[]).append(dict(local_Gt=m,f_H=seq[-1]['f'][2],steps=len(seq),
                predicted_fraction=seq[-1]['predicted_fraction'],
                from_linear_pct=100*(m/row['fits'][null]['mass_Gt']-1),
                from_endpoint_pct=100*(m/seq[0]['mass']-1)))
    return out


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--replay' not in sys.argv:
        propagate(folder)
    print(json.dumps(verify(folder),indent=2,allow_nan=False))
