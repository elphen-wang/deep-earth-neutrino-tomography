"""Fixed-endpoint Poisson fits, analytic power and repeated-experiment checks."""
import sys,json
from pathlib import Path
from itertools import product
import numpy as np
from design import K,D,sites,indices,mix
from layout import read_nominal
from likelihood import fit
from network_bounds import probability

def get_data(root,coords):
    file=root/'support.npz'
    if file.exists():
        with np.load(file) as data:
            np.testing.assert_array_equal(data['coords'],coords)
            return data['rates'],data['base']
    folder=root
    rows=[]
    for xy in coords:
        i=indices[tuple(xy)]
        with np.load(folder/f'batch_{i//80*80:05d}.npz') as z:
            np.testing.assert_array_equal(z['coords'][i%80],xy)
            rows.append(z['rates'][i%80,:5])
    base=np.load(folder/'control.npz')['base']
    np.savez_compressed(file,rates=rows,base=base,coords=coords)
    return np.array(rows),base

def mc(rng,F,share,mass,R,reps):
    h=30000*mass
    A=mix([share,1-share],F)
    c=np.linalg.inv(A)
    sd=np.sqrt(np.diag(c)[:2])
    m=K*sd**2
    rho=c[0,1]/sd.prod()
    p=probability(mass,m,rho)
    sim=rng.multivariate_normal([0.,0.],[[1.,rho],[rho,1.]],size=500000)
    p_gauss=np.mean(np.all(sim+np.sqrt(h)/sd>3.,axis=1))
    # Generate independent Poisson counts at unit truth. Apply the fixed PREM
    # information weighted linear estimator, not an iterative likelihood ratio.
    total=0
    B=R[1:].T@c[:,:2]/(R[0,:,None]*sd*np.sqrt(h))
    mu=h*R.sum(0)
    for start in range(0,reps,128):
        X=rng.poisson(mu,size=(min(128,reps-start),len(mu)))
        z=(X-mu)@B+np.sqrt(h)/sd
        total+=int((z>3.).all(1).sum())
    assert abs(p_gauss-p)<.004 and abs(total/reps-p)<.035
    return dict(mass=mass,share=share,analytic=p,gaussian=p_gauss,poisson=total/reps,trials=reps)

def profiled_chi(X,F,test,box):
    # X is the unconstrained Gaussian MLE. Enumerate all active faces.
    best=np.full(len(X),np.inf)
    for face in product((None,0.,2.) if box else (None,0.),repeat=3):
        fixed=[i+2 for i,t in enumerate(face) if t is not None]
        if test is not None:fixed.append(test)
        free=[i for i in range(5) if i not in fixed]
        R=np.zeros_like(X)
        R[:,fixed]=X[:,fixed]-np.array([face[i-2] if i>=2 else 0. for i in fixed])
        if fixed:
            R[:,free]=-R[:,fixed]@F[np.ix_(fixed,free)]@np.linalg.inv(F[np.ix_(free,free)])
        fitted=X[:,2:]-R[:,2:]
        ok=(fitted>=-1.e-9).all(1)
        if box:ok&=(fitted<=2.+1.e-9).all(1)
        best[ok]=np.minimum(best[ok],np.sum((R[ok]@F)*R[ok],1))
    assert np.isfinite(best).all()
    return best

def boundary(rng,F,box):
    out=[]
    for test in (0,1):
        q=[]
        mu=np.ones(5)
        mu[test]=0.
        for _ in range(10):
            X=rng.multivariate_normal(mu,np.linalg.inv(F),size=10000)
            q.append(profiled_chi(X,F,test,box)-profiled_chi(X,F,None,box))
        q=np.concatenate(q)
        assert q.min()>-1.e-6
        out.append(dict(null=test,tail_at_9=float((q>9).mean()),quantile=float(np.quantile(q,.9973002))))
    return out

def main(root):
    ref=read_nominal(root)
    a,b=ref['pair_xy']
    network=ref['network']
    px=ref['pair']['x']
    cases={'single':([ref['single_xy']],[1.]),'pair':([a,b],[px,1.-px]),'multi':(network['sites'],network['weights'])}
    coords=[list(t) for t in dict.fromkeys(tuple(x) for c,w in cases.values() for x in c)]
    rates,base=get_data(root,coords)
    ok=base>1.e-30
    if (base < 0).any() or not np.isfinite(base).all() or not np.isfinite(rates).all() or np.any(rates[...,~ok]!=0):
        raise ValueError("invalid baseline or nonzero signal in an excluded bin")
    W=rates[:,:,ok]/np.sqrt(base[ok])
    fs=W@W.transpose(0,2,1)
    def block(idx,weights):
        return np.hstack([w*np.vstack((base[ok],rates[j][:,ok])) for j,w in zip(idx,weights)])
    params=[[1.]*5]
    info={}
    for name,(xy,w) in cases.items():
        idx=[coords.index(x) for x in xy]
        R=block(idx,w)
        A=mix(w,fs[idx])
        C=np.linalg.inv(A)
        m=K*np.diag(C)
        fits=[fit(R,i) for i in (0,1)]
        for i,v in enumerate(fits):
            params.append(v['null_fit'])
            v['delta_pct']=100*(v['mass_Gt']/m[i]-1)
        extra=np.array([s not in [a,b] for s in xy])
        contribution=mix(np.asarray(w)*extra,fs[idx])
        info[name]=dict(sites=xy,w=w,local=m.tolist(),fits=fits,additional_info=(contribution.diagonal()/A.diagonal()).tolist(),
                   corr=C[1,2]/np.sqrt(C[1,1]*C[2,2]),hawaii=3*np.sqrt(m[:2].max()/m[2]))
    (root/'endpoints.json').write_text(json.dumps(dict(params=params,coords=coords,info=info),indent=2)+'\n')
    rng=np.random.default_rng(20261219)
    idx=[coords.index(a),coords.index(b)]
    trials={}
    for label in ('nominal','p50','p90'):
        row=ref['pair'] if label=='nominal' else ref['pair'][label]
        x=row['x']
        trials[label]=mc(rng,fs[idx],x,row['mass_Gt'],block(idx,[x,1-x]),10000)
    for label,box in [('nonnegative',False),('bounded',True)]:
        trials[label]=boundary(rng,mix([px,1-px],fs[idx])*30000*ref['pair_upper'],box)
    (root/'simulation.json').write_text(json.dumps(trials,indent=2)+'\n')
    print(trials)
if __name__=='__main__':main(Path(sys.argv[1]))
