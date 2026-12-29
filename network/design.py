"""Screen all station pairs, then certify a minimax design against every site."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,root,linprog
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'scripts/physics'))
from network_bounds import K, pair

etopo = np.load(D.parent/"input_data/etopo1_1deg.npz")
elevation = etopo["elevation_m"]
mask = (elevation >= -4500) & (elevation <= -2500)
lat,lon = np.meshgrid(etopo["lat_grid"], etopo["lon_grid"], indexing="ij")
sites = np.column_stack((lat[mask],lon[mask])).astype(int)
assert mask.size == 65160 and len(sites)==19105
indices = {tuple(coord):i for i,coord in enumerate(sites.tolist())}

def survivors(fs,limit):
    # At the incumbent mass, both convexly averaged diagonals must exceed t.
    # Neither diagonal alone suffices. The two linear constraints on x must intersect.
    a,b = np.diagonal(fs,axis1=1,axis2=2).T
    t = K/limit
    assert np.minimum(a,b).max()<t
    i,j = np.flatnonzero(a>=t),np.flatnonzero(b>=t)
    left = (a[i]-t)/(t-b[i])
    right = (b[j]-t)/(t-a[j])
    li,ri = np.where(left[:,None]*right[None,:]>=1.-1.e-12)
    return i[li],j[ri]

def solve(F,G):
    """Bisection of the active directional derivative of the convex max variance."""
    delta = F-G
    def value(x):
        h = G + x[:,None,None]*delta
        v = np.linalg.inv(h)[:,:,:2]
        costs = K*v[:,[0,1],[0,1]]
        slope = -K*np.einsum("nia,nij,nja->na",v,delta,v)
        active = np.argmax(costs,axis=1)
        return costs.max(1),slope[np.arange(len(x)),active]
    l,r = np.zeros(len(F)),np.ones(len(F))
    for _ in range(48):
        x = (l+r)/2
        _,deriv = value(x)
        l = np.where(deriv<0,x,l)
        r = np.where(deriv<0,r,x)
    x = (l+r)/2
    y = value(x)[0]
    # On [l,r] the larger of the two endpoint tangents lower-bounds the minimum.
    yl,dl = value(l)
    yr,dr = value(r)
    lower = np.maximum(yl+np.minimum(dl,0)*(r-l),yr-np.maximum(dr,0)*(r-l))
    assert np.max(np.abs(y-lower))<1.e-8
    return x,y,lower

def columns(F):
    return np.linalg.solve(F,np.eye(F.shape[-1])[:,:2])

def scores(F,Y):
    # For arbitrary fixed columns Y_i, y_i^T F_s y_i.
    return K*np.einsum("nab,ai,bi->ni",F,Y,Y,optimize=True)

def costs(Y):
    return K*np.diag(Y[:2])

def mix(w,F):
    return np.tensordot(w,F,axes=1)

def restrict(F,init):
    """Optimize the epigraph on the current support and remove inactive rows."""
    def constraints(x):
        return x[-1]-costs(columns(mix(x[:-1],F)))
    def jac(x):
        return np.column_stack([scores(F,columns(mix(x[:-1],F))).T,np.ones(2)])
    n = len(F)
    equal = dict(type='eq',fun=lambda x:x[:-1].sum()-1,jac=lambda x:np.r_[np.ones(n),0.])
    bound = dict(type='ineq',fun=constraints,jac=jac)
    start = np.r_[init,max(costs(columns(mix(init,F))))]
    result = minimize(lambda x:x[-1],start,method='SLSQP',jac=lambda x:np.eye(n+1)[-1],
                      constraints=[equal,bound],bounds=[(0.,1.)]*n+[(0.,None)],
                      options={'ftol':1.e-12,'maxiter':600})
    if min(constraints(result.x)) < -1.e-7 or abs(equal['fun'](result.x))>1.e-7:
        raise ArithmeticError(result.message)
    active = np.flatnonzero(result.x[:-1]>1.e-8)
    w = result.x[active]
    return active, w/w.sum()

def polish(F,w):
    """Solve for tied marginal costs and equal weighted scores on the support."""
    def split(x):
        return np.r_[x[:-1],1-sum(x[:-1])],np.array([x[-1],1-x[-1]])
    def residual(x):
        p,lam = split(x)
        y = columns(mix(p,F))
        c = costs(y)
        s = scores(F,y) @ lam
        return np.r_[c[0]-c[1],s[1:]-s[0]]
    sol = root(residual,np.r_[w[:-1],.5],tol=1.e-12)
    p,lam = split(sol.x)
    if max(abs(residual(sol.x)))>1.e-8 or min(p)<0 or min(lam)<0:
        raise ArithmeticError((w,p,lam,residual(sol.x)))
    return p,lam

def certify(F,ids,w,lam,coords):
    """Use the unscaled matrices and only the proposed weights to check a bound."""
    assert min(w)>=0. and min(lam)>=0.
    np.testing.assert_allclose([sum(w),sum(lam)],1.,atol=1.e-12,rtol=0.)
    mix_f = mix(w,F[ids])
    y = np.linalg.inv(mix_f)[:,:2]
    m = K*y[[0,1],[0,1]]
    # For any design H and each amplitude, e^T H^-1 e >= 2 e^T y - y^T H y.
    # This check uses all sites, including any eliminated during the pair search.
    g = sum(lam[i]*K*((F @ y[:,i])*y[:,i]).sum(1) for i in range(2))
    upper = max(m)
    lower = 2*(lam @ m)-g.max()
    if not -1.e-10 <= upper-lower <= 1.e-7:
        raise ArithmeticError((upper,lower))
    outside = np.setdiff1d(np.arange(len(g)),ids)
    near = outside[np.argmax(g[outside])]
    return dict(upper_Gt=upper,lower_Gt=lower,margin_Gt=upper-lower,
                marginal_Gt=m.tolist(),max_score_Gt=g.max(),scores_Gt=g[ids].tolist(),
                nearest_other_site=coords[near].tolist(),score_gap_Gt=g.max()-g[near],
                target_weights=lam.tolist(),sites=coords[ids].tolist(),weights=w.tolist(),
                depths_m=(-elevation[tuple((coords[ids]+[90,180]).T)]).astype(int).tolist(),
                template_vectors=y.T.tolist())

def exchange(F,start,coords):
    ids = np.asarray(start)
    w = np.ones(len(ids))/len(ids)
    for step in range(200):
        k,w = restrict(F[ids],w)
        ids = ids[k]
        w,lam = polish(F[ids],w)
        y = columns(mix(w,F[ids]))
        s = scores(F,y)@lam
        if s.max()-min(costs(y)) < 1.e-9:
            r = certify(F,ids,w,lam,coords)
            r['iterations']=step+1
            return r
        new = int(np.argmax(s))
        assert new not in ids
        ids = np.append(ids,new)
        w = np.append(w,0.)
    raise ArithmeticError("exchange search did not converge")


def limits(f,xy):
    d=f[:,[0,1],[0,1]]
    i=np.argmax(d.min(1))
    # Dual LP in lambda and the maximum weighted information.
    lp=linprog([0.,1.],A_ub=np.column_stack(((d[:,0]-d[:,1])/K,-np.ones(len(d)))),
               b_ub=-d[:,1]/K,bounds=[(0,1),(0,None)],method='highs')
    assert lp.success
    score=d@np.array([lp.x[0],1-lp.x[0]])
    support=np.flatnonzero(-lp.ineqlin.marginals>1.e-8)
    weights=-lp.ineqlin.marginals[support]
    assert abs((weights@d[support]).min()/score.max()-1)<1.e-7
    return dict(single=K/d[i].min(),single_xy=xy[i].tolist(),any=K/score.max(),
                support=xy[support].tolist(),weight=weights.tolist()),support

def cuts(F,i,j,limit,design):
    # For each i the conditional information is min_{v_i=1} v'F v.
    # Any trial v supplies a necessary linear constraint on a pair's share.
    lo=np.zeros(len(i))
    hi=np.ones(len(i))
    for f in (np.eye(F.shape[1]),design):
        v=columns(f)
        v/=np.diag(v[:2])[None,:].copy()
        for a in (scores(F,v)/K).T:
            slope=a[i]-a[j]
            req=K/limit-a[j]
            t=np.divide(req,slope,out=np.zeros_like(req),where=slope!=0)
            lo=np.where(slope>0,np.maximum(lo,t),lo)
            hi=np.where(slope<0,np.minimum(hi,t),hi)
            hi[(slope==0)&(req>0)]=-1.
    ok=hi+1.e-10>=lo
    return i[ok],j[ok]

def optimize(f,xy):
    assert np.linalg.eigvalsh(f).min()>0
    diag,start=limits(f,xy)
    assert len(start)==2
    free=exchange(f,start,xy)
    ids=[xy.tolist().index(s) for s in free['sites']]
    trial=mix(free['weights'],f[ids])
    seeds=[start, np.array(ids)[np.argsort(free['weights'])[-2:]]]
    initial=min(pair(*f[k])['mass_Gt'] for k in seeds)
    limit=initial*(1.+1.e-7)
    i,j=survivors(f[:,:2,:2],limit)
    n=len(i)
    i,j=cuts(f,i,j,limit,trial)
    assert len(i)>0
    x,y,l=[np.concatenate(vals) for vals in zip(*(solve(f[i[t:t+8192]],f[j[t:t+8192]]) for t in range(0,len(i),8192)))]
    win=np.argmin(y)
    ab=np.array([i[win],j[win]])
    pr=pair(*f[ab],power=True)
    assert abs(pr['mass_Gt']-y[win])<1.e-5 and y[win]<limit
    repeat=exchange(f,ab,xy)
    assert abs(repeat['upper_Gt']-free['lower_Gt'])<2.e-7
    solo=K*np.diagonal(np.linalg.inv(f),axis1=1,axis2=2)[:,:2].max(1)
    s=np.argmin(solo)
    return dict(diag=diag,eligible=len(f),single=solo[s],single_xy=xy[s].tolist(),
                pair=pr,pair_xy=xy[ab].tolist(),screen_limit=limit,surviving=n,refined=len(i),pair_lower=l.min(),
                pair_upper=y[win],network=free,excess_pct=100*(y[win]/free['upper_Gt']-1),
                top=[dict(sites=xy[[i[t],j[t]]].tolist(),Gt=y[t],x=x[t]) for t in np.argsort(y)[:5]])

def cases(data):
    F=data['F']
    yield 'sem',F[:,:5,:5],sites
    def sub(v):return F[:,v][:,:,v]
    yield 's40',sub([5,6,2,3,4]),sites
    yield 'shell',sub([0,1,2,3,4,7]),sites
    for key in ('ring','smooth','bands'):
        if key in data:yield key,data[key],sites
    for depth in (4450,4000):
        ok=elevation[tuple((sites+[90,180]).T)]>=-depth
        yield 'depth'+str(depth),F[ok,:5,:5],sites[ok]
    yield 'fixedH',sub([0,1,3,4]),sites
    yield 'provinces',F[:,:2,:2],sites

def main():
    base=Path(sys.argv[1])
    data=np.load(base/'grid.npz')
    np.testing.assert_array_equal(data['coords'],sites)
    for key,f,xy in cases(data):
        if sys.argv[2:] and key not in sys.argv[2:]: continue
        print('solving',key,flush=True)
        out=optimize(f,xy)
        print(key,out['single'],out['pair_upper'],out['network']['upper_Gt'],out['excess_pct'],out['pair_xy'],out['network']['sites'],flush=True)
        (base/(key+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
