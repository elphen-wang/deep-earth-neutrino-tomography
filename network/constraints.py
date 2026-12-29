"""Station designs under explicit nuisance constraints. Nominal thresholds only."""
from itertools import product
import sys
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,minimize_scalar
from design import D,sites,K,indices,pair,mix,exchange
from layout import read_nominal

def constrained(f,sigma,start,initial):
    # One independent unit-amplitude measurement for each plume, of common width sigma.
    # Each measurement is counted once in total, irrespective of the number of sites.
    P=np.diag([0.,0.,1.,1.,1.])/sigma**2
    m=initial
    for _ in range(40):
        g=f+P/(30000*m)
        sol=exchange(g,start,sites)
        fitted=sol['upper_Gt']
        if abs(fitted-m)<1.e-10:
            break
        m=fitted
    else:
        raise ArithmeticError("Mass iteration did not converge")
    # Verify a lower infeasible and an upper feasible mass on either side.
    for offset in (-1.e-6,1.e-6):
        trial=m+offset
        chk=exchange(f+P/(30000*trial),start,sites)
        if offset<0:
            assert chk['lower_Gt']>trial
        else:
            assert chk['upper_Gt']<trial
    matrix=mix(sol['weights'],f[[indices[tuple(s)] for s in sol['sites']]])
    np.testing.assert_allclose(np.diag(np.linalg.inv(30000*m*matrix+P))[:2],1/9,rtol=1.e-9)
    return dict(mass_Gt=m,sites=sol['sites'],weights=sol['weights'],width=sigma)



def direction(F,i,box):
    # Optimize the residual from unit truth to the null, allowing negative province amplitudes.
    cand=[]
    for face in product((0.,1.,-1.) if box else (0.,1.),repeat=3):
        x=np.array([float(i==0),float(i==1),*face])
        free=np.r_[1-i,2+np.flatnonzero(x[2:]==0.)]
        x[free]=np.linalg.solve(F[np.ix_(free,free)],-(F@x)[free])
        if x[2:].max()<=1.+1.e-10 and (not box or min(x[2:])>=-1.-1.e-10):
            cand.append((x@F@x,x))
    return min(cand,key=lambda a:a[0])

def constrained_opt(F,box,seed):
    # Cutting-plane LP. A finite set of admissible nulls gives an upper bound on
    # information. A proposed design fitted exactly gives the reverse inequality.
    data=F/K
    def evalmix(M):return [direction(M,i,box) for i in (0,1)]
    x=np.zeros(len(F))
    x[seed]=.5
    rows=[]
    for step in range(120):
        val=evalmix(mix(x,data))
        feasible=min(q[0] for q in val)
        for _,v in val:
            rows.append(np.einsum('i,nij,j->n',v,data,v))
        A=np.array(rows)
        # Minimize over multipliers on the profile directions.
        res=linprog(np.r_[np.zeros(len(A)),1.],A_ub=np.column_stack((A.T,-np.ones(len(x)))),
                    b_ub=np.zeros(len(x)),A_eq=[np.r_[np.ones(len(A)),0.]],b_eq=[1.],
                    options={'dual_feasibility_tolerance':1.e-10,'primal_feasibility_tolerance':1.e-10},method='highs')
        assert res.success,res.message
        bound=(res.x[:-1]@A).max()
        if 1/feasible-1/bound<1.e-6:break
        x=np.maximum(-res.ineqlin.marginals,0.)
        x/=x.sum()
    else:raise RuntimeError('cutting-plane LP')
    def at(t):return max(1./s for s,v in evalmix(mix([t,1-t],data[seed])))
    r=minimize_scalar(at,bounds=(0,1),method='bounded',options=dict(xatol=1.e-12))
    assert r.success
    ix=x>1.e-9
    return dict(lower=1/bound,upper=1/feasible,sites=sites[ix].tolist(),weights=x[ix].tolist(),
                nominal_pair_mass=r.fun,nominal_pair_x=r.x,iterations=step+1,
                fitted_nulls=[(1-v).tolist() for _,v in val])

def main(base):
    grid=np.load(base/'grid.npz')
    F=grid['F'][:,:5,:5]
    ref=read_nominal(base)
    seed=[indices[tuple(s)] for s in ref['pair_xy']]
    out={}
    for box in (False,True):
        key='bounded' if box else 'nonnegative'
        out[key]=constrained_opt(F,box,seed)
        print(key,out[key],flush=True)
    out['priors']=[constrained(F,s,seed,ref['network']['upper_Gt']) for s in (1.,5.,10.)]
    print(out['priors'],flush=True)
    H=F[:,2:3,:]
    local=F-H.transpose(0,2,1)@H/H[:,0,2,None,None]
    local=local[:,[0,1,3,4]][:,:,[0,1,3,4]]
    out['independent']=exchange(local,seed,sites)
    for key in ('sem','s40','ring','shell','bands','smooth'):
        if key=='sem':f=F
        elif key in ('s40','shell'):
            idx=[5,6,2,3,4] if key=='s40' else [0,1,2,3,4,7]
            f=grid['F'][:,idx][:,:,idx]
        else:f=grid[key]
        out[key+'_fixed']=pair(*f[seed],power=True)
    (base/'constraints.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
