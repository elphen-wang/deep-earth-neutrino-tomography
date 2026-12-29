"""CPU-only independent verification of the nominal minima and all-site dual certificates."""
import json
from pathlib import Path
import sys
import numpy as np
from design import D,sites,K,cases,elevation

def read(path):return json.loads(path.read_text())

def verify_two(F,ref):
    # Independently exclude every pair at the reported optimum minus 1e-6 Gt.
    # An arbitrary unit-component contrast gives an upper bound on profiled
    # information. Intersect allowable shares including the diagonal cuts.
    target=K/(ref['pair_upper']-1.e-6)
    a,b=np.diagonal(F,axis1=1,axis2=2)[:,:2].T
    left=np.flatnonzero(a>=target)
    right=np.flatnonzero(b>=target)
    assert not np.intersect1d(left,right).size
    ii,jj=np.nonzero((a[left,None]-target)*(b[None,right]-target)>=(target-b[left,None])*(target-a[None,right])*(1-1e-11))
    left,right=left[ii],right[jj]
    initial=len(left)
    for off in range(0,len(left),12000):
        A,B=F[left[off:off+12000]],F[right[off:off+12000]]
        lo=np.zeros(len(A))
        hi=np.ones(len(A))
        for _ in range(64):
            if len(A)==0:break
            x=(lo+hi)/2
            U=np.linalg.inv(x[:,None,None]*A+(1-x[:,None,None])*B)[:,:,:2]
            U=U/np.diagonal(U,axis1=1,axis2=2)[:,None,:]
            for k in (0,1):
                v=U[:,:,k]
                h=np.einsum('ni,nij,nj->n',v,B,v)
                t=np.einsum('ni,nij,nj->n',v,A,v)-h
                cut=np.divide(target-h,t,out=np.zeros_like(t),where=t!=0.)
                lo=np.where(t>0,np.maximum(lo,cut),lo)
                hi=np.where(t<0,np.minimum(hi,cut),hi)
                hi=np.where((t==0)&(h<target),-1.,hi)
            keep=lo<=hi+1.e-11
            lo,hi,A,B=lo[keep],hi[keep],A[keep],B[keep]
        assert len(A)==0
    return initial

def certify(F,xy,r):
    pos={tuple(t):k for k,t in enumerate(xy)}
    single=K*np.max(np.diagonal(np.linalg.inv(F),axis1=1,axis2=2)[:,:2],1)
    assert xy[single.argmin()].tolist()==r['single_xy']
    np.testing.assert_allclose(single.min(),r['single'],rtol=1.e-10)
    best=r['top'][0]
    assert sorted(best['sites']) == sorted(r['pair_xy'])
    assert abs(best['Gt']-r['pair_upper'])<1.e-9
    A,B=[F[pos[tuple(v)]] for v in best['sites']]
    assert abs(r['pair']['mass_Gt']-r['pair_upper'])<1.e-5
    x=best['x']
    V=np.linalg.inv(x*A+(1-x)*B)
    assert abs(K*max(V[0,0],V[1,1])-r['pair_upper'])<1.e-8
    # The calibrated power split and the winning search row may use opposite orders.
    x_pair = r['pair']['x']
    assert 0 < x_pair < 1
    first, second = [F[pos[tuple(v)]] for v in r['pair_xy']]
    pair_cov = np.linalg.inv(x_pair*first + (1-x_pair)*second)
    np.testing.assert_allclose(r['pair']['marginal_Gt'], K*np.diag(pair_cov)[:2],
                               rtol=1.e-9, atol=1.e-8)
    tested=verify_two(F,r)
    h=r['network']
    w=np.array(h['weights'])
    lam=np.array(h['target_weights'])
    y=np.array(h['template_vectors'])
    assert min(w)>0 and min(lam)>=0 and abs(w.sum()-1)<1.e-10 and abs(lam.sum()-1)<1.e-10
    if not 0 <= x <= 1 or len(set(map(tuple,h['sites']))) != len(w):
        raise ValueError("infeasible allocation")
    H=sum(t*F[pos[tuple(v)]] for t,v in zip(w,h['sites'],strict=True))
    cov = np.linalg.inv(H)
    m = K*np.diag(cov)[:2].max()
    np.testing.assert_allclose(y,cov[:2],rtol=1.e-8,atol=1.e-7)
    np.testing.assert_allclose(h['marginal_Gt'],K*np.diag(cov)[:2],rtol=1.e-9,atol=1.e-8)
    assert abs(m-h['upper_Gt'])<1.e-8
    score=K*np.einsum('i,ij,sjk,ik->s',lam,y,F,y)
    rows = [pos[tuple(v)] for v in h['sites']]
    np.testing.assert_allclose(h['scores_Gt'], score[rows], rtol=1.e-9, atol=1.e-8)
    np.testing.assert_array_equal(h['depths_m'], -elevation[tuple((xy[rows]+[90,180]).T)])
    lower=2*K*(lam@np.diag(y))-score.max()
    assert -1.e-9<m-lower<1.e-7
    np.testing.assert_allclose(lower,h['lower_Gt'],atol=1.e-8,rtol=0.)
    np.testing.assert_allclose(score.max(),h['max_score_Gt'],atol=1.e-8,rtol=0.)
    assert abs(100*(r['pair_upper']/m-1)-r['excess_pct'])<1.e-7
    return dict(diagonal_pairs=tested,network_gap=m-lower)

def main(root):
    out={}
    grid=np.load(root/'grid.npz')
    fine=np.load(root/'fine.npz')
    binning=read(root/'binning.json')
    np.testing.assert_array_equal(grid['coords'],sites)
    np.testing.assert_array_equal(fine['coords'],sites)
    np.testing.assert_allclose(grid['F'][:,:5,:5],fine['b12_0'],rtol=1.e-8,atol=2.e-15)
    for k,f,xy in cases(grid):
        out[k]=certify(f,xy,read(root/(k+'.json')))
        print(k,out[k],flush=True)
    for k,r in binning.items():
        out[k]=certify(fine[k],sites,r)
        print(k,out[k],flush=True)
    # Compare Poisson endpoint diag and calibrated powers separately.
    ep=read(root/'endpoints.json')['info']
    sim=read(root/'simulation.json')
    refined=(root/'winners_0.npz').exists()
    if refined: diagnostic=read(root/'diagnostics.json')
    for name in ['single','pair','multi']:
        if refined:
            assert len(diagnostic[name])==len(ep[name]['fits'])==2
            assert all(abs(t['change_pct'])<.153 for t in diagnostic[name])
        assert all(abs(t['delta_pct'])<(.023 if refined else 1.) for t in ep[name]['fits'])
    for key in ('nominal','p50','p90'):
        a=sim[key]
        assert abs(a['analytic']-a['poisson'])<.035
        assert abs(a['analytic']-a['gaussian'])<.004
    print('PASS',len(out),'designs, exhaustive pair exclusion at 1e-6 Gt')
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else D/'frozen')
