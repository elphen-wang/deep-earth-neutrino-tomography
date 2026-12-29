"""Low-threshold quadrature with unchanged detector response and projected flux."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CASES=(("KM3NeT-ORCA",9.,52.,0.,(0.,0.),.3,True),
       ("Super-K",36.42,137.31,20.,(.30,.30),.3,False),
       ("DUNE",44.35,-103.79,7.5,(.13,.175),.5,False))


def integrate(n, grid, pr, flux):
    import facilities as vc
    from physics.response_studies import build_prem_tables_custom
    edges=np.geomspace(.3,100.,30*n+1)
    energy=np.sqrt(edges[1:]*edges[:-1])
    dE=np.diff(edges)
    weights=[vc.interp_flux_180(f,energy) for f in flux]
    A=np.zeros((3,4,6,10,12,30))
    lats=np.array([c[1] for c in CASES])
    lons=np.array([c[2] for c in CASES])
    for j in range(n):
        idx=slice(j,None,n)
        E=energy[idx]
        hr,hi,tb=build_prem_tables_custom(pr,16,E)
        p0=np.zeros((10,30,2,2,2))
        for iz,ic in np.ndindex(10,16):
            p0[iz]+=pr['CZ_W'][iz,ic]*tb[iz,ic]['P0_sub'].get().transpose(2,0,1).reshape(30,2,2,2)
        dp=vc.rega.eval_batch_ncz_gpu(lats,lons,pr,16,hr,hi,tb,grid,ie_start=0).get()
        for ii,(_,_,_,_,sigma,eth,cid) in enumerate(CASES):
            for beta in (0,1):
                M=vc.migE_exact(sigma[beta],E,eth)
                for col,alpha,h in vc.COL_AB:
                    w=weights[ii][:,idx,col]*vc.xcc_linear(E,bool(h))*dE[idx]*vc.MT*vc.NA_PER_G*vc.SEC_PER_YR*vc.dOMEGA
                    sample=2*h*cid+beta
                    A[ii,sample,0]+=((w*p0[:,:,h,alpha,beta])@M.T)[:,None,:]
                    A[ii,sample,1:]+=(w[None,:,None,:]*dp[ii,:,:,:,:,h,alpha,beta])@M.T
        del tb
        print("energy",j+1,n,flush=True)
    return np.stack([np.einsum('yz,cizpe->icype',vc.migZ_uniform(c[3]),A[i]).reshape(6,-1)
                     for i,c in enumerate(CASES)])


def propagate(path):
    import facilities as vc
    from flux_inputs import read_flux
    pre=dict(np.load(ROOT/'outputs/prem_paths_split_16.npz'))
    z=np.load(ROOT/'outputs/earth_model_3d_templates.npz')
    grid=vc.geo.ExactGPUGrid(z["semucb_depth"],z["semucb_lat"],z["semucb_lon"],z["semucb_templates"][:5])
    flux=[read_flux(ROOT,c[0],vc.scan.E_AN) for c in CASES]
    np.savez_compressed(path,**{str(n):integrate(n,grid,pre,flux) for n in (6,24)})


def profile(q):
    q=q[:,q[0]>1e-30]
    truth=q.sum(axis=0)
    cols=q[3:]
    assert np.min(truth)>0
    scale=np.sqrt(q[0])
    # The exact Poisson score is zero at a profiled interior minimum.
    def score(x):
        mu=q[0]+x@cols
        return cols@((mu-truth)/mu)
    def hess(x):
        mu=q[0]+x@cols
        return (cols*(truth/mu**2))@cols.T
    from scipy.optimize import root
    sol=root(score,np.ones(3),jac=hess)
    mu=q[0]+sol.x@cols
    assert np.min(mu)>0 and np.max(abs(np.linalg.solve(hess(sol.x),score(sol.x))))<1e-7
    z=(mu-truth)/truth
    r=q[1:3].sum(0)/scale
    x=(cols/scale).T
    d=r-x@np.linalg.lstsq(x,r,rcond=None)[0]
    return [d@d,2*truth@(z-np.log1p(z))]


def verify(path):
    frozen=json.loads((ROOT/'outputs/semucb_8fac_results.json').read_text())['per_facility']
    with np.load(path) as f:
        a,b=[np.array([profile(q) for q in f[str(n)]]) for n in (6,24)]
    for i,exposure in ((1,.0225*.80),(2,.04*.85)):
        np.testing.assert_allclose(a[i,1]*exposure,frozen[CASES[i][0]]['llsvp_q2']['dchi2_yr'],
                                   rtol=2.e-7,atol=0.)
    return {name:dict(six=u.tolist(),twenty_four=v.tolist(),increase_pct=(100*(v/u-1.)).tolist())
            for name,u,v in zip(('ideal','Super-K','DUNE'),a,b,strict=True)}


if __name__=='__main__':
    path=Path(sys.argv[1])
    if '--replay' not in sys.argv:
        propagate(path)
    print(json.dumps(verify(path),indent=2,allow_nan=False))
