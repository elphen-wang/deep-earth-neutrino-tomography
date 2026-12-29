"""Independent CPU PREM propagation and station nuisance derivatives."""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm
sys.path.insert(0,str(Path('scripts').resolve()))
import facilities as vc
import detector as scan

def rates(dest):
    p=np.load('outputs/prem_paths_split_16.npz')
    edge=vc.E_EDGE
    grid=np.geomspace(edge[:-1],edge[1:],7)
    e=np.sqrt(grid[1:]*grid[:-1]).T.flatten()
    mix=np.eye(3)
    for i,j,ss in [(1,2,.514),(0,2,.0219),(0,1,.304)]:
        r=np.eye(3)
        r[i,i]=r[j,j]=np.sqrt(1-ss)
        r[i,j]=np.sqrt(ss)
        r[j,i]=-r[i,j]
        mix=mix@r
    mass=mix@np.diag([0.,7.53e-5,2.52e-3])@mix.T
    km=1./1.973269788e-10
    matter=np.sqrt(2.)*1.1663787e-5*6.022140857e23*.001/km**2
    hv=mass*(km/(2.e9*e[:,None,None]))
    flux=vc.interp_flux_180(scan.load_flux('KM3NeT-ORCA'),e)
    W=flux*(vc.MT*.8*vc.NA_PER_G*vc.SEC_PER_YR*vc.dOMEGA*np.diff(grid,axis=0).T.ravel())[None,:,None]
    M=vc.migE_exact(.12,e,1.)
    R=np.load(dest/'scan/response.npy').sum(-1).mean(2)
    out=np.zeros((3,10,30,2))
    exact=0.
    for i,j in np.ndindex(10,16):
        n=int(p['nseg'].reshape(10,16)[i,j])
        L,rho,ye=(p[k].reshape(10,16,-1)[i,j,:n] for k in ['L','rho','zoa'])
        for h in (0,1):
            V=(-1.)**h*matter*rho*ye
            pot,ix=np.unique(V,return_inverse=True)
            H=np.broadcast_to(hv,(len(pot),len(e),3,3)).copy()
            H[:,:,0,0]+=pot[:,None]
            d,U=np.linalg.eigh(H)
            S=np.broadcast_to(np.eye(3),(len(e),3,3)).copy()
            for k,t in enumerate(L):
                u=U[ix[k]]
                S=u@(np.exp(-1j*t*d[ix[k]])[:,:,None]*(u.transpose(0,2,1)@S))
            if (i,j) in ((9,14),(8,3),(4,8)):
                for l in [43,75,103,149]:
                    X=np.eye(3)
                    for k,t in enumerate(L):X=expm(-1j*t*H[ix[k],l])@X
                    exact=max(exact,float(np.max(abs(X-S[l]))))
            P=abs(S[:,:2,:2])**2
            N=sum((W[i,:,col]*vc.xcc_linear(e,bool(h)))[:,None]*P[:,:,a] for col,a,sign in vc.COL_AB if sign==h)
            deriv=np.stack((N,N*np.log(e[:,None]/5.),N*h))
            out+=p['CZ_W'][i,j]*np.einsum('r,qe,keb->krqb',R[i,j],M,deriv,optimize=True)
    full=np.repeat(out[:,:,None],12,axis=2).reshape(3,-1)
    base=np.load(dest/'scan/control.npz')['base']
    print('CPU checks',exact,abs(full[0]-base).max())
    assert exact<1.e-10
    np.testing.assert_allclose(full[0],base,rtol=2.e-10,atol=1.e-14)
    np.savez(dest/'modes.npz',rates=full,expm_error=exact,rate_error=abs(full[0]-base).max())
if __name__=='__main__':rates(Path(sys.argv[1]))
