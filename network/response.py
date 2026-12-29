"""Ray migration on a sphere. Reco sectors can be finer than the true 30-deg groups."""
import numpy as np
from scipy.stats import qmc

def response(cz, naz=16, bins=12, origin=0., power=18, seed=734248):
    u,v=qmc.Sobol(2,scramble=True,seed=seed).random_base2(power).T
    theta=np.deg2rad(5.)*np.sqrt(-2*np.log1p(-u))
    a,b,d=np.cos(theta),np.sin(theta)*np.cos(2*np.pi*v),np.sin(theta)*np.sin(2*np.pi*v)
    # Only compute first sector, then cyclically shift by integer groups.
    assert bins%12==0
    out=np.zeros((*cz.shape,naz,10,bins))
    for idx,c in np.ndenumerate(cz):
        s=np.sqrt(1-c*c)
        z=np.floor(-10*(c*a-s*b)).astype(int)
        p=np.arctan2(d,s*a+c*b)*bins/(2*np.pi)-origin*bins/360.
        ok=(z>=0)&(z<10)
        base=z[ok]*bins
        p=p[ok]
        for q in range(naz):
            ids=base+np.floor(p+(q+.5)*bins/(12*naz)).astype(int)%bins
            out[idx][q]=np.bincount(ids,minlength=10*bins).reshape(10,bins)/len(u)
    assert np.all(out>=0.) and np.all(out.sum((-2,-1))<=1.)
    return out

def expand(R):
    bins=R.shape[-1]
    return np.stack([np.roll(R,i*(bins//12),axis=-1) for i in range(12)],axis=2)
