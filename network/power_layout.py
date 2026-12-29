"""Joint positive crossings for the nominal pair and network at fixed shares."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

from design import K
from layout import read_nominal
from network_bounds import probability


def power(mass, m, r):
    # Integrate d(Phi_2)/dr as an independent check of conditional quadrature.
    a,b=3*(np.sqrt(mass/m)-1.)
    def density(t):
        v=1.-t*t
        return np.exp(-(a*a+b*b-2*t*a*b)/(2*v))/(2*np.pi*np.sqrt(v))
    p=ndtr(a)*ndtr(b)+quad(density,0.,r,epsabs=1.e-13)[0]
    np.testing.assert_allclose(p,probability(mass,m,r),atol=2.e-12,rtol=0.)
    return float(p)


def check_samples(rng, rates, V, M, p):
    # Fixed PREM weights, independent counts in each selected site/bin.
    base=rates[0]
    unit=rates[1:]
    T=30000*M
    se=np.sqrt(np.diag(V)[:2]/T)
    proj=(unit.T@V[:,:2])/(base[:,None]*T*se)
    mean=T*rates.sum(0)
    hits=0
    trials=10000
    for i in range(0,trials,80):
        x=rng.poisson(mean,size=(min(80,trials-i),len(mean)))
        hits+=int(np.all((x-mean)@proj+1/se>3.,axis=1).sum())
    assert abs(hits/trials-p)<5*np.sqrt(p*(1.-p)/trials)
    return hits


def main(root):
    ref=read_nominal(root)
    net=ref['network']
    pair=ref['pair']
    X=np.load(root/'support.npz')
    base=X['base']
    ok=base>1.e-30
    rng=np.random.default_rng(315456)
    result=dict(count_per_Mtyr=float(base.sum()))
    for name,coords,weights in (
        ('pair',ref['pair_xy'],[pair['x'],1.-pair['x']]),
        ('network',net['sites'],net['weights'])):
        rows=[X['coords'].tolist().index(s) for s in coords]
        rates=np.hstack([w*np.vstack((base[ok],X['rates'][i][:,ok]))
                         for w,i in zip(weights,rows,strict=True)])
        F=(rates[1:]/rates[0])@rates[1:].T
        V=np.linalg.inv(F)
        m=K*np.diag(V)[:2]
        r=V[0,1]/np.sqrt(V[0,0]*V[1,1])
        P=lambda mass: power(mass,m,r)
        nominal=max(m)
        np.testing.assert_allclose(nominal, pair['mass_Gt'] if name=='pair' else net['upper_Gt'],
                                   atol=1.e-7,rtol=0.)
        p90=brentq(lambda M:P(M)-.9,nominal,5.*nominal,xtol=1.e-11)
        summary=dict(weights=weights,sites=coords,correlation=r,nominal_Gt=nominal,
            nominal_power=P(nominal),power_at_pair_mass=P(pair['mass_Gt']),
            fixed_90_Gt=p90,nominal_events=nominal*30000*base.sum(),
            rms_projection=3/np.sqrt(nominal*30000*base.sum()))
        if name=='network':
            summary['poisson_hits_of_10000']=[check_samples(rng,rates,V,v,P(v)) for v in
                                               (nominal,pair['mass_Gt'],p90)]
        result[name]=summary
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'frozen')
