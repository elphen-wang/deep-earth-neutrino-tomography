"""Summarize numerical convergence, preserving the distinction from changing observables."""
from pathlib import Path
import json
import sys
import numpy as np
from design import K,D,pair,optimize,mix

def metrics(f,xy):
    p=pair(*f[:2])
    net=optimize(f,xy)
    single=K*np.diagonal(np.linalg.inv(f),axis1=1,axis2=2)[:,:2]
    return dict(reference_pair=p['mass_Gt'],reference_single=max(single[4]),
        restricted_pair=net['pair_upper'],restricted_net=net['network']['upper_Gt'],
        excess=net['excess_pct'],xy=net['network']['sites'],pair_xy=net['pair_xy'])

def main(root):
    old=root/'control.npz'
    z=np.load(old)
    xy=z['coords']
    f=z['F'][:,:5,:5]
    out={'production':metrics(f,xy)}
    for name in ('reference','az32','energy12','zen32','step20','step10'):
        v=np.load(root/(name+'.npz'))
        np.testing.assert_array_equal(xy,v['coords'])
        if str(v['bin_order'])!='zenith,azimuth,energy,sample':
            raise ValueError("unexpected detector-bin layout")
        ok=v['base']>1.e-30
        if np.flatnonzero(ok)[0]!=12 or np.any(v['rates'][...,~ok]):
            raise ValueError("invalid threshold or rate ordering")
        G=v['rates'][:,:,ok]/np.sqrt(v['base'][ok])
        np.testing.assert_allclose(G@G.transpose(0,2,1),v['F'],rtol=1.e-10,atol=1.e-14)
        out[name]=metrics(v['F'],xy)
        if name=='reference':
            diag=np.sqrt(f.diagonal(axis1=1,axis2=2))
            err=abs((v['F']-f)/diag[:,:,None]/diag[:,None,:]).max()
            assert err<5.e-6
            out['production']['max_scaled_error']=err
        if name in ('reference','az32'):
            for k in v.files:
                if k.startswith(('b12_', 'b24_', 'b48_')) or k in ('average','alternate'):
                    out[name+'_'+k]=metrics(v[k],xy)
    # Compare rate columns as well as Gram matrices to catch axis swaps.
    with np.load(root/'step20.npz') as direct, np.load(D/'frozen/control.npz') as ctrl:
        np.testing.assert_array_equal(direct['coords'],ctrl['coords'])
        np.testing.assert_allclose(direct['base'],ctrl['base'],rtol=1.e-10,atol=2.e-11)
        ref=ctrl['rates'][:,:5]
        err=np.linalg.norm(direct['rates']-ref,axis=(1,2))/np.linalg.norm(ref,axis=(1,2))
        if np.max(err)>3.e-9:
            raise ValueError(f"Direct propagation disagrees with frozen rates: {err}")
    for key,r in out.items():
        print(key,*[round(r[k],5) for k in ('reference_pair','reference_single','restricted_pair','restricted_net','excess')])
    (root/'controls.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
