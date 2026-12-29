"""Join the depth-centered provinces with unchanged nuisance rates, then certify."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.optimize import minimize_scalar

from design import D, K, optimize, sites
from lateral import check_centered_metadata
from verify import certify


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def normalized(x, reference):
    d = np.sqrt(reference.diagonal(axis1=1,axis2=2))
    return float(np.max(abs(x-reference)/d[:,:,None]/d[:,None,:]))


def assemble(destination, centered, batches, direct, original):
    cfg=(centered/'config.json').read_bytes()
    assert json.loads(cfg)['argv']==['--lateral']
    key=hashlib.sha256(cfg).hexdigest()
    catalog={r[66:]:r[:64] for r in (original/'batches.sha256').read_text().splitlines()}
    with np.load(centered/'control.npz') as ctl, np.load(direct) as check:
        assert str(ctl['token'])==key
        np.testing.assert_array_equal(ctl['coords'],check['coords'])
        base=ctl['base']
        np.testing.assert_allclose(base,check['base'],atol=3.e-11,rtol=1.e-10)
        ctrl=ctl['coords']
        controls=ctl['rates']
        assert str(check['bin_order'])=='zenith,azimuth,energy,sample'
        direct_rates=check['rates']
        means=ctl['means']
    with np.load(original/'control.npz') as data:
        np.testing.assert_allclose(base,data['base'],atol=3.e-11,rtol=1.e-10)
    ok=base>1.e-30
    assert np.isfinite(base).all() and base.min()>=0 and ok.sum()==5760
    diag=np.sqrt(base[ok])
    F=[]
    checks=[]
    control_ids=[sites.tolist().index(c) for c in ctrl.tolist()]
    sample=np.empty_like(direct_rates)
    assert len(catalog)==len(range(0,len(sites),80))
    for start in range(0,len(sites),80):
        name=f'batch_{start:05d}.npz'
        assert digest(batches/name)==catalog[name],name
        checks.append(digest(centered/name)+'  '+name)
        xy=sites[start:start+80]
        with np.load(centered/name) as x,np.load(batches/name) as orig:
            np.testing.assert_array_equal(x['coords'],xy)
            np.testing.assert_array_equal(orig['coords'],xy)
            assert str(x['token'])==key
            rates=np.concatenate([x['rates'],orig['rates'][:,2:5]],axis=1)
        assert rates.shape==(len(xy),5,len(base)) and np.isfinite(rates).all()
        assert np.count_nonzero(rates[:,:,~ok])==0
        for k,i in enumerate(control_ids):
            if start<=i<start+len(xy):
                sample[k]=rates[i-start]
        X=rates[:,:,ok]/diag
        F.append(X@X.transpose(0,2,1))
    np.testing.assert_allclose(controls,sample[:,:2],atol=1.e-11)
    np.savez_compressed(destination,coords=sites,F=np.concatenate(F),base=base,controls=ctrl,
                        rates=sample,direct=direct_rates,means=means,token=key,
                        bin_order="zenith,azimuth,energy,sample",step_km=20.)
    destination.with_suffix('.sha256').write_text('\n'.join(checks)+'\n')


def verify_batches(data,centered,batches):
    check_centered_metadata(centered, data)
    base=data['base']
    ok=base>1.e-30
    F=data['F']
    catalog=(D/'lateral.sha256').read_text().splitlines()
    assert len(catalog)==len(range(0,len(sites),80))
    for i,row in enumerate(catalog):
        start=i*80
        name=f'batch_{start:05d}.npz'
        assert row==digest(centered/name)+'  '+name
        with np.load(centered/name) as x,np.load(batches/name) as other:
            np.testing.assert_array_equal(x['coords'],sites[start:start+80])
            np.testing.assert_array_equal(other['coords'],x['coords'])
            assert str(x['token'])==str(data['token'])
            X=np.concatenate((x['rates'],other['rates'][:,2:5]),axis=1)
        assert np.all(X[:,:,~ok]==0.)
        Y=X[:,:,ok]/np.sqrt(base[ok])
        # Independent summation over bins, without calling the assembly routine.
        err=normalized(np.einsum('nib,njb->nij',Y,Y),F[start:start+80])
        assert err<2.e-12,(start,err)


def replay(path,raw=()):
    with np.load(path) as data:
        np.testing.assert_array_equal(data['coords'],sites)
        assert float(data['step_km'])==20. and str(data['bin_order'])=='zenith,azimuth,energy,sample'
        if raw:
            verify_batches(data,*raw)
        F=data['F']
        base=data['base']
        ok=base>1.e-30
        ids=[sites.tolist().index(c) for c in data['controls'].tolist()]
        def gram(rates):
            w=rates[:,:,ok]/np.sqrt(base[ok])
            return w@w.transpose(0,2,1)
        np.testing.assert_allclose(gram(data['rates']),F[ids],atol=1.e-17)
        err=normalized(gram(data['direct']),F[ids])
        assert err<2.e-6,err
    with np.load(D/'frozen/grid.npz') as g:
        np.testing.assert_allclose(g['F'][:,2:5,2:5],F[:,2:5,2:5],rtol=1.e-8,atol=1.e-16)
    result=optimize(F,sites)
    proof=certify(F,sites,result)
    A,B=(F[sites.tolist().index(xy)] for xy in result['pair_xy'])
    def mass(w):
        return float(K*np.diag(np.linalg.inv(w*A+(1.-w)*B))[:2].max())
    alt=minimize_scalar(mass,bounds=(0.,1.),method='bounded',options={'xatol':1.e-13})
    assert alt.success and abs(alt.fun-result['pair_upper'])<2.e-6
    ref=json.loads((D/'frozen/sem.json').read_text())
    fixed=[]
    for xy,weights in ((ref['pair_xy'],[ref['pair']['x'],1-ref['pair']['x']]),
                       (ref['network']['sites'],ref['network']['weights'])):
        rows=[sites.tolist().index(c) for c in xy]
        fixed.append(float(max(K*np.diag(np.linalg.inv(np.tensordot(weights,F[rows],axes=1)))[:2])))
    return dict(n=len(F),control_difference=err,verification=proof,fit=result,
                fixed_pair_and_network_Gt=fixed)


if __name__=='__main__':
    path=Path(sys.argv[1])
    raw=()
    if len(sys.argv)>2:
        if sys.argv[2]=='--verify-batches':
            raw=tuple(map(Path,sys.argv[3:]))
            assert len(raw)==2
        else:
            assemble(path,*map(Path,sys.argv[2:]))
    print(json.dumps(replay(path,raw),indent=2,allow_nan=False))
