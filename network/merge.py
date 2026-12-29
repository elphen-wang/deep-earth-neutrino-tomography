"""Reconstruct co-registered full-grid matrices for the path-refined calculation."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
from design import D,sites
def modes(base,rates):
    z,p,e,b=np.indices((10,12,30,2)).reshape(4,-1)
    cz=.5-(z+.5)/10
    phi=(p+.5)*np.pi/6
    E=np.geomspace(.3,100.,31)
    band=np.digitize(np.sqrt(E[e]*E[e+1]),[2,5,12])
    def basis(split):
        rows=[base,rates[1],rates[2],base*(b==0),base*cz]
        g=4*band+2*(z>=8)+b if split else np.zeros_like(b)
        for a in np.unique(g):
            for h in (np.sin(phi),np.cos(phi)):rows.append(base*(g==a)*h)
        vals=np.stack(rows)
        q=np.divide(vals,np.sqrt(base),out=np.zeros_like(vals),where=base>1.e-30)
        assert np.linalg.matrix_rank(q)==len(rows)
        return np.linalg.qr(q.T,mode='reduced')[0]
    return basis(False),basis(True)



def main(root):
    folder=root/'scan'
    cfg=(folder/'config.json').read_bytes()
    token=hashlib.sha256(cfg).hexdigest()
    rec=json.loads(cfg)
    if rec['argv']:
        raise ValueError('A control scan cannot be merged as a global scan')
    for src,h in rec['hashes'].items():
        path=D/src if src.endswith('.py') else D.parent/src
        if hashlib.sha256(path.read_bytes()).hexdigest()!=h:
            raise ValueError(f"Source changed during scan: {path}")
    ctl=np.load(folder/'control.npz')
    base=ctl['base']
    q7,q37=modes(base,np.load(root/'modes.npz')['rates'])
    mats={k:[] for k in ('F','ring','smooth','bands')}
    fine={k:[] for k in ctl if k.startswith(('b12_','b24_','b48_'))}
    coords=[]
    digest=[]
    err=0.
    for path in sorted(folder.glob('batch_*.npz')):
        if '.part.' in path.name:continue
        with path.open('rb') as h:digest.append(hashlib.file_digest(h,'sha256').hexdigest()+'  '+path.name)
        with np.load(path) as z:
            assert str(z['token'])==token
            coords.append(z['coords'])
            rates=z['rates']
            x=np.concatenate([rates,np.broadcast_to(ctl['shell'],(len(rates),1,len(base)))],axis=1)
            if (base<0).any() or not np.isfinite(base).all() or not np.isfinite(x).all() or np.any(x[...,base<=1.e-30]!=0):
                raise ValueError(f"Invalid baseline or shift in {path}")
            X=np.divide(x,np.sqrt(base),out=np.zeros_like(x),where=base>1.e-30)
            F=X@X.transpose(0,2,1)
            a=np.sqrt(np.diagonal(F[:,:5,:5],axis1=1,axis2=2))
            err=max(err,abs((F[:,:5,:5]-z['b12_0'])/a[:,:,None]/a[:,None,:]).max())
            for k in fine:fine[k].append(z[k])
            mats['F'].append(F)
            Y=X[:,:5].reshape(len(X),5,10,12,60)
            Y=(Y-Y.mean(3,keepdims=True)).reshape(len(X),5,-1)
            mats['ring'].append(Y@Y.transpose(0,2,1))
            X=X[:,[0,1,2,3,4,7]]
            for label,q in [('smooth',q7),('bands',q37)]:
                h=X@q
                mats[label].append(X@X.transpose(0,2,1)-h@h.transpose(0,2,1))
    print('entries',sum(map(len,coords)),'relative Fisher error',err)
    assert err<1.e-10
    np.testing.assert_array_equal(np.concatenate(coords),sites)
    for name,group in [('grid',mats),('fine',fine)]:
        np.savez_compressed(folder/(name+'.npz'),coords=sites,**{k:np.concatenate(v) for k,v in group.items()})
    (folder/'batches.sha256').write_text('\n'.join(digest)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
