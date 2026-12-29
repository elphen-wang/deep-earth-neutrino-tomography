"""Independently reconstruct PREM segments, calibrated fluxes and the ocean screen."""
from pathlib import Path
import re
import sys
import numpy as np

D=Path(__file__).resolve().parents[1]
SITES={'KM3NeT-ORCA':'KM3NeT-ORCA','Super-K':'SK','Hyper-K(2027)':'SK','DUNE':'DUNE',
       'ESSnuSB':'IceCube','IceCube-DeepCore':'IceCube','IceCube-Upgrade':'IceCube',
       'INO-ICAL':'INO'}
PREFIX={'KM3NeT-ORCA':'orca','SK':'kam','DUNE':'dune','INO':'ino','IceCube':'icecube'}


def paths(root):
    # OscProb stores the shell table in single precision, then computes lengths in double.
    radius,rho,ye=np.loadtxt(root/'OscProb/PremTables/prem_425layers.txt',
                             dtype=np.float32).astype(float).T[:3]
    assert len(radius)==425 and list(radius[-3:])==[6368.,6371.,6386.]
    for count in (16,32):
        pre=np.load(root/f'outputs/prem_paths_split_{count}.npz')
        for i in range(10):
            bounds=[i/10,(i+1)/10]
            if i==8:
                bounds.insert(1,np.sqrt(1-(3480./6368.)**2))
            u,w=np.polynomial.legendre.leggauss(count//(len(bounds)-1))
            nodes=np.hstack([-(a+(b-a)*(u+1)/2) for a,b in zip(bounds,bounds[1:])])
            weights=np.hstack([5*(b-a)*w for a,b in zip(bounds,bounds[1:])])
            np.testing.assert_allclose(pre['CZ_SUB'][i],nodes,atol=1.e-14,rtol=0.)
            np.testing.assert_allclose(pre['CZ_W'][i],weights,atol=1.e-14,rtol=0.)
        for i,c in enumerate(pre['CZ_SUB'].ravel()):
            b2=6368.**2*(1.-c*c)
            d=np.sqrt(radius[radius**2>b2]**2-b2)
            edges=np.r_[-d[::-1],d[:-2]]
            mid=(edges[:-1]+edges[1:])/2
            segment=radius.searchsorted(np.sqrt(b2+mid**2))
            n=len(mid)
            assert n==pre['nseg'][i]
            for key,val in [('L',np.diff(edges)),('s_mid',mid-edges[-1]),
                            ('rho',rho[segment]),('zoa',ye[segment])]:
                np.testing.assert_allclose(pre[key][i,:n],val,rtol=0,atol=1.e-8)
    print("Matched 480 PREM paths, split quadratures, densities and electron fractions")


def upgoing(path):
    blocks=[]
    for row in path.read_text().splitlines():
        if 'cosZ' in row:
            c=float(re.search(r'cosZ\s*=\s*(\S+)',row)[1])
            if c<0:
                blocks.append([])
        elif row.strip() and not row.strip().startswith('Enu') and c<0:
            blocks[-1].append(list(map(float,row.split())))
    a=np.asarray(blocks)
    return a.reshape(10,-1,*a.shape[1:])


def flux(root):
    generic=np.load(root/'input_data/daemonflux_flux_generic.npz')
    calib=np.load(root/'input_data/daemonflux_site_calib.npz')
    E=generic['E']
    table=generic['flux']
    np.testing.assert_allclose(generic['abs_cosz'],np.arange(.05,1,.1))
    np.testing.assert_array_equal(calib['E'],E)
    for site,code in PREFIX.items():
        sub='without' if site=='INO' else 'with'
        phi='01' if site=='INO' else '12'
        src=root/f'input_data/atm_nu_flux_data/{site}/solar-min_{sub}-muon-in-earth/{code}-ally-20-{phi}-solmin.d'
        raw=upgoing(src)
        avg=raw[...,1:].mean(axis=1).sum(axis=(0,2))
        total=np.interp(E,raw[0,0,:,0],avg,left=0.,right=0.)
        factor=total/np.maximum(1.e-12,table.sum(axis=(0,2)))
        use=E>=.1
        np.testing.assert_allclose(factor[use],calib['kappa_'+site][use],rtol=2.e-12,atol=1.e-12)
        for label,source in SITES.items():
            if source!=site:
                continue
            files=list((root/'input_data/daemonflux'/label).glob('*.d'))
            assert len(files)==1
            target=upgoing(files[0])
            np.testing.assert_array_equal(target[0,0,:,0],E[use])
            pred=table[:,use,:]*factor[None,use,None]
            np.testing.assert_allclose(target[...,1:],np.broadcast_to(pred[:,None],target[...,1:].shape),
                                       rtol=5.1e-5,atol=0.)
            print("Matched calibrated upgoing flux",label,source)


def terrain(root):
    grid=np.load(D/'input_data/etopo1_1deg.npz')
    data=np.loadtxt(root/'input_data/etopo1_1deg.csv',skiprows=2,delimiter=',')
    lat,lon=np.meshgrid(grid['lat_grid'],grid['lon_grid'],indexing='ij')
    np.testing.assert_array_equal(data,np.column_stack((lat.ravel(),lon.ravel(),grid['elevation_m'].ravel())))
    print("Matched ETOPO1 node export, including the unique longitude seam")


def seismic(root):
    from tempfile import TemporaryDirectory
    sys.path.insert(0,str(D/'scripts'))
    import earth_model_3d as earth
    with TemporaryDirectory() as sandbox:
        earth.DATA_DIR=str(root/'input_data/earth_models')
        earth.CACHE_PATH=str(Path(sandbox)/'templates.npz')
        with earth.build_and_cache(force=True) as gen,np.load(root/'outputs/earth_model_3d_templates.npz') as ref:
            for key in ('semucb_templates','semucb_llsvp_unif','s40rts_templates'):
                np.testing.assert_allclose(gen[key],ref[key],atol=2.e-9,rtol=1.e-6)
            for prefix in ('semucb','s40rts'):
                for axis in ('depth','lat','lon'):
                    key=prefix+'_'+axis
                    np.testing.assert_array_equal(gen[key],ref[key])
            # The 287 ten-kilometre levels exclude the endpoints and both sides of seven jumps.
            jumps = np.array([80, 220, 400, 600, 670, 771, 2741], dtype=float)
            depths = np.sort(np.r_[24.4, np.arange(25, 2886, 10), jumps, jumps + .01, 2891.])
            np.testing.assert_array_equal(gen['s40rts_depth'], depths.astype(np.float32))
    print("Matched seismic shapes and coordinates including all 303 S40RTS depths")


if __name__=='__main__':
    folder=Path(sys.argv[1])
    terrain(folder)
    paths(folder)
    flux(folder)
    seismic(folder)
