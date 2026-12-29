"""Direct control calculations for the ray-resolved design."""
import sys, math, json, time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from response import response, expand
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent/'scripts/physics'),str(D.parent/'scripts')]
from network_bounds import pair

def individual(lats, lons, prem_d, n_cz, Hvac_r, Hvac_i, tables, grid,
                           ph_centers_deg, sector_w_deg=30.0, *, cutoff=1e-6):
    """Keep one output row per ray offset, using the direct propagator."""
    B = len(lats)
    K = grid.K
    CZ_SUB = prem_d["CZ_SUB"]
    CZ_W = prem_d["CZ_W"]
    offsets = ((np.arange(16) + 0.5) / 16.0 - 0.5) * sector_w_deg
    PH_SUB = np.asarray(ph_centers_deg, dtype=np.float64)[:, None] + offsets[None, :]
    ph_rad = cp.radians(cp.asarray(PH_SUB, dtype=cp.float64))
    sin_ph, cos_ph = cp.sin(ph_rad), cp.cos(ph_rad)

    lat_r = cp.radians(cp.asarray(lats, dtype=cp.float64))
    lon_r = cp.radians(cp.asarray(lons, dtype=cp.float64))
    cl, sl, co, so = cp.cos(lat_r), cp.sin(lat_r), cp.cos(lon_r), cp.sin(lon_r)
    up = cp.stack([cl * co, cl * so, sl], axis=-1)
    east = cp.stack([-so, co, cp.zeros_like(so)], axis=-1)
    north = cp.stack([-sl * co, -sl * so, cl], axis=-1)
    P_det = cp.ascontiguousarray(6368.0 * up)

    dP_all = cp.zeros((16*B, K, 10, 12, 30, 2, 2, 2), dtype=cp.float64)
    n_rays = B * 192
    blk = 256
    for iz in range(10):
        dP_iz = cp.zeros((16*B, K, 12, 30, 2, 2, 2), dtype=cp.float64)
        for ic in range(n_cz):
            tab = tables[(iz, ic)]
            ks = tab["ks"]
            cosT = float(CZ_SUB[iz, ic])
            sinT = math.sqrt(max(0.0, 1.0 - cosT * cosT))
            w_dir = float(CZ_W[iz, ic]) / 16.0
            dv = cp.ascontiguousarray(
                sinT * (cos_ph[None, :, :, None] * north[:, None, None, :] + sin_ph[None, :, :, None] * east[:, None, None, :])
                - cosT * up[:, None, None, :]
            )
            df_buf = cp.empty((n_rays * K, ks), dtype=cp.float32)
            geo._KERNEL_LOOKUP(
                ((n_rays * ks + blk - 1) // blk,), (blk,),
                (n_rays, ks, K, grid.nz, grid.nlat, grid.nlon, grid.uniform_depth,
                 grid.d_min, grid.d_max, grid.dd, grid.depth, grid.lat0, grid.dlat,
                 grid.lon0, grid.dlon, grid.T_flat, P_det, dv, tab["sm"], df_buf),
            )
            nz_mask = cp.abs(df_buf) >= cutoff
            active_idx = cp.nonzero(cp.any(nz_mask, axis=1))[0]
            n_act = int(active_idx.size)
            if n_act == 0:
                continue
            act_df = cp.ascontiguousarray(df_buf[active_idx])
            act_nz = nz_mask[active_idx]
            k_start = cp.argmax(act_nz, axis=1).astype(cp.int32)
            k_end = (ks - 1 - cp.argmax(act_nz[:, ::-1], axis=1)).astype(cp.int32)
            ray_id = (active_idx // K).astype(cp.int32)
            ray_tmpl = (active_idx % K).astype(cp.int32)
            ray_site = ((ray_id // 192)*16+ray_id%16).astype(cp.int32)
            ray_ip = ((ray_id % 192) // 16).astype(cp.int32)
            prop_k = rega._KERNEL_PROP_FAST
            prop_k(
                ((n_act * 2 * 30 + blk - 1) // blk,), (blk,),
                (n_act, ks, 0, 30, ray_site, ray_tmpl, ray_ip, k_start, k_end, act_df,
                 tab["L"], tab["Ve"], Hvac_r, Hvac_i,
                 tab["U0_r"], tab["U0_i"], tab["F_r"], tab["F_i"],
                 tab["B_r"], tab["B_i"], tab["P0_sub"], w_dir, K, dP_iz),
            )
        dP_all[:, :, iz] = dP_iz
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(dP_all)

def integrate(coords,nz=16,nsub=6,naz=16,ds=0,params=None,cutoff=1e-6,*,cache=None,lateral=False,osc=None,cross_section=None):
    import response_studies as rc
    global cp,geo,rega
    cp,geo,rega=rc.cp,rc.geo,rc.rega
    if cross_section is None:
        cross_section=rc.vc8.xcc_linear
    osc=osc or {}
    pre=dict(np.load(f'outputs/prem_paths_split_{nz}.npz'))
    if ds: pre=rc.subdivide_prem(pre,ds)
    tm=np.ascontiguousarray(rc.sem_tmpl[:5])
    if lateral:
        from lateral import province_means
        tm=tm.copy()
        tm[:2]-=province_means(rc.tmpl_npz)[:,:,None,None]
    if params is not None:
        tm=(np.array(params,dtype=np.float32)@tm.reshape(5,-1)).reshape((-1,)+tm.shape[1:])
        assert np.abs(tm).max()<1
    grid=geo.ExactGPUGrid(rc.sem_dep,rc.sem_lat,rc.sem_lon,tm)
    e=rc.E_EDGE
    edges=np.geomspace(e[:-1],e[1:],nsub+1)
    sub=np.sqrt(edges[:-1]*edges[1:])
    E=sub.T.ravel()
    flux=rc.vc8.interp_flux_180(rc.scan.load_flux('KM3NeT-ORCA'),E)
    W=flux*(rc.MT*.80*rc.NA_PER_G*rc.SEC_PER_YR*rc.dOMEGA*np.diff(edges,axis=0).T.ravel())[None,:,None]
    M=rc.vc8.migE_exact(.12,E,1.)
    lat,lon=coords.T.tolist()
    N=len(coords)
    assert naz in (16,32)
    offsets=[0.] if naz==16 else [-30/64,30/64]
    nr=len(offsets)
    rate=np.zeros((N,len(tm),10,nz,12,naz,2,30))
    ref=np.zeros((10,nz,2,30))
    for step,es in enumerate(sub):
        print('energy',step+1,nsub,time.ctime(),flush=True)
        key=(ds,nz,nsub,step,tuple(sorted(osc.items())))
        if cache is not None and key in cache:
            hr,hi,tables=cache[key]
        else:
            hr,hi,tables=rc.build_prem_tables_custom(pre,nz,es,**osc)
            if cache is not None:
                cache[key]=(hr,hi,tables)
        sl=slice(step,None,nsub)
        weights=np.zeros((10,30,2,2))
        for col,a,h in rc.COL_AB:
            weights[:,:,h,a]=W[:,sl,col]*cross_section(es,bool(h))
        for node in range(nz):
            local={(i,0):tables[i,node] for i in range(10)}
            p0=np.stack([cp.asnumpy(local[i,0]['P0_sub']).transpose(2,0,1) for i in range(10)]).reshape(10,30,2,2,2)
            p0*=pre['CZ_W'][:,node,None,None,None,None]
            ref[:,node]+=np.einsum('zeha,zehab->zbe',weights,p0)@M[:,sl].T
            one={k:pre[k][:,node:node+1] for k in ('CZ_W','CZ_SUB')}
            for j,off in enumerate(offsets):
                dp=individual(lat,lon,one,1,hr,hi,local,grid,(np.arange(12)+.5)*30.+off,cutoff=cutoff)
                dp=dp.reshape(N,16,len(tm),10,12,30,2,2,2)
                r=np.einsum('zeha,sqkzpehab->skzpqbe',weights,dp)
                rate[:,:,:,node,:,j::nr]+=(r@M[:,sl].T)/nr
        del tables
    return rate,ref,pre['CZ_SUB']

def fold(data,ref,small,avg=False):
    ns,k,z,n,p,q,b,e=data.shape
    bins=small.shape[-1]
    if avg: small=np.broadcast_to(small.mean(2,keepdims=True),small.shape)
    # Rotate by whole sectors using sparse projections, independent of the GPU scatter.
    A=csr_matrix(expand(small).reshape(-1,10*bins).T)
    prem=np.einsum('ijr,ijbe->rbe',small.sum(-1).mean(2),ref)
    base=np.broadcast_to(prem[:,None],(10,bins,2,30)).flatten()*12/bins
    rates=np.empty((ns,k,10*bins*60))
    for i in range(ns):
        for j in range(k):
            rates[i,j]=(A@data[i,j].reshape(-1,60)).ravel()
    # Store both direct and interpolated results as zenith, azimuth, energy, sample.
    base=base.reshape(-1,2,30).swapaxes(-1,-2).reshape(-1)
    rates=rates.reshape(ns,k,-1,2,30).swapaxes(-1,-2).reshape(ns,k,-1)
    ok=base>1.e-30
    D=rates[:,:,ok]/np.sqrt(base[ok])
    return D@D.transpose(0,2,1),base,rates

def run(dest,label,coords,params=None):
    config={'reference':{},'zen32':dict(nz=32),'energy12':dict(nsub=12),'az32':dict(naz=32),
            'step20':dict(ds=20),'step10':dict(ds=10),'lateral_direct':dict(ds=20,lateral=True),'combined':dict(ds=20,nz=32,nsub=12,naz=32)}
    kwargs=config[label]
    data,ref,cz=integrate(coords,params=params,**kwargs)
    naz=data.shape[5]
    R=response(cz,naz)
    f,base,rates=fold(data,ref,R)
    obj=dict(coords=coords,base=base,rates=rates,F=f,bin_order='zenith,azimuth,energy,sample')
    if params is not None: obj['params']=params
    if label in ('az32','reference','combined'):
        obj['average']=fold(data,ref,R,True)[0]
        obj['alternate']=fold(data,ref,response(cz,naz,power=19,seed=129876))[0]
        # Angular histogram on a common finer mesh. Derive the shifted sector bins by exact grouping.
        fine=response(cz,naz,bins=192,power=18)
        for bins in (12,24,48):
            width=192//bins
            for phase in range(4):
                t=np.roll(fine,-phase*width//4,axis=-1)
                mat=t.reshape(*t.shape[:-1],bins,width).sum(-1)
                obj[f'b{bins}_{phase}']=fold(data,ref,mat)[0]
        np.testing.assert_allclose(obj['b12_0'],f,atol=1.e-16)
    np.savez_compressed(dest/(label+'.npz'),**obj)
    if params is None:print(label,pair(*f[:2]),flush=True)
    print('Finished',label,time.ctime(),flush=True)

if __name__=='__main__':
    dest=Path(sys.argv[1])
    coords=np.load(D/'frozen/control.npz')['coords']
    for label in sys.argv[2:]:
        run(dest,label,coords)
