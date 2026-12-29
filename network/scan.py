"""Global angular rescan. Run from the analysis directory with an empty output directory."""
import json
import math
import sys
import time
from pathlib import Path
import cupy as cp
import numpy as np

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/physics")]
from evolution import scan, vc8, em3d, geo, rega, _KERNEL_PROP_1B
from response import response, expand
import hashlib

scatter=cp.RawKernel(r"""
extern "C" __global__ void add(const long long* ids,const double* rates,const double* r,const int* rid,
                              double* out,int n,int K,int az,int bins,int width){
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u>=n*60) return;
    int t=u/60, e=u%60;
    long long id=ids[t];
    int ray=(id/K)%az, col=(id/(K*az))*K+id%K;
    double v=rates[u];
    if(v==0.) return;
    for(int j=0;j<width;j++){
        int b=rid[ray*width+j];
        if(b<0) break;
        double p=r[ray*width+j];
        if(p!=0.) atomicAdd(&out[(col*bins+b)*60+e],p*v);
    }
}
""","add")

def manifest(dest):
    files=[Path(__file__),Path(__file__).with_name('response.py')]
    for listfile in ['GPU_INPUTS.sha256','program.sha256']:
        for row in Path(listfile).read_text().splitlines():
            h,f=row.split(None,1)
            with open(f,'rb') as obj:
                assert hashlib.file_digest(obj,'sha256').hexdigest()==h,f
        files.append(Path(listfile))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    meta=dict(hashes=hashes,argv=sys.argv[2:],cupy=cp.__version__,numpy=np.__version__)
    rec=json.dumps(meta,sort_keys=True,indent=2)
    f=dest/'config.json'
    if f.exists():
        if f.read_text()!=rec: raise RuntimeError('incompatible scan, use a fresh directory')
    else:
        assert not list(dest.glob('*.npz'))
        f.write_text(rec)
    return hashlib.sha256(rec.encode()).hexdigest()


def main():
    dest = Path(sys.argv[1])
    from physics.response_studies import subdivide_prem
    cap=20.
    dest.mkdir(parents=True, exist_ok=True)
    lateral = sys.argv[2:] == ['--lateral']
    if sys.argv[2:] not in ([], ['--check'], ['--lateral']):
        raise ValueError('Usage: scan.py DEST [--check | --lateral]')
    token=manifest(dest)
    naz,bins,origin=16,48,0.
    az=12*naz
    E_EDGE = vc8.E_EDGE
    MT = vc8.MT; NA_PER_G = vc8.NA_PER_G; SEC_PER_YR = vc8.SEC_PER_YR; dOMEGA = vc8.dOMEGA
    COL_AB = vc8.COL_AB

    prem16 = np.load(ROOT / "outputs/prem_paths_split_16.npz")
    prem16 = subdivide_prem(prem16,cap)
    CZ_SUB = prem16["CZ_SUB"]
    CZ_W16 = prem16["CZ_W"].reshape(10, 16)
    L_all = prem16["L"].reshape(10, 16, -1)
    rho_all = prem16["rho"].reshape(10, 16, -1)
    zoa_all = prem16["zoa"].reshape(10, 16, -1)
    s_mid_all = prem16["s_mid"].reshape(10, 16, -1)
    nseg_all = prem16["nseg"].reshape(10, 16)

    tmpl = em3d.build_and_cache(force=False)
    assert float(np.max(np.abs(tmpl["semucb_templates"]))) < 0.05

    gpu_grids=[]
    models = [('semucb',2)] if lateral else [('semucb',5),('s40rts',2)]
    for label,k in models:
        g=geo.ExactGPUGrid(tmpl[label+'_depth'],tmpl[label+'_lat'],tmpl[label+'_lon'],tmpl[label+'_templates'][:k])
        gpu_grids.append(g)
    depth=tmpl['semucb_depth']
    shallow=depth[np.flatnonzero(np.any(tmpl['semucb_templates'][:(2 if lateral else 5)],axis=(0,2,3)))[0]-1]
    if lateral:
        from lateral import province_means
        means=province_means(tmpl)
        print('mean percent at 2800 km',100*means[:,np.argmin(abs(depth-2800))],flush=True)
    e_npz = np.load(ROOT / "input_data/etopo1_1deg.npz")
    lat_g, lon_g, elev = e_npz["lat_grid"], e_npz["lon_grid"], e_npz["elevation_m"]
    assert np.array_equal(lat_g, np.arange(-90, 91)) and np.array_equal(lon_g, np.arange(-180, 180))

    n_sub = 6
    sub_E = np.zeros((n_sub, 30)); sub_dE = np.zeros((n_sub, 30))
    for i in range(30):
        se = np.geomspace(E_EDGE[i], E_EDGE[i + 1], n_sub + 1)
        sub_E[:, i] = np.sqrt(se[:-1] * se[1:])
        sub_dE[:, i] = se[1:] - se[:-1]
    E_flat = sub_E.T.reshape(-1)
    dE_flat = sub_dE.T.reshape(-1)

    flux_mid = vc8.interp_flux_180(scan.load_flux("KM3NeT-ORCA"), E_flat)
    M = vc8.migE_exact(0.12, E_flat, 1.0)
    assert float(M[:, :18].max()) < 1e-13, f"Unexpected non-zero weight in first 3 bins: {M[:, :18].max()}"
    e_start = 18
    n_e = 180 - e_start  # 162 = 27 * 6
    E_act = E_flat[e_start:]
    M_act = M[:, e_start:]

    W = np.zeros((10, 180, 2, 2))
    for col, a, n in COL_AB:
        W[:, :, n, a] = MT * 0.8 * NA_PER_G * SEC_PER_YR * dOMEGA * dE_flat * flux_mid[:, :, col] * vc8.xcc_linear(E_flat, bool(n))
    W_act = W[:, e_start:]  # (10, 162, 2, 2)
    MW_np = np.einsum("qe,zena->zenaq", M_act, W_act)  # (10, 162, 2, 2, 30)
    MW_cp = cp.asarray(MW_np, dtype=cp.float64)

    # Build exact (U0, D1, D2, F, B, P0) tables for n_e=162 active energies
    th12 = math.asin(math.sqrt(0.304))
    th13 = math.asin(math.sqrt(0.0219))
    th23 = math.asin(math.sqrt(0.514))
    U_nu = rega.gfe.build_pmns(th12, th13, th23, 0.0)
    dm = np.diag([0.0, 7.53e-5, 2.52e-3])
    Hms_nu = U_nu @ dm @ U_nu.conj().T
    E_cp = cp.asarray(E_act, dtype=cp.float64)
    Hvac_c = cp.empty((2, n_e, 3, 3), dtype=cp.complex128)
    Hvac_c[0] = (geo.K_VAC_EXACT / E_cp)[:, None, None] * cp.asarray(Hms_nu)[None, :, :]
    Hvac_c[1] = (geo.K_VAC_EXACT / E_cp)[:, None, None] * cp.asarray(np.conj(Hms_nu))[None, :, :]
    e00 = cp.zeros((3, 3), dtype=cp.complex128); e00[0, 0] = 1.0
    eye3 = cp.eye(3, dtype=cp.complex128)

    delta = 0.005
    gpu_tabs = {}

    nodes = np.zeros((10,16,2,n_e,2,2))
    t_b0 = time.time()
    for iz in range(10):
        for ic in range(16):
            ks = int(nseg_all[iz, ic])
            Lk = cp.asarray(L_all[iz, ic, :ks], dtype=cp.float64)
            smk = cp.asarray(s_mid_all[iz, ic, :ks], dtype=cp.float64)
            Vek = cp.asarray(geo.K_MAT_EXACT * rho_all[iz, ic, :ks] * zoa_all[iz, ic, :ks], dtype=cp.float64)
            U0_c = cp.empty((2, ks, n_e, 3, 3), dtype=cp.complex128)
            D1_c = cp.empty((2, ks, n_e, 3, 3), dtype=cp.complex128)
            D2_c = cp.empty((2, ks, n_e, 3, 3), dtype=cp.complex128)
            F_c = cp.empty((2, ks, n_e, 3, 3), dtype=cp.complex128)
            B_c = cp.empty((2, ks, n_e, 3, 3), dtype=cp.complex128)
            P0_ic = np.zeros((2, n_e, 4), dtype=cp.float64)
            for nb, sgn in [(0, +1.0), (1, -1.0)]:
                H0 = Hvac_c[nb][None, :, :, :] + (sgn * Vek)[:, None, None, None] * e00[None, None, :, :]
                dH = (delta * sgn * Vek)[:, None, None, None] * e00[None, None, :, :]
                H_all = cp.stack([H0, H0 + dH], axis=0)  # (2, ks, n_e, 3, 3)
                ev_all, ec_all = cp.linalg.eigh(H_all)
                U_all = cp.einsum("skeij,skej,skemj->skeim", ec_all, cp.exp(-1j * ev_all * Lk[None, :, None, None]), cp.conj(ec_all))
                U0, Up = U_all[0], U_all[1]

                # Exact analytical Frechet derivative D1 = dU/d(df)|_0 (zero truncation error!)
                ev0, ec0 = ev_all[0], ec_all[0]
                v0 = ec0[:, :, 0, :]
                E_eig = cp.conj(v0)[:, :, :, None] * v0[:, :, None, :]
                dl = 0.5 * (ev0[:, :, :, None] - ev0[:, :, None, :]) * Lk[:, None, None, None]
                sl = 0.5 * (ev0[:, :, :, None] + ev0[:, :, None, :]) * Lk[:, None, None, None]
                dU_eig = (-1j * sgn * Vek * Lk)[:, None, None, None] * E_eig * (cp.exp(-1j * sl) * cp.sinc(dl / math.pi))
                D1 = cp.matmul(cp.matmul(ec0, dU_eig), cp.conj(ec0).transpose(0, 1, 3, 2))
                D2 = (Up - U0 - delta * D1) * (1.0 / (delta * delta))

                U0_c[nb] = U0
                D1_c[nb] = D1
                D2_c[nb] = D2

                cur = cp.broadcast_to(eye3, (n_e, 3, 3)).copy()
                for k in range(ks):
                    F_c[nb, k] = cur
                    cur = cp.matmul(U0[k], cur)
                S0 = cur
                cur = cp.broadcast_to(eye3, (n_e, 3, 3)).copy()
                for k in range(ks - 1, -1, -1):
                    B_c[nb, k] = cur
                    cur = cp.matmul(cur, U0[k])
                p0_tmp = cp.asnumpy(cp.abs(S0[:, :2, :2]) ** 2).transpose(0, 2, 1)  # (n_e, alpha, beta)
                P0_ic[nb] = p0_tmp.reshape(n_e, 4)


            nodes[iz,ic] = P0_ic.reshape(2,n_e,2,2)
            # Only trim zero-perturbation tails. Prefix and suffix still include all layers.
            sm = s_mid_all[iz, ic, :ks]
            dep = 6371. - np.sqrt(6368.**2 + sm**2 - 2.*6368.*sm*CZ_SUB[iz,ic])
            active = np.flatnonzero(dep >= shallow - 1.e-5)
            if not len(active):
                continue
            sl = slice(active[0],active[-1]+1)
            smk = cp.ascontiguousarray(smk[sl])
            ks = len(smk)
            def pack64(arr):
                r = cp.ascontiguousarray(arr[:,sl].real.reshape(2, ks, n_e, 9).transpose(0, 1, 3, 2))
                i = cp.ascontiguousarray(arr[:,sl].imag.reshape(2, ks, n_e, 9).transpose(0, 1, 3, 2))
                return r, i
            def pack32(arr):
                r = cp.ascontiguousarray(arr[:,sl].real.reshape(2, ks, n_e, 9).transpose(0, 1, 3, 2).astype(cp.float32))
                i = cp.ascontiguousarray(arr[:,sl].imag.reshape(2, ks, n_e, 9).transpose(0, 1, 3, 2).astype(cp.float32))
                return r, i

            u0r, u0i = pack64(U0_c); d1r, d1i = pack64(D1_c); d2r, d2i = pack32(D2_c)
            fr, fi = pack64(F_c); br, bi = pack64(B_c)
            p0g = cp.ascontiguousarray(cp.asarray(P0_ic, dtype=cp.float64).transpose(0, 2, 1))
            gpu_tabs[(iz, ic)] = dict(ks=ks, sm=smk, depths=dep[sl], U0_r=u0r, U0_i=u0i, D1_r=d1r, D1_i=d1i, D2_r=d2r, D2_i=d2i, F_r=fr, F_i=fi, B_r=br, B_i=bi, P0_sub=p0g)
            del U0_c, D1_c, D2_c, F_c, B_c
        cp.get_default_memory_pool().free_all_blocks()
    cp.cuda.Stream.null.synchronize()
    print(f"[Tier 1B tables n_e={n_e}] Built in {time.time() - t_b0:.2f}s", flush=True)

    R=response(CZ_SUB,naz,bins,origin)
    dense=expand(R).reshape(10,16,az,-1)
    width=int((dense>0).sum(-1).max())
    inds=np.full((*dense.shape[:-1],width),-1,dtype=np.int32)
    row,col=np.nonzero(dense.reshape(-1,10*bins))
    loc=np.arange(len(row))-np.repeat(np.flatnonzero(np.diff(row,prepend=-1)),np.bincount(row))
    inds.reshape(-1,width)[row,loc]=col
    resp=cp.asarray(np.take_along_axis(dense,inds,axis=-1))
    ids_gpu=cp.asarray(inds)
    np.save(dest/'response.npy',R)
    zprob=R.sum(-1).mean(2)
    base=np.einsum('ijr,ij,iena,ijneab,qe->rqb',zprob,CZ_W16,W_act,nodes,M_act,optimize=True)
    base=np.broadcast_to(base[:,None],(10,bins,30,2)).flatten()*(12./bins)
    invsd=cp.asarray(np.divide(1.,np.sqrt(base),out=np.zeros_like(base),where=base>1.e-30))
    ph_rad_cp=cp.asarray((np.arange(az)+.5)*2*np.pi/az).reshape(12,naz)
    sin_ph_cp,cos_ph_cp=cp.sin(ph_rad_cp),cp.cos(ph_rad_cp)
    def block_gpu(la, lo, grids):
        B = len(la)
        lat_r = cp.radians(cp.asarray(la, dtype=cp.float64))
        lon_r = cp.radians(cp.asarray(lo, dtype=cp.float64))
        cl, sl, co, so = cp.cos(lat_r), cp.sin(lat_r), cp.cos(lon_r), cp.sin(lon_r)
        up = cp.stack([cl * co, cl * so, sl], axis=-1)
        east = cp.stack([-so, co, cp.zeros_like(so)], axis=-1)
        north = cp.stack([-sl * co, -sl * so, cl], axis=-1)
        P_det = cp.ascontiguousarray(6368.0 * up)
        n_rays = B * az
        blk = 256
        out = []
        for grid in grids:
            K = grid.K

            D=cp.zeros((B,K,10*bins,60),dtype=cp.float64)
            for idx,(iz,ic) in enumerate(gpu_tabs):
                tab = gpu_tabs[(iz, ic)]
                ks = tab["ks"]
                cosT = float(CZ_SUB[iz, ic])
                sinT = math.sqrt(max(0.0, 1.0 - cosT * cosT))
                w_dir = float(CZ_W16[iz, ic]) / naz
                if lateral:
                    depths = tab['depths']
                    radial = cp.asarray(np.stack([np.interp(depths,depth,u,left=0,right=0)
                                                  for u in means]),dtype=cp.float32)
                dv = cp.ascontiguousarray(
                    sinT * (cos_ph_cp[None, :, :, None] * north[:, None, None, :] + sin_ph_cp[None, :, :, None] * east[:, None, None, :])
                    - cosT * up[:, None, None, :]
                )
                df_buf = cp.empty((n_rays * K, ks), dtype=cp.float32)
                geo._KERNEL_LOOKUP(
                    ((n_rays * ks + blk - 1) // blk,), (blk,),
                    (n_rays, ks, K, grid.nz, grid.nlat, grid.nlon, grid.uniform_depth,
                     grid.d_min, grid.d_max, grid.dd, grid.depth, grid.lat0, grid.dlat,
                     grid.lon0, grid.dlon, grid.T_flat, P_det, dv, tab["sm"], df_buf)
                )
                if lateral:
                    # A radial-only ray has the same evolution at every site for this
                    # zenith node. Propagate it once per province, then restore every
                    # original direction before applying its own migration probabilities.
                    present=cp.any(df_buf != 0., axis=1)
                    local=cp.flatnonzero(present)
                    df_buf=cp.concatenate((-radial,df_buf[local]-radial[local%K]))
                    back=cp.arange(n_rays*K,dtype=cp.int32)%K
                    back[local]=K+cp.arange(len(local),dtype=cp.int32)
                nz_mask = cp.abs(df_buf) >= 1e-6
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
                # Reuse the propagation kernel's 12-slot stride with one unique slot per active ray.
                seq=cp.arange(n_act,dtype=cp.int32)
                ray_site,ray_ip=seq//12,seq%12
                ray_tmpl=cp.zeros_like(seq)
                dP_iz=cp.zeros((n_act,n_e,2,2,2),dtype=cp.float64)
                _KERNEL_PROP_1B(
                    ((n_act * 2 * n_e + blk - 1) // blk,), (blk,),
                    (n_act, ks, n_e, ray_site, ray_tmpl, ray_ip, k_start, k_end, act_df,
                     tab["U0_r"], tab["U0_i"], tab["D1_r"], tab["D1_i"], tab["D2_r"], tab["D2_i"],
                     tab["F_r"], tab["F_i"], tab["B_r"], tab["B_i"], tab["P0_sub"], w_dir, 1, dP_iz)
                )
                e=cp.tensordot(dP_iz,MW_cp[iz],axes=([1,2,3],[0,1,2]))
                e=cp.ascontiguousarray(e.transpose(0,2,1))
                if lateral:
                    unique=cp.zeros((len(df_buf),60),dtype=cp.float64)
                    unique[active_idx]=e.reshape(n_act,60)
                    e=unique[back]
                    n_act=n_rays*K
                    active_idx=cp.arange(n_act,dtype=cp.int64)
                scatter(((n_act*60+255)//256,),(256,),(active_idx,e,resp[iz,ic],ids_gpu[iz,ic],D,np.int32(n_act),np.int32(K),np.int32(az),np.int32(10*bins),np.int32(width)))
            out.append(D.reshape(B,K,-1))
        return cp.concatenate(out,axis=1)

    if lateral:
        from lateral import save_scan
        save_scan(dest, token, means, base.reshape(10,12,4,60).sum(2).ravel(),
                  lambda xy: block_gpu(*xy.T,gpu_grids).reshape(len(xy),2,10,12,4,60)
                             .sum(axis=4).reshape(len(xy),2,-1).get())
        return

    shape=tmpl['semucb_templates'].shape[1:]
    layer=np.broadcast_to(.005*(depth>=2224.)[:,None,None],shape).copy().astype(np.float32)
    shell=geo.ExactGPUGrid(depth,tmpl['semucb_lat'],tmpl['semucb_lon'],layer[None])
    shell48=block_gpu([10.],[53.],[shell])
    shell12=shell48.reshape(10,12,4,60).sum(axis=2).flatten().get()
    def compute(coords):
        values=block_gpu(*coords.T,gpu_grids)
        x=values.reshape(len(coords),7,10,bins,60)
        out={}
        for b in (48,24,12):
            width=bins//b
            for shift in range(width):
                y=cp.roll(x[:,:5],-shift,axis=3).reshape(len(x),5,10,b,width,60).sum(axis=4)
                z=y*(invsd.reshape(10,bins,60)[:,:1]/np.sqrt(width))
                z=z.reshape(len(x),5,-1)
                out[f'b{b}_{shift}']=cp.asnumpy(z@z.transpose(0,2,1))
        out['rates']=x.reshape(len(x),7,10,12,4,60).sum(axis=4).reshape(len(x),7,-1).get()
        return out
    control=np.load(Path(__file__).parent/'frozen/control.npz')
    test=compute(control['coords'])
    direct=np.load(dest.parent/'step20.npz')
    np.testing.assert_array_equal(direct['coords'],control['coords'])
    d=np.sqrt(direct['F'].diagonal(axis1=1,axis2=2))
    err=np.max(abs(test['b12_0']-direct['F'])/d[:,None,:]/d[:,:,None])
    print('aligned control maximum scaled difference',err,flush=True)
    assert err<3.e-9
    base12=base.reshape(10,12,4,60).sum(axis=2).flatten()
    np.testing.assert_allclose(base12,control['base'],rtol=1.e-10,atol=2.e-11)
    np.testing.assert_allclose(base12,direct['base'],rtol=1.e-10,atol=2.e-11)
    for key in ('rates','shell'):
        generated=test['rates'] if key=='rates' else shell12
        np.testing.assert_allclose(generated,control[key],rtol=2.e-7,atol=1.e-11)
    np.testing.assert_allclose(test['rates'][:,:5],direct['rates'],rtol=2.e-6,atol=3.e-11)
    np.savez(dest/'control.npz',base=base12,coords=control['coords'],shell=shell12,
             bin_order='zenith,azimuth,energy,sample',**test)
    sys.path.insert(0,str(ROOT/'scripts/physics'))
    from network_bounds import pair
    print('control',pair(*test['b48_0'][:2]),flush=True)
    if sys.argv[2:]:
        return
    ids=np.flatnonzero((elev>=-4500)&(elev<=-2500))
    assert len(ids)==19105
    for start in range(0,len(ids),80):
        file=dest/f'batch_{start:05}.npz'
        ii=ids[start:start+80]
        coords=np.stack(np.unravel_index(ii,elev.shape),axis=1)-[90,180]
        if file.exists():
            with np.load(file) as z:
                assert z['token']==token and np.array_equal(z['coords'],coords)
                assert np.isfinite(z['b48_0']).all()
            continue
        f=compute(coords)
        tmp=file.with_suffix('.part.npz')
        np.savez(tmp,coords=coords,token=token,**f)
        tmp.replace(file)
        print('ocean',start+len(ii),round(time.time()-t_b0,1),flush=True)
    print('COMPLETE')
if __name__=='__main__':main()
