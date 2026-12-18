"""Accelerated global scan with quadratic layer evolution and 162 active energies.

The quadratic matches the PREM propagator and its first derivative at zero
perturbation and the propagator at a fractional density shift of +0.005.
Use scan180.py for direct layer propagation over all 180 sub-energies.
"""
from __future__ import annotations
import ctypes, math, queue, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cupy as cp

import response as scan
import facilities as vc8

ROOT = Path(__file__).resolve().parents[1]

em3d = scan.em3d; geo = scan.geo; rega = scan.rega

CUDA_1B = r'''
extern "C" {

__device__ __forceinline__ void matmul_3x3_3x2_s(
    const double* __restrict__ Ar, const double* __restrict__ Ai,
    long long base, int n_e, int ie,
    const double Mr[6], const double Mi[6],
    double Tr[6], double Ti[6])
{
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        double a0r = Ar[base + (long long)(3*i+0)*n_e + ie], a0i = Ai[base + (long long)(3*i+0)*n_e + ie];
        double a1r = Ar[base + (long long)(3*i+1)*n_e + ie], a1i = Ai[base + (long long)(3*i+1)*n_e + ie];
        double a2r = Ar[base + (long long)(3*i+2)*n_e + ie], a2i = Ai[base + (long long)(3*i+2)*n_e + ie];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            double m0r = Mr[0*2+c], m0i = Mi[0*2+c];
            double m1r = Mr[1*2+c], m1i = Mi[1*2+c];
            double m2r = Mr[2*2+c], m2i = Mi[2*2+c];
            Tr[i*2+c] = (a0r*m0r - a0i*m0i) + (a1r*m1r - a1i*m1i) + (a2r*m2r - a2i*m2i);
            Ti[i*2+c] = (a0r*m0i + a0i*m0r) + (a1r*m1i + a1i*m1r) + (a2r*m2i + a2i*m2r);
        }
    }
}

__device__ __forceinline__ void matmul_3x3_dag_3x2_s(
    const double* __restrict__ Ar, const double* __restrict__ Ai,
    long long base, int n_e, int ie,
    const double Mr[6], const double Mi[6],
    double Tr[6], double Ti[6])
{
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        double a0r = Ar[base + (long long)(0*3+i)*n_e + ie], a0i = Ai[base + (long long)(0*3+i)*n_e + ie];
        double a1r = Ar[base + (long long)(1*3+i)*n_e + ie], a1i = Ai[base + (long long)(1*3+i)*n_e + ie];
        double a2r = Ar[base + (long long)(2*3+i)*n_e + ie], a2i = Ai[base + (long long)(2*3+i)*n_e + ie];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            double m0r = Mr[0*2+c], m0i = Mi[0*2+c];
            double m1r = Mr[1*2+c], m1i = Mi[1*2+c];
            double m2r = Mr[2*2+c], m2i = Mi[2*2+c];
            Tr[i*2+c] = (a0r*m0r + a0i*m0i) + (a1r*m1r + a1i*m1i) + (a2r*m2r + a2i*m2i);
            Ti[i*2+c] = (a0r*m0i - a0i*m0r) + (a1r*m1i - a1i*m1r) + (a2r*m2i - a2i*m2r);
        }
    }
}

__global__ void exact_prop_1b_gpu(
    int n_active,
    int ks,
    int n_e,
    const int* __restrict__ ray_site,
    const int* __restrict__ ray_tmpl,
    const int* __restrict__ ray_ip,
    const int* __restrict__ ray_kstart,
    const int* __restrict__ ray_kend,
    const float* __restrict__ ray_df,
    const double* __restrict__ U0_r,
    const double* __restrict__ U0_i,
    const double* __restrict__ D1_r,
    const double* __restrict__ D1_i,
    const float*  __restrict__ D2_r,
    const float*  __restrict__ D2_i,
    const double* __restrict__ F_r,
    const double* __restrict__ F_i,
    const double* __restrict__ B_r,
    const double* __restrict__ B_i,
    const double* __restrict__ P0_sub,
    double w_dir,
    int K_tmpl,
    double* __restrict__ dP_out
) {
    long long stride_th = (long long)(2 * n_e);
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_active * stride_th;
    if (tid >= total) return;

    int a_idx = (int)(tid / stride_th);
    int rem = (int)(tid - (long long)a_idx * stride_th);
    int nb = rem / n_e;
    int ie = rem - nb * n_e;

    int k0 = ray_kstart[a_idx];
    int k1 = ray_kend[a_idx];
    const float* df_row = ray_df + (long long)a_idx * ks;
    long long mat_stride = (long long)9 * n_e;
    long long nb_off = (long long)nb * ks * mat_stride;

    long long f0_base = nb_off + (long long)k0 * mat_stride;
    double Mr[6], Mi[6], Tr[6], Ti[6];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            Mr[r*2 + c] = F_r[f0_base + (long long)(3*r + c)*n_e + ie];
            Mi[r*2 + c] = F_i[f0_base + (long long)(3*r + c)*n_e + ie];
        }
    }

    int k = k0;
    while (k <= k1) {
        double df = (double)df_row[k];
        if (fabs(df) < 1e-10) {
            int g1 = k + 1;
            while (g1 <= k1 && fabs((double)df_row[g1]) < 1e-10) ++g1;
            if (g1 - k >= 3) {
                long long fk_base = nb_off + (long long)k * mat_stride;
                long long fg_base = nb_off + (long long)g1 * mat_stride;
                matmul_3x3_dag_3x2_s(F_r, F_i, fk_base, n_e, ie, Mr, Mi, Tr, Ti);
                matmul_3x3_3x2_s(F_r, F_i, fg_base, n_e, ie, Tr, Ti, Mr, Mi);
                k = g1;
                continue;
            } else {
                for (; k < g1; ++k) {
                    long long uk_base = nb_off + (long long)k * mat_stride;
                    matmul_3x3_3x2_s(U0_r, U0_i, uk_base, n_e, ie, Mr, Mi, Tr, Ti);
                    #pragma unroll
                    for (int i = 0; i < 6; ++i) { Mr[i] = Tr[i]; Mi[i] = Ti[i]; }
                }
                continue;
            }
        }
        long long uk_base = nb_off + (long long)k * mat_stride;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            long long o0 = uk_base + (long long)(3*i+0)*n_e + ie;
            long long o1 = uk_base + (long long)(3*i+1)*n_e + ie;
            long long o2 = uk_base + (long long)(3*i+2)*n_e + ie;
            double a0r = U0_r[o0] + df * (D1_r[o0] + df * (double)D2_r[o0]);
            double a0i = U0_i[o0] + df * (D1_i[o0] + df * (double)D2_i[o0]);
            double a1r = U0_r[o1] + df * (D1_r[o1] + df * (double)D2_r[o1]);
            double a1i = U0_i[o1] + df * (D1_i[o1] + df * (double)D2_i[o1]);
            double a2r = U0_r[o2] + df * (D1_r[o2] + df * (double)D2_r[o2]);
            double a2i = U0_i[o2] + df * (D1_i[o2] + df * (double)D2_i[o2]);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                double m0r = Mr[0*2+c], m0i = Mi[0*2+c];
                double m1r = Mr[1*2+c], m1i = Mi[1*2+c];
                double m2r = Mr[2*2+c], m2i = Mi[2*2+c];
                Tr[i*2+c] = (a0r*m0r - a0i*m0i) + (a1r*m1r - a1i*m1i) + (a2r*m2r - a2i*m2i);
                Ti[i*2+c] = (a0r*m0i + a0i*m0r) + (a1r*m1i + a1i*m1r) + (a2r*m2i + a2i*m2r);
            }
        }
        #pragma unroll
        for (int i = 0; i < 6; ++i) { Mr[i] = Tr[i]; Mi[i] = Ti[i]; }
        ++k;
    }

    long long b_base = nb_off + (long long)k1 * mat_stride;
    int b_site = ray_site[a_idx];
    int k_t = ray_tmpl[a_idx];
    int ip = ray_ip[a_idx];
    long long out_base = (((((long long)b_site * K_tmpl + k_t) * 12 + ip) * n_e + ie) * 2 + nb) * 4;
    long long p0_base = (long long)nb * 4 * n_e;

    #pragma unroll
    for (int beta = 0; beta < 2; ++beta) {
        double b0r = B_r[b_base + (long long)(3*beta+0)*n_e + ie], b0i = B_i[b_base + (long long)(3*beta+0)*n_e + ie];
        double b1r = B_r[b_base + (long long)(3*beta+1)*n_e + ie], b1i = B_i[b_base + (long long)(3*beta+1)*n_e + ie];
        double b2r = B_r[b_base + (long long)(3*beta+2)*n_e + ie], b2i = B_i[b_base + (long long)(3*beta+2)*n_e + ie];
        #pragma unroll
        for (int alpha = 0; alpha < 2; ++alpha) {
            double sr = (b0r*Mr[0*2+alpha] - b0i*Mi[0*2+alpha])
                      + (b1r*Mr[1*2+alpha] - b1i*Mi[1*2+alpha])
                      + (b2r*Mr[2*2+alpha] - b2i*Mi[2*2+alpha]);
            double si = (b0r*Mi[0*2+alpha] + b0i*Mr[0*2+alpha])
                      + (b1r*Mi[1*2+alpha] + b1i*Mr[1*2+alpha])
                      + (b2r*Mi[2*2+alpha] + b2i*Mr[2*2+alpha]);
            double prob = sr*sr + si*si;
            double p0v = P0_sub[p0_base + (long long)(2*alpha + beta)*n_e + ie];
            atomicAdd(&dP_out[out_base + 2*alpha + beta], w_dir * (prob - p0v));
        }
    }
}

}
'''

_MOD_1B = cp.RawModule(code=CUDA_1B)
_KERNEL_PROP_1B = _MOD_1B.get_function("exact_prop_1b_gpu")

def load_cpu_1b():
    lib = ctypes.CDLL(str(ROOT / "src/libexact_prop_1b_cpu.so"))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_fp = ctypes.POINTER(ctypes.c_float)
    lib.eval_node_1b_cpu.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_fp, c_fp,
        c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, c_dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_fp, c_dp,
    ]
    lib.eval_node_1b_cpu.restype = None
    return lib


def main():
    t0 = time.time()
    bench_only = ("--bench" in sys.argv)
    E_EDGE = vc8.E_EDGE
    MT = vc8.MT; NA_PER_G = vc8.NA_PER_G; SEC_PER_YR = vc8.SEC_PER_YR; dOMEGA = vc8.dOMEGA
    COL_AB = vc8.COL_AB

    prem16 = np.load(ROOT / "data/prem_paths_split_16.npz")
    CZ_SUB = prem16["CZ_SUB"]
    CZ_W16 = prem16["CZ_W"].reshape(10, 16)
    L_all = prem16["L"].reshape(10, 16, -1)
    rho_all = prem16["rho"].reshape(10, 16, -1)
    zoa_all = prem16["zoa"].reshape(10, 16, -1)
    s_mid_all = prem16["s_mid"].reshape(10, 16, -1)
    nseg_all = prem16["nseg"].reshape(10, 16)

    tmpl = em3d.build_and_cache(force=False)
    assert float(np.max(np.abs(tmpl["semucb_templates"]))) < 0.05
    assert float(np.max(np.abs(tmpl["s40rts_templates"][:2]))) < 0.05
    gpu_grids = [
        geo.ExactGPUGrid(tmpl["semucb_depth"], tmpl["semucb_lat"], tmpl["semucb_lon"], tmpl["semucb_templates"]),
        geo.ExactGPUGrid(tmpl["s40rts_depth"], tmpl["s40rts_lat"], tmpl["s40rts_lon"], tmpl["s40rts_templates"][:2]),
    ]
    cpu_grids = [
        rega.ExactCPUGrid(tmpl[m + "_depth"], tmpl[m + "_lat"], tmpl[m + "_lon"], tmpl[m + "_templates"][:k])
        for m, k in [("semucb", 6), ("s40rts", 2)]
    ]

    e_npz = np.load(ROOT / "data/etopo1_1deg.npz")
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
    Z = vc8.migZ_uniform(5.0)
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
    Z_cp = cp.asarray(Z, dtype=cp.float64)

    # Tabulate the layer expansion and unperturbed products for 162 energies.
    th12 = math.asin(math.sqrt(0.304))
    th13 = math.asin(math.sqrt(0.0219))
    th23 = math.asin(math.sqrt(0.514))
    U_nu = rega.build_pmns(th12, th13, th23, 0.0)
    dm = np.diag([0.0, 7.53e-5, 2.52e-3])
    Hms_nu = U_nu @ dm @ U_nu.conj().T
    E_cp = cp.asarray(E_act, dtype=cp.float64)
    Hvac_c = cp.empty((2, n_e, 3, 3), dtype=cp.complex128)
    Hvac_c[0] = (geo.K_VAC_EXACT / E_cp)[:, None, None] * cp.asarray(Hms_nu)[None, :, :]
    Hvac_c[1] = (geo.K_VAC_EXACT / E_cp)[:, None, None] * cp.asarray(np.conj(Hms_nu))[None, :, :]
    e00 = cp.zeros((3, 3), dtype=cp.complex128); e00[0, 0] = 1.0
    eye3 = cp.eye(3, dtype=cp.complex128)

    delta = 0.005
    P0_act = np.zeros((2, 10, n_e, 2, 2), dtype=cp.float64)
    gpu_tabs = {}
    cpu_tabs = {}
    t_b0 = time.time()
    for iz in range(10):
        w_norm = CZ_W16[iz] / CZ_W16[iz].sum()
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

                # Analytical Fréchet derivative of the layer exponential at df = 0.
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
                P0_act[nb, iz] += w_norm[ic] * p0_tmp
                P0_ic[nb] = p0_tmp.reshape(n_e, 4)

            def pack64(arr):
                r = cp.ascontiguousarray(arr.real.reshape(2, ks, n_e, 9).transpose(0, 1, 3, 2))
                i = cp.ascontiguousarray(arr.imag.reshape(2, ks, n_e, 9).transpose(0, 1, 3, 2))
                return r, i
            def pack32(arr):
                r = cp.ascontiguousarray(arr.real.reshape(2, ks, n_e, 9).transpose(0, 1, 3, 2).astype(cp.float32))
                i = cp.ascontiguousarray(arr.imag.reshape(2, ks, n_e, 9).transpose(0, 1, 3, 2).astype(cp.float32))
                return r, i

            u0r, u0i = pack64(U0_c); d1r, d1i = pack64(D1_c); d2r, d2i = pack32(D2_c)
            fr, fi = pack64(F_c); br, bi = pack64(B_c)
            p0g = cp.ascontiguousarray(cp.asarray(P0_ic, dtype=cp.float64).transpose(0, 2, 1))
            gpu_tabs[(iz, ic)] = dict(ks=ks, sm=smk, U0_r=u0r, U0_i=u0i, D1_r=d1r, D1_i=d1i, D2_r=d2r, D2_i=d2i, F_r=fr, F_i=fi, B_r=br, B_i=bi, P0_sub=p0g)
            cpu_tabs[(iz, ic)] = dict(
                ks=ks, sm=np.ascontiguousarray(s_mid_all[iz, ic, :ks], dtype=np.float64),
                U0_r=cp.asnumpy(u0r), U0_i=cp.asnumpy(u0i),
                D1_r=cp.asnumpy(d1r), D1_i=cp.asnumpy(d1i),
                D2_r=cp.asnumpy(d2r), D2_i=cp.asnumpy(d2i),
                F_r=cp.asnumpy(fr), F_i=cp.asnumpy(fi),
                B_r=cp.asnumpy(br), B_i=cp.asnumpy(bi),
                P0_sub=cp.asnumpy(p0g),
            )
            del U0_c, D1_c, D2_c, F_c, B_c
        cp.get_default_memory_pool().free_all_blocks()
    cp.cuda.Stream.null.synchronize()
    print(f"[Tier 1B tables n_e={n_e}] Built in {time.time() - t_b0:.2f}s", flush=True)

    N = np.einsum("rz,zena,nzeab,qe->brq", Z, W_act, P0_act, M_act, optimize=True)
    inv = np.divide(1.0, N, out=np.zeros_like(N), where=N > 1e-30)
    inv_cp = cp.asarray(inv, dtype=cp.float64)

    offsets = ((np.arange(16) + 0.5) / 16.0 - 0.5) * 30.0
    PH_SUB = rega.PH_AN[:, None] + offsets[None, :]
    ph_rad_cp = cp.radians(cp.asarray(PH_SUB, dtype=cp.float64))
    sin_ph_cp, cos_ph_cp = cp.sin(ph_rad_cp), cp.cos(ph_rad_cp)
    sin_ph_np = np.ascontiguousarray(np.sin(np.radians(PH_SUB.reshape(-1))), dtype=np.float64)
    cos_ph_np = np.ascontiguousarray(np.cos(np.radians(PH_SUB.reshape(-1))), dtype=np.float64)
    lib_cpu = load_cpu_1b()
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_fp = ctypes.POINTER(ctypes.c_float)

    def block_gpu(la, lo):
        B = len(la)
        lat_r = cp.radians(cp.asarray(la, dtype=cp.float64))
        lon_r = cp.radians(cp.asarray(lo, dtype=cp.float64))
        cl, sl, co, so = cp.cos(lat_r), cp.sin(lat_r), cp.cos(lon_r), cp.sin(lon_r)
        up = cp.stack([cl * co, cl * so, sl], axis=-1)
        east = cp.stack([-so, co, cp.zeros_like(so)], axis=-1)
        north = cp.stack([-sl * co, -sl * so, cl], axis=-1)
        P_det = cp.ascontiguousarray(6368.0 * up)
        n_rays = B * 192
        blk = 256
        out = []
        for grid in gpu_grids:
            K = grid.K
            R_eff = cp.zeros((B, K, 10, 12, 30, 2), dtype=cp.float64)
            dP_iz = cp.zeros((B, K, 12, n_e, 2, 4), dtype=cp.float64)
            for iz in range(10):
                dP_iz.fill(0.0)
                for ic in range(16):
                    tab = gpu_tabs[(iz, ic)]
                    ks = tab["ks"]
                    cosT = float(CZ_SUB[iz, ic])
                    sinT = math.sqrt(max(0.0, 1.0 - cosT * cosT))
                    w_dir = float(CZ_W16[iz, ic]) / 16.0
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
                    ray_site = (ray_id // 192).astype(cp.int32)
                    ray_ip = ((ray_id % 192) // 16).astype(cp.int32)
                    _KERNEL_PROP_1B(
                        ((n_act * 2 * n_e + blk - 1) // blk,), (blk,),
                        (n_act, ks, n_e, ray_site, ray_tmpl, ray_ip, k_start, k_end, act_df,
                         tab["U0_r"], tab["U0_i"], tab["D1_r"], tab["D1_i"], tab["D2_r"], tab["D2_i"],
                         tab["F_r"], tab["F_i"], tab["B_r"], tab["B_i"], tab["P0_sub"], w_dir, K, dP_iz)
                    )
                R_eff[:, :, iz] = cp.tensordot(
                    dP_iz.reshape(B, K, 12, n_e, 2, 2, 2), MW_cp[iz], axes=([3, 4, 5], [0, 1, 2])
                ).transpose(0, 1, 2, 4, 3)
            D = cp.tensordot(R_eff, Z_cp, axes=([2], [1])).transpose(0, 1, 4, 5, 2, 3)  # (B, K, b, r, ip, q)
            F = cp.asnumpy(cp.einsum("mibrpq,mjbrpq,brq->mij", D, D, inv_cp, optimize=True))
            out.extend([F[:, 0, 0], F[:, 1, 1], F[:, :2, :2].sum((1, 2))])
            if K == 6:
                for indices in ([0, 1], [2, 3, 4]):
                    out.append([scan.group_from_F(f[:5, :5], indices, 5) for f in F])
                out.append(F[:, 5, 5])
        return np.array(out).T

    def block_cpu(la, lo):
        B = len(la)
        lr, lonr = np.radians(la), np.radians(lo)
        cl, sl, co, so = np.cos(lr), np.sin(lr), np.cos(lonr), np.sin(lonr)
        up = np.ascontiguousarray(np.stack([cl * co, cl * so, sl], axis=-1), dtype=np.float64)
        east = np.ascontiguousarray(np.stack([-so, co, np.zeros_like(so)], axis=-1), dtype=np.float64)
        north = np.ascontiguousarray(np.stack([-sl * co, -sl * so, cl], axis=-1), dtype=np.float64)
        P_det = np.ascontiguousarray(6368.0 * up, dtype=np.float64)
        out = []
        for grid in cpu_grids:
            K = grid.K
            R_eff = np.zeros((B, K, 10, 12, 30, 2), dtype=np.float64)
            dP_iz = np.zeros((B, K, 12, n_e, 2, 4), dtype=np.float64)
            for iz in range(10):
                dP_iz.fill(0.0)
                for ic in range(16):
                    t = cpu_tabs[(iz, ic)]
                    cosT = float(CZ_SUB[iz, ic])
                    sinT = math.sqrt(max(0.0, 1.0 - cosT * cosT))
                    w_dir = float(CZ_W16[iz, ic]) / 16.0
                    lib_cpu.eval_node_1b_cpu(
                        B, t["ks"], K, n_e, cosT, sinT, w_dir,
                        sin_ph_np.ctypes.data_as(c_dp), cos_ph_np.ctypes.data_as(c_dp),
                        P_det.ctypes.data_as(c_dp), up.ctypes.data_as(c_dp),
                        east.ctypes.data_as(c_dp), north.ctypes.data_as(c_dp),
                        t["sm"].ctypes.data_as(c_dp),
                        t["U0_r"].ctypes.data_as(c_dp), t["U0_i"].ctypes.data_as(c_dp),
                        t["D1_r"].ctypes.data_as(c_dp), t["D1_i"].ctypes.data_as(c_dp),
                        t["D2_r"].ctypes.data_as(c_fp), t["D2_i"].ctypes.data_as(c_fp),
                        t["F_r"].ctypes.data_as(c_dp), t["F_i"].ctypes.data_as(c_dp),
                        t["B_r"].ctypes.data_as(c_dp), t["B_i"].ctypes.data_as(c_dp),
                        t["P0_sub"].ctypes.data_as(c_dp),
                        grid.nz, grid.nlat, grid.nlon, grid.uniform_depth,
                        grid.d_min, grid.d_max, grid.dd, grid.depth.ctypes.data_as(c_dp),
                        grid.lat0, grid.dlat, grid.lon0, grid.dlon,
                        grid.T_flat.ctypes.data_as(c_fp), dP_iz.ctypes.data_as(c_dp),
                    )
                R_eff[:, :, iz] = np.tensordot(
                    dP_iz.reshape(B, K, 12, n_e, 2, 2, 2), MW_np[iz], axes=([3, 4, 5], [0, 1, 2])
                ).transpose(0, 1, 2, 4, 3)
            D = np.tensordot(R_eff, Z, axes=([2], [1])).transpose(0, 1, 4, 5, 2, 3)
            F = np.einsum("mibrpq,mjbrpq,brq->mij", D, D, inv, optimize=True)
            out.extend([F[:, 0, 0], F[:, 1, 1], F[:, :2, :2].sum((1, 2))])
            if K == 6:
                for indices in ([0, 1], [2, 3, 4]):
                    out.append([scan.group_from_F(f[:5, :5], indices, 5) for f in F])
                out.append(F[:, 5, 5])
        return np.array(out).T

    # Check both workers and the two direct-propagation reference sites.
    a = block_gpu([9.0, -28.0], [52.0, 61.0])
    b = block_cpu([9.0, -28.0], [52.0, 61.0])
    print("GPU 1B check:", a, flush=True)
    print("CPU 1B check:", b, flush=True)
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(a[0, 3], 6.27958539e-5, rtol=1e-5)
    np.testing.assert_allclose(a[1, 3], 6.12190659e-5, rtol=1e-5)

    # Keep reference and accelerated checkpoints separate.
    reference = ROOT / "results/scan180/0.npy"
    cache = ROOT / "results/scan_1b"
    cache.mkdir(exist_ok=True)
    keys = ["grid_tuzo", "grid_jason", "grid_llsvp_2d", "grid_llsvp", "grid_plume", "grid_all13", "s40_tuzo", "s40_jason", "s40_llsvp"]
    la_all = np.repeat(lat_g, len(lon_g))
    lo_all = np.tile(lon_g, len(lat_g))
    batch = 90
    if reference.exists():
        ref0 = np.load(reference)
        t_g = time.time(); g0 = block_gpu(la_all[:batch], lo_all[:batch]); tg = time.time() - t_g
        t_c = time.time(); c0 = block_cpu(la_all[:batch], lo_all[:batch]); tc = time.time() - t_c
        rel_g = float(np.max(np.abs(g0 - ref0) / np.maximum(np.abs(ref0), 1e-18)))
        rel_c = float(np.max(np.abs(c0 - ref0) / np.maximum(np.abs(ref0), 1e-18)))
        print(f"[Batch 0 vs original Cardano scan180] GPU={tg:.2f}s (max_rel={rel_g:.3e}) | CPU={tc:.2f}s (max_rel={rel_c:.3e})", flush=True)
        np.testing.assert_allclose(g0, ref0, rtol=1e-5, atol=1e-14)
        np.testing.assert_allclose(c0, ref0, rtol=1e-5, atol=1e-14)
    if bench_only:
        return

    jobs = queue.Queue()
    for i in range(0, len(la_all), batch):
        if not (cache / f"{i}.npy").exists():
            jobs.put(i)
    print(f"Starting Tier 1B scan: {jobs.qsize()} batches remaining (resuming from {724 - jobs.qsize()} completed)", flush=True)

    def worker(is_gpu):
        n_done = 0
        while True:
            try:
                i = jobs.get_nowait()
            except queue.Empty:
                return
            t_s = time.time()
            v = block_gpu(la_all[i:i+batch], lo_all[i:i+batch]) if is_gpu else block_cpu(la_all[i:i+batch], lo_all[i:i+batch])
            assert np.isfinite(v).all() and (v >= 0).all() and (v[:, 3] > 0).all()
            tmp = cache / f"{i}.part.npy"
            np.save(tmp, v)
            tmp.replace(cache / f"{i}.npy")
            n_done += 1
            if is_gpu:
                cp.get_default_memory_pool().free_all_blocks()
            print(f"{'gpu' if is_gpu else 'cpu'} {i} dt={time.time()-t_s:.1f}s rem={jobs.qsize()} elap={round(time.time()-t0)}s", flush=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker, [True, False]))

    allv = np.vstack([np.load(cache / f"{i}.npy") for i in range(0, len(la_all), batch)])
    assert allv.shape == (65160, len(keys))
    assert np.isfinite(allv).all() and (allv >= 0).all() and (allv[:, 3] > 0).all()
    grids = {key: v.reshape(elev.shape) for key, v in zip(keys, allv.T)}
    np.savez_compressed(ROOT / "results/semucb_global_grids.npz", lat_grid=lat_g, lon_grid=lon_g, **grids)
    print(f"DONE! Saved results/semucb_global_grids.npz in {time.time() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
