"""Layer evolution and GPU folding on the 30-energy slices."""
from __future__ import annotations

import ctypes
import json
import math
import os
import queue
import sys
import threading
import time

import cupy as cp
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist, norm

PROJ = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "scripts"))

import gpu_exact_oscprob as geo
import mixing as gfe

SEC_PER_YR = 3.156e7
NA_PER_G = 6.022e23
KT = 1e9
MT = 1e12

E_AN = gfe.E_AN
CZ_AN = gfe.CZ_AN
CZ_EDGE = gfe.CZ_EDGE
PH_AN = gfe.PH_AN
dOMEGA = gfe.dOMEGA
ALPHAS = [0, 1]
BETAS = [0, 1]
COL_AB = gfe.COL_AB

P_3SIGMA = 2.0 * norm.sf(3.0)
C_3SIG = {q: float(chi2_dist.isf(P_3SIGMA, q)) for q in (1, 2, 3, 5)}
_erfv = np.vectorize(math.erf)

FAST_EXACT_CUDA = r'''
extern "C" {

__device__ __forceinline__ double sinc_rad(double x) {
    double ax = fabs(x);
    if (ax < 1e-6) {
        double x2 = x * x;
        return 1.0 - x2 / 6.0 + (x2 * x2) / 120.0;
    }
    return sin(x) / x;
}

__device__ __forceinline__ void herm_mul_3x2(
    double d0, double d1, double d2,
    double h01r, double h01i,
    double h02r, double h02i,
    double h12r, double h12i,
    const double Mr[6], const double Mi[6],
    double Wr[6], double Wi[6])
{
    #pragma unroll
    for (int col = 0; col < 2; ++col) {
        double m0r = Mr[0*2 + col], m0i = Mi[0*2 + col];
        double m1r = Mr[1*2 + col], m1i = Mi[1*2 + col];
        double m2r = Mr[2*2 + col], m2i = Mi[2*2 + col];
        Wr[0*2 + col] = d0*m0r + (h01r*m1r - h01i*m1i) + (h02r*m2r - h02i*m2i);
        Wi[0*2 + col] = d0*m0i + (h01r*m1i + h01i*m1r) + (h02r*m2i + h02i*m2r);
        Wr[1*2 + col] = (h01r*m0r + h01i*m0i) + d1*m1r + (h12r*m2r - h12i*m2i);
        Wi[1*2 + col] = (h01r*m0i - h01i*m0r) + d1*m1i + (h12r*m2i + h12i*m2r);
        Wr[2*2 + col] = (h02r*m0r + h02i*m0i) + (h12r*m1r + h12i*m1i) + d2*m2r;
        Wi[2*2 + col] = (h02r*m0i - h02i*m0r) + (h12r*m1i - h12i*m1r) + d2*m2i;
    }
}

__device__ __forceinline__ void matmul_3x3c_3x2(
    const double* __restrict__ Ar, const double* __restrict__ Ai,
    long long base, int ie,
    const double Mr[6], const double Mi[6],
    double Tr[6], double Ti[6])
{
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        double a0r = Ar[base + (3*i+0)*30 + ie], a0i = Ai[base + (3*i+0)*30 + ie];
        double a1r = Ar[base + (3*i+1)*30 + ie], a1i = Ai[base + (3*i+1)*30 + ie];
        double a2r = Ar[base + (3*i+2)*30 + ie], a2i = Ai[base + (3*i+2)*30 + ie];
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

__device__ __forceinline__ void matmul_3x3c_dag_3x2(
    const double* __restrict__ Ar, const double* __restrict__ Ai,
    long long base, int ie,
    const double Mr[6], const double Mi[6],
    double Tr[6], double Ti[6])
{
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        double a0r = Ar[base + (0*3+i)*30 + ie], a0i = -Ai[base + (0*3+i)*30 + ie];
        double a1r = Ar[base + (1*3+i)*30 + ie], a1i = -Ai[base + (1*3+i)*30 + ie];
        double a2r = Ar[base + (2*3+i)*30 + ie], a2i = -Ai[base + (2*3+i)*30 + ie];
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

__global__ void exact_prop_fast(
    int n_active,
    int ks,
    int ie_start,
    int n_ie,
    const int* __restrict__ ray_site,
    const int* __restrict__ ray_tmpl,
    const int* __restrict__ ray_ip,
    const int* __restrict__ ray_kstart,
    const int* __restrict__ ray_kend,
    const float* __restrict__ ray_df,
    const double* __restrict__ L_arr,
    const double* __restrict__ Ve_arr,
    const double* __restrict__ Hvac_r,    // [2, 9, 30]
    const double* __restrict__ Hvac_i,    // [2, 9, 30]
    const double* __restrict__ U0_r,      // [2, ks, 9, 30]
    const double* __restrict__ U0_i,      // [2, ks, 9, 30]
    const double* __restrict__ F_r,       // [2, ks, 9, 30]
    const double* __restrict__ F_i,       // [2, ks, 9, 30]
    const double* __restrict__ B_r,       // [2, ks, 9, 30]
    const double* __restrict__ B_i,       // [2, ks, 9, 30]
    const double* __restrict__ P0_sub,    // [2, 4, 30]
    double w_dir,
    int K_tmpl,
    double* __restrict__ dP_out
) {
    long long stride_th = (long long)(2 * n_ie);
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_active * stride_th;
    if (tid >= total) return;

    int a_idx = (int)(tid / stride_th);
    int rem = (int)(tid - (long long)a_idx * stride_th);
    int nb = rem / n_ie;
    int ie = ie_start + (rem - nb * n_ie);

    int k0 = ray_kstart[a_idx];
    int k1 = ray_kend[a_idx];
    const float* df_row = ray_df + (long long)a_idx * ks;

    double sgn = (nb == 0) ? 1.0 : -1.0;

    long long hv_base = (long long)nb * 270LL;
    double h00_vac = Hvac_r[hv_base + 0*30 + ie];
    double h11     = Hvac_r[hv_base + 4*30 + ie];
    double h22     = Hvac_r[hv_base + 8*30 + ie];
    double h01r    = Hvac_r[hv_base + 1*30 + ie], h01i = Hvac_i[hv_base + 1*30 + ie];
    double h02r    = Hvac_r[hv_base + 2*30 + ie], h02i = Hvac_i[hv_base + 2*30 + ie];
    double h12r    = Hvac_r[hv_base + 5*30 + ie], h12i = Hvac_i[hv_base + 5*30 + ie];

    double n01 = h01r*h01r + h01i*h01i;
    double n02 = h02r*h02r + h02i*h02i;
    double n12 = h12r*h12r + h12i*h12i;
    double two_n = 2.0 * (n01 + n02 + n12);
    double two_re_prod = 2.0 * ((h01r*h12r - h01i*h12i)*h02r + (h01r*h12i + h01i*h12r)*h02i);

    long long f0_base = ((long long)nb * ks + k0) * 270LL;
    double Mr[6], Mi[6], W1r[6], W1i[6], W2r[6], W2i[6];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            Mr[r*2 + c] = F_r[f0_base + (3*r + c)*30 + ie];
            Mi[r*2 + c] = F_i[f0_base + (3*r + c)*30 + ie];
        }
    }

    int k = k0;
    while (k <= k1) {
        double df = (double)df_row[k];
        if (fabs(df) < 1e-10) {
            int g1 = k + 1;
            while (g1 <= k1 && fabs((double)df_row[g1]) < 1e-10) {
                ++g1;
            }
            if (g1 - k >= 3) {
                long long fk_base = ((long long)nb * ks + k) * 270LL;
                long long fg_base = ((long long)nb * ks + g1) * 270LL;
                matmul_3x3c_dag_3x2(F_r, F_i, fk_base, ie, Mr, Mi, W1r, W1i);
                matmul_3x3c_3x2(F_r, F_i, fg_base, ie, W1r, W1i, Mr, Mi);
                k = g1;
                continue;
            } else {
                for (; k < g1; ++k) {
                    long long u_base = ((long long)nb * ks + k) * 270LL;
                    matmul_3x3c_3x2(U0_r, U0_i, u_base, ie, Mr, Mi, W1r, W1i);
                    #pragma unroll
                    for (int i = 0; i < 6; ++i) { Mr[i] = W1r[i]; Mi[i] = W1i[i]; }
                }
                continue;
            }
        }

        double h00 = h00_vac + sgn * Ve_arr[k] * (1.0 + df);
        double L = L_arr[k];
        double m = (h00 + h11 + h22) * (1.0 / 3.0);
        double a00 = h00 - m, a11 = h11 - m, a22 = h22 - m;
        double p2 = (a00*a00 + a11*a11 + a22*a22 + two_n) * (1.0 / 6.0);
        double l0, l1, l2;
        if (p2 <= 1e-300) {
            l0 = l1 = l2 = m;
        } else {
            double p = sqrt(p2);
            double detA = a00*a11*a22 + two_re_prod - a00*n12 - a11*n02 - a22*n01;
            double r = 0.5 * detA / (p2 * p);
            r = fmax(-1.0, fmin(1.0, r));
            double phi = acos(r) * (1.0 / 3.0);
            const double TWO_PI_3 = 2.0943951023931954923;
            l0 = m + 2.0 * p * cos(phi);
            l2 = m + 2.0 * p * cos(phi + TWO_PI_3);
            l1 = 3.0 * m - l0 - l2;
            if (l0 > l1) { double t = l0; l0 = l1; l1 = t; }
            if (l1 > l2) { double t = l1; l1 = l2; l2 = t; }
            if (l0 > l1) { double t = l0; l0 = l1; l1 = t; }
        }

        double c0r, c0i;
        sincos(-L * l0, &c0i, &c0r);

        double mid01 = -0.5 * L * (l0 + l1);
        double s_m01, c_m01;
        sincos(mid01, &s_m01, &c_m01);
        double sc01 = L * sinc_rad(0.5 * L * (l1 - l0));
        double c1r = sc01 * s_m01;
        double c1i = -sc01 * c_m01;

        double c2r, c2i;
        double d20 = l2 - l0;
        if (d20 > 1e-8) {
            double mid12 = -0.5 * L * (l1 + l2);
            double s_m12, c_m12;
            sincos(mid12, &s_m12, &c_m12);
            double sc12 = L * sinc_rad(0.5 * L * (l2 - l1));
            double f12r = sc12 * s_m12;
            double f12i = -sc12 * c_m12;
            double inv_d20 = 1.0 / d20;
            c2r = (f12r - c1r) * inv_d20;
            c2i = (f12i - c1i) * inv_d20;
        } else {
            double sm_a, cm_a;
            sincos(-L * m, &sm_a, &cm_a);
            double hL2 = -0.5 * L * L;
            c2r = hL2 * cm_a;
            c2i = hL2 * sm_a;
        }

        herm_mul_3x2(h00 - l0, h11 - l0, h22 - l0, h01r, h01i, h02r, h02i, h12r, h12i, Mr, Mi, W1r, W1i);
        herm_mul_3x2(h00 - l1, h11 - l1, h22 - l1, h01r, h01i, h02r, h02i, h12r, h12i, W1r, W1i, W2r, W2i);

        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            double nr = (c0r*Mr[i] - c0i*Mi[i]) + (c1r*W1r[i] - c1i*W1i[i]) + (c2r*W2r[i] - c2i*W2i[i]);
            double ni = (c0r*Mi[i] + c0i*Mr[i]) + (c1r*W1i[i] + c1i*W1r[i]) + (c2r*W2i[i] + c2i*W2r[i]);
            Mr[i] = nr;
            Mi[i] = ni;
        }
        ++k;
    }

    long long b_base = ((long long)nb * ks + k1) * 270LL;
    int b_site = ray_site[a_idx];
    int k_t = ray_tmpl[a_idx];
    int ip = ray_ip[a_idx];
    long long out_base = (((((long long)b_site * K_tmpl + k_t) * 12 + ip) * 30 + ie) * 2 + nb) * 4;
    long long p0_base = (long long)nb * 120LL;

    #pragma unroll
    for (int beta = 0; beta < 2; ++beta) {
        double b0r = B_r[b_base + (3*beta+0)*30 + ie], b0i = B_i[b_base + (3*beta+0)*30 + ie];
        double b1r = B_r[b_base + (3*beta+1)*30 + ie], b1i = B_i[b_base + (3*beta+1)*30 + ie];
        double b2r = B_r[b_base + (3*beta+2)*30 + ie], b2i = B_i[b_base + (3*beta+2)*30 + ie];
        #pragma unroll
        for (int alpha = 0; alpha < 2; ++alpha) {
            double sr = (b0r*Mr[0*2+alpha] - b0i*Mi[0*2+alpha])
                      + (b1r*Mr[1*2+alpha] - b1i*Mi[1*2+alpha])
                      + (b2r*Mr[2*2+alpha] - b2i*Mi[2*2+alpha]);
            double si = (b0r*Mi[0*2+alpha] + b0i*Mr[0*2+alpha])
                      + (b1r*Mi[1*2+alpha] + b1i*Mr[1*2+alpha])
                      + (b2r*Mi[2*2+alpha] + b2i*Mr[2*2+alpha]);
            double prob = sr*sr + si*si;
            double p0v = P0_sub[p0_base + (2*alpha + beta)*30 + ie];
            atomicAdd(&dP_out[out_base + 2*alpha + beta], w_dir * (prob - p0v));
        }
    }
}

}
'''

_MOD_FAST = cp.RawModule(code=FAST_EXACT_CUDA)
_KERNEL_PROP_FAST = _MOD_FAST.get_function("exact_prop_fast")


def build_prem_tables_ncz(prem_npz, n_cz):
    t0 = time.time()
    L_all = prem_npz["L"].reshape(10, n_cz, -1)
    rho_all = prem_npz["rho"].reshape(10, n_cz, -1)
    zoa_all = prem_npz["zoa"].reshape(10, n_cz, -1)
    s_mid_all = prem_npz["s_mid"].reshape(10, n_cz, -1)
    nseg_all = prem_npz["nseg"].reshape(10, n_cz)

    th12 = math.asin(math.sqrt(0.304))
    th13 = math.asin(math.sqrt(0.0219))
    th23 = math.asin(math.sqrt(0.514))
    U_nu = gfe.build_pmns(th12, th13, th23, 0.0)
    dm = np.diag([0.0, 7.53e-5, 2.52e-3])
    Hms_nu = U_nu @ dm @ U_nu.conj().T
    E_cp = cp.asarray(E_AN, dtype=cp.float64)
    Hvac_c = cp.empty((2, 30, 3, 3), dtype=cp.complex128)
    Hvac_c[0] = (geo.K_VAC_EXACT / E_cp)[:, None, None] * cp.asarray(Hms_nu)[None, :, :]
    Hvac_c[1] = (geo.K_VAC_EXACT / E_cp)[:, None, None] * cp.asarray(np.conj(Hms_nu))[None, :, :]
    Hvac_r = cp.ascontiguousarray(Hvac_c.real.reshape(2, 30, 9).transpose(0, 2, 1))
    Hvac_i = cp.ascontiguousarray(Hvac_c.imag.reshape(2, 30, 9).transpose(0, 2, 1))

    eye3 = cp.eye(3, dtype=cp.complex128)
    e00 = cp.zeros((3, 3), dtype=cp.complex128)
    e00[0, 0] = 1.0

    tables = {}
    for iz in range(10):
        for ic in range(n_cz):
            ks = int(nseg_all[iz, ic])
            Lk = cp.asarray(L_all[iz, ic, :ks], dtype=cp.float64)
            smk = cp.asarray(s_mid_all[iz, ic, :ks], dtype=cp.float64)
            Vek = cp.asarray(geo.K_MAT_EXACT * rho_all[iz, ic, :ks] * zoa_all[iz, ic, :ks], dtype=cp.float64)
            U0_c = cp.empty((2, ks, 30, 3, 3), dtype=cp.complex128)
            F_c = cp.empty((2, ks, 30, 3, 3), dtype=cp.complex128)
            B_c = cp.empty((2, ks, 30, 3, 3), dtype=cp.complex128)
            P0_ic = np.zeros((2, 30, 4), dtype=np.float64)
            for nb, sgn in [(0, +1.0), (1, -1.0)]:
                H = Hvac_c[nb][None, :, :, :] + (sgn * Vek)[:, None, None, None] * e00[None, None, :, :]
                evals, evecs = cp.linalg.eigh(H)
                U_full = cp.einsum("keij,kej,kemj->keim", evecs, cp.exp(-1j * evals * Lk[:, None, None]), cp.conj(evecs))
                U0_c[nb] = U_full
                cur = cp.broadcast_to(eye3, (30, 3, 3)).copy()
                for k in range(ks):
                    F_c[nb, k] = cur
                    cur = cp.matmul(U_full[k], cur)
                S0 = cur
                cur = cp.broadcast_to(eye3, (30, 3, 3)).copy()
                for k in range(ks - 1, -1, -1):
                    B_c[nb, k] = cur
                    cur = cp.matmul(cur, U_full[k])
                P0_ic[nb] = cp.asnumpy(cp.abs(S0[:, :2, :2]) ** 2).transpose(0, 2, 1).reshape(30, 4)

            tables[(iz, ic)] = dict(
                ks=ks, L=Lk, sm=smk, Ve=Vek,
                U0_r=cp.ascontiguousarray(U0_c.real.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                U0_i=cp.ascontiguousarray(U0_c.imag.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                F_r=cp.ascontiguousarray(F_c.real.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                F_i=cp.ascontiguousarray(F_c.imag.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                B_r=cp.ascontiguousarray(B_c.real.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                B_i=cp.ascontiguousarray(B_c.imag.reshape(2, ks, 30, 9).transpose(0, 1, 3, 2)),
                P0_sub=cp.ascontiguousarray(cp.asarray(P0_ic, dtype=cp.float64).transpose(0, 2, 1)),
            )
    cp.cuda.Stream.null.synchronize()
    print(f"[Exact GPU PREM {n_cz}pt coalesced] Built in {time.time() - t0:.2f}s", flush=True)
    return Hvac_r, Hvac_i, tables



def eval_batch_ncz_gpu(lats, lons, prem_npz, n_cz, Hvac_r, Hvac_i, tables, grid: geo.ExactGPUGrid, ie_start=0):
    B = len(lats)
    K = grid.K
    n_ie = 30 - ie_start
    CZ_SUB = prem_npz["CZ_SUB"]
    CZ_W = prem_npz["CZ_W"]
    offsets = ((np.arange(16) + 0.5) / 16.0 - 0.5) * 30.0
    PH_SUB = PH_AN[:, None] + offsets[None, :]
    ph_rad = cp.radians(cp.asarray(PH_SUB, dtype=cp.float64))
    sin_ph, cos_ph = cp.sin(ph_rad), cp.cos(ph_rad)

    lat_r = cp.radians(cp.asarray(lats, dtype=cp.float64))
    lon_r = cp.radians(cp.asarray(lons, dtype=cp.float64))
    cl, sl, co, so = cp.cos(lat_r), cp.sin(lat_r), cp.cos(lon_r), cp.sin(lon_r)
    up = cp.stack([cl * co, cl * so, sl], axis=-1)
    east = cp.stack([-so, co, cp.zeros_like(so)], axis=-1)
    north = cp.stack([-sl * co, -sl * so, cl], axis=-1)
    P_det = cp.ascontiguousarray(6368.0 * up)

    dP_all = cp.zeros((B, K, 10, 12, 30, 2, 2, 2), dtype=cp.float64)
    n_rays = B * 192
    blk = 256

    for iz in range(10):
        dP_iz = cp.zeros((B, K, 12, 30, 2, 2, 2), dtype=cp.float64)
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
            _KERNEL_PROP_FAST(
                ((n_act * 2 * n_ie + blk - 1) // blk,), (blk,),
                (n_act, ks, ie_start, n_ie, ray_site, ray_tmpl, ray_ip, k_start, k_end, act_df,
                 tab["L"], tab["Ve"], Hvac_r, Hvac_i,
                 tab["U0_r"], tab["U0_i"], tab["F_r"], tab["F_i"],
                 tab["B_r"], tab["B_i"], tab["P0_sub"], w_dir, K, dP_iz)
            )
        dP_all[:, :, iz] = dP_iz
    return dP_all



def sample_spec(mode: str):
    if mode == "e+mu": return [("e-like", 0, [0, 1, 2, 3]), ("mu-like", 1, [0, 1, 2, 3])]
    if mode == "mu_only": return [("mu-like", 1, [0, 1, 2, 3])]
    if mode == "e_only": return [("e-like", 0, [0, 1, 2, 3])]
    if mode == "mu_cid": return [("mu-", 1, [0, 2]), ("mu+", 1, [1, 3])]
    if mode == "e+mu_cid": return [("e-like", 0, [0, 1, 2, 3]), ("mu-", 1, [0, 2]), ("mu+", 1, [1, 3])]
    if mode == "full_cid": return [("e-", 0, [0, 2]), ("e+", 0, [1, 3]), ("mu-", 1, [0, 2]), ("mu+", 1, [1, 3])]
    raise ValueError(mode)
