"""Quadratic interpolation of layer evolution matrices."""
from __future__ import annotations
import ctypes, math, queue, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cupy as cp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import detector as scan
import facilities as vc8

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
