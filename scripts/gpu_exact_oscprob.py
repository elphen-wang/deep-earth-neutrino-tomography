"""OscProb constants and three-dimensional grid lookup."""
import math
import os
import sys
import time

import cupy as cp
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "scripts"))

import mixing as gfe

R_EARTH_KM = 6371.0

# Exact OscProb::PMNS_Base constants (OscProb/src/PMNS_Base.cxx lines 26-31 & 181-185)
K_GEV2EV = 1.0e9
K_KM2EV = 1.0 / 1.973269788e-10
K_NA = 6.022140857e23
K_K2 = 1.0e-3 * K_NA / (K_KM2EV ** 3)
K_GF = 1.1663787e-5
K_VAC_EXACT = K_KM2EV / (2.0 * K_GEV2EV)
K_MAT_EXACT = K_K2 * math.sqrt(2.0) * K_GF * K_KM2EV

EXACT_PROP_CUDA = r'''
extern "C" {

__device__ __forceinline__ double sinc_rad(double x) {
    double ax = fabs(x);
    if (ax < 1e-6) {
        double x2 = x * x;
        return 1.0 - x2 / 6.0 + (x2 * x2) / 120.0;
    }
    return sin(x) / x;
}

// Multiply 3x3 complex matrices C = A * B (row-major, separate real/imag)
__device__ __forceinline__ void matmul3(
    const double Ar[9], const double Ai[9],
    const double Br[9], const double Bi[9],
    double Cr[9], double Ci[9])
{
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                double ar = Ar[3*i+k], ai = Ai[3*i+k];
                double br = Br[3*k+j], bi = Bi[3*k+j];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            Cr[3*i+j] = sr;
            Ci[3*i+j] = si;
        }
    }
}

// Exact 3x3 Hermitian exp(-i * H * L) via Cardano eigenvalues + Newton divided differences
__device__ __forceinline__ void expm_herm3(
    const double Hr[9], const double Hi[9], double L,
    double Ur[9], double Ui[9])
{
    // H is Hermitian: Hr[0], Hr[4], Hr[8] real diag; off-diagonals H01, H02, H12
    double h00 = Hr[0], h11 = Hr[4], h22 = Hr[8];
    double m = (h00 + h11 + h22) / 3.0;
    double a00 = h00 - m, a11 = h11 - m, a22 = h22 - m;
    double a01r = Hr[1], a01i = Hi[1];
    double a02r = Hr[2], a02i = Hi[2];
    double a12r = Hr[5], a12i = Hi[5];

    double n01 = a01r*a01r + a01i*a01i;
    double n02 = a02r*a02r + a02i*a02i;
    double n12 = a12r*a12r + a12i*a12i;

    double p2 = (a00*a00 + a11*a11 + a22*a22 + 2.0*(n01 + n02 + n12)) / 6.0;
    double lam[3];
    if (p2 <= 1e-300) {
        lam[0] = lam[1] = lam[2] = m;
    } else {
        double p = sqrt(p2);
        // det(A) = a00*a11*a22 + 2*Re(a01*a12*conj(a02)) - a00*n12 - a11*n02 - a22*n01
        double re_prod = (a01r*a12r - a01i*a12i)*a02r + (a01r*a12i + a01i*a12r)*a02i;
        double detA = a00*a11*a22 + 2.0*re_prod - a00*n12 - a11*n02 - a22*n01;
        double r = 0.5 * detA / (p2 * p);
        if (r <= -1.0) r = -1.0;
        else if (r >= 1.0) r = 1.0;
        double phi = acos(r) / 3.0;
        const double TWO_PI_3 = 2.0943951023931954923;
        double l0 = m + 2.0 * p * cos(phi);
        double l2 = m + 2.0 * p * cos(phi + TWO_PI_3);
        double l1 = 3.0 * m - l0 - l2;
        // Sort ascending: lam[0] <= lam[1] <= lam[2]
        if (l0 > l1) { double t = l0; l0 = l1; l1 = t; }
        if (l1 > l2) { double t = l1; l1 = l2; l2 = t; }
        if (l0 > l1) { double t = l0; l0 = l1; l1 = t; }
        lam[0] = l0; lam[1] = l1; lam[2] = l2;
    }

    // Newton divided differences for f(x) = exp(-i * L * x)
    double c0r = cos(-L * lam[0]), c0i = sin(-L * lam[0]);

    double mid01 = -0.5 * L * (lam[0] + lam[1]);
    double s01 = -L * sinc_rad(0.5 * L * (lam[1] - lam[0]));
    // (-i) * exp(i*mid) * (-L*sinc) = (-L*sinc) * (sin(mid) - i*cos(mid)) -> wait:
    // f[l0, l1] = -i * L * exp(-i*L*(l0+l1)/2) * sinc(L*(l1-l0)/2)
    // (-i) * (cos(mid) + i*sin(mid)) = sin(mid) - i*cos(mid)
    double sc01 = L * sinc_rad(0.5 * L * (lam[1] - lam[0]));
    double c1r = sc01 * sin(mid01);
    double c1i = -sc01 * cos(mid01);

    double c2r, c2i;
    double d20 = lam[2] - lam[0];
    if (d20 > 1e-8) {
        double mid12 = -0.5 * L * (lam[1] + lam[2]);
        double sc12 = L * sinc_rad(0.5 * L * (lam[2] - lam[1]));
        double f12r = sc12 * sin(mid12);
        double f12i = -sc12 * cos(mid12);
        c2r = (f12r - c1r) / d20;
        c2i = (f12i - c1i) / d20;
    } else {
        // Degenerate limit: f''(m)/2 = -0.5 * L^2 * exp(-i*L*m)
        double ang = -L * m;
        c2r = -0.5 * L * L * cos(ang);
        c2i = -0.5 * L * L * sin(ang);
    }

    // M0 = H - lam[0]*I, M1 = H - lam[1]*I, P = M0 * M1
    double M0r[9], M1r[9], Pr[9], Pi[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) { M0r[i] = Hr[i]; M1r[i] = Hr[i]; }
    M0r[0] -= lam[0]; M0r[4] -= lam[0]; M0r[8] -= lam[0];
    M1r[0] -= lam[1]; M1r[4] -= lam[1]; M1r[8] -= lam[1];
    matmul3(M0r, Hi, M1r, Hi, Pr, Pi);

    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        double tr = c1r * M0r[i] - c1i * Hi[i] + c2r * Pr[i] - c2i * Pi[i];
        double ti = c1r * Hi[i]  + c1i * M0r[i] + c2r * Pi[i] + c2i * Pr[i];
        if (i == 0 || i == 4 || i == 8) {
            tr += c0r;
            ti += c0i;
        }
        Ur[i] = tr;
        Ui[i] = ti;
    }
}

// Fused exact propagation kernel for a batch of active perturbed rays!
// Each thread handles one (active_ray_idx, ie in 0..29, nb in 0..1) -> 60 threads per active ray!
__global__ void exact_prop_active_rays(
    int n_active,
    int ks,
    const int* __restrict__ ray_site,     // [n_active] -> b in 0..B-1
    const int* __restrict__ ray_tmpl,     // [n_active] -> k_t in 0..K-1
    const int* __restrict__ ray_ip,       // [n_active] -> ip in 0..11
    const int* __restrict__ ray_kstart,   // [n_active]
    const int* __restrict__ ray_kend,     // [n_active]
    const float* __restrict__ ray_df,     // [n_active, ks]
    const double* __restrict__ L_arr,     // [ks]
    const double* __restrict__ Ve_arr,    // [ks] (signed +Ve for nu)
    const double* __restrict__ Hvac_r,    // [2, 30, 9] (nb, E, 3x3)
    const double* __restrict__ Hvac_i,    // [2, 30, 9]
    const double* __restrict__ U0_r,      // [2, ks, 30, 9]
    const double* __restrict__ U0_i,      // [2, ks, 30, 9]
    const double* __restrict__ F_r,       // [2, ks, 30, 9]
    const double* __restrict__ F_i,       // [2, ks, 30, 9]
    const double* __restrict__ B_r,       // [2, ks, 30, 9]
    const double* __restrict__ B_i,       // [2, ks, 30, 9]
    const double* __restrict__ P0_sub,    // [2, 30, 4] (alpha*2 + beta)
    double w_dir,
    int K_tmpl,
    double* __restrict__ dP_out           // [B, K_tmpl, 12, 30, 2, 2, 2]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_active * 60LL;
    if (tid >= total) return;

    int a_idx = (int)(tid / 60LL);
    int rem = (int)(tid - (long long)a_idx * 60LL);
    int nb = rem / 30;
    int ie = rem - nb * 30;

    int k0 = ray_kstart[a_idx];
    int k1 = ray_kend[a_idx];
    const float* df_row = ray_df + (long long)a_idx * ks;

    double sgn = (nb == 0) ? 1.0 : -1.0;

    // Load vacuum Hamiltonian for (nb, ie)
    const double* hvr = Hvac_r + ((long long)nb * 30 + ie) * 9;
    const double* hvi = Hvac_i + ((long long)nb * 30 + ie) * 9;
    double Hr[9], Hi[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) { Hr[i] = hvr[i]; Hi[i] = hvi[i]; }
    double h00_vac = Hr[0];

    // Start state matrix M = F[nb, k0, ie]
    long long f_off = (((long long)nb * ks + k0) * 30 + ie) * 9;
    double Mr[9], Mi[9], Tr[9], Ti[9], Ur[9], Ui[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        Mr[i] = F_r[f_off + i];
        Mi[i] = F_i[f_off + i];
    }

    // Exact propagation from k0 through k1
    for (int k = k0; k <= k1; ++k) {
        double df = (double)df_row[k];
        if (fabs(df) < 1e-10) {
            long long u_off = (((long long)nb * ks + k) * 30 + ie) * 9;
            matmul3(U0_r + u_off, U0_i + u_off, Mr, Mi, Tr, Ti);
        } else {
            Hr[0] = h00_vac + sgn * Ve_arr[k] * (1.0 + df);
            expm_herm3(Hr, Hi, L_arr[k], Ur, Ui);
            matmul3(Ur, Ui, Mr, Mi, Tr, Ti);
        }
        #pragma unroll
        for (int i = 0; i < 9; ++i) { Mr[i] = Tr[i]; Mi[i] = Ti[i]; }
    }

    // Multiply by suffix B[nb, k1, ie] -> S = B[k1] * M
    long long b_off = (((long long)nb * ks + k1) * 30 + ie) * 9;
    matmul3(B_r + b_off, B_i + b_off, Mr, Mi, Tr, Ti);

    // Extract P(alpha -> beta) = |S[beta, alpha]|^2 for alpha,beta in {0,1}
    int b_site = ray_site[a_idx];
    int k_t = ray_tmpl[a_idx];
    int ip = ray_ip[a_idx];
    const double* p0 = P0_sub + ((long long)nb * 30 + ie) * 4;

    // dP_out layout: [b_site, k_t, ip, ie, nb, alpha, beta]
    long long out_base = (((((long long)b_site * K_tmpl + k_t) * 12 + ip) * 30 + ie) * 2 + nb) * 4;
    #pragma unroll
    for (int alpha = 0; alpha < 2; ++alpha) {
        #pragma unroll
        for (int beta = 0; beta < 2; ++beta) {
            int idx3 = 3 * beta + alpha;
            double sr = Tr[idx3], si = Ti[idx3];
            double prob = sr * sr + si * si;
            double dp = w_dir * (prob - p0[2 * alpha + beta]);
            atomicAdd(&dP_out[out_base + 2 * alpha + beta], dp);
        }
    }
}

// Fast trilinear 3D lookup on GPU for [B, 12, 16, ks] rays -> extracts active rays directly!
__global__ void eval_3d_grid_all(
    int n_rays,      // B * 12 * 16
    int ks,
    int K_tmpl,
    int nz, int nlat, int nlon,
    int uniform_depth,
    double d_min, double d_max, double dd,
    const double* __restrict__ depth_arr,
    double lat0, double dlat,
    double lon0, double dlon,
    const float* __restrict__ T_flat,      // [K_tmpl, nz*nlat*nlon]
    const double* __restrict__ P_det,      // [B, 3]
    const double* __restrict__ dv,         // [B, 12, 16, 3]
    const double* __restrict__ s_mid,      // [ks]
    float* __restrict__ df_out             // [B, K_tmpl, 12, 16, ks] -> laid out as [n_rays, K_tmpl, ks]? Better: [B*12*16*K_tmpl, ks]
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_rays * ks;
    if (tid >= total) return;

    int ray_id = (int)(tid / ks);
    int k = (int)(tid - (long long)ray_id * ks);
    int b_site = ray_id / 192;

    double sm = s_mid[k];
    const double* pd = P_det + b_site * 3;
    const double* d = dv + ray_id * 3;
    double x = pd[0] + sm * d[0];
    double y = pd[1] + sm * d[1];
    double z = pd[2] + sm * d[2];
    double r = sqrt(x*x + y*y + z*z);
    double dep = 6371.0 - r;

    if (dep < d_min || dep > d_max) {
        for (int t = 0; t < K_tmpl; ++t) {
            df_out[((long long)ray_id * K_tmpl + t) * ks + k] = 0.0f;
        }
        return;
    }

    double cz = z / r;
    if (cz > 1.0) cz = 1.0; else if (cz < -1.0) cz = -1.0;
    double la = asin(cz) * 57.295779513082320876;
    double lo = atan2(y, x) * 57.295779513082320876;

    // Depth index
    int iz0;
    double wz;
    if (uniform_depth) {
        double fz = (dep - d_min) / dd;
        iz0 = (int)floor(fz);
        if (iz0 < 0) iz0 = 0;
        if (iz0 > nz - 2) iz0 = nz - 2;
        wz = fz - iz0;
        if (wz < 0.0) wz = 0.0; else if (wz > 1.0) wz = 1.0;
    } else {
        // Binary search on depth_arr
        int lo_i = 0, hi_i = nz - 1;
        while (hi_i - lo_i > 1) {
            int mid = (lo_i + hi_i) >> 1;
            if (depth_arr[mid] <= dep) lo_i = mid; else hi_i = mid;
        }
        iz0 = lo_i;
        wz = (dep - depth_arr[iz0]) / (depth_arr[iz0 + 1] - depth_arr[iz0]);
        if (wz < 0.0) wz = 0.0; else if (wz > 1.0) wz = 1.0;
    }

    double fy = (la - lat0) / dlat;
    int iy0 = (int)floor(fy);
    if (iy0 < 0) iy0 = 0; else if (iy0 > nlat - 2) iy0 = nlat - 2;
    double wy = fy - iy0;
    if (wy < 0.0) wy = 0.0; else if (wy > 1.0) wy = 1.0;

    double fx = (lo - lon0) / dlon;
    int ix0 = (int)floor(fx);
    if (ix0 < 0) ix0 = 0; else if (ix0 > nlon - 2) ix0 = nlon - 2;
    double wx = fx - ix0;
    if (wx < 0.0) wx = 0.0; else if (wx > 1.0) wx = 1.0;

    int stride_z = nlat * nlon;
    int stride_y = nlon;
    int base = iz0 * stride_z + iy0 * stride_y + ix0;

    float omz = (float)(1.0 - wz), wzf = (float)wz;
    float omy = (float)(1.0 - wy), wyf = (float)wy;
    float omx = (float)(1.0 - wx), wxf = (float)wx;

    float w000 = omz * omy * omx;
    float w001 = omz * omy * wxf;
    float w010 = omz * wyf * omx;
    float w011 = omz * wyf * wxf;
    float w100 = wzf * omy * omx;
    float w101 = wzf * omy * wxf;
    float w110 = wzf * wyf * omx;
    float w111 = wzf * wyf * wxf;

    long long t_stride = (long long)nz * nlat * nlon;
    for (int t = 0; t < K_tmpl; ++t) {
        const float* Tk = T_flat + (long long)t * t_stride;
        float val = w000 * Tk[base]
                  + w001 * Tk[base + 1]
                  + w010 * Tk[base + stride_y]
                  + w011 * Tk[base + stride_y + 1]
                  + w100 * Tk[base + stride_z]
                  + w101 * Tk[base + stride_z + 1]
                  + w110 * Tk[base + stride_z + stride_y]
                  + w111 * Tk[base + stride_z + stride_y + 1];
        df_out[((long long)ray_id * K_tmpl + t) * ks + k] = val;
    }
}

}
'''

_MOD = cp.RawModule(code=EXACT_PROP_CUDA)
_KERNEL_PROP = _MOD.get_function("exact_prop_active_rays")
_KERNEL_LOOKUP = _MOD.get_function("eval_3d_grid_all")


class ExactGPUGrid:
    def __init__(self, depth_np, lat_np, lon_np, templates_np):
        self.K, self.nz, self.nlat, self.nlon = templates_np.shape
        self.depth = cp.asarray(depth_np, dtype=cp.float64)
        self.T_flat = cp.ascontiguousarray(cp.asarray(templates_np, dtype=cp.float32).reshape(self.K, -1))
        self.d_min = float(depth_np[0])
        self.d_max = float(depth_np[-1])
        self.lat0 = float(lat_np[0])
        self.dlat = float(lat_np[1] - lat_np[0])
        self.lon0 = float(lon_np[0])
        self.dlon = float(lon_np[1] - lon_np[0])
        diffs = np.diff(depth_np)
        self.uniform_depth = 1 if np.allclose(diffs, diffs[0], atol=1e-4) else 0
        self.dd = float(diffs[0]) if self.uniform_depth else 0.0
