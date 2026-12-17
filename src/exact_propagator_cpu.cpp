// Double-precision exact nonperturbative three-flavor neutrino propagator (OpenMP CPU).
// Uses Cardano eigenvalues, Newton divided-difference matrix exponentials, and
// unperturbed PREM prefix/suffix unitary factorization matching OscProb::PMNS_Fast.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <omp.h>

static inline double sinc_rad(double x) {
    double ax = std::fabs(x);
    if (ax < 1e-6) {
        double x2 = x * x;
        return 1.0 - x2 / 6.0 + (x2 * x2) / 120.0;
    }
    return std::sin(x) / x;
}

static inline void herm_mul_3x2(
    double d0, double d1, double d2,
    double h01r, double h01i,
    double h02r, double h02i,
    double h12r, double h12i,
    const double Mr[6], const double Mi[6],
    double Wr[6], double Wi[6])
{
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

// Matrix layout for CPU cache locality: [2, ks, 30, 9]
static inline void matmul_3x3_3x2(
    const double* __restrict__ Ar, const double* __restrict__ Ai,
    const double Mr[6], const double Mi[6],
    double Tr[6], double Ti[6])
{
    for (int i = 0; i < 3; ++i) {
        double a0r = Ar[3*i+0], a0i = Ai[3*i+0];
        double a1r = Ar[3*i+1], a1i = Ai[3*i+1];
        double a2r = Ar[3*i+2], a2i = Ai[3*i+2];
        for (int c = 0; c < 2; ++c) {
            double m0r = Mr[0*2+c], m0i = Mi[0*2+c];
            double m1r = Mr[1*2+c], m1i = Mi[1*2+c];
            double m2r = Mr[2*2+c], m2i = Mi[2*2+c];
            Tr[i*2+c] = (a0r*m0r - a0i*m0i) + (a1r*m1r - a1i*m1i) + (a2r*m2r - a2i*m2i);
            Ti[i*2+c] = (a0r*m0i + a0i*m0r) + (a1r*m1i + a1i*m1r) + (a2r*m2i + a2i*m2r);
        }
    }
}

static inline void matmul_3x3_dag_3x2(
    const double* __restrict__ Ar, const double* __restrict__ Ai,
    const double Mr[6], const double Mi[6],
    double Tr[6], double Ti[6])
{
    for (int i = 0; i < 3; ++i) {
        double a0r = Ar[0*3+i], a0i = -Ai[0*3+i];
        double a1r = Ar[1*3+i], a1i = -Ai[1*3+i];
        double a2r = Ar[2*3+i], a2i = -Ai[2*3+i];
        for (int c = 0; c < 2; ++c) {
            double m0r = Mr[0*2+c], m0i = Mi[0*2+c];
            double m1r = Mr[1*2+c], m1i = Mi[1*2+c];
            double m2r = Mr[2*2+c], m2i = Mi[2*2+c];
            Tr[i*2+c] = (a0r*m0r - a0i*m0i) + (a1r*m1r - a1i*m1i) + (a2r*m2r - a2i*m2i);
            Ti[i*2+c] = (a0r*m0i + a0i*m0r) + (a1r*m1i + a1i*m1r) + (a2r*m2i + a2i*m2r);
        }
    }
}

extern "C" {

// Process a batch of B sites for ONE (iz, ic) node across all 12*16 = 192 azimuth sub-rays
// Layouts for CPU cache locality:
//   Hvac_r/i: [2, 30, 9]
//   U0_r/i, F_r/i, B_r/i: [2, ks, 30, 9]
//   P0_sub: [2, 30, 4]
//   dP_iz: [B, K_tmpl, 12, 30, 2, 4] (zero-initialized before iz loop, accumulated in-place!)
void eval_node_cpu(
    int B,
    int ks,
    int K_tmpl,
    int ie_start,
    int ie_end,
    double cosT,
    double sinT,
    double w_dir,
    const double* __restrict__ sin_ph,   // [192]
    const double* __restrict__ cos_ph,   // [192]
    const double* __restrict__ P_det,    // [B, 3]
    const double* __restrict__ up,       // [B, 3]
    const double* __restrict__ east,     // [B, 3]
    const double* __restrict__ north,    // [B, 3]
    const double* __restrict__ s_mid,    // [ks]
    const double* __restrict__ L_arr,    // [ks]
    const double* __restrict__ Ve_arr,   // [ks]
    const double* __restrict__ Hvac_r,   // [2, 30, 9]
    const double* __restrict__ Hvac_i,   // [2, 30, 9]
    const double* __restrict__ U0_r,     // [2, ks, 30, 9]
    const double* __restrict__ U0_i,     // [2, ks, 30, 9]
    const double* __restrict__ F_r,      // [2, ks, 30, 9]
    const double* __restrict__ F_i,      // [2, ks, 30, 9]
    const double* __restrict__ B_r,      // [2, ks, 30, 9]
    const double* __restrict__ B_i,      // [2, ks, 30, 9]
    const double* __restrict__ P0_sub,   // [2, 30, 4]
    int nz, int nlat, int nlon,
    int uniform_depth,
    double d_min, double d_max, double dd,
    const double* __restrict__ depth_arr,
    double lat0, double dlat,
    double lon0, double dlon,
    const float* __restrict__ T_flat,    // [K_tmpl, nz*nlat*nlon]
    double* __restrict__ dP_iz           // [B, K_tmpl, 12, 30, 2, 4]
) {
    const int stride_z = nlat * nlon;
    const int stride_y = nlon;
    const int64_t t_stride = (int64_t)nz * nlat * nlon;
    const double RAD2DEG = 57.295779513082320876;
    const double TWO_PI_3 = 2.0943951023931954923;

    // Precompute Hvac invariants for (nb, ie)
    double h00_v[2][30], h11_v[2][30], h22_v[2][30];
    double h01r_v[2][30], h01i_v[2][30], h02r_v[2][30], h02i_v[2][30], h12r_v[2][30], h12i_v[2][30];
    double n01_v[2][30], n02_v[2][30], n12_v[2][30], two_n_v[2][30], two_rp_v[2][30];
    for (int nb = 0; nb < 2; ++nb) {
        for (int ie = ie_start; ie < ie_end; ++ie) {
            const double* hr = Hvac_r + (nb * 30 + ie) * 9;
            const double* hi = Hvac_i + (nb * 30 + ie) * 9;
            h00_v[nb][ie] = hr[0];
            h11_v[nb][ie] = hr[4];
            h22_v[nb][ie] = hr[8];
            double r01 = hr[1], i01 = hi[1];
            double r02 = hr[2], i02 = hi[2];
            double r12 = hr[5], i12 = hi[5];
            h01r_v[nb][ie] = r01; h01i_v[nb][ie] = i01;
            h02r_v[nb][ie] = r02; h02i_v[nb][ie] = i02;
            h12r_v[nb][ie] = r12; h12i_v[nb][ie] = i12;
            double n01 = r01*r01 + i01*i01;
            double n02 = r02*r02 + i02*i02;
            double n12 = r12*r12 + i12*i12;
            n01_v[nb][ie] = n01; n02_v[nb][ie] = n02; n12_v[nb][ie] = n12;
            two_n_v[nb][ie] = 2.0 * (n01 + n02 + n12);
            two_rp_v[nb][ie] = 2.0 * ((r01*r12 - i01*i12)*r02 + (r01*i12 + i01*r12)*i02);
        }
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < B; ++b) {
        double pd0 = P_det[3*b+0], pd1 = P_det[3*b+1], pd2 = P_det[3*b+2];
        double u0 = up[3*b+0], u1 = up[3*b+1], u2 = up[3*b+2];
        double e0 = east[3*b+0], e1 = east[3*b+1], e2 = east[3*b+2];
        double n0 = north[3*b+0], n1 = north[3*b+1], n2 = north[3*b+2];

        float df_ray[8 * 1024]; // K_tmpl <= 8, ks <= 1024 (425 PREM layers x 2 <= 850)

        for (int ip = 0; ip < 12; ++ip) {
            for (int isub = 0; isub < 16; ++isub) {
                int r_idx = ip * 16 + isub;
                double sp = sin_ph[r_idx], cp_ = cos_ph[r_idx];
                double dx = sinT * (cp_ * n0 + sp * e0) - cosT * u0;
                double dy = sinT * (cp_ * n1 + sp * e1) - cosT * u1;
                double dz = sinT * (cp_ * n2 + sp * e2) - cosT * u2;

                int k_first[8], k_last[8];
                for (int t = 0; t < K_tmpl; ++t) { k_first[t] = ks; k_last[t] = -1; }

                // Trilinear lookup along ray
                for (int k = 0; k < ks; ++k) {
                    double sm = s_mid[k];
                    double x = pd0 + sm * dx;
                    double y = pd1 + sm * dy;
                    double z = pd2 + sm * dz;
                    double r = std::sqrt(x*x + y*y + z*z);
                    double dep = 6371.0 - r;
                    if (dep < d_min || dep > d_max) {
                        for (int t = 0; t < K_tmpl; ++t) df_ray[t * ks + k] = 0.0f;
                        continue;
                    }
                    double cz = z / r;
                    if (cz > 1.0) cz = 1.0; else if (cz < -1.0) cz = -1.0;
                    double la = std::asin(cz) * RAD2DEG;
                    double lo = std::atan2(y, x) * RAD2DEG;

                    int iz0;
                    double wz;
                    if (uniform_depth) {
                        double fz = (dep - d_min) / dd;
                        iz0 = (int)std::floor(fz);
                        if (iz0 < 0) iz0 = 0; else if (iz0 > nz - 2) iz0 = nz - 2;
                        wz = fz - iz0;
                        if (wz < 0.0) wz = 0.0; else if (wz > 1.0) wz = 1.0;
                    } else {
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
                    int iy0 = (int)std::floor(fy);
                    if (iy0 < 0) iy0 = 0; else if (iy0 > nlat - 2) iy0 = nlat - 2;
                    double wy = fy - iy0;
                    if (wy < 0.0) wy = 0.0; else if (wy > 1.0) wy = 1.0;

                    double fx = (lo - lon0) / dlon;
                    int ix0 = (int)std::floor(fx);
                    if (ix0 < 0) ix0 = 0; else if (ix0 > nlon - 2) ix0 = nlon - 2;
                    double wx = fx - ix0;
                    if (wx < 0.0) wx = 0.0; else if (wx > 1.0) wx = 1.0;

                    int base = iz0 * stride_z + iy0 * stride_y + ix0;
                    float omz = (float)(1.0 - wz), wzf = (float)wz;
                    float omy = (float)(1.0 - wy), wyf = (float)wy;
                    float omx = (float)(1.0 - wx), wxf = (float)wx;
                    float w000 = omz * omy * omx, w001 = omz * omy * wxf;
                    float w010 = omz * wyf * omx, w011 = omz * wyf * wxf;
                    float w100 = wzf * omy * omx, w101 = wzf * omy * wxf;
                    float w110 = wzf * wyf * omx, w111 = wzf * wyf * wxf;

                    for (int t = 0; t < K_tmpl; ++t) {
                        const float* Tk = T_flat + t * t_stride;
                        float val = w000 * Tk[base]
                                  + w001 * Tk[base + 1]
                                  + w010 * Tk[base + stride_y]
                                  + w011 * Tk[base + stride_y + 1]
                                  + w100 * Tk[base + stride_z]
                                  + w101 * Tk[base + stride_z + 1]
                                  + w110 * Tk[base + stride_z + stride_y]
                                  + w111 * Tk[base + stride_z + stride_y + 1];
                        df_ray[t * ks + k] = val;
                        if (std::fabs(val) >= 1e-6f) {
                            if (k < k_first[t]) k_first[t] = k;
                            k_last[t] = k;
                        }
                    }
                }

                // Exact propagation for each active template
                for (int t = 0; t < K_tmpl; ++t) {
                    int k0 = k_first[t], k1 = k_last[t];
                    if (k1 < k0) continue;
                    const float* df_row = df_ray + t * ks;

                    for (int nb = 0; nb < 2; ++nb) {
                        double sgn = (nb == 0) ? 1.0 : -1.0;
                        for (int ie = ie_start; ie < ie_end; ++ie) {
                            double h00_vac = h00_v[nb][ie];
                            double h11     = h11_v[nb][ie];
                            double h22     = h22_v[nb][ie];
                            double h01r    = h01r_v[nb][ie], h01i = h01i_v[nb][ie];
                            double h02r    = h02r_v[nb][ie], h02i = h02i_v[nb][ie];
                            double h12r    = h12r_v[nb][ie], h12i = h12i_v[nb][ie];
                            double n01     = n01_v[nb][ie], n02 = n02_v[nb][ie], n12 = n12_v[nb][ie];
                            double two_n   = two_n_v[nb][ie];
                            double two_rp  = two_rp_v[nb][ie];

                            const double* f0r = F_r + (((int64_t)nb * ks + k0) * 30 + ie) * 9;
                            const double* f0i = F_i + (((int64_t)nb * ks + k0) * 30 + ie) * 9;
                            double Mr[6], Mi[6], W1r[6], W1i[6], W2r[6], W2i[6];
                            for (int rr = 0; rr < 3; ++rr) {
                                Mr[rr*2+0] = f0r[3*rr+0]; Mi[rr*2+0] = f0i[3*rr+0];
                                Mr[rr*2+1] = f0r[3*rr+1]; Mi[rr*2+1] = f0i[3*rr+1];
                            }

                            int k = k0;
                            while (k <= k1) {
                                double df = (double)df_row[k];
                                if (std::fabs(df) < 1e-10) {
                                    int g1 = k + 1;
                                    while (g1 <= k1 && std::fabs((double)df_row[g1]) < 1e-10) ++g1;
                                    if (g1 - k >= 3) {
                                        const double* fkr = F_r + (((int64_t)nb * ks + k) * 30 + ie) * 9;
                                        const double* fki = F_i + (((int64_t)nb * ks + k) * 30 + ie) * 9;
                                        const double* fgr = F_r + (((int64_t)nb * ks + g1) * 30 + ie) * 9;
                                        const double* fgi = F_i + (((int64_t)nb * ks + g1) * 30 + ie) * 9;
                                        matmul_3x3_dag_3x2(fkr, fki, Mr, Mi, W1r, W1i);
                                        matmul_3x3_3x2(fgr, fgi, W1r, W1i, Mr, Mi);
                                        k = g1;
                                        continue;
                                    } else {
                                        for (; k < g1; ++k) {
                                            const double* ur = U0_r + (((int64_t)nb * ks + k) * 30 + ie) * 9;
                                            const double* ui = U0_i + (((int64_t)nb * ks + k) * 30 + ie) * 9;
                                            matmul_3x3_3x2(ur, ui, Mr, Mi, W1r, W1i);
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
                                    double p = std::sqrt(p2);
                                    double detA = a00*a11*a22 + two_rp - a00*n12 - a11*n02 - a22*n01;
                                    double rv = 0.5 * detA / (p2 * p);
                                    if (rv < -1.0) rv = -1.0; else if (rv > 1.0) rv = 1.0;
                                    double phi = std::acos(rv) * (1.0 / 3.0);
                                    l0 = m + 2.0 * p * std::cos(phi);
                                    l2 = m + 2.0 * p * std::cos(phi + TWO_PI_3);
                                    l1 = 3.0 * m - l0 - l2;
                                    if (l0 > l1) std::swap(l0, l1);
                                    if (l1 > l2) std::swap(l1, l2);
                                    if (l0 > l1) std::swap(l0, l1);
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

                                for (int i = 0; i < 6; ++i) {
                                    double nr = (c0r*Mr[i] - c0i*Mi[i]) + (c1r*W1r[i] - c1i*W1i[i]) + (c2r*W2r[i] - c2i*W2i[i]);
                                    double ni = (c0r*Mi[i] + c0i*Mr[i]) + (c1r*W1i[i] + c1i*W1r[i]) + (c2r*W2i[i] + c2i*W2r[i]);
                                    Mr[i] = nr; Mi[i] = ni;
                                }
                                ++k;
                            }

                            const double* br = B_r + (((int64_t)nb * ks + k1) * 30 + ie) * 9;
                            const double* bi = B_i + (((int64_t)nb * ks + k1) * 30 + ie) * 9;
                            const double* p0 = P0_sub + (nb * 30 + ie) * 4;
                            double* out = dP_iz + (((((int64_t)b * K_tmpl + t) * 12 + ip) * 30 + ie) * 2 + nb) * 4;

                            for (int beta = 0; beta < 2; ++beta) {
                                double b0r = br[3*beta+0], b0i = bi[3*beta+0];
                                double b1r = br[3*beta+1], b1i = bi[3*beta+1];
                                double b2r = br[3*beta+2], b2i = bi[3*beta+2];
                                for (int alpha = 0; alpha < 2; ++alpha) {
                                    double sr = (b0r*Mr[0*2+alpha] - b0i*Mi[0*2+alpha])
                                              + (b1r*Mr[1*2+alpha] - b1i*Mi[1*2+alpha])
                                              + (b2r*Mr[2*2+alpha] - b2i*Mi[2*2+alpha]);
                                    double si = (b0r*Mi[0*2+alpha] + b0i*Mr[0*2+alpha])
                                              + (b1r*Mi[1*2+alpha] + b1i*Mr[1*2+alpha])
                                              + (b2r*Mi[2*2+alpha] + b2i*Mr[2*2+alpha]);
                                    double prob = sr*sr + si*si;
                                    out[2*alpha + beta] += w_dir * (prob - p0[2*alpha + beta]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

} // extern "C"
