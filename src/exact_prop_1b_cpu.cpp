// OpenMP three-flavor propagation with trilinear density sampling shared across energies.
// The quadratic layer approximation uses coefficients tabulated in scan_1b.py.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <omp.h>

static constexpr int TILE = 6; // 162 = 27 * 6, exact multiple, fits in SIMD registers

extern "C" {

void eval_node_1b_cpu(
    int B,
    int ks,
    int K_tmpl,
    int n_e,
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
    const double* __restrict__ U0_r,     // [2, ks, 9, n_e]
    const double* __restrict__ U0_i,     // [2, ks, 9, n_e]
    const double* __restrict__ D1_r,     // [2, ks, 9, n_e]
    const double* __restrict__ D1_i,     // [2, ks, 9, n_e]
    const float*  __restrict__ D2_r,     // [2, ks, 9, n_e]
    const float*  __restrict__ D2_i,     // [2, ks, 9, n_e]
    const double* __restrict__ F_r,      // [2, ks, 9, n_e]
    const double* __restrict__ F_i,      // [2, ks, 9, n_e]
    const double* __restrict__ B_r,      // [2, ks, 9, n_e]
    const double* __restrict__ B_i,      // [2, ks, 9, n_e]
    const double* __restrict__ P0_sub,   // [2, 4, n_e]
    int nz, int nlat, int nlon,
    int uniform_depth,
    double d_min, double d_max, double dd,
    const double* __restrict__ depth_arr,
    double lat0, double dlat,
    double lon0, double dlon,
    const float* __restrict__ T_flat,    // [K_tmpl, nz*nlat*nlon]
    double* __restrict__ dP_iz           // [B, K_tmpl, 12, n_e, 2, 4]
) {
    const int stride_z = nlat * nlon;
    const int stride_y = nlon;
    const int64_t t_stride = (int64_t)nz * nlat * nlon;
    const double RAD2DEG = 57.295779513082320876;
    const int64_t mat_stride = (int64_t)9 * n_e;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < B; ++b) {
        double pd0 = P_det[3*b+0], pd1 = P_det[3*b+1], pd2 = P_det[3*b+2];
        double u0 = up[3*b+0], u1 = up[3*b+1], u2 = up[3*b+2];
        double e0 = east[3*b+0], e1 = east[3*b+1], e2 = east[3*b+2];
        double n0 = north[3*b+0], n1 = north[3*b+1], n2 = north[3*b+2];

        float df_ray[8 * 1024]; // K_tmpl <= 8, ks <= 1024

        for (int ip = 0; ip < 12; ++ip) {
            for (int isub = 0; isub < 16; ++isub) {
                int r_idx = ip * 16 + isub;
                double sp = sin_ph[r_idx], cp_ = cos_ph[r_idx];
                double dx = sinT * (cp_ * n0 + sp * e0) - cosT * u0;
                double dy = sinT * (cp_ * n1 + sp * e1) - cosT * u1;
                double dz = sinT * (cp_ * n2 + sp * e2) - cosT * u2;

                int k_first[8], k_last[8];
                for (int t = 0; t < K_tmpl; ++t) { k_first[t] = ks; k_last[t] = -1; }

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
                        const float* tp = T_flat + t * t_stride + base;
                        float val = w000 * tp[0] + w001 * tp[1]
                                  + w010 * tp[stride_y] + w011 * tp[stride_y + 1]
                                  + w100 * tp[stride_z] + w101 * tp[stride_z + 1]
                                  + w110 * tp[stride_z + stride_y] + w111 * tp[stride_z + stride_y + 1];
                        df_ray[t * ks + k] = val;
                        if (std::fabs(val) >= 1e-6f) {
                            if (k < k_first[t]) k_first[t] = k;
                            k_last[t] = k;
                        }
                    }
                }

                for (int t = 0; t < K_tmpl; ++t) {
                    int k0 = k_first[t];
                    int k1 = k_last[t];
                    if (k1 < k0) continue;
                    const float* df_row = df_ray + t * ks;
                    double* out_ray = dP_iz + (((int64_t)b * K_tmpl + t) * 12 + ip) * n_e * 8;

                    for (int nb = 0; nb < 2; ++nb) {
                        const int64_t nb_off = (int64_t)nb * ks * mat_stride;
                        const double* p0_nb = P0_sub + (int64_t)nb * 4 * n_e;

                        for (int ie0 = 0; ie0 < n_e; ie0 += TILE) {
                            const int n_loc = (ie0 + TILE <= n_e) ? TILE : (n_e - ie0);
                            double Mr[6][TILE], Mi[6][TILE];
                            double Tr[6][TILE], Ti[6][TILE];

                            // Initialize M = F[nb, k0, :, :2, ie]
                            const int64_t f0_off = nb_off + (int64_t)k0 * mat_stride;
                            for (int r = 0; r < 3; ++r) {
                                for (int c = 0; c < 2; ++c) {
                                    const double* fr = F_r + f0_off + (int64_t)(3*r + c) * n_e + ie0;
                                    const double* fi = F_i + f0_off + (int64_t)(3*r + c) * n_e + ie0;
                                    #pragma omp simd
                                    for (int j = 0; j < n_loc; ++j) {
                                        Mr[r*2 + c][j] = fr[j];
                                        Mi[r*2 + c][j] = fi[j];
                                    }
                                }
                            }

                            int k = k0;
                            while (k <= k1) {
                                double df = (double)df_row[k];
                                if (std::fabs(df) < 1e-10) {
                                    int g1 = k + 1;
                                    while (g1 <= k1 && std::fabs((double)df_row[g1]) < 1e-10) ++g1;
                                    if (g1 - k >= 3) {
                                        // M = F[g1] @ F[k]^dag @ M
                                        const int64_t fk_off = nb_off + (int64_t)k * mat_stride;
                                        const int64_t fg_off = nb_off + (int64_t)g1 * mat_stride;
                                        for (int i = 0; i < 3; ++i) {
                                            const double* a0r = F_r + fk_off + (int64_t)(0*3 + i) * n_e + ie0;
                                            const double* a0i = F_i + fk_off + (int64_t)(0*3 + i) * n_e + ie0;
                                            const double* a1r = F_r + fk_off + (int64_t)(1*3 + i) * n_e + ie0;
                                            const double* a1i = F_i + fk_off + (int64_t)(1*3 + i) * n_e + ie0;
                                            const double* a2r = F_r + fk_off + (int64_t)(2*3 + i) * n_e + ie0;
                                            const double* a2i = F_i + fk_off + (int64_t)(2*3 + i) * n_e + ie0;
                                            for (int c = 0; c < 2; ++c) {
                                                #pragma omp simd
                                                for (int j = 0; j < n_loc; ++j) {
                                                    Tr[i*2+c][j] = (a0r[j]*Mr[0*2+c][j] + a0i[j]*Mi[0*2+c][j])
                                                                 + (a1r[j]*Mr[1*2+c][j] + a1i[j]*Mi[1*2+c][j])
                                                                 + (a2r[j]*Mr[2*2+c][j] + a2i[j]*Mi[2*2+c][j]);
                                                    Ti[i*2+c][j] = (a0r[j]*Mi[0*2+c][j] - a0i[j]*Mr[0*2+c][j])
                                                                 + (a1r[j]*Mi[1*2+c][j] - a1i[j]*Mr[1*2+c][j])
                                                                 + (a2r[j]*Mi[2*2+c][j] - a2i[j]*Mr[2*2+c][j]);
                                                }
                                            }
                                        }
                                        for (int i = 0; i < 3; ++i) {
                                            const double* a0r = F_r + fg_off + (int64_t)(3*i + 0) * n_e + ie0;
                                            const double* a0i = F_i + fg_off + (int64_t)(3*i + 0) * n_e + ie0;
                                            const double* a1r = F_r + fg_off + (int64_t)(3*i + 1) * n_e + ie0;
                                            const double* a1i = F_i + fg_off + (int64_t)(3*i + 1) * n_e + ie0;
                                            const double* a2r = F_r + fg_off + (int64_t)(3*i + 2) * n_e + ie0;
                                            const double* a2i = F_i + fg_off + (int64_t)(3*i + 2) * n_e + ie0;
                                            for (int c = 0; c < 2; ++c) {
                                                #pragma omp simd
                                                for (int j = 0; j < n_loc; ++j) {
                                                    Mr[i*2+c][j] = (a0r[j]*Tr[0*2+c][j] - a0i[j]*Ti[0*2+c][j])
                                                                 + (a1r[j]*Tr[1*2+c][j] - a1i[j]*Ti[1*2+c][j])
                                                                 + (a2r[j]*Tr[2*2+c][j] - a2i[j]*Ti[2*2+c][j]);
                                                    Mi[i*2+c][j] = (a0r[j]*Ti[0*2+c][j] + a0i[j]*Tr[0*2+c][j])
                                                                 + (a1r[j]*Ti[1*2+c][j] + a1i[j]*Tr[1*2+c][j])
                                                                 + (a2r[j]*Ti[2*2+c][j] + a2i[j]*Tr[2*2+c][j]);
                                                }
                                            }
                                        }
                                        k = g1;
                                        continue;
                                    } else {
                                        for (; k < g1; ++k) {
                                            const int64_t uk_off = nb_off + (int64_t)k * mat_stride;
                                            for (int i = 0; i < 3; ++i) {
                                                const double* a0r = U0_r + uk_off + (int64_t)(3*i + 0) * n_e + ie0;
                                                const double* a0i = U0_i + uk_off + (int64_t)(3*i + 0) * n_e + ie0;
                                                const double* a1r = U0_r + uk_off + (int64_t)(3*i + 1) * n_e + ie0;
                                                const double* a1i = U0_i + uk_off + (int64_t)(3*i + 1) * n_e + ie0;
                                                const double* a2r = U0_r + uk_off + (int64_t)(3*i + 2) * n_e + ie0;
                                                const double* a2i = U0_i + uk_off + (int64_t)(3*i + 2) * n_e + ie0;
                                                for (int c = 0; c < 2; ++c) {
                                                    #pragma omp simd
                                                    for (int j = 0; j < n_loc; ++j) {
                                                        Tr[i*2+c][j] = (a0r[j]*Mr[0*2+c][j] - a0i[j]*Mi[0*2+c][j])
                                                                     + (a1r[j]*Mr[1*2+c][j] - a1i[j]*Mi[1*2+c][j])
                                                                     + (a2r[j]*Mr[2*2+c][j] - a2i[j]*Mi[2*2+c][j]);
                                                        Ti[i*2+c][j] = (a0r[j]*Mi[0*2+c][j] + a0i[j]*Mr[0*2+c][j])
                                                                     + (a1r[j]*Mi[1*2+c][j] + a1i[j]*Mr[1*2+c][j])
                                                                     + (a2r[j]*Mi[2*2+c][j] + a2i[j]*Mr[2*2+c][j]);
                                                    }
                                                }
                                            }
                                            for (int i = 0; i < 6; ++i) {
                                                #pragma omp simd
                                                for (int j = 0; j < n_loc; ++j) { Mr[i][j] = Tr[i][j]; Mi[i][j] = Ti[i][j]; }
                                            }
                                        }
                                        continue;
                                    }
                                }

                                // Perturbed segment: A = U0 + df * (D1 + df * D2), M = A @ M
                                const int64_t uk_off = nb_off + (int64_t)k * mat_stride;
                                for (int i = 0; i < 3; ++i) {
                                    const int64_t o0 = uk_off + (int64_t)(3*i + 0) * n_e + ie0;
                                    const int64_t o1 = uk_off + (int64_t)(3*i + 1) * n_e + ie0;
                                    const int64_t o2 = uk_off + (int64_t)(3*i + 2) * n_e + ie0;
                                    double a0r[TILE], a0i[TILE], a1r[TILE], a1i[TILE], a2r[TILE], a2i[TILE];
                                    #pragma omp simd
                                    for (int j = 0; j < n_loc; ++j) {
                                        a0r[j] = U0_r[o0+j] + df * (D1_r[o0+j] + df * (double)D2_r[o0+j]);
                                        a0i[j] = U0_i[o0+j] + df * (D1_i[o0+j] + df * (double)D2_i[o0+j]);
                                        a1r[j] = U0_r[o1+j] + df * (D1_r[o1+j] + df * (double)D2_r[o1+j]);
                                        a1i[j] = U0_i[o1+j] + df * (D1_i[o1+j] + df * (double)D2_i[o1+j]);
                                        a2r[j] = U0_r[o2+j] + df * (D1_r[o2+j] + df * (double)D2_r[o2+j]);
                                        a2i[j] = U0_i[o2+j] + df * (D1_i[o2+j] + df * (double)D2_i[o2+j]);
                                    }
                                    for (int c = 0; c < 2; ++c) {
                                        #pragma omp simd
                                        for (int j = 0; j < n_loc; ++j) {
                                            Tr[i*2+c][j] = (a0r[j]*Mr[0*2+c][j] - a0i[j]*Mi[0*2+c][j])
                                                         + (a1r[j]*Mr[1*2+c][j] - a1i[j]*Mi[1*2+c][j])
                                                         + (a2r[j]*Mr[2*2+c][j] - a2i[j]*Mi[2*2+c][j]);
                                            Ti[i*2+c][j] = (a0r[j]*Mi[0*2+c][j] + a0i[j]*Mr[0*2+c][j])
                                                         + (a1r[j]*Mi[1*2+c][j] + a1i[j]*Mr[1*2+c][j])
                                                         + (a2r[j]*Mi[2*2+c][j] + a2i[j]*Mr[2*2+c][j]);
                                        }
                                    }
                                }
                                for (int i = 0; i < 6; ++i) {
                                    #pragma omp simd
                                    for (int j = 0; j < n_loc; ++j) { Mr[i][j] = Tr[i][j]; Mi[i][j] = Ti[i][j]; }
                                }
                                ++k;
                            }

                            // Project with B[nb, k1, :2, :, ie] and accumulate w_dir * (prob - P0)
                            const int64_t b1_off = nb_off + (int64_t)k1 * mat_stride;
                            for (int beta = 0; beta < 2; ++beta) {
                                const double* b0r = B_r + b1_off + (int64_t)(3*beta + 0) * n_e + ie0;
                                const double* b0i = B_i + b1_off + (int64_t)(3*beta + 0) * n_e + ie0;
                                const double* b1r = B_r + b1_off + (int64_t)(3*beta + 1) * n_e + ie0;
                                const double* b1i = B_i + b1_off + (int64_t)(3*beta + 1) * n_e + ie0;
                                const double* b2r = B_r + b1_off + (int64_t)(3*beta + 2) * n_e + ie0;
                                const double* b2i = B_i + b1_off + (int64_t)(3*beta + 2) * n_e + ie0;
                                for (int alpha = 0; alpha < 2; ++alpha) {
                                    const int ab = 2 * alpha + beta;
                                    const double* p0p = p0_nb + (int64_t)ab * n_e + ie0;
                                    for (int j = 0; j < n_loc; ++j) {
                                        double sr = (b0r[j]*Mr[0*2+alpha][j] - b0i[j]*Mi[0*2+alpha][j])
                                                  + (b1r[j]*Mr[1*2+alpha][j] - b1i[j]*Mi[1*2+alpha][j])
                                                  + (b2r[j]*Mr[2*2+alpha][j] - b2i[j]*Mi[2*2+alpha][j]);
                                        double si = (b0r[j]*Mi[0*2+alpha][j] + b0i[j]*Mr[0*2+alpha][j])
                                                  + (b1r[j]*Mi[1*2+alpha][j] + b1i[j]*Mr[1*2+alpha][j])
                                                  + (b2r[j]*Mi[2*2+alpha][j] + b2i[j]*Mr[2*2+alpha][j]);
                                        double prob = sr*sr + si*si;
                                        out_ray[((ie0 + j) * 2 + nb) * 4 + ab] += w_dir * (prob - p0p[j]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

}
