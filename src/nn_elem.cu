/* CUDA ops: elem section of the former nn.cu */
#include "nn_common.cuh"
#include "phase_grad.h"

__global__ void gn_finalize_k(const double *sums, int NG, size_t len, float eps, float *mean, float *rstd) {
    int ng = blockIdx.x * blockDim.x + threadIdx.x;
    if (ng >= NG) return;
    double m = gn_acc_get(sums, 2 * ng) / (double)len, v = gn_acc_get(sums, 2 * ng + 1) / (double)len - m * m;   /* (fixed-point sums: src/gnacc.cuh) */
    mean[ng] = (float)m;
    rstd[ng] = (float)(1.0 / sqrt((v > 0 ? v : 0) + (double)eps));
}
double *gn_dsums(size_t n) {   /* small persistent device scratch for the double sums, per device; sized in GroupNorm sum slots (GN_SLOT_BYTES >= a double) */
    static double *buf[10]; static size_t cap[10];
    int d = zs_slot();   /* (both split halves on one GPU: per half) */
    if (n > cap[d]) { if (buf[d]) cudaFree(buf[d]); { const cudaError_t e = cudaMalloc(&buf[d], n * GN_SLOT_BYTES); if (e != cudaSuccess) { int dv = -1; cudaGetDevice(&dv); fprintf(stderr, "gn_dsums: cudaMalloc %zu slots failed on slot %d (device %d): %s\n", n, d, dv, cudaGetErrorString(e)); abort(); } } cap[d] = n; }
    return buf[d];
}
/* --split z: the GroupNorm sum slots of both GPUs added (zs_reduce adds doubles across the GPUs: the slots go through doubles and back, exactly
   representable both ways for sums of float partials; the same on both GPUs, so both finalize the same statistics) */
__global__ void gn_slot2d_k(const double *s, double *d, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) d[i] = gn_acc_get(s, i); }
__global__ void gn_d2slot_k(const double *d, double *s, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) gn_acc_set(s, i, d[i]); }
void gn_zs_reduce(double *sums, int n) {
    if (!zs_on()) return;
    static double *buf[10]; static int cap[10]; const int d = zs_slot();
    if (n > cap[d]) { if (buf[d]) cudaFree(buf[d]); if (cudaMalloc(&buf[d], (size_t)n * sizeof(double)) != cudaSuccess) { fprintf(stderr, "gn_zs_reduce: no device memory\n"); abort(); } cap[d] = n; }
    gn_slot2d_k<<<nblk(n, 128), 128>>>(sums, buf[d], n);
    zs_reduce(buf[d], n);
    gn_d2slot_k<<<nblk(n, 128), 128>>>(buf[d], sums, n);
}
extern "C" void nn_gn_fwd(const float *x, shape5 s, int G, float eps, const float *gamma, const float *beta, float *y, float *mean, float *rstd) {
    if (G > s.c) G = s.c;
    size_t S = shape_spatial(s);
    int NG = s.n * G;
    double *sums = gn_dsums((size_t)2 * NG);
    cudaMemsetAsync(sums, 0, (size_t)2 * NG * GN_SLOT_BYTES);
    gn_sums_k<<<dim3(NG, KSLAB), 256>>>(x, s.c, G, S, sums);
    gn_finalize_k<<<nblk(NG, 128), 128>>>(sums, NG, (size_t)(s.c / G) * S, eps, mean, rstd);
    size_t n = shape_numel(s);
    if (y) gn_apply_k<0, float, float><<<dim3(s.n * s.c, KSLAB), 256>>>(x, gamma, beta, mean, rstd, y, s.c, G, S);   /* y == nullptr: statistics only */
    KCHECK();
}
/* the statistics of samples [n0, n0 + cnt) only (MX storage), bit for bit those of one nn_gn_stats over all s.n samples (the same
   blocks and per-block float sums): the level-0 slab stream computes each slab's statistics -- a pseudo-sample of the [slabs] shape --
   as soon as its planes are written */
extern "C" int nn_gn_stats_n(const float *x, shape5 s, int G, float eps, float *mean, float *rstd, int n0, int cnt) {
    if (G > s.c) G = s.c;
    if (!ISMX(x) || zs_on() || n0 < 0 || cnt < 1 || n0 + cnt > s.n) return -1;
    const size_t S = shape_spatial(s);
    const int NG = cnt * G;
    double *sums = gn_dsums((size_t)2 * s.n * G);
    cudaMemsetAsync(gn_slot(sums, (size_t)2 * n0 * G), 0, (size_t)2 * NG * GN_SLOT_BYTES);
    if (lp_gn_sums_mx_n(x, MXDT(x), s.n, s.c, G, S, sums, 0, S, n0, cnt)) return -1;
    gn_finalize_k<<<nblk(NG, 128), 128>>>(gn_slot(sums, (size_t)2 * n0 * G), NG, (size_t)(s.c / G) * S, eps, mean + (size_t)n0 * G, rstd + (size_t)n0 * G);
    KCHECK();
    return 0;
}
extern "C" int nn_gn_stats(const float *x, shape5 s, int G, float eps, float *mean, float *rstd) {
    if (G > s.c) G = s.c;
    size_t S = shape_spatial(s);
    int NG = s.n * G;
    double *sums = gn_dsums((size_t)2 * NG);
    cudaMemsetAsync(sums, 0, (size_t)2 * NG * GN_SLOT_BYTES);
    int zlo, zhi; zs_range(s.d, &zlo, &zhi);
    const size_t v0 = (size_t)zlo * s.h * s.w, v1 = (size_t)(s.d - zhi) * s.h * s.w;
    if (ISMX(x)) {   /* MX storage: statistics of the dequantised values */
        if (lp_gn_sums_mx(x, MXDT(x), s.n, s.c, G, S, sums, v0, v1)) return -1;
        gn_zs_reduce(sums, 2 * NG);
        gn_finalize_k<<<nblk(NG, 128), 128>>>(sums, NG, zs_len((size_t)(s.c / G) * S, s.d), eps, mean, rstd);
        KCHECK();
        return 0;
    }
    if (ABF && g_h16) gn_sums_k<f16><<<dim3(NG, KSLAB), 256>>>((const f16 *)x, s.c, G, S, sums, v0, v1);
    else if (ABF) gn_sums_k<bf16><<<dim3(NG, KSLAB), 256>>>((const bf16 *)x, s.c, G, S, sums, v0, v1);
    else gn_sums_k<float><<<dim3(NG, KSLAB), 256>>>(x, s.c, G, S, sums, v0, v1);
    gn_zs_reduce(sums, 2 * NG);
    gn_finalize_k<<<nblk(NG, 128), 128>>>(sums, NG, zs_len((size_t)(s.c / G) * S, s.d), eps, mean, rstd);
    KCHECK();
    return 0;
}
extern "C" void nn_gn_fwd_silu(const float *x, shape5 s, int G, float eps, const float *gamma, const float *beta, float *y, float *mean, float *rstd) {
    if (G > s.c) G = s.c;
    size_t S = shape_spatial(s);
    int NG = s.n * G;
    double *sums = gn_dsums((size_t)2 * NG);
    cudaMemsetAsync(sums, 0, (size_t)2 * NG * GN_SLOT_BYTES);
    gn_sums_k<<<dim3(NG, KSLAB), 256>>>(x, s.c, G, S, sums);
    gn_finalize_k<<<nblk(NG, 128), 128>>>(sums, NG, (size_t)(s.c / G) * S, eps, mean, rstd);
    size_t n = shape_numel(s);
    gn_apply_k<1, float, float><<<dim3(s.n * s.c, KSLAB), 256>>>(x, gamma, beta, mean, rstd, y, s.c, G, S);
    KCHECK();
}
extern "C" void nn_gn_apply_silu(const float *x, shape5 s, int G, const float *gamma, const float *beta, const float *mean, const float *rstd, float *g, float *sil) {
    if (G > s.c) G = s.c;
    size_t n = shape_numel(s), S = shape_spatial(s);
    gn_apply_k<0, float, float><<<dim3(s.n * s.c, KSLAB), 256>>>(x, gamma, beta, mean, rstd, g, s.c, G, S);
    silu_f_k<<<nblk(n, 256), 256>>>(g, sil, n);
    KCHECK();
}
__global__ void gn_bwd_stats_k(const float *x, const float *gy, const float *mean, const float *rstd, int C, int G, size_t S, double *ds) {
    int nc = blockIdx.x, slab = blockIdx.y, n = nc / C, c = nc % C, cpg = C / G, ng = n * G + c / cpg;
    const float *xp = x + (size_t)nc * S, *gp = gy + (size_t)nc * S;
    float m = mean[ng], r = rstd[ng];
    size_t per = (S + KSLAB - 1) / KSLAB, lo = (size_t)slab * per, hi = lo + per < S ? lo + per : S;
    double s1 = 0, s2 = 0;
    for (size_t i = lo + threadIdx.x; i < hi; i += blockDim.x) { double g = gp[i]; s1 += g; s2 += g * ((xp[i] - m) * r); }
    __shared__ double r1[256], r2[256];
    r1[threadIdx.x] = s1; r2[threadIdx.x] = s2;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (threadIdx.x < o) { r1[threadIdx.x] += r1[threadIdx.x + o]; r2[threadIdx.x] += r2[threadIdx.x + o]; } __syncthreads(); }
    if (threadIdx.x == 0) { atomicAdd(&ds[2 * nc], r1[0]); atomicAdd(&ds[2 * nc + 1], r2[0]); }
}
__global__ void d2f_k(const double *d, float *f, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) f[i] = (float)d[i]; }
__global__ void gn_bwd_apply_k(const float *x, const float *gy, const float *gamma, const float *mean, const float *rstd, const float *st,
                               float *gx, int N, int C, int G, size_t S, float f) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * C * S) return;
    int c = (int)((i / S) % C), n = (int)(i / (S * C)), cpg = C / G, g = c / cpg, ng = n * G + g;
    /* group sums of gxhat = gy*gamma and gxhat*xhat */
    float a = 0.f, b = 0.f;
    for (int cc = g * cpg; cc < (g + 1) * cpg; cc++) { a += st[2 * (n * C + cc)] * gamma[cc]; b += st[2 * (n * C + cc) + 1] * gamma[cc]; }
    float len = (float)cpg * (float)S;
    a *= f; b *= f;   /* f 0: constant statistics (nn_set_gn_const) */
    float xhat = (x[i] - mean[ng]) * rstd[ng];
    float gxhat = gy[i] * gamma[c];
    gx[i] = rstd[ng] * (gxhat - a / len - xhat * b / len);
}
__global__ void gn_param_grad_k2(const float *st, float *ggamma, float *gbeta, int N, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float sg = 0.f, sb = 0.f;
    for (int n = 0; n < N; n++) { sb += st[2 * (n * C + c)]; sg += st[2 * (n * C + c) + 1]; }
    ggamma[c] += sg;
    gbeta[c] += sb;
}
__global__ void gn_param_grad_k(const float *st, float *ggamma, float *gbeta, int N, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float sg = 0.f, sb = 0.f;
    for (int n = 0; n < N; n++) { sb += st[2 * (n * C + c)]; sg += st[2 * (n * C + c) + 1]; }
    ggamma[c] += sg;
    gbeta[c] += sb;
}
extern "C" size_t nn_gn_scratch(shape5 s) { return (size_t)4 * s.n * s.c * sizeof(float); }
extern "C" void nn_gn_apply(const float *x, shape5 s, int G, const float *gamma, const float *beta, const float *mean, const float *rstd, float *y) {
    if (G > s.c) G = s.c;
    size_t n = shape_numel(s);
    gn_apply_k<0, float, float><<<dim3(s.n * s.c, KSLAB), 256>>>(x, gamma, beta, mean, rstd, y, s.c, G, shape_spatial(s));
    KCHECK();
}
extern "C" void nn_gn_bwd(const float *x, shape5 s, int G, const float *gamma, const float *mean, const float *rstd, const float *gy,
                          float *gx, float *ggamma, float *gbeta, float *scratch) {
    if (G > s.c) G = s.c;
    size_t S = shape_spatial(s);
    int NC = s.n * s.c;
    double *ds = gn_dsums((size_t)2 * NC);
    cudaMemsetAsync(ds, 0, (size_t)2 * NC * sizeof(double));
    gn_bwd_stats_k<<<dim3(NC, KSLAB), 256>>>(x, gy, mean, rstd, s.c, G, S, ds);
    d2f_k<<<nblk(2 * NC, 128), 128>>>(ds, scratch, 2 * NC);
    size_t n = shape_numel(s);
    gn_bwd_apply_k<<<nblk(n, 256), 256>>>(x, gy, gamma, mean, rstd, scratch, gx, s.n, s.c, G, S, g_gn_const ? 0.f : 1.f);
    gn_param_grad_k<<<nblk(s.c, 128), 128>>>(scratch, ggamma, gbeta, s.n, s.c);
    KCHECK();
}
__global__ void silu_f_k(const float *x, float *y, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; y[i] = v / (1.f + expf(-v)); }
}
__global__ void silu_b_k(const float *x, const float *gy, float *gx, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i], s = 1.f / (1.f + expf(-v)); gx[i] = gy[i] * (s * (1.f + v * (1.f - s))); }
}
__global__ void axpy_k(float *y, float a, const float *x, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) y[i] += a * x[i]; }
__global__ void scale_k(float *y, float a, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) y[i] *= a; }
__global__ void u8f_k(const uint8_t *x, float s, float *y, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] * s; }
__global__ void sigm_k(const float *x, float *y, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) y[i] = 1.f / (1.f + expf(-x[i])); }
extern "C" void nn_silu_fwd(const float *x, size_t n, float *y) { silu_f_k<<<nblk(n, 256), 256>>>(x, y, n); KCHECK(); }
extern "C" void nn_silu_bwd(const float *x, const float *gy, size_t n, float *gx) { silu_b_k<<<nblk(n, 256), 256>>>(x, gy, gx, n); KCHECK(); }
extern "C" void nn_axpy(float *y, float a, const float *x, size_t n) { axpy_k<<<nblk(n, 256), 256>>>(y, a, x, n); KCHECK(); }
extern "C" void nn_scale(float *y, float a, size_t n) { scale_k<<<nblk(n, 256), 256>>>(y, a, n); KCHECK(); }
extern "C" void nn_u8_to_f32(const uint8_t *x, size_t n, float scale, float *y) { u8f_k<<<nblk(n, 256), 256>>>(x, scale, y, n); KCHECK(); }
extern "C" void nn_f32_to_h16(const float *x, size_t n, void *y, float scale) { if (g_h16) f2h_k<f16><<<nblk(n, 256), 256>>>(x, (f16 *)y, n, scale); else f2h_k<bf16><<<nblk(n, 256), 256>>>(x, (bf16 *)y, n, scale); KCHECK(); }
extern "C" void nn_f32_to_bf16(const float *x, size_t n, void *y) { nn_f32_to_h16(x, n, y, 1.f); }
extern "C" void nn_h16_to_mx(const void *x, shape5 s, void *y) {
    if (ISMX4(y)) lp_h16_to_mx4(x, g_h16 ? 2 : 1, s.n, s.c, shape_spatial(s), y); else lp_h16_to_mx8(x, g_h16 ? 2 : 1, s.n, s.c, shape_spatial(s), y);
    KCHECK();
}
extern "C" void nn_input_rad_aux(const void *ct16, shape5 xs, const void *rec, const void *aux, void *y) {
    if (!ISMX(y) || xs.c != (aux ? 5 : 4) || xs.h != xs.w) { fprintf(stderr, "nn_input_rad: an MX input of 4 channels (5 with the aux boxes), square planes\n"); abort(); }
    lp_input_rad(ct16, g_h16 ? 2 : 1, rec, NN_RAD_REC(xs.d), xs.n, xs.d, xs.h, y, ISMX4(y) ? 4 : 8, aux);
    KCHECK();
}
extern "C" void nn_input_rad(const void *ct16, shape5 xs, const void *rec, void *y) { nn_input_rad_aux(ct16, xs, rec, nullptr, y); }
extern "C" void nn_fakeq_w4_2d(float *w, int Co, int Ci, int T, int B) { lp_fakeq_w4(w, Co, Ci, T, B, B); KCHECK(); }
extern "C" void nn_fakeq_w4(float *w, int Co, int Ci, int T, int Bo, int Bi) { lp_fakeq_w4(w, Co, Ci, T, Bo, Bi); KCHECK(); }
extern "C" void nn_input_lat(const void *ct16, shape5 xs, const void *rec, void *y) {
    if (!ISMX(y) || xs.c != 4 || xs.h != xs.w) { fprintf(stderr, "nn_input_lat: an MX input of 4 channels, square planes\n"); abort(); }
    lp_input_lat(ct16, g_h16 ? 2 : 1, rec, NN_RAD_REC(4 * xs.d), xs.n, xs.d, xs.h, y, ISMX4(y) ? 4 : 8);
    KCHECK();
}
extern "C" void nn_input_latc(const void *ct16, shape5 xs, const void *rec, const float *bas, const float *gain, int C, float step, void *y) {
    if (!ISMX(y) || (xs.c != C + 3 && !(C + 3 == 32 && xs.c == 64)) || (C + 3 != 16 && C + 3 != 32) || xs.h != xs.w) {
        fprintf(stderr, "nn_input_latc: an MX input of C + 3 = 16 or 32 channels (or 32 + a 32-channel conditioning block), square planes\n"); abort(); }
    lp_input_latc_ct(ct16, g_h16 ? 2 : 1, rec, NN_RAD_REC(4 * xs.d), xs.n, xs.d, xs.h, bas, gain, C, step, y, ISMX4(y) ? 4 : 8, xs.c);
    KCHECK();
}
extern "C" void nn_cond_mx(void *y, shape5 xs, const void *cd, int K, int gd, int gh, int gw) {
    if (!ISMX(y) || xs.c != 64 || K < 1 || K > 32 || (cd && (gd < 1 || gh < 1 || gw < 1))) { fprintf(stderr, "nn_cond_mx: a 64-channel MX input, 1..32 conditioning planes\n"); abort(); }
    lp_cond_mx(cd, xs.n, K, xs.d, xs.h, xs.w, gd, gh, gw, y, xs.c, ISMX4(y) ? 4 : 8);
    KCHECK();
}
extern "C" void nn_auxlat_mx(const void *ct16, shape5 xs, const void *rec, const void *aux, const float *bas, const float *gain, int C, void *y) {
    if (!ISMX(y) || xs.c != 64 || C < 1 || C > 29 || xs.h != xs.w) { fprintf(stderr, "nn_auxlat_mx: a 64-channel MX latent input, C 1..29, square planes\n"); abort(); }
    lp_auxlat_mx(ct16, g_h16 ? 2 : 1, rec, NN_RAD_REC(4 * xs.d), xs.n, xs.d, xs.h, aux, bas, gain, C, y, ISMX4(y) ? 4 : 8, xs.c);
    KCHECK();
}
extern "C" void nn_auxlat_h16(void *y, shape5 xs, const void *a8, const float *bas, const float *gain, int C) {
    if (!g_h16 || xs.c != 64 || C < 1 || C > 29) { fprintf(stderr, "nn_auxlat_h16: a 64-channel fp16 latent input, C 1..29\n"); abort(); }
    lp_auxlat_h16(a8, xs.n, xs.d, xs.h, xs.w, bas, gain, C, y, xs.c);
    KCHECK();
}
extern "C" void nn_cond_h16(void *y, shape5 xs, const void *cd, int K, int gd, int gh, int gw) {
    if (!g_h16 || xs.c != 64 || K < 1 || K > 32) { fprintf(stderr, "nn_cond_h16: a 64-channel fp16 input, 1..32 conditioning planes\n"); abort(); }
    lp_cond_h16(cd, xs.n, K, xs.d, xs.h, xs.w, gd, gh, gw, y, xs.c);
    KCHECK();
}
extern "C" void nn_input_latq(const void *ct16, shape5 xs, const void *rec, int n, int cz0, int ncz, const void *cells, int stride, const float *gain, int C,
                              float step_raw, float mean, float isd, void *y) {
    if (!ISMX(y) || xs.c != C + 3 || (xs.c != 16 && xs.c != 32) || xs.h != xs.w || n < 0 || n >= xs.n || cz0 < 0 || cz0 + ncz > xs.d || stride < C + 1) {
        fprintf(stderr, "nn_input_latq: an MX input of C + 3 = 16 or 32 channels, square planes, a slab inside window n, stride >= C + 1\n"); abort(); }
    lp_input_latq(ct16, g_h16 ? 2 : 1, rec, NN_RAD_REC(4 * xs.d), xs.n, xs.d, xs.h, n, cz0, ncz, cells, stride, gain, C, step_raw, mean, isd, y, ISMX4(y) ? 4 : 8);
    KCHECK();
}
extern "C" void nn_input_rad_pack(const void *ct16, shape5 xs, const void *rec, void *y) {
    if (!ISMX(y) || xs.c != 8 || xs.h != xs.w) { fprintf(stderr, "nn_input_rad_pack: an MX input of 8 channels, square planes\n"); abort(); }
    lp_input_rad_pack(ct16, g_h16 ? 2 : 1, rec, NN_RAD_REC(2 * xs.d), xs.n, xs.d, xs.h, y, ISMX4(y) ? 4 : 8);
    KCHECK();
}
__global__ void unpack_tm_k(uint8_t *t, uint8_t *m, size_t p3, size_t n4) {   /* 4 voxels per thread (p3 % 4 == 0) */
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const size_t k = 4 * i, n = k / p3, v = k - n * p3;
    const uint32_t c = *(const uint32_t *)(m + k);
    *(uint32_t *)(t + (2 * n) * p3 + v) = (c & 0x01010101u) * 255u;
    *(uint32_t *)(t + (2 * n + 1) * p3 + v) = (c >> 1 & 0x01010101u) * 255u;
    *(uint32_t *)(m + k) = c >> 2 & 0x01010101u;
}
cudaStream_t copy_stream(void);
extern "C" void nn_unpack_tm(uint8_t *t, uint8_t *m, int nb, size_t p3, int on_copy_stream) {
    if (p3 % 4 || ((uintptr_t)t | (uintptr_t)m) % 4) { fprintf(stderr, "nn_unpack_tm: 4-byte aligned buffers, P^3 %% 4 == 0\n"); abort(); }
    const size_t n4 = (size_t)nb * p3 / 4;
    unpack_tm_k<<<nblk(n4, 256), 256, 0, on_copy_stream ? copy_stream() : 0>>>(t, m, p3, n4);
    KCHECK();
}
extern "C" void nn_f32_to_act(const float *x, shape5 s, void *y) {
    if (ISMX4(y)) { lp_f32_to_mx4(x, s.n, s.c, shape_spatial(s), y); KCHECK(); return; }
    if (ISMX(y)) { lp_f32_to_mx8(x, s.n, s.c, shape_spatial(s), y); KCHECK(); return; }
    nn_f32_to_h16(x, shape_numel(s), y, 1.f);
}
__global__ void mask24_k(const float *w, float *out, int Co, int Ci, int T) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x, ng = (size_t)Co * (Ci / 4) * T;
    if (i >= ng) return;
    int t = (int)(i % T), g4 = (int)((i / T) % (Ci / 4)), co = (int)(i / ((size_t)T * (Ci / 4)));
    size_t base = ((size_t)co * Ci + 4 * g4) * T + t;
    float v[4], a[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { v[j] = w[base + (size_t)j * T]; a[j] = fabsf(v[j]); }
    int i0 = 0; for (int j = 1; j < 4; j++) if (a[j] > a[i0]) i0 = j;
    int i1 = -1; for (int j = 0; j < 4; j++) if (j != i0 && (i1 < 0 || a[j] > a[i1])) i1 = j;
#pragma unroll
    for (int j = 0; j < 4; j++) out[base + (size_t)j * T] = (j == i0 || j == i1) ? v[j] : 0.f;
}
__global__ void srste24_k(float *g, const float *w, int Co, int Ci, int T, float lambda) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x, ng = (size_t)Co * (Ci / 4) * T;
    if (i >= ng) return;
    int t = (int)(i % T), g4 = (int)((i / T) % (Ci / 4)), co = (int)(i / ((size_t)T * (Ci / 4)));
    size_t base = ((size_t)co * Ci + 4 * g4) * T + t;
    float a[4];
#pragma unroll
    for (int j = 0; j < 4; j++) a[j] = fabsf(w[base + (size_t)j * T]);
    int i0 = 0; for (int j = 1; j < 4; j++) if (a[j] > a[i0]) i0 = j;
    int i1 = -1; for (int j = 0; j < 4; j++) if (j != i0 && (i1 < 0 || a[j] > a[i1])) i1 = j;
#pragma unroll
    for (int j = 0; j < 4; j++) if (j != i0 && j != i1) g[base + (size_t)j * T] += lambda * w[base + (size_t)j * T];
}
/* the hardware sparse fp4 patterns (src/lp_sp24conv.cu). mode 2, pair-wise 4:8: per (co, tap, 8 input channels) the 2 channel pairs of
   largest |w0| + |w1| (ties: lower index; the sparse prep's rule). mode 3, transposable 2 x 2 blocks: per (8 co, 8 ci, tap) a 4 x 4 grid of
   2 x 2 blocks (co pair a, ci pair b) keeps exactly 2 blocks in every grid row and column (max summed |w|, the first of equal sums), so
   the forward (rows co, pairs along ci) and the backward-data's flipped weights (rows ci, pairs along co) both carry mode 2's pattern.
   keep: bit 4 a + b. */
__device__ __forceinline__ unsigned keep48_(const float m[4]) {
    int i0 = m[1] > m[0] ? 1 : 0, i1 = 1 - i0;
    for (int b = 2; b < 4; b++) { if (m[b] > m[i0]) { i1 = i0; i0 = b; } else if (m[b] > m[i1]) i1 = b; }
    return (1u << i0) | (1u << i1);
}
__device__ unsigned keep22t_(const float M[4][4]) {
    const unsigned char rows[6] = {3, 5, 6, 9, 10, 12};   /* 2-of-4 column sets */
    float best = -1.f; unsigned bk = 0x5a5au;
    for (int p = 0; p < 1296; p++) {
        int q = p; unsigned k = 0; int cc[4] = {0, 0, 0, 0}; float s = 0.f; bool ok = true;
        for (int a = 0; a < 4 && ok; a++) {
            const unsigned r = rows[q % 6]; q /= 6;
            for (int b = 0; b < 4; b++) if ((r >> b) & 1u) { if (++cc[b] > 2) ok = false; s += M[a][b]; }
            k |= r << (4 * a);
        }
        if (ok && s > best) { best = s; bk = k; }
    }
    return bk;
}
/* one thread per group: mode 2 (co, ci / 8, tap), mode 3 (co / 8, ci / 8, tap). out = w masked (in place allowed); g != nullptr: the SR-STE
   term g += lambda w on the pruned weights instead (out unused) */
/* (r: the pruned weights' factor in out, 0 = pruned; aux != nullptr: aux masked in place by the same keep, out unused unless set; e2: when
   set, [0] += sum w^2, [1] += sum of the kept w^2 (double atomics; the pruning's energy report)) */
/* kb (nullptr: none): the keep bytes, one per (co, 8 input channels, tap) (bit b: channel pair b kept); kin: read them instead of the magnitude
   selection (the step's fixed mask), else written */
__global__ void mask_sp_k(const float *w, float *out, float *g, float lambda, int Co, int Ci, int T, int mode, float r, float *aux, double *e2,
                          uint8_t *kb, int kin) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const int nci = Ci / 8, nco = mode == 3 ? Co / 8 : Co;
    if (i >= (size_t)nco * nci * T) return;
    const int t = (int)(i % T), cb = (int)((i / T) % nci), ob = (int)(i / ((size_t)T * nci));
    const int nr = mode == 3 ? 8 : 1, co0 = mode == 3 ? 8 * ob : ob, ci0 = 8 * cb;
    unsigned keep[8];
    if (kb && kin) { for (int q = 0; q < nr; q++) keep[q] = kb[((size_t)(co0 + q) * nci + cb) * T + t]; }
    else if (mode == 3) {
        float M[4][4];
        for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) {
            float s = 0.f;
            for (int x = 0; x < 2; x++) for (int y = 0; y < 2; y++) s += fabsf(w[((size_t)(co0 + 2 * a + x) * Ci + ci0 + 2 * b + y) * T + t]);
            M[a][b] = s;
        }
        const unsigned k = keep22t_(M);
        for (int r = 0; r < 8; r++) keep[r] = (k >> (4 * (r >> 1))) & 15u;
    } else {
        float m[4];
        for (int b = 0; b < 4; b++) m[b] = fabsf(w[((size_t)co0 * Ci + ci0 + 2 * b) * T + t]) + fabsf(w[((size_t)co0 * Ci + ci0 + 2 * b + 1) * T + t]);
        keep[0] = keep48_(m);
    }
    if (kb && !kin) for (int q = 0; q < nr; q++) kb[((size_t)(co0 + q) * nci + cb) * T + t] = (uint8_t)keep[q];
    double ea = 0., ek = 0.;
    for (int q = 0; q < nr; q++) for (int c = 0; c < 8; c++) {
        const size_t j = ((size_t)(co0 + q) * Ci + ci0 + c) * T + t;
        const bool kp = (keep[q] >> (c >> 1)) & 1u;
        if (e2) { const double v = (double)w[j] * w[j]; ea += v; if (kp) ek += v; }
        if (aux) { if (!kp) aux[j] = 0.f; }
        if (g) { if (!kp) g[j] += lambda * w[j]; }
        else if (out) out[j] = kp ? w[j] : r != 0.f ? r * w[j] : 0.f;   /* (+0, not -0 for r 0: the masked copy bytes as before) */
    }
    if (e2) { atomicAdd(e2, ea); atomicAdd(e2 + 1, ek); }
}
__global__ void wquant_k(float *w, int Co, int Ci, int T, int bits, unsigned seed) {
    size_t nb = (size_t)Co * ((Ci + 31) / 32) * T, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= nb) return;
    int t = (int)(i % T), blk = (int)((i / T) % ((Ci + 31) / 32)), co = (int)(i / ((size_t)T * ((Ci + 31) / 32)));
    int c0 = blk * 32, c1 = c0 + 32 < Ci ? c0 + 32 : Ci;
    const float qmax = bits == 8 ? 448.f : 6.f;
    float amax = 0.f;
    for (int c = c0; c < c1; c++) amax = fmaxf(amax, fabsf(w[((size_t)co * Ci + c) * T + t]));
    if (amax == 0.f) return;
    int e = (int)ceilf(log2f(amax / qmax));
    float scale = ldexpf(1.f, e), inv = ldexpf(1.f, -e);
    for (int c = c0; c < c1; c++) {
        size_t k = ((size_t)co * Ci + c) * T + t;
        float x = w[k], a = fabsf(x) * inv;
        if (a > qmax) a = qmax;
        float sp = grid_spacing(a, bits), lo = floorf(a / sp) * sp, hi = lo + sp;
        if (hi > qmax) hi = qmax;
        float u = (float)(hash32((unsigned)k * 2654435761u ^ seed) & 0xffffff) * (1.f / 16777216.f);
        float q = (u < (a - lo) / sp) ? hi : lo;
        w[k] = copysignf(q * scale, x);
    }
}
__global__ void wq_pack_k(const float *w, unsigned char *q, unsigned char *sc, int Co, int Ci, int T, int bits, unsigned seed) {
    int nblk = (Ci + 31) / 32; size_t nb = (size_t)Co * nblk * T, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= nb) return;
    int t = (int)(i % T), blk = (int)((i / T) % nblk), co = (int)(i / ((size_t)T * nblk)), c0 = blk * 32, c1 = c0 + 32 < Ci ? c0 + 32 : Ci;
    const float qmax = bits == 8 ? 448.f : 6.f;
    float amax = 0.f;
    for (int c = c0; c < c1; c++) amax = fmaxf(amax, fabsf(w[((size_t)co * Ci + c) * T + t]));
    int e = amax > 0.f ? (int)ceilf(log2f(amax / qmax)) : -40; if (e < -40) e = -40; if (e > 60) e = 60;   /* clamp: keeps 1/scale finite; values below 2^-40 flush to 0 */
    sc[i] = (unsigned char)(e + 127);
    float inv = ldexpf(1.f, -e);
    for (int c = c0; c < c1; c++) {
        size_t k = ((size_t)co * Ci + c) * T + t; float x = w[k];
        float qv = seed ? sr_quant(fabsf(x) * inv, bits, qmax, hash32((unsigned)k * 2654435761u ^ seed)) : fminf(fabsf(x) * inv, qmax);
        if (!seed) { float sp = grid_spacing(qv, bits); qv = rintf(qv / sp) * sp; }
        wq_put(q, wq_sidx(bits, k, i, c - c0), bits, copysignf(qv, x));
    }
}
__global__ void wq_unpack_k(const unsigned char *q, const unsigned char *sc, float *w, int Co, int Ci, int T, int bits) {
    int nblk = (Ci + 31) / 32; size_t n = (size_t)Co * Ci * T, k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (k >= n) return;
    int t = (int)(k % T), ci = (int)((k / T) % Ci), co = (int)(k / ((size_t)T * Ci));
    size_t b = ((size_t)co * nblk + ci / 32) * T + t;
    w[k] = wq_get(q, wq_sidx(bits, k, b, ci % 32), bits) * ldexpf(1.f, (int)sc[b] - 127);
}
__global__ void wq_adamw_k(unsigned char *q, unsigned char *sc, unsigned char *r, unsigned char *rsc, const float *g, float *m, float *v, int Co, int Ci, int T, int bits,
                           float lr, float b1, float b2, float eps, float wd, float c1, float c2, unsigned seed) {
    int nblk = (Ci + 31) / 32; size_t nb = (size_t)Co * nblk * T, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= nb) return;
    int t = (int)(i % T), blk = (int)((i / T) % nblk), co = (int)(i / ((size_t)T * nblk)), c0 = blk * 32, cn = c0 + 32 < Ci ? c0 + 32 : Ci;
    const float qmax = bits == 8 ? 448.f : 6.f;
    float scale = ldexpf(1.f, (int)sc[i] - 127), nw[32], amax = 0.f, rs = r ? ldexpf(1.f, (int)rsc[i] - 127) : 0.f;
    for (int c = c0; c < cn; c++) {
        size_t k = ((size_t)co * Ci + c) * T + t;
        float x = wq_get(q, wq_sidx(bits, k, i, c - c0), bits) * scale + (r ? dec_e4m3(r[k]) * rs : 0.f), gi = g[k];
        float mi = m[k] = b1 * m[k] + (1.f - b1) * gi, vi = v[k] = b2 * v[k] + (1.f - b2) * gi * gi;
        x -= lr * ((mi / c1) / (sqrtf(vi / c2) + eps) + wd * x);
        nw[c - c0] = x; amax = fmaxf(amax, fabsf(x));
    }
    int e = amax > 0.f ? (int)ceilf(log2f(amax / qmax)) : -40; if (e < -40) e = -40; if (e > 60) e = 60;   /* clamp: keeps 1/scale finite; values below 2^-40 flush to 0 */
    sc[i] = (unsigned char)(e + 127);
    float inv = ldexpf(1.f, -e);
    if (r) {   /* round to nearest on the fp4 grid, residual carries the rest */
        float res[32]; size_t ks[32];
        for (int c = c0; c < cn; c++) { size_t k = ((size_t)co * Ci + c) * T + t; float x = nw[c - c0], a = fminf(fabsf(x) * inv, qmax), sp = grid_spacing(a, bits), qv = rintf(a / sp) * sp; if (qv > qmax) qv = qmax; wq_put(q, wq_sidx(bits, k, i, c - c0), bits, copysignf(qv, x)); res[c - c0] = x - copysignf(qv, x) * ldexpf(1.f, e); ks[c - c0] = k; }
        res_write(r, rsc, i, res, cn - c0, ks);
        return;
    }
    for (int c = c0; c < cn; c++) { size_t k = ((size_t)co * Ci + c) * T + t; float x = nw[c - c0]; wq_put(q, wq_sidx(bits, k, i, c - c0), bits, copysignf(sr_quant(fabsf(x) * inv, bits, qmax, hash32((unsigned)k * 2654435761u ^ seed)), x)); }
}
__global__ void wq_ema_k(unsigned char *qe, unsigned char *sce, unsigned char *re, unsigned char *rsce, const unsigned char *qp, const unsigned char *scp, const unsigned char *rp, const unsigned char *rscp, int Co, int Ci, int T, int bits, float d, unsigned seed) {
    int nblk = (Ci + 31) / 32; size_t nb = (size_t)Co * nblk * T, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= nb) return;
    int t = (int)(i % T), blk = (int)((i / T) % nblk), co = (int)(i / ((size_t)T * nblk)), c0 = blk * 32, cn = c0 + 32 < Ci ? c0 + 32 : Ci;
    const float qmax = bits == 8 ? 448.f : 6.f;
    float se = ldexpf(1.f, (int)sce[i] - 127), sp = ldexpf(1.f, (int)scp[i] - 127), nw[32], amax = 0.f;
    float rse = re ? ldexpf(1.f, (int)rsce[i] - 127) : 0.f, rsp = rp ? ldexpf(1.f, (int)rscp[i] - 127) : 0.f;
    for (int c = c0; c < cn; c++) { size_t k = ((size_t)co * Ci + c) * T + t, si = wq_sidx(bits, k, i, c - c0); float x = d * (wq_get(qe, si, bits) * se + (re ? dec_e4m3(re[k]) * rse : 0.f)) + (1.f - d) * (wq_get(qp, si, bits) * sp + (rp ? dec_e4m3(rp[k]) * rsp : 0.f)); nw[c - c0] = x; amax = fmaxf(amax, fabsf(x)); }
    int e = amax > 0.f ? (int)ceilf(log2f(amax / qmax)) : -40; if (e < -40) e = -40; if (e > 60) e = 60;   /* clamp: keeps 1/scale finite; values below 2^-40 flush to 0 */
    sce[i] = (unsigned char)(e + 127);
    float inv = ldexpf(1.f, -e);
    if (re) {
        float res[32]; size_t ks[32];
        for (int c = c0; c < cn; c++) { size_t k = ((size_t)co * Ci + c) * T + t; float x = nw[c - c0], a = fminf(fabsf(x) * inv, qmax), spc = grid_spacing(a, bits), qv = rintf(a / spc) * spc; if (qv > qmax) qv = qmax; wq_put(qe, wq_sidx(bits, k, i, c - c0), bits, copysignf(qv, x)); res[c - c0] = x - copysignf(qv, x) * ldexpf(1.f, e); ks[c - c0] = k; }
        res_write(re, rsce, i, res, cn - c0, ks);
        return;
    }
    for (int c = c0; c < cn; c++) { size_t k = ((size_t)co * Ci + c) * T + t; float x = nw[c - c0]; wq_put(qe, wq_sidx(bits, k, i, c - c0), bits, copysignf(sr_quant(fabsf(x) * inv, bits, qmax, hash32((unsigned)k * 2654435761u ^ seed)), x)); }
}
extern "C" size_t nn_wq_nblocks(int co, int ci, int taps) { return (size_t)co * ((ci + 31) / 32) * taps; }
extern "C" size_t nn_wq_bytes(int co, int ci, int taps, int bits) { return bits == 8 ? (size_t)co * ci * taps : nn_wq_nblocks(co, ci, taps) * 16; }
__global__ void wq_residual_k(const float *w, const unsigned char *q, const unsigned char *sc, unsigned char *r, unsigned char *rsc, int Co, int Ci, int T, int bits) {
    int nblk = (Ci + 31) / 32; size_t nb = (size_t)Co * nblk * T, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= nb) return;
    int t = (int)(i % T), blk = (int)((i / T) % nblk), co = (int)(i / ((size_t)T * nblk)), c0 = blk * 32, cn = c0 + 32 < Ci ? c0 + 32 : Ci;
    float scale = ldexpf(1.f, (int)sc[i] - 127), res[32]; size_t ks[32];
    for (int c = c0; c < cn; c++) { size_t k = ((size_t)co * Ci + c) * T + t; res[c - c0] = w[k] - wq_get(q, wq_sidx(bits, k, i, c - c0), bits) * scale; ks[c - c0] = k; }
    res_write(r, rsc, i, res, cn - c0, ks);
}
extern "C" void nn_wq_pack(const float *w, void *q, void *sc, int co, int ci, int taps, int bits, unsigned seed) {
    size_t nb = nn_wq_nblocks(co, ci, taps); wq_pack_k<<<nblk(nb, 128), 128>>>(w, (unsigned char *)q, (unsigned char *)sc, co, ci, taps, bits, seed); KCHECK();
}
extern "C" void nn_wq_residual(const float *w, const void *q, const void *sc, void *r, void *rsc, int co, int ci, int taps, int bits) {
    size_t nb = nn_wq_nblocks(co, ci, taps); wq_residual_k<<<nblk(nb, 128), 128>>>(w, (const unsigned char *)q, (const unsigned char *)sc, (unsigned char *)r, (unsigned char *)rsc, co, ci, taps, bits); KCHECK();
}
extern "C" void nn_wq_unpack(const void *q, const void *sc, float *w, int co, int ci, int taps, int bits) {
    size_t n = (size_t)co * ci * taps; wq_unpack_k<<<nblk(n, 256), 256>>>((const unsigned char *)q, (const unsigned char *)sc, w, co, ci, taps, bits); KCHECK();
}
extern "C" void nn_wq_adamw(void *q, void *sc, void *r, void *rsc, const float *g, float *m, float *v, int co, int ci, int taps, int bits, float lr, float b1, float b2, float eps, float wd, int step, unsigned seed) {
    float c1 = 1.f - powf(b1, (float)step), c2 = 1.f - powf(b2, (float)step);
    size_t nb = nn_wq_nblocks(co, ci, taps);
    wq_adamw_k<<<nblk(nb, 128), 128>>>((unsigned char *)q, (unsigned char *)sc, (unsigned char *)r, (unsigned char *)rsc, g, m, v, co, ci, taps, bits, lr, b1, b2, eps, wd, c1, c2, seed); KCHECK();
}
extern "C" void nn_wq_ema(void *qe, void *sce, void *re, void *rsce, const void *qp, const void *scp, const void *rp, const void *rscp, int co, int ci, int taps, int bits, float decay, unsigned seed) {
    size_t nb = nn_wq_nblocks(co, ci, taps);
    wq_ema_k<<<nblk(nb, 128), 128>>>((unsigned char *)qe, (unsigned char *)sce, (unsigned char *)re, (unsigned char *)rsce, (const unsigned char *)qp, (const unsigned char *)scp, (const unsigned char *)rp, (const unsigned char *)rscp, co, ci, taps, bits, decay, seed); KCHECK();
}
extern "C" void nn_wquant(float *w, int co, int ci, int taps, int bits, unsigned seed) {
    size_t nb = (size_t)co * ((ci + 31) / 32) * taps; wquant_k<<<nblk(nb, 128), 128>>>(w, co, ci, taps, bits, seed); KCHECK();
}
extern "C" void nn_mask24(const float *w, float *out, int co, int ci, int taps) {
    if (ci % 4) { if (out != w) cudaMemcpyAsync(out, w, (size_t)co * ci * taps * 4, cudaMemcpyDeviceToDevice); return; }
    size_t ng = (size_t)co * (ci / 4) * taps; mask24_k<<<nblk(ng, 256), 256>>>(w, out, co, ci, taps); KCHECK();
}
extern "C" int nn_sp24_eligible(int co, int ci, int mode) { return mode == 2 ? ci % 8 == 0 : mode == 3 ? ci % 8 == 0 && co % 8 == 0 : ci % 4 == 0; }
extern "C" void nn_mask24m(const float *w, float *out, int co, int ci, int taps, int mode) {
    if (mode <= 1) { nn_mask24(w, out, co, ci, taps); return; }
    if (!nn_sp24_eligible(co, ci, mode)) { if (out != w) cudaMemcpyAsync(out, w, (size_t)co * ci * taps * 4, cudaMemcpyDeviceToDevice); return; }
    const size_t ng = (size_t)(mode == 3 ? co / 8 : co) * (ci / 8) * taps;
    mask_sp_k<<<nblk(ng, 128), 128>>>(w, out, nullptr, 0.f, co, ci, taps, mode, 0.f, nullptr, nullptr, nullptr, 0); KCHECK();
}
/* the general form (modes 2 / 3): out = w with the pruned weights times r (nullptr: none), aux (nullptr: none) zeroed where pruned, e2
   (nullptr: none) += {sum w^2, kept w^2}; kb (nullptr: none, else co * ci / 8 * taps bytes): the keep mask written (kin 0) or used instead of
   the magnitude selection (kin 1); w may alias out or aux */
extern "C" void nn_mask24x(const float *w, float *out, float r, float *aux, double *e2, int co, int ci, int taps, int mode, uint8_t *kb, int kin) {
    if (mode < 2 || !nn_sp24_eligible(co, ci, mode)) { if (out && out != w) cudaMemcpyAsync(out, w, (size_t)co * ci * taps * 4, cudaMemcpyDeviceToDevice); return; }
    const size_t ng = (size_t)(mode == 3 ? co / 8 : co) * (ci / 8) * taps;
    mask_sp_k<<<nblk(ng, 128), 128>>>(w, out, nullptr, 0.f, co, ci, taps, mode, r, aux, e2, kb, kin); KCHECK();
}
extern "C" void nn_srste24m(float *g, const float *w, int co, int ci, int taps, float lambda, int mode) {
    if (mode <= 1) { nn_srste24(g, w, co, ci, taps, lambda); return; }
    if (!nn_sp24_eligible(co, ci, mode)) return;
    const size_t ng = (size_t)(mode == 3 ? co / 8 : co) * (ci / 8) * taps;
    mask_sp_k<<<nblk(ng, 128), 128>>>(w, nullptr, g, lambda, co, ci, taps, mode, 0.f, nullptr, nullptr, nullptr, 0); KCHECK();
}
extern "C" void nn_srste24(float *g, const float *w, int co, int ci, int taps, float lambda) {
    if (ci % 4) return;
    size_t ng = (size_t)co * (ci / 4) * taps; srste24_k<<<nblk(ng, 256), 256>>>(g, w, co, ci, taps, lambda); KCHECK();
}
extern "C" void nn_sigmoid(const float *x, size_t n, float *y) { sigm_k<<<nblk(n, 256), 256>>>(x, y, n); KCHECK(); }
__global__ void flip32_k(unsigned *x, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) x[i] ^= 0x80000000u; }
__global__ void flip16_k(unsigned short *x, size_t n) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) x[i] ^= (unsigned short)0x8000; }
extern "C" void nn_flip_sign(void *x, size_t n, int h16) {
    if (h16) flip16_k<<<nblk(n, 256), 256>>>((unsigned short *)x, n); else flip32_k<<<nblk(n, 256), 256>>>((unsigned *)x, n);
    KCHECK();
}
template <typename LT> __global__ void prob_u8_k(const LT *lg, size_t n, uint8_t *out, float hard) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float p = 1.f / (1.f + expf(-lgv(lg, i)));
    out[i] = hard > 0 ? (p >= hard ? 255 : 0) : (uint8_t)(255.f * p + 0.5f);
}
extern "C" void nn_prob_u8(const float *logits, size_t n, uint8_t *out, float hard) {   /* logits fp16 when nn_set_logits_h16 */
    if (g_logits_h16) prob_u8_k<f16><<<nblk(n, 256), 256>>>((const f16 *)logits, n, out, hard); else prob_u8_k<float><<<nblk(n, 256), 256>>>(logits, n, out, hard);
    KCHECK();
}
template <typename T> __device__ __forceinline__ float ldin(const T *x, size_t i);
template <> __device__ __forceinline__ float ldin<float>(const float *x, size_t i) { return x[i]; }
template <> __device__ __forceinline__ float ldin<__half>(const __half *x, size_t i) { return __half2float(x[i]); }
template <> __device__ __forceinline__ float ldin<__nv_bfloat16>(const __nv_bfloat16 *x, size_t i) { return __bfloat162float(x[i]); }
__device__ __forceinline__ int pat(const uint8_t *p, int d, int h, int w, float z, float y, float x) {
    int a = __float2int_rn(z), b = __float2int_rn(y), c = __float2int_rn(x);
    if (a < 0 || b < 0 || c < 0 || a >= d || b >= h || c >= w) return -1;
    return p[((size_t)a * h + b) * w + c];
}
__device__ __forceinline__ int is_ridge(const uint8_t *p, int d, int h, int w, float z, float y, float x, float nz, float ny, float nx, int thr) {
    const int v = pat(p, d, h, w, z, y, x);
    if (v < thr) return 0;
    for (int s = 1; s <= 2; s++)
        if (pat(p, d, h, w, z + s * nz, y + s * ny, x + s * nx) > v || pat(p, d, h, w, z - s * nz, y - s * ny, x - s * nx) > v) return 0;
    return 1;
}
template <typename T> __global__ void ridge_k(const uint8_t *p, const T *xin, int d, int h, int w, int thr, uint8_t *out) {
    const size_t n = (size_t)d * h * w, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int x = (int)(i % w), y = (int)((i / w) % h), z = (int)(i / ((size_t)w * h));
    float nz = ldin<T>(xin, n + i), ny = ldin<T>(xin, 2 * n + i), nx = ldin<T>(xin, 3 * n + i);
    const float m = sqrtf(nz * nz + ny * ny + nx * nx);
    if (m < 1e-3f) { out[i] = 0; return; }
    nz /= m; ny /= m; nx /= m;
    int r = 0;
    for (int s = -1; s <= 1 && !r; s++) r = is_ridge(p, d, h, w, z + s * nz, y + s * ny, x + s * nx, nz, ny, nx, thr);
    out[i] = r ? 255 : 0;
}
__global__ void fill_unl_k(uint8_t *t, uint8_t *m, const uint8_t *vm, const uint8_t *src, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n && !m[i] && vm[i]) { t[i] = src[i]; m[i] = 1; }
}
template <typename T> __global__ void add_into_k(T *y, const T *x, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) y[i] = f2h<T>((float)y[i] + (float)x[i]);
}
/* y += x in y's storage: MX when registered (both tensors in the same format; fp4 with stochastic rounding when SR is on),
   else 16-bit (h16 1: fp16 or bf16 by the 16-bit mode) or fp32 */
extern "C" void nn_add_into(void *y, const void *x, shape5 s, int h16) {
    const int dt = nn_storage(y);
    if (dt == 4 || dt == 8) {
        if (nn_storage(x) != dt) { fprintf(stderr, "nn_add_into: operands in different MX formats (%d, %d)\n", dt, nn_storage(x)); abort(); }
        lp_add_mx(y, x, s, dt, dt == 4 && sr_on() ? sr_seed() : 0u); return;
    }
    const size_t n = shape_numel(s);
    if (!h16) add_into_k<float><<<nblk(n, 256), 256>>>((float *)y, (const float *)x, n);
    else if (g_h16) add_into_k<f16><<<nblk(n, 256), 256>>>((f16 *)y, (const f16 *)x, n);
    else add_into_k<bf16><<<nblk(n, 256), 256>>>((bf16 *)y, (const bf16 *)x, n);
    KCHECK();
}
/* the forward's y += x (a residual block's sum, an activation): round to nearest in MX-fp4 as every other forward store (stochastic
   rounding only for gradient operands: the NVFP4 pretraining report, arXiv 2509.25149, saw SR on activations diverge);
   UFSM_FWD_ADD_SR=1: the stochastic rounding nn_add_into applies */
extern "C" void nn_add_into_act(void *y, const void *x, shape5 s, int h16) {
    static int fsr = -1; if (fsr < 0) fsr = getenv("UFSM_FWD_ADD_SR") ? atoi(getenv("UFSM_FWD_ADD_SR")) : 0;
    const int dt = nn_storage(y);
    if (dt == 4 && !fsr) {
        if (nn_storage(x) != dt) { fprintf(stderr, "nn_add_into_act: operands in different MX formats (%d, %d)\n", dt, nn_storage(x)); abort(); }
        lp_add_mx(y, x, s, dt, 0u); KCHECK(); return;
    }
    nn_add_into(y, x, s, h16);
}
__global__ void side_tg_k(const uint8_t *s, size_t n, uint8_t *t, uint8_t *m) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { const uint8_t v = s[i]; t[i] = v == 1 ? 255 : 0; m[i] = v <= 1; }
}
extern "C" void nn_side_targets(const uint8_t *side, size_t n, uint8_t *t, uint8_t *m) { side_tg_k<<<nblk(n, 256), 256>>>(side, n, t, m); KCHECK(); }
__global__ void phase_tg_k(const uint8_t *ph, size_t n, uint8_t *t, uint8_t *m) {   /* PHASE_PERIOD 252, PHASE_UNKNOWN 255 (src/band.h) */
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t v = ph[i];
    if (v >= 252) { t[i] = t[n + i] = 0; m[i] = 0; return; }
    float sn, cs; sincospif((float)v / 126.f, &sn, &cs);
    t[i] = (uint8_t)__float2int_rn(127.5f + 127.5f * cs); t[n + i] = (uint8_t)__float2int_rn(127.5f + 127.5f * sn); m[i] = 1;
}
extern "C" void nn_phase_targets(const uint8_t *phase, size_t n, uint8_t *t, uint8_t *m) { phase_tg_k<<<nblk(n, 256), 256>>>(phase, n, t, m); KCHECK(); }
/* train --rv 1: recto / verso side papyrus from the phase (band.h PHASE_*: the recto side is phase < PHASE_PERIOD / 2, between a recto
   face k and midway to k + 1) and the papyrus plane (sampler cfg.rv_iso: 254 papyrus, 0 void, 255 unknown; warped trilinearly, so >= 127
   is papyrus): t[0..n) recto side, t[n..2n) verso side (x255); void 0 / 0 wherever the papyrus is known; papyrus of unknown phase and
   unknown papyrus masked */
__global__ void rv_tg_k(const uint8_t *ph, const uint8_t *pap, size_t n, uint8_t *t, uint8_t *m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t p = pap[i], v = ph[i];
    t[i] = t[n + i] = 0;
    if (p == 255) { m[i] = 0; return; }
    if (p < 127) { m[i] = 1; return; }
    if (v >= 252) { m[i] = 0; return; }
    if (v < 126) t[i] = 255; else t[n + i] = 255;
    m[i] = 1;
}
extern "C" void nn_rv_targets(const uint8_t *phase, const uint8_t *pap, size_t n, uint8_t *t, uint8_t *m) { rv_tg_k<<<nblk(n, 256), 256>>>(phase, pap, n, t, m); KCHECK(); }
/* the same targets from the papyrus plane as train --lat keeps it on the device, packed to its three classes in 2 bits (nn_lab_pack bits 2:
   3 unknown, 1 papyrus, 0 void): voxels [v0, v0 + n) of pap2, the phase already at the slab. The head slabs unpacked the plane into a slab
   buffer first, twice a step, for this kernel alone (U2's recipe, P 1024, contended: the "label h2d" ticks, 94 + 72 ms of 2790) */
__global__ void rv_tg2_k(const uint8_t *ph, const uint8_t *pap2, size_t v0, size_t n, uint8_t *t, uint8_t *m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t q = v0 + i; const unsigned c = pap2[q >> 2] >> (2 * (q & 3)) & 3u; const uint8_t v = ph[i];
    t[i] = t[n + i] = 0;
    if (c == 3) { m[i] = 0; return; }
    if (c == 0) { m[i] = 1; return; }
    if (v >= 252) { m[i] = 0; return; }
    if (v < 126) t[i] = 255; else t[n + i] = 255;
    m[i] = 1;
}
extern "C" void nn_rv_targets_p2(const uint8_t *phase, const uint8_t *pap2, size_t v0, size_t n, uint8_t *t, uint8_t *m) { rv_tg2_k<<<nblk(n, 256), 256>>>(phase, pap2, v0, n, t, m); KCHECK(); }
/* --rv-verso-w W: the loss weight of verso-side papyrus voxels times W (after the packed weights; capped at 255): the side classes are
   imbalanced (~60% of labelled papyrus is recto side) and the model under-calls verso */
__global__ void rv_verso_w_k(const uint8_t *t, uint8_t *m, size_t n, float w) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n || !m[i] || t[n + i] != 255) return;
    m[i] = (uint8_t)fminf(255.f, rintf((float)m[i] * w));
}
extern "C" void nn_rv_verso_w(const uint8_t *t, uint8_t *m, size_t n, float w) { rv_verso_w_k<<<nblk(n, 256), 256>>>(t, m, n, w); KCHECK(); }
/* predict --channel rv (train --rv checkpoints): the two side logits [recto | verso] of a window -> channel 0 := the logit whose
   written uint8 is 1 + 254 (1 + p_r - p_v) / 2: recto side high (255), verso side low (1), void ~128; 0 = outside the scan (CT 0) */
template <typename T> __global__ void rv_fuse_k(T *lg, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = (float)lg[i], b = (float)lg[n + i];
    const float pr = 1.f / (1.f + __expf(-a)), pv = 1.f / (1.f + __expf(-b));
    float q = (1.f + 254.f * (0.5f + 0.5f * (pr - pv))) / 255.f; q = fminf(fmaxf(q, 1.5f / 255.f), 1.f - 1e-4f);   /* 1..255: 0 stays the CT-0 mask */
    lg[i] = (T)__logf(q / (1.f - q));
}
extern "C" void nn_rv_fuse(void *lg, size_t n, int h16) {
    if (h16) rv_fuse_k<__half><<<nblk(n, 256), 256>>>((__half *)lg, n); else rv_fuse_k<float><<<nblk(n, 256), 256>>>((float *)lg, n);
    KCHECK();
}
/* train --ink-head: the ink plane (prob254, 255 unknown) -> target t = p x 255 ((v x 255 + 127) / 254, the sampler's encode) and mask m (known) */
__global__ void ink_tg_k(const uint8_t *ink, size_t n, uint8_t *t, uint8_t *m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned v = ink[i];
    t[i] = v == 255u ? 0 : (uint8_t)(v + (v >= 127u)); m[i] = v != 255u;
}
extern "C" void nn_ink_targets(const uint8_t *ink, size_t n, uint8_t *t, uint8_t *m) { ink_tg_k<<<nblk(n, 256), 256>>>(ink, n, t, m); KCHECK(); }
/* the same with label smoothing (villa's ink recipe): t' = t (1 - eps) + eps / 2 (x255, rounded) */
__global__ void ink_tgs_k(const uint8_t *ink, size_t n, uint8_t *t, uint8_t *m, float a, float b) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned v = ink[i];
    t[i] = v == 255u ? 0 : (uint8_t)__float2int_rn((float)(v + (v >= 127u)) * a + b); m[i] = v != 255u;
}
extern "C" void nn_ink_targets_smooth(const uint8_t *ink, size_t n, uint8_t *t, uint8_t *m, float eps) {
    if (!(eps > 0)) { nn_ink_targets(ink, n, t, m); return; }
    ink_tgs_k<<<nblk(n, 256), 256>>>(ink, n, t, m, 1.f - eps, 127.5f * eps); KCHECK();
}
/* train --ink-air S: air voxels of the slab (the papyrus plane: known and < 127) that no ink label covers become ink-0 targets on the
   S-voxel lattice of the window (z0 + z, y, x all multiples of S); the target is the smoothed 0 (127.5 eps rounded), the mask 1. Anchors
   the ink head's level per voxel in air, which the face-band labels never reach (DESIGN 2026-11-13). */
__global__ void ink_air_k(const uint8_t *pap, size_t n, int z0, int H, int W, int S, uint8_t t0, uint8_t *t, uint8_t *m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n || m[i]) return;
    const uint8_t p = pap[i]; if (p == 255 || p >= 127) return;
    const size_t hw = (size_t)H * W; const int z = z0 + (int)(i / hw), y = (int)(i % hw / W), x = (int)(i % W);
    if (z % S || y % S || x % S) return;
    t[i] = t0; m[i] = 1;
}
extern "C" void nn_ink_air(const uint8_t *pap, size_t n, int z0, int H, int W, int S, float eps, uint8_t *t, uint8_t *m) {
    if (S < 1 || !n) return;
    const uint8_t t0 = eps > 0 ? (uint8_t)lrintf(127.5f * eps) : 0;   /* (= ink_tgs_k on v = 0: rn(0 x a + 127.5 eps)) */
    ink_air_k<<<nblk(n, 256), 256>>>(pap, n, z0, H, W, S, t0, t, m); KCHECK();
}
/* train --ink-neg-guard R / --ink-neg-gate T: unlabelled-is-unknown for the ink head's labelled negatives (DESIGN 2026-11-27). A known
   label negative (prob254 < 127; the --ink-air lattice reads 255 and is left alone) of the slab leaves the mask when (guard, R > 0) a
   label positive (127..254) lies in the (2R + 1)^3 cube around it in the window (the trace's outline and lateral offset), or (gate, lthr
   finite) the head's current ink logit exceeds lthr (an untraced letter: the "no ink" label there is a missing trace, not a measurement).
   ink: the window's plane (D x H x W), the slab = voxels [vb, vb + n) of it; lg, m: the slab's. cnt (nullable): + known negatives, guard
   drops, gate drops. */
__global__ void ink_neg_k(const uint8_t *ink, size_t vb, size_t n, int D, int H, int W, int R, const __half *lg, float lthr, uint8_t *m, unsigned long long *cnt) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    int neg = 0, dg = 0, dt = 0;
    if (i < n && m[i] && ink[vb + i] < 127) {
        neg = 1;
        const size_t hw = (size_t)H * W, g = vb + i; const int z = (int)(g / hw), y = (int)(g % hw / W), x = (int)(g % W);
        for (int a = max(z - R, 0); R > 0 && !dg && a <= min(z + R, D - 1); a++)
            for (int b = max(y - R, 0); !dg && b <= min(y + R, H - 1); b++) {
                const uint8_t *row = ink + (size_t)a * hw + (size_t)b * W;
                for (int c = max(x - R, 0); c <= min(x + R, W - 1); c++) { const uint8_t v = row[c]; if (v >= 127 && v != 255) { dg = 1; break; } }
            }
        if (!dg && lg && __half2float(lg[i]) > lthr) dt = 1;
        if (dg || dt) m[i] = 0;
    }
    if (cnt) {
        const unsigned bn = __ballot_sync(0xffffffffu, neg), bg = __ballot_sync(0xffffffffu, dg), bt = __ballot_sync(0xffffffffu, dt);
        if ((threadIdx.x & 31) == 0) { if (bn) atomicAdd(&cnt[0], (unsigned long long)__popc(bn)); if (bg) atomicAdd(&cnt[1], (unsigned long long)__popc(bg)); if (bt) atomicAdd(&cnt[2], (unsigned long long)__popc(bt)); }
    }
}
static unsigned long long *g_inkneg_cnt[64];   /* mgpu: per-device (indexed by the calling thread's device) */
extern "C" void nn_ink_neg(const uint8_t *ink, size_t vb, size_t n, int D, int H, int W, int R, const void *lg, float thr, uint8_t *m, int count) {
    if (!n || (R < 1 && !(thr > 0 && thr < 1))) return;
    int dev = 0; cudaGetDevice(&dev); if (dev < 0 || dev >= 64) dev = 0;
    if (count && !g_inkneg_cnt[dev]) { CK(cudaMalloc(&g_inkneg_cnt[dev], 3 * sizeof(unsigned long long))); CK(cudaMemset(g_inkneg_cnt[dev], 0, 3 * sizeof(unsigned long long))); }
    const int gate = lg && thr > 0 && thr < 1;
    const float lthr = gate ? logf(thr / (1.f - thr)) : 0.f;
    ink_neg_k<<<nblk(n, 256), 256>>>(ink, vb, n, D, H, W, R > 0 ? R : 0, gate ? (const __half *)lg : nullptr, lthr, m, count ? g_inkneg_cnt[dev] : nullptr); KCHECK();
}
extern "C" void nn_ink_neg_counts(unsigned long long out[3]) {   /* every device's, since the last call (then reset); zeros before the first use */
    out[0] = out[1] = out[2] = 0; int cur = 0; cudaGetDevice(&cur);
    for (int dev = 0; dev < 64; dev++) {
        if (!g_inkneg_cnt[dev]) continue;
        unsigned long long c[3]; cudaSetDevice(dev);
        CK(cudaMemcpy(c, g_inkneg_cnt[dev], sizeof c, cudaMemcpyDeviceToHost)); CK(cudaMemset(g_inkneg_cnt[dev], 0, sizeof c)); out[0] += c[0]; out[1] += c[1]; out[2] += c[2];
    }
    cudaSetDevice(cur);
}
/* --cond: the winding mod 14 turns in 1/18-turn steps (band.h band_winding, 0..251, 255 unknown) -> 4 target planes, cos / sin of
   2 pi q / 14 and of 2 pi q / 2 (q = v / 18 turns), each 127.5 + 127.5 x; mask = known */
__global__ void cond_tg_k(const uint8_t *wv, size_t n, uint8_t *t, uint8_t *m) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t v = wv[i];
    if (v >= 252) { t[i] = t[n + i] = t[2 * n + i] = t[3 * n + i] = 0; m[i] = 0; return; }
    float s14, c14, s2, c2;
    sincospif((float)v / 126.f, &s14, &c14);              /* 2 pi (v / 18) / 14 */
    sincospif((float)(v % 36) / 18.f, &s2, &c2);          /* 2 pi (v / 18) / 2, period 36 steps */
    t[i] = (uint8_t)__float2int_rn(127.5f + 127.5f * c14); t[n + i] = (uint8_t)__float2int_rn(127.5f + 127.5f * s14);
    t[2 * n + i] = (uint8_t)__float2int_rn(127.5f + 127.5f * c2); t[3 * n + i] = (uint8_t)__float2int_rn(127.5f + 127.5f * s2);
    m[i] = 1;
}
extern "C" void nn_cond_targets(const uint8_t *wind, size_t n, uint8_t *t, uint8_t *m) { cond_tg_k<<<nblk(n, 256), 256>>>(wind, n, t, m); KCHECK(); }
/* --pap-head: the gap labels (0 void, 1 papyrus, 255 ignored) -> target 0 / 255, mask = not ignored and inside the scroll (pm, CT > 0) */
__global__ void pap_tg_k(const uint8_t *pl, const uint8_t *pm, size_t n, uint8_t *t, uint8_t *m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { const uint8_t v = pl[i]; t[i] = v == 1 ? 255 : 0; m[i] = v != 255 && pm[i]; }
}
extern "C" void nn_pap_targets(const uint8_t *pl, const uint8_t *pm, size_t n, uint8_t *t, uint8_t *m) { pap_tg_k<<<nblk(n, 256), 256>>>(pl, pm, n, t, m); KCHECK(); }
/* --cond: of the voxels with a known (gauge-shifted) winding, how many the 14-turn head (logits lg[0..n), lg[n..2n): cos, sin) puts on the
   right turn, |q_pred - q| < 0.5 mod 14: cnt[0] += known, cnt[1] += right (two 64-bit device counters) */
template <typename LT> __global__ void cond_acc_k(const LT *lg, const uint8_t *wv, size_t n, unsigned long long *cnt) {
    __shared__ unsigned int sk, sr;
    if (threadIdx.x == 0) sk = sr = 0;
    __syncthreads();
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n && wv[i] < 252) {
        const float c = 2.f / (1.f + __expf(-ldv<LT>(lg, i))) - 1.f, s = 2.f / (1.f + __expf(-ldv<LT>(lg, n + i))) - 1.f;
        float d = atan2f(s, c) * (14.f / 6.2831853f) - wv[i] / 18.f; d -= 14.f * rintf(d / 14.f);
        atomicAdd(&sk, 1u); if (fabsf(d) < 0.5f) atomicAdd(&sr, 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0 && sk) { atomicAdd(&cnt[0], (unsigned long long)sk); atomicAdd(&cnt[1], (unsigned long long)sr); }
}
extern "C" void nn_cond_acc(const void *lg, int lg_h16, const uint8_t *wind, size_t n, unsigned long long *cnt) {
    if (lg_h16) cond_acc_k<f16><<<nblk(n, 256), 256>>>((const f16 *)lg, wind, n, cnt);
    else cond_acc_k<float><<<nblk(n, 256), 256>>>((const float *)lg, wind, n, cnt);
    KCHECK();
}
/* predict --cond-sweep (src/sweep.c). The box canvas (N voxels, planar): c14[0..N) / [N..2N) the 14-turn phasor and p1 the 1-turn phase
   as 127.5 + 127.5 (2 sigmoid - 1), recto 255 sigmoid, done 0 (not yet predicted), 1 (papyrus: CT > 0), 2 (air).
   gather: the condition inputs 4-6 of a window at box offset o (window voxel k at o + k): where the voxel lies in the box, is done
   papyrus and its own CT is nonzero, the unit vector of its 14-turn phasor and 1; else 0, 0, 0 (what train --cond shows) */
template <typename HT> __global__ void cond_gather_k(const uint8_t *c14, const uint8_t *done, const uint8_t *ct, int W, int oz, int oy, int ox, int bz, int by, int bx, size_t N, HT *x) {
    const size_t w3 = (size_t)W * W * W, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= w3) return;
    const int xx = (int)(i % W), yy = (int)((i / W) % W), zz = (int)(i / ((size_t)W * W));
    const int gz = oz + zz, gy = oy + yy, gx = ox + xx;
    float c = 0.f, s = 0.f, m = 0.f;
    if (ct[i] && gz >= 0 && gy >= 0 && gx >= 0 && gz < bz && gy < by && gx < bx) {
        const size_t g = ((size_t)gz * by + gy) * bx + gx;
        if (done[g] == 1) {
            const float cc = (c14[g] - 127.5f) * (1.f / 127.5f), ss = (c14[N + g] - 127.5f) * (1.f / 127.5f), r = sqrtf(cc * cc + ss * ss);
            if (r > 1e-3f) { c = cc / r; s = ss / r; m = 1.f; }
        }
    }
    x[4 * w3 + i] = f2h<HT>(c); x[5 * w3 + i] = f2h<HT>(s); x[6 * w3 + i] = f2h<HT>(m);
}
extern "C" void nn_cond_gather(const uint8_t *c14, const uint8_t *done, const uint8_t *ct, int W, int oz, int oy, int ox, int bz, int by, int bx, size_t N, void *x, int h16) {
    const size_t w3 = (size_t)W * W * W;
    if (!h16) cond_gather_k<float><<<nblk(w3, 256), 256>>>(c14, done, ct, W, oz, oy, ox, bz, by, bx, N, (float *)x);
    else if (g_h16) cond_gather_k<f16><<<nblk(w3, 256), 256>>>(c14, done, ct, W, oz, oy, ox, bz, by, bx, N, (f16 *)x);
    else cond_gather_k<bf16><<<nblk(w3, 256), 256>>>(c14, done, ct, W, oz, oy, ox, bz, by, bx, N, (bf16 *)x);
    KCHECK();
}
/* place: the window interior [halo, W - halo)^3 inside the box, where not done yet, from the fp32 logits [c][W^3] (channels 0 recto,
   2-3 the 1-turn phase, ch14 / ch14 + 1 the 14-turn phasor); done = 1 or 2 by the window's CT */
__global__ void cond_place_k(const float *lg, const uint8_t *ct, int W, int halo, int oz, int oy, int ox, int bz, int by, int bx, size_t N, int ch14,
                             uint8_t *c14, uint8_t *p1, uint8_t *recto, uint8_t *done) {
    const int I = W - 2 * halo; const size_t i3 = (size_t)I * I * I, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= i3) return;
    const int xx = halo + (int)(i % I), yy = halo + (int)((i / I) % I), zz = halo + (int)(i / ((size_t)I * I));
    const int gz = oz + zz, gy = oy + yy, gx = ox + xx;
    if (gz < 0 || gy < 0 || gx < 0 || gz >= bz || gy >= by || gx >= bx) return;
    const size_t g = ((size_t)gz * by + gy) * bx + gx, w3 = (size_t)W * W * W, k = ((size_t)zz * W + yy) * W + xx;
    if (done[g]) return;
    #define SIG2(c) (2.f / (1.f + __expf(-lg[(size_t)(c) * w3 + k])) - 1.f)
    c14[g] = (uint8_t)__float2int_rn(127.5f + 127.5f * SIG2(ch14)); c14[N + g] = (uint8_t)__float2int_rn(127.5f + 127.5f * SIG2(ch14 + 1));
    p1[g] = (uint8_t)__float2int_rn(127.5f + 127.5f * SIG2(2)); p1[N + g] = (uint8_t)__float2int_rn(127.5f + 127.5f * SIG2(3));
    recto[g] = (uint8_t)__float2int_rn(127.5f + 127.5f * SIG2(0));
    #undef SIG2
    done[g] = ct[k] ? 1 : 2;
}
extern "C" void nn_cond_place(const float *lg, const uint8_t *ct, int W, int halo, int oz, int oy, int ox, int bz, int by, int bx, size_t N, int ch14,
                              uint8_t *c14, uint8_t *p1, uint8_t *recto, uint8_t *done) {
    const int I = W - 2 * halo; const size_t i3 = (size_t)I * I * I;
    cond_place_k<<<nblk(i3, 256), 256>>>(lg, ct, W, halo, oz, oy, ox, bz, by, bx, N, ch14, c14, p1, recto, done); KCHECK();
}
/* task unwrap: the winding-phase gradient over +-s voxels as the sum of wrapped unit steps (phase_grad.h; all of the chain known):
   g = dphase / dx in turns per voxel, rho = |g| (the sheet density, 1 / spacing), n = g / rho. Targets (x255) in 7 planes of n
   voxels: n_z^2, n_y^2, n_x^2, 0.5 + n_z n_y, 0.5 + n_z n_x, 0.5 + n_y n_x (sign-free n n^T), min(1, dscale rho); mask = all known
   and rho > 1/1000 (the density scale: 32 at 2.4 um, 32 x 2.4 / um at coarser voxels). The phase is a scalar transformed with the batch's symmetry, so the gradient is in output coordinates. */
/* the phase gradient at voxel i over +-s voxels (turns per voxel; src/phase_grad.h: the sum of wrapped unit steps, no aliasing down to
   2.5 voxels of spacing), 0 when v or a voxel on its chains is unknown or outside, or a step is unresolved */
__device__ __forceinline__ int phase_grad(const uint8_t *ph, size_t i, int D, int H, int W, int s, float g[3]) { return pg_grad(ph, i, D, H, W, s, g) == 1; }
/* the packed-sheet loss weight of a voxel whose phase gradient is rho turns per voxel of um microns: 1 at a sheet spacing (um / rho)
   of packed_um or more, rising linearly to packed_w at packed_um / 2 and below (packed_w <= 1: 1) */
__device__ __forceinline__ uint8_t packed_wt(float rho, float um, float packed_um, float packed_w) {
    if (!(packed_w > 1.f) || !(rho > 0.f)) return 1;
    const float sp = um / rho, f = fminf(1.f, fmaxf(0.f, (packed_um - sp) / (0.5f * packed_um)));
    return (uint8_t)fminf(255.f, rintf(1.f + (packed_w - 1.f) * f));
}
__global__ void unwrap_tg_k(const uint8_t *ph, int D, int H, int W, int s, float dscale, int code, float um, float packed_um, float packed_w, uint8_t *t, uint8_t *m,
                            size_t i0, size_t n) {   /* window voxels [i0, i0 + n) into planes of n (head slabs; whole window: 0, D H W) */
    const size_t li = blockIdx.x * (size_t)blockDim.x + threadIdx.x, i = i0 + li;
    if (li >= n) return;
    m[li] = 0;
    for (int c = 0; c < 7; c++) t[c * n + li] = 0;
    float g[3]; if (!phase_grad(ph, i, D, H, W, s, g)) return;
    const float gz = g[0], gy = g[1], gx = g[2];
    const float rho = sqrtf(gz * gz + gy * gy + gx * gx);
    if (rho < 1e-3f) return;
    const float nz = gz / rho, ny = gy / rho, nx = gx / rho, xd = dscale * rho;
    const float c7[7] = {nz * nz, ny * ny, nx * nx, 0.5f + nz * ny, 0.5f + nz * nx, 0.5f + ny * nx, code ? xd / (1.f + xd) : fminf(1.f, xd)};
    for (int c = 0; c < 7; c++) t[c * n + li] = (uint8_t)__float2int_rn(255.f * fminf(1.f, fmaxf(0.f, c7[c])));
    m[li] = packed_wt(rho, um, packed_um, packed_w);
}
extern "C" void nn_unwrap_targets2(const uint8_t *phase, int d, int h, int w, int s, float dscale, int code, float um, float packed_um, float packed_w, uint8_t *t, uint8_t *m) {
    nn_unwrap_targets2_z(phase, d, h, w, s, dscale, code, um, packed_um, packed_w, t, m, 0, d);
}
extern "C" void nn_unwrap_targets2_z(const uint8_t *phase, int d, int h, int w, int s, float dscale, int code, float um, float packed_um, float packed_w, uint8_t *t, uint8_t *m,
                                     int z0, int z1) {   /* planes [z0, z1) of the window (the stencil reads the whole phase) into planes of (z1 - z0) h w */
    const size_t hw = (size_t)h * w, n = (size_t)(z1 - z0) * hw;
    unwrap_tg_k<<<nblk(n, 256), 256>>>(phase, d, h, w, s, dscale, code, um, packed_um, packed_w, t, m, (size_t)z0 * hw, n); KCHECK();
}
extern "C" void nn_unwrap_targets(const uint8_t *phase, int d, int h, int w, int s, float dscale, uint8_t *t, uint8_t *m) {
    nn_unwrap_targets2(phase, d, h, w, s, dscale, 0, 0.f, 0.f, 0.f, t, m);
}
/* train --fib-dir: the fibre axis of the H / V mask label tubes. t: the two target planes of a B = 1 window (H at 0, V at n; >= 128 =
   fibre), m: the shared label mask (0 = unknown). A voxel inside exactly one family's tube gets the second moment of that family's
   tube voxels in the (2r + 1)^3 cube about it (centred on their mean); its largest eigenvector a (power iteration) is the axis, kept
   where lambda_1 / trace >= cmin and the cube holds >= 2r + 1 of them. Targets (x255) in 7 planes: a_z^2, a_y^2, a_x^2, 0.5 + a_z a_y,
   0.5 + a_z a_x, 0.5 + a_y a_x (sign-free, the normal coding of nn_unwrap_targets2), and the family (V 1, H 0); mask 1 there, else 0.
   The labels are augmented with the window, so the axis is in output coordinates. */
__global__ void fib_dir_k(const uint8_t *t, const uint8_t *m, int D, int H, int W, int r, float cmin, uint8_t *o, uint8_t *om) {
    const size_t n = (size_t)D * H * W, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    om[i] = 0;
    for (int c = 0; c < 7; c++) o[c * n + i] = 0;
    if (!m[i]) return;
    const int h = t[i] >= 128, v = t[n + i] >= 128; if (h == v) return;
    const uint8_t *f = t + (v ? n : 0);
    const int z = (int)(i / ((size_t)H * W)), y = (int)((i / W) % H), x = (int)(i % W);
    float s1[3] = {0, 0, 0}, s2[6] = {0, 0, 0, 0, 0, 0}; int cnt = 0;
    for (int dz = -r; dz <= r; dz++) { const int zz = z + dz; if (zz < 0 || zz >= D) continue;
        for (int dy = -r; dy <= r; dy++) { const int yy = y + dy; if (yy < 0 || yy >= H) continue;
            const size_t row = ((size_t)zz * H + yy) * W;
            for (int dx = -r; dx <= r; dx++) { const int xx = x + dx; if (xx < 0 || xx >= W) continue;
                const size_t j = row + xx; if (!m[j] || f[j] < 128) continue;
                cnt++; s1[0] += dz; s1[1] += dy; s1[2] += dx;
                s2[0] += dz * dz; s2[1] += dy * dy; s2[2] += dx * dx; s2[3] += dz * dy; s2[4] += dz * dx; s2[5] += dy * dx; } } }
    if (cnt < 2 * r + 1) return;
    const float ic = 1.f / cnt, mz = s1[0] * ic, my = s1[1] * ic, mx = s1[2] * ic;
    const float C[6] = {s2[0] * ic - mz * mz, s2[1] * ic - my * my, s2[2] * ic - mx * mx, s2[3] * ic - mz * my, s2[4] * ic - mz * mx, s2[5] * ic - my * mx};
    const float tr = C[0] + C[1] + C[2]; if (!(tr > 0.f)) return;
    float a[3] = {0, 0, 0}; a[C[0] >= C[1] && C[0] >= C[2] ? 0 : C[1] >= C[2] ? 1 : 2] = 1.f;   /* start on the largest diagonal */
    float lam = 0.f;
    for (int it = 0; it < 32; it++) {
        const float w0 = C[0] * a[0] + C[3] * a[1] + C[4] * a[2], w1 = C[3] * a[0] + C[1] * a[1] + C[5] * a[2], w2 = C[4] * a[0] + C[5] * a[1] + C[2] * a[2];
        lam = sqrtf(w0 * w0 + w1 * w1 + w2 * w2); if (!(lam > 0.f)) return;
        a[0] = w0 / lam; a[1] = w1 / lam; a[2] = w2 / lam;
    }
    if (lam / tr < cmin) return;
    const float c7[7] = {a[0] * a[0], a[1] * a[1], a[2] * a[2], 0.5f + a[0] * a[1], 0.5f + a[0] * a[2], 0.5f + a[1] * a[2], v ? 1.f : 0.f};
    for (int c = 0; c < 7; c++) o[c * n + i] = (uint8_t)__float2int_rn(255.f * fminf(1.f, fmaxf(0.f, c7[c])));
    om[i] = 1;
}
extern "C" void nn_fib_dir_targets(const uint8_t *t, const uint8_t *m, int d, int h, int w, int r, float cmin, uint8_t *o, uint8_t *om) {
    const size_t n = (size_t)d * h * w;
    fib_dir_k<<<nblk(n, 256), 256>>>(t, m, d, h, w, r, cmin, o, om); KCHECK();
}
/* train --fib-head (task unwrap2, head slabs): the fib_dir_k targets of window planes [z0, z0 + nz) from the H / V tube planes fh / fv
   (prob254, 255 unknown; indexed by window voxel, planes [z0 - r, z0 + nz + r) present): fibre = known and >= 128, a neighbour counts
   where its family's plane is known. With every voxel known these are fib_dir_k's bytes (test_fibhead) */
__global__ void fib_head_dir_k(const uint8_t *fh, const uint8_t *fv, int D, int H, int W, int z0, int nz, int r, float cmin, uint8_t *o, uint8_t *om) {
    const size_t hw = (size_t)H * W, n = (size_t)nz * hw, li = blockIdx.x * (size_t)blockDim.x + threadIdx.x, i = (size_t)z0 * hw + li;
    if (li >= n) return;
    om[li] = 0;
    for (int c = 0; c < 7; c++) o[c * n + li] = 0;
    const int h = fh[i] != 255 && fh[i] >= 128, v = fv[i] != 255 && fv[i] >= 128; if (h == v || fh[i] == 255 || fv[i] == 255) return;
    const uint8_t *f = v ? fv : fh;
    const int z = (int)(i / hw), y = (int)((i / W) % H), x = (int)(i % W);
    float s1[3] = {0, 0, 0}, s2[6] = {0, 0, 0, 0, 0, 0}; int cnt = 0;
    for (int dz = -r; dz <= r; dz++) { const int zz = z + dz; if (zz < 0 || zz >= D) continue;
        for (int dy = -r; dy <= r; dy++) { const int yy = y + dy; if (yy < 0 || yy >= H) continue;
            const size_t row = ((size_t)zz * H + yy) * W;
            for (int dx = -r; dx <= r; dx++) { const int xx = x + dx; if (xx < 0 || xx >= W) continue;
                const size_t j = row + xx; if (f[j] == 255 || f[j] < 128) continue;
                cnt++; s1[0] += dz; s1[1] += dy; s1[2] += dx;
                s2[0] += dz * dz; s2[1] += dy * dy; s2[2] += dx * dx; s2[3] += dz * dy; s2[4] += dz * dx; s2[5] += dy * dx; } } }
    if (cnt < 2 * r + 1) return;
    const float ic = 1.f / cnt, mz = s1[0] * ic, my = s1[1] * ic, mx = s1[2] * ic;
    const float C[6] = {s2[0] * ic - mz * mz, s2[1] * ic - my * my, s2[2] * ic - mx * mx, s2[3] * ic - mz * my, s2[4] * ic - mz * mx, s2[5] * ic - my * mx};
    const float tr = C[0] + C[1] + C[2]; if (!(tr > 0.f)) return;
    float a[3] = {0, 0, 0}; a[C[0] >= C[1] && C[0] >= C[2] ? 0 : C[1] >= C[2] ? 1 : 2] = 1.f;
    float lam = 0.f;
    for (int it = 0; it < 32; it++) {
        const float w0 = C[0] * a[0] + C[3] * a[1] + C[4] * a[2], w1 = C[3] * a[0] + C[1] * a[1] + C[5] * a[2], w2 = C[4] * a[0] + C[5] * a[1] + C[2] * a[2];
        lam = sqrtf(w0 * w0 + w1 * w1 + w2 * w2); if (!(lam > 0.f)) return;
        a[0] = w0 / lam; a[1] = w1 / lam; a[2] = w2 / lam;
    }
    if (lam / tr < cmin) return;
    const float c7[7] = {a[0] * a[0], a[1] * a[1], a[2] * a[2], 0.5f + a[0] * a[1], 0.5f + a[0] * a[2], 0.5f + a[1] * a[2], v ? 1.f : 0.f};
    for (int c = 0; c < 7; c++) o[c * n + li] = (uint8_t)__float2int_rn(255.f * fminf(1.f, fmaxf(0.f, c7[c])));
    om[li] = 1;
}
extern "C" void nn_fib_head_dir(const uint8_t *fh, const uint8_t *fv, int d, int h, int w, int z0, int nz, int r, float cmin, uint8_t *o, uint8_t *om) {
    const size_t n = (size_t)nz * h * w;
    fib_head_dir_k<<<nblk(n, 256), 256>>>(fh, fv, d, h, w, z0, nz, r, cmin, o, om); KCHECK();
}
/* a 0/1 loss mask times the packed-sheet weight of each voxel (its phase gradient over +-s voxels; unknown gradients keep 1) */
__global__ void packed_mask_k(const uint8_t *ph, int D, int H, int W, int s, float um, float packed_um, float packed_w, uint8_t *m, size_t i0, size_t n) {
    const size_t li = blockIdx.x * (size_t)blockDim.x + threadIdx.x, i = i0 + li;
    if (li >= n || !m[li]) return;
    float g[3]; if (!phase_grad(ph, i, D, H, W, s, g)) return;
    m[li] = packed_wt(sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]), um, packed_um, packed_w);
}
/* --contact-weight (2026-11-19, rvsub): a weighted loss mask raised to at least the contact weight where two labelled sheets touch: the
   local spacing um / rho (phase gradient rho turns per voxel over +-s) at or below contact_um -> cw, linear down to 1 at 1.5 contact_um;
   m = max(m, weight) on m != 0 (an rv mask keeps a larger packed weight); unknown gradients leave m */
__global__ void contact_mask_k(const uint8_t *ph, int D, int H, int W, int s, float um, float contact_um, float cw, uint8_t *m, size_t i0, size_t n) {
    const size_t li = blockIdx.x * (size_t)blockDim.x + threadIdx.x, i = i0 + li;
    if (li >= n || !m[li]) return;
    float g[3]; if (!phase_grad(ph, i, D, H, W, s, g)) return;
    const float rho = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]); if (!(rho > 0.f)) return;
    const float sp = um / rho, f = fminf(1.f, fmaxf(0.f, (1.5f * contact_um - sp) / (0.5f * contact_um)));
    const uint8_t wt = (uint8_t)fminf(255.f, rintf(1.f + (cw - 1.f) * f));
    if (wt > m[li]) m[li] = wt;
}
extern "C" void nn_contact_mask_z(const uint8_t *phase, int d, int h, int w, int s, float um, float contact_um, float cw, uint8_t *m, int z0, int z1) {   /* m: planes [z0, z1) */
    if (!(cw > 1.f)) return;
    const size_t hw = (size_t)h * w, n = (size_t)(z1 - z0) * hw;
    contact_mask_k<<<nblk(n, 256), 256>>>(phase, d, h, w, s, um, contact_um, cw, m, (size_t)z0 * hw, n); KCHECK();
}
extern "C" void nn_packed_mask(const uint8_t *phase, int d, int h, int w, int s, float um, float packed_um, float packed_w, uint8_t *m) {
    nn_packed_mask_z(phase, d, h, w, s, um, packed_um, packed_w, m, 0, d);
}
extern "C" void nn_packed_mask_z(const uint8_t *phase, int d, int h, int w, int s, float um, float packed_um, float packed_w, uint8_t *m, int z0, int z1) {   /* m: planes [z0, z1) */
    const size_t hw = (size_t)h * w, n = (size_t)(z1 - z0) * hw;
    packed_mask_k<<<nblk(n, 256), 256>>>(phase, d, h, w, s, um, packed_um, packed_w, m, (size_t)z0 * hw, n); KCHECK();
}
/* the head slab's phase-derived targets in one pass (train head slabs, nn_slab_targets): per voxel nn_phase_targets (t2 / m2), with rvt
   nn_rv_targets (+ nn_packed_mask_z on rvm, + nn_rv_verso_w when vw != 1), nn_packed_mask_z on m2, nn_unwrap_targets2_z (t7 / m7) from
   one phase-gradient stencil (each of those kernels read it for itself: 3 stencils and 5 launches a slab, ~60 of 3592 ms a P 768 step);
   the same functions, the same bytes. i0: the slab's first window voxel (ph / pap whole-window planes) */
__global__ void slab_tg_k(const uint8_t *ph, const uint8_t *pap, int D, int H, int W, int s, float dscale, int code, float um, float packed_um, float packed_w,
                          float vw, uint8_t *t2, uint8_t *m2, uint8_t *rvt, uint8_t *rvm, uint8_t *t7, uint8_t *m7, size_t i0, size_t n) {
    const size_t li = blockIdx.x * (size_t)blockDim.x + threadIdx.x, i = i0 + li;
    if (li >= n) return;
    const uint8_t v = ph[i];
    uint8_t pm;
    if (v >= 252) { t2[li] = t2[n + li] = 0; pm = 0; }
    else { float sn, cs; sincospif((float)v / 126.f, &sn, &cs); t2[li] = (uint8_t)__float2int_rn(127.5f + 127.5f * cs); t2[n + li] = (uint8_t)__float2int_rn(127.5f + 127.5f * sn); pm = 1; }
    uint8_t rt0 = 0, rt1 = 0, rm = 0;
    if (rvt) {
        const uint8_t p = pap[i];
        if (p == 255) rm = 0; else if (p < 127) rm = 1; else if (v >= 252) rm = 0; else { if (v < 126) rt0 = 255; else rt1 = 255; rm = 1; }
    }
    float g[3]; const int ok = phase_grad(ph, i, D, H, W, s, g);
    const float rho = ok ? sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) : 0.f;
    if (packed_w > 1.f && ok) { const uint8_t pw = packed_wt(rho, um, packed_um, packed_w); if (pm) pm = pw; if (rm) rm = pw; }
    if (rvt) {
        if (vw != 1.f && rm && rt1 == 255) rm = (uint8_t)fminf(255.f, rintf((float)rm * vw));
        rvt[li] = rt0; rvt[n + li] = rt1; rvm[li] = rm;
    }
    m2[li] = pm;
    uint8_t mm = 0; float c7[7] = {0, 0, 0, 0, 0, 0, 0};
    if (ok && rho >= 1e-3f) {
        const float nz = g[0] / rho, ny = g[1] / rho, nx = g[2] / rho, xd = dscale * rho;
        c7[0] = nz * nz; c7[1] = ny * ny; c7[2] = nx * nx; c7[3] = 0.5f + nz * ny; c7[4] = 0.5f + nz * nx; c7[5] = 0.5f + ny * nx; c7[6] = code ? xd / (1.f + xd) : fminf(1.f, xd);
        mm = packed_wt(rho, um, packed_um, packed_w);
        for (int c = 0; c < 7; c++) t7[c * n + li] = (uint8_t)__float2int_rn(255.f * fminf(1.f, fmaxf(0.f, c7[c])));
    } else for (int c = 0; c < 7; c++) t7[c * n + li] = 0;
    m7[li] = mm;
}
extern "C" void nn_slab_targets(const uint8_t *phase, const uint8_t *pap, int d, int h, int w, int s, float dscale, int code, float um, float packed_um, float packed_w, float vw,
                                uint8_t *t2, uint8_t *m2, uint8_t *rvt, uint8_t *rvm, uint8_t *t7, uint8_t *m7, int z0, int z1) {
    const size_t hw = (size_t)h * w, n = (size_t)(z1 - z0) * hw;
    slab_tg_k<<<nblk(n, 256), 256>>>(phase, pap, d, h, w, s, dscale, code, um, packed_um, packed_w, vw, t2, m2, rvt, rvm, t7, m7, (size_t)z0 * hw, n); KCHECK();
}
extern "C" void nn_fill_unlabelled(uint8_t *t, uint8_t *m, const uint8_t *vm, const uint8_t *src, size_t n) { fill_unl_k<<<nblk(n, 256), 256>>>(t, m, vm, src, n); KCHECK(); }
/* diagnostics: non-finite elements of n fp32 / 16-bit values (h16 1 fp16, 2 bf16), added to *cnt (device) */
__global__ void count_nonfinite_k(const void *p, size_t n, int h16, unsigned long long *cnt) {
    unsigned long long c = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        if (h16) { const unsigned short v = ((const unsigned short *)p)[i], e = h16 == 1 ? 0x7c00 : 0x7f80; c += (v & e) == e; }
        else c += !isfinite(((const float *)p)[i]);
    }
    if (c) atomicAdd(cnt, c);
}
extern "C" unsigned long long nn_count_nonfinite(const void *p, size_t n, int h16) {
    static unsigned long long *d[16]; int dev = 0; cudaGetDevice(&dev);
    if (!d[dev]) CK(cudaMalloc(&d[dev], sizeof **d));
    cudaMemsetAsync(d[dev], 0, sizeof **d);
    count_nonfinite_k<<<1024, 256>>>(p, n, h16, d[dev]); KCHECK();
    unsigned long long h = 0; CK(cudaMemcpy(&h, d[dev], sizeof h, cudaMemcpyDeviceToHost));
    return h;
}
/* inference guard (predict, unroll audit 11-14 #16): cnt[2] += the non-finite values of one forward's logits, then folded on the device
   (same stream, no sync): cnt[0] += cnt[2], cnt[1] += (cnt[2] != 0), cnt[2] = 0. Read once at the end (nn_nonfinite_read) */
__global__ void nonfinite_fold_k(unsigned long long *cnt) { if (cnt[2]) { cnt[0] += cnt[2]; cnt[1]++; cnt[2] = 0; } }
extern "C" void nn_nonfinite_acc(const void *p, size_t n, int h16, unsigned long long *cnt) {
    count_nonfinite_k<<<n < (size_t)1024 * 256 ? nblk(n, 256) : 1024, 256>>>(p, n, h16, cnt + 2); KCHECK();
    nonfinite_fold_k<<<1, 1>>>(cnt); KCHECK();
}
extern "C" void nn_ridge_u8(const uint8_t *p, const void *x, int xfmt, int d, int h, int w, int thr, uint8_t *out) {
    const size_t n = (size_t)d * h * w;
    if (xfmt == 1) ridge_k<__half><<<nblk(n, 256), 256>>>(p, (const __half *)x, d, h, w, thr, out);
    else if (xfmt == 2) ridge_k<__nv_bfloat16><<<nblk(n, 256), 256>>>(p, (const __nv_bfloat16 *)x, d, h, w, thr, out);
    else ridge_k<float><<<nblk(n, 256), 256>>>(p, (const float *)x, d, h, w, thr, out);
    KCHECK();
}
extern "C" void nn_pred_input_mx(const uint8_t *ct, int W, float mean, float isd, const float *dyo, const float *dxo, int axis, int z0, int nz, void *y, int h16, int bits) {
    lp_pred_input_mx(ct, W, mean, isd, dyo, dxo, axis, z0, nz, y, !h16 ? 0 : g_h16 ? 2 : 1, bits); KCHECK();
}
extern "C" void nn_pred_input_mx8(const uint8_t *ct, int W, float mean, float isd, const float *dyo, const float *dxo, int axis, int z0, int nz, void *y, int h16) {
    lp_pred_input_mx8(ct, W, mean, isd, dyo, dxo, axis, z0, nz, y, !h16 ? 0 : g_h16 ? 2 : 1); KCHECK();
}
extern "C" void nn_pred_input_d(const uint8_t *ct, int D, int W, float mean, float isd, const float *dyo, const float *dxo, int axis, void *x, int h16) {
    size_t n = (size_t)D * W * W;
    if (!h16) pred_in_k<float><<<nblk(n, 256), 256>>>(ct, D, W, mean, isd, dyo, dxo, axis, (float *)x);
    else if (g_h16) pred_in_k<f16><<<nblk(n, 256), 256>>>(ct, D, W, mean, isd, dyo, dxo, axis, (f16 *)x);
    else pred_in_k<bf16><<<nblk(n, 256), 256>>>(ct, D, W, mean, isd, dyo, dxo, axis, (bf16 *)x);
    KCHECK();
}
extern "C" void nn_pred_input(const uint8_t *ct, int W, float mean, float isd, const float *dyo, const float *dxo, int axis, void *x, int h16) {
    if (!ct || !x) { fprintf(stderr, "nn_pred_input: null %s buffer\n", ct ? "input" : "CT"); abort(); }   /* (a missing scratch, e.g. an MX-only caller with MX off: a clear stop, not a GPU write to 0) */
    nn_pred_input_d(ct, W, W, mean, isd, dyo, dxo, axis, x, h16);
}
/* half-resolution networks (unet_cfg.half_res, nn.h nn_half_*) */
template <typename T> __global__ void half_in_k(const T *x, int n, int C, int d, int h, int w, int mode, T *y) {   /* one thread per half voxel */
    const size_t hv = (size_t)d * h * w, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)n * hv) return;
    const int b = (int)(i / hv); const size_t v = i % hv;
    const int z = (int)(v / ((size_t)h * w)), yy = (int)(v / w % h), xx = (int)(v % w);
    const size_t H = 2 * (size_t)h, Wf = 2 * (size_t)w, fv = 8 * hv, f0 = ((size_t)2 * z * H + 2 * yy) * Wf + 2 * xx;
    T *yo = y + (size_t)b * (mode == 2 ? 8 : C) * hv + v;
    for (int c = 0; c < C; c++) {
        const T *xc = x + ((size_t)b * C + c) * fv + f0;
        float q[8], s = 0.f;
        for (int k = 0; k < 8; k++) { q[k] = ldv(xc, ((k >> 2) * H + (k >> 1 & 1)) * Wf + (k & 1)); s += q[k]; }
        const float m = 0.125f * s;
        stv(yo, (size_t)c * hv, m);
        if (mode == 2 && c == 0) {   /* the CT block's first-order Haar details along z, y, x and its mean absolute deviation */
            float g[3] = {0.f, 0.f, 0.f}, a = 0.f;
            for (int k = 0; k < 8; k++) { g[0] += k & 4 ? q[k] : -q[k]; g[1] += k & 2 ? q[k] : -q[k]; g[2] += k & 1 ? q[k] : -q[k]; a += fabsf(q[k] - m); }
            for (int e = 0; e < 3; e++) stv(yo, (size_t)(4 + e) * hv, 0.125f * g[e]);
            stv(yo, (size_t)7 * hv, 0.125f * a);
        }
    }
}
/* weight of coarse sample j in the 2x linear interpolation at fine index f (n coarse samples, edge-clamped) */
__device__ __forceinline__ float half_tw(int f, int j, int n) {
    const int i = f >> 1, o = f & 1 ? min(i + 1, n - 1) : max(i - 1, 0);
    return (i == j ? 0.75f : 0.f) + (o == j ? 0.25f : 0.f);
}
template <typename T> __global__ void half_out_k(const T *lg, int n, int C, int d, int h, int w, int mode, float *y) {   /* one thread per full voxel */
    const size_t hv = (size_t)d * h * w, fv = 8 * hv, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)n * C * fv) return;
    const size_t bc = i / fv, v = i % fv;
    const int H = 2 * h, Wf = 2 * w, z = (int)(v / ((size_t)H * Wf)), yy = (int)(v / Wf % H), xx = (int)(v % Wf);
    if (mode == 2) {
        const int k = (z & 1) * 4 + (yy & 1) * 2 + (xx & 1);
        y[i] = ldv(lg, (bc * 8 + k) * hv + ((size_t)(z >> 1) * h + (yy >> 1)) * w + (xx >> 1));
        return;
    }
    const T *l = lg + bc * hv;
    int iz[2] = {z >> 1, z & 1 ? min((z >> 1) + 1, d - 1) : max((z >> 1) - 1, 0)}, iy[2] = {yy >> 1, yy & 1 ? min((yy >> 1) + 1, h - 1) : max((yy >> 1) - 1, 0)},
        ix[2] = {xx >> 1, xx & 1 ? min((xx >> 1) + 1, w - 1) : max((xx >> 1) - 1, 0)};
    float s = 0.f;
    for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int c = 0; c < 2; c++)
        s += (a ? 0.25f : 0.75f) * (b ? 0.25f : 0.75f) * (c ? 0.25f : 0.75f) * ldv(l, ((size_t)iz[a] * h + iy[b]) * w + ix[c]);
    y[i] = s;
}
template <typename T> __global__ void half_grad_k(const T *g, int n, int C, int d, int h, int w, int mode, T *gh) {   /* one thread per half voxel and channel */
    const size_t hv = (size_t)d * h * w, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)n * C * hv) return;
    const size_t bc = i / hv, v = i % hv;
    const int z = (int)(v / ((size_t)h * w)), yy = (int)(v / w % h), xx = (int)(v % w), H = 2 * h, Wf = 2 * w;
    const T *gc = g + bc * 8 * hv;
    if (mode == 2) {
        for (int k = 0; k < 8; k++) stv(gh, (bc * 8 + k) * hv + v, ldv(gc, ((size_t)(2 * z + (k >> 2)) * H + 2 * yy + (k >> 1 & 1)) * Wf + 2 * xx + (k & 1)));
        return;
    }
    float s = 0.f;
    for (int fz = max(2 * z - 1, 0); fz <= min(2 * z + 2, 2 * d - 1); fz++) {
        const float wz = half_tw(fz, z, d); if (wz == 0.f) continue;
        for (int fy = max(2 * yy - 1, 0); fy <= min(2 * yy + 2, H - 1); fy++) {
            const float wy = wz * half_tw(fy, yy, h); if (wy == 0.f) continue;
            for (int fx = max(2 * xx - 1, 0); fx <= min(2 * xx + 2, Wf - 1); fx++) {
                const float wx = half_tw(fx, xx, w); if (wx == 0.f) continue;
                s += wy * wx * ldv(gc, ((size_t)fz * H + fy) * Wf + fx);
            }
        }
    }
    stv(gh, i, s);
}
extern "C" void nn_half_input(const void *x, shape5 s, int mode, void *y, int h16) {
    const int d = s.d / 2, h = s.h / 2, w = s.w / 2; const size_t n = (size_t)s.n * d * h * w;
    if (!h16) half_in_k<float><<<nblk(n, 256), 256>>>((const float *)x, s.n, s.c, d, h, w, mode, (float *)y);
    else if (g_h16) half_in_k<f16><<<nblk(n, 256), 256>>>((const f16 *)x, s.n, s.c, d, h, w, mode, (f16 *)y);
    else half_in_k<bf16><<<nblk(n, 256), 256>>>((const bf16 *)x, s.n, s.c, d, h, w, mode, (bf16 *)y);
    KCHECK();
}
extern "C" void nn_half_output(const void *lg, int lh16, shape5 hs, int mode, float *y) {
    const size_t n = 8 * shape_numel(hs);
    if (lh16) half_out_k<f16><<<nblk(n, 256), 256>>>((const f16 *)lg, hs.n, hs.c, hs.d, hs.h, hs.w, mode, y);
    else half_out_k<float><<<nblk(n, 256), 256>>>((const float *)lg, hs.n, hs.c, hs.d, hs.h, hs.w, mode, y);
    KCHECK();
}
extern "C" void nn_half_grad(const void *g, int g16, shape5 hs, int mode, void *gh) {
    const size_t n = shape_numel(hs);
    if (!g16) half_grad_k<float><<<nblk(n, 256), 256>>>((const float *)g, hs.n, hs.c, hs.d, hs.h, hs.w, mode, (float *)gh);
    else if (g_h16) half_grad_k<f16><<<nblk(n, 256), 256>>>((const f16 *)g, hs.n, hs.c, hs.d, hs.h, hs.w, mode, (f16 *)gh);
    else half_grad_k<bf16><<<nblk(n, 256), 256>>>((const bf16 *)g, hs.n, hs.c, hs.d, hs.h, hs.w, mode, (bf16 *)gh);
    KCHECK();
}
extern "C" void nn_lowres_input(const void *x, shape5 s, int div, int mode, void *tmp, void *y, int h16) {
    if (div == 2) { nn_half_input(x, s, mode, y, h16); return; }
    nn_half_input(x, s, 1, tmp, h16);
    shape5 t = s; t.d /= 2; t.h /= 2; t.w /= 2;
    nn_half_input(tmp, t, mode, y, h16);
}
extern "C" void nn_lowres_output(const void *lg, int lh16, shape5 qs, int div, int mode, float *tmp, float *y) {
    if (div == 2) { nn_half_output(lg, lh16, qs, mode, y); return; }
    nn_half_output(lg, lh16, qs, mode, tmp);
    shape5 t = qs; t.d *= 2; t.h *= 2; t.w *= 2;
    nn_half_output(tmp, 0, t, 1, y);
}
extern "C" void nn_lowres_grad(const void *g, int g16, shape5 qs, int div, int mode, void *tmp, void *gh) {
    if (div == 2) { nn_half_grad(g, g16, qs, mode, gh); return; }
    shape5 t = qs; t.d *= 2; t.h *= 2; t.w *= 2;
    nn_half_grad(g, g16, t, 1, tmp);
    nn_half_grad(tmp, g16, qs, mode, gh);
}
/* the logits handed to the prediction readers below and to nn_fit_accum_d: fp32, or fp16 after nn_set_logits_h16(1) (nn_loss.cu;
   predict sets it after each forward from unet_logits_h16) */
template <typename LT> __global__ void pred_out_k(const LT *lg, const uint8_t *ct, size_t n, uint8_t *out) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = ct[i] ? (uint8_t)(255.f / (1.f + __expf(-lgv(lg, i))) + 0.5f) : 0;
}
#define LGT(CALL) do { if (g_logits_h16) { const f16 *lgt = (const f16 *)lg; CALL; } else { const float *lgt = lg; CALL; } } while (0)
extern "C" void nn_pred_output(const float *lg, const uint8_t *ct, size_t n, uint8_t *out) { LGT((pred_out_k<<<nblk(n, 256), 256>>>(lgt, ct, n, out))); KCHECK(); }
static int g_pred_iso = 1;   /* predict --iso: outputs only where CT >= this (1: CT > 0) */
extern "C" void nn_set_pred_iso(int t) { g_pred_iso = t < 1 ? 1 : t; }
extern "C" int nn_get_pred_iso(void) { return g_pred_iso; }
/* the window voxels a place writes: the interior ([hz, D - hz) x [halo, W - halo)^2) inside the shard ([-o, e - o)): lo / n per axis. The
   place kernels run one thread per voxel of this box (a thread per interior voxel, most of them outside the shard, was 100 ms of a
   640^3 latent window's 235 with one window per 4^3 shards: 64 launches over 512^3) */
typedef struct { int z0, y0, x0, nz, ny, nx; } place_box;
static place_box place_isect(int D, int W, int hz, int halo, int oz, int oy, int ox, int ez, int ey, int ex) {
    place_box b; const int z1 = min(D - hz, ez - oz), y1 = min(W - halo, ey - oy), x1 = min(W - halo, ex - ox);
    b.z0 = max(hz, -oz); b.y0 = max(halo, -oy); b.x0 = max(halo, -ox);
    b.nz = max(z1 - b.z0, 0); b.ny = max(y1 - b.y0, 0); b.nx = max(x1 - b.x0, 0);
    return b;
}
template <typename LT> __global__ void pred_place_k(const LT *lg, const uint8_t *ct, place_box B, int W, int oz, int oy, int ox, int shard, uint8_t *dsh, int iso) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;   /* a D x W x W window, interior planes [hz, D - hz) */
    if (i >= (size_t)B.nz * B.ny * B.nx) return;
    const int x = B.x0 + (int)(i % B.nx), y = B.y0 + (int)((i / B.nx) % B.ny), z = B.z0 + (int)(i / ((size_t)B.ny * B.nx));
    const int gz = oz + z, gy = oy + y, gx = ox + x;
    const size_t k = ((size_t)z * W + y) * W + x;
    dsh[((size_t)gz * shard + gy) * shard + gx] = ct[k] >= iso ? (uint8_t)(255.f / (1.f + __expf(-lgv(lg, k))) + 0.5f) : 0;
}
extern "C" void nn_pred_place_d(const float *lg, const uint8_t *ct, int D, int W, int hz, int halo, int oz, int oy, int ox, int ez, int ey, int ex, int shard, uint8_t *dsh) {
    const place_box B = place_isect(D, W, hz, halo, oz, oy, ox, ez, ey, ex); const size_t n = (size_t)B.nz * B.ny * B.nx;
    if (!n) return;
    LGT((pred_place_k<<<nblk(n, 256), 256>>>(lgt, ct, B, W, oz, oy, ox, shard, dsh, g_pred_iso))); KCHECK();
}
extern "C" void nn_pred_place(const float *lg, const uint8_t *ct, int W, int halo, int oz, int oy, int ox, int ez, int ey, int ex, int shard, uint8_t *dsh) {
    nn_pred_place_d(lg, ct, W, W, halo, halo, oz, oy, ox, ez, ey, ex, shard, dsh);
}
/* the CT window's nonzero voxels as bits (word k >> 5, bit k & 31): the output mask of pred_place when the uint8 window does not
   survive the forward (predict keeps the CT in the network's level-0 skip buffer) */
__global__ void pred_ctmask_k(const uint8_t *ct, size_t n, uint32_t *bits, int t) {
    const size_t w = blockIdx.x * (size_t)blockDim.x + threadIdx.x, i0 = w * 32;
    if (i0 >= n) return;
    uint32_t m = 0;
    for (int j = 0; j < 32 && i0 + j < n; j++) m |= (uint32_t)(ct[i0 + j] >= t) << j;
    bits[w] = m;
}
extern "C" void nn_pred_ctmask(const uint8_t *ct, size_t n, uint32_t *bits) { pred_ctmask_k<<<nblk((n + 31) / 32, 256), 256>>>(ct, n, bits, 1); KCHECK(); }
/* predict --iso: the bit plane of CT >= t (the probability outputs' mask; the fit keeps the material mask of nn_pred_ctmask) */
extern "C" void nn_pred_ctmask_t(const uint8_t *ct, size_t n, uint32_t *bits, int t) { pred_ctmask_k<<<nblk((n + 31) / 32, 256), 256>>>(ct, n, bits, t < 1 ? 1 : t); KCHECK(); }
template <typename LT> __global__ void pred_place_m_k(const LT *lg, const uint32_t *bits, place_box B, int W, int oz, int oy, int ox, int shard, uint8_t *dsh) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)B.nz * B.ny * B.nx) return;
    const int x = B.x0 + (int)(i % B.nx), y = B.y0 + (int)((i / B.nx) % B.ny), z = B.z0 + (int)(i / ((size_t)B.ny * B.nx));
    const int gz = oz + z, gy = oy + y, gx = ox + x;
    const size_t k = ((size_t)z * W + y) * W + x;
    dsh[((size_t)gz * shard + gy) * shard + gx] = (bits[k >> 5] >> (k & 31)) & 1u ? (uint8_t)(255.f / (1.f + __expf(-lgv(lg, k))) + 0.5f) : 0;
}
extern "C" void nn_pred_place_m_d(const float *lg, const uint32_t *bits, int D, int W, int hz, int halo, int oz, int oy, int ox, int ez, int ey, int ex, int shard, uint8_t *dsh) {
    const place_box B = place_isect(D, W, hz, halo, oz, oy, ox, ez, ey, ex); const size_t n = (size_t)B.nz * B.ny * B.nx;
    if (!n) return;
    LGT((pred_place_m_k<<<nblk(n, 256), 256>>>(lgt, bits, B, W, oz, oy, ox, shard, dsh))); KCHECK();
}
extern "C" void nn_pred_place_m(const float *lg, const uint32_t *bits, int W, int halo, int oz, int oy, int ox, int ez, int ey, int ex, int shard, uint8_t *dsh) {
    nn_pred_place_m_d(lg, bits, W, W, halo, halo, oz, oy, ox, ez, ey, ex, shard, dsh);
}
/* a window held as planes [zoff, zoff + D) (one half of a split window): its window planes [zlo, zhi) (owned, inside the interior) */
template <typename LT> __global__ void pred_place_mz_k(const LT *lg, const uint32_t *bits, int W, int halo, int zlo, int nz, int zoff, int oz, int oy, int ox, int ez, int ey, int ex, int shard, uint8_t *dsh) {
    const int I = W - 2 * halo;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)nz * I * I) return;
    const int x = halo + (int)(i % I), y = halo + (int)((i / I) % I), z = zlo + (int)(i / ((size_t)I * I));
    const int gz = oz + z, gy = oy + y, gx = ox + x;
    if (gz < 0 || gz >= ez || gy < 0 || gy >= ey || gx < 0 || gx >= ex) return;
    const size_t k = ((size_t)(z - zoff) * W + y) * W + x;
    dsh[((size_t)gz * shard + gy) * shard + gx] = (bits[k >> 5] >> (k & 31)) & 1u ? (uint8_t)(255.f / (1.f + __expf(-lgv(lg, k))) + 0.5f) : 0;
}
extern "C" void nn_pred_place_mz(const float *lg, const uint32_t *bits, int W, int halo, int zlo, int zhi, int zoff, int oz, int oy, int ox, int ez, int ey, int ex, int shard, uint8_t *dsh) {
    if (zlo < halo) zlo = halo;
    if (zhi > W - halo) zhi = W - halo;
    if (zhi <= zlo) return;
    const size_t I = (size_t)(W - 2 * halo);
    LGT((pred_place_mz_k<<<nblk((size_t)(zhi - zlo) * I * I, 256), 256>>>(lgt, bits, W, halo, zlo, zhi - zlo, zoff, oz, oy, ox, ez, ey, ex, shard, dsh))); KCHECK();
}
__global__ void pred_stats_k(const uint8_t *ct, size_t n, unsigned long long *acc) {
    unsigned long long nz = 0, sm = 0, sq = 0;
    for (size_t i = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) * 16; i < n; i += (size_t)gridDim.x * blockDim.x * 16) {
        if (i + 16 <= n && !(((uintptr_t)(ct + i)) & 15)) {
            const uint4 u = *(const uint4 *)(ct + i);
            const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int b = 0; b < 4; b++) { const unsigned v = (w[j] >> (8 * b)) & 255u; nz += v != 0; sm += v; sq += v * v; }
        } else for (size_t j = i; j < n && j < i + 16; j++) { const unsigned v = ct[j]; nz += v != 0; sm += v; sq += v * v; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) { nz += __shfl_xor_sync(0xffffffffu, nz, o); sm += __shfl_xor_sync(0xffffffffu, sm, o); sq += __shfl_xor_sync(0xffffffffu, sq, o); }
    if ((threadIdx.x & 31) == 0) { atomicAdd(acc, nz); atomicAdd(acc + 1, sm); atomicAdd(acc + 2, sq); }
}
extern "C" void nn_pred_stats(const uint8_t *ct, size_t n, void *scratch, size_t *nz, double *sum, double *sq) {
    unsigned long long *acc = (unsigned long long *)scratch, h[3];
    cudaMemsetAsync(acc, 0, 3 * sizeof *acc);
    pred_stats_k<<<256, 256>>>(ct, n, acc); KCHECK();
    h[0] = h[1] = h[2] = 0;
    CK(cudaMemcpy(h, acc, sizeof h, cudaMemcpyDeviceToHost));   /* (a failed copy: the sticky error, not silent zeros; audit mini/errpaths 6) */
    *nz = (size_t)h[0]; *sum = (double)h[1]; *sq = (double)h[2];
}
static unsigned long long *g_ps_host[16]; static cudaEvent_t g_ps_ev[16];   /* nn_pred_stats_start / _finish, per device */   /* mgpu: per-device */
extern "C" void nn_pred_stats_start(const uint8_t *ct, size_t n, void *scratch) {
    int dev = 0; cudaGetDevice(&dev); dev &= 15;
    if (!g_ps_host[dev]) { CK(cudaMallocHost((void **)&g_ps_host[dev], 3 * sizeof(unsigned long long))); CK(cudaEventCreateWithFlags(&g_ps_ev[dev], cudaEventDisableTiming)); }
    unsigned long long *acc = (unsigned long long *)scratch;
    cudaMemsetAsync(acc, 0, 3 * sizeof *acc);
    pred_stats_k<<<256, 256>>>(ct, n, acc); KCHECK();
    cudaMemcpyAsync(g_ps_host[dev], acc, 3 * sizeof *acc, cudaMemcpyDeviceToHost, 0); cudaEventRecord(g_ps_ev[dev], 0);
}
extern "C" void nn_pred_stats_finish(size_t *nz, double *sum, double *sq) {
    int dev = 0; cudaGetDevice(&dev); dev &= 15;
    CK(cudaEventSynchronize(g_ps_ev[dev]));
    const unsigned long long *h = g_ps_host[dev]; *nz = (size_t)h[0]; *sum = (double)h[1]; *sq = (double)h[2];
}
extern "C" void nn_up2_fwd_gn_into(const float *x, shape5 xs, const nn_gn_t *g, float *y, int ctot, int c0) {
    const gnp_t gp = to_gnp(g);
    if (ISMX(x)) { if (!ISMX(y) || ctot != xs.c || c0) { fprintf(stderr, "up2: MX input needs a whole MX output tensor (y MX %d, ctot %d, c %d, c0 %d)\n", MXDT(y), ctot, xs.c, c0); abort(); } lp_up2_fwd_mx(x, MXDT(x), xs, y, MXDT(y), gp); KCHECK(); return; }
    dim3 grid(nblk(2 * xs.w, 32), nblk(2 * xs.h, 8), (unsigned)(nblk(2 * xs.d, 4) * xs.n * xs.c));
    if (ABF && g_h16) up2_f_k<f16, f16><<<grid, 256>>>((const f16 *)x, (f16 *)y, xs.n, xs.c, xs.d, xs.h, xs.w, ctot, c0, gp);
    else if (ABF) up2_f_k<bf16, bf16><<<grid, 256>>>((const bf16 *)x, (bf16 *)y, xs.n, xs.c, xs.d, xs.h, xs.w, ctot, c0, gp);
    else up2_f_k<float, float><<<grid, 256>>>(x, y, xs.n, xs.c, xs.d, xs.h, xs.w, ctot, c0, gp);
    KCHECK();
}
extern "C" void nn_up2_fwd_into(const float *x, shape5 xs, float *y, int ctot, int c0) { nn_up2_fwd_gn_into(x, xs, nullptr, y, ctot, c0); }
extern "C" void nn_up2_fwd(const float *x, shape5 xs, float *y) { nn_up2_fwd_into(x, xs, y, xs.c, 0); }
extern "C" void nn_up2_fwd_mx_range(const float *x, shape5 xs, int c0, int nc, float *y) {
    if (!ISMX(x) || !ISMX(y) || c0 % 32 || nc % 32) { fprintf(stderr, "nn_up2_fwd_mx_range: MX tensors and 32-channel blocks only\n"); abort(); }
    lp_up2_fwd_mx_blocks(x, MXDT(x), xs, c0 / 32, nc / 32, y, MXDT(y)); KCHECK();
}
__global__ void add_rows_k(float *d, size_t dld, const float *s, size_t sld, int rows, size_t cols) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * cols) return;
    const size_t r = i / cols, c = i % cols;
    d[r * dld + c] += s[r * sld + c];
}
extern "C" void nn_add_rows(float *dst, size_t dld, const float *src, size_t sld, int rows, size_t cols) {
    if (rows < 1 || !cols) return;
    add_rows_k<<<nblk((size_t)rows * cols, 256), 256>>>(dst, dld, src, sld, rows, cols); KCHECK();
}
extern "C" void nn_up2_bwd_into(const float *gy, shape5 xs, float *gx, int ctot, int c0) {
    if (ISMX(gy)) { if (!ISMX(gx)) { fprintf(stderr, "up2_bwd: MX gy needs an MX gx\n"); abort(); } const unsigned osr_ = MXDT(gx) == 4 ? sr_seed() : 0u; if (ctot == xs.c && !c0) lp_up2_bwd_mx(gy, xs, gx, MXDT(gy), MXDT(gx), osr_); else lp_up2_bwd_mx_slice(gy, xs, gx, ctot, c0, MXDT(gy), MXDT(gx), osr_); KCHECK(); return; }
    dim3 grid(nblk(xs.w, 8), nblk(xs.h, 8), (unsigned)(nblk(xs.d, 4) * xs.n * xs.c));
    if (GBF && g_h16) up2_b_k<f16, f16><<<grid, 256>>>((const f16 *)gy, (f16 *)gx, xs.n * xs.c, xs.d, xs.h, xs.w, xs.c, ctot, c0);
    else if (GBF) up2_b_k<bf16, bf16><<<grid, 256>>>((const bf16 *)gy, (bf16 *)gx, xs.n * xs.c, xs.d, xs.h, xs.w, xs.c, ctot, c0);
    else up2_b_k<float, float><<<grid, 256>>>(gy, gx, xs.n * xs.c, xs.d, xs.h, xs.w, xs.c, ctot, c0);
    KCHECK();
}
extern "C" void nn_up2_bwd(const float *gy, shape5 xs, float *gx) { nn_up2_bwd_into(gy, xs, gx, xs.c, 0); }
__global__ void concat_k(const float *a, int ca, const float *b, int cb, float *y, int N, size_t S, int fwd) {
    int C = ca + cb;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * C * S) return;
    int c = (int)((i / S) % C), n = (int)(i / (S * C));
    size_t s = i % S;
    float *src = c < ca ? (float *)a + ((size_t)n * ca + c) * S + s : (float *)b + ((size_t)n * cb + c - ca) * S + s;
    if (fwd) y[i] = *src; else *src = y[i];
}
extern "C" void nn_concat_fwd(const float *a, int ca, const float *b, int cb, shape5 s, float *y) {
    size_t S = shape_spatial(s), n = (size_t)s.n * (ca + cb) * S;
    concat_k<<<nblk(n, 256), 256>>>(a, ca, b, cb, y, s.n, S, 1);
    KCHECK();
}
extern "C" void nn_concat_bwd(const float *gy, int ca, int cb, shape5 s, float *ga, float *gb) {
    size_t S = shape_spatial(s), n = (size_t)s.n * (ca + cb) * S;
    concat_k<<<nblk(n, 256), 256>>>(ga, ca, gb, cb, (float *)gy, s.n, S, 0);
    KCHECK();
}

/* the aux input channel (train / predict --aux): uint8 -> v / 127.5 - 1 in the input format (as the sampler writes it) */
template <typename HT> __global__ void aux_in_k(const uint8_t *a, size_t n, HT *x) { const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) x[i] = f2h<HT>((float)a[i] * (1.f / 127.5f) - 1.f); }
extern "C" void nn_aux_input(const uint8_t *a, size_t n, void *x, int h16) {
    if (!h16) aux_in_k<float><<<nblk(n, 256), 256>>>(a, n, (float *)x);
    else if (g_h16) aux_in_k<f16><<<nblk(n, 256), 256>>>(a, n, (f16 *)x);
    else aux_in_k<bf16><<<nblk(n, 256), 256>>>(a, n, (bf16 *)x);
    KCHECK();
}

/* deep supervision targets: B x C x D x H x W uint8 targets and B x D x H x W mask pooled by f per axis (dims divisible by f): the target
   is the maximum over the block's masked voxels, the mask 1 where the block has any */
__global__ void pool_targets_k(const uint8_t *t, const uint8_t *m, int B, int C, int D, int H, int W, int f, uint8_t *to, uint8_t *mo) {
    const int Dq = D / f, Hq = H / f, Wq = W / f; const size_t Sq = (size_t)Dq * Hq * Wq, S = (size_t)D * H * W;
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)B * Sq) return;
    const int b = (int)(i / Sq); const size_t v = i % Sq;
    const int z = (int)(v / ((size_t)Hq * Wq)), y = (int)((v / Wq) % Hq), x = (int)(v % Wq);
    uint8_t any = 0, mx[16] = {0};
    for (int dz = 0; dz < f; dz++) for (int dy = 0; dy < f; dy++) for (int dx = 0; dx < f; dx++) {
        const size_t k = ((size_t)(z * f + dz) * H + (y * f + dy)) * W + (x * f + dx);
        if (!m[(size_t)b * S + k]) continue;
        any = 1;
        for (int c = 0; c < C && c < 16; c++) { const uint8_t q = t[((size_t)b * C + c) * S + k]; if (q > mx[c]) mx[c] = q; }
    }
    mo[i] = any;
    for (int c = 0; c < C && c < 16; c++) to[((size_t)b * C + c) * Sq + v] = mx[c];
}
extern "C" void nn_pool_targets(const uint8_t *t, const uint8_t *m, int B, int C, int D, int H, int W, int f, uint8_t *to, uint8_t *mo) {
    const size_t n = (size_t)B * (D / f) * (H / f) * (W / f);
    pool_targets_k<<<nblk(n, 256), 256>>>(t, m, B, C, D, H, W, f, to, mo); KCHECK();
}
/* --phase-trunc (robust phase loss): the phase mask m (head slab, the fp16 cos / sin logits lc, ls and the targets t of nn_phase_targets)
   loses every voxel where the network is confident (|predicted phasor| >= kappa) and disagrees with its label by more than tau turns:
   a truncated loss (cf. truncated Lq, Zhang & Sabuncu 2018): a wrong label on packed sheets contributes nothing instead of the largest
   gradient, while every voxel the network is unsure about or agrees with keeps the full BCE. cnt[0] += labelled voxels, cnt[1] += dropped */
__global__ void phase_trunc_k(const __half *lc, const __half *ls, const uint8_t *t, uint8_t *m, size_t n, float tau, float kappa, unsigned long long *cnt) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    int known = 0, drop = 0;
    if (i < n && m[i]) {
        known = 1;
        const float pc = 2.f / (1.f + __expf(-__half2float(lc[i]))) - 1.f, ps = 2.f / (1.f + __expf(-__half2float(ls[i]))) - 1.f;
        if (pc * pc + ps * ps >= kappa * kappa) {
            const float tc = t[i] / 127.5f - 1.f, ts = t[n + i] / 127.5f - 1.f;
            const float d = atan2f(pc * ts - ps * tc, pc * tc + ps * ts) * 0.15915494f;
            if (fabsf(d) > tau) { m[i] = 0; drop = 1; }
        }
    }
    const unsigned bk = __ballot_sync(0xffffffffu, known), bd = __ballot_sync(0xffffffffu, drop);
    if ((threadIdx.x & 31) == 0) { if (bk) atomicAdd(&cnt[0], (unsigned long long)__popc(bk)); if (bd) atomicAdd(&cnt[1], (unsigned long long)__popc(bd)); }
}
static unsigned long long *g_ptrunc_cnt[64];   /* per device */
extern "C" void nn_phase_trunc(const void *lc, const void *ls, const uint8_t *t, uint8_t *m, size_t n, float tau, float kappa) {
    int dev = 0; cudaGetDevice(&dev); if (dev < 0 || dev >= 64) dev = 0;
    if (!g_ptrunc_cnt[dev]) { CK(cudaMalloc(&g_ptrunc_cnt[dev], 2 * sizeof(unsigned long long))); CK(cudaMemset(g_ptrunc_cnt[dev], 0, 2 * sizeof(unsigned long long))); }
    phase_trunc_k<<<nblk(n, 256), 256>>>((const __half *)lc, (const __half *)ls, t, m, n, tau, kappa, g_ptrunc_cnt[dev]); KCHECK();
}
extern "C" void nn_phase_trunc_counts(unsigned long long out[2]) {   /* every device's, since the last call (then reset); zeros before the first use */
    out[0] = out[1] = 0; int cur = 0; cudaGetDevice(&cur);
    for (int dev = 0; dev < 64; dev++) {
        if (!g_ptrunc_cnt[dev]) continue;
        unsigned long long c[2]; cudaSetDevice(dev);
        CK(cudaMemcpy(c, g_ptrunc_cnt[dev], sizeof c, cudaMemcpyDeviceToHost)); CK(cudaMemset(g_ptrunc_cnt[dev], 0, sizeof c)); out[0] += c[0]; out[1] += c[1];
    }
    cudaSetDevice(cur);
}

/* train --sheet-mask LO,HI: the phase loss weight of the labelled sheet voxels (phase exactly 0: the pair rule writes 0 on every stamped
   voxel, a gap voxel never reads 0) scaled by 0 at a local sheet spacing (1 / |grad phase|, voxels) of LO or less and 1 at HI or more.
   A stamped voxel lies up to 0.87 voxel off its mesh, so its true phase is off by up to 0.87 / sp turn: rms 0.13-0.19 at sp 2-3, 0.10 at
   4, 0.06 at 6, 0.05 at 8 (oblique sheets; tests/test_phaselab.c), and 33-65 % of the voxels at sp 2-3 are such voxels (DESIGN 2026-11-14).
   The rate is pg_rate's (any known axis neighbours, not the full stencil); none known keeps the weight. */
__global__ void sheet_mask_k(const uint8_t *ph, int D, int H, int W, int s, float lo, float hi, uint8_t *m, size_t i0, size_t n) {
    const size_t li = blockIdx.x * (size_t)blockDim.x + threadIdx.x, i = i0 + li;
    if (li >= n || !m[li] || ph[i] != 0) return;
    const float rho = pg_rate(ph, i, D, H, W); if (rho == 0.f) return;
    const float f = pg_sheet_f(rho, lo, hi);
    m[li] = (uint8_t)rintf((float)m[li] * f);
}
extern "C" void nn_sheet_mask_z(const uint8_t *phase, int d, int h, int w, int s, float lo, float hi, uint8_t *m, int z0, int z1) {
    if (!(hi > lo)) return;
    const size_t hw = (size_t)h * w, n = (size_t)(z1 - z0) * hw;
    sheet_mask_k<<<nblk(n, 256), 256>>>(phase, d, h, w, s, lo, hi, m, (size_t)z0 * hw, n); KCHECK();
}
