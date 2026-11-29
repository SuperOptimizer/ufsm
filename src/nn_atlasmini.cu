/* ufsm atlas-mini's window blend on the device (src/atlasmini.c): gather a 128^3 window from the device CT region, accumulate its ramp-
   weighted sigmoid into a ring of z planes, finish planes to uint8. On the host the blend took 25 % of the wall time (2026-11-28). */
#include "xnet.h"
#include "lp_mxops.cuh"
#include "lp_common.cuh"
#include <cuda_runtime.h>
#include <stdint.h>

static inline unsigned am_nblk(size_t n, int t) { size_t b = (n + t - 1) / t; return (unsigned)(b > 65535u * 16 ? 65535u * 16 : b); }
__device__ __forceinline__ float am_ramp(int i) { const float d = fminf(i + 0.5f, 127.5f - i); return fminf(1.f, d * (1.f / 32.f)); }

__global__ void k_am_gather(const uint8_t *vol, int Y, int X, int z0, int y0, int x0, uint8_t *tile) {   /* 16 bytes a thread */
    const size_t total = (size_t)128 * 128 * 8;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int q = (int)(i & 7), y = (int)((i >> 3) & 127), z = (int)(i >> 10);
        const uint8_t *s = vol + ((size_t)(z0 + z) * Y + y0 + y) * X + x0 + q * 16;
        uint8_t *d = tile + ((size_t)z * 128 + y) * 128 + q * 16;
        if (((uintptr_t)s & 15) == 0) *(uint4 *)d = *(const uint4 *)s;
        else for (int k = 0; k < 16; k++) d[k] = s[k];
    }
}
__global__ void k_am_blend(float *acc, int ring, int Y, int X, int z0, int y0, int x0, const float *band) {
    const size_t total = (size_t)128 * 128 * 128;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int x = (int)(i & 127), y = (int)((i >> 7) & 127), z = (int)(i >> 14);
        const float w = am_ramp(z) * am_ramp(y) * am_ramp(x) / (1.f + expf(-band[i]));
        acc[((size_t)((z0 + z) % ring) * Y + y0 + y) * X + x0 + x] += w;
    }
}
__global__ void k_am_finish(float *plane, float wz, const float *wy, const float *wx, int Y, int X, uint8_t *out) {
    const size_t total = (size_t)Y * X;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int y = (int)(i / X), x = (int)(i % X);
        const float p = plane[i] / (wz * wy[y] * wx[x]);
        out[i] = (uint8_t)__float2int_rn(fminf(fmaxf(p, 0.f), 1.f) * 255.f); plane[i] = 0.f;
    }
}

extern "C" void am_gather(const uint8_t *vol, int Y, int X, int z0, int y0, int x0, uint8_t *tile) {
    k_am_gather<<<am_nblk((size_t)128 * 128 * 8, 256), 256, 0, (cudaStream_t)xnet_stream()>>>(vol, Y, X, z0, y0, x0, tile);
}
extern "C" void am_blend(float *acc, int ring, int Y, int X, int z0, int y0, int x0, const float *band) {
    k_am_blend<<<am_nblk((size_t)128 * 128 * 128, 256), 256, 0, (cudaStream_t)xnet_stream()>>>(acc, ring, Y, X, z0, y0, x0, band);
}
extern "C" void am_finish(float *plane, float wz, const float *wy, const float *wx, int Y, int X, uint8_t *out) {
    k_am_finish<<<am_nblk((size_t)Y * X, 256), 256, 0, (cudaStream_t)xnet_stream()>>>(plane, wz, wy, wx, Y, X, out);
}
extern "C" void am_zero(void *p, size_t bytes) { cudaMemsetAsync(p, 0, bytes, (cudaStream_t)xnet_stream()); }
extern "C" void am_d2d(void *dst, const void *src, size_t bytes) { cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)xnet_stream()); }

/* ---- the full-resolution decoder tail on the MX conv kernels (UFSM_AM_LP=4 / 8): fp16 NDHWC xnet tensors <-> fp32 planes ---- */
#include <cuda_fp16.h>
__global__ void k_am_planar(const __half *x, int C, size_t S, float *y, int c0) {
    const size_t total = S * C;   /* output-major: coalesced writes, the strided reads hit L2 (a voxel's C values share sectors) */
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int c = (int)(i / S); const size_t v = i % S;
        y[(size_t)(c0 + c) * S + v] = __half2float(x[v * C + c]);
    }
}
__global__ void k_am_gn_res_silu(const float *y, size_t S, int C, int G, const float *g, const float *b, const float *m, const float *r, const float *res, float *out) {
    const size_t total = S * C;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int c = (int)(i / S), q = c / (C / G);
        const float v = (y[i] - m[q]) * r[q] * g[c] + b[c] + res[i];
        out[i] = v / (1.f + expf(-v));
    }
}
__global__ void k_am_head(const float *a, size_t S, int C, const float *w, float b, float *o) {
    for (size_t v = blockIdx.x * (size_t)blockDim.x + threadIdx.x; v < S; v += (size_t)gridDim.x * blockDim.x) {
        float s = b; for (int c = 0; c < C; c++) s += a[(size_t)c * S + v] * w[c];
        o[v] = s;
    }
}
extern "C" void am_planar(const void *x_h16, int C, size_t S, float *y, int c0) {
    k_am_planar<<<am_nblk(S * C, 256), 256, 0, (cudaStream_t)xnet_stream()>>>((const __half *)x_h16, C, S, y, c0);
}
extern "C" void am_gn_res_silu(const float *y, size_t S, int C, int G, const float *g, const float *b, const float *m, const float *r, const float *res, float *out) {
    k_am_gn_res_silu<<<am_nblk(S * C, 256), 256, 0, (cudaStream_t)xnet_stream()>>>(y, S, C, G, g, b, m, r, res, out);
}
extern "C" void am_head(const float *a, size_t S, int C, const float *w, float b, float *o) {
    k_am_head<<<am_nblk(S, 256), 256, 0, (cudaStream_t)xnet_stream()>>>(a, S, C, w, b, o);
}

/* fused MX tail steps (row ri = block * S + v of an N = 1 tensor): the block0 input [u 32 | s 32 | CT, 0 x 31] from the xnet fp16 tensors;
   a block output silu(GN(y) + res) as MX rows (+ fp32 planes for the next residual); the last block output dotted with the band head */
template <int B> __global__ void k_am_in_mx(const __half *u, const __half *s, const __half *ct, size_t S, uint8_t *y) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= 3 * S) return;
    const int blk = (int)(i / S); const size_t v = i % S; float r[32];
    if (blk < 2) { const __half *x = (blk ? s : u) + v * 32;
#pragma unroll
        for (int k = 0; k < 32; k += 2) { const __half2 h = *(const __half2 *)(x + k); r[k] = __low2float(h); r[k + 1] = __high2float(h); } }
    else {
#pragma unroll
        for (int k = 0; k < 32; k++) r[k] = 0.f;
        r[0] = __half2float(ct[v]); }
    mx_store_row_b<B>(y, mx_sc<B>(y, 1, 96, S), i, 32, r);
}
template <int B> __global__ void k_am_out_mx(const uint8_t *yq, size_t S, const float *g, const float *b, const float *m, const float *rs, const float *res, uint8_t *aq, float *af) {
    const size_t v = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (v >= S) return;
    float r[32]; mx_load_row_b<B>(yq, mx_sc<B>((uint8_t *)yq, 1, 32, S), v, 32, r);
#pragma unroll
    for (int c = 0; c < 32; c++) { const int q = c >> 2; const float t = (r[c] - m[q]) * rs[q] * g[c] + b[c] + res[(size_t)c * S + v]; r[c] = t / (1.f + __expf(-t)); af[(size_t)c * S + v] = r[c]; }
    mx_store_row_b<B>(aq, mx_sc<B>(aq, 1, 32, S), v, 32, r);
}
template <int B> __global__ void k_am_out_head(const uint8_t *yq, size_t S, const float *g, const float *b, const float *m, const float *rs, const float *res, const float *w, float hb, float *o) {
    const size_t v = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (v >= S) return;
    float r[32]; mx_load_row_b<B>(yq, mx_sc<B>((uint8_t *)yq, 1, 32, S), v, 32, r); float acc = hb;
#pragma unroll
    for (int c = 0; c < 32; c++) { const int q = c >> 2; const float t = (r[c] - m[q]) * rs[q] * g[c] + b[c] + res[(size_t)c * S + v]; acc += w[c] * (t / (1.f + __expf(-t))); }
    o[v] = acc;
}
extern "C" void am_in_mx(int bits, const void *u, const void *s, const void *ct, size_t S, void *y) {
    const unsigned nb = (unsigned)((3 * S + 255) / 256); cudaStream_t st = (cudaStream_t)xnet_stream();
    if (bits == 4) k_am_in_mx<4><<<nb, 256, 0, st>>>((const __half *)u, (const __half *)s, (const __half *)ct, S, (uint8_t *)y);
    else k_am_in_mx<8><<<nb, 256, 0, st>>>((const __half *)u, (const __half *)s, (const __half *)ct, S, (uint8_t *)y);
}
extern "C" void am_out_mx(int bits, const void *yq, size_t S, const float *g, const float *b, const float *m, const float *rs, const float *res, void *aq, float *af) {
    const unsigned nb = (unsigned)((S + 127) / 128); cudaStream_t st = (cudaStream_t)xnet_stream();
    if (bits == 4) k_am_out_mx<4><<<nb, 128, 0, st>>>((const uint8_t *)yq, S, g, b, m, rs, res, (uint8_t *)aq, af);
    else k_am_out_mx<8><<<nb, 128, 0, st>>>((const uint8_t *)yq, S, g, b, m, rs, res, (uint8_t *)aq, af);
}
extern "C" void am_out_head(int bits, const void *yq, size_t S, const float *g, const float *b, const float *m, const float *rs, const float *res, const float *w, float hb, float *o) {
    const unsigned nb = (unsigned)((S + 127) / 128); cudaStream_t st = (cudaStream_t)xnet_stream();
    if (bits == 4) k_am_out_head<4><<<nb, 128, 0, st>>>((const uint8_t *)yq, S, g, b, m, rs, res, w, hb, o);
    else k_am_out_head<8><<<nb, 128, 0, st>>>((const uint8_t *)yq, S, g, b, m, rs, res, w, hb, o);
}

/* the dinovol conv stem's full-resolution blocks on MX (src/dinovol_net.c bblock_fwd_mx): fp16 NDHWC 32 ch -> MX rows; channel LayerNorm
   (+ fp16 residual) (ReLU) of MX rows into MX rows and / or fp16 NDHWC */
template <int B, int C> __global__ void k_am_h16_to_mx(const __half *x, size_t S, uint8_t *y) {   /* C 32 / 64 / 128: rows blk S + v */
    const size_t v = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (v >= S) return;
    uint8_t *sc = mx_sc<B>(y, 1, C, S);
#pragma unroll
    for (int bk = 0; bk < C / 32; bk++) {
        float r[32];
#pragma unroll
        for (int k = 0; k < 32; k += 2) { const __half2 h = *(const __half2 *)(x + v * C + bk * 32 + k); r[k] = __low2float(h); r[k + 1] = __high2float(h); }
        mx_store_row_b<B>(y, sc, (size_t)bk * S + v, 32, r);
    }
}
template <int B, int C> __global__ void k_am_ln_mx(const uint8_t *yq, size_t S, const float *w, const float *b, float eps, const __half *res, int relu, uint8_t *oq, __half *o16) {
    const size_t v = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (v >= S) return;
    const uint8_t *isc = mx_sc<B>((uint8_t *)yq, 1, C, S); float r[32];
    float m = 0.f;   /* (C 32: the sums in the order of the one-row version) */
    for (int bk = 0; bk < C / 32; bk++) { mx_load_row_b<B>(yq, isc, (size_t)bk * S + v, 32, r); for (int c = 0; c < 32; c++) m += r[c]; }
    m *= 1.f / C;
    float q = 0.f;
    for (int bk = 0; bk < C / 32; bk++) { mx_load_row_b<B>(yq, isc, (size_t)bk * S + v, 32, r); for (int c = 0; c < 32; c++) { const float d = r[c] - m; q += d * d; } }
    const float is = rsqrtf(q * (1.f / C) + eps);
    uint8_t *osc = oq ? mx_sc<B>(oq, 1, C, S) : nullptr;
    for (int bk = 0; bk < C / 32; bk++) {
        mx_load_row_b<B>(yq, isc, (size_t)bk * S + v, 32, r);
        const int c0 = bk * 32;
#pragma unroll
        for (int c = 0; c < 32; c++) { float t = (r[c] - m) * is * w[c0 + c] + b[c0 + c]; if (res) t += __half2float(res[v * C + c0 + c]); r[c] = relu ? fmaxf(t, 0.f) : t; }
        if (o16) {
#pragma unroll
            for (int c = 0; c < 32; c += 2) *(__half2 *)(o16 + v * C + c0 + c) = __floats2half2_rn(r[c], r[c + 1]);
        }
        if (oq) mx_store_row_b<B>(oq, osc, (size_t)bk * S + v, 32, r);
    }
}
extern "C" void am_h16_to_mx(int bits, const void *x, size_t S, int C, void *y) {
    const unsigned nb = (unsigned)((S + 127) / 128); cudaStream_t st = (cudaStream_t)xnet_stream();
    if (bits == 4) { if (C == 32) k_am_h16_to_mx<4, 32><<<nb, 128, 0, st>>>((const __half *)x, S, (uint8_t *)y); else if (C == 64) k_am_h16_to_mx<4, 64><<<nb, 128, 0, st>>>((const __half *)x, S, (uint8_t *)y); else k_am_h16_to_mx<4, 128><<<nb, 128, 0, st>>>((const __half *)x, S, (uint8_t *)y); }
    else { if (C == 32) k_am_h16_to_mx<8, 32><<<nb, 128, 0, st>>>((const __half *)x, S, (uint8_t *)y); else if (C == 64) k_am_h16_to_mx<8, 64><<<nb, 128, 0, st>>>((const __half *)x, S, (uint8_t *)y); else k_am_h16_to_mx<8, 128><<<nb, 128, 0, st>>>((const __half *)x, S, (uint8_t *)y); }
}
extern "C" void am_ln_mx(int bits, const void *yq, size_t S, int C, const float *w, const float *b, float eps, const void *res, int relu, void *oq, void *o16) {
    const unsigned nb = (unsigned)((S + 127) / 128); cudaStream_t st = (cudaStream_t)xnet_stream();
#define LNA (const uint8_t *)yq, S, w, b, eps, (const __half *)res, relu, (uint8_t *)oq, (__half *)o16
    if (bits == 4) { if (C == 32) k_am_ln_mx<4, 32><<<nb, 128, 0, st>>>(LNA); else if (C == 64) k_am_ln_mx<4, 64><<<nb, 128, 0, st>>>(LNA); else k_am_ln_mx<4, 128><<<nb, 128, 0, st>>>(LNA); }
    else { if (C == 32) k_am_ln_mx<8, 32><<<nb, 128, 0, st>>>(LNA); else if (C == 64) k_am_ln_mx<8, 64><<<nb, 128, 0, st>>>(LNA); else k_am_ln_mx<8, 128><<<nb, 128, 0, st>>>(LNA); }
#undef LNA
}
