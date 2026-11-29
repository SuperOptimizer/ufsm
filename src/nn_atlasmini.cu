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
/* the fused tail input (UFSM_AM_FUSEIN): u = up0(x2) (ConvTranspose3d k2 s2, 56 -> 32, + bias) and s = silu(GN8(skip0 1x1 conv(k0)))
   computed per voxel in fp32 from the /2 decoder output x2 [T/2]^3 x 56 and the stem skip k0 [T]^3 x 32 (fp16 NDHWC), straight into the
   96-channel MX rows (the xnet tconv + shuffle + 1x1 conv + GN passes at full resolution were ~4.9 ms of a 52 ms window).
   uw [8 octants][56][32], ub [32], kw [32 out][32 in]; st: double [16] (group sums, sums of squares) */
__global__ void k_am_sk0_stats(const __half *k0, size_t S, const float *kw, double *st) {
    __shared__ __align__(16) float w[32 * 32]; __shared__ double red[16];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) w[i] = kw[i];
    if (threadIdx.x < 16) red[threadIdx.x] = 0.0;
    __syncthreads();
    float ps[8] = {0}, pq[8] = {0};
    for (size_t v = blockIdx.x * (size_t)blockDim.x + threadIdx.x; v < S; v += (size_t)gridDim.x * blockDim.x) {
        float x[32];
#pragma unroll
        for (int k = 0; k < 32; k += 2) { const __half2 h = *(const __half2 *)(k0 + v * 32 + k); x[k] = __low2float(h); x[k + 1] = __high2float(h); }
#pragma unroll
        for (int c = 0; c < 32; c++) { float a = 0.f;
#pragma unroll
            for (int k = 0; k < 32; k += 4) { const float4 q = *(const float4 *)(w + c * 32 + k); a = fmaf(q.w, x[k + 3], fmaf(q.z, x[k + 2], fmaf(q.y, x[k + 1], fmaf(q.x, x[k], a)))); }
            ps[c >> 2] += a; pq[c >> 2] += a * a; }
    }
#pragma unroll
    for (int g = 0; g < 8; g++) {
        float a = ps[g], b = pq[g];
        for (int o = 16; o; o >>= 1) { a += __shfl_xor_sync(~0u, a, o); b += __shfl_xor_sync(~0u, b, o); }
        if ((threadIdx.x & 31) == 0) { atomicAdd(&red[g], (double)a); atomicAdd(&red[8 + g], (double)b); }
    }
    __syncthreads();
    if (threadIdx.x < 16) atomicAdd(&st[threadIdx.x], red[threadIdx.x]);
}
__global__ void k_am_sk0_fin(const double *st, size_t S, float eps, float *mr) {   /* mr: mean [8], rstd [8] */
    const int g = threadIdx.x; if (g >= 8) return;
    const double n = 4.0 * (double)S, m = st[g] / n, var = st[8 + g] / n - m * m;
    mr[g] = (float)m; mr[8 + g] = (float)(1.0 / sqrt((var > 0 ? var : 0) + eps));
}
template <int B> __global__ void __launch_bounds__(128) k_am_in_mx2(const __half *x2, const __half *k0, const __half *ct, int T, const float *uw, const float *ub, const float *kw,
                                            const float *mr, const float *gg, const float *gb, uint8_t *y) {
    /* a block = 4 warps on 4 x-row segments of 128 voxels at y = y0 + 2 warp (T % 128 == 0; one z, one y parity), so only 2 x-parity
       octants' up0 weights are staged; lane l does the 4 voxels x0 + 8 (l >> 1) + (l & 1) + 2 j of one parity (a weight read feeds 4) */
    __shared__ __align__(16) float w[32 * 32], wu[2][56 * 32];
    const size_t S = (size_t)T * T * T; const int nxb = T / 128;
    size_t bi = blockIdx.x; const int xb = (int)(bi % nxb); bi /= nxb; const int yp = (int)(bi % 2); bi /= 2; const int yg = (int)(bi % (T / 8)); const int z = (int)(bi / (T / 8));
    const int yy = 8 * yg + yp + 2 * (threadIdx.x >> 5);
    const size_t v0 = ((size_t)z * T + yy) * T + 128 * xb;
    const int zy0 = (z & 1) << 2 | yp << 1;
    for (int i = threadIdx.x; i < 1024; i += 128) w[i] = kw[i];
    for (int i = threadIdx.x; i < 2 * 56 * 32; i += 128) wu[i / (56 * 32)][i % (56 * 32)] = uw[(size_t)(zy0 | (i / (56 * 32))) * 56 * 32 + i % (56 * 32)];
    __syncthreads();
    uint8_t *sc = mx_sc<B>(y, 1, 96, S);
    const int l = threadIdx.x & 31, par = l & 1, x0 = 128 * xb + 8 * (l >> 1) + par, h = T / 2;
    const __half *xp = x2 + (((size_t)(z >> 1) * h + (yy >> 1)) * h + (x0 >> 1)) * 56; const float *wo = wu[par];
    float r[4][32];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int c = 0; c < 32; c++) r[j][c] = ub[c];
    for (int k = 0; k < 56; k += 2) {
        float2 a[4];
#pragma unroll
        for (int j = 0; j < 4; j++) a[j] = __half22float2(*(const __half2 *)(xp + j * 56 + k));   /* (parents x0 / 2 + j: consecutive) */
#pragma unroll
        for (int c = 0; c < 32; c += 4) {
            const float4 p = *(const float4 *)(wo + k * 32 + c), q = *(const float4 *)(wo + (k + 1) * 32 + c);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                r[j][c] = fmaf(a[j].y, q.x, fmaf(a[j].x, p.x, r[j][c])); r[j][c + 1] = fmaf(a[j].y, q.y, fmaf(a[j].x, p.y, r[j][c + 1]));
                r[j][c + 2] = fmaf(a[j].y, q.z, fmaf(a[j].x, p.z, r[j][c + 2])); r[j][c + 3] = fmaf(a[j].y, q.w, fmaf(a[j].x, p.w, r[j][c + 3]));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) mx_store_row_b<B>(y, sc, v0 - 128 * xb + x0 + 2 * j, 32, r[j]);
#pragma unroll 1
    for (int j = 0; j < 4; j++) {
        const size_t v = v0 - 128 * xb + x0 + 2 * j; float xk[32], o[32];
#pragma unroll
        for (int k = 0; k < 32; k += 2) { const __half2 hh = *(const __half2 *)(k0 + v * 32 + k); xk[k] = __low2float(hh); xk[k + 1] = __high2float(hh); }
#pragma unroll
        for (int c = 0; c < 32; c++) { float a = 0.f;
#pragma unroll
            for (int k = 0; k < 32; k += 4) { const float4 q = *(const float4 *)(w + c * 32 + k); a = fmaf(q.w, xk[k + 3], fmaf(q.z, xk[k + 2], fmaf(q.y, xk[k + 1], fmaf(q.x, xk[k], a)))); }
            const float t = (a - mr[c >> 2]) * mr[8 + (c >> 2)] * gg[c] + gb[c]; o[c] = t / (1.f + __expf(-t)); }
        mx_store_row_b<B>(y, sc, S + v, 32, o);
#pragma unroll
        for (int k = 0; k < 32; k++) o[k] = 0.f;
        o[0] = __half2float(ct[v]);
        mx_store_row_b<B>(y, sc, 2 * S + v, 32, o);
    }
}
extern "C" void am_in_mx2(int bits, const void *x2, const void *k0, const void *ct, int T, const float *uw, const float *ub, const float *kw, const float *gg, const float *gb,
                          void *scratch, void *y) {
    cudaStream_t st = (cudaStream_t)xnet_stream(); const size_t S = (size_t)T * T * T;
    double *acc = (double *)scratch; float *mr = (float *)(acc + 16);
    cudaMemsetAsync(acc, 0, 16 * sizeof(double), st);
    k_am_sk0_stats<<<592, 256, 0, st>>>((const __half *)k0, S, kw, acc);
    k_am_sk0_fin<<<1, 32, 0, st>>>(acc, S, 1e-5f, mr);
    const unsigned nb = (unsigned)(S / 512);   /* (T % 128 == 0) */
    if (bits == 4) k_am_in_mx2<4><<<nb, 128, 0, st>>>((const __half *)x2, (const __half *)k0, (const __half *)ct, T, uw, ub, kw, mr, gg, gb, (uint8_t *)y);
    else k_am_in_mx2<8><<<nb, 128, 0, st>>>((const __half *)x2, (const __half *)k0, (const __half *)ct, T, uw, ub, kw, mr, gg, gb, (uint8_t *)y);
}
/* the /2 decoder block (block1, 56 channels = GroupNorm 8 x 7) on MX (UFSM_AM_MID): 56 -> 64 channels by one zero channel per group
   (padded c = 8 g + j, j < 7 real), so the MX widths are multiples of 32 and the conv epilogue's 8 GN groups are the real groups plus a
   zero; am_gnfix rescales those statistics to the 7 real channels */
/* the decoder blocks of 8 GN groups of cg channels (block1 56 = 8 x 7, block2 88 = 8 x 11) on MX (UFSM_AM_MID): each group gets one zero
   channel (padded c = (cg + 1) g + j, j < cg real), so the widths 8 (cg + 1) are multiples of 32 and the conv epilogue's 8 GN groups are
   the real groups plus a zero; am_gnfix rescales those statistics to the cg real channels */
__device__ __forceinline__ float padg(const __half *x, int pc, int cg) { const int q = pc / (cg + 1), j = pc % (cg + 1); return j == cg ? 0.f : __half2float(x[q * cg + j]); }
template <int B> __global__ void k_am_inpad(const __half *u, const __half *s, size_t S, int cg, uint8_t *y) {   /* 2 Cp MX channels: u, then s */
    const int Cr = 8 * cg, nbh = (8 * (cg + 1)) / 32;
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= 2 * (size_t)nbh * S) return;
    const int blk = (int)(i / S); const size_t v = i % S; float r[32];
    const __half *x = (blk < nbh ? u : s) + v * Cr; const int c0 = (blk % nbh) * 32;
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = padg(x, c0 + k, cg);
    mx_store_row_b<B>(y, mx_sc<B>(y, 1, 64 * (cg + 1) / 4, S), i, 32, r);
}
__global__ void k_am_gnfix(float *m, float *r, float eps, int cg) {   /* (cg + 1)-channel groups with 1 zero channel -> statistics of the cg */
    const int g = threadIdx.x; if (g >= 8) return;
    const float f = (float)(cg + 1) / (float)cg;
    const float m8 = m[g], e8 = 1.f / (r[g] * r[g]) - eps + m8 * m8, m7 = m8 * f, v7 = e8 * f - m7 * m7;
    m[g] = m7; r[g] = rsqrtf(fmaxf(v7, 0.f) + eps);
}
template <int B> __global__ void k_am_outpad(const uint8_t *yq, size_t S, int cg, const float *g, const float *b, const float *m, const float *rs, const float *res, __half *o) {
    const int Cp = 8 * (cg + 1), Cr = 8 * cg, nb = Cp / 32;
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= (size_t)nb * S) return;
    const int blk = (int)(i / S); const size_t v = i % S; float r[32];
    mx_load_row_b<B>(yq, mx_sc<B>((uint8_t *)yq, 1, Cp, S), i, 32, r);
#pragma unroll
    for (int k = 0; k < 32; k++) {
        const int pc = blk * 32 + k, q = pc / (cg + 1), j = pc % (cg + 1); if (j == cg) continue;
        const int c = q * cg + j; const float t = (r[k] - m[q]) * rs[q] * g[c] + b[c] + res[(size_t)pc * S + v];
        o[v * Cr + c] = __float2half_rn(t / (1.f + __expf(-t)));
    }
}
extern "C" void am_inpad(int bits, const void *u, const void *s, size_t S, int cg, void *y) {
    const size_t n = 2 * (size_t)(8 * (cg + 1) / 32) * S; const unsigned nb = (unsigned)((n + 255) / 256); cudaStream_t st = (cudaStream_t)xnet_stream();
    if (bits == 4) k_am_inpad<4><<<nb, 256, 0, st>>>((const __half *)u, (const __half *)s, S, cg, (uint8_t *)y); else k_am_inpad<8><<<nb, 256, 0, st>>>((const __half *)u, (const __half *)s, S, cg, (uint8_t *)y);
}
extern "C" void am_gnfix(float *m, float *r, float eps, int cg) { k_am_gnfix<<<1, 32, 0, (cudaStream_t)xnet_stream()>>>(m, r, eps, cg); }
extern "C" void am_outpad(int bits, const void *yq, size_t S, int cg, const float *g, const float *b, const float *m, const float *rs, const float *res, void *o) {
    const size_t n = (size_t)(8 * (cg + 1) / 32) * S; const unsigned nb = (unsigned)((n + 255) / 256); cudaStream_t st = (cudaStream_t)xnet_stream();
    if (bits == 4) k_am_outpad<4><<<nb, 256, 0, st>>>((const uint8_t *)yq, S, cg, g, b, m, rs, res, (__half *)o); else k_am_outpad<8><<<nb, 256, 0, st>>>((const uint8_t *)yq, S, cg, g, b, m, rs, res, (__half *)o);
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
