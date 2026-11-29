/* ufsm atlas-mini's window blend on the device (src/atlasmini.c): gather a 128^3 window from the device CT region, accumulate its ramp-
   weighted sigmoid into a ring of z planes, finish planes to uint8. On the host the blend took 25 % of the wall time (2026-11-28). */
#include "xnet.h"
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
