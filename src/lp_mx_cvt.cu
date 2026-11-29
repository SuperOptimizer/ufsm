/* MX tensor conversions and rounding probes */
#include "lp_mxops.cuh"
/* Elementwise, 1x1, GroupNorm and upsample ops on MX activation tensors. */
#include "lp_common.cuh"

extern "C" size_t lp_mx8_bytes(int N, int C, size_t S) { return (size_t)N * mx_nb(C) * S * (mx_bw(C) + 1); }
extern "C" size_t lp_mx4_bytes(int N, int C, size_t S) { return (size_t)N * mx_nb(C) * S * (mx_bw(C) / 2 + 1); }

template <int B, typename TI>
__global__ void f32_to_mx_k(const TI *x, uint8_t *y, int N, int C, size_t S) {
    const int bw = mx_bw(C), nb = mx_nb(C);
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * nb * S) return;
    size_t v = i % S; int blk = (int)((i / S) % nb), n = (int)(i / (S * nb));
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) { int c = blk * bw + k; r[k] = k < bw && c < C ? ldx(x, ((size_t)n * C + c) * S + v) : 0.f; }
    mx_store_row_b<B>(y, mx_sc<B>(y, N, C, S), i, bw, r);
}
/* the network input of predict (nn_pred_input: z-scored CT, 0, and the unit direction away from the axis) for window planes
   [z0, z0 + nz), each value rounded to the 16-bit input type (HD 2 fp16, 1 bf16, 0 none) and stored as MX rows (B 8: fp8, 4: fp4)
   of one 8-channel block (channels 4..7 zero): bit for bit nn_pred_input followed by the 16-bit -> MX input conversion, without the
   16-bit window. y: an MX tensor of 4 channels and depth nz. */
template <int HD> __device__ __forceinline__ float in_round(float v) {
    if constexpr (HD == 2) return __half2float(__float2half(v));
    else if constexpr (HD == 1) return __bfloat162float(__float2bfloat16(v));
    else return v;
}
template <int B, int HD>
__global__ void pred_in_mx_k(const uint8_t *ct, int W, float mean, float isd, const float *dyo, const float *dxo, int axis, int z0, int nz, uint8_t *y) {
    const size_t S = (size_t)nz * W * W, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= S) return;
    const int xx = (int)(i % W), yy = (int)((i / W) % W), z = z0 + (int)(i / ((size_t)W * W));
    const float dy = dyo[z] + (float)yy, dx = dxo[z] + (float)xx, inv = axis ? (float)axis / (sqrtf(dy * dy + dx * dx) + 1e-6f) : 0.f;
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    r[0] = in_round<HD>(((float)ct[(size_t)z * W * W + (size_t)yy * W + xx] - mean) * isd); r[1] = in_round<HD>(0.f);
    r[2] = in_round<HD>(dy * inv); r[3] = in_round<HD>(dx * inv);
    mx_store_row_b<B>(y, mx_sc<B>(y, 1, 4, S), i, 8, r);
}
extern "C" void lp_pred_input_mx(const uint8_t *ct, int W, float mean, float isd, const float *dyo, const float *dxo, int axis, int z0, int nz, void *y, int hd, int bits) {
    const size_t S = (size_t)nz * W * W;
    uint8_t *yy = (uint8_t *)y;
    if (bits == 4) {
        if (hd == 2) pred_in_mx_k<4, 2><<<nblk_(S, 256), 256>>>(ct, W, mean, isd, dyo, dxo, axis, z0, nz, yy);
        else if (hd == 1) pred_in_mx_k<4, 1><<<nblk_(S, 256), 256>>>(ct, W, mean, isd, dyo, dxo, axis, z0, nz, yy);
        else pred_in_mx_k<4, 0><<<nblk_(S, 256), 256>>>(ct, W, mean, isd, dyo, dxo, axis, z0, nz, yy);
    } else {
        if (hd == 2) pred_in_mx_k<8, 2><<<nblk_(S, 256), 256>>>(ct, W, mean, isd, dyo, dxo, axis, z0, nz, yy);
        else if (hd == 1) pred_in_mx_k<8, 1><<<nblk_(S, 256), 256>>>(ct, W, mean, isd, dyo, dxo, axis, z0, nz, yy);
        else pred_in_mx_k<8, 0><<<nblk_(S, 256), 256>>>(ct, W, mean, isd, dyo, dxo, axis, z0, nz, yy);
    }
    LPCK();
}
extern "C" void lp_pred_input_mx8(const uint8_t *ct, int W, float mean, float isd, const float *dyo, const float *dxo, int axis, int z0, int nz, void *y, int hd) {
    lp_pred_input_mx(ct, W, mean, isd, dyo, dxo, axis, z0, nz, y, hd, 8);
}
extern "C" void lp_f32_to_mx8(const float *x, int N, int C, size_t S, void *y) {
    size_t n = (size_t)N * mx_nb(C) * S;
    f32_to_mx_k<8, float><<<nblk_(n, 256), 256>>>(x, (uint8_t *)y, N, C, S); LPCK();
}
extern "C" void lp_f32_to_mx4(const float *x, int N, int C, size_t S, void *y) {
    size_t n = (size_t)N * mx_nb(C) * S;
    f32_to_mx_k<4, float><<<nblk_(n, 256), 256>>>(x, (uint8_t *)y, N, C, S); LPCK();
}
/* 16-bit (dt 1 bf16, 2 fp16) [n][C][S] -> MX */
extern "C" void lp_h16_to_mx8(const void *x, int dt, int N, int C, size_t S, void *y) {
    size_t n = (size_t)N * mx_nb(C) * S;
    if (dt == 2) f32_to_mx_k<8, __half><<<nblk_(n, 256), 256>>>((const __half *)x, (uint8_t *)y, N, C, S);
    else f32_to_mx_k<8, bf16><<<nblk_(n, 256), 256>>>((const bf16 *)x, (uint8_t *)y, N, C, S);
    LPCK();
}
extern "C" void lp_h16_to_mx4(const void *x, int dt, int N, int C, size_t S, void *y) {
    size_t n = (size_t)N * mx_nb(C) * S;
    if (dt == 2) f32_to_mx_k<4, __half><<<nblk_(n, 256), 256>>>((const __half *)x, (uint8_t *)y, N, C, S);
    else f32_to_mx_k<4, bf16><<<nblk_(n, 256), 256>>>((const bf16 *)x, (uint8_t *)y, N, C, S);
    LPCK();
}
/* train --gpu-input (nn.h nn_input_rad): the 4 input channels of sample.c write_x from the 16-bit CT channel and the sample's radial
   record, each rounded to the 16-bit type, then one MX row of 8 channels (4..7 zero) as f32_to_mx_k. The radial vector with IEEE
   intrinsics (the build uses -use_fast_math, which would contract dy dy + dx dx and approximate sqrt / division): the host's ISO C
   float expressions (no contraction), bit for bit. */
template <typename TI> __device__ __forceinline__ float rnd16(float v);
template <> __device__ __forceinline__ float rnd16<__half>(float v) { return __half2float(__float2half_rn(v)); }
template <> __device__ __forceinline__ float rnd16<bf16>(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
/* the 4 input channels of one voxel (CT, then the radial unit vector through the window's symmetry or warp), the expressions of
   input_rad_k in order (bit for bit): voxel (n, iz, iy, ix) of an N x D x P x P window, i its linear index */
template <typename TI>
__device__ __forceinline__ void rad_full4(const TI *ct, const uint8_t *recs, size_t rec_bytes, int N, int D, int P, int n, int iz, int iy, int ix, size_t i, float *r4,
                                          float *src_out = nullptr) {   /* src_out: the voxel's source-frame position (the aux channel), [0] = -1 outside the cube */
    const int *h = (const int *)(recs + (size_t)n * rec_bytes);
    const float *cyz = (const float *)(h + 8), *cxz = cyz + h[2];
    const int o1 = h[0], o2 = h[1], hasax = h[4], pf = h[5];
    /* train --split z: this GPU's planes are planes [h[7], h[7] + D) of the record's h[2]-plane window (the radial vector of the global
       voxel; the CT index i stays local). Whole windows: h[7] 0, h[2] D */
    const int zo = h[7], io[3] = {iz + zo, iy, ix}, nd[3] = {h[2], P, P};
    D = h[2];
    int s[3] = {0, 0, 0};
#pragma unroll
    for (int d = 0; d < 3; d++) { const int pd = (pf >> (2 * d)) & 3; s[pd] = (pf >> (8 + d)) & 1 ? nd[d] - 1 - io[d] : io[d]; }   /* output axis d reads source axis perm[d] */
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    r[0] = ldx(ct, i);
    if (h[6] & 1) {   /* a warped window: sample.c write_spatial's transported radial vector, the host's float expressions in order */
        const float *tab = cxz + D, *R = tab + 6 * P, *A = R + 9; const float sc = R[27];   /* R[9], A[9], Ainv[9], scale */
        const float c = __fmul_rn(.5f, (float)(P - 1)), fP1 = (float)(P - 1);
        float v[3], jac[3], u[3], src[3];
#pragma unroll
        for (int d = 0; d < 3; d++) {
            v[d] = __fsub_rn(__fsub_rn((float)io[d], c), tab[d * P + io[d]]);
            jac[d] = __fsub_rn(1.f, tab[(3 + d) * P + io[d]]);   /* (the radial vector is a normal: the factor 1 - e', with A^T below; data audit lower 11-14) */
        }
        if (h[6] & 2) {
            float w[3];
#pragma unroll
            for (int d = 0; d < 3; d++) w[d] = __fadd_rn(__fadd_rn(__fmul_rn(R[d], v[0]), __fmul_rn(R[3 + d], v[1])), __fmul_rn(R[6 + d], v[2]));
#pragma unroll
            for (int d = 0; d < 3; d++) src[d] = __fadd_rn(c, __fmul_rn(sc, __fadd_rn(__fadd_rn(__fmul_rn(A[3 * d], w[0]), __fmul_rn(A[3 * d + 1], w[1])), __fmul_rn(A[3 * d + 2], w[2]))));
        } else {
#pragma unroll
            for (int d = 0; d < 3; d++) src[d] = __fadd_rn(c, __fmul_rn(sc, __fadd_rn(__fadd_rn(__fmul_rn(R[d], v[0]), __fmul_rn(R[3 + d], v[1])), __fmul_rn(R[6 + d], v[2]))));
        }
        int perm[3], flip[3];
#pragma unroll
        for (int d = 0; d < 3; d++) { perm[d] = (pf >> (2 * d)) & 3; flip[d] = (pf >> (8 + d)) & 1; }
        for (int d = 0; d < 3; d++) u[perm[d]] = flip[d] ? __fsub_rn(fP1, src[d]) : src[d];   /* (the source frame: write_spatial's v) */
        int inside = 1;
#pragma unroll
        for (int d = 0; d < 3; d++) if (u[d] < 0.f || u[d] > fP1) inside = 0;
        if (src_out) { for (int d = 0; d < 3; d++) src_out[d] = u[d]; if (!inside) src_out[0] = -1.f; }
        if (inside) {
            int b0 = (int)u[0]; if (b0 >= P - 1) b0 = P - 2;
            const float frac = __fsub_rn(u[0], (float)b0);
            const float ayy = __fadd_rn(__fmul_rn(cyz[b0], __fsub_rn(1.f, frac)), __fmul_rn(cyz[b0 + 1], frac));
            const float axx = __fadd_rn(__fmul_rn(cxz[b0], __fsub_rn(1.f, frac)), __fmul_rn(cxz[b0 + 1], frac));
            const float dy = __fsub_rn(__fadd_rn((float)o1, u[1]), ayy), dx = __fsub_rn(__fadd_rn((float)o2, u[2]), axx);
            const float radius = __fadd_rn(__fsqrt_rn(__fadd_rn(__fmul_rn(dy, dy), __fmul_rn(dx, dx))), 1e-6f);
            const float radial[3] = {0.f, hasax ? __fdiv_rn(dy, radius) : 0.f, hasax ? __fdiv_rn(dx, radius) : 0.f};
            float disc[3], tr[3];
#pragma unroll
            for (int d = 0; d < 3; d++) disc[d] = __fmul_rn(flip[d] ? -1.f : 1.f, radial[perm[d]]);
            if (h[6] & 2) {
                float q[3];
#pragma unroll
                for (int d = 0; d < 3; d++) q[d] = __fadd_rn(__fadd_rn(__fmul_rn(A[d], disc[0]), __fmul_rn(A[3 + d], disc[1])), __fmul_rn(A[6 + d], disc[2]));
#pragma unroll
                for (int d = 0; d < 3; d++) disc[d] = q[d];
            }
            float norm = 1e-12f;
#pragma unroll
            for (int d = 0; d < 3; d++) {
                tr[d] = __fmul_rn(jac[d], __fadd_rn(__fadd_rn(__fmul_rn(R[3 * d], disc[0]), __fmul_rn(R[3 * d + 1], disc[1])), __fmul_rn(R[3 * d + 2], disc[2])));
                norm = __fadd_rn(norm, __fmul_rn(tr[d], tr[d]));
            }
            norm = __fsqrt_rn(norm);
#pragma unroll
            for (int d = 0; d < 3; d++) r[1 + d] = rnd16<TI>(__fdiv_rn(tr[d], norm));
        }
        if (h[6] & 4) for (int d = 0; d < 3; d++) r[1 + d] = -r[1 + d];   /* a "radial_sign": -1 source (sample_radial_negate) */
        for (int k = 0; k < 4; k++) r4[k] = r[k];
        return;
    }
    if (src_out) for (int d = 0; d < 3; d++) src_out[d] = (float)s[d];
    float comp[3] = {0.f, 0.f, 0.f};
    if (hasax) {
        const float dy = __fsub_rn((float)(o1 + s[1]), cyz[s[0]]), dx = __fsub_rn((float)(o2 + s[2]), cxz[s[0]]);
        const float inv = __fdiv_rn(1.f, __fadd_rn(__fsqrt_rn(__fadd_rn(__fmul_rn(dy, dy), __fmul_rn(dx, dx))), 1e-6f));
        comp[1] = __fmul_rn(dy, inv); comp[2] = __fmul_rn(dx, inv);
    }
#pragma unroll
    for (int d = 0; d < 3; d++) r[1 + d] = rnd16<TI>(__fmul_rn((pf >> (8 + d)) & 1 ? -1.f : 1.f, comp[(pf >> (2 * d)) & 3]));   /* sign x component (signed zeros as the host) */
    if (h[6] & 4) for (int d = 0; d < 3; d++) r[1 + d] = -r[1 + d];   /* a "radial_sign": -1 source (sample_radial_negate) */
    for (int k = 0; k < 4; k++) r4[k] = r[k];
}
/* train --aux-input with --gpu-input (nn.h nn_input_rad_aux, 2026-11-25 the cascade input): the fifth channel at source-frame position u
   from the sample's coarse box (nn_aux_hdr): q = u inv_f + o, trilinear (the base corner clamped into the box), rounded to a byte, then
   byte / 127.5 - 1 in the 16-bit type; outside the source cube or without a box (on 0): byte 0. IEEE intrinsics in the order of
   sample.c sample_aux_byte, bit for bit. */
__device__ __forceinline__ int aux_byte(const uint8_t *aux, int n, const float *u) {
    const int *h = (const int *)(aux + (size_t)n * 32); const float *hf = (const float *)h;
    if (!h[5] || u[0] < 0.f) return 0;
    const int nc = h[4]; const uint8_t *bx = aux + h[6];
    int b[3]; float f[3];
#pragma unroll
    for (int d = 0; d < 3; d++) {
        const float q = __fadd_rn(__fmul_rn(u[d], hf[3]), hf[d]);
        int bb = (int)floorf(q); bb = bb < 0 ? 0 : bb > nc - 2 ? nc - 2 : bb;
        float fr = __fsub_rn(q, (float)bb); fr = fr < 0.f ? 0.f : fr > 1.f ? 1.f : fr;
        b[d] = bb; f[d] = fr;
    }
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int dz = k >> 2, dy = (k >> 1) & 1, dx = k & 1;
        const float w = __fmul_rn(__fmul_rn(dz ? f[0] : __fsub_rn(1.f, f[0]), dy ? f[1] : __fsub_rn(1.f, f[1])), dx ? f[2] : __fsub_rn(1.f, f[2]));
        v = __fadd_rn(v, __fmul_rn(w, (float)bx[((size_t)(b[0] + dz) * nc + (b[1] + dy)) * nc + (b[2] + dx)]));
    }
    const int bv = (int)__fadd_rn(v, .5f);
    return bv > 255 ? 255 : bv;
}
template <int B, typename TI>
__global__ void input_rad_k(const TI *ct, const uint8_t *recs, size_t rec_bytes, int N, int D, int P, uint8_t *y, int z0 = 0, int nz = 0,
                            const uint8_t *aux = nullptr) {   /* grid (x blocks, y, n nz); z-window: planes [z0, z0 + nz) (nz 0: all D); aux: the fifth channel */
    const int NZ = nz ? nz : D, ix = blockIdx.x * blockDim.x + threadIdx.x, iy = blockIdx.y, n = blockIdx.z / NZ, iz = z0 + (int)blockIdx.z - n * NZ;
    if (ix >= P) return;
    const size_t S = (size_t)D * P * P, i = (((size_t)n * D + iz) * P + iy) * P + ix;
    float r[32], u[3] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    rad_full4<TI>(ct, recs, rec_bytes, N, D, P, n, iz, iy, ix, i, r, aux ? u : nullptr);
    if (aux) r[4] = rnd16<TI>(__fsub_rn(__fdiv_rn((float)aux_byte(aux, n, u), 127.5f), 1.f));
    mx_store_row_b<B>(y, mx_sc<B>(y, N, 4, S), i, 8, r);
}
/* train --lat 4 (pool4) with --gpu-input: the network's 4 input channels on the 4^3 cells of the window, each the cell mean (fp32 sum in
   sub-voxel order, then rounded to the 16-bit type) of rad_full4's full-resolution channels (the warp included), straight from the
   16-bit CT channel and the radial records, without a full-resolution 4-channel window. One thread per cell; d, h (= w): the cell grid */
template <int B, typename TI>
__global__ void input_lat_k(const TI *ct, const uint8_t *recs, size_t rec_bytes, int N, int d, int p, uint8_t *y) {
    const size_t cv = (size_t)d * p * p, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * cv) return;
    const int n = (int)(i / cv); const size_t v = i % cv;
    const int z = (int)(v / ((size_t)p * p)), yy = (int)((v / p) % p), xx = (int)(v % p), D = 4 * d, P = 4 * p;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < 64; k++) {
        const int fz = 4 * z + (k >> 4), fy = 4 * yy + (k >> 2 & 3), fx = 4 * xx + (k & 3);
        float r4[4] = {0.f, 0.f, 0.f, 0.f};
        rad_full4<TI>(ct, recs, rec_bytes, N, D, P, n, fz, fy, fx, (((size_t)n * D + fz) * P + fy) * P + fx, r4);
        for (int c = 0; c < 4; c++) acc[c] += r4[c];
    }
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    for (int c = 0; c < 4; c++) r[c] = rnd16<TI>(acc[c] * (1.f / 64.f));
    mx_store_row_b<B>(y, mx_sc<B>(y, N, 4, cv), i, 8, r);
}
/* train --lat 4 --lat-basis: C learned channels per cell instead of the CT mean: the cell's 64 CT values on the rows of bas ([C][64],
   latfit.h: row 0 the mean direction), quantised to step (0: not quantised; |q| <= 127, the mean 32767: what a latent store keeps),
   times gain[c]; then the 3 radial cell means. C + 3 channels in one MX row (16 or 32 wide) */
template <int B, typename TI>
__global__ void input_latc_k(const TI *ct, const uint8_t *recs, size_t rec_bytes, int N, int d, int p, const float *bas, const float *gain, int C, float step, uint8_t *y, int Ct) {
    const size_t cv = (size_t)d * p * p, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * cv) return;
    const int n = (int)(i / cv); const size_t v = i % cv;
    const int z = (int)(v / ((size_t)p * p)), yy = (int)((v / p) % p), xx = (int)(v % p), D = 4 * d, P = 4 * p;
    float acc[3] = {0.f, 0.f, 0.f}, cv64[64];
    for (int k = 0; k < 64; k++) {
        const int fz = 4 * z + (k >> 4), fy = 4 * yy + (k >> 2 & 3), fx = 4 * xx + (k & 3);
        float r4[4] = {0.f, 0.f, 0.f, 0.f};
        rad_full4<TI>(ct, recs, rec_bytes, N, D, P, n, fz, fy, fx, (((size_t)n * D + fz) * P + fy) * P + fx, r4);
        cv64[k] = r4[0]; for (int c = 0; c < 3; c++) acc[c] += r4[1 + c];
    }
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    for (int c = 0; c < C; c++) {
        float s = 0.f; for (int k = 0; k < 64; k++) s += bas[c * 64 + k] * cv64[k];
        if (step > 0.f) { const float lim = c ? 127.f : 32767.f; s = fminf(lim, fmaxf(-lim, rintf(s / step))) * step; }
        r[c] = rnd16<TI>(s * gain[c]);
    }
    for (int c = 0; c < 3; c++) r[C + c] = rnd16<TI>(acc[c] * (1.f / 64.f));
    /* Ct > C + 3 (unet_cfg.cond_ch): the first 32-channel block of a 64-channel input; cond_mx_k writes the second */
    mx_store_row_b<B>(y, mx_sc<B>(y, N, Ct, cv), Ct == C + 3 ? i : (size_t)n * mx_nb(Ct) * cv + v, mx_bw(C + 3), r);
}
/* train --cond-fields (unet_cfg.cond_ch): the second 32-channel MX block of a 64-channel latent input: channel k < K is the int8 conditioning
   plane k (v / 127) of the coarse grid cd [N][K][gd][gh][gw] (2 x 2 x 2 latent cells per coarse cell) upsampled trilinearly (cell centres,
   clamped at the faces) and rounded to fp16 like every input value (cond_h16_k: the same values in a 16-bit window, predict's path); the
   other channels 0; cd nullptr: the whole block 0 (no conditioning: a dropped window) */
__device__ __forceinline__ float cond_val(const int8_t *cd, int K, int k, int gd, int gh, int gw, int n, int z, int yy, int xx) {
    const float cz = (z + 0.5f) * 0.5f - 0.5f, cy = (yy + 0.5f) * 0.5f - 0.5f, cx = (xx + 0.5f) * 0.5f - 0.5f;
    const int z0 = (int)floorf(cz), y0 = (int)floorf(cy), x0 = (int)floorf(cx);
    const float fz = cz - z0, fy = cy - y0, fx = cx - x0;
    const int8_t *pl = cd + ((size_t)n * K + k) * gd * gh * gw;
    float s = 0.f;
    for (int a = 0; a < 8; a++) {
        int iz = z0 + (a >> 2), iy = y0 + ((a >> 1) & 1), ix = x0 + (a & 1);
        iz = iz < 0 ? 0 : iz >= gd ? gd - 1 : iz; iy = iy < 0 ? 0 : iy >= gh ? gh - 1 : iy; ix = ix < 0 ? 0 : ix >= gw ? gw - 1 : ix;
        const float w = ((a >> 2) ? fz : 1.f - fz) * (((a >> 1) & 1) ? fy : 1.f - fy) * ((a & 1) ? fx : 1.f - fx);
        s = __fmaf_rn(w, (float)pl[((size_t)iz * gh + iy) * gw + ix], s);
    }
    return __half2float(__float2half_rn(__fmul_rn(s, 1.f / 127.f)));
}
template <int B>
__global__ void cond_mx_k(const int8_t *cd, int N, int K, int d, int h, int w, int gd, int gh, int gw, uint8_t *y, int Ct) {
    const size_t cv = (size_t)d * h * w, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * cv) return;
    const int n = (int)(i / cv); const size_t v = i % cv;
    const int z = (int)(v / ((size_t)h * w)), yy = (int)((v / w) % h), xx = (int)(v % w);
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    if (cd) for (int k = 0; k < K; k++) r[k] = cond_val(cd, K, k, gd, gh, gw, n, z, yy, xx);
    mx_store_row_b<B>(y, mx_sc<B>(y, N, Ct, cv), ((size_t)n * mx_nb(Ct) + 1) * cv + v, 32, r);
}
__global__ void cond_h16_k(const int8_t *cd, int N, int K, int d, int h, int w, int gd, int gh, int gw, __half *y, int Ct) {
    const size_t cv = (size_t)d * h * w, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * 32 * cv) return;
    const size_t v = i % cv; const int k = (int)(i / cv % 32), n = (int)(i / (cv * 32));
    const int z = (int)(v / ((size_t)h * w)), yy = (int)((v / w) % h), xx = (int)(v % w);
    y[((size_t)n * Ct + 32 + k) * cv + v] = __float2half_rn(cd && k < K ? cond_val(cd, K, k, gd, gh, gw, n, z, yy, xx) : 0.f);
}
extern "C" void lp_cond_mx(const void *cd, int N, int K, int d, int h, int w, int gd, int gh, int gw, void *y, int Ct, int bits) {
    const size_t n = (size_t)N * d * h * w;
    if (bits == 4) cond_mx_k<4><<<nblk_(n, 128), 128>>>((const int8_t *)cd, N, K, d, h, w, gd, gh, gw, (uint8_t *)y, Ct);
    else cond_mx_k<8><<<nblk_(n, 128), 128>>>((const int8_t *)cd, N, K, d, h, w, gd, gh, gw, (uint8_t *)y, Ct);
    LPCK();
}
extern "C" void lp_cond_h16(const void *cd, int N, int K, int d, int h, int w, int gd, int gh, int gw, void *y, int Ct) {
    const size_t n = (size_t)N * 32 * d * h * w;
    cond_h16_k<<<nblk_(n, 256), 256>>>((const int8_t *)cd, N, K, d, h, w, gd, gh, gw, (__half *)y, Ct);
    LPCK();
}
/* train --aux-input with --lat 4 (unet_cfg.aux_lat, 2026-11-28, the mini-input A/B): the second 32-channel MX block of a 64-channel latent
   input from the aux plane (e.g. atlas-mini-h's recto probability on the CT's grid): per cell its 64 aux values (aux_byte at rad_full4's
   source-frame position, the warp included: the same transform as the CT; byte / 127.5 - 1 rounded to the 16-bit type) on the rows of the
   cell transform bas (the CT's), times gain[c], no quantiser step; channels C .. 31 zero; without boxes (aux nullptr) the whole block 0.
   auxlat_h16_k: the same values into channels 32 .. 63 of predict's fp16 cell window from the window's aux bytes (identity frame: the byte
   itself). One projection (auxlat_proj, explicit rn intrinsics) for both, so train and predict agree bit for bit. */
__device__ __forceinline__ void auxlat_proj(const float *v64, const float *bas, const float *gain, int C, float *r) {
    for (int c = 0; c < C; c++) {
        float s = 0.f;
        for (int k = 0; k < 64; k++) s = __fmaf_rn(bas[c * 64 + k], v64[k], s);
        r[c] = __half2float(__float2half_rn(__fmul_rn(s, gain[c])));
    }
}
__device__ __forceinline__ float auxlat_val(int b) { return __half2float(__float2half_rn(__fsub_rn(__fdiv_rn((float)b, 127.5f), 1.f))); }
template <int B, typename TI>
__global__ void auxlat_mx_k(const TI *ct, const uint8_t *recs, size_t rec_bytes, int N, int d, int p, const uint8_t *aux, const float *bas, const float *gain, int C, uint8_t *y, int Ct) {
    const size_t cv = (size_t)d * p * p, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * cv) return;
    const int n = (int)(i / cv); const size_t v = i % cv;
    const int z = (int)(v / ((size_t)p * p)), yy = (int)((v / p) % p), xx = (int)(v % p), D = 4 * d, P = 4 * p;
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    if (aux) {
        float v64[64];
        for (int k = 0; k < 64; k++) {
            const int fz = 4 * z + (k >> 4), fy = 4 * yy + (k >> 2 & 3), fx = 4 * xx + (k & 3);
            float r4[4], u[3] = {0.f, 0.f, 0.f};
            rad_full4<TI>(ct, recs, rec_bytes, N, D, P, n, fz, fy, fx, (((size_t)n * D + fz) * P + fy) * P + fx, r4, u);
            v64[k] = auxlat_val(aux_byte(aux, n, u));
        }
        auxlat_proj(v64, bas, gain, C, r);
    }
    mx_store_row_b<B>(y, mx_sc<B>(y, N, Ct, cv), ((size_t)n * mx_nb(Ct) + 1) * cv + v, 32, r);
}
__global__ void auxlat_h16_k(const uint8_t *a8, int N, int d, int h, int w, const float *bas, const float *gain, int C, __half *y, int Ct) {
    const size_t cv = (size_t)d * h * w, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * cv) return;
    const int n = (int)(i / cv); const size_t v = i % cv;
    const int z = (int)(v / ((size_t)h * w)), yy = (int)((v / w) % h), xx = (int)(v % w), H = 4 * h, Wd = 4 * w;
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    if (a8) {
        float v64[64];
        for (int k = 0; k < 64; k++) {
            const int fz = 4 * z + (k >> 4), fy = 4 * yy + (k >> 2 & 3), fx = 4 * xx + (k & 3);
            v64[k] = auxlat_val(a8[(((size_t)n * 4 * d + fz) * H + fy) * Wd + fx]);
        }
        auxlat_proj(v64, bas, gain, C, r);
    }
    for (int k = 0; k < 32; k++) y[((size_t)n * Ct + 32 + k) * cv + v] = __float2half_rn(r[k]);
}
extern "C" void lp_auxlat_mx(const void *ct16, int dt, const void *rec, size_t rec_bytes, int N, int d, int p, const void *aux, const float *bas, const float *gain, int C, void *y, int bits, int Ct) {
    const size_t n = (size_t)N * d * p * p;
    const uint8_t *rr = (const uint8_t *)rec, *ax = (const uint8_t *)aux; uint8_t *yy = (uint8_t *)y;
#define IAL(B, T) auxlat_mx_k<B, T><<<nblk_(n, 128), 128>>>((const T *)ct16, rr, rec_bytes, N, d, p, ax, bas, gain, C, yy, Ct)
    if (bits == 4) { if (dt == 2) IAL(4, __half); else IAL(4, bf16); }
    else { if (dt == 2) IAL(8, __half); else IAL(8, bf16); }
#undef IAL
    LPCK();
}
extern "C" void lp_auxlat_h16(const void *a8, int N, int d, int h, int w, const float *bas, const float *gain, int C, void *y, int Ct) {
    const size_t n = (size_t)N * d * h * w;
    auxlat_h16_k<<<nblk_(n, 128), 128>>>((const uint8_t *)a8, N, d, h, w, bas, gain, C, (__half *)y, Ct);
    LPCK();
}
/* train --lat-direct-p: input_latc_k's row for the cells [cz0, cz0 + ncz) of window n with its C coefficient channels from stored latvol
   cells (int8 [ncz][p][p][stride]: bytes 0-1 the mean index, then the axes; nn_latvol_decode's layout) instead of the quantised transform of
   the CT channel: the mean (index x sraw - 8 mean) x isd, the axes index x sraw x isd (predict's lat_input_q_k), times gain[c]; the 3 radial
   channels exactly as input_latc_k (rad_full4 over the cell's 64 voxels, the same sum order). One thread per cell of the slab */
template <int B, typename TI>
__global__ void input_latq_k(const TI *ct, const uint8_t *recs, size_t rec_bytes, int N, int d, int p, int n, int cz0, int ncz, const int8_t *cells, int stride,
                             const float *gain, int C, float sraw, float mean, float isd, uint8_t *y) {
    const size_t sv = (size_t)ncz * p * p, k0 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (k0 >= sv) return;
    const size_t cv = (size_t)d * p * p, v = (size_t)cz0 * p * p + k0, i = (size_t)n * cv + v;
    const int z = (int)(v / ((size_t)p * p)), yy = (int)((v / p) % p), xx = (int)(v % p), D = 4 * d, P = 4 * p;
    float acc[3] = {0.f, 0.f, 0.f};
    for (int k = 0; k < 64; k++) {
        const int fz = 4 * z + (k >> 4), fy = 4 * yy + (k >> 2 & 3), fx = 4 * xx + (k & 3);
        float r4[4] = {0.f, 0.f, 0.f, 0.f};
        rad_full4<TI>(ct, recs, rec_bytes, N, D, P, n, fz, fy, fx, (((size_t)n * D + fz) * P + fy) * P + fx, r4);
        for (int c = 0; c < 3; c++) acc[c] += r4[1 + c];
    }
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    const int8_t *qc = cells + k0 * (size_t)stride;
    const float dc = (float)((int)(uint8_t)qc[0] + 256 * (int)qc[1]) * sraw;
    r[0] = rnd16<TI>((dc - 8.f * mean) * isd * gain[0]);
    for (int c = 1; c < C; c++) r[c] = rnd16<TI>((float)qc[c + 1] * sraw * isd * gain[c]);
    for (int c = 0; c < 3; c++) r[C + c] = rnd16<TI>(acc[c] * (1.f / 64.f));
    mx_store_row_b<B>(y, mx_sc<B>(y, N, C + 3, cv), i, mx_bw(C + 3), r);
}
/* --half-res pack with --gpu-input: the network's 8 input channels on the 2x2x2 blocks of the window, straight from the full-resolution
   16-bit CT channel and the radial records: each sub-voxel's 4 channels as input_rad_k (rounded to the 16-bit type), then nn_half_input
   mode 2 (the block means of the 4 channels, the CT's Haar details along z, y, x and its mean absolute deviation, each rounded to the
   16-bit type), then one 8-channel MX row as f32_to_mx_k: bit for bit the host-built chain (sample.c write_x -> nn_half_input ->
   nn_h16_to_mx) without its full-resolution 4-channel window. One thread per block; d, h (= w): the network grid */
template <typename TI> __device__ __forceinline__ void rad_voxel(const TI *ct, const int *h, size_t i, int fz, int fy, int fx, const int *nd, float *r4) {
    const float *cyz = (const float *)(h + 8), *cxz = cyz + h[2];
    const int o1 = h[0], o2 = h[1], hasax = h[4], pf = h[5];
    const int io[3] = {fz, fy, fx};
    int s[3] = {0, 0, 0};
#pragma unroll
    for (int d = 0; d < 3; d++) { const int pd = (pf >> (2 * d)) & 3; s[pd] = (pf >> (8 + d)) & 1 ? nd[d] - 1 - io[d] : io[d]; }
    float comp[3] = {0.f, 0.f, 0.f};
    if (hasax) {
        const float dy = __fsub_rn((float)(o1 + s[1]), cyz[s[0]]), dx = __fsub_rn((float)(o2 + s[2]), cxz[s[0]]);
        const float inv = __fdiv_rn(1.f, __fadd_rn(__fsqrt_rn(__fadd_rn(__fmul_rn(dy, dy), __fmul_rn(dx, dx))), 1e-6f));
        comp[1] = __fmul_rn(dy, inv); comp[2] = __fmul_rn(dx, inv);
    }
    r4[0] = ldx(ct, i);
#pragma unroll
    for (int d = 0; d < 3; d++) r4[1 + d] = rnd16<TI>(__fmul_rn((pf >> (8 + d)) & 1 ? -1.f : 1.f, comp[(pf >> (2 * d)) & 3]));
    if (h[6] & 4) for (int d = 0; d < 3; d++) r4[1 + d] = -r4[1 + d];   /* a "radial_sign": -1 source (sample_radial_negate) */
}
template <int B, typename TI>
__global__ void input_rad_pack_k(const TI *ct, const uint8_t *recs, size_t rec_bytes, int N, int d, int p, uint8_t *y) {
    const size_t hv = (size_t)d * p * p, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * hv) return;
    const int n = (int)(i / hv); const size_t v = i % hv;
    const int z = (int)(v / ((size_t)p * p)), yy = (int)((v / p) % p), xx = (int)(v % p);
    const int D = 2 * d, P = 2 * p, nd[3] = {D, P, P};
    const size_t S = (size_t)D * P * P;
    const int *h = (const int *)(recs + (size_t)n * rec_bytes);
    float q[4][8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int fz = 2 * z + (k >> 2), fy = 2 * yy + (k >> 1 & 1), fx = 2 * xx + (k & 1);
        float r4[4];
        rad_voxel<TI>(ct, h, (size_t)n * S + ((size_t)fz * P + fy) * P + fx, fz, fy, fx, nd, r4);
#pragma unroll
        for (int c = 0; c < 4; c++) q[c][k] = r4[c];
    }
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    float m0 = 0.f;
#pragma unroll
    for (int c = 0; c < 4; c++) {   /* half_in_k: the block mean (fp32 sum in sub-voxel order) */
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) s += q[c][k];
        const float m = 0.125f * s;
        if (!c) m0 = m;
        r[c] = rnd16<TI>(m);
    }
    float g[3] = {0.f, 0.f, 0.f}, a = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) { g[0] += k & 4 ? q[0][k] : -q[0][k]; g[1] += k & 2 ? q[0][k] : -q[0][k]; g[2] += k & 1 ? q[0][k] : -q[0][k]; a += fabsf(q[0][k] - m0); }
#pragma unroll
    for (int e = 0; e < 3; e++) r[4 + e] = rnd16<TI>(0.125f * g[e]);
    r[7] = rnd16<TI>(0.125f * a);
    mx_store_row_b<B>(y, mx_sc<B>(y, N, 8, hv), i, 8, r);
}
extern "C" void lp_input_rad_pack(const void *ct16, int dt, const void *rec, size_t rec_bytes, int N, int d, int p, void *y, int bits) {
    const size_t n = (size_t)N * d * p * p;
    const uint8_t *rr = (const uint8_t *)rec; uint8_t *yy = (uint8_t *)y;
#define IRP(B, T) input_rad_pack_k<B, T><<<nblk_(n, 256), 256>>>((const T *)ct16, rr, rec_bytes, N, d, p, yy)
    if (bits == 4) { if (dt == 2) IRP(4, __half); else IRP(4, bf16); }
    else { if (dt == 2) IRP(8, __half); else IRP(8, bf16); }
#undef IRP
    LPCK();
}
extern "C" void lp_input_latc_ct(const void *ct16, int dt, const void *rec, size_t rec_bytes, int N, int d, int p, const float *bas, const float *gain, int C, float step, void *y, int bits, int Ct) {
    const size_t n = (size_t)N * d * p * p;
    const uint8_t *rr = (const uint8_t *)rec; uint8_t *yy = (uint8_t *)y;
#define ILC(B, T) input_latc_k<B, T><<<nblk_(n, 128), 128>>>((const T *)ct16, rr, rec_bytes, N, d, p, bas, gain, C, step, yy, Ct)
    if (bits == 4) { if (dt == 2) ILC(4, __half); else ILC(4, bf16); }
    else { if (dt == 2) ILC(8, __half); else ILC(8, bf16); }
#undef ILC
    LPCK();
}
extern "C" void lp_input_latc(const void *ct16, int dt, const void *rec, size_t rec_bytes, int N, int d, int p, const float *bas, const float *gain, int C, float step, void *y, int bits) {
    lp_input_latc_ct(ct16, dt, rec, rec_bytes, N, d, p, bas, gain, C, step, y, bits, C + 3);
}
extern "C" void lp_input_latq(const void *ct16, int dt, const void *rec, size_t rec_bytes, int N, int d, int p, int n, int cz0, int ncz, const void *cells, int stride,
                              const float *gain, int C, float sraw, float mean, float isd, void *y, int bits) {
    const size_t sv = (size_t)ncz * p * p;
    const uint8_t *rr = (const uint8_t *)rec; uint8_t *yy = (uint8_t *)y; const int8_t *q = (const int8_t *)cells;
#define ILQ(B, T) input_latq_k<B, T><<<nblk_(sv, 128), 128>>>((const T *)ct16, rr, rec_bytes, N, d, p, n, cz0, ncz, q, stride, gain, C, sraw, mean, isd, yy)
    if (bits == 4) { if (dt == 2) ILQ(4, __half); else ILQ(4, bf16); }
    else { if (dt == 2) ILQ(8, __half); else ILQ(8, bf16); }
#undef ILQ
    LPCK();
}
extern "C" void lp_input_lat(const void *ct16, int dt, const void *rec, size_t rec_bytes, int N, int d, int p, void *y, int bits) {
    const size_t n = (size_t)N * d * p * p;
    const uint8_t *rr = (const uint8_t *)rec; uint8_t *yy = (uint8_t *)y;
#define ILT(B, T) input_lat_k<B, T><<<nblk_(n, 128), 128>>>((const T *)ct16, rr, rec_bytes, N, d, p, yy)
    if (bits == 4) { if (dt == 2) ILT(4, __half); else ILT(4, bf16); }
    else { if (dt == 2) ILT(8, __half); else ILT(8, bf16); }
#undef ILT
    LPCK();
}
extern "C" void lp_input_rad(const void *ct16, int dt, const void *rec, size_t rec_bytes, int N, int D, int P, void *y, int bits, const void *aux) {
    const uint8_t *rr = (const uint8_t *)rec, *ax = (const uint8_t *)aux; uint8_t *yy = (uint8_t *)y;
    const int bx = P < 128 ? (P + 31) / 32 * 32 : 128;
    int z0 = 0, z1 = D; zw_win(D, &z0, &z1);   /* z-window: the input planes [z0, z1) */
    const dim3 grid((unsigned)((P + bx - 1) / bx), (unsigned)P, (unsigned)(N * (z1 - z0)));
    const int nz = z1 - z0;
    if (bits == 4) { if (dt == 2) input_rad_k<4, __half><<<grid, bx>>>((const __half *)ct16, rr, rec_bytes, N, D, P, yy, z0, nz, ax); else input_rad_k<4, bf16><<<grid, bx>>>((const bf16 *)ct16, rr, rec_bytes, N, D, P, yy, z0, nz, ax); }
    else { if (dt == 2) input_rad_k<8, __half><<<grid, bx>>>((const __half *)ct16, rr, rec_bytes, N, D, P, yy, z0, nz, ax); else input_rad_k<8, bf16><<<grid, bx>>>((const bf16 *)ct16, rr, rec_bytes, N, D, P, yy, z0, nz, ax); }
    LPCK();
}
/* consistent fp4 weights (unet_cfg.w4_2d): w[co][ci][t] rounded in place to MX-fp4 with one ue8m0 scale per B x B (co x ci) block
   and tap (mx_exp of the block's absolute maximum, round to nearest as the weight preps): every per-input-channel block of the forward
   preps and per-output-channel block of the backward-data preps inside one such block re-quantises these values exactly (a smaller
   scale 2^-j only doubles grid values <= 6 / 2^j, which stay on the e2m1 grid). One warp per (tap, block) */
__global__ void fq_w4_2d_k(float *w, int Co, int Ci, int T, int Bo, int Bi) {   /* (Bo x Bi blocks: 1 x 16 / 32 = the forward preps' own
                                                                                     blocks, 16 / 32 x 1 backward-data's, for tests) */
    const int nbo = (Co + Bo - 1) / Bo, nbi = (Ci + Bi - 1) / Bi, lane = threadIdx.x & 31;
    const size_t wid = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    if (wid >= (size_t)T * nbo * nbi) return;
    const int t = (int)(wid % T), bi = (int)((wid / T) % nbi), bo = (int)(wid / ((size_t)T * nbi));
    const int o0 = bo * Bo, i0 = bi * Bi, no = min(Bo, Co - o0), ni = min(Bi, Ci - i0);
    float amax = 0.f;
    for (int e = lane; e < no * ni; e += 32) amax = fmaxf(amax, fabsf(w[((size_t)(o0 + e / ni) * Ci + i0 + e % ni) * T + t]));
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    const int ex = mx_exp(amax, 1.f / 6.f);
    const float m = exp2i(-ex), s = exp2i(ex);
    for (int e = lane; e < no * ni; e += 32) {
        float *p = w + ((size_t)(o0 + e / ni) * Ci + i0 + e % ni) * T + t;
        *p = dec_e2m1n(cvt_e2m1x2(*p * m, 0.f) & 15u) * s;
    }
}
extern "C" void lp_fakeq_w4(float *w, int Co, int Ci, int T, int Bo, int Bi) {
    const size_t nw = (size_t)T * ((Co + Bo - 1) / Bo) * ((Ci + Bi - 1) / Bi);
    fq_w4_2d_k<<<nblk_(nw * 32, 128), 128>>>(w, Co, Ci, T, Bo, Bi);
    LPCK();
}
/* z-slices of MX tensors (N 1, C channels, depth D, HW voxels a plane) as MX-fp8 tensors of depth nz (planes z0 .. z0 + nz): an MX-fp4
   tensor's rows re-encoded (exact: e2m1 values and their block scale are e4m3 values under the row's own scale), the planes outside
   [za, zc) zero; an MX-fp8 tensor's rows copied. The network input conv's weight gradient for more than 8 MX-fp8 input channels with
   MX-fp4 gradients (lp_bwd_w_f8) runs the MX-fp8 kernel on such slices. */
__global__ void mx4_to_mx8_z_k(const uint8_t *x, uint8_t *y, int C, int D, size_t HW, int z0, int nz, int za, int zc) {
    const int bw = mx_bw(C), nb = mx_nb(C); const size_t S = (size_t)D * HW, S2 = (size_t)nz * HW;
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)nb * S2) return;
    const size_t v = i % S2; const int blk = (int)(i / S2), z = z0 + (int)(v / HW);
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k++) r[k] = 0.f;
    if (z >= za && z < zc) mx_load_row_b<4>(x, mx_sc<4>(x, 1, C, S), (size_t)blk * S + (size_t)z * HW + v % HW, bw, r);
    mx_store_row_b<8>(y, mx_sc<8>(y, 1, C, S2), i, bw, r);
}
extern "C" void lp_mx4_to_mx8_z(const void *x4, int C, int D, size_t HW, int z0, int nz, int za, int zc, void *y8) {
    const size_t n = (size_t)mx_nb(C) * nz * HW;
    mx4_to_mx8_z_k<<<nblk_(n, 256), 256>>>((const uint8_t *)x4, (uint8_t *)y8, C, D, HW, z0, nz, za, zc); LPCK();
}
__global__ void mx8_slice_z_k(const uint8_t *x, uint8_t *y, int C, int D, size_t HW, int z0, int nz) {
    const int bw = mx_bw(C), nb = mx_nb(C); const size_t S = (size_t)D * HW, S2 = (size_t)nz * HW;
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)nb * S2) return;
    const size_t ri = (i / S2) * S + (size_t)z0 * HW + i % S2;
    const uint8_t *sx = mx_sc<8>(x, 1, C, S); uint8_t *sy = mx_sc<8>(y, 1, C, S2);
    for (int k = 0; k < bw; k += 4) *(unsigned *)(y + i * bw + k) = *(const unsigned *)(x + ri * bw + k);
    sy[i] = sx[ri];
}
extern "C" void lp_mx8_slice_z(const void *x8, int C, int D, size_t HW, int z0, int nz, void *y8) {
    const size_t n = (size_t)mx_nb(C) * nz * HW;
    mx8_slice_z_k<<<nblk_(n, 256), 256>>>((const uint8_t *)x8, (uint8_t *)y8, C, D, HW, z0, nz); LPCK();
}
/* MX -> fp32 [n][C][S] (tests) */
template <int B>
__global__ void mx_to_f32_k(const uint8_t *x, float *y, int N, int C, size_t S) {
    const int bw = mx_bw(C), nb = mx_nb(C);
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)N * nb * S) return;
    size_t v = i % S; int blk = (int)((i / S) % nb), n = (int)(i / (S * nb));
    float r[32];
    mx_load_row_b<B>(x, mx_sc<B>(x, N, C, S), i, bw, r);
#pragma unroll
    for (int k = 0; k < 32; k++) { int c = blk * bw + k; if (k < bw && c < C) y[((size_t)n * C + c) * S + v] = r[k]; }
}
extern "C" void lp_mx8_to_f32(const void *x, int N, int C, size_t S, float *y) {
    size_t n = (size_t)N * mx_nb(C) * S;
    mx_to_f32_k<8><<<nblk_(n, 256), 256>>>((const uint8_t *)x, y, N, C, S); LPCK();
}
extern "C" void lp_mx4_to_f32(const void *x, int N, int C, size_t S, float *y) {
    size_t n = (size_t)N * mx_nb(C) * S;
    mx_to_f32_k<4><<<nblk_(n, 256), 256>>>((const uint8_t *)x, y, N, C, S); LPCK();
}
/* test probes: mean of n stochastic e2m1 roundings of v (seeded per element), and the raw cvt.rn.satfinite.e2m1x2 nibble of v */
__global__ void sr_e2m1_probe_k(float v, size_t n, double *acc) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float q = sr_e2m1(v, sr_hash(0x1234567u, i));
    atomicAdd(acc, (double)q);
}
extern "C" double lp_sr_e2m1_mean(float v, size_t n) {
    double *d; cudaMalloc(&d, sizeof(double)); cudaMemset(d, 0, sizeof(double));
    sr_e2m1_probe_k<<<nblk_(n, 256), 256>>>(v, n, d);
    double h = 0; cudaMemcpy(&h, d, sizeof(double), cudaMemcpyDeviceToHost); cudaFree(d); LPCK();
    return h / (double)n;
}
__global__ void cvt_e2m1_probe_k(const float *v, unsigned char *o, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) o[i] = cvt_e2m1x2(v[i], 0.f) & 15; }
extern "C" void lp_cvt_e2m1_probe(const float *hv, unsigned char *ho, int n) {
    float *d; unsigned char *o; cudaMalloc(&d, n * 4); cudaMalloc(&o, n); cudaMemcpy(d, hv, n * 4, cudaMemcpyHostToDevice);
    cvt_e2m1_probe_k<<<nblk_(n, 128), 128>>>(d, o, n);
    cudaMemcpy(ho, o, n, cudaMemcpyDeviceToHost); cudaFree(d); cudaFree(o); LPCK();
}
/* elementwise ops on MX activations of either format: B / BX / BY = element bits of the MX operand (8: mx8, 4: mx4), BX = 0 a
   plane-major input of type TI. lp dtype codes at the entry points: 0 fp32, 1 bf16, 2 fp16, 3 mx8, 4 mx4. */
