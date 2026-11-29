/* train --ink-loss brier-nnpu: the "no-ascent" Brier-nnPU ink loss of ScribblePU (github.com/DomRusso2/scribble-pu, MIT; villa_pr/brier_nnpu.py
   VillaBrierNNPULoss, batch_neg_risk: one risk over the window), on the ink head's voxels (DESIGN 2026-11-28).
   Classes over the window's known ink voxels (the slab mask m after every target step): P = label >= 127 (confirmed ink), B = the --ink-air
   lattice (label 255 with m set: certain blank), U = the other known voxels (label < 127: unlabelled, not negative). With p = sigmoid(z),
   l_pos = (p - y_hi)^2, l_neg = (p - y_lo)^2, a = max(1.05, alpha rho), nV = nP + nU:
     pi_u = min(cap_u, max(0, (a - 1) nP / nU)), pi_tot = min(cap_tot, max(0.01, a nP / nV)), fU = nU / nV,
     R = mean_U l_neg - pi_u mean_P l_neg,   L_pu = pi_tot mean_P l_pos + fU max(R, 0)   (nP >= min_pos and nU >= min_u, else 0),
     L = (1 - w_blank) L_pu + w_blank mean_B l_neg  when B is not empty, else L_pu.
   max(R, 0) replaces nnPU's gradient ascent: with R < 0 the U / P-negative terms have no gradient (torch.clamp's: R >= 0 passes it).
   Two passes as the head slabs: stats (pass 0) sums nP nU nB, sum_P l_pos, sum_P l_neg, sum_U l_neg, sum_B l_neg per slab in a fixed
   order (deterministic); fin turns them into the loss and per-class coefficients on the device; grad (pass 1) writes or adds
   dL/dz = 2 c (p - y) p (1 - p) x mul (x the head plane scale) into the slab's 16-bit gradient (bf: bf16, else fp16).
   The logits are the head slab's fp16 plane; with add 0 the gradient may overwrite them in place (each voxel read before its write). */
#include "nn_common.cuh"
#include "nn.h"

enum { PU_NB = 256, PU_NS = 7 };   /* stats blocks (a fixed grid: fixed summation order), sums */
static double *g_pu_part[64];   /* mgpu: per-device (indexed by the calling thread's device): PU_NB x PU_NS block partials */

__global__ void inkpu_stats_k(const f16 *lg, const uint8_t *ink, const uint8_t *m, size_t n, float ylo, float yhi, double *part) {
    __shared__ double sh[PU_NS][256];
    double s[PU_NS] = {0, 0, 0, 0, 0, 0, 0};
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        if (!m[i]) continue;
        const unsigned v = ink[i];
        const float p = 1.f / (1.f + expf(-__half2float(lg[i]))), dn = p - ylo, ln = dn * dn;
        if (v == 255u) { s[2] += 1; s[6] += ln; }                       /* B: the air lattice */
        else if (v >= 127u) { const float dp = p - yhi; s[0] += 1; s[3] += dp * dp; s[4] += ln; }   /* P */
        else { s[1] += 1; s[5] += ln; }                                  /* U */
    }
    for (int k = 0; k < PU_NS; k++) sh[k][threadIdx.x] = s[k];
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) { if ((int)threadIdx.x < w) for (int k = 0; k < PU_NS; k++) sh[k][threadIdx.x] += sh[k][threadIdx.x + w]; __syncthreads(); }
    if (!threadIdx.x) for (int k = 0; k < PU_NS; k++) part[(size_t)blockIdx.x * PU_NS + k] = sh[k][0];
}
__global__ void inkpu_sum_k(const double *part, double *acc) {   /* one thread per sum, the blocks in order */
    const int k = threadIdx.x; if (k >= PU_NS) return;
    double s = 0; for (int b = 0; b < PU_NB; b++) s += part[(size_t)b * PU_NS + k];
    acc[k] += s;
}
extern "C" void nn_inkpu_stats(const void *lg, const uint8_t *ink, const uint8_t *m, size_t n, float ylo, float yhi, double *acc) {
    if (!n) return;
    int dev = 0; cudaGetDevice(&dev); if (dev < 0 || dev >= 64) dev = 0;
    if (!g_pu_part[dev]) CK(cudaMalloc(&g_pu_part[dev], (size_t)PU_NB * PU_NS * sizeof(double)));
    inkpu_stats_k<<<PU_NB, 256>>>((const f16 *)lg, ink, m, n, ylo, yhi, g_pu_part[dev]);
    KCHECK();
    inkpu_sum_k<<<1, 32>>>(g_pu_part[dev], acc); KCHECK();
}
/* acc (7 sums) -> coef: [0] P on (p - y_hi), [1] P on (p - y_lo), [2] U, [3] B (each the dL/dp factor before 2 (p - y)), [4] the loss L,
   [5] 1 when the clamp held R < 0 (no U gradient), [6] R, [7] 1 when the PU part was active */
__global__ void inkpu_fin_k(const double *acc, nn_inkpu_cfg c, float *coef) {
    const double nP = acc[0], nU = acc[1], nB = acc[2];
    double Lpu = 0, cPp = 0, cPn = 0, cU = 0, R = 0; int clamped = 0, act = 0;
    if (nP >= c.min_pos && nU >= c.min_u) {
        act = 1;
        const double a = fmax(1.05, (double)c.alpha * c.rho), nV = nP + nU, fU = nU / nV;
        const double pu = fmin(c.cap_u, fmax(0.0, (a - 1.0) * nP / nU)), pt = fmin(c.cap_tot, fmax(0.01, a * nP / nV));
        R = acc[5] / nU - pu * (acc[4] / nP);
        clamped = R < 0;
        Lpu = pt * (acc[3] / nP) + fU * (R > 0 ? R : 0.0);
        cPp = pt / nP;
        if (R >= 0) { cPn = -fU * pu / nP; cU = fU / nU; }
    }
    const double wb = nB > 0 ? c.w_blank : 0.0, k = 1.0 - wb;
    coef[0] = (float)(k * cPp); coef[1] = (float)(k * cPn); coef[2] = (float)(k * cU); coef[3] = nB > 0 ? (float)(wb / nB) : 0.f;
    coef[4] = (float)(k * Lpu + (nB > 0 ? wb * acc[6] / nB : 0.0)); coef[5] = (float)clamped; coef[6] = (float)R; coef[7] = (float)act;
}
extern "C" void nn_inkpu_fin(const double *acc, const nn_inkpu_cfg *c, float *coef) { inkpu_fin_k<<<1, 1>>>(acc, *c, coef); KCHECK(); }

template <typename G> __global__ void inkpu_grad_k(const f16 *lg, const uint8_t *ink, const uint8_t *m, size_t n, const float *coef, float ylo, float yhi,
                                                               float mul, const float *hp, int add, G *gl) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = 0.f;
    if (m[i]) {
        const unsigned v = ink[i];
        const float p = 1.f / (1.f + expf(-__half2float(lg[i]))), s = p * (1.f - p);
        float d;
        if (v == 255u) d = coef[3] * (p - ylo);
        else if (v >= 127u) d = coef[0] * (p - yhi) + coef[1] * (p - ylo);
        else d = coef[2] * (p - ylo);
        g = hgs_mul(2.f * d * s * mul, hp);
    }
    if (add) { if (g != 0.f) gl[i] = (G)(h2f<G>(gl[i]) + g); }
    else gl[i] = (G)g;
}
extern "C" void nn_inkpu_grad(const void *lg, int bf, const uint8_t *ink, const uint8_t *m, size_t n, const float *coef, float ylo, float yhi, float mul, int add, void *gl) {
    if (!n) return;
    if (bf) inkpu_grad_k<bf16><<<nblk(n, 256), 256>>>((const f16 *)lg, ink, m, n, coef, ylo, yhi, mul, GSHP, add, (bf16 *)gl);
    else inkpu_grad_k<f16><<<nblk(n, 256), 256>>>((const f16 *)lg, ink, m, n, coef, ylo, yhi, mul, GSHP, add, (f16 *)gl);
    KCHECK();
}
