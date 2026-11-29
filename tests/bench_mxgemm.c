/* bench_mxgemm: lp_mx_gemm_ex (MX-fp8 / fp4, fp32 operands, packed path) on the dinovol g256 ViT shapes of a 128^3 window
   (M 4101 tokens): qkv 480 -> 1440, proj 480 -> 480, fc1 480 -> 6912, fc2 3456 -> 480. usage: bench_mxgemm [bits] */
#include "nn.h"
#include "nn_lp.h"
#include "attn.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    const int bits = argc > 1 ? atoi(argv[1]) : 8;
    if (nn_init(0)) { printf("SKIP: no GPU\n"); return 0; }
    const int M = 4101, sh[4][2] = {{480, 1440}, {480, 480}, {480, 6912}, {3456, 480}};
    for (int s = 0; s < 4; s++) {
        const int K = sh[s][0], N = sh[s][1];
        float *A = nn_malloc((size_t)M * K * 4), *B = nn_malloc((size_t)N * K * 4), *C = nn_malloc((size_t)M * N * 4);
        float *h = malloc((size_t)(M > N ? M : N) * K * 4); for (size_t i = 0; i < (size_t)(M > N ? M : N) * K; i++) h[i] = (float)((i * 2654435761u) % 1000) / 500.f - 1.f;
        nn_h2d(A, h, (size_t)M * K * 4); nn_h2d(B, h, (size_t)N * K * 4);
        lp_mx_gemm_ex(bits, 0, 1, M, N, K, A, B, C, 0.f, nullptr, nullptr); nn_sync();
        double best = 1e9; for (int r = 0; r < 10; r++) { nn_sync(); double t0 = now(); lp_mx_gemm_ex(bits, 0, 1, M, N, K, A, B, C, 0.f, nullptr, nullptr); nn_sync(); if (now() - t0 < best) best = now() - t0; }
        printf("M %d K %4d N %4d: %.3f ms  %.1f TFLOP/s (incl. packing both operands)\n", M, K, N, best * 1e3, 2.0 * M * N * K / best / 1e12);
        nn_free(A); nn_free(B); nn_free(C); free(h);
    }
    return 0;
}
