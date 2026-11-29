/* bench_fp8lt: cuBLASLt e4m3 GEMMs (per-tensor scale, fp16 out + bias; and MXFP8 VEC32_UE8M0 block scales when the library takes them)
   vs fp16 on the dinovol g256 ViT shapes of a 128^3 window (M 4101). Timing only (random bytes). usage: bench_fp8lt */
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int run(cublasLtHandle_t lt, void *ws, size_t wsb, int M, int N, int K, int fp8, int mx, double *ms) {
    void *A, *B, *D, *bias; float *sa, *sb; void *sva = nullptr, *svb = nullptr;
    const size_t ea = fp8 ? 1 : 2;
    cudaMalloc(&A, (size_t)M * K * ea); cudaMalloc(&B, (size_t)N * K * ea); cudaMalloc(&D, (size_t)M * N * 2); cudaMalloc(&bias, (size_t)N * 2);
    cudaMemset(A, 0x31, (size_t)M * K * ea); cudaMemset(B, 0x32, (size_t)N * K * ea); cudaMemset(bias, 0, (size_t)N * 2);
    cudaMalloc((void **)&sa, 4); cudaMalloc((void **)&sb, 4); float one = 1.f; cudaMemcpy(sa, &one, 4, cudaMemcpyHostToDevice); cudaMemcpy(sb, &one, 4, cudaMemcpyHostToDevice);
    cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t tA = CUBLAS_OP_T, tB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof tA); cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof tB);
    const cublasLtEpilogue_t e = CUBLASLT_EPILOGUE_BIAS; cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof e);
    const cudaDataType_t bt = CUDA_R_16F; cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias);
    if (fp8 && !mx) { cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb, sizeof sb); cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof sa); }
    if (fp8 && mx) {
        const int32_t m = 2;   /* CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 */
        cublasLtMatmulDescSetAttribute(op, (cublasLtMatmulDescAttributes_t)31, &m, sizeof m); cublasLtMatmulDescSetAttribute(op, (cublasLtMatmulDescAttributes_t)32, &m, sizeof m);
        const size_t na = ((size_t)(N + 127) / 128 * 128) * ((K / 32 + 3) / 4 * 4), nb = ((size_t)(M + 127) / 128 * 128) * ((K / 32 + 3) / 4 * 4);
        cudaMalloc(&sva, na); cudaMalloc(&svb, nb); cudaMemset(sva, 127, na); cudaMemset(svb, 127, nb);
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sva, sizeof sva); cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &svb, sizeof svb);
    }
    const cudaDataType_t it = fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16F;
    cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatrixLayoutCreate(&la, it, K, N, K); cublasLtMatrixLayoutCreate(&lb, it, K, M, K);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, M, N); cublasLtMatrixLayoutCreate(&ld, CUDA_R_16F, N, M, N);
    cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref); cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb);
    cublasLtMatmulHeuristicResult_t h; int n = 0;
    int st = cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, ld, pref, 1, &h, &n);
    if (st || !n) { *ms = -1; return st ? st : -2; }
    const float al = 1.f, be = 0.f; double best = 1e9;
    for (int r = 0; r < 12; r++) { cudaDeviceSynchronize(); double t0 = now();
        st = cublasLtMatmul(lt, op, &al, B, la, A, lb, &be, D, lc, D, ld, &h.algo, ws, wsb, 0); cudaDeviceSynchronize();
        if (st) { *ms = -1; return st; } if (r && now() - t0 < best) best = now() - t0; }
    *ms = best * 1e3;
    cudaFree(A); cudaFree(B); cudaFree(D); cudaFree(bias); cudaFree(sa); cudaFree(sb); if (sva) { cudaFree(sva); cudaFree(svb); }
    return 0;
}
int main(void) {
    cublasLtHandle_t lt; if (cublasLtCreate(&lt)) { printf("SKIP: no cuBLASLt\n"); return 0; }
    void *ws; const size_t wsb = 64u << 20; cudaMalloc(&ws, wsb);
    const int M = 4101, sh[4][2] = {{480, 1440}, {480, 480}, {480, 6912}, {3456, 480}};
    for (int s = 0; s < 4; s++) {
        const int K = sh[s][0], N = sh[s][1]; double t16, t8, tmx;
        int r16 = run(lt, ws, wsb, M, N, K, 0, 0, &t16), r8 = run(lt, ws, wsb, M, N, K, 1, 0, &t8), rmx = run(lt, ws, wsb, M, N, K, 1, 1, &tmx);
        printf("K %4d N %4d: fp16 %.3f ms (rc %d)  e4m3 tensor-scale %.3f ms (rc %d)  MXFP8 %.3f ms (rc %d)  [%.0f / %.0f / %.0f TFLOP/s]\n", K, N, t16, r16, t8, r8, tmx, rmx,
               2e-9 * M * N * K / t16, 2e-9 * M * N * K / t8, 2e-9 * M * N * K / tmx);
    }
    return 0;
}
