/* dino-train --dk (src/dn_dk.c): the class rule (mod-14 signed turn difference, |dk| >= 5 one class, unlabelled -1), the pair sampler
   (labelled, within dmax, distances spread over [0, dmax]), and the MLP's analytic gradients (parameters and the embeddings) against
   central differences in double-checked float; Adam lowers the loss on a learnable toy (dk from the embeddings' first coordinate). */
#include "../src/dn_dk.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)
static uint64_t s0 = 12345;
static double ur(void) { s0 = s0 * 6364136223846793005ull + 1442695040888963407ull; return (double)(s0 >> 11) / 9007199254740992.0; }
static int code_of(int wrap, int sub) { return 1 + wrap * 18 + sub; }   /* sub 0..17 */
int main(void) {
    /* class rule */
    CHECK(dk_class(code_of(3, 5), code_of(3, 17)) == 4, "same wrap -> class 4");
    CHECK(dk_class(code_of(3, 0), code_of(5, 0)) == 6, "+2 -> class 6");
    CHECK(dk_class(code_of(5, 0), code_of(3, 0)) == 2, "-2 -> class 2");
    CHECK(dk_class(code_of(13, 0), code_of(1, 0)) == 6, "13 -> 1 is +2 mod 14");
    CHECK(dk_class(code_of(0, 0), code_of(6, 0)) == DK_C - 1, "+6 -> far");
    CHECK(dk_class(0, code_of(1, 0)) == -1 && dk_class(255, code_of(1, 0)) == -1 && dk_class(code_of(1, 0), 256) == -1, "unlabelled -> -1");
    /* pairs */
    enum { N = 600, D = 16, M = 3000 };
    int *code = malloc(N * 4), *xyz = malloc(N * 12), *pi = malloc(M * 4), *pj = malloc(M * 4);
    for (int i = 0; i < N; i++) { for (int d = 0; d < 3; d++) xyz[3 * i + d] = (int)(ur() * 200); code[i] = i % 37 == 0 ? 255 : code_of((int)(ur() * 14), (int)(ur() * 18)); }
    uint64_t rs = 7; const int m = dk_pairs(code, xyz, N, 200.f, M, &rs, pi, pj);
    CHECK(m > M / 2, "pairs: %d of %d", m, M);
    int lo = 0, hi = 0;
    for (int q = 0; q < m; q++) {
        const int i = pi[q], j = pj[q]; double d2 = 0; for (int d = 0; d < 3; d++) d2 += (double)(xyz[3 * j + d] - xyz[3 * i + d]) * (xyz[3 * j + d] - xyz[3 * i + d]);
        CHECK(i != j && dk_class(code[i], code[j]) >= 0 && sqrt(d2) <= 200.0 + 1e-9, "pair %d: %d %d", q, i, j);
        if (sqrt(d2) < 66) lo++; else if (sqrt(d2) > 133) hi++;
    }
    CHECK(lo > m / 8 && hi > m / 8, "pair distances spread: %d near, %d far of %d", lo, hi, m);
    /* gradients */
    dn_dk k; CHECK(dk_init(&k, D, 24, 3) == 0, "init");
    float *e = malloc((size_t)N * D * 4), *ge = calloc((size_t)N * D, 4), *ge2 = calloc((size_t)N * D, 4);
    for (int i = 0; i < N * D; i++) e[i] = (float)(2 * ur() - 1);
    const int mm = 40; double acc;
    dk_loss_grad(&k, e, code, pi, pj, mm, 0.7f, ge, &acc);
    float *g = malloc(k.np * 4); memcpy(g, k.g, k.np * 4);
    double worst = 0; int bad = 0; const float h = 1e-3f;   /* (a ReLU kink crossed by +-h spoils a few entries: <= 5 % may exceed 2e-2) */
    for (int t = 0; t < 60; t++) {   /* parameters */
        const size_t i = (size_t)(ur() * k.np); const float p0 = k.p[i];
        k.p[i] = p0 + h; const double lp = dk_loss_grad(&k, e, code, pi, pj, mm, 0.7f, ge2, nullptr);
        k.p[i] = p0 - h; const double lm = dk_loss_grad(&k, e, code, pi, pj, mm, 0.7f, ge2, nullptr); k.p[i] = p0;
        const double num = (lp - lm) / (2 * h), err = fabs(num - g[i]) / (fabs(num) + fabs(g[i]) + 1e-4); if (err > worst) worst = err; bad += err > 2e-2;
    }
    CHECK(bad <= 3 && worst < 0.2, "parameter gradients: %d of 60 above 2e-2, worst relative error %.3g", bad, worst);
    double we = 0; int bade = 0;
    for (int t = 0; t < 60; t++) {   /* embeddings of paired points */
        const int q = (int)(ur() * mm), c = (int)(ur() * D), pt = t & 1 ? pi[q] : pj[q]; const size_t i = (size_t)pt * D + c; const float p0 = e[i];
        e[i] = p0 + h; const double lp = dk_loss_grad(&k, e, code, pi, pj, mm, 0.7f, ge2, nullptr);
        e[i] = p0 - h; const double lm = dk_loss_grad(&k, e, code, pi, pj, mm, 0.7f, ge2, nullptr); e[i] = p0;
        const double num = (lp - lm) / (2 * h), err = fabs(num - ge[i]) / (fabs(num) + fabs(ge[i]) + 1e-4); if (err > we) we = err; bade += err > 2e-2;
    }
    CHECK(bade <= 3 && we < 0.2, "embedding gradients: %d of 60 above 2e-2, worst relative error %.3g", bade, we);
    /* learnable toy: e[i][0] = wrap / 14 -> dk is a function of the pair; Adam must get the loss well down */
    for (int i = 0; i < N; i++) { const int w = code[i] >= 1 && code[i] <= 254 ? ((code[i] - 1) / 18) % 14 : 0; for (int c = 0; c < D; c++) e[(size_t)i * D + c] = c == 0 ? w / 14.f : c == 1 ? cosf(w * 0.449f) : c == 2 ? sinf(w * 0.449f) : 0.f; }
    const double l0 = dk_loss_grad(&k, e, code, pi, pj, m, 1.f, ge2, nullptr); double l1 = l0;
    for (int it = 0; it < 1500; it++) { l1 = dk_loss_grad(&k, e, code, pi, pj, m, 1.f, ge2, &acc); dk_adam(&k, 3e-3f); }
    CHECK(l1 < 0.5 * l0 && acc > 0.7, "Adam: loss %.3f -> %.3f, accuracy %.3f", l0, l1, acc);
    dk_free(&k); free(code); free(xyz); free(pi); free(pj); free(e); free(ge); free(ge2); free(g);
    if (fails) { fprintf(stderr, "test_dn_dk: %d FAILED\n", fails); return 1; }
    printf("test_dn_dk: OK (%d pairs, gradients %.1e / %.1e, toy loss %.3f -> %.3f, accuracy %.3f)\n", m, worst, we, l0, l1, acc);
    return 0;
}
