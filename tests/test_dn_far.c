/* train --distill-far (src/dn_far.c): the circular target (wrapped w4 difference, none across components), the pair sampler (one component, distance inside
   [dmin, dmax] and spread over it), the MLP's analytic gradients (parameters and embeddings) against central differences, and Adam lowering the loss on a
   learnable toy (the winding difference is a function of the embeddings' hidden turn). */
#include "../src/dn_far.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)
static uint64_t s0 = 4242;
static double ur(void) { s0 = s0 * 6364136223846793005ull + 1442695040888963407ull; return (double)(s0 >> 11) / 9007199254740992.0; }
int main(void) {
    const double tol = 1e-9;
    CHECK(fabs(far_angle(5, 5)) < tol, "same code: 0");
    CHECK(fabs(far_angle(1, 19) - 2 * M_PI / 14) < tol, "+1 turn of 14");
    CHECK(fabs(far_angle(250, 3) - 2 * M_PI * 5 / 252.0) < tol, "wraps the mod-14 seam: 5 codes");
    CHECK(fabs(far_angle(3, 250) - 2 * M_PI * 247 / 252.0) < tol, "the reverse pair: the negative difference mod 252");
    CHECK(isnan(far_angle(255, 3)) && isnan(far_angle(0, 3)) && isnan(far_angle(-1, 3)) && isnan(far_angle(3, 253)), "unlabelled: none");
    enum { N = 800, D = 16, M = 3000 };
    int *code = malloc(N * 4), *xyz = malloc(N * 12), *pi = malloc(M * 4), *pj = malloc(M * 4);
    for (int i = 0; i < N; i++) { for (int d = 0; d < 3; d++) xyz[3 * i + d] = (int)(ur() * 320); code[i] = i % 41 == 0 ? 255 : 1 + (int)(ur() * 252); }
    uint64_t rs = 9; const int m = far_pairs(code, xyz, N, 104.f, 312.f, M, &rs, pi, pj);
    CHECK(m > M / 3, "pairs: %d of %d", m, M);
    int bins[FAR_NB] = {0};
    for (int q = 0; q < m; q++) {
        const int i = pi[q], j = pj[q]; double d2 = 0; for (int d = 0; d < 3; d++) d2 += (double)(xyz[3 * j + d] - xyz[3 * i + d]) * (xyz[3 * j + d] - xyz[3 * i + d]);
        const double d = sqrt(d2);
        CHECK(i != j && !isnan(far_angle(code[i], code[j])) && d >= 104.0 - 1e-9 && d <= 312.0 + 1e-9, "pair %d: %d %d d %.1f", q, i, j, d);
        int b = (int)(FAR_NB * (d - 104.0) / 208.0); if (b >= FAR_NB) b = FAR_NB - 1; bins[b]++;
    }
    for (int b = 0; b < FAR_NB; b++) CHECK(bins[b] > m / 8, "distance bin %d: %d of %d", b, bins[b], m);
    dn_far k; CHECK(far_init(&k, D, 24, 3) == 0, "init");
    float *e = malloc((size_t)N * D * 4), *ge = calloc((size_t)N * D, 4), *ge2 = calloc((size_t)N * D, 4);
    for (int i = 0; i < N * D; i++) e[i] = (float)(2 * ur() - 1);
    const int mm = 40; double acc[2 + 2 * FAR_NB];
    far_loss_grad(&k, e, code, xyz, 104.f, 312.f, pi, pj, mm, 0.7f, ge, acc);
    float *g = malloc(k.np * 4); memcpy(g, k.g, k.np * 4);
    double worst = 0; int bad = 0; const float h = 1e-3f;
    for (int t = 0; t < 60; t++) {
        const size_t i = (size_t)(ur() * k.np); const float p0 = k.p[i];
        k.p[i] = p0 + h; const double lp = far_loss_grad(&k, e, code, xyz, 104.f, 312.f, pi, pj, mm, 0.7f, ge2, nullptr);
        k.p[i] = p0 - h; const double lm = far_loss_grad(&k, e, code, xyz, 104.f, 312.f, pi, pj, mm, 0.7f, ge2, nullptr); k.p[i] = p0;
        const double num = (lp - lm) / (2 * h), err = fabs(num - g[i]) / (fabs(num) + fabs(g[i]) + 1e-4); if (err > worst) worst = err; bad += err > 2e-2;
    }
    CHECK(bad <= 3 && worst < 0.2, "parameter gradients: %d of 60 above 2e-2, worst %.3g", bad, worst);
    double we = 0; int bade = 0;
    for (int t = 0; t < 60; t++) {
        const int q = (int)(ur() * mm), c = (int)(ur() * D), pt = t & 1 ? pi[q] : pj[q]; const size_t i = (size_t)pt * D + c; const float p0 = e[i];
        e[i] = p0 + h; const double lp = far_loss_grad(&k, e, code, xyz, 104.f, 312.f, pi, pj, mm, 0.7f, ge2, nullptr);
        e[i] = p0 - h; const double lm = far_loss_grad(&k, e, code, xyz, 104.f, 312.f, pi, pj, mm, 0.7f, ge2, nullptr); e[i] = p0;
        const double num = (lp - lm) / (2 * h), err = fabs(num - ge[i]) / (fabs(num) + fabs(ge[i]) + 1e-4); if (err > we) we = err; bade += err > 2e-2;
    }
    CHECK(bade <= 3 && we < 0.2, "embedding gradients: %d of 60 above 2e-2, worst %.3g", bade, we);
    /* toy: e = (cos, sin of the point's code angle, ...): the target is a function of the pair's embeddings */
    for (int i = 0; i < N; i++) { const double a = 2 * M_PI * ((code[i] - 1) % 252) / 252.0; for (int c = 0; c < D; c++) e[(size_t)i * D + c] = c == 0 ? (float)cos(a) : c == 1 ? (float)sin(a) : 0.05f * (float)(2 * ur() - 1); }
    const double l0 = far_loss_grad(&k, e, code, xyz, 104.f, 312.f, pi, pj, m, 1.f, ge2, acc); double l1 = l0;
    for (int it = 0; it < 1500; it++) { l1 = far_loss_grad(&k, e, code, xyz, 104.f, 312.f, pi, pj, m, 1.f, ge2, acc); far_adam(&k, 3e-3f); }
    const double a1 = acc[1] / acc[0];
    CHECK(l1 < 0.3 * l0 && a1 > 0.9, "Adam: loss %.3f -> %.3f, accuracy %.3f", l0, l1, a1);
    far_free(&k); free(code); free(xyz); free(pi); free(pj); free(e); free(ge); free(ge2); free(g);
    if (fails) { fprintf(stderr, "test_dn_far: %d FAILED\n", fails); return 1; }
    printf("test_dn_far: OK (%d pairs, gradients %.1e / %.1e, toy loss %.3f -> %.3f, accuracy %.3f)\n", m, worst, we, l0, l1, a1);
    return 0;
}
