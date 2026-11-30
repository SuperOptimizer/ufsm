/* train --distill-far (src/dn_pot.c): the pair sampler (distance inside [dmin, dmax], spread over it, different windings), the potential MLP's analytic gradients
   (parameters and embeddings, both ends of a pair) against central differences, the Huber branches, and Adam fitting a learnable toy (the embedding carries the
   absolute winding, pairs span up to ~50 turns: no aliasing, the signed integer difference is recovered). */
#include "../src/dn_pot.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)
static uint64_t s0 = 777;
static double ur(void) { s0 = s0 * 6364136223846793005ull + 1442695040888963407ull; return (double)(s0 >> 11) / 9007199254740992.0; }
int main(void) {
    enum { N = 800, D = 16, M = 3000 };
    int *ak = malloc(N * 4), *xyz = malloc(N * 12), *pi = malloc(M * 4), *pj = malloc(M * 4);
    for (int i = 0; i < N; i++) { for (int d = 0; d < 3; d++) xyz[3 * i + d] = (int)(ur() * 320); ak[i] = (int)(ur() * 18 * 50); }   /* up to 50 turns */
    uint64_t rs = 9; const int m = pot_pairs(ak, xyz, N, 104.f, 312.f, M, &rs, pi, pj);
    CHECK(m > M / 3, "pairs: %d of %d", m, M);
    int bins[POT_NB] = {0};
    for (int q = 0; q < m; q++) {
        const int i = pi[q], j = pj[q]; double d2 = 0; for (int d = 0; d < 3; d++) d2 += (double)(xyz[3 * j + d] - xyz[3 * i + d]) * (xyz[3 * j + d] - xyz[3 * i + d]);
        const double d = sqrt(d2);
        CHECK(i != j && ak[i] != ak[j] && d >= 104.0 - 1e-9 && d <= 312.0 + 1e-9, "pair %d: %d %d d %.1f", q, i, j, d);
        int b = (int)(POT_NB * (d - 104.0) / 208.0); if (b >= POT_NB) b = POT_NB - 1; bins[b]++;
    }
    for (int b = 0; b < POT_NB; b++) CHECK(bins[b] > m / 8, "distance bin %d: %d of %d", b, bins[b], m);
    dn_pot k; CHECK(pot_init(&k, D, 24, 3) == 0, "init");
    float *e = malloc((size_t)N * D * 4), *ge = calloc((size_t)N * D, 4), *ge2 = calloc((size_t)N * D, 4);
    for (int i = 0; i < N * D; i++) e[i] = (float)(2 * ur() - 1);
    const int mm = 40; double acc[10]; const float S = 16.f;
    for (int br = 0; br < 2; br++) {   /* delta 100: the quadratic branch; delta 0.05: the linear branch (|r| > delta for most pairs) */
        const float delta = br ? 0.05f : 100.f; memset(ge, 0, (size_t)N * D * 4);
        pot_loss_grad(&k, e, ak, xyz, 104.f, 312.f, pi, pj, mm, 0.7f, S, delta, ge, acc);
        float *g = malloc(k.np * 4); memcpy(g, k.g, k.np * 4);
        double worst = 0; int bad = 0; const float h = 2e-4f;
        for (int t = 0; t < 60; t++) {
            const size_t i = (size_t)(ur() * k.np); const float p0 = k.p[i];
            k.p[i] = p0 + h; const double lp = pot_loss_grad(&k, e, ak, xyz, 104.f, 312.f, pi, pj, mm, 0.7f, S, delta, ge2, nullptr);
            k.p[i] = p0 - h; const double lm = pot_loss_grad(&k, e, ak, xyz, 104.f, 312.f, pi, pj, mm, 0.7f, S, delta, ge2, nullptr); k.p[i] = p0;
            const double num = (lp - lm) / (2 * h), err = fabs(num - g[i]) / (fabs(num) + fabs(g[i]) + 1e-4); if (err > worst) worst = err; bad += err > 2e-2;
        }
        CHECK(bad <= 3 && worst < 0.5, "delta %g parameter gradients: %d of 60 above 2e-2, worst %.3g", delta, bad, worst);
        double we = 0; int bade = 0;
        for (int t = 0; t < 60; t++) {
            const int q = (int)(ur() * mm), c = (int)(ur() * D), pt = t & 1 ? pi[q] : pj[q]; const size_t i = (size_t)pt * D + c; const float p0 = e[i];
            e[i] = p0 + h; const double lp = pot_loss_grad(&k, e, ak, xyz, 104.f, 312.f, pi, pj, mm, 0.7f, S, delta, ge2, nullptr);
            e[i] = p0 - h; const double lm = pot_loss_grad(&k, e, ak, xyz, 104.f, 312.f, pi, pj, mm, 0.7f, S, delta, ge2, nullptr); e[i] = p0;
            const double num = (lp - lm) / (2 * h), err = fabs(num - ge[i]) / (fabs(num) + fabs(ge[i]) + 1e-4); if (err > we) we = err; bade += err > 2e-2;
        }
        CHECK(bade <= 3 && we < 0.5, "delta %g embedding gradients: %d of 60 above 2e-2, worst %.3g", delta, bade, we);
        free(g);
    }
    /* toy: e carries the absolute winding (k / (18 S)), the difference of the potential must recover (k_j - k_i) / 18 turns to well inside half a turn */
    for (int i = 0; i < N; i++) for (int c = 0; c < D; c++) e[(size_t)i * D + c] = c == 0 ? (float)ak[i] / (18.f * 50.f) : c == 1 ? (float)sin(ak[i] / 90.0) : 0.05f * (float)(2 * ur() - 1);
    const double l0 = pot_loss_grad(&k, e, ak, xyz, 104.f, 312.f, pi, pj, m, 1.f, S, 0.25f, ge2, acc); double l1 = l0;
    for (int it = 0; it < 3000; it++) { l1 = pot_loss_grad(&k, e, ak, xyz, 104.f, 312.f, pi, pj, m, 1.f, S, 0.25f, ge2, acc); pot_adam(&k, 3e-3f); }
    const double a1 = acc[1] / acc[0], dk = acc[8] / acc[0];
    CHECK(l1 < 0.2 * l0 && a1 > 0.8 && dk > 8, "Adam: loss %.4f -> %.4f, accuracy (|error| < 1/2 turn) %.3f, mean |dk| %.1f turns", l0, l1, a1, dk);
    pot_free(&k); free(ak); free(xyz); free(pi); free(pj); free(e); free(ge); free(ge2);
    if (fails) { fprintf(stderr, "test_dn_pot: %d FAILED\n", fails); return 1; }
    printf("test_dn_pot: OK (%d pairs, toy loss %.4f -> %.4f, accuracy %.3f at mean |dk| %.1f turns)\n", m, l0, l1, a1, dk);
    return 0;
}
