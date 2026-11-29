/* tests/test_ink_pu.c: train --ink-loss brier-nnpu (src/nn_inkpu.cu, ScribblePU's no-ascent Brier-nnPU). A host reference in double
   (the formula of villa_pr/brier_nnpu.py, batch_neg_risk) against central differences, then the GPU (stats over 3 slabs, fin, grad
   in write and add mode, fp16 and bf16 gradients) against the host. Cases: the plain risk, a clamped one (R < 0: no U gradient), no
   blank voxels, too few positives (only the blank term). --dump DIR: the fixed tensors and the GPU's loss / gradient for
   tests/test_ink_pu_ref.py (the Python reference). */
#include "nn.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fprintf(stderr, "\n"); fails++; } } while (0)
static double urand(unsigned *s) { *s = *s * 1664525u + 1013904223u; return (*s >> 8) / 16777216.0; }
enum { NZ = 3, HW = 4096, N = NZ * HW };
/* the host loss on z (double), the gradient into g (nullable) */
static double host_loss(const double *z, const uint8_t *ink, const uint8_t *m, size_t n, const nn_inkpu_cfg *c, double *g) {
    double nP = 0, nU = 0, nB = 0, sPp = 0, sPn = 0, sUn = 0, sBn = 0;
    for (size_t i = 0; i < n; i++) {
        if (!m[i]) continue;
        const double p = 1 / (1 + exp(-z[i])), ln = (p - c->ylo) * (p - c->ylo);
        if (ink[i] == 255) { nB++; sBn += ln; } else if (ink[i] >= 127) { nP++; sPp += (p - c->yhi) * (p - c->yhi); sPn += ln; } else { nU++; sUn += ln; }
    }
    double L = 0, cPp = 0, cPn = 0, cU = 0;
    if (nP >= c->min_pos && nU >= c->min_u) {
        const double a = fmax(1.05, (double)c->alpha * c->rho), nV = nP + nU, fU = nU / nV;
        const double pu = fmin(c->cap_u, fmax(0.0, (a - 1) * nP / nU)), pt = fmin(c->cap_tot, fmax(0.01, a * nP / nV));
        const double R = sUn / nU - pu * sPn / nP;
        L = pt * sPp / nP + fU * (R > 0 ? R : 0); cPp = pt / nP; if (R >= 0) { cPn = -fU * pu / nP; cU = fU / nU; }
    }
    const double wb = nB > 0 ? c->w_blank : 0, k = 1 - wb;
    L = k * L + (nB > 0 ? wb * sBn / nB : 0);
    if (g) for (size_t i = 0; i < n; i++) {
        g[i] = 0; if (!m[i]) continue;
        const double p = 1 / (1 + exp(-z[i])), s = p * (1 - p);
        const double d = ink[i] == 255 ? wb / nB * (p - c->ylo) : ink[i] >= 127 ? k * (cPp * (p - c->yhi) + cPn * (p - c->ylo)) : k * cU * (p - c->ylo);
        g[i] = 2 * d * s;
    }
    return L;
}
static float h2f(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float)v; }
static float b2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
/* case k: labels and fp16 logits */
static void make_case(int k, uint8_t *ink, uint8_t *m, uint16_t *l16, unsigned seed) {
    unsigned s = seed;
    for (int i = 0; i < N; i++) {
        const double u = urand(&s);
        int cls = u < 0.15 ? 0 : u < 0.65 ? 1 : u < 0.70 ? 2 : 3;   /* P, U, B, unknown */
        if (k == 2 && cls == 2) cls = 1;                             /* no blank */
        if (k == 3 && cls == 0 && urand(&s) > 0.001) cls = 1;        /* ~2 positives: below min_pos */
        ink[i] = cls == 0 ? (uint8_t)(127 + urand(&s) * 128) : cls == 1 ? (uint8_t)(urand(&s) * 127) : 255; m[i] = cls != 3;
        double z = 8 * urand(&s) - 4;
        if (k == 1) z = cls == 0 ? 3 + urand(&s) : cls == 1 ? -1.0986 + 0.2 * (urand(&s) - 0.5) : z;   /* U at p ~ y_lo, P high: R < 0 */
        _Float16 h = (_Float16)z; memcpy(&l16[i], &h, 2);
    }
}
int main(int argc, char **argv) {
    const char *dump = argc > 2 && !strcmp(argv[1], "--dump") ? argv[2] : nullptr;
    const nn_inkpu_cfg cfg = {.alpha = 7, .rho = 0.96f, .ylo = 0.25f, .yhi = 0.82f, .w_blank = 1.f / 6, .min_pos = 30, .min_u = 50, .cap_u = 0.55f, .cap_tot = 0.65f};
    uint8_t *ink = malloc(N), *m = malloc(N); uint16_t *l16 = malloc(N * 2), *gh = malloc(N * 2); double *z = malloc(N * 8), *g = malloc(N * 8);
    /* host: central differences on case 0 and the clamped case 1 (double logits from the fp16 values) */
    for (int k = 0; k < 2; k++) {
        make_case(k, ink, m, l16, 5 + k); for (int i = 0; i < N; i++) z[i] = h2f(l16[i]);
        host_loss(z, ink, m, N, &cfg, g); double emax = 0, gmax = 0; unsigned s = 9;
        for (int t = 0; t < 200; t++) {
            const int i = (int)(urand(&s) * N); const double h = 1e-5, z0 = z[i];
            z[i] = z0 + h; const double a = host_loss(z, ink, m, N, &cfg, nullptr); z[i] = z0 - h; const double b = host_loss(z, ink, m, N, &cfg, nullptr); z[i] = z0;
            const double cd = (a - b) / (2 * h); if (fabs(cd - g[i]) > emax) emax = fabs(cd - g[i]); if (fabs(g[i]) > gmax) gmax = fabs(g[i]);
        }
        fprintf(stderr, "host case %d: central differences max |cd - analytic| %.3g of max |g| %.3g\n", k, emax, gmax);
        CHECK(emax < 1e-6 * (gmax > 0 ? gmax : 1) + 1e-12, "host gradient case %d off: %.3g", k, emax);
    }
    if (getenv("UFSM_TEST_NO_GPU") || nn_init(0) != 0) { fprintf(stderr, "test_ink_pu: no GPU, host checks only\n"); return fails ? 1 : 0; }
    uint8_t *dink = nn_malloc(N), *dm = nn_malloc(N); void *dl = nn_malloc(N * 2), *dg = nn_malloc(N * 2); double *dacc = nn_malloc(7 * sizeof(double)); float *dcoef = nn_malloc(8 * sizeof(float));
    FILE *df = nullptr;
    if (dump) { char fn[1024]; snprintf(fn, sizeof fn, "%s/pu.bin", dump); df = fopen(fn, "wb"); if (!df) { perror(fn); return 1; } }
    for (int k = 0; k < 4; k++) {
        make_case(k, ink, m, l16, 5 + k); for (int i = 0; i < N; i++) z[i] = h2f(l16[i]);
        const double Lh = host_loss(z, ink, m, N, &cfg, g);
        nn_h2d(dink, ink, N); nn_h2d(dm, m, N); nn_h2d(dl, l16, N * 2); nn_zero(dacc, 7 * sizeof(double));
        for (int sl = 0; sl < NZ; sl++) nn_inkpu_stats((const uint16_t *)dl + (size_t)sl * HW, dink + (size_t)sl * HW, dm + (size_t)sl * HW, HW, cfg.ylo, cfg.yhi, dacc);
        nn_inkpu_fin(dacc, &cfg, dcoef); float coef[8]; nn_d2h(coef, dcoef, sizeof coef);
        const float mul = (float)N;   /* (the gradients x N: fp16's normal range, as the trainer's gradient scale does) */
        double worst[2] = {0, 0}, gm = 0; for (int i = 0; i < N; i++) if (fabs(g[i]) > gm) gm = fabs(g[i]);
        for (int bf = 0; bf < 2; bf++) {
            for (int sl = 0; sl < NZ; sl++) nn_inkpu_grad((const uint16_t *)dl + (size_t)sl * HW, bf, dink + (size_t)sl * HW, dm + (size_t)sl * HW, HW, dcoef, cfg.ylo, cfg.yhi, mul, 0, (uint16_t *)dg + (size_t)sl * HW);
            nn_d2h(gh, dg, N * 2);
            for (int i = 0; i < N; i++) { const double e = fabs((bf ? b2f(gh[i]) : h2f(gh[i])) / mul - g[i]); if (e > worst[bf]) worst[bf] = e; }
        }
        /* add mode: into a prefilled plane (fp16) = prefill + the gradient, within one rounding */
        uint16_t *pre = malloc(N * 2); unsigned s = 77; for (int i = 0; i < N; i++) { _Float16 h = (_Float16)(urand(&s) - 0.5); memcpy(&pre[i], &h, 2); }
        nn_h2d(dg, pre, N * 2); nn_inkpu_grad(dl, 0, dink, dm, N, dcoef, cfg.ylo, cfg.yhi, mul, 1, dg); nn_d2h(gh, dg, N * 2);
        double wadd = 0; for (int i = 0; i < N; i++) { const double e = fabs(h2f(gh[i]) - (h2f(pre[i]) + g[i] * mul)); if (e > wadd) wadd = e; }
        /* in place (write mode on the logits plane) == out of place */
        nn_inkpu_grad(dl, 0, dink, dm, N, dcoef, cfg.ylo, cfg.yhi, mul, 0, dg); uint16_t *ga = malloc(N * 2); nn_d2h(ga, dg, N * 2);
        nn_inkpu_grad(dl, 0, dink, dm, N, dcoef, cfg.ylo, cfg.yhi, mul, 0, dl); nn_d2h(gh, dl, N * 2); const int inpl = memcmp(ga, gh, N * 2) != 0;
        fprintf(stderr, "case %d: loss device %.9g host %.9g, clamped %g, R %.4g, active %g; |grad - host| max fp16 %.3g bf16 %.3g of %.3g (x N), add %.3g%s\n",
                k, coef[4], Lh, coef[5], coef[6], coef[7], worst[0] * mul, worst[1] * mul, gm * mul, wadd, inpl ? ", IN PLACE DIFFERS" : "");
        CHECK(fabs(coef[4] - Lh) <= 1e-5 * fabs(Lh) + 1e-9, "case %d loss %.9g vs %.9g", k, coef[4], Lh);
        CHECK(worst[0] * mul <= 2e-3 * gm * mul + 1e-4 && worst[1] * mul <= 1e-2 * gm * mul + 1e-3, "case %d gradient", k);
        CHECK(wadd <= 2e-3 * (gm * mul + 0.5) + 1e-4 && !inpl, "case %d add / in place", k);
        CHECK(k != 1 || coef[5] == 1.f, "case 1 should clamp (R %g)", coef[6]);
        CHECK(k == 1 || k == 3 || coef[5] == 0.f, "case %d should not clamp", k);
        CHECK(k != 3 || coef[7] == 0.f, "case 3 should be inactive");
        if (df) {   /* per case: n, the fp16 logits, labels, mask, the device loss, its fp16 gradient / mul (float32) */
            nn_h2d(dl, l16, N * 2); nn_inkpu_grad(dl, 0, dink, dm, N, dcoef, cfg.ylo, cfg.yhi, mul, 0, dg); nn_d2h(gh, dg, N * 2);
            const int32_t nn = N; fwrite(&nn, 4, 1, df); fwrite(l16, 2, N, df); fwrite(ink, 1, N, df); fwrite(m, 1, N, df); fwrite(&coef[4], 4, 1, df);
            for (int i = 0; i < N; i++) { const float v = h2f(gh[i]) / mul; fwrite(&v, 4, 1, df); }
        }
        free(pre); free(ga);
    }
    if (df) fclose(df);
    if (fails) { fprintf(stderr, "test_ink_pu: %d failures\n", fails); return 1; }
    fprintf(stderr, "test_ink_pu: ok\n"); return 0;
}
