/* dinovol fine-tuning (dinovol-probe ft, src/dinovol_net.c dv_ft_*): the trainable blocks are at_block's with rope 3, the dinovol mixed
   RoPE (src/nn_attn.cu k_rope with at_geom.rmix). Checked here:
   - rope 3 against dinovol's own fp16 kernel (src/nn_dinovol.cu dv_rope) and a double reference, on q / k rows with 5 prefix tokens;
   - a whole rope-3 block (LN, QKV, QK-norm, mixed RoPE, attention, out projection, LN, SwiGLU, the dinovol layout: 5 unrotated prefix
     tokens, a g^3 grid): the GPU forward against a double CPU forward, and the GPU input / parameter gradients of L = sum(y R) against
     central finite differences of that double forward, on sampled coordinates of every tensor;
   - the frozen final LayerNorm's backward (at_ln_bwd with discarded gain / bias gradients, dv_ft_backward's first step) the same way.
   Pass: max |gpu - ref| / rms(ref) < 2e-3 (5e-3 for the fp16 kernel parity). */
#include "attn.h"
#include "dinovol.h"
#include "nn.h"
#include "xnet.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "test_gpu.h"

static uint64_t rs = 777;
static double urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) * 0x1.0p-53; }
static double nrand(void) { double a = urand() + 1e-300, b = urand(); return sqrt(-2 * log(a)) * cos(6.283185307179586 * b); }
static double rf(double x) { return (double)(float)x; }   /* draws rounded to float, kept in double: both sides see the same values */

enum { HD = AT_HD, PRE = 5 };
typedef struct { at_dims d; at_bp bp; at_geom g; const double *mix; } blk;

static void ref_ln(const double *x, const double *g, const double *b, double *y, long T, int C) {
    for (long t = 0; t < T; t++) {
        double m = 0, q = 0; for (int c = 0; c < C; c++) m += x[t * C + c]; m /= C;
        for (int c = 0; c < C; c++) { double d = x[t * C + c] - m; q += d * d; }
        double r = 1 / sqrt(q / C + 1e-5);
        for (int c = 0; c < C; c++) y[t * C + c] = (x[t * C + c] - m) * r * g[c] + b[c];
    }
}
static void ref_lin(const double *x, const double *W, const double *b, double *y, long T, int K, int N, int acc) {
    for (long t = 0; t < T; t++) for (int n = 0; n < N; n++) {
        double a = b[n]; for (int k = 0; k < K; k++) a += x[t * K + k] * W[(long)n * K + k];
        y[t * N + n] = acc ? y[t * N + n] + a : a;
    }
}
/* dinovol mixed RoPE: pair p of head h rotates dims p and p + 24 by 2 pi (c . mix[h][p]), c = 2 (i + 0.5) / g - 1 per axis; prefix rows not */
static void ref_rope(double *qkv, long T, int S, int g, int C, const double *mix) {
    const int H = C / HD;
    for (long t = 0; t < T; t++) {
        const int ts = (int)(t % S) - PRE; if (ts < 0) continue;
        const double c[3] = {2 * ((ts / (g * g) + 0.5) / g) - 1, 2 * (((ts / g) % g + 0.5) / g) - 1, 2 * ((ts % g + 0.5) / g) - 1};
        for (int h = 0; h < H; h++) for (int p = 0; p < 24; p++) {
            const double *m = mix + ((size_t)h * 24 + p) * 3, ang = 2 * M_PI * (c[0] * m[0] + c[1] * m[1] + c[2] * m[2]), sn = sin(ang), cs = cos(ang);
            for (int part = 0; part < 2; part++) { double *v = qkv + t * 3 * C + part * C + h * HD; const double a = v[p], b = v[p + 24]; v[p] = a * cs - b * sn; v[p + 24] = b * cs + a * sn; }
        }
    }
}
static void ref_attn(const double *qkv, double *o, long nseq, int S, int C) {
    const int H = C / HD; const double sc = 1 / sqrt((double)HD); double *s = malloc((size_t)S * 8);
    for (long q = 0; q < nseq; q++) for (int h = 0; h < H; h++) for (int i = 0; i < S; i++) {
        const double *qi = qkv + (q * S + i) * 3 * C + h * HD; double m = -1e300;
        for (int j = 0; j < S; j++) { const double *kj = qkv + (q * S + j) * 3 * C + C + h * HD; double a = 0; for (int d = 0; d < HD; d++) a += qi[d] * kj[d]; s[j] = a * sc; if (s[j] > m) m = s[j]; }
        double l = 0; for (int j = 0; j < S; j++) { s[j] = exp(s[j] - m); l += s[j]; }
        double *oi = o + (q * S + i) * C + h * HD; for (int d = 0; d < HD; d++) oi[d] = 0;
        for (int j = 0; j < S; j++) { const double *vj = qkv + (q * S + j) * 3 * C + 2 * C + h * HD; for (int d = 0; d < HD; d++) oi[d] += s[j] / l * vj[d]; }
    }
    free(s);
}
static void ref_block(const blk *B, const double *P, const double *x, double *y) {
    const int C = B->d.C, F = B->d.F, H = B->d.H; const long T = (long)B->g.nseq * B->g.S; const at_bp *bp = &B->bp;
    double *xn = malloc(T * C * 8), *qkv = malloc(T * 3 * C * 8), *o = malloc(T * C * 8), *x1 = malloc(T * C * 8), *h = malloc(T * 2 * F * 8), *gg = malloc(T * F * 8);
    ref_ln(x, P + bp->ln1g, P + bp->ln1b, xn, T, C);
    ref_lin(xn, P + bp->wqkv, P + bp->bqkv, qkv, T, C, 3 * C, 0);
    for (long t = 0; t < T; t++) for (int hh = 0; hh < H; hh++) for (int p = 0; p < 2; p++) {
        double *v = qkv + t * 3 * C + p * C + hh * HD; const double *gs = P + (p ? bp->kg : bp->qg) + hh * HD; double s = 0;
        for (int d = 0; d < HD; d++) s += v[d] * v[d];
        const double r = 1 / sqrt(s / HD + 1e-6); for (int d = 0; d < HD; d++) v[d] *= r * gs[d];
    }
    ref_rope(qkv, T, B->g.S, B->g.D, C, B->mix);
    ref_attn(qkv, o, B->g.nseq, B->g.S, C);
    memcpy(x1, x, T * C * 8); ref_lin(o, P + bp->wo, P + bp->bo, x1, T, C, C, 1);
    ref_ln(x1, P + bp->ln2g, P + bp->ln2b, xn, T, C);
    ref_lin(xn, P + bp->w1, P + bp->b1, h, T, C, 2 * F, 0);
    for (long t = 0; t < T; t++) for (int f = 0; f < F; f++) { const double a = h[t * 2 * F + f], b = h[t * 2 * F + F + f]; gg[t * F + f] = a / (1 + exp(-a)) * b; }
    memcpy(y, x1, T * C * 8); ref_lin(gg, P + bp->w2, P + bp->b2, y, T, F, C, 1);
    free(xn); free(qkv); free(o); free(x1); free(h); free(gg);
}
static double ref_loss(const blk *B, const double *P, const double *x, const double *R) {
    const long n = (long)B->g.nseq * B->g.S * B->d.C; double *y = malloc(n * 8); ref_block(B, P, x, y);
    double L = 0; for (long i = 0; i < n; i++) L += y[i] * R[i];
    free(y); return L;
}
static float *dev(const double *h, size_t n) { float *f = malloc(n * 4); for (size_t i = 0; i < n; i++) f[i] = (float)h[i]; float *d = nn_malloc(n * 4); nn_h2d(d, f, n * 4); free(f); return d; }
static double *host(const float *d, size_t n) { float *f = malloc(n * 4); nn_d2h(f, d, n * 4); double *h = malloc(n * 8); for (size_t i = 0; i < n; i++) h[i] = f[i]; free(f); return h; }
static int report(const char *name, const double *a, const double *b, int n, double tmax) {
    double rms = 0, mx = 0; for (int i = 0; i < n; i++) { rms += b[i] * b[i]; const double e = fabs(a[i] - b[i]); if (e > mx) mx = e; }
    rms = sqrt(rms / n); const double rel = mx / (rms > 1e-30 ? rms : 1e-30); const int bad = !(rel < tmax);
    printf("  %-10s rel %.2e (rms %.3e, %d pts)%s\n", name, rel, rms, n, bad ? "  FAIL" : "");
    return bad;
}

/* rope 3 vs dv_rope (fp16, the inference kernel) and the double reference */
static int test_rope(int g, int H) {
    const int C = H * HD, N = PRE + g * g * g; const size_t n = (size_t)N * 3 * C;
    printf("rope 3: grid %d^3 + %d prefix, %d heads\n", g, PRE, H);
    double *x = malloc(n * 8), *mix = malloc((size_t)H * 72 * 8), *ref = malloc(n * 8);
    for (size_t i = 0; i < n; i++) x[i] = rf(nrand());
    for (int i = 0; i < H * 72; i++) mix[i] = rf(3 * nrand());   /* several turns across the grid */
    memcpy(ref, x, n * 8); ref_rope(ref, N, N, g, C, mix);
    float *xd = dev(x, n), *md = dev(mix, (size_t)H * 72);
    at_geom G = {.nseq = 1, .S = N, .D = g, .Hh = g, .W = g, .rmix = md};
    at_rope(xd, &G, PRE, C, 1.f, 0); nn_sync();
    double *a = host(xd, n); int bad = report("at_rope", a, ref, (int)n, 2e-3);
    at_rope(xd, &G, PRE, C, 1.f, 1); nn_sync();   /* the inverse (the backward's transpose) restores the input */
    double *b = host(xd, n); bad += report("inverse", b, x, (int)n, 2e-3);
    /* dv_rope on the fp16 copy */
    uint16_t *hh = malloc(n * 2);
    for (size_t i = 0; i < n; i++) { const float f = (float)x[i]; _Float16 v = (_Float16)f; memcpy(hh + i, &v, 2); }
    void *hd = xmalloc_dev(n * 2); xh2d(hd, hh, n * 2);
    dv_rope(hd, md, N, PRE, g, H); xnet_sync();
    xd2h(hh, hd, n * 2);
    double *c = malloc(n * 8); for (size_t i = 0; i < n; i++) { _Float16 v; memcpy(&v, hh + i, 2); c[i] = (double)v; }
    bad += report("dv_rope", c, ref, (int)n, 5e-3);
    xfree_dev(hd); nn_free(xd); nn_free(md); free(x); free(mix); free(ref); free(a); free(b); free(c); free(hh);
    return bad;
}

static int test_block(int g, int H, int F, int nsample) {
    const int C = H * HD, S = PRE + g * g * g; blk B = {0};
    B.d = (at_dims){.C = C, .H = H, .F = F, .rope = 3, .nreg = PRE}; B.g = (at_geom){.nseq = 1, .S = S, .D = g, .Hh = g, .W = g};
    const size_t np = at_block_layout(&B.d, &B.bp, 0), nx = (size_t)S * C; const at_bp *bp = &B.bp;
    printf("block rope 3: %d tokens (%d^3 + %d prefix), %d heads, F %d, %zu parameters\n", S, g, PRE, H, F, np);
    double *P = malloc(np * 8), *x = malloc(nx * 8), *R = malloc(nx * 8), *mix = malloc((size_t)H * 72 * 8);
    for (size_t i = 0; i < np; i++) P[i] = rf(0.15 * nrand());
    for (int c = 0; c < C; c++) { P[bp->ln1g + c] = rf(1 + 0.2 * nrand()); P[bp->ln2g + c] = rf(1 + 0.2 * nrand()); P[bp->qg + c] = rf(1 + 0.3 * nrand()); P[bp->kg + c] = rf(1 + 0.3 * nrand()); }
    for (size_t i = 0; i < nx; i++) { x[i] = rf(nrand()); R[i] = rf(nrand()); }
    for (int i = 0; i < H * 72; i++) mix[i] = rf(2 * nrand());
    B.mix = mix;
    float *Pd = dev(P, np), *xd = dev(x, nx), *Rd = dev(R, nx), *md = dev(mix, (size_t)H * 72), *yd = nn_malloc(nx * 4), *Gd = nn_malloc(np * 4);
    nn_zero(Gd, np * 4); B.g.rmix = md;
    void *wm = nn_malloc(at_ws_bytes(&B.d, S)); at_ws w = {0}; at_ws_carve(&w, &B.d, S, wm);
    int bad = 0;
    if (at_block_fwd(&B.d, Pd, bp, xd, yd, &B.g, &w)) { printf("  forward failed  FAIL\n"); return 1; }
    nn_sync();
    double *y = host(yd, nx), *yr = malloc(nx * 8); ref_block(&B, P, x, yr);
    bad += report("forward", y, yr, (int)nx, 2e-3);
    nn_d2d(yd, Rd, nx * 4);   /* dL/dy = R, in place -> dL/dx */
    if (at_block_bwd(&B.d, Pd, Gd, bp, xd, yd, &B.g, &w)) { printf("  backward failed  FAIL\n"); return 1; }
    nn_sync();
    double *gx = host(yd, nx), *gp = host(Gd, np);
    /* central differences on sampled coordinates of x and of each tensor */
    struct { const char *nm; size_t off, n; } tens[] = {{"x", 0, nx}, {"ln1g", bp->ln1g, C}, {"ln1b", bp->ln1b, C}, {"wqkv", bp->wqkv, (size_t)3 * C * C}, {"bqkv", bp->bqkv, (size_t)3 * C},
        {"qg", bp->qg, C}, {"kg", bp->kg, C}, {"wo", bp->wo, (size_t)C * C}, {"bo", bp->bo, C}, {"ln2g", bp->ln2g, C}, {"ln2b", bp->ln2b, C},
        {"w1", bp->w1, (size_t)2 * F * C}, {"b1", bp->b1, (size_t)2 * F}, {"w2", bp->w2, (size_t)C * F}, {"b2", bp->b2, C}};
    for (size_t k = 0; k < sizeof tens / sizeof *tens; k++) {
        const int m = (int)(tens[k].n < (size_t)nsample ? tens[k].n : (size_t)nsample); double *a = malloc(m * 8), *r = malloc(m * 8);
        for (int i = 0; i < m; i++) {
            const size_t j = tens[k].n <= (size_t)nsample ? (size_t)i : (size_t)(urand() * tens[k].n);
            double *v = k ? P + tens[k].off + j : x + j, v0 = *v, e = 1e-4 * (fabs(v0) > 1 ? fabs(v0) : 1);
            *v = v0 + e; const double lp = ref_loss(&B, P, x, R); *v = v0 - e; const double lm = ref_loss(&B, P, x, R); *v = v0;
            r[i] = (lp - lm) / (2 * e); a[i] = k ? gp[tens[k].off + j] : gx[j];
        }
        bad += report(tens[k].nm, a, r, m, 2e-3); free(a); free(r);
    }
    nn_free(Pd); nn_free(xd); nn_free(Rd); nn_free(md); nn_free(yd); nn_free(Gd); nn_free(wm);
    free(P); free(x); free(R); free(mix); free(y); free(yr); free(gx); free(gp);
    return bad;
}

/* the frozen final LayerNorm: dx of L = sum(LN(x) R) */
static int test_final_ln(long T, int C) {
    printf("final LayerNorm backward: %ld rows x %d\n", T, C);
    double *x = malloc(T * C * 8), *R = malloc(T * C * 8), *gw = malloc(C * 8), *gb = malloc(C * 8), *y = malloc(T * C * 8);
    for (long i = 0; i < T * C; i++) { x[i] = rf(2 * nrand() + 0.5); R[i] = rf(nrand()); }
    for (int c = 0; c < C; c++) { gw[c] = rf(1 + 0.3 * nrand()); gb[c] = rf(0.2 * nrand()); }
    float *xd = dev(x, T * C), *Rd = dev(R, T * C), *wd = dev(gw, C), *bd = dev(gb, C), *yd = nn_malloc(T * C * 4), *m = nn_malloc(T * 4), *r = nn_malloc(T * 4), *dx = nn_malloc(T * C * 4), *sc = nn_malloc(2 * C * 4);
    at_ln_fwd(xd, wd, bd, yd, m, r, T, C); nn_zero(sc, 2 * C * 4);
    at_ln_bwd(xd, wd, m, r, Rd, dx, sc, sc + C, T, C, 0); nn_sync();
    double *a = host(dx, T * C), *ref = malloc(T * C * 8);
    for (long i = 0; i < T * C; i++) {
        const long t = i / C; double v0 = x[i], e = 1e-4 * (fabs(v0) > 1 ? fabs(v0) : 1), L[2];
        for (int s = 0; s < 2; s++) { x[i] = v0 + (s ? -e : e); ref_ln(x + t * C, gw, gb, y, 1, C); double l = 0; for (int c = 0; c < C; c++) l += y[c] * R[t * C + c]; L[s] = l; }
        x[i] = v0; ref[i] = (L[0] - L[1]) / (2 * e);
    }
    const int bad = report("dx", a, ref, (int)(T * C), 2e-3);
    nn_free(xd); nn_free(Rd); nn_free(wd); nn_free(bd); nn_free(yd); nn_free(m); nn_free(r); nn_free(dx); nn_free(sc);
    free(x); free(R); free(gw); free(gb); free(y); free(a); free(ref);
    return bad;
}

int main(void) {
    if (nn_init(0) || xnet_init(0)) return test_no_gpu("test_dinovol_bwd", "nn_init / xnet_init(0) failed");
    at_set_core(0);
    int bad = 0;
    bad += test_rope(4, 2);
    bad += test_rope(6, 10);   /* the g256 width: 10 heads */
    bad += test_block(3, 2, 64, 24);
    bad += test_block(4, 1, 32, 12);
    bad += test_final_ln(37, 480);
    printf(bad ? "test_dinovol_bwd: %d FAILED\n" : "test_dinovol_bwd: all passed\n", bad);
    return bad ? 1 : 0;
}
