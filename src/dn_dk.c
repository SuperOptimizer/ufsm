/* dino-train --dk W (2026-11-29, base model v0): the relative-winding head. From the unit embeddings of two GT points anywhere in the
   window a small MLP predicts dk = their turn difference (GT codes: wrap = (code - 1) / 18 mod 14, dk the signed mod-14 difference in -7..6),
   as 10 classes (-4..4 and |dk| >= 5), cross-entropy. The embeddings carry no position, so dk is only solvable from the window's context
   (round 1: SupCon on nearby pairs let the trained net go local, ERF 0.012 / 0.016). Host code: ~4k pairs x (32 x 64 + 64 x 10) per step. */
#include "dn_dk.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t dk_rng(uint64_t *s) { *s = *s * 6364136223846793005ull + 1442695040888963407ull; return *s >> 11; }
static double dk_u(uint64_t *s) { return (double)dk_rng(s) / 9007199254740992.0; }

int dk_class(int ci, int cj) {   /* -1: no label (empty / conflict / air) */
    if (ci < 1 || ci > 254 || cj < 1 || cj > 254) return -1;
    const int wi = ((ci - 1) / 18) % 14, wj = ((cj - 1) / 18) % 14, d = ((wj - wi) % 14 + 14 + 7) % 14 - 7;
    return d >= -4 && d <= 4 ? d + 4 : DK_C - 1;
}
int dk_init(dn_dk *k, int D, int H, uint64_t seed) {
    memset(k, 0, sizeof *k); k->D = D; k->H = H; k->np = (size_t)H * 2 * D + H + (size_t)DK_C * H + DK_C;
    k->p = calloc(k->np, 4); k->g = calloc(k->np, 4); k->m = calloc(k->np, 4); k->v = calloc(k->np, 4);
    if (!k->p || !k->g || !k->m || !k->v) return -1;
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 7; float *W1 = k->p, *W2 = W1 + (size_t)H * 2 * D + H;
    const float a1 = sqrtf(6.f / (2 * D)), a2 = sqrtf(6.f / H);   /* (He-uniform-ish) */
    for (size_t i = 0; i < (size_t)H * 2 * D; i++) W1[i] = (float)(a1 * (2 * dk_u(&s) - 1));
    for (size_t i = 0; i < (size_t)DK_C * H; i++) W2[i] = (float)(0.5 * a2 * (2 * dk_u(&s) - 1));
    return 0;
}
void dk_free(dn_dk *k) { free(k->p); free(k->g); free(k->m); free(k->v); memset(k, 0, sizeof *k); }

int dk_pairs(const int *code, const int *xyz, int n, float dmax, int npairs, uint64_t *rs, int *pi, int *pj) {
    /* pairs with labels, distance <= dmax voxels, the distance roughly uniform on [0, dmax]: per pair a target r and the closest of 16
       random partners */
    int m = 0; if (n < 2) return 0;
    for (int t = 0; t < npairs * 4 && m < npairs; t++) {
        const int i = (int)(dk_rng(rs) % (uint64_t)n); if (code[i] < 1 || code[i] > 254) continue;
        const double r = dmax * dk_u(rs); int best = -1; double bd = 1e30;
        for (int c = 0; c < 16; c++) {
            const int j = (int)(dk_rng(rs) % (uint64_t)n); if (j == i || dk_class(code[i], code[j]) < 0) continue;
            const double dz = xyz[3 * j] - xyz[3 * i], dy = xyz[3 * j + 1] - xyz[3 * i + 1], dx = xyz[3 * j + 2] - xyz[3 * i + 2], d = sqrt(dz * dz + dy * dy + dx * dx);
            if (d > dmax) continue;
            if (fabs(d - r) < bd) { bd = fabs(d - r); best = j; }
        }
        if (best >= 0) { pi[m] = i; pj[m] = best; m++; }
    }
    return m;
}
double dk_loss_grad(dn_dk *k, const float *e, const int *code, const int *pi, const int *pj, int m, float w, float *ge, double *acc) {
    /* mean CE over the m pairs (times w); k->g = d (w loss) / d params (overwritten); ge [n][D] += d (w loss) / d e; *acc: argmax accuracy */
    const int D = k->D, H = k->H, C = DK_C; const float *W1 = k->p, *b1 = W1 + (size_t)H * 2 * D, *W2 = b1 + H, *b2 = W2 + (size_t)C * H;
    float *gW1 = k->g, *gb1 = gW1 + (size_t)H * 2 * D, *gW2 = gb1 + H, *gb2 = gW2 + (size_t)C * H;
    memset(k->g, 0, k->np * 4);
    float in[2 * DK_MAXD], h[DK_MAXH], o[DK_C], go[DK_C], gh[DK_MAXH]; double L = 0; long ok = 0;
    if (m <= 0) { if (acc) *acc = 0; return 0; }
    const float s = w / (float)m;
    for (int q = 0; q < m; q++) {
        memcpy(in, e + (size_t)pi[q] * D, (size_t)D * 4); memcpy(in + D, e + (size_t)pj[q] * D, (size_t)D * 4);
        for (int a = 0; a < H; a++) { float t = b1[a]; const float *r = W1 + (size_t)a * 2 * D; for (int c = 0; c < 2 * D; c++) t += r[c] * in[c]; h[a] = t > 0 ? t : 0; }
        float mx = -1e30f; for (int c = 0; c < C; c++) { float t = b2[c]; const float *r = W2 + (size_t)c * H; for (int a = 0; a < H; a++) t += r[a] * h[a]; o[c] = t; if (t > mx) mx = t; }
        double z = 0; for (int c = 0; c < C; c++) z += exp(o[c] - mx);
        const int y = dk_class(code[pi[q]], code[pj[q]]); int am = 0;
        for (int c = 0; c < C; c++) { if (o[c] > o[am]) am = c; go[c] = (float)(exp(o[c] - mx) / z) * s; }
        go[y] -= s; L += -(o[y] - mx - log(z)); ok += am == y;
        for (int a = 0; a < H; a++) gh[a] = 0;
        for (int c = 0; c < C; c++) { gb2[c] += go[c]; float *gr = gW2 + (size_t)c * H; const float *r = W2 + (size_t)c * H; for (int a = 0; a < H; a++) { gr[a] += go[c] * h[a]; gh[a] += go[c] * r[a]; } }
        float *gi = ge + (size_t)pi[q] * D, *gj = ge + (size_t)pj[q] * D;
        for (int a = 0; a < H; a++) { if (h[a] <= 0) continue; const float ga = gh[a]; gb1[a] += ga; float *gr = gW1 + (size_t)a * 2 * D; const float *r = W1 + (size_t)a * 2 * D;
            for (int c = 0; c < 2 * D; c++) gr[c] += ga * in[c];
            for (int c = 0; c < D; c++) { gi[c] += ga * r[c]; gj[c] += ga * r[D + c]; } }
    }
    if (acc) *acc = (double)ok / m;
    return w * L / m;
}
void dk_adam(dn_dk *k, float lr) {
    const float b1 = 0.9f, b2 = 0.999f; k->t++;
    const float c1 = 1.f - powf(b1, (float)k->t), c2 = 1.f - powf(b2, (float)k->t);
    for (size_t i = 0; i < k->np; i++) { k->m[i] = b1 * k->m[i] + (1 - b1) * k->g[i]; k->v[i] = b2 * k->v[i] + (1 - b2) * k->g[i] * k->g[i];
        k->p[i] -= lr * (k->m[i] / c1) / (sqrtf(k->v[i] / c2) + 1e-8f); }
}
