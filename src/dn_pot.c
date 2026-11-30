/* train --distill-far: see src/dn_pot.h. Host code: ~2-4k pairs x (D x H) per step. */
#include "dn_pot.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t po_rng(uint64_t *s) { *s = *s * 6364136223846793005ull + 1442695040888963407ull; return *s >> 11; }
static double po_u(uint64_t *s) { return (double)po_rng(s) / 9007199254740992.0; }
int pot_init(dn_pot *k, int D, int H, uint64_t seed) {
    memset(k, 0, sizeof *k); if (D > POT_MAXD || H > POT_MAXH) return -1;
    k->D = D; k->H = H; k->np = (size_t)H * D + H + H + 1;
    k->p = calloc(k->np, 4); k->g = calloc(k->np, 4); k->m = calloc(k->np, 4); k->v = calloc(k->np, 4);
    if (!k->p || !k->g || !k->m || !k->v) return -1;
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 13; float *W1 = k->p, *W2 = W1 + (size_t)H * D + H;
    const float a1 = sqrtf(6.f / D), a2 = sqrtf(6.f / H);
    for (size_t i = 0; i < (size_t)H * D; i++) W1[i] = (float)(a1 * (2 * po_u(&s) - 1));
    for (size_t i = 0; i < (size_t)H; i++) W2[i] = (float)(0.5 * a2 * (2 * po_u(&s) - 1));
    return 0;
}
void pot_free(dn_pot *k) { free(k->p); free(k->g); free(k->m); free(k->v); memset(k, 0, sizeof *k); }
int pot_pairs(const int *ak, const int *xyz, int n, float dmin, float dmax, int npairs, uint64_t *rs, int *pi, int *pj) {
    int m = 0; if (n < 2) return 0;
    for (int t = 0; t < npairs * 6 && m < npairs; t++) {
        const int i = (int)(po_rng(rs) % (uint64_t)n); const double r = dmin + (dmax - dmin) * po_u(rs); int best = -1; double bd = 1e30;
        for (int c = 0; c < 24; c++) {
            const int j = (int)(po_rng(rs) % (uint64_t)n); if (j == i || ak[j] == ak[i]) continue;
            const double dz = xyz[3 * j] - xyz[3 * i], dy = xyz[3 * j + 1] - xyz[3 * i + 1], dx = xyz[3 * j + 2] - xyz[3 * i + 2], d = sqrt(dz * dz + dy * dy + dx * dx);
            if (d < dmin || d > dmax) continue;
            if (fabs(d - r) < bd) { bd = fabs(d - r); best = j; }
        }
        if (best >= 0) { pi[m] = i; pj[m] = best; m++; }
    }
    return m;
}
static double po_fwd(const dn_pot *k, const float *e, float *h) {   /* u(e), hidden h [H] */
    const int D = k->D, H = k->H; const float *W1 = k->p, *b1 = W1 + (size_t)H * D, *W2 = b1 + H, *b2 = W2 + H; double u = *b2;
    for (int a = 0; a < H; a++) { float t = b1[a]; const float *r = W1 + (size_t)a * D; for (int c = 0; c < D; c++) t += r[c] * e[c]; h[a] = t > 0 ? t : 0; u += (double)W2[a] * h[a]; }
    return u;
}
double pot_loss_grad(dn_pot *k, const float *e, const int *ak, const int *xyz, float dmin, float dmax, const int *pi, const int *pj, int m, float w, float S, float delta, float *ge, double *acc) {
    const int D = k->D, H = k->H; const float *W1 = k->p, *b1 = W1 + (size_t)H * D, *W2 = b1 + H;
    float *gW1 = k->g, *gb1 = gW1 + (size_t)H * D, *gW2 = gb1 + H, *gb2 = gW2 + H;
    memset(k->g, 0, k->np * 4); if (acc) memset(acc, 0, (4 + 2 * POT_NB) * sizeof *acc);
    float hi[POT_MAXH], hj[POT_MAXH]; double L = 0;
    if (m <= 0) return 0;
    const float s = w / (float)m;
    for (int q = 0; q < m; q++) {
        const double ui = po_fwd(k, e + (size_t)pi[q] * D, hi), uj = po_fwd(k, e + (size_t)pj[q] * D, hj);
        const double dk = (double)(ak[pj[q]] - ak[pi[q]]) / 18.0 / S, r = uj - ui - dk, ar = fabs(r);
        L += ar <= delta ? 0.5 * r * r : delta * (ar - 0.5 * delta);
        const double g = (ar <= delta ? r : (r > 0 ? delta : -delta)) * s;   /* d (w huber) / d r */
        if (acc) {
            const double dz = xyz[3 * pj[q]] - xyz[3 * pi[q]], dy = xyz[3 * pj[q] + 1] - xyz[3 * pi[q] + 1], dx = xyz[3 * pj[q] + 2] - xyz[3 * pi[q] + 2], d = sqrt(dz * dz + dy * dy + dx * dx);
            int b = (int)(POT_NB * (d - dmin) / (dmax - dmin)); if (b < 0) b = 0; if (b >= POT_NB) b = POT_NB - 1; const int ok = ar * S < 0.5;
            acc[0] += 1; acc[1] += ok; acc[2 + 2 * b] += 1; acc[3 + 2 * b] += ok; acc[8] += fabs(dk) * S; acc[9] += ar * S;
        }
        /* u_j: +g, u_i: -g through the MLP */
        for (int side = 0; side < 2; side++) {
            const float gu = (float)(side ? g : -g); const float *ee = e + (size_t)(side ? pj[q] : pi[q]) * D, *h = side ? hj : hi; float *ga = ge + (size_t)(side ? pj[q] : pi[q]) * D;
            *gb2 += gu;
            for (int a = 0; a < H; a++) { gW2[a] += gu * h[a];
                if (h[a] > 0) { const float gh = gu * W2[a]; gb1[a] += gh; float *gr = gW1 + (size_t)a * D; const float *r = W1 + (size_t)a * D;
                    for (int c = 0; c < D; c++) { gr[c] += gh * ee[c]; ga[c] += gh * r[c]; } } }
        }
    }
    return w * L / m;
}
void pot_adam(dn_pot *k, float lr) {
    const float b1 = 0.9f, b2 = 0.999f; k->t++;
    const float c1 = 1.f - powf(b1, (float)k->t), c2 = 1.f - powf(b2, (float)k->t);
    for (size_t i = 0; i < k->np; i++) { k->m[i] = b1 * k->m[i] + (1 - b1) * k->g[i]; k->v[i] = b2 * k->v[i] + (1 - b2) * k->g[i] * k->g[i];
        k->p[i] -= lr * (k->m[i] / c1) / (sqrtf(k->v[i] / c2) + 1e-8f); }
}
