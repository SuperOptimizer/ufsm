/* train --distill-far: see src/dn_far.h. Host code: ~2-4k pairs x (2 D x H + 2 H) per step, like dn_dk.c. */
#include "dn_far.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint64_t fr_rng(uint64_t *s) { *s = *s * 6364136223846793005ull + 1442695040888963407ull; return *s >> 11; }
static double fr_u(uint64_t *s) { return (double)fr_rng(s) / 9007199254740992.0; }
int far_init(dn_far *k, int D, int H, uint64_t seed) {
    memset(k, 0, sizeof *k); if (D > FAR_MAXD || H > FAR_MAXH) return -1;
    k->D = D; k->H = H; k->np = (size_t)H * 2 * D + H + (size_t)2 * H + 2;
    k->p = calloc(k->np, 4); k->g = calloc(k->np, 4); k->m = calloc(k->np, 4); k->v = calloc(k->np, 4);
    if (!k->p || !k->g || !k->m || !k->v) return -1;
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 11; float *W1 = k->p, *W2 = W1 + (size_t)H * 2 * D + H;
    const float a1 = sqrtf(6.f / (2 * D)), a2 = sqrtf(6.f / H);
    for (size_t i = 0; i < (size_t)H * 2 * D; i++) W1[i] = (float)(a1 * (2 * fr_u(&s) - 1));
    for (size_t i = 0; i < (size_t)2 * H; i++) W2[i] = (float)(0.5 * a2 * (2 * fr_u(&s) - 1));
    return 0;
}
void far_free(dn_far *k) { free(k->p); free(k->g); free(k->m); free(k->v); memset(k, 0, sizeof *k); }
double far_angle(int ci, int cj) {   /* codes 1..251 = 1 + round(18 q) mod 252 (train's "wpts": the mesh codes): the winding difference q_j - q_i mod 14 turns as an angle */
    if (ci < 1 || cj < 1 || ci > 252 || cj > 252) return NAN;
    const int d = ((cj - ci) % 252 + 252) % 252;   /* 0..251 codes = 0..14 turns */
    return 2.0 * M_PI * d / 252.0;
}
int far_pairs(const int *code, const int *xyz, int n, float dmin, float dmax, int npairs, uint64_t *rs, int *pi, int *pj) {
    /* per pair a target distance r ~ U[dmin, dmax] and the closest (to r) of 24 random partners that is labelled, in the component, inside the range */
    int m = 0; if (n < 2) return 0;
    for (int t = 0; t < npairs * 6 && m < npairs; t++) {
        const int i = (int)(fr_rng(rs) % (uint64_t)n); if (code[i] < 1 || code[i] > 252) continue;
        const double r = dmin + (dmax - dmin) * fr_u(rs); int best = -1; double bd = 1e30;
        for (int c = 0; c < 24; c++) {
            const int j = (int)(fr_rng(rs) % (uint64_t)n); if (j == i || isnan(far_angle(code[i], code[j]))) continue;
            const double dz = xyz[3 * j] - xyz[3 * i], dy = xyz[3 * j + 1] - xyz[3 * i + 1], dx = xyz[3 * j + 2] - xyz[3 * i + 2], d = sqrt(dz * dz + dy * dy + dx * dx);
            if (d < dmin || d > dmax) continue;
            if (fabs(d - r) < bd) { bd = fabs(d - r); best = j; }
        }
        if (best >= 0) { pi[m] = i; pj[m] = best; m++; }
    }
    return m;
}
double far_loss_grad(dn_far *k, const float *e, const int *code, const int *xyz, float dmin, float dmax, const int *pi, const int *pj, int m, float w, float *ge, double *acc) {
    const int D = k->D, H = k->H; const float *W1 = k->p, *b1 = W1 + (size_t)H * 2 * D, *W2 = b1 + H, *b2 = W2 + (size_t)2 * H;
    float *gW1 = k->g, *gb1 = gW1 + (size_t)H * 2 * D, *gW2 = gb1 + H, *gb2 = gW2 + (size_t)2 * H;
    memset(k->g, 0, k->np * 4);
    if (acc) memset(acc, 0, (2 + 2 * FAR_NB) * sizeof *acc);
    float in[2 * FAR_MAXD], h[FAR_MAXH], gh[FAR_MAXH]; double L = 0;
    if (m <= 0) return 0;
    const float s = w / (float)m;
    for (int q = 0; q < m; q++) {
        const double th = far_angle(code[pi[q]], code[pj[q]]); if (isnan(th)) continue;
        memcpy(in, e + (size_t)pi[q] * D, (size_t)D * 4); memcpy(in + D, e + (size_t)pj[q] * D, (size_t)D * 4);
        for (int a = 0; a < H; a++) { float t = b1[a]; const float *r = W1 + (size_t)a * 2 * D; for (int c = 0; c < 2 * D; c++) t += r[c] * in[c]; h[a] = t > 0 ? t : 0; }
        float o[2]; for (int c = 0; c < 2; c++) { float t = b2[c]; const float *r = W2 + (size_t)c * H; for (int a = 0; a < H; a++) t += r[a] * h[a]; o[c] = t; }
        const double nr = sqrt((double)o[0] * o[0] + (double)o[1] * o[1]) + 1e-8, u0 = o[0] / nr, u1 = o[1] / nr, t0 = cos(th), t1 = sin(th), dot = u0 * t0 + u1 * t1;
        L += 1.0 - dot;
        /* d(1 - u.t)/do = -(t - (u.t) u) / |o| */
        float go[2] = {(float)(-(t0 - dot * u0) / nr * s), (float)(-(t1 - dot * u1) / nr * s)};
        if (acc) {
            const double dz = xyz[3 * pj[q]] - xyz[3 * pi[q]], dy = xyz[3 * pj[q] + 1] - xyz[3 * pi[q] + 1], dx = xyz[3 * pj[q] + 2] - xyz[3 * pi[q] + 2], d = sqrt(dz * dz + dy * dy + dx * dx);
            int b = (int)(FAR_NB * (d - dmin) / (dmax - dmin)); if (b < 0) b = 0; if (b >= FAR_NB) b = FAR_NB - 1;
            const int ok = dot > cos(M_PI / 14.0);   /* |error| < pi / 14 = half a turn of the 14-turn circle */
            acc[0] += 1; acc[1] += ok; acc[2 + 2 * b] += 1; acc[3 + 2 * b] += ok;
        }
        for (int a = 0; a < H; a++) gh[a] = 0;
        for (int c = 0; c < 2; c++) { gb2[c] += go[c]; float *gr = gW2 + (size_t)c * H; const float *r = W2 + (size_t)c * H; for (int a = 0; a < H; a++) { gr[a] += go[c] * h[a]; gh[a] += go[c] * r[a]; } }
        float *gi = ge + (size_t)pi[q] * D, *gj = ge + (size_t)pj[q] * D;
        for (int a = 0; a < H; a++) { if (h[a] <= 0) continue; const float ga = gh[a]; gb1[a] += ga; float *gr = gW1 + (size_t)a * 2 * D; const float *r = W1 + (size_t)a * 2 * D;
            for (int c = 0; c < 2 * D; c++) gr[c] += ga * in[c];
            for (int c = 0; c < D; c++) { gi[c] += ga * r[c]; gj[c] += ga * r[D + c]; } }
    }
    return w * L / m;
}
void far_adam(dn_far *k, float lr) {
    const float b1 = 0.9f, b2 = 0.999f; k->t++;
    const float c1 = 1.f - powf(b1, (float)k->t), c2 = 1.f - powf(b2, (float)k->t);
    for (size_t i = 0; i < k->np; i++) { k->m[i] = b1 * k->m[i] + (1 - b1) * k->g[i]; k->v[i] = b2 * k->v[i] + (1 - b2) * k->g[i] * k->g[i];
        k->p[i] -= lr * (k->m[i] / c1) / (sqrtf(k->v[i] / c2) + 1e-8f); }
}
