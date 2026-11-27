/* ufsm spiral-diffeo: the winding coordinate as an ideal spiral pulled back through a radial diffeomorphism (src/diffeo.h).
   Polar grid per field z row (the row's own umbilicus point): nodes (iz, j, k) at r = r0 + k dr, theta = t0 + j dt (periodic when the
   axis is inside the box). Per row U_k = A + rho0 dr sum exp(g_{k+1/2}) outward of the anchor kc (minus inward): U is strictly
   increasing along every ray, W = U - dir theta / 2 pi. Every loss is a mean over the box's nodes (data) or the lattice (energy). */
#include "diffeo.h"
#include "optcheck.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

dfo_cfg dfo_cfg_default(void) {
    return (dfo_cfg){.dir = 1, .dr = 1, .arc = 1, .Lr = 2, .Lt = 8, .Lz = 8, .steps = 300, .init_steps = 150, .nstage = 2,
                     .lr_g = 0.02f, .lr_a = 0.01f, .lr_rho = 0.002f, .w_phase = 1, .w_normal = 0.5f, .w_density = 0.05f, .w_init = 0,
                     .phase_robust = 0.2f, .dens_huber = 0.3f, .init_huber = 0.25f,
                     .reg_r = 0.3f, .reg_t = 3, .reg_z = 3, .reg_0 = 0.01f, .reg_a = 3, .init_reg = 0.01f, .conf_min = 0.05f, .threads = 0, .verbose = 1,
                     .init = nullptr, .init_s = 1, .init_off = {0, 0, 0}};
}

typedef struct {
    int nz, nt, nr, periodic, kc; double hz, r0, dr, t0, dt, tc; float *cy, *cx;   /* geometry; plane iz at native z hz (iz + 1/2) */
    size_t n; uint8_t *in; float *wg, *pa, *pb, *rho, *Ui; int8_t *T;               /* per node: inside the box, material, phase vector,
                                                                                         radial density, init U (NaN: none), T local x127 */
    double wsum, isum;
    int lz, lt, lr, nparam; double Lzn, dtl, Lrn;                                    /* lattice: z (native), theta (rad), r (native) */
    double *U, *dU, *Gz, *E;
    int dir, nth; const dfo_cfg *c;
    double *tg; double *tl;                                                           /* per thread: gradient (nparam), loss parts (8) */
} dgrid;

static inline size_t NI(const dgrid *G, int iz, int j, int k) { return ((size_t)iz * G->nt + j) * G->nr + k; }
static inline int GI(const dgrid *G, int a, int b, int cc) { return (a * G->lt + b) * G->lr + cc; }
static inline int AI(const dgrid *G, int a, int b) { return G->lz * G->lt * G->lr + a * G->lt + b; }

/* the (z, theta) corners of a row: indices a0 a1, b0 b1 and weights */
typedef struct { int a[2], b[2]; double wa, wb; } rowc;
static rowc row_corners(const dgrid *G, int iz, int j) {
    rowc q; const double z = G->hz * (iz + 0.5), th = G->t0 + j * G->dt;
    double fa = z / G->Lzn; if (fa < 0) fa = 0; if (fa > G->lz - 1) fa = G->lz - 1;
    q.a[0] = (int)fa; if (q.a[0] > G->lz - 2) q.a[0] = G->lz > 1 ? G->lz - 2 : 0; q.a[1] = G->lz > 1 ? q.a[0] + 1 : 0; q.wa = G->lz > 1 ? fa - q.a[0] : 0;
    double fb = (th - G->t0) / G->dtl;
    if (G->periodic) { fb = fmod(fb, G->lt); if (fb < 0) fb += G->lt; q.b[0] = (int)fb % G->lt; q.b[1] = (q.b[0] + 1) % G->lt; q.wb = fb - floor(fb); }
    else { if (fb < 0) fb = 0; if (fb > G->lt - 1) fb = G->lt - 1; q.b[0] = (int)fb; if (q.b[0] > G->lt - 2) q.b[0] = G->lt > 1 ? G->lt - 2 : 0; q.b[1] = G->lt > 1 ? q.b[0] + 1 : 0; q.wb = G->lt > 1 ? fb - q.b[0] : 0; }
    return q;
}
static inline double rc_w(const rowc *q, int u) { return (u >> 1 ? q->wa : 1 - q->wa) * (u & 1 ? q->wb : 1 - q->wb); }
static inline void seg_r(const dgrid *G, int k, int *c0, double *ct) {   /* segment k (between nodes k, k + 1) on the r lattice */
    double f = (k + 0.5) * G->dr / G->Lrn; if (f > G->lr - 1) f = G->lr - 1;
    *c0 = (int)f; if (*c0 > G->lr - 2) *c0 = G->lr > 1 ? G->lr - 2 : 0; *ct = G->lr > 1 ? f - *c0 : 0;
}
/* the row's g per segment (nr - 1) and A */
static double row_g(const dgrid *G, const double *P, const rowc *q, double *g) {
    double A = 0;
    for (int u = 0; u < 4; u++) A += rc_w(q, u) * P[AI(G, q->a[u >> 1], q->b[u & 1])];
    for (int k = 0; k + 1 < G->nr; k++) {
        int c0; double ct; seg_r(G, k, &c0, &ct); double s = 0;
        for (int u = 0; u < 4; u++) { const int b = GI(G, q->a[u >> 1], q->b[u & 1], 0); s += rc_w(q, u) * ((1 - ct) * P[b + c0] + ct * P[b + (G->lr > 1 ? c0 + 1 : c0)]); }
        g[k] = s;
    }
    return A;
}
static void row_U(const dgrid *G, double A, double rho0, const double *g, double *U, double *E) {   /* E: exp(g) per segment (kept for the adjoint) */
    const int kc = G->kc; U[kc] = A;
    for (int k = 0; k + 1 < G->nr; k++) E[k] = exp(g[k]);
    for (int k = kc + 1; k < G->nr; k++) U[k] = U[k - 1] + rho0 * G->dr * E[k - 1];
    for (int k = kc - 1; k >= 0; k--) U[k] = U[k + 1] - rho0 * G->dr * E[k];
}

typedef struct { dgrid *G; const double *P; int mode; } evctx;
static void ev_fwd(void *v, int z0, int z1, int t) {
    (void)t; evctx *e = v; dgrid *G = e->G; double *g = malloc(G->nr * sizeof *g); const double rho0 = exp(e->P[G->nparam - 1]);
    for (int iz = z0; iz < z1; iz++) for (int j = 0; j < G->nt; j++) { const rowc q = row_corners(G, iz, j); const double A = row_g(G, e->P, &q, g); row_U(G, A, rho0, g, G->U + NI(G, iz, j, 0), G->E + NI(G, iz, j, 0)); }
    free(g);
}
static inline double huber(double x, double d, double *dx) { const double a = fabs(x); if (a <= d) { *dx = x; return 0.5 * x * x; } *dx = x > 0 ? d : -d; return d * (a - 0.5 * d); }

/* per node terms on planes [z0, z1): phase, normals, init tether (mode 0) or the init fit (mode 1); dU (in-plane parts) and Gz */
static void ev_nodes(void *v, int z0, int z1, int t) {
    evctx *e = v; dgrid *G = e->G; const dfo_cfg *c = G->c; double *tl = G->tl + 8 * t;
    const double S = 2 * M_PI * M_PI * c->phase_robust * c->phase_robust, iw = G->wsum > 0 ? 1 / G->wsum : 0, ii = G->isum > 0 ? 1 / G->isum : 0;
    for (int iz = z0; iz < z1; iz++) {
        memset(G->dU + NI(G, iz, 0, 0), 0, (size_t)G->nt * G->nr * sizeof(double)); memset(G->Gz + NI(G, iz, 0, 0), 0, (size_t)G->nt * G->nr * sizeof(double));
        for (int j = 0; j < G->nt; j++) {
            const double th = G->t0 + j * G->dt, wt = G->dir * th / (2 * M_PI);
            for (int k = 0; k < G->nr; k++) {
                const size_t i = NI(G, iz, j, k); if (!G->in[i]) continue;
                const double U = G->U[i];
                if (e->mode == 1) {   /* init fit: (U - Ui)^2 */
                    if (isnan(G->Ui[i])) continue;
                    const double d = U - G->Ui[i]; tl[4] += d * d * ii; G->dU[i] += 2 * d * ii; continue;
                }
                const double wg = G->wg[i]; if (!(wg > 0)) continue;
                const double Wv = U - wt, a = G->pa[i], b = G->pb[i], cf = hypot(a, b);
                if (c->w_phase > 0 && cf >= c->conf_min) {
                    const double ar = 2 * M_PI * Wv, ca = cos(ar), sa = sin(ar), res = 1 - (a * ca + b * sa) / cf, wv = c->w_phase * wg * cf * iw;
                    const double dres = 2 * M_PI * (a * sa - b * ca) / cf;
                    if (S > 0) { tl[1] += wv * S * log1p(res / S); G->dU[i] += wv / (1 + res / S) * dres; }
                    else { tl[1] += wv * res; G->dU[i] += wv * dres; }
                }
                if (c->w_init > 0 && !isnan(G->Ui[i])) {
                    double dx; tl[4] += c->w_init * wg * iw * huber(U - G->Ui[i], c->init_huber, &dx); G->dU[i] += c->w_init * wg * iw * dx;
                }
                if (c->w_normal > 0 && k > 0 && k + 1 < G->nr && (G->periodic || (j > 0 && j + 1 < G->nt))) {
                    const int8_t *T = G->T + 6 * i; const double Tzz = T[0] / 127., Trr = T[1] / 127., Ttt = T[2] / 127., Tzr = T[3] / 127., Tzt = T[4] / 127., Trt = T[5] / 127.;
                    const double tr = Tzz + Trr + Ttt; if (tr < 0.5) continue;
                    const int jp = j + 1 < G->nt ? j + 1 : 0, jm = j > 0 ? j - 1 : G->nt - 1, zok = iz > 0 && iz + 1 < G->nz;
                    const double r = G->r0 + k * G->dr;
                    const double gr = (G->U[i + 1] - G->U[i - 1]) / (2 * G->dr), gt = (G->U[NI(G, iz, jp, k)] - G->U[NI(G, iz, jm, k)]) / (2 * r * G->dt) - G->dir / (2 * M_PI * r);
                    const double gz = zok ? (G->U[NI(G, iz + 1, j, k)] - G->U[NI(G, iz - 1, j, k)]) / (2 * G->hz) : 0;
                    const double n2 = gz * gz + gr * gr + gt * gt; if (!(n2 > 1e-30)) continue;
                    const double Tg[3] = {(Tzz * gz + Tzr * gr + Tzt * gt) / tr, (Tzr * gz + Trr * gr + Trt * gt) / tr, (Tzt * gz + Trt * gr + Ttt * gt) / tr};
                    const double qv = Tg[0] * gz + Tg[1] * gr + Tg[2] * gt, wv = c->w_normal * wg * iw;
                    tl[2] += wv * (1 - qv / n2);
                    const double f = -wv * 2 / (n2 * n2), dz_ = f * (Tg[0] * n2 - qv * gz), dr_ = f * (Tg[1] * n2 - qv * gr), dt_ = f * (Tg[2] * n2 - qv * gt);
                    G->dU[i + 1] += dr_ / (2 * G->dr); G->dU[i - 1] -= dr_ / (2 * G->dr);
                    G->dU[NI(G, iz, jp, k)] += dt_ / (2 * r * G->dt); G->dU[NI(G, iz, jm, k)] -= dt_ / (2 * r * G->dt);
                    if (zok) G->Gz[i] = dz_ / (2 * G->hz);
                }
            }
        }
    }
}
static void ev_zadj(void *v, int z0, int z1, int t) {   /* dU of plane iz += the z differences' parts of planes iz -+ 1 */
    (void)t; evctx *e = v; dgrid *G = e->G; const size_t pl = (size_t)G->nt * G->nr;
    for (int iz = z0; iz < z1; iz++) {
        double *d = G->dU + iz * pl;
        if (iz > 0) { const double *gm = G->Gz + (iz - 1) * pl; for (size_t q = 0; q < pl; q++) d[q] += gm[q]; }
        if (iz + 1 < G->nz) { const double *gp = G->Gz + (iz + 1) * pl; for (size_t q = 0; q < pl; q++) d[q] -= gp[q]; }
    }
}
/* per row: density (direct on g), the integral's adjoint, scatter to the lattice (per-thread gradient) */
static void ev_rows(void *v, int z0, int z1, int t) {
    evctx *e = v; dgrid *G = e->G; const dfo_cfg *c = G->c; double *gr = G->tg + (size_t)G->nparam * t, *tl = G->tl + 8 * t;
    const double rho0 = exp(e->P[G->nparam - 1]), lr0 = e->P[G->nparam - 1], iw = G->wsum > 0 ? 1 / G->wsum : 0;
    double *dg = malloc(G->nr * sizeof *dg);
    for (int iz = z0; iz < z1; iz++) for (int j = 0; j < G->nt; j++) {
        const rowc q = row_corners(G, iz, j); const size_t i0 = NI(G, iz, j, 0); const double *dU = G->dU + i0, *U = G->U + i0, *E = G->E + i0; const int nr = G->nr, kc = G->kc;
        double dA = 0, dl = 0;
        for (int k = 0; k < nr; k++) { dA += dU[k]; dl += dU[k] * (U[k] - U[kc]); }
        double s = 0;   /* outward segments j >= kc: de_j = rho0 dr sum_{k > j} dU_k */
        for (int k = nr - 1; k > kc; k--) { s += dU[k]; dg[k - 1] = rho0 * G->dr * s * E[k - 1]; }
        s = 0;          /* inward segments j < kc: de_j = -rho0 dr sum_{k <= j} dU_k */
        for (int k = 0; k < kc; k++) { s += dU[k]; dg[k] = -rho0 * G->dr * s * E[k]; }
        dg[nr - 1] = 0;
        if (e->mode == 0 && c->w_density > 0) for (int k = 0; k + 1 < nr; k++) {
            const size_t i = i0 + k; if (!G->in[i] || !(G->wg[i] > 0) || !(G->rho[i] > 0)) continue;
            double dx; const double wv = c->w_density * G->wg[i] * iw; tl[3] += wv * huber(lr0 + log(E[k]) - log(G->rho[i]), c->dens_huber, &dx);
            dg[k] += wv * dx; dl += wv * dx;
        }
        for (int u = 0; u < 4; u++) gr[AI(G, q.a[u >> 1], q.b[u & 1])] += rc_w(&q, u) * dA;
        gr[G->nparam - 1] += dl;
        for (int k = 0; k + 1 < nr; k++) {
            if (dg[k] == 0) continue;
            int c0; double ct; seg_r(G, k, &c0, &ct);
            for (int u = 0; u < 4; u++) { const int b = GI(G, q.a[u >> 1], q.b[u & 1], 0); const double w = rc_w(&q, u) * dg[k]; gr[b + c0] += (1 - ct) * w; if (G->lr > 1) gr[b + c0 + 1] += ct * w; }
        }
    }
    free(dg);
}
/* the elastic energy (lattice means) and its gradient */
static double ev_reg(const dgrid *G, const dfo_cfg *c, const double *P, double *grad, double sc) {   /* sc: the energy scaled (the init fit) */
    const int lz = G->lz, lt = G->lt, lr = G->lr; const double ng = (double)lz * lt * lr / sc, na = (double)lz * lt / sc; double E = 0;
    for (int a = 0; a < lz; a++) for (int b = 0; b < lt; b++) for (int k = 0; k < lr; k++) {
        const int i = GI(G, a, b, k); const double v = P[i];
        E += c->reg_0 * v * v / ng; if (grad) grad[i] += 2 * c->reg_0 * v / ng;
        if (k + 1 < lr) { const int i2 = GI(G, a, b, k + 1); const double d = P[i2] - v; E += c->reg_r * d * d / ng; if (grad) { grad[i2] += 2 * c->reg_r * d / ng; grad[i] -= 2 * c->reg_r * d / ng; } }
        if (b + 1 < lt || (G->periodic && lt > 2)) { const int i2 = GI(G, a, (b + 1) % lt, k); const double d = P[i2] - v; E += c->reg_t * d * d / ng; if (grad) { grad[i2] += 2 * c->reg_t * d / ng; grad[i] -= 2 * c->reg_t * d / ng; } }
        if (a + 1 < lz) { const int i2 = GI(G, a + 1, b, k); const double d = P[i2] - v; E += c->reg_z * d * d / ng; if (grad) { grad[i2] += 2 * c->reg_z * d / ng; grad[i] -= 2 * c->reg_z * d / ng; } }
    }
    for (int a = 0; a < lz; a++) for (int b = 0; b < lt; b++) {   /* A: second differences along theta and z */
        if (G->periodic ? lt > 2 : b > 0 && b + 1 < lt) {
            const int im = AI(G, a, (b + lt - 1) % lt), i0 = AI(G, a, b), ip = AI(G, a, (b + 1) % lt); const double d = P[im] - 2 * P[i0] + P[ip];
            E += c->reg_a * d * d / na; if (grad) { grad[im] += 2 * c->reg_a * d / na; grad[i0] -= 4 * c->reg_a * d / na; grad[ip] += 2 * c->reg_a * d / na; }
        }
        if (a > 0 && a + 1 < lz) {
            const int im = AI(G, a - 1, b), i0 = AI(G, a, b), ip = AI(G, a + 1, b); const double d = P[im] - 2 * P[i0] + P[ip];
            E += c->reg_a * d * d / na; if (grad) { grad[im] += 2 * c->reg_a * d / na; grad[i0] -= 4 * c->reg_a * d / na; grad[ip] += 2 * c->reg_a * d / na; }
        }
    }
    return E;
}
/* total loss; grad (nparam) when non-null; parts: total, phase, normal, density, init, reg */
static double dfo_eval(dgrid *G, const double *P, double *grad, int mode, double parts[6]) {
    evctx e = {G, P, mode};
    fit_par(G->nz, ev_fwd, &e);
    memset(G->tl, 0, 8 * G->nth * sizeof(double)); memset(G->tg, 0, (size_t)G->nparam * G->nth * sizeof(double));
    fit_par(G->nz, ev_nodes, &e);
    fit_par(G->nz, ev_zadj, &e);
    fit_par(G->nz, ev_rows, &e);
    double p[6] = {0};
    for (int t = 0; t < G->nth; t++) for (int q = 1; q < 5; q++) p[q] += G->tl[8 * t + q];
    if (grad) { memset(grad, 0, G->nparam * sizeof(double)); for (int t = 0; t < G->nth; t++) { const double *s = G->tg + (size_t)G->nparam * t; for (int q = 0; q < G->nparam; q++) grad[q] += s[q]; } }
    p[5] = ev_reg(G, G->c, P, grad, mode == 1 ? G->c->init_reg : 1); p[0] = p[1] + p[2] + p[3] + p[4] + p[5];
    if (parts) memcpy(parts, p, sizeof p);
    return p[0];
}

/* ---- set-up ---- */
static double samp8(const uint8_t *a, int D, int H, int W, double z, double y, double x) {   /* trilinear, cell coordinates (centres at integers) */
    if (z < 0) z = 0; if (y < 0) y = 0; if (x < 0) x = 0; if (z > D - 1) z = D - 1; if (y > H - 1) y = H - 1; if (x > W - 1) x = W - 1;
    const int z0 = (int)z, y0 = (int)y, x0 = (int)x, z1 = z0 + 1 < D ? z0 + 1 : z0, y1 = y0 + 1 < H ? y0 + 1 : y0, x1 = x0 + 1 < W ? x0 + 1 : x0;
    const double tz = z - z0, ty = y - y0, tx = x - x0;
#define AT(c, b, e) (double)a[((size_t)(c) * H + (b)) * W + (e)]
    return (1 - tz) * ((1 - ty) * ((1 - tx) * AT(z0, y0, x0) + tx * AT(z0, y0, x1)) + ty * ((1 - tx) * AT(z0, y1, x0) + tx * AT(z0, y1, x1)))
         + tz * ((1 - ty) * ((1 - tx) * AT(z1, y0, x0) + tx * AT(z1, y0, x1)) + ty * ((1 - tx) * AT(z1, y1, x0) + tx * AT(z1, y1, x1)));
#undef AT
}
static double alerp(const float *v, int n, double z) { if (z <= 0) return v[0]; if (z >= n - 1) return v[n - 1]; const int i = (int)z; return v[i] + (z - i) * (v[i + 1] - v[i]); }
static inline double unwrap_th(double th, double tc) { return tc + remainder(th - tc, 2 * M_PI); }

typedef struct { dgrid *G; const dfo_src *src; int nsrc; const dfo_cfg *c; } setctx;
static void set_nodes(void *v, int z0, int z1, int t) {
    (void)t; setctx *s = v; dgrid *G = s->G; const fit_fields *f0 = s->src[0].f; const double Yn = fit_box_H(f0) * f0->h, Xn = fit_box_W(f0) * f0->h;
    for (int iz = z0; iz < z1; iz++) {
        const double z = G->hz * (iz + 0.5), cy = G->cy[iz], cx = G->cx[iz];
        for (int j = 0; j < G->nt; j++) {
            const double th = G->t0 + j * G->dt, sn = sin(th), cs = cos(th);
            for (int k = 0; k < G->nr; k++) {
                const size_t i = NI(G, iz, j, k); const double r = G->r0 + k * G->dr, y = cy + r * sn, x = cx + r * cs;
                G->in[i] = 0; G->wg[i] = 0; G->pa[i] = G->pb[i] = 0; G->rho[i] = 0; G->Ui[i] = NAN; memset(G->T + 6 * i, 0, 6);
                if (y < 0 || x < 0 || y >= Yn || x >= Xn) continue;
                G->in[i] = 1;
                double wm = 0, pa = 0, pb = 0, T[6] = {0}, tw = 0, lr = 0, lw = 0, ws = 0;
                for (int q = 0; q < s->nsrc; q++) {
                    const fit_fields *f = s->src[q].f; const double sc = s->src[q].s, w = s->src[q].w;
                    const double pz = z * sc + s->src[q].off[0], py = y * sc + s->src[q].off[1], px = x * sc + s->src[q].off[2];
                    const int H = fit_box_H(f), W = fit_box_W(f);
                    if (pz < 0 || py < 0 || px < 0 || pz >= f->D * f->h || py >= H * f->h || px >= W * f->h) continue;
                    const double cz = pz / f->h - 0.5, cyy = py / f->h - 0.5 - f->oy, cxx = px / f->h - 0.5 - f->ox;   /* (crop: arrays hold rows y >= oy) */
                    if (cyy < -0.5 || cxx < -0.5 || cyy > f->H - 0.5 || cxx > f->W - 0.5) continue;
                    const double m = samp8(f->w, f->D, f->H, f->W, cz, cyy, cxx) / 255; ws += w; wm += w * m;
                    if (!(m > 0)) continue;
                    pa += w * (samp8(f->pc, f->D, f->H, f->W, cz, cyy, cxx) - 128) / 127; pb += w * (samp8(f->ps, f->D, f->H, f->W, cz, cyy, cxx) - 128) / 127;
                    double tc[6]; for (int u = 0; u < 6; u++) tc[u] = samp8(f->t[u], f->D, f->H, f->W, cz, cyy, cxx) / 255;
                    const double Tzz = tc[0], Tyy = tc[1], Txx = tc[2], Tzy = tc[3] - 0.5, Tzx = tc[4] - 0.5, Tyx = tc[5] - 0.5;
                    if (Tzz + Tyy + Txx < 0.5) continue;
                    /* local basis: e_r = (0, sin, cos), e_t = (0, cos, -sin) in (z, y, x) */
                    const double Trr = sn * sn * Tyy + cs * cs * Txx + 2 * sn * cs * Tyx, Ttt = cs * cs * Tyy + sn * sn * Txx - 2 * sn * cs * Tyx;
                    const double Trt = sn * cs * (Tyy - Txx) + (cs * cs - sn * sn) * Tyx, Tzr = sn * Tzy + cs * Tzx, Tzt = cs * Tzy - sn * Tzx;
                    T[0] += w * Tzz; T[1] += w * Trr; T[2] += w * Ttt; T[3] += w * Tzr; T[4] += w * Tzt; T[5] += w * Trt; tw += w;
                    const double sp = samp8(f->sp, f->D, f->H, f->W, cz, cyy, cxx);
                    if (sp >= 1) { const double rn = 8.0 / (f->h * sp) * sc, nr_ = sqrt(fmax(Trr, 0) / (Tzz + Tyy + Txx)); if (nr_ > 0.2) { lr += w * log(rn * nr_); lw += w; } }   /* turns per primary native voxel along r */
                }
                if (!(ws > 0)) continue;
                G->wg[i] = (float)(wm / ws); G->pa[i] = (float)(pa / ws); G->pb[i] = (float)(pb / ws);
                if (tw > 0) for (int u = 0; u < 6; u++) { const double vv = T[u] / tw * 127; G->T[6 * i + u] = (int8_t)lrint(vv > 127 ? 127 : vv < -127 ? -127 : vv); }
                if (lw > 0) G->rho[i] = (float)exp(lr / lw);
                if (s->c->init) {
                    const fit_model *m = s->c->init; const double mz = z * s->c->init_s + s->c->init_off[0], my = y * s->c->init_s + s->c->init_off[1], mx = x * s->c->init_s + s->c->init_off[2];
                    const int na = (int)(m->D * m->h) + 1; const double mcy = alerp(m->cy, na, mz), mcx = alerp(m->cx, na, mz);
                    G->Ui[i] = (float)(fit_W(m, mz, my, mx) + m->dir * atan2(my - mcy, mx - mcx) / (2 * M_PI));
                }
            }
        }
    }
}
static int cmp_d(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double median_d(double *v, size_t n) { if (!n) return NAN; qsort(v, n, sizeof *v, cmp_d); return v[n / 2]; }

static void lattice_dims(dgrid *G, const dfo_cfg *c, double fac) {   /* fac: tangential / z coarsening of this stage */
    const double h = G->hz; G->Lrn = c->Lr * h; G->Lzn = c->Lz * h * fac;
    const double rmid = G->r0 + 0.5 * (G->nr - 1) * G->dr; G->dtl = c->Lt * h * fac / rmid;
    G->lr = (int)ceil((G->nr - 1) * G->dr / G->Lrn) + 1; G->lz = (int)ceil(G->nz * h / G->Lzn) + 1;
    if (G->periodic) { G->lt = (int)ceil(2 * M_PI / G->dtl); if (G->lt < 3) G->lt = 3; G->dtl = 2 * M_PI / G->lt; }
    else G->lt = (int)ceil((G->nt - 1) * G->dt / G->dtl) + 1;
    G->nparam = G->lz * G->lt * G->lr + G->lz * G->lt + 1;
}
/* a lattice of one stage read at (z, theta, r) of another: g and A resampled (trilinear / bilinear in the old lattice) */
static void lattice_resample(const dgrid *Gold, const double *Pold, dgrid *G, double *P) {
    for (int a = 0; a < G->lz; a++) for (int b = 0; b < G->lt; b++) {
        const double z = a * G->Lzn, th = G->t0 + b * G->dtl;
        double fa = z / Gold->Lzn; if (fa > Gold->lz - 1) fa = Gold->lz - 1; int a0 = (int)fa; if (a0 > Gold->lz - 2) a0 = Gold->lz > 1 ? Gold->lz - 2 : 0; const double wa = Gold->lz > 1 ? fa - a0 : 0;
        double fb = (th - Gold->t0) / Gold->dtl; int b0, b1; double wb;
        if (Gold->periodic) { fb = fmod(fb, Gold->lt); if (fb < 0) fb += Gold->lt; b0 = (int)fb % Gold->lt; b1 = (b0 + 1) % Gold->lt; wb = fb - floor(fb); }
        else { if (fb < 0) fb = 0; if (fb > Gold->lt - 1) fb = Gold->lt - 1; b0 = (int)fb; if (b0 > Gold->lt - 2) b0 = Gold->lt > 1 ? Gold->lt - 2 : 0; b1 = Gold->lt > 1 ? b0 + 1 : 0; wb = Gold->lt > 1 ? fb - b0 : 0; }
        const int a1 = Gold->lz > 1 ? a0 + 1 : 0; const int ca[4] = {a0, a0, a1, a1}, cb[4] = {b0, b1, b0, b1}; const double cw[4] = {(1 - wa) * (1 - wb), (1 - wa) * wb, wa * (1 - wb), wa * wb};
        double A = 0; for (int u = 0; u < 4; u++) A += cw[u] * Pold[AI(Gold, ca[u], cb[u])];
        P[AI(G, a, b)] = A;
        for (int k = 0; k < G->lr; k++) {   /* (the r lattice is the same in every stage) */
            double s = 0; for (int u = 0; u < 4; u++) s += cw[u] * Pold[GI(Gold, ca[u], cb[u], k < Gold->lr ? k : Gold->lr - 1)];
            P[GI(G, a, b, k)] = s;
        }
    }
    P[G->nparam - 1] = Pold[Gold->nparam - 1];
}

static void adam(double *P, const double *g, double *m, double *v, int n, int t, const double *lr) {
    const double b1 = 0.9, b2 = 0.999, c1 = 1 - pow(b1, t), c2 = 1 - pow(b2, t);
    for (int i = 0; i < n; i++) { m[i] = b1 * m[i] + (1 - b1) * g[i]; v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i]; P[i] -= lr[i] * (m[i] / c1) / (sqrt(v[i] / c2) + 1e-12); }
}
static void run_adam(dgrid *G, double *P, int steps, int mode, const dfo_cfg *c, const char *tag) {
    const int n = G->nparam; double *g = calloc(n, sizeof *g), *m = calloc(n, sizeof *m), *v = calloc(n, sizeof *v), *lr = malloc(n * sizeof *lr), parts[6];
    const int ng = G->lz * G->lt * G->lr;
    for (int i = 0; i < n; i++) lr[i] = i < ng ? c->lr_g : i < n - 1 ? c->lr_a : c->lr_rho;
    for (int t = 1; t <= steps; t++) {
        dfo_eval(G, P, g, mode, parts);
        if (c->verbose && (t == 1 || t == steps || (c->verbose > 1 && t % 50 == 0)))
            fprintf(stderr, "spiral-diffeo: %s step %d/%d loss %.5f (phase %.5f normal %.5f density %.5f init %.5f reg %.5f) pitch %.2f\n", tag, t, steps, parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], exp(-P[n - 1]));
        adam(P, g, m, v, n, t, lr);
    }
    free(g); free(m); free(v); free(lr);
}

static dgrid *grid_new(const dfo_src *src, int nsrc, const dfo_cfg *c) {
    const fit_fields *f = src[0].f; const int D = f->D, H = fit_box_H(f), W = fit_box_W(f); const double h = f->h, Yn = H * h, Xn = W * h; const int na = (int)(D * h) + 1;
    dgrid *G = calloc(1, sizeof *G); G->c = c; G->dir = c->dir; G->nz = D; G->hz = h;
    G->cy = malloc(D * sizeof(float)); G->cx = malloc(D * sizeof(float));
    double rmin = INFINITY, rmax = 0; int inside = 0;
    for (int iz = 0; iz < D; iz++) {
        const double z = h * (iz + 0.5); G->cy[iz] = (float)alerp(f->cy, na, z); G->cx[iz] = (float)alerp(f->cx, na, z);
        const double cy = G->cy[iz], cx = G->cx[iz], dy = cy < 0 ? -cy : cy > Yn ? cy - Yn : 0, dx = cx < 0 ? -cx : cx > Xn ? cx - Xn : 0;
        rmin = fmin(rmin, hypot(dy, dx));
        for (int u = 0; u < 4; u++) rmax = fmax(rmax, hypot((u & 1 ? Yn : 0) - cy, (u & 2 ? Xn : 0) - cx));
        if (hypot(dy, dx) < 4 * h) inside = 1;
    }
    G->tc = atan2(Yn / 2 - G->cy[D / 2], Xn / 2 - G->cx[D / 2]);
    G->periodic = inside; if (inside) rmin = 2 * h;
    double t0 = INFINITY, t1 = -INFINITY;
    if (!inside) for (int iz = 0; iz < D; iz++) for (int u = 0; u < 4; u++) {   /* the corners' angles: the rectangle's angular span (axis outside) */
        const double th = unwrap_th(atan2((u & 1 ? Yn : 0) - G->cy[iz], (u & 2 ? Xn : 0) - G->cx[iz]), G->tc); t0 = fmin(t0, th); t1 = fmax(t1, th);
    }
    G->dr = c->dr * h; G->r0 = rmin - G->dr; if (G->r0 < h) G->r0 = h; G->nr = (int)ceil((rmax - G->r0) / G->dr) + 2;
    const double rmid = 0.5 * (G->r0 + rmax), dt = c->arc * h / rmid;
    if (inside) { G->nt = (int)ceil(2 * M_PI / dt); G->dt = 2 * M_PI / G->nt; G->t0 = G->tc - M_PI; }
    else { G->t0 = t0 - dt; G->nt = (int)ceil((t1 - t0) / dt) + 3; G->dt = dt; }
    G->kc = (int)lrint((hypot(Yn / 2 - G->cy[D / 2], Xn / 2 - G->cx[D / 2]) - G->r0) / G->dr); if (G->kc < 0) G->kc = 0; if (G->kc > G->nr - 1) G->kc = G->nr - 1;
    G->n = (size_t)G->nz * G->nt * G->nr;
    G->in = malloc(G->n); G->wg = malloc(G->n * 4); G->pa = malloc(G->n * 4); G->pb = malloc(G->n * 4); G->rho = malloc(G->n * 4); G->Ui = malloc(G->n * 4); G->T = malloc(G->n * 6);
    G->U = malloc(G->n * sizeof(double)); G->dU = malloc(G->n * sizeof(double)); G->Gz = malloc(G->n * sizeof(double)); G->E = malloc(G->n * sizeof(double));
    if (!G->in || !G->wg || !G->pa || !G->pb || !G->rho || !G->Ui || !G->T || !G->U || !G->dU || !G->Gz || !G->E) { fprintf(stderr, "spiral-diffeo: out of memory (%zu nodes)\n", G->n); return nullptr; }
    setctx s = {G, src, nsrc, c}; fit_par(G->nz, set_nodes, &s);
    for (size_t i = 0; i < G->n; i++) { G->wsum += G->in[i] ? G->wg[i] : 0; G->isum += G->in[i] && !isnan(G->Ui[i]); }
    G->nth = fit_par_threads(G->nz); if (G->nth < 1) G->nth = 1;
    return G;
}
static void grid_free(dgrid *G) {
    if (!G) return;
    free(G->cy); free(G->cx); free(G->in); free(G->wg); free(G->pa); free(G->pb); free(G->rho); free(G->Ui); free(G->T); free(G->U); free(G->dU); free(G->Gz); free(G->E); free(G->tg); free(G->tl); free(G);
}
static void grid_lattice(dgrid *G, const dfo_cfg *c, double fac) {
    lattice_dims(G, c, fac); free(G->tg); free(G->tl);
    G->tg = calloc((size_t)G->nparam * G->nth, sizeof(double)); G->tl = calloc(8 * G->nth, sizeof(double));
}

/* parameters from the init U (or the ideal spiral) */
static void init_params(dgrid *G, double *P, dfo_stats *st) {
    const int ng = G->lz * G->lt * G->lr; double *wsum = calloc(G->nparam, sizeof *wsum); memset(P, 0, G->nparam * sizeof *P);
    size_t nseg = 0, nbad = 0, cap = 1 << 20, nd = 0; double *dv = malloc(cap * sizeof *dv);
    if (G->isum > 0) {
        for (int iz = 0; iz < G->nz; iz++) for (int j = 0; j < G->nt; j++) for (int k = 0; k + 1 < G->nr; k++) {
            const size_t i = NI(G, iz, j, k); if (isnan(G->Ui[i]) || isnan(G->Ui[i + 1])) continue;
            const double d = (G->Ui[i + 1] - G->Ui[i]) / G->dr; nseg++; if (d <= 0) nbad++; else { if (nd == cap) dv = realloc(dv, (cap *= 2) * sizeof *dv); dv[nd++] = d; }
        }
        st->init_nonmono = nseg ? (double)nbad / nseg : 0;
        const double rho0 = median_d(dv, nd); P[G->nparam - 1] = log(rho0);
        for (int iz = 0; iz < G->nz; iz++) for (int j = 0; j < G->nt; j++) {
            const rowc q = row_corners(G, iz, j);
            for (int k = 0; k + 1 < G->nr; k++) {
                const size_t i = NI(G, iz, j, k); if (isnan(G->Ui[i]) || isnan(G->Ui[i + 1])) continue;
                const double gv = log(fmax((G->Ui[i + 1] - G->Ui[i]) / G->dr, 0.05 * rho0) / rho0); int c0; double ct; seg_r(G, k, &c0, &ct);
                for (int u = 0; u < 4; u++) { const int b = GI(G, q.a[u >> 1], q.b[u & 1], 0); const double w = rc_w(&q, u);
                    P[b + c0] += w * (1 - ct) * gv; wsum[b + c0] += w * (1 - ct); if (G->lr > 1) { P[b + c0 + 1] += w * ct * gv; wsum[b + c0 + 1] += w * ct; } }
            }
            int kk = -1; for (int d = 0; d < G->nr && kk < 0; d++) { if (G->kc + d < G->nr && !isnan(G->Ui[NI(G, iz, j, G->kc + d)])) kk = G->kc + d; else if (G->kc - d >= 0 && !isnan(G->Ui[NI(G, iz, j, G->kc - d)])) kk = G->kc - d; }
            if (kk < 0) continue;
            const double Av = G->Ui[NI(G, iz, j, kk)] - rho0 * (kk - G->kc) * G->dr;
            for (int u = 0; u < 4; u++) { const int ai = AI(G, q.a[u >> 1], q.b[u & 1]); P[ai] += rc_w(&q, u) * Av; wsum[ai] += rc_w(&q, u); }
        }
        double am = 0, aw = 0; for (int i = ng; i < G->nparam - 1; i++) if (wsum[i] > 0) { am += P[i]; aw += wsum[i]; }
        for (int i = 0; i < G->nparam - 1; i++) P[i] = wsum[i] > 0 ? P[i] / wsum[i] : i < ng ? 0 : am / (aw > 0 ? aw : 1);
    } else {   /* the ideal spiral: rho0 from the density, A from the phase's circular mean against it */
        for (size_t i = 0; i < G->n; i++) if (G->in[i] && G->rho[i] > 0) { if (nd == cap) dv = realloc(dv, (cap *= 2) * sizeof *dv); dv[nd++] = G->rho[i]; }
        double rho0 = median_d(dv, nd); if (!(rho0 > 0)) { rho0 = 1 / (8 * G->hz); fprintf(stderr, "spiral-diffeo: DEFAULTED: no density in the fields: pitch %.1f native voxels\n", 1 / rho0); }
        P[G->nparam - 1] = log(rho0);
        double sr = 0, si = 0;
        for (int iz = 0; iz < G->nz; iz++) for (int j = 0; j < G->nt; j++) for (int k = 0; k < G->nr; k++) {
            const size_t i = NI(G, iz, j, k); if (!G->in[i] || !(G->wg[i] > 0)) continue;
            const double Wb = rho0 * (k - G->kc) * G->dr - G->dir * (G->t0 + j * G->dt) / (2 * M_PI), ar = 2 * M_PI * Wb;
            sr += G->wg[i] * (G->pa[i] * cos(ar) + G->pb[i] * sin(ar)); si += G->wg[i] * (G->pb[i] * cos(ar) - G->pa[i] * sin(ar));
        }
        const double a0 = atan2(si, sr) / (2 * M_PI); for (int i = ng; i < G->nparam - 1; i++) P[i] = a0;
    }
    free(wsum); free(dv);
}

static fit_model *grid_model(const dgrid *G, const fit_fields *f, const double *P) {
    const double rho0 = exp(P[G->nparam - 1]), pitch = 1 / rho0; const int L = (int)f->h, H = fit_box_H(f), W = fit_box_W(f), na = (int)(f->D * f->h) + 1;
    fit_model *m = calloc(1, sizeof *m); m->dir = G->dir; m->dir_src = FIT_DIR_GIVEN; m->nk = 1; m->knot_dz = (int)(f->D * f->h); if (m->knot_dz < 1) m->knot_dz = 1;
    m->pitch = malloc(sizeof(float)); m->offset = malloc(sizeof(float)); m->pitch[0] = (float)pitch; m->offset[0] = 0;
    m->L = L; m->lz = (int)ceil(f->D * f->h / L) + 1; m->ly = (int)ceil(H * f->h / L) + 1; m->lx = (int)ceil(W * f->h / L) + 1;
    m->D = f->D; m->H = H; m->W = W; m->h = f->h; m->cy = malloc(na * sizeof(float)); m->cx = malloc(na * sizeof(float));
    memcpy(m->cy, f->cy, na * sizeof(float)); memcpy(m->cx, f->cx, na * sizeof(float));
    m->delta = malloc((size_t)m->lz * m->ly * m->lx * sizeof(float));
    for (int a = 0; a < m->lz; a++) {
        const double z = a * L; double fz = z / G->hz - 0.5; if (fz < 0) fz = 0; if (fz > G->nz - 1) fz = G->nz - 1;
        const int z0 = (int)fz, z1 = z0 + 1 < G->nz ? z0 + 1 : z0; const double tz = fz - z0, acy = alerp(f->cy, na, z), acx = alerp(f->cx, na, z);
        for (int b = 0; b < m->ly; b++) for (int e = 0; e < m->lx; e++) {
            const double y = b * L, x = e * L; double Uv = 0;
            for (int s = 0; s < 2; s++) {
                const int iz = s ? z1 : z0; const double w = s ? tz : 1 - tz; if (w == 0) continue;
                const double r = hypot(y - G->cy[iz], x - G->cx[iz]), th = unwrap_th(atan2(y - G->cy[iz], x - G->cx[iz]), G->tc);
                double fj = (th - G->t0) / G->dt, fk = (r - G->r0) / G->dr; int j0, j1;
                if (G->periodic) { fj = fmod(fj, G->nt); if (fj < 0) fj += G->nt; j0 = (int)fj % G->nt; j1 = (j0 + 1) % G->nt; }
                else { if (fj < 0) fj = 0; if (fj > G->nt - 1) fj = G->nt - 1; j0 = (int)fj; j1 = j0 + 1 < G->nt ? j0 + 1 : j0; }
                const double tj = fj - floor(fj);
                double ex = 0;   /* beyond the radial grid (never inside the box): linear extrapolation at rho0 */
                if (fk < 0) { ex = fk * G->dr * rho0; fk = 0; } else if (fk > G->nr - 1) { ex = (fk - (G->nr - 1)) * G->dr * rho0; fk = G->nr - 1; }
                int k0 = (int)fk; if (k0 > G->nr - 2) k0 = G->nr - 2; const double tk = fk - k0;
                const double u0 = (1 - tk) * G->U[NI(G, iz, j0, k0)] + tk * G->U[NI(G, iz, j0, k0 + 1)], u1 = (1 - tk) * G->U[NI(G, iz, j1, k0)] + tk * G->U[NI(G, iz, j1, k0 + 1)];
                Uv += w * ((1 - tj) * u0 + tj * u1 + ex);
            }
            m->delta[((size_t)a * m->ly + b) * m->lx + e] = (float)(Uv - hypot(y - acy, x - acx) / pitch);
        }
    }
    return m;
}

static void grid_stats(dgrid *G, const double *P, const double *U0, dfo_stats *st) {
    const double rho0 = exp(P[G->nparam - 1]); double *g = malloc(G->nr * sizeof *g), egmin = INFINITY, jmin = INFINITY;
    size_t cap = 1 << 20, np = 0, nd = 0; double *pv = malloc(cap * sizeof *pv), *dv = malloc(G->n * sizeof *dv);
    long long nc = 0, nd1 = 0, nin = 0;
    for (int iz = 0; iz < G->nz; iz++) for (int j = 0; j < G->nt; j++) {
        const rowc q = row_corners(G, iz, j); row_g(G, P, &q, g); const size_t i0 = NI(G, iz, j, 0); const double *U = G->U + i0, rc = G->r0 + G->kc * G->dr;
        for (int k = 0; k < G->nr; k++) {
            const size_t i = i0 + k; if (!G->in[i]) continue; nin++;
            const double eg = exp(g[k + 1 < G->nr ? k : k - 1]), R = rc + (U[k] - U[G->kc]) / rho0, r = G->r0 + k * G->dr;
            egmin = fmin(egmin, eg); jmin = fmin(jmin, eg * R / r);
            if (np == cap) pv = realloc(pv, (cap *= 2) * sizeof *pv); pv[np++] = 1 / (rho0 * eg);
            if (U0) dv[nd++] = U[k] - U0[i];
            const double a = G->pa[i], b = G->pb[i], cf = hypot(a, b);
            if (G->wg[i] > 0 && cf >= 0.5) { nc++; const double ph = atan2(b, a) / (2 * M_PI), Wv = U[k] - G->dir * (G->t0 + j * G->dt) / (2 * M_PI); nd1 += fabs(remainder(Wv - ph, 1.0)) > 0.25; }
        }
    }
    st->eg_min = egmin; st->jac_min = jmin; st->pitch_um_med = median_d(pv, np); st->disagree1 = nc ? (double)nd1 / nc : 0; st->inside = nin;
    if (U0 && nd) { double *cp = malloc(nd * sizeof *cp); memcpy(cp, dv, nd * sizeof *cp); const double med = median_d(cp, nd); free(cp); long long nr = 0; for (size_t q = 0; q < nd; q++) nr += fabs(dv[q] - med) > 0.5; st->recount = (double)nr / nd; }
    free(g); free(pv); free(dv);
}

fit_model *dfo_run(const dfo_src *src, int nsrc, const dfo_cfg *c, dfo_stats *st) {
    dfo_stats s0 = {0}; if (!st) st = &s0; memset(st, 0, sizeof *st);
    dgrid *G = grid_new(src, nsrc, c); if (!G) return nullptr;
    st->nz = G->nz; st->nt = G->nt; st->nr = G->nr; st->periodic = G->periodic; st->nodes = (long long)G->n;
    const int ns = c->nstage < 1 ? 1 : c->nstage;
    grid_lattice(G, c, ldexp(1, ns - 1));
    if (c->verbose) fprintf(stderr, "spiral-diffeo: polar grid %d x %d x %d (z theta r; %s), r %.0f..%.0f, lattice %d x %d x %d, %d parameters, %zu nodes (%.0f weight, %.0f init)\n",
                            G->nz, G->nt, G->nr, G->periodic ? "full circle" : "sector", G->r0, G->r0 + (G->nr - 1) * G->dr, G->lz, G->lt, G->lr, G->nparam, G->n, G->wsum, G->isum);
    double *P = malloc(G->nparam * sizeof *P); init_params(G, P, st);
    if (G->isum > 0 && c->init_steps > 0) run_adam(G, P, c->init_steps, 1, c, "init fit");
    double parts[6]; dfo_eval(G, P, nullptr, 0, parts);
    double *U0 = malloc(G->n * sizeof *U0); memcpy(U0, G->U, G->n * sizeof *U0);
    { dfo_stats t = {0}; grid_stats(G, P, nullptr, &t); st->disagree0 = t.disagree1; }
    for (int s = 0; s < ns; s++) {
        if (s > 0) {
            dgrid old = *G; double *Po = P; grid_lattice(G, c, ldexp(1, ns - 1 - s)); old.tg = nullptr; old.tl = nullptr;
            P = malloc(G->nparam * sizeof *P); lattice_resample(&old, Po, G, P); free(Po);
        }
        char tag[64]; snprintf(tag, sizeof tag, "stage %d/%d (lattice %dx%dx%d)", s + 1, ns, G->lz, G->lt, G->lr);
        run_adam(G, P, c->steps, 0, c, tag);
    }
    dfo_eval(G, P, nullptr, 0, st->loss);
    grid_stats(G, P, U0, st);
    fit_model *m = grid_model(G, src[0].f, P);
    free(U0); free(P); grid_free(G);
    return m;
}

/* ---- gradient check ---- */
int dfo_gradcheck(int verbose) {
    enum { D = 5, H = 20, W = 20 }; const int h = 2; const size_t n = (size_t)D * H * W; uint8_t *a[10]; for (int k = 0; k < 10; k++) a[k] = malloc(n);
    unsigned rs = 12345; for (int k = 0; k < 10; k++) for (size_t i = 0; i < n; i++) { rs = rs * 1103515245u + 12345u; a[k][i] = (uint8_t)(rs >> 16); }
    for (size_t i = 0; i < n; i++) {   /* valid normals: a random unit vector per cell */
        rs = rs * 1103515245u + 12345u; double nz = (rs >> 8 & 255) / 255. - 0.5; rs = rs * 1103515245u + 12345u; double ny = (rs >> 8 & 255) / 255. + 0.2; rs = rs * 1103515245u + 12345u; double nx = (rs >> 8 & 255) / 255. - 0.5;
        const double l = sqrt(nz * nz + ny * ny + nx * nx); nz /= l; ny /= l; nx /= l;
        a[2][i] = (uint8_t)lrint(255 * nz * nz); a[3][i] = (uint8_t)lrint(255 * ny * ny); a[4][i] = (uint8_t)lrint(255 * nx * nx);
        a[5][i] = (uint8_t)lrint(255 * (0.5 + nz * ny)); a[6][i] = (uint8_t)lrint(255 * (0.5 + nz * nx)); a[7][i] = (uint8_t)lrint(255 * (0.5 + ny * nx));
        a[8][i] = (uint8_t)(4 + a[8][i] % 16); a[9][i] = (uint8_t)(128 + a[9][i] / 2);
    }
    const int na = D * h + 1; float *cy = malloc(na * 4), *cx = malloc(na * 4); for (int z = 0; z < na; z++) { cy[z] = -60.f + 0.3f * z; cx[z] = 15.f; }
    fit_fields f = {.D = D, .H = H, .W = W, .h = h, .pc = a[0], .ps = a[1], .sp = a[8], .w = a[9], .cy = cy, .cx = cx}; for (int k = 0; k < 6; k++) f.t[k] = a[2 + k];
    dfo_cfg c = dfo_cfg_default(); c.Lr = 2; c.Lt = 3; c.Lz = 2; c.w_density = 0.3f; c.w_normal = 0.7f; c.w_init = 0.2f; c.verbose = 0;
    dfo_src s = {&f, 1, {0, 0, 0}, 1};
    dgrid *G = grid_new(&s, 1, &c); grid_lattice(G, &c, 1);
    for (size_t i = 0; i < G->n; i++) G->Ui[i] = G->in[i] ? (float)(0.05 * (G->r0 + (i % G->nr) * G->dr) + 0.1 * sin((double)i)) : NAN;
    G->isum = 0; for (size_t i = 0; i < G->n; i++) G->isum += G->in[i] && !isnan(G->Ui[i]);
    double *P = malloc(G->nparam * sizeof *P), *gr = malloc(G->nparam * sizeof *gr);
    for (int i = 0; i < G->nparam; i++) { rs = rs * 1103515245u + 12345u; P[i] = ((rs >> 8 & 1023) / 1023. - 0.5) * 0.4; }
    for (int i = G->lz * G->lt * G->lr; i < G->nparam - 1; i++) P[i] += 2.3;
    P[G->nparam - 1] = log(0.06);
    int bad = 0;
    for (int mode = 0; mode < 2; mode++) {
        dfo_eval(G, P, gr, mode, nullptr);
        for (int q = 0; q < 40; q++) {
            const int i = q == 39 ? G->nparam - 1 : q < 30 ? (q * 7919) % (G->lz * G->lt * G->lr) : G->lz * G->lt * G->lr + (q * 31) % (G->lz * G->lt);
            const double e = 1e-5, p0 = P[i]; P[i] = p0 + e; const double lp = dfo_eval(G, P, nullptr, mode, nullptr); P[i] = p0 - e; const double lm = dfo_eval(G, P, nullptr, mode, nullptr); P[i] = p0;
            const double fd = (lp - lm) / (2 * e), err = fabs(fd - gr[i]) / fmax(1e-6, fmax(fabs(fd), fabs(gr[i])));
            if (err > 1e-4 && fabs(fd - gr[i]) > 1e-9) { bad++; fprintf(stderr, "dfo_gradcheck: mode %d param %d analytic %.9g fd %.9g\n", mode, i, gr[i], fd); }
            else if (verbose) fprintf(stderr, "dfo_gradcheck: mode %d param %d analytic %.9g fd %.9g ok\n", mode, i, gr[i], fd);
        }
    }
    free(P); free(gr); grid_free(G); for (int k = 0; k < 10; k++) free(a[k]); free(cy); free(cx);
    return bad;
}

/* ---- the command ---- */
static const char *dopt(int argc, char **argv, const char *k, const char *d) { for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(k))) return argv[i + 1]; return d; }
int cmd_spiral_diffeo(int argc, char **argv) {
    if (argc < 3 || !dopt(argc, argv, "--out", nullptr)) {
        fprintf(stderr, "usage: ufsm spiral-diffeo FIELDS --out MODEL [--fields2 DIR --w2 W] [--init MODEL|none] [--dir D] [--steps N] [--init-steps N] [--stages S]\n"
                        "         [--lr L --lt T --lz Z (lattice, field cells)] [--w-phase --w-normal --w-density --w-init W] [--phase-robust S]\n"
                        "         [--reg-r --reg-t --reg-z --reg-0 --reg-a E] [--dr C --arc C (polar grid, cells)] [--threads N] [--stats FILE]\n"
                        "  the winding as an ideal spiral pulled back through a radial diffeomorphism of the box (src/diffeo.h); MODEL is a fit model (ufsm fit --model)\n");
        return 2;
    }
    if (!strcmp(argv[2], "--gradcheck")) { const int b = dfo_gradcheck(1); printf("spiral-diffeo gradcheck: %d off\n", b); return b != 0; }
    dfo_cfg c = dfo_cfg_default();
#define F(name, field) if (dopt(argc, argv, name, nullptr)) c.field = (float)opt_atof(name, dopt(argc, argv, name, "0"))
#define DD(name, field) if (dopt(argc, argv, name, nullptr)) c.field = opt_atof(name, dopt(argc, argv, name, "0"))
#define II(name, field) if (dopt(argc, argv, name, nullptr)) c.field = opt_atoi(name, dopt(argc, argv, name, "0"))
    F("--w-phase", w_phase); F("--w-normal", w_normal); F("--w-density", w_density); F("--w-init", w_init); F("--phase-robust", phase_robust);
    F("--reg-r", reg_r); F("--reg-t", reg_t); F("--reg-z", reg_z); F("--reg-0", reg_0); F("--reg-a", reg_a); F("--lr-g", lr_g); F("--lr-a", lr_a); F("--lr-rho", lr_rho);
    F("--conf-min", conf_min); F("--init-reg", init_reg); F("--dens-huber", dens_huber); F("--init-huber", init_huber);
    DD("--lr", Lr); DD("--lt", Lt); DD("--lz", Lz); DD("--dr", dr); DD("--arc", arc);
    II("--steps", steps); II("--init-steps", init_steps); II("--stages", nstage); II("--threads", threads); II("--verbose", verbose);
#undef F
#undef DD
#undef II
    fit_set_threads(c.threads);
    const char *fd = argv[2], *f2 = dopt(argc, argv, "--fields2", nullptr), *im = dopt(argc, argv, "--init", "none"), *out = dopt(argc, argv, "--out", "");
    fit_fields_buf b1, b2; if (fit_fields_load(fd, 0, 0, 1, &b1)) { fprintf(stderr, "spiral-diffeo: cannot load %s\n", fd); return 1; }
    dfo_src src[2] = {{&b1.f, 1, {0, 0, 0}, 1}}; int ns = 1;
    if (f2) {
        if (fit_fields_load(f2, 0, 0, 1, &b2)) { fprintf(stderr, "spiral-diffeo: cannot load %s\n", f2); return 1; }
        const double s = b1.um / b2.um; src[1] = (dfo_src){&b2.f, s, {b1.origin[0] * s - b2.origin[0], b1.origin[1] * s - b2.origin[1], b1.origin[2] * s - b2.origin[2]}, (float)opt_atof("--w2", dopt(argc, argv, "--w2", "1"))}; ns = 2;
        fprintf(stderr, "spiral-diffeo: second field set %s: scale %.6f, offset %.1f %.1f %.1f, weight %.2f\n", f2, s, src[1].off[0], src[1].off[1], src[1].off[2], src[1].w);
    }
    fit_model *init = nullptr;
    if (strcmp(im, "none")) {
        if (!(init = fit_load(im))) { fprintf(stderr, "spiral-diffeo: cannot load --init %s\n", im); return 1; }
        long long mo[3] = {init->origin[0], init->origin[1], init->origin[2]}; const double mum = init->um > 0 ? init->um : 2.4, s = b1.um / mum;
        c.init = init; c.init_s = s; for (int d = 0; d < 3; d++) c.init_off[d] = b1.origin[d] * s - mo[d];
        c.dir = init->dir;
        if (!dopt(argc, argv, "--stages", nullptr)) c.nstage = 1;   /* (an init model carries detail a coarse first stage would smooth away) */
    }
    c.dir = dopt(argc, argv, "--dir", nullptr) ? opt_atoi("--dir", dopt(argc, argv, "--dir", "1")) : c.dir;
    if (!init && !dopt(argc, argv, "--dir", nullptr)) fprintf(stderr, "spiral-diffeo: DEFAULTED: no --init and no --dir: dir +1\n");
    if (c.dir != 1 && c.dir != -1) { fprintf(stderr, "spiral-diffeo: --dir 1 or -1\n"); return 2; }
    dfo_stats st; fit_model *m = dfo_run(src, ns, &c, &st);
    if (!m) return 1;
    for (int d = 0; d < 3; d++) m->origin[d] = b1.origin[d]; m->um = b1.um; for (int q = 0; q < 6 && q < FIT_NPARTS; q++) m->loss[q] = st.loss[q];
    if (fit_save(m, out)) { fprintf(stderr, "spiral-diffeo: cannot write %s\n", out); return 1; }
    printf("spiral-diffeo: %s -> %s: det J min %.4f (exp g min %.4f), pitch median %.1f um, phase off > 1/4 turn %.4f -> %.4f, recount %.4f, init non-invertible %.4f, loss %.5f (phase %.5f normal %.5f density %.5f init %.5f reg %.5f)\n",
           fd, out, st.jac_min, st.eg_min, st.pitch_um_med * b1.um, st.disagree0, st.disagree1, st.recount, st.init_nonmono, st.loss[0], st.loss[1], st.loss[2], st.loss[3], st.loss[4], st.loss[5]);
    const char *sf = dopt(argc, argv, "--stats", nullptr);
    if (sf) { FILE *f = fopen(sf, "a"); if (f) { fprintf(f, "%s\t%s\t%.5f\t%.5f\t%.2f\t%.5f\t%.5f\t%.5f\t%.5f\t%.6f\n", fd, out, st.jac_min, st.eg_min, st.pitch_um_med * b1.um, st.disagree0, st.disagree1, st.recount, st.init_nonmono, st.loss[0]); fclose(f); } }
    fit_free(m); if (init) fit_free(init); fit_fields_free(&b1); if (f2) fit_fields_free(&b2);
    return 0;
}
