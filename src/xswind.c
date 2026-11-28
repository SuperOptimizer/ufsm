/* ufsm xs-wind FIELDS [MODEL] --z Z [--out PREFIX] [--wthr 64] [--d 4] [--step 2] [--threads 6]
   (globwind 2026-11-28): one axial slice of a fit-field set, the winding field W on it judged for consistency, on warped / flattened
   scrolls where atan2 around the umbilicus and straight rays describe the sheets badly (PHerc1299).

   W per papyrus cell from:
   - ref: a count-field / fit model (fit_W at the cell centre), when MODEL is given;
   - s2d: the slice's own count, a 2-D least-squares integration of grad W = rho n (the in-plane sheet normal x the density count),
     the turn's monodromy carried by dir theta / 2 pi; coarse to fine CG. A least-squares count does not depend on which
     multivalued angle carries the monodromy (atan2, a minimum-crossing seam, a harmonic angle: they differ by a single-valued
     function, which the solve absorbs), so the seam / angle only matters to the consumers that cut along it (straight-ray wraps,
     the flood); this solve is the slice's best count with no z coupling.
   Metrics over the papyrus cells (w >= wthr, sampled every --step cells), all gauge-free:
   - along: the cell d cells along the in-plane sheet tangent: |dW| < 0.5 turn (one sheet keeps its integer; the share that does);
   - across: one local sheet spacing along the normal: |dW| in [0.5, 1.5] (one sheet further; orientation-free);
   - phase: |wrap(W - phi - g)| < 0.25 with g the confidence-weighted circular mean offset (W's sub-turn agrees with the net's phase);
   - cons: all three at once: the share of the cross-section with a consistent winding number.
   Differences of W are taken as differences of U = W + dir theta / 2 pi minus the wrapped theta difference, so the atan2 seam's
   integer jump is not counted as an inconsistency. --out PREFIX writes PREFIX_<method>.tif (float32 W, NaN off papyrus) and
   PREFIX_<method>_ok.tif (uint8: 0 off papyrus, 1 inconsistent, 2 consistent). */
#include "fit.h"
#include "optcheck.h"
#include "tiffw.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *xw_opt(int argc, char **argv, const char *k, const char *d) { for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(k))) return argv[i + 1]; return d; }
static double xw_wrap(double a) { return a - 2 * M_PI * floor((a + M_PI) / (2 * M_PI)); }

typedef struct { int H, W; double h, cy, cx; int dir; uint8_t *m; float *ny, *nx, *rho, *phc, *phs; } xw_slice;   /* rho: turns per field cell */

/* the in-plane sheet normal of a cell: the principal eigenvector of n n^T projected onto (y, x), oriented away from the axis */
static void xw_normal(const fit_fields *f, size_t i, double py, double px, double cy, double cx, float *oy, float *ox) {
    double T[3][3]; const double t[6] = {f->t[0][i] / 255.0, f->t[1][i] / 255.0, f->t[2][i] / 255.0, f->t[3][i] / 255.0 - 0.5, f->t[4][i] / 255.0 - 0.5, f->t[5][i] / 255.0 - 0.5};
    T[0][0] = t[0]; T[1][1] = t[1]; T[2][2] = t[2]; T[0][1] = T[1][0] = t[3]; T[0][2] = T[2][0] = t[4]; T[1][2] = T[2][1] = t[5];
    double v[3] = {0.1, 0.6, 0.6};
    for (int it = 0; it < 24; it++) { double w[3] = {0, 0, 0}; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) w[a] += T[a][b] * v[b];
        const double l = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]); if (l < 1e-12) { *oy = *ox = 0; return; } for (int a = 0; a < 3; a++) v[a] = w[a] / l; }
    double l = hypot(v[1], v[2]); if (l < 0.2) { *oy = *ox = 0; return; }   /* a sheet lying in the slice: no in-plane normal */
    double a = v[1] / l, b = v[2] / l; if (a * (py - cy) + b * (px - cx) < 0) { a = -a; b = -b; }
    *oy = (float)a; *ox = (float)b;
}

/* ---- the 2-D least-squares count (screened Poisson on a pooled grid, Jacobi-PCG, coarse to fine) ---- */
typedef struct { int H, W; double *wy, *wx, *ty, *tx, *b, *dg, *U, *r, *p, *Ap; double lam; } xw_ls;
static void xw_apply(const xw_ls *L, const double *u, double *o) {
    for (int y = 0; y < L->H; y++) for (int x = 0; x < L->W; x++) {
        const size_t i = (size_t)y * L->W + x; double s = L->lam * u[i];
        if (y + 1 < L->H) s += L->wy[i] * (u[i] - u[i + L->W]);
        if (y > 0) s += L->wy[i - L->W] * (u[i] - u[i - L->W]);
        if (x + 1 < L->W) s += L->wx[i] * (u[i] - u[i + 1]);
        if (x > 0) s += L->wx[i - 1] * (u[i] - u[i - 1]);
        o[i] = s;
    }
}
static int xw_cg(xw_ls *L, int iters) {
    const size_t n = (size_t)L->H * L->W; xw_apply(L, L->U, L->Ap); double rz = 0, bb = 0;
    for (size_t i = 0; i < n; i++) { L->r[i] = L->b[i] - L->Ap[i]; L->p[i] = L->r[i] / L->dg[i]; rz += L->r[i] * L->p[i]; bb += L->b[i] * L->b[i]; }
    int it = 0;
    for (; it < iters; it++) {
        xw_apply(L, L->p, L->Ap); double pAp = 0; for (size_t i = 0; i < n; i++) pAp += L->p[i] * L->Ap[i]; if (pAp <= 0) break;
        const double al = rz / pAp; double rz1 = 0, rr = 0;
        for (size_t i = 0; i < n; i++) { L->U[i] += al * L->p[i]; L->r[i] -= al * L->Ap[i]; rz1 += L->r[i] * L->r[i] / L->dg[i]; rr += L->r[i] * L->r[i]; }
        if (sqrt(rr) < 1e-6 * sqrt(bb > 0 ? bb : 1)) { it++; break; }
        const double be = rz1 / rz; rz = rz1; for (size_t i = 0; i < n; i++) L->p[i] = L->r[i] / L->dg[i] + be * L->p[i];
    }
    return it;
}
/* U on the slice cells (turns): grad U = rho n + dir grad theta / 2 pi, edge weights min(material) (+ eps elsewhere) */
static double *xw_s2d(const xw_slice *S) {
    const int lv = 4; double *Uc = nullptr; int Hc = 0, Wc = 0;
    for (int l = lv - 1; l >= 0; l--) {
        const int P = 1 << l, H = (S->H + P - 1) / P, W = (S->W + P - 1) / P; const size_t n = (size_t)H * W;
        xw_ls L = {H, W, calloc(n, 8), calloc(n, 8), calloc(n, 8), calloc(n, 8), calloc(n, 8), calloc(n, 8), calloc(n, 8), calloc(n, 8), calloc(n, 8), calloc(n, 8), 0};
        double *cS = calloc(n, 8), *cG[2] = {calloc(n, 8), calloc(n, 8)};
        if (!L.Ap || !cG[1]) { fprintf(stderr, "xs-wind: out of memory\n"); exit(1); }
        for (int y = 0; y < S->H; y++) for (int x = 0; x < S->W; x++) {   /* pooled sums: material, material x rho n (turns per field cell) */
            const size_t i = (size_t)y * S->W + x; if (!S->m[i] || !(S->ny[i] || S->nx[i])) continue;
            const size_t j = (size_t)(y / P) * W + x / P; cS[j] += 1; cG[0][j] += S->rho[i] * S->ny[i]; cG[1][j] += S->rho[i] * S->nx[i];
        }
        const double eps = 1e-3, cn = (double)P * P;
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            const size_t i = (size_t)y * W + x; const double py = (y + 0.5) * P * S->h, px = (x + 0.5) * P * S->h;
            for (int ax = 0; ax < 2; ax++) {
                if (ax == 0 ? y + 1 >= H : x + 1 >= W) continue;
                const size_t j = i + (ax == 0 ? (size_t)W : 1); const double my = py + (ax == 0) * 0.5 * P * S->h, mx = px + (ax == 1) * 0.5 * P * S->h;
                const double ry = my - S->cy, rx = mx - S->cx, r2 = fmax(ry * ry + rx * rx, 1), sc = P * S->h * S->dir / (2 * M_PI) / r2;
                double t = ax == 0 ? sc * rx : -sc * ry; const double ss = cS[i] + cS[j];
                if (ss > 0) t += P * (cG[ax][i] + cG[ax][j]) / ss;
                const double w = fmin(cS[i], cS[j]) / cn + eps;
                if (ax == 0) { L.wy[i] = w; L.ty[i] = t; } else { L.wx[i] = w; L.tx[i] = t; }
            }
        }
        double ws = 0; size_t nw = 0; for (size_t i = 0; i < n; i++) if (L.wy[i] > eps) { ws += L.wy[i]; nw++; }
        L.lam = 1e-7 * (nw ? ws / nw : 1);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            const size_t i = (size_t)y * W + x; double b = 0, dg = L.lam;
            if (y + 1 < H) { b -= L.wy[i] * L.ty[i]; dg += L.wy[i]; } if (y > 0) { b += L.wy[i - W] * L.ty[i - W]; dg += L.wy[i - W]; }
            if (x + 1 < W) { b -= L.wx[i] * L.tx[i]; dg += L.wx[i]; } if (x > 0) { b += L.wx[i - 1] * L.tx[i - 1]; dg += L.wx[i - 1]; }
            L.b[i] = b; L.dg[i] = dg;
        }
        if (Uc) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) L.U[(size_t)y * W + x] = Uc[(size_t)((y / 2) < Hc ? y / 2 : Hc - 1) * Wc + ((x / 2) < Wc ? x / 2 : Wc - 1)];
        const int it = xw_cg(&L, l == lv - 1 ? 4000 : 1500);
        fprintf(stderr, "xs-wind: s2d level %d (%dx%d): %d CG iterations\n", l, H, W, it);
        free(Uc); Uc = L.U; Hc = H; Wc = W;
        free(L.wy); free(L.wx); free(L.ty); free(L.tx); free(L.b); free(L.dg); free(L.r); free(L.p); free(L.Ap); free(cS); free(cG[0]); free(cG[1]);
    }
    return Uc;   /* level 0: one value per field cell, U (W + dir theta / 2 pi) */
}

/* ---- the harmonic "outwardness" psi: Laplace on the scroll's cross-section (papyrus plus the gaps it encloses), 0 on a core disk
   around the axis, 1 outside the scroll; grad psi crosses the sheets of a flattened scroll where the radial direction from the axis
   runs along them (the long flat faces' far ends, the folds) ---- */
static float *xw_psi(const xw_slice *S, int rc) {
    const int H = S->H, W = S->W; const size_t n = (size_t)H * W;
    uint8_t *ext = calloc(n, 1); uint32_t *q = malloc(n * 4); size_t qh = 0, qt = 0; if (!ext || !q) return nullptr;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if ((y == 0 || x == 0 || y == H - 1 || x == W - 1) && !S->m[(size_t)y * W + x]) { ext[(size_t)y * W + x] = 1; q[qt++] = (uint32_t)((size_t)y * W + x); }
    while (qh < qt) { const size_t i = q[qh++]; const int y = (int)(i / W), x = (int)(i % W); const int ny[4] = {y - 1, y + 1, y, y}, nx[4] = {x, x, x - 1, x + 1};
        for (int k = 0; k < 4; k++) { if (ny[k] < 0 || nx[k] < 0 || ny[k] >= H || nx[k] >= W) continue; const size_t j = (size_t)ny[k] * W + nx[k]; if (ext[j] || S->m[j]) continue; ext[j] = 1; q[qt++] = (uint32_t)j; } }
    free(q);
    const double ay = S->cy / S->h - 0.5, ax = S->cx / S->h - 0.5;
    /* coarse to fine SOR: level l pools 2^l cells (a pooled cell is exterior when all its cells are, core when its centre is) */
    float *P = nullptr; int Hp = 0, Wp = 0;
    for (int l = 4; l >= 0; l--) {
        const int f = 1 << l, Hl = (H + f - 1) / f, Wl = (W + f - 1) / f; const size_t nl = (size_t)Hl * Wl;
        uint8_t *fix = calloc(nl, 1); float *v = malloc(nl * 4); if (!fix || !v) return nullptr;
        for (int y = 0; y < Hl; y++) for (int x = 0; x < Wl; x++) {
            int allx = 1; for (int a = y * f; a < (y + 1) * f && a < H; a++) for (int b = x * f; b < (x + 1) * f && b < W; b++) if (!ext[(size_t)a * W + b]) allx = 0;
            const double dy = (y + 0.5) * f - 0.5 - ay, dx = (x + 0.5) * f - 0.5 - ax; const size_t i = (size_t)y * Wl + x;
            if (allx) { fix[i] = 1; v[i] = 1; } else if (dy * dy + dx * dx <= (double)(rc + f) * (rc + f)) { fix[i] = 1; v[i] = 0; }
            else v[i] = P ? P[(size_t)(y / 2 < Hp ? y / 2 : Hp - 1) * Wp + (x / 2 < Wp ? x / 2 : Wp - 1)] : 0.5f;
        }
        const int it = l == 4 ? 4000 : 600;
        for (int k = 0; k < it; k++) for (int c = 0; c < 2; c++) for (int y = 0; y < Hl; y++) for (int x = (y + c) & 1; x < Wl; x += 2) {
            const size_t i = (size_t)y * Wl + x; if (fix[i]) continue;
            double s = 0; int m = 0;
            if (y > 0) { s += v[i - Wl]; m++; } if (y + 1 < Hl) { s += v[i + Wl]; m++; } if (x > 0) { s += v[i - 1]; m++; } if (x + 1 < Wl) { s += v[i + 1]; m++; }
            v[i] += (float)(1.9 * (s / m - v[i]));
        }
        free(fix); free(P); P = v; Hp = Hl; Wp = Wl;
    }
    free(ext); return P;
}
/* re-orient the in-plane normals along grad psi; returns the share of material cells whose sign changed against the radial one */
static double xw_orient_psi(xw_slice *S, const float *psi) {
    size_t nn = 0, nf = 0;
    for (int y = 1; y + 1 < S->H; y++) for (int x = 1; x + 1 < S->W; x++) {
        const size_t i = (size_t)y * S->W + x; if (!S->m[i] || !(S->ny[i] || S->nx[i])) continue;
        const double gy = psi[i + S->W] - psi[i - S->W], gx = psi[i + 1] - psi[i - 1]; if (fabs(gy) + fabs(gx) < 1e-9) continue;
        nn++; if (S->ny[i] * gy + S->nx[i] * gx < 0) { S->ny[i] = -S->ny[i]; S->nx[i] = -S->nx[i]; nf++; }
    }
    return nn ? (double)nf / nn : 0;
}
/* ---- the metrics ---- */
typedef struct { double n, along, na, across, nc, phase, np, cons; } xw_met;
static double xw_th(const xw_slice *S, double y, double x) { return atan2((y + 0.5) * S->h - S->cy, (x + 0.5) * S->h - S->cx); }
static double xw_dW(const xw_slice *S, const float *U, size_t i, size_t j, int yi, int xi, int yj, int xj) {   /* W(j) - W(i), seam-free */
    return (U[j] - U[i]) - S->dir * xw_wrap(xw_th(S, yj, xj) - xw_th(S, yi, xi)) / (2 * M_PI);
}
static double xw_gauge(const xw_slice *S, const float *U, int step) {   /* circular mean of W - phi (W = U - dir theta / 2 pi), confidence-weighted (radians) */
    double gr = 0, gi = 0;
    for (int y = 0; y < S->H; y += step) for (int x = 0; x < S->W; x += step) {
        const size_t i = (size_t)y * S->W + x; if (!S->m[i] || !(U[i] == U[i])) continue;
        const double c = hypot(S->phc[i], S->phs[i]); if (c < 0.05) continue;
        const double a = 2 * M_PI * (U[i] - S->dir * xw_th(S, y, x) / (2 * M_PI)) - atan2(S->phs[i], S->phc[i]); gr += c * cos(a); gi += c * sin(a);
    }
    return atan2(gi, gr);
}
/* the unroll's integers: W snapped to the net's phase (W_s = phi + g + round(W - phi - g); g the global gauge), NaN where the phase is
   uninformative. Its along / across scores say whether the sheet identity (the integer) holds along the sheets and across them */
static void xw_snap(const xw_slice *S, const float *U, float *Us) {
    const double g = xw_gauge(S, U, 2) / (2 * M_PI);
    for (int y = 0; y < S->H; y++) for (int x = 0; x < S->W; x++) {
        const size_t i = (size_t)y * S->W + x; Us[i] = NAN; if (!S->m[i] || !(U[i] == U[i])) continue;
        const double c = hypot(S->phc[i], S->phs[i]); if (c < 0.05) continue;
        const double t = S->dir * xw_th(S, y, x) / (2 * M_PI), w = U[i] - t, ph = atan2(S->phs[i], S->phc[i]) / (2 * M_PI) + g;
        Us[i] = (float)(ph + round(w - ph) + t);
    }
}
static xw_met xw_score(const xw_slice *S, const float *U, int d, int step, uint8_t *ok) {
    xw_met M = {0};
    const double g = xw_gauge(S, U, step);
    for (int y = 0; y < S->H; y += step) for (int x = 0; x < S->W; x += step) {
        const size_t i = (size_t)y * S->W + x; if (!S->m[i] || !(U[i] == U[i]) || !(S->ny[i] || S->nx[i])) continue;
        M.n++; int good = 1;
        {   /* along: +-d cells along the tangent (-nx, ny) */
            int okk = 1, any = 0;
            for (int s = -1; s <= 1; s += 2) {
                const int yj = (int)lround(y + s * d * -S->nx[i]), xj = (int)lround(x + s * d * S->ny[i]);
                if (yj < 0 || xj < 0 || yj >= S->H || xj >= S->W) continue; const size_t j = (size_t)yj * S->W + xj; if (!S->m[j] || !(U[j] == U[j])) continue;
                any = 1; if (fabs(xw_dW(S, U, i, j, y, x, yj, xj)) >= 0.5) okk = 0;
            }
            if (any) { M.na++; M.along += okk; } if (any && !okk) good = 0;
        }
        if (S->rho[i] > 1e-3) {   /* across: one spacing (1 / rho cells) along the normal */
            const double sp = 1 / S->rho[i]; const int yj = (int)lround(y + sp * S->ny[i]), xj = (int)lround(x + sp * S->nx[i]);
            if (yj >= 0 && xj >= 0 && yj < S->H && xj < S->W) { const size_t j = (size_t)yj * S->W + xj;
                if (S->m[j] && U[j] == U[j]) { const double dw = fabs(xw_dW(S, U, i, j, y, x, yj, xj)); const int o = dw > 0.5 && dw < 1.5; M.nc++; M.across += o; if (!o) good = 0; } }
        }
        {   const double c = hypot(S->phc[i], S->phs[i]);
            if (c >= 0.05) { const double a = xw_wrap(2 * M_PI * (U[i] - S->dir * xw_th(S, y, x) / (2 * M_PI)) - atan2(S->phs[i], S->phc[i]) - g); const int o = fabs(a) < M_PI / 2; M.np++; M.phase += o; if (!o) good = 0; } }
        M.cons += good;
        if (ok) for (int a = 0; a < step && y + a < S->H; a++) for (int b = 0; b < step && x + b < S->W; b++) ok[(size_t)(y + a) * S->W + x + b] = (uint8_t)(1 + good);
    }
    return M;
}

int cmd_xs_wind(int argc, char **argv) {
    if (argc < 3 || !*xw_opt(argc, argv, "--z", "")) { fprintf(stderr, "usage: ufsm xs-wind <fields> [model] --z Z (native, box-local) [--out PREFIX] [--wthr 64] [--d 4] [--step 2] [--dir D]\n"); return 2; }
    const char *fd = argv[2], *md = argc > 3 && argv[3][0] != '-' ? argv[3] : nullptr, *outp = xw_opt(argc, argv, "--out", "");
    const double z = opt_atof("--z", xw_opt(argc, argv, "--z", "0")); const int wthr = opt_atoi("--wthr", xw_opt(argc, argv, "--wthr", "64"));
    const int d = opt_atoi("--d", xw_opt(argc, argv, "--d", "4")), step = opt_atoi("--step", xw_opt(argc, argv, "--step", "2"));
    fit_model *m = md ? fit_load(md) : nullptr; if (md && !m) { fprintf(stderr, "xs-wind: cannot load the model %s\n", md); return 1; }
    int dir = opt_atoi("--dir", xw_opt(argc, argv, "--dir", "0")); if (!dir) dir = m ? m->dir : 0;
    if (dir != 1 && dir != -1) { fprintf(stderr, "xs-wind: --dir +1 / -1 needed (no model to take it from)\n"); return 2; }
    fit_fields_buf hb; if (fit_fields_load(fd, 0, 0, 0, &hb)) { fprintf(stderr, "xs-wind: cannot read %s\n", fd); return 1; }
    const double h = hb.f.h; const int fz = (int)floor(z / h); fit_fields_free(&hb);
    fit_fields_buf b; if (fit_fields_load(fd, fz, fz + 1, 1, &b)) { fprintf(stderr, "xs-wind: cannot load row %d of %s\n", fz, fd); return 1; }
    const fit_fields *f = &b.f; const int H = f->H, W = f->W; const size_t n = (size_t)H * W;
    const double pz = (fz + 0.5) * h; const int iz = (int)lround(0.5 * h);   /* (the slab's axis table is slab-local in z) */
    xw_slice S = {H, W, h, f->cy[iz], f->cx[iz], dir, calloc(n, 1), calloc(n, 4), calloc(n, 4), calloc(n, 4), calloc(n, 4), calloc(n, 4)};
    size_t npap = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const size_t i = (size_t)y * W + x; if (f->w[i] < wthr) continue;
        S.m[i] = 1; npap++; xw_normal(f, i, (y + 0.5) * h, (x + 0.5) * h, S.cy, S.cx, &S.ny[i], &S.nx[i]);
        S.rho[i] = f->sp[i] ? (float)(8.0 / f->sp[i]) : 0; S.phc[i] = (f->pc[i] - 128) / 127.0f; S.phs[i] = (f->ps[i] - 128) / 127.0f;
    }
    fprintf(stderr, "xs-wind: %s row %d (native z %.1f): %dx%d cells, %zu papyrus (w >= %d), axis %.1f %.1f, dir %+d\n", fd, fz, pz, H, W, npap, wthr, S.cy, S.cx, dir);
    float *Um[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}; const char *nm[6] = {"ref", "s2d", "ref-snap", "s2d-snap", "s2dpsi", "s2dpsi-snap"};
    if (m) { Um[0] = malloc(n * 4);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { const size_t i = (size_t)y * W + x;
            Um[0][i] = S.m[i] ? (float)(fit_W(m, pz, (y + 0.5) * h, (x + 0.5) * h) + dir * xw_th(&S, y, x) / (2 * M_PI)) : NAN; } }
    { double *U2 = xw_s2d(&S); Um[1] = malloc(n * 4); for (size_t i = 0; i < n; i++) Um[1][i] = S.m[i] ? (float)U2[i] : NAN; free(U2); }
    {   /* s2d-psi: the same 2-D count with the normals oriented along grad psi instead of away from the axis */
        float *psi = xw_psi(&S, 4); if (!psi) { fprintf(stderr, "xs-wind: out of memory (psi)\n"); return 1; }
        const double fl = xw_orient_psi(&S, psi);
        fprintf(stderr, "xs-wind: psi orientation flips %.4f of the papyrus normals against the radial orientation\n", fl);
        double *U3 = xw_s2d(&S); Um[4] = malloc(n * 4); for (size_t i = 0; i < n; i++) Um[4][i] = S.m[i] ? (float)U3[i] : NAN; free(U3);
        if (*outp) { char p[1024]; snprintf(p, sizeof p, "%s_psi.tif", outp); tiffw_write(p, W, H, 3, psi, 1); }
        free(psi);
    }
    for (int k = 0; k < 2; k++) if (Um[k]) { Um[k + 2] = malloc(n * 4); xw_snap(&S, Um[k], Um[k + 2]); }
    Um[5] = malloc(n * 4); xw_snap(&S, Um[4], Um[5]);
    printf("method\tcells\talong\tacross\tphase\tcons\n");
    for (int k = 0; k < 6; k++) {
        if (!Um[k]) continue;
        uint8_t *ok = *outp ? calloc(n, 1) : nullptr; const xw_met M = xw_score(&S, Um[k], d, step, ok);
        printf("%s\t%.0f\t%.4f\t%.4f\t%.4f\t%.4f\n", nm[k], M.n, M.na ? M.along / M.na : 0, M.nc ? M.across / M.nc : 0, M.np ? M.phase / M.np : 0, M.n ? M.cons / M.n : 0);
        if (*outp) {
            char p[1024]; float *Wv = malloc(n * 4);
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { const size_t i = (size_t)y * W + x; Wv[i] = S.m[i] ? (float)(Um[k][i] - dir * xw_th(&S, y, x) / (2 * M_PI)) : NAN; }
            snprintf(p, sizeof p, "%s_%s.tif", outp, nm[k]); if (tiffw_write(p, W, H, 3, Wv, 1)) fprintf(stderr, "xs-wind: cannot write %s\n", p);
            snprintf(p, sizeof p, "%s_%s_ok.tif", outp, nm[k]); if (tiffw_write(p, W, H, 1, ok, 1)) fprintf(stderr, "xs-wind: cannot write %s\n", p);
            free(Wv);
        }
        free(ok);
    }
    for (int k = 0; k < 6; k++) free(Um[k]);
    free(S.m); free(S.ny); free(S.nx); free(S.rho); free(S.phc); free(S.phs); fit_fields_free(&b); if (m) fit_free(m);
    return 0;
}
