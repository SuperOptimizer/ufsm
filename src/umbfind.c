/* ufsm umbilicus / axis-diff: the umbilicus by sheet-normal voting (src/umbfind.h; port of villa vc_gen_umbilicus). */
#include "umbfind.h"
#include "defaulted.h"
#include "json.h"
#include "optcheck.h"
#include "store.h"
#include "zarr3.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *opt(int argc, char **argv, const char *name, const char *dflt) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(name))) return argv[i + 1];
    return dflt;
}
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

/* ---- random numbers: splitmix64, one stream per slice (seed + slice: runs repeat exactly at any thread count) ---- */
static uint64_t sm_next(uint64_t *s) { uint64_t z = (*s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static double sm_unif(uint64_t *s) { return (double)(sm_next(s) >> 11) * (1.0 / 9007199254740992.0); }

void umb_cfg_default(umb_cfg *c, double um0) {
    const double v = 1000.0 / um0;   /* level-0 voxels per mm */
    *c = (umb_cfg){.nsamp = 10000, .ncand = 1000, .near = 0.94 * v, .step0 = 9.6 * v, .step_min = 1.0, .uncrush = 0, .max_moves = 100000};
}

static int cmp_dbl(const void *a, const void *b) { const double p = *(const double *)a, q = *(const double *)b; return (p > q) - (p < q); }
static double median_of(double *v, int n) {   /* villa median(): the mean of the two middle values when n is even (sorts v) */
    if (n <= 0) return NAN;
    qsort(v, (size_t)n, sizeof *v, cmp_dbl);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* ---- one slice (villa align_and_extract_umbilicus), in villa's (x, y) naming ---- */
int umb_estimate(const umb_pt *p, int n, const umb_cfg *c, uint64_t seed, double out[2], double *score, int *inside) {
    out[0] = out[1] = NAN; if (score) *score = 0; if (inside) *inside = 0;
    if (n < 1) return -1;
    double *cw = malloc((size_t)n * sizeof *cw), tot = 0;
    double lo_x = INFINITY, lo_y = INFINITY, hi_x = -INFINITY, hi_y = -INFINITY;
    if (!cw) return -1;
    for (int i = 0; i < n; i++) {
        tot += p[i].w; cw[i] = tot;
        lo_x = fmin(lo_x, p[i].x); hi_x = fmax(hi_x, p[i].x); lo_y = fmin(lo_y, p[i].y); hi_y = fmax(hi_y, p[i].y);
    }
    if (!(tot > 0)) { free(cw); return -1; }
    double min_x = lo_x, max_x = hi_x, min_y = lo_y, max_y = hi_y;
    /* un-crush (villa 3b): W = diag((l / l_mean)^(beta / 2)) V^T about the (weighted) mean, from the cell-balanced normal tensor */
    double w00 = 1, w01 = 0, w10 = 0, w11 = 1, mu_x = 0, mu_y = 0; int whiten = 0;
    if (c->uncrush > 0) {
        for (int i = 0; i < n; i++) { mu_x += p[i].w * p[i].x; mu_y += p[i].w * p[i].y; }
        mu_x /= tot; mu_y /= tot;
        enum { K = 32, NB = 12 };
        const double cell = fmax(1.0, fmax(hi_x - lo_x, hi_y - lo_y) / K);
        double *cs = calloc((K + 1) * (K + 1), sizeof *cs);
        if (!cs) { free(cw); return -1; }
#define CELL(i) ((size_t)((int)fmin(K, (p[i].y - lo_y) / cell) * (K + 1) + (int)fmin(K, (p[i].x - lo_x) / cell)))
        for (int i = 0; i < n; i++) cs[CELL(i)] += p[i].w;
        double txx = 0, txy = 0, tyy = 0, bins[NB] = {0};
        for (int i = 0; i < n; i++) {
            const double w = p[i].w / cs[CELL(i)], nx = p[i].nx, ny = p[i].ny;
            txx += w * nx * nx; txy += w * nx * ny; tyy += w * ny * ny;
            double dir = atan2(ny, nx); if (dir < 0) dir += M_PI; if (dir >= M_PI) dir -= M_PI;
            bins[(int)fmin(NB - 1, dir / (M_PI / NB))] += w;
        }
#undef CELL
        free(cs);
        double bt = 0, bmin = INFINITY; for (int b = 0; b < NB; b++) { bt += bins[b]; bmin = fmin(bmin, bins[b]); }
        const int half_turn = bt > 0 && bmin * NB >= 0.01 * bt;
        const double ht = 0.5 * (txx + tyy), r = hypot(0.5 * (txx - tyy), txy), l1 = ht + r, l2 = ht - r;
        if (half_turn && l2 > 0 && l1 >= 1.1 * l2) {
            const double t = 0.5 * atan2(2 * txy, txx - tyy), f1 = pow(l1 / ht, 0.5 * c->uncrush), f2 = pow(l2 / ht, 0.5 * c->uncrush);
            w00 = f1 * cos(t); w01 = f1 * sin(t); w10 = -f2 * sin(t); w11 = f2 * cos(t); whiten = 1;
            min_x = min_y = INFINITY; max_x = max_y = -INFINITY;
            for (int i = 0; i < n; i++) {
                const double dx = p[i].x - mu_x, dy = p[i].y - mu_y, wx = w00 * dx + w01 * dy, wy = w10 * dx + w11 * dy;
                min_x = fmin(min_x, wx); max_x = fmax(max_x, wx); min_y = fmin(min_y, wy); max_y = fmax(max_y, wy);
            }
        }
    }
    const double det = w00 * w11 - w01 * w10;
    const int ns = c->nsamp > 0 ? c->nsamp : 10000;
    double *sx = malloc((size_t)ns * 4 * sizeof *sx), *sy = sx + ns, *snx = sy + ns, *sny = snx + ns;
    if (!sx) { free(cw); return -1; }
    uint64_t rs = seed * 0x2545F4914F6CDD1Dull + 1;
    for (int j = 0; j < ns; j++) {   /* draw by weight (villa: uniform over trace segments) */
        const double u = sm_unif(&rs) * tot;
        int a = 0, b = n - 1; while (a < b) { const int m = (a + b) / 2; if (cw[m] > u) b = m; else a = m + 1; }
        double x = p[a].x, y = p[a].y, nx = p[a].nx, ny = p[a].ny;
        if (whiten) {
            const double dx = x - mu_x, dy = y - mu_y; x = w00 * dx + w01 * dy; y = w10 * dx + w11 * dy;
            const double qx = (w11 * nx - w10 * ny) / det, qy = (-w01 * nx + w00 * ny) / det, ql = hypot(qx, qy);   /* normals go through W^-T */
            nx = ql > 0 ? qx / ql : 0; ny = ql > 0 ? qy / ql : 0;
        }
        sx[j] = x; sy[j] = y; snx[j] = nx; sny[j] = ny;
    }
    free(cw);
    /* RANSAC over candidates: sum cos^2 */
    double bx = 0, by = 0, best = -1;
    for (int i = 0; i < (c->ncand > 0 ? c->ncand : 1000); i++) {
        const double cx = min_x + sm_unif(&rs) * (max_x - min_x), cy = min_y + sm_unif(&rs) * (max_y - min_y);
        double s = 0;
        for (int j = 0; j < ns; j++) {
            const double dx = sx[j] - cx, dy = sy[j] - cy, d2 = dx * dx + dy * dy;
            if (d2 > 0) { const double ca = dx * snx[j] + dy * sny[j]; s += ca * ca / d2; }
        }
        if (s > best) { best = s; bx = cx; by = cy; }
    }
    /* hill climb on the weighted sum cos^2 / max(near, d) */
    const double nearv = c->near > 0 ? c->near : 1;
#define WSCORE(CX, CY, OUT) do { double s_ = 0; for (int j = 0; j < ns; j++) { const double dx = sx[j] - (CX), dy = sy[j] - (CY), d = sqrt(dx * dx + dy * dy); \
        if (d < 1e-6) continue; const double ca = (dx * snx[j] + dy * sny[j]) / d; s_ += ca * ca / fmax(nearv, d); } (OUT) = s_; } while (0)
    double rb; WSCORE(bx, by, rb);
    int moves = 0;
    for (double step = c->step0 > 0 ? c->step0 : 1024; step >= (c->step_min > 0 ? c->step_min : 1) && moves < c->max_moves;) {
        int moved = 0;
        for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) {
            if (!dx && !dy) continue;
            const double cx = bx + dx * step, cy = by + dy * step; double s; WSCORE(cx, cy, s);
            if (s > rb) { rb = s; bx = cx; by = cy; moved = 1; }
        }
        if (moved) moves++; else step *= 0.5;
    }
#undef WSCORE
    free(sx);
    if (whiten) { const double ux = bx, uy = by; bx = (w11 * ux - w01 * uy) / det + mu_x; by = (-w10 * ux + w00 * uy) / det + mu_y; }
    out[0] = by; out[1] = bx;
    if (score) *score = rb;
    if (inside) *inside = bx >= lo_x && bx <= hi_x && by >= lo_y && by <= hi_y;
    return 0;
}

/* ---- the collapsed core: a segment fit (src/umbfind.h umb_segment) ---- */
static double seg_score(const double *sx, const double *sy, const double *snx, const double *sny, int ns, double nearv,
                        double cy, double cx, double th, double L) {
    const double ux = cos(th), uy = sin(th);
    double s = 0;
    for (int j = 0; j < ns; j++) {
        const double dx = sx[j] - cx, dy = sy[j] - cy; double t = dx * ux + dy * uy;
        t = t < -L ? -L : t > L ? L : t;
        const double rx = dx - t * ux, ry = dy - t * uy, d = sqrt(rx * rx + ry * ry);
        if (d < 1e-6) continue;
        const double ca = (rx * snx[j] + ry * sny[j]) / d; s += ca * ca / fmax(nearv, d);
    }
    return s;
}
static int seg_inside(double cy, double cx, double t, double L, const double c0[2], double ct, double st, double a05, double a95, double b05, double b95) {
    for (int e = -1; e <= 1; e += 2) {
        const double y = cy + e * L * sin(t) - c0[0], x = cx + e * L * cos(t) - c0[1], al = x * ct + y * st, ac = -x * st + y * ct;
        if (al < a05 || al > a95 || ac < b05 || ac > b95) return 0;
    }
    return 1;
}
int umb_segment(const umb_pt *p, int n, const umb_cfg *c, uint64_t seed, const double c0[2], double seg[4], double *score) {
    seg[0] = c0[0]; seg[1] = c0[1]; seg[2] = 0; seg[3] = 0; if (score) *score = 0;
    if (n < 1 || isnan(c0[0]) || isnan(c0[1])) return -1;
    double *cw = malloc((size_t)n * sizeof *cw), tot = 0, txx = 0, txy = 0, tyy = 0;
    if (!cw) return -1;
    for (int i = 0; i < n; i++) { tot += p[i].w; cw[i] = tot; txx += p[i].w * p[i].nx * p[i].nx; txy += p[i].w * p[i].nx * p[i].ny; tyy += p[i].w * p[i].ny * p[i].ny; }
    if (!(tot > 0)) { free(cw); return -1; }
    const int ns = c->nsamp > 0 ? c->nsamp : 10000;
    double *sx = malloc((size_t)ns * 5 * sizeof *sx), *sy = sx + ns, *snx = sy + ns, *sny = snx + ns, *pr = sny + ns;
    if (!sx) { free(cw); return -1; }
    uint64_t rs = seed * 0x2545F4914F6CDD1Dull + 7;
    for (int j = 0; j < ns; j++) {
        const double u = sm_unif(&rs) * tot;
        int a = 0, b = n - 1; while (a < b) { const int m = (a + b) / 2; if (cw[m] > u) b = m; else a = m + 1; }
        sx[j] = p[a].x; sy[j] = p[a].y; snx[j] = p[a].nx; sny[j] = p[a].ny;
    }
    free(cw);
    /* the major axis: perpendicular to where the normals crowd; the section's extent along it (5th..95th percentile of the samples) */
    double th = 0.5 * atan2(2 * txy, txx - tyy) + 0.5 * M_PI;
    th = fmod(th + 2 * M_PI, M_PI);
    for (int j = 0; j < ns; j++) pr[j] = (sx[j] - c0[1]) * cos(th) + (sy[j] - c0[0]) * sin(th);
    qsort(pr, (size_t)ns, sizeof *pr, cmp_dbl);
    const double ext = 0.5 * (pr[(int)(0.95 * (ns - 1))] - pr[(int)(0.05 * (ns - 1))]), a05 = pr[(int)(0.05 * (ns - 1))], a95 = pr[(int)(0.95 * (ns - 1))];
    for (int j = 0; j < ns; j++) pr[j] = -(sx[j] - c0[1]) * sin(th) + (sy[j] - c0[0]) * cos(th);
    qsort(pr, (size_t)ns, sizeof *pr, cmp_dbl);
    const double b05 = pr[(int)(0.05 * (ns - 1))], b95 = pr[(int)(0.95 * (ns - 1))];
    /* feasible: both ends inside the section's robust oriented box (5th..95th percentiles along / across the major axis through c0):
       on 1299 an unconstrained segment slid along a flat section and its LOWESS left the section (z 33792) */
    const double cth0 = cos(th), sth0 = sin(th);
#define SEG_OK(CY, CX, T, LL) seg_inside((CY), (CX), (T), (LL), c0, cth0, sth0, a05, a95, b05, b95)
    /* the weight floor: the section's half extent, not near. With near (0.94 mm) the inner wraps, whose structure-tensor normals are
       the poorest, dominate and stretch the segment (synthetic: a round roll got a 2.7-pitch core, a 200-voxel stadium core 258);
       with the half extent the score is near the plain mean over the section: 3 / 201 voxels (test_umbfind) */
    const double nearv = fmax(c->near > 0 ? c->near : 1, ext), smin = c->step_min > 0 ? c->step_min : 1;
    double best = -1, bs[4] = {c0[0], c0[1], th, 0};
    const double L0s[3] = {0, 0.25 * ext, 0.5 * ext};
    for (int k = 0; k < 3; k++) {
        double cy = c0[0], cx = c0[1], t = th, L = L0s[k];
        if (!SEG_OK(cy, cx, t, L)) continue;
        double sc = seg_score(sx, sy, snx, sny, ns, nearv, cy, cx, t, L);
        double step = c->step0 > 0 ? c->step0 : 1024, dth = 0.25; int moves = 0;
        while (step >= smin && moves < c->max_moves) {
            int moved = 0;
            for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) {
                if (!dx && !dy) continue;
                if (!SEG_OK(cy + dy * step, cx + dx * step, t, L)) continue;
                const double v = seg_score(sx, sy, snx, sny, ns, nearv, cy + dy * step, cx + dx * step, t, L);
                if (v > sc) { sc = v; cy += dy * step; cx += dx * step; moved = 1; }
            }
            for (int e = -1; e <= 1; e += 2) {
                const double v = SEG_OK(cy, cx, t + e * dth, L) ? seg_score(sx, sy, snx, sny, ns, nearv, cy, cx, t + e * dth, L) : -1;
                if (v > sc) { sc = v; t += e * dth; moved = 1; }
                if (L + e * step < 0 || !SEG_OK(cy, cx, t, L + e * step)) continue;
                const double w = seg_score(sx, sy, snx, sny, ns, nearv, cy, cx, t, L + e * step);
                if (w > sc) { sc = w; L += e * step; moved = 1; }
            }
            if (moved) moves++; else { step *= 0.5; dth *= 0.5; }
        }
        if (sc > best) { best = sc; bs[0] = cy; bs[1] = cx; bs[2] = fmod(fmod(t, M_PI) + M_PI, M_PI); bs[3] = L; }
    }
#undef SEG_OK
    free(sx);
    for (int k = 0; k < 4; k++) seg[k] = bs[k];
    if (score) *score = best;
    return 0;
}

void umb_midline(const umb_pt *p, int n, const double seg[4], int K, double (*out)[2]) {
    const double ux = cos(seg[2]), uy = sin(seg[2]), L = seg[3], half = K > 1 ? L / (K - 1) : L;
    double *ac = malloc((size_t)(n > 0 ? n : 1) * sizeof *ac);
    for (int k = 0; k < K; k++) {
        const double tk = K > 1 ? -L + 2 * L * k / (K - 1) : 0; int m = 0;
        for (int i = 0; i < n; i++) {
            const double dx = p[i].x - seg[1], dy = p[i].y - seg[0], al = dx * ux + dy * uy;
            if (fabs(al - tk) <= fmax(half, 1.0)) ac[m++] = -dx * uy + dy * ux;
        }
        double mid = 0;
        if (m >= 20) { qsort(ac, (size_t)m, sizeof *ac, cmp_dbl); mid = 0.5 * (ac[(int)(0.02 * (m - 1))] + ac[(int)(0.98 * (m - 1))]); }
        out[k][0] = seg[0] + tk * uy + mid * ux; out[k][1] = seg[1] + tk * ux - mid * uy;
    }
    free(ac);
}

void umb_stadium(const double a[2], const double b[2], double y, double x, double *d, double *s) {
    const double ey = b[0] - a[0], ex = b[1] - a[1], len = hypot(ey, ex);
    if (!(len > 1e-9)) {
        *d = hypot(y - a[0], x - a[1]);
        double th = atan2(y - a[0], x - a[1]); if (th < 0) th += 2 * M_PI;
        *s = th / (2 * M_PI); if (*s >= 1) *s -= 1;
        return;
    }
    const double ux = ex / len, uy = ey / len, px = x - a[1], py = y - a[0];
    const double t = px * ux + py * uy, cr = ux * py - uy * px;   /* along u from a; across (+: left, n = u rotated +90 deg) */
    double dist, arc;
    if (t >= len) {   /* b's cap */
        const double fx = t - len; dist = hypot(fx, cr);
        const double ph = atan2(cr, fx);
        arc = ph >= 0 ? dist * ph : 2 * len + 2 * M_PI * dist + dist * ph;
    } else if (t <= 0) {   /* a's cap */
        dist = hypot(t, cr);
        double ph = atan2(cr, t); if (ph < 0) ph += 2 * M_PI;   /* [pi / 2, 3 pi / 2] */
        arc = dist * 0.5 * M_PI + len + dist * (ph - 0.5 * M_PI);
    } else {
        dist = fabs(cr);
        arc = cr >= 0 ? dist * 0.5 * M_PI + (len - t) : dist * 1.5 * M_PI + len + t;
    }
    const double per = 2 * len + 2 * M_PI * dist;
    *d = dist; *s = per > 0 ? arc / per : 0; if (*s >= 1) *s -= 1; if (*s < 0) *s += 1;
}

void umb_stadium_poly(const double (*v)[2], int nv, double y, double x, double *d, double *s) {
    if (nv <= 2) { umb_stadium(v[0], v[nv > 1 ? 1 : 0], y, x, d, s); return; }
    double best = INFINITY, q = 0, cum = 0, cr = 0; int bk = 0; double bt = 0, Lt = 0;
    for (int k = 0; k + 1 < nv; k++) Lt += hypot(v[k + 1][0] - v[k][0], v[k + 1][1] - v[k][1]);
    if (!(Lt > 1e-9)) { umb_stadium(v[0], v[0], y, x, d, s); return; }
    for (int k = 0; k + 1 < nv; k++) {   /* the nearest point: edge k, parameter t (unclamped kept for the caps) */
        const double ey = v[k + 1][0] - v[k][0], ex = v[k + 1][1] - v[k][1], l2 = ey * ey + ex * ex, len = sqrt(l2);
        const double t = l2 > 0 ? ((y - v[k][0]) * ey + (x - v[k][1]) * ex) / l2 : 0, tc = t < 0 ? 0 : t > 1 ? 1 : t;
        const double dd = hypot(y - v[k][0] - tc * ey, x - v[k][1] - tc * ex);
        if (dd < best - 1e-12) { best = dd; bk = k; bt = t; q = cum + tc * len; }
        cum += len;
    }
    /* the caps: beyond the first vertex along edge 0, beyond the last along the last edge */
    if (bk == 0 && bt <= 0) { const double a2[2] = {v[0][0], v[0][1]}, b2[2] = {v[0][0] + (v[1][0] - v[0][0]) / hypot(v[1][0] - v[0][0], v[1][1] - v[0][1]) * Lt, v[0][1] + (v[1][1] - v[0][1]) / hypot(v[1][0] - v[0][0], v[1][1] - v[0][1]) * Lt};
        umb_stadium(a2, b2, y, x, d, s); return; }
    if (bk == nv - 2 && bt >= 1) { const double e0 = v[nv - 1][0] - v[nv - 2][0], e1 = v[nv - 1][1] - v[nv - 2][1], el = hypot(e0, e1);
        const double b2[2] = {v[nv - 1][0], v[nv - 1][1]}, a2[2] = {b2[0] - e0 / el * Lt, b2[1] - e1 / el * Lt};
        umb_stadium(a2, b2, y, x, d, s); return; }
    /* a side: the local tangent (at a vertex the mean of its two edges) decides left / right */
    double ty = v[bk + 1][0] - v[bk][0], tx = v[bk + 1][1] - v[bk][1];
    if (bt >= 1 && bk + 2 < nv) { ty += v[bk + 2][0] - v[bk + 1][0]; tx += v[bk + 2][1] - v[bk + 1][1]; }
    if (bt <= 0 && bk > 0) { ty += v[bk][0] - v[bk - 1][0]; tx += v[bk][1] - v[bk - 1][1]; }
    const double tl = hypot(ty, tx); ty /= tl; tx /= tl;
    const double py = y - (v[bk][0] + fmin(fmax(bt, 0), 1) * (v[bk + 1][0] - v[bk][0])), px = x - (v[bk][1] + fmin(fmax(bt, 0), 1) * (v[bk + 1][1] - v[bk][1]));
    cr = tx * py - ty * px;
    /* the along position: a soft minimum over the edges' projections (weights exp(-(d_k - d) / tau), tau = 0.05 d + 1)
       instead of the nearest edge's alone: inside a bend the nearest edge switches and its projection jumps by ~2 d tan(angle / 2)
       (20 deg, d 70: 0.03 of a turn); the soft minimum spreads that over a ~tau band, so s stays continuous */
    { const double tau = 0.05 * best + 1; double sw = 0, sq = 0, c2 = 0;
      for (int k = 0; k + 1 < nv; k++) {
          const double ey = v[k + 1][0] - v[k][0], ex = v[k + 1][1] - v[k][1], l2 = ey * ey + ex * ex, len = sqrt(l2);
          const double t = l2 > 0 ? ((y - v[k][0]) * ey + (x - v[k][1]) * ex) / l2 : 0, tc = t < 0 ? 0 : t > 1 ? 1 : t;
          /* weight by the clamped distance, position by the unclamped projection (collinear edges then agree exactly) */
          const double w = exp(-(hypot(y - v[k][0] - tc * ey, x - v[k][1] - tc * ex) - best) / tau); sw += w; sq += w * (c2 + t * len); c2 += len;
      }
      q = sq / sw; }
    const double dist = best, arc = cr >= 0 ? dist * 0.5 * M_PI + (Lt - q) : dist * 1.5 * M_PI + Lt + q, per = 2 * Lt + 2 * M_PI * dist;
    *d = dist; *s = arc / per; if (*s >= 1) *s -= 1; if (*s < 0) *s += 1;
}

/* ---- CT slice -> points (2-D structure tensor) ---- */
static void blur(const float *src, float *dst, float *tmp, int H, int W, double sig) {   /* separable Gaussian, clamped edges */
    if (sig <= 0) { memcpy(dst, src, (size_t)H * W * sizeof *dst); return; }
    const int r = (int)ceil(3 * sig); float k[64]; double ks = 0;
    const int rr = r > 31 ? 31 : r;
    for (int i = -rr; i <= rr; i++) { k[i + rr] = (float)exp(-0.5 * i * i / (sig * sig)); ks += k[i + rr]; }
    for (int i = 0; i <= 2 * rr; i++) k[i] = (float)(k[i] / ks);
    for (int y = 0; y < H; y++) {
        const float *s = src + (size_t)y * W; float *t = tmp + (size_t)y * W;
        for (int x = 0; x < W; x++) { float a = 0; for (int i = -rr; i <= rr; i++) { int xx = x + i; xx = xx < 0 ? 0 : xx >= W ? W - 1 : xx; a += k[i + rr] * s[xx]; } t[x] = a; }
    }
    for (int y = 0; y < H; y++) {
        float *d = dst + (size_t)y * W;
        for (int x = 0; x < W; x++) d[x] = 0;
        for (int i = -rr; i <= rr; i++) {
            int yy = y + i; yy = yy < 0 ? 0 : yy >= H ? H - 1 : yy;
            const float *t = tmp + (size_t)yy * W, kk = k[i + rr];
            for (int x = 0; x < W; x++) d[x] += kk * t[x];
        }
    }
}

int umb_ct_points(const float *img, int H, int W, int s, double thr, double sig_d, double sig_t, int stride, double min_coh,
                  umb_pt **out, double cen[2], long long *ncen) {
    *out = nullptr; cen[0] = cen[1] = NAN; *ncen = 0;
    const size_t np = (size_t)H * W;
    float *buf = malloc(np * 5 * sizeof *buf);
    if (!buf) return -1;
    float *is = buf, *tmp = buf + np, *jxx = buf + 2 * np, *jxy = buf + 3 * np, *jyy = buf + 4 * np;
    const double off = (s - 1) / 2.0;
    double cy = 0, cx = 0; long long k = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (img[(size_t)y * W + x] > thr) { cy += y; cx += x; k++; }
    *ncen = k;
    if (k) { cen[0] = cy / k * s + off; cen[1] = cx / k * s + off; }
    blur(img, is, tmp, H, W, sig_d);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const size_t i = (size_t)y * W + x;
        const float gx = 0.5f * (is[(size_t)y * W + (x + 1 < W ? x + 1 : x)] - is[(size_t)y * W + (x > 0 ? x - 1 : x)]);
        const float gy = 0.5f * (is[(size_t)(y + 1 < H ? y + 1 : y) * W + x] - is[(size_t)(y > 0 ? y - 1 : y) * W + x]);
        jxx[i] = gx * gx; jxy[i] = gx * gy; jyy[i] = gy * gy;
    }
    blur(jxx, is, tmp, H, W, sig_t); memcpy(jxx, is, np * sizeof *is);
    blur(jxy, is, tmp, H, W, sig_t); memcpy(jxy, is, np * sizeof *is);
    blur(jyy, is, tmp, H, W, sig_t); memcpy(jyy, is, np * sizeof *is);
    if (stride < 1) stride = 1;
    const size_t cap = ((size_t)(H + stride - 1) / stride) * ((size_t)(W + stride - 1) / stride);
    umb_pt *p = malloc((cap ? cap : 1) * sizeof *p);
    if (!p) { free(buf); return -1; }
    int n = 0;
    for (int y = stride / 2; y < H; y += stride) for (int x = stride / 2; x < W; x += stride) {
        const size_t i = (size_t)y * W + x;
        if (!(img[i] > thr)) continue;
        const double a = jxx[i], b = jxy[i], c = jyy[i], tr = a + c;
        if (!(tr > 1e-12)) continue;
        const double coh = sqrt((a - c) * (a - c) + 4 * b * b) / tr;
        if (coh < min_coh) continue;
        const double t = 0.5 * atan2(2 * b, a - c);
        p[n++] = (umb_pt){.y = y * (double)s + off, .x = x * (double)s + off, .ny = sin(t), .nx = cos(t), .w = coh};
    }
    free(buf);
    *out = p;
    return n;
}

/* ---- along z (villa fit_umbilicus_along_z) ---- */
static double tricube(double u) { u = fmin(fabs(u), 1.0); const double t = 1 - u * u * u; return t * t * t; }
typedef struct { double z, y, x; } zyx;
static int cmp_zyx(const void *a, const void *b) { const double p = ((const zyx *)a)->z, q = ((const zyx *)b)->z; return (p > q) - (p < q); }
static int local_linear(const zyx *e, const double *w, int n, double z0, double hw, double out[2]) {
    int lo = 0, hi = n; while (lo < hi) { const int m = (lo + hi) / 2; if (e[m].z < z0 - hw) lo = m + 1; else hi = m; }
    double sw = 0, swz = 0, swy = 0, swx = 0; int cnt = 0, e1 = lo;
    for (; e1 < n && e[e1].z <= z0 + hw; e1++) {
        const double k = tricube((e[e1].z - z0) / hw) * w[e1];
        if (k > 0) cnt++;
        sw += k; swz += k * e[e1].z; swy += k * e[e1].y; swx += k * e[e1].x;
    }
    if (cnt < 3 || sw <= 0) return 0;
    const double zm = swz / sw, ym = swy / sw, xm = swx / sw;
    double szz = 0, szy = 0, szx = 0;
    for (int i = lo; i < e1; i++) {
        const double k = tricube((e[i].z - z0) / hw) * w[i], dz = e[i].z - zm;
        szz += k * dz * dz; szy += k * dz * (e[i].y - ym); szx += k * dz * (e[i].x - xm);
    }
    if (szz <= 1e-12 * fmax(1.0, sw)) return 0;
    out[0] = ym + szy / szz * (z0 - zm); out[1] = xm + szx / szz * (z0 - zm);
    return 1;
}

int umb_zfit(const double *z, const double *y, const double *x, int n, const double *qz, int nq, double hw, int iters,
             double *oy, double *ox, int *nfall) {
    if (nfall) *nfall = 0;
    for (int q = 0; q < nq; q++) oy[q] = ox[q] = NAN;
    if (n <= 0 || !(hw > 0)) return 0;
    zyx *e = malloc((size_t)n * sizeof *e); double *rw = malloc((size_t)n * 3 * sizeof *rw), *res = rw + n, *fd = res + n;
    if (!e || !rw) { free(e); free(rw); return -1; }
    for (int i = 0; i < n; i++) { e[i] = (zyx){z[i], y[i], x[i]}; rw[i] = 1; }
    qsort(e, (size_t)n, sizeof *e, cmp_zyx);   /* (villa stable_sort; ties among equal z only reorder equal-weight terms) */
    for (int it = 0; it < iters; it++) {
        int nf = 0;
        for (int i = 0; i < n; i++) {
            double f[2];
            if (local_linear(e, rw, n, e[i].z, hw, f)) { res[i] = hypot(e[i].y - f[0], e[i].x - f[1]); fd[nf++] = res[i]; } else res[i] = NAN;
        }
        const double s = nf ? median_of(fd, nf) : 0;
        if (!(s > 0)) break;
        for (int i = 0; i < n; i++) { if (isnan(res[i])) continue; const double u = fmin(res[i] / (6 * s), 1.0); rw[i] = (1 - u * u) * (1 - u * u); }
    }
    for (int q = 0; q < nq; q++) {
        double f[2];
        if (local_linear(e, rw, n, qz[q], hw, f)) { oy[q] = f[0]; ox[q] = f[1]; continue; }
        int m = 0; for (int i = 0; i < n; i++) if (e[i].z == qz[q]) { fd[m] = e[i].y; res[m++] = e[i].x; }
        if (m) { oy[q] = median_of(fd, m); ox[q] = median_of(res, m); if (nfall) (*nfall)++; }
    }
    free(e); free(rw);
    return 0;
}

/* ---- axis files: control_points [{z, y, x[, core]}], linear in z, clamped at the ends (sources.c axis_at) ---- */
static char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb"); if (!f) return nullptr;
    fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *t = n >= 0 ? malloc((size_t)n + 1) : nullptr;
    if (!t || fread(t, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(t); return nullptr; }
    fclose(f); t[n] = 0; *len = (size_t)n; return t;
}
enum { UMB_MAXV = 64 };
typedef struct { double z, y, x; int nv; double v[UMB_MAXV][2]; } zyxc;
static int cmp_zyxc(const void *a, const void *b) { const double p = ((const zyxc *)a)->z, q = ((const zyxc *)b)->z; return (p > q) - (p < q); }
int umb_axis_load(umb_axis *a, const char *path) {
    memset(a, 0, sizeof *a);
    size_t len; char *t = slurp(path, &len); if (!t) return -1;
    json *j = json_parse(t, len); free(t);
    const json *cp = json_get(j, "control_points");
    if (!cp || !cp->n) { json_free(j); return -1; }
    zyxc *e = calloc(cp->n, sizeof *e); int nv = 1;
    for (size_t i = 0; i < cp->n; i++) {
        const json *p = json_at(cp, i), *c = json_get(p, "core");
        e[i].z = json_num(json_get(p, "z"), 0); e[i].y = json_num(json_get(p, "y"), 0); e[i].x = json_num(json_get(p, "x"), 0);
        e[i].nv = c && c->n >= 2 ? (int)(c->n < UMB_MAXV ? c->n : UMB_MAXV) : 0;
        for (int k = 0; k < e[i].nv; k++) { const json *q = json_at(c, (size_t)k); e[i].v[k][0] = json_num(json_at(q, 0), e[i].y); e[i].v[k][1] = json_num(json_at(q, 1), e[i].x); }
        if (e[i].nv > nv) nv = e[i].nv;
    }
    json_mark_read(j);
    qsort(e, cp->n, sizeof *e, cmp_zyxc);
    const size_t n = cp->n;
    a->n = (int)n; a->nv = nv; a->has_core = nv >= 2;
    a->z = malloc((3 + 2 * (size_t)nv) * n * sizeof(double)); a->y = a->z + n; a->x = a->y + n; a->cv = a->x + n;
    for (size_t i = 0; i < n; i++) {
        a->z[i] = e[i].z; a->y[i] = e[i].y; a->x[i] = e[i].x;
        for (int k = 0; k < nv; k++) {
            double *o = a->cv + ((size_t)i * nv + k) * 2;
            if (e[i].nv < 2) { o[0] = e[i].y; o[1] = e[i].x; continue; }
            const double u = nv > 1 ? (double)k * (e[i].nv - 1) / (nv - 1) : 0; const int k0 = (int)fmin(floor(u), e[i].nv - 2); const double f = u - k0;
            o[0] = e[i].v[k0][0] + f * (e[i].v[k0 + 1][0] - e[i].v[k0][0]); o[1] = e[i].v[k0][1] + f * (e[i].v[k0 + 1][1] - e[i].v[k0][1]);
        }
    }
    free(e); json_free(j);
    return 0;
}
void umb_axis_free(umb_axis *a) { free(a->z); memset(a, 0, sizeof *a); }
static void ax_seg(const umb_axis *a, double z, int *lo, int *hi, double *t) {
    if (z <= a->z[0]) { *lo = *hi = 0; *t = 0; return; }
    if (z >= a->z[a->n - 1]) { *lo = *hi = a->n - 1; *t = 0; return; }
    int l = 0, h = a->n - 1; while (h - l > 1) { const int m = (l + h) / 2; if (a->z[m] <= z) l = m; else h = m; }
    *lo = l; *hi = h; *t = a->z[h] > a->z[l] ? (z - a->z[l]) / (a->z[h] - a->z[l]) : 0;
}
void umb_axis_at(const umb_axis *a, double z, double *y, double *x) {
    int l, h; double t; ax_seg(a, z, &l, &h, &t);
    *y = a->y[l] + t * (a->y[h] - a->y[l]); *x = a->x[l] + t * (a->x[h] - a->x[l]);
}
void umb_core_poly_at(const umb_axis *a, double z, double (*v)[2]) {
    int l, h; double t; ax_seg(a, z, &l, &h, &t);
    for (int k = 0; k < a->nv; k++) for (int d = 0; d < 2; d++) {
        const double p = a->cv[((size_t)l * a->nv + k) * 2 + d], q = a->cv[((size_t)h * a->nv + k) * 2 + d]; v[k][d] = p + t * (q - p);
    }
}
void umb_core_at(const umb_axis *a, double z, double pa[2], double pb[2]) {
    double (*v)[2] = malloc((size_t)a->nv * sizeof *v); umb_core_poly_at(a, z, v);
    pa[0] = v[0][0]; pa[1] = v[0][1]; pb[0] = v[a->nv - 1][0]; pb[1] = v[a->nv - 1][1]; free(v);
}
#define ax_load umb_axis_load
#define ax_at umb_axis_at
/* distance stats (mm) of the points (z, y, x)[n] against the reference axis, over the points inside the reference's z range */
static int dist_stats(const umb_axis *ref, const double *z, const double *y, const double *x, int n, double um0, double st[4]) {
    double *d = malloc((size_t)(n > 0 ? n : 1) * sizeof *d); int m = 0;
    for (int i = 0; i < n; i++) {
        if (isnan(y[i]) || isnan(x[i]) || z[i] < ref->z[0] || z[i] > ref->z[ref->n - 1]) continue;
        double ry, rx; ax_at(ref, z[i], &ry, &rx); d[m++] = hypot(y[i] - ry, x[i] - rx) * um0 / 1000.0;
    }
    st[0] = m;
    if (!m) { st[1] = st[2] = st[3] = NAN; free(d); return 0; }
    qsort(d, (size_t)m, sizeof *d, cmp_dbl);
    st[1] = m % 2 ? d[m / 2] : 0.5 * (d[m / 2 - 1] + d[m / 2]);
    st[2] = d[(int)fmin(m - 1, ceil(0.9 * m) - 1)];
    st[3] = d[m - 1];
    free(d);
    return m;
}

/* ufsm axis-diff A.json B.json --um0 U [--dz 64] [--z0 Z --z1 Z]: per-z distance of axis A from axis B (both level-0 voxels), sampled every
   dz level-0 voxels over the common z range of their control points (no extrapolation): median / p90 / max in mm */
int cmd_axis_diff(int argc, char **argv) {
    if (argc < 4 || !opt(argc, argv, "--um0", nullptr)) {
        fprintf(stderr, "usage: ufsm axis-diff A.json B.json --um0 UM [--dz 64] [--z0 Z --z1 Z]   per-z distance A vs B in mm (median, p90, max)\n");
        return 2;
    }
    umb_axis a, b;
    if (ax_load(&a, argv[2])) { fprintf(stderr, "axis-diff: cannot load %s\n", argv[2]); return 1; }
    if (ax_load(&b, argv[3])) { fprintf(stderr, "axis-diff: cannot load %s\n", argv[3]); return 1; }
    const double um0 = opt_atof("--um0", opt(argc, argv, "--um0", "0")), dz = opt_atof("--dz", opt(argc, argv, "--dz", "64"));
    double z0 = fmax(a.z[0], b.z[0]), z1 = fmin(a.z[a.n - 1], b.z[b.n - 1]);
    if (opt(argc, argv, "--z0", nullptr)) z0 = fmax(z0, opt_atof("--z0", opt(argc, argv, "--z0", "0")));
    if (opt(argc, argv, "--z1", nullptr)) z1 = fmin(z1, opt_atof("--z1", opt(argc, argv, "--z1", "0")));
    if (!(um0 > 0) || !(dz > 0) || !(z1 >= z0)) { fprintf(stderr, "axis-diff: no common z range (%.0f..%.0f) or bad --um0 / --dz\n", z0, z1); return 1; }
    const int n = (int)floor((z1 - z0) / dz) + 1;
    double *z = malloc((size_t)n * 3 * sizeof *z), *y = z + n, *x = y + n;
    for (int i = 0; i < n; i++) { z[i] = z0 + i * dz; ax_at(&a, z[i], &y[i], &x[i]); }
    double st[4]; dist_stats(&b, z, y, x, n, um0, st);
    printf("axis-diff %s vs %s: z %.0f..%.0f, %d samples: median %.3f mm, p90 %.3f mm, max %.3f mm\n", argv[2], argv[3], z0, z1, (int)st[0], st[1], st[2], st[3]);
    free(z); umb_axis_free(&a); umb_axis_free(&b);
    return 0;
}

/* ---- ufsm umbilicus ---- */
typedef struct {
    double z;                   /* level-0 */
    int r0, r1;                 /* input rows (level-L CT rows or field rows) [r0, r1) */
    umb_pt *p; int n;
    double cen[2]; long long ncen;
    double est[2], score; int ok, inside;
    double seg[4]; int segok;   /* --core: the segment fit (cy, cx, theta, L) */
} umb_slice;

typedef struct {   /* one input row span shared by the slices of a chunk row */
    int src;                    /* 0 CT, 1 fields */
    const uint8_t *buf[4]; int r0, H, W;   /* CT: buf[0]; fields: t1 t2 t5 w */
    int s; double thr, sig_d, sig_t, min_coh; int stride;   /* CT */
    double org[3], h, f; int pool;   /* fields: origin (native), cell edge (native), native -> level-0 factor, pooling */
    umb_slice *sl; const umb_cfg *cfg; uint64_t seed; int core;
} umb_job;

static int slice_points(const umb_job *J, umb_slice *S) {
    const int nr = S->r1 - S->r0; const size_t pl = (size_t)J->H * J->W;
    if (J->src == 0) {
        float *img = calloc(pl, sizeof *img);
        if (!img) return -1;
        for (int r = S->r0; r < S->r1; r++) { const uint8_t *b = J->buf[0] + (size_t)(r - J->r0) * pl; for (size_t i = 0; i < pl; i++) img[i] += b[i]; }
        for (size_t i = 0; i < pl; i++) img[i] /= (float)nr;
        const int n = umb_ct_points(img, J->H, J->W, J->s, J->thr, J->sig_d, J->sig_t, J->stride, J->min_coh, &S->p, S->cen, &S->ncen);
        free(img);
        if (n < 0) return -1;
        S->n = n;
        return 0;
    }
    /* fields: per pool x pool cells (all rows of the slice) the in-plane 2 x 2 block of the mean n n^T, weighted by w */
    const int P = J->pool, Hp = (J->H + P - 1) / P, Wp = (J->W + P - 1) / P;
    S->p = malloc((size_t)Hp * Wp * sizeof *S->p);
    if (!S->p) return -1;
    double cy = 0, cx = 0; long long kc = 0; int n = 0;
    for (int by = 0; by < Hp; by++) for (int bx = 0; bx < Wp; bx++) {
        double A = 0, B = 0, C = 0, Wt = 0; int cells = 0;
        for (int r = S->r0; r < S->r1; r++) {
            const size_t ro = (size_t)(r - J->r0) * pl;
            for (int yy = by * P; yy < by * P + P && yy < J->H; yy++) for (int xx = bx * P; xx < bx * P + P && xx < J->W; xx++) {
                const size_t i = ro + (size_t)yy * J->W + xx; const double w = J->buf[3][i] / 255.0;
                cells++;
                if (w <= 0) continue;
                A += w * J->buf[0][i] / 255.0; C += w * J->buf[1][i] / 255.0; B += w * (J->buf[2][i] / 255.0 - 0.5); Wt += w;
            }
        }
        if (!(Wt > 0)) continue;
        const double y0 = (J->org[1] + J->h * (by * P + 0.5 * P)) * J->f, x0 = (J->org[2] + J->h * (bx * P + 0.5 * P)) * J->f;
        cy += y0; cx += x0; kc++;
        const double ht = 0.5 * (A + C), rr = hypot(0.5 * (C - A), B), l1 = ht + rr, l2 = ht - rr;   /* (x, y): Jxx = C, Jyy = A, Jxy = B */
        if (!(l1 - l2 > 0) || (l1 - l2) / (l1 + l2) < J->min_coh) continue;
        const double t = 0.5 * atan2(2 * B, C - A);
        S->p[n++] = (umb_pt){.y = y0, .x = x0, .ny = sin(t), .nx = cos(t), .w = (l1 - l2) / cells};
    }
    S->n = n; S->ncen = kc;
    if (kc) { S->cen[0] = cy / kc; S->cen[1] = cx / kc; }
    return 0;
}

typedef struct { umb_job *J; umb_slice *s; int n; atomic_int next, fail; int phase; } umb_pool;
static void *umb_worker(void *arg) {
    umb_pool *P = arg;
    for (int i; (i = atomic_fetch_add(&P->next, 1)) < P->n;) {
        umb_slice *S = &P->s[i];
        if (P->phase == 0) { if (slice_points(P->J, S)) atomic_fetch_add(&P->fail, 1); continue; }
        S->ok = umb_estimate(S->p, S->n, P->J->cfg, P->J->seed + (uint64_t)llround(S->z), S->est, &S->score, &S->inside) == 0;
        if (P->J->core && S->ok && S->inside) { double sc; S->segok = umb_segment(S->p, S->n, P->J->cfg, P->J->seed + (uint64_t)llround(S->z), S->est, S->seg, &sc) == 0; }
    }
    return nullptr;
}
static int umb_run(umb_job *J, umb_slice *s, int n, int nt, int phase) {
    umb_pool P = {.J = J, .s = s, .n = n, .phase = phase}; atomic_init(&P.next, 0); atomic_init(&P.fail, 0);
    if (nt < 1) nt = 1;
    pthread_t th[64]; int nth = nt > 64 ? 64 : nt;
    for (int t = 1; t < nth; t++) pthread_create(&th[t], nullptr, umb_worker, &P);
    umb_worker(&P);
    for (int t = 1; t < nth; t++) pthread_join(th[t], nullptr);
    return atomic_load(&P.fail);
}

static void usage_umb(void) {
    fprintf(stderr,
        "usage: ufsm umbilicus OUT.json --um0 UM (--ct-root ROOT --ct-key KEY --level L | --fields DIR) [options]\n"
        "  the umbilicus by sheet-normal voting (villa vc_gen_umbilicus port): per xy slice the point the in-plane sheet normals point away\n"
        "  from, then a robust LOWESS along z. Output: umbilicus json (control_points z, y, x in level-0 voxels of a UM um scan).\n"
        "  --um0 UM          level-0 voxel size of the scan the axis refers to (um; required: sets the mm parameters and the fields' scale)\n"
        "  --ct-root/--ct-key/--level   CT input: the 2-D structure tensor of each slice at level L (auto: finest existing >= 18 um) (--sigma 1 --tsigma 3 px, --stride 4,\n"
        "                    --thr 0: CT > thr is material, --min-coh 0.2)\n"
        "  --fields DIR      fit-field input (zarr planes t1 t2 t5 w; fields.json um / origin / h): the in-plane n n^T pooled --pool 4 cells\n"
        "  --dz-mm 1         slice spacing; --rows 4: input rows averaged per slice; --z0 / --z1 level-0 range\n"
        "  --zfit-mm 4.7     LOWESS half width (villa's measured 4.7 mm; 0: each slice's own estimate)\n"
        "  --uncrush 1.5     villa un-crush beta (their measured setting; vs 0: lower median on 1667 / P4 / Paris3 and 1203's clear core, DESIGN 11-27); --samples 10000 --cands 1000 --near-mm 0.94 --seed 1\n"
        "  --min-pts 200     slices with fewer points are skipped (reported); --threads 6; --csv FILE per-slice table\n"
        "  --ref AXIS.json   also report the per-z distance (mm) of the fitted, raw and CT-centroid axes from AXIS\n"
        "  --core 1          flattened scrolls: also fit the collapsed core per slice (umb_segment started at the vote, then its 9-vertex\n"
        "                    midline umb_midline) and write it per control point as \"core\": [[y, x] x 9] (LOWESS along z vertex by vertex);\n"
        "                    the point (y, x) is then the middle vertex, the vote's own point stays in vote_y / vote_x\n");
}

int cmd_umbilicus(int argc, char **argv) {
    const char *out = argc > 2 && argv[2][0] != '-' ? argv[2] : nullptr;
    const char *ctroot = opt(argc, argv, "--ct-root", nullptr), *ctkey = opt(argc, argv, "--ct-key", nullptr), *fdir = opt(argc, argv, "--fields", nullptr);
    const double um0 = opt_atof("--um0", opt(argc, argv, "--um0", "0"));
    if (!out || !(um0 > 0) || (!fdir && !(ctroot && ctkey)) || (fdir && ctroot)) { usage_umb(); return 2; }
    const double v = 1000.0 / um0;   /* level-0 voxels per mm */
    umb_cfg cfg; umb_cfg_default(&cfg, um0);
    cfg.nsamp = opt_atoi("--samples", opt(argc, argv, "--samples", "10000"));
    cfg.ncand = opt_atoi("--cands", opt(argc, argv, "--cands", "1000"));
    cfg.near = opt_atof("--near-mm", opt(argc, argv, "--near-mm", "0.94")) * v;
    cfg.uncrush = opt_atof("--uncrush", opt(argc, argv, "--uncrush", "1.5"));
    if (!(cfg.uncrush >= 0 && cfg.uncrush <= 4)) { fprintf(stderr, "umbilicus: --uncrush must be in [0, 4]\n"); return 2; }
    const double dz = opt_atof("--dz-mm", opt(argc, argv, "--dz-mm", "1")) * v, zfit = opt_atof("--zfit-mm", opt(argc, argv, "--zfit-mm", "4.7")) * v;
    const int rows = opt_atoi("--rows", opt(argc, argv, "--rows", "4")), nt = opt_atoi("--threads", opt(argc, argv, "--threads", "6"));
    const int min_pts = opt_atoi("--min-pts", opt(argc, argv, "--min-pts", "200"));
    const uint64_t seed = (uint64_t)opt_atoll("--seed", opt(argc, argv, "--seed", "1"));
    const int core = opt_atoi("--core", opt(argc, argv, "--core", "0"));
    if (!(dz > 0) || rows < 1 || !(zfit >= 0)) { fprintf(stderr, "umbilicus: bad --dz-mm / --rows / --zfit-mm\n"); return 2; }
    umb_job J = {.cfg = &cfg, .seed = seed, .core = core};
    J.thr = opt_atof("--thr", opt(argc, argv, "--thr", "0"));
    J.min_coh = opt_atof("--min-coh", opt(argc, argv, "--min-coh", "0.2"));
    J.sig_d = opt_atof("--sigma", opt(argc, argv, "--sigma", "1"));
    J.sig_t = opt_atof("--tsigma", opt(argc, argv, "--tsigma", "3"));
    J.stride = opt_atoi("--stride", opt(argc, argv, "--stride", "4"));
    J.pool = opt_atoi("--pool", opt(argc, argv, "--pool", "4"));
    if (J.pool < 1) J.pool = 1;
    store *st = nullptr; z3 *za[4] = {nullptr};
    int64_t Z, H, W, chunk; double zscale;   /* rows -> level-0 z: row r is centred at zoff0 + (r + 0.5) * zscale */
    double zoff0 = 0; long long fzoff[3] = {0, 0, 0};
    char src_desc[1400];
    if (ctroot) {
        const char *lv = opt(argc, argv, "--level", nullptr);
        int L = lv && strcmp(lv, "auto") ? opt_atoi("--level", lv) : -1;
        if (!lv || (strcmp(lv, "auto") && (L < 0 || L > 9))) { fprintf(stderr, "umbilicus: --level L (or auto) required with --ct-root\n"); return 2; }
        char k[1200];
        if (!(st = store_open(ctroot))) { fprintf(stderr, "umbilicus: cannot open %s\n", ctroot); return 1; }
        if (L < 0) {   /* auto: the finest existing level of >= 18 um voxels (the 11-27 runs: 2.4 um L3, 9.362 um L2 as L1 is absent) */
            for (int l = 0; l <= 9 && !za[0]; l++) {
                if (um0 * (1 << l) < 18) continue;
                snprintf(k, sizeof k, "%s/%d", ctkey, l);
                if ((za[0] = z3_open(st, k, opt(argc, argv, "--cache", nullptr)))) L = l;
            }
            if (!za[0]) { fprintf(stderr, "umbilicus: --level auto: no level of >= 18 um voxels under %s %s\n", ctroot, ctkey); return 1; }
            fprintf(stderr, "umbilicus: --level auto -> level %d (%.2f um voxels)\n", L, um0 * (1 << L));
        } else {
            snprintf(k, sizeof k, "%s/%d", ctkey, L);
            if (!(za[0] = z3_open(st, k, opt(argc, argv, "--cache", nullptr)))) { fprintf(stderr, "umbilicus: cannot open %s %s: %s\n", ctroot, k, z3_error()); return 1; }
        }
        const z3_meta *m = z3_meta_of(za[0]);
        Z = m->shape[0]; H = m->shape[1]; W = m->shape[2]; chunk = m->chunk[0] > 0 ? m->chunk[0] : 128;
        J.src = 0; J.s = 1 << L; zscale = J.s; zoff0 = -0.5;
        snprintf(src_desc, sizeof src_desc, "CT %s %s level %d (2-D structure tensor, sigma %.2f / %.2f px, stride %d, min coherence %.2f)", ctroot, ctkey, L, J.sig_d, J.sig_t, J.stride, J.min_coh);
    } else {
        char p[1400]; snprintf(p, sizeof p, "%s/fields.json", fdir);
        size_t len; char *t = slurp(p, &len); json *j = t ? json_parse(t, len) : nullptr; free(t);
        if (!j) { fprintf(stderr, "umbilicus: cannot read %s\n", p); return 1; }
        if (strcmp(json_str(json_get(j, "format"), "raw"), "zarr")) { fprintf(stderr, "umbilicus: %s: only zarr fit fields are read\n", p); json_free(j); return 1; }
        const double fum = json_num(json_get(j, "um"), 0);
        if (!(fum > 0)) { fprintf(stderr, "umbilicus: %s has no \"um\"\n", p); json_free(j); return 1; }
        J.h = json_num(json_get(j, "h"), 0); J.f = fum / um0;
        for (int d = 0; d < 3; d++) { J.org[d] = json_num(json_at(json_get(j, "origin"), d), 0); fzoff[d] = (long long)json_num(json_at(json_get(j, "zarr_offset"), d), 0); }
        Z = (int64_t)json_num(json_at(json_get(j, "shape"), 0), 0); H = (int64_t)json_num(json_at(json_get(j, "shape"), 1), 0); W = (int64_t)json_num(json_at(json_get(j, "shape"), 2), 0);
        json_mark_read(j); json_free(j);
        if (!(J.h > 0) || Z <= 0) { fprintf(stderr, "umbilicus: %s: bad h / shape\n", p); return 1; }
        const char *nm[4] = {"t1", "t2", "t5", "w"};
        if (!(st = store_open(fdir))) { fprintf(stderr, "umbilicus: cannot open %s\n", fdir); return 1; }
        for (int k = 0; k < 4; k++) if (!(za[k] = z3_open(st, nm[k], nullptr))) { fprintf(stderr, "umbilicus: %s/%s: %s\n", fdir, nm[k], z3_error()); return 1; }
        chunk = z3_meta_of(za[0])->chunk[0] > 0 ? z3_meta_of(za[0])->chunk[0] : 128;
        J.src = 1; zscale = J.h * J.f; zoff0 = J.org[0] * J.f;
        snprintf(src_desc, sizeof src_desc, "fit fields %s (%.3f um, h %g; in-plane n n^T pooled %d cells, min coherence %.2f)", fdir, fum, J.h, J.pool, J.min_coh);
    }
    J.H = (int)H; J.W = (int)W;
    /* slices: level-0 z every dz from z0 + dz / 2, each the mean of `rows` input rows around it */
    const double zlo = zoff0, zhi = zoff0 + Z * zscale;
    double z0 = fmax(zlo, opt_atof("--z0", opt(argc, argv, "--z0", "-1e18"))), z1 = fmin(zhi, opt_atof("--z1", opt(argc, argv, "--z1", "1e18")));
    const int ns = z1 > z0 ? (int)floor((z1 - z0) / dz) : 0;
    if (ns < 1) { fprintf(stderr, "umbilicus: no slices in z %.0f..%.0f (dz %.1f voxels)\n", z0, z1, dz); return 1; }
    umb_slice *sl = calloc((size_t)ns, sizeof *sl);
    for (int i = 0; i < ns; i++) {
        const double zc = z0 + (i + 0.5) * dz;
        int rc = (int)floor((zc - zoff0) / zscale);   /* the row holding zc */
        int r0 = rc - (rows - 1) / 2; if (r0 < 0) r0 = 0; if (r0 + rows > Z) r0 = (int)Z - rows; if (r0 < 0) r0 = 0;
        sl[i].r0 = r0; sl[i].r1 = r0 + rows > Z ? (int)Z : r0 + rows;
        sl[i].z = zoff0 + 0.5 * (sl[i].r0 + sl[i].r1) * zscale;   /* the mean of the rows' centres zoff0 + (r + 0.5) zscale */
        sl[i].cen[0] = sl[i].cen[1] = sl[i].est[0] = sl[i].est[1] = NAN;
    }
    fprintf(stderr, "umbilicus: %s\n  %d slices z %.0f..%.0f every %.1f level-0 voxels (%.2f mm), %d rows each, %d threads\n", src_desc, ns, sl[0].z, sl[ns - 1].z, dz, dz / v, rows, nt);
    /* read chunk row by chunk row: the slices whose first row lies in it, one span read */
    const double t0 = now_s(); int nfail = 0;
    for (int a = 0; a < ns;) {
        const int64_t cr = sl[a].r0 / chunk; int b = a; int lo = sl[a].r0, hi = sl[a].r1;
        while (b < ns && sl[b].r0 / chunk == cr) { if (sl[b].r1 > hi) hi = sl[b].r1; b++; }
        const size_t pl = (size_t)H * W, nr = (size_t)(hi - lo);
        uint8_t *buf = malloc(nr * pl * (J.src ? 4 : 1));
        if (!buf) { fprintf(stderr, "umbilicus: no memory for %zu rows of %lld x %lld\n", nr, (long long)H, (long long)W); return 1; }
        for (int k = 0; k < (J.src ? 4 : 1); k++) {
            const int64_t o[3] = {lo + fzoff[0], fzoff[1], fzoff[2]}, cnt[3] = {(int64_t)nr, H, W};
            if (z3_read(za[k], o, cnt, buf + k * nr * pl, nt)) { fprintf(stderr, "umbilicus: read rows %d..%d: %s\n", lo, hi, z3_error()); return 1; }
            J.buf[k] = buf + k * nr * pl;
        }
        J.r0 = lo;
        nfail += umb_run(&J, sl + a, b - a, nt, 0);
        free(buf);
        int np = 0; for (int i = a; i < b; i++) np += sl[i].n;
        fprintf(stderr, "  rows %d..%d: %d slices, %d points (%.0f s)\n", lo, hi, b - a, np, now_s() - t0);
        a = b;
    }
    for (int k = 0; k < 4; k++) z3_close(za[k]);
    if (nfail) { fprintf(stderr, "umbilicus: %d slices failed to extract (no memory)\n", nfail); return 1; }
    int nfew = 0; for (int i = 0; i < ns; i++) if (sl[i].n < min_pts) { nfew++; sl[i].n = 0; }
    umb_run(&J, sl, ns, nt, 1);
    int nok = 0, nout = 0;
    double *ez = malloc((size_t)ns * 6 * sizeof *ez), *ey = ez + ns, *ex = ey + ns, *qz = ex + ns, *fy = qz + ns, *fx = fy + ns;
    for (int i = 0; i < ns; i++) {
        qz[i] = sl[i].z;
        if (!sl[i].ok) continue;
        if (!sl[i].inside) { nout++; continue; }   /* a climb that left the section: not used by the fit (counted) */
        ez[nok] = sl[i].z; ey[nok] = sl[i].est[0]; ex[nok] = sl[i].est[1]; nok++;
    }
    fprintf(stderr, "umbilicus: %d of %d slices estimated (%.0f s); %d with < %d points skipped, %d estimates outside their section dropped\n", nok, ns, now_s() - t0, nfew, min_pts, nout);
    if (!nok) { fprintf(stderr, "umbilicus: no slice gave an estimate\n"); return 1; }
    int nfall = 0;
    if (zfit > 0) {
        umb_zfit(ez, ey, ex, nok, qz, ns, zfit, 3, fy, fx, &nfall);
        if (nfall) UFSM_DEFAULTED("umbilicus: %d slices kept their own estimate (fewer than 3 weighted estimates within +-%.1f mm)", nfall, zfit / v);
    } else for (int i = 0; i < ns; i++) { fy[i] = sl[i].ok && sl[i].inside ? sl[i].est[0] : NAN; fx[i] = sl[i].ok && sl[i].inside ? sl[i].est[1] : NAN; }
    enum { KV = 9 };   /* --core: midline vertices per slice */
    double *cbuf = nullptr, *wy = nullptr, *wx = nullptr, *ly = nullptr, *lx = nullptr;   /* ly / lx: ns x KV fitted vertices */
    if (core) {
        double *gz = cbuf = malloc((size_t)ns * (4 + 4 * KV) * sizeof *gz), *gy = gz + ns, *gx = gy + ns * KV;
        wy = gx + ns * KV; wx = wy + ns; ly = wx + ns; lx = ly + (size_t)ns * KV;
        double *ty = malloc((size_t)ns * 4 * sizeof *ty), *tx = ty + ns, *oy = tx + ns, *ox = oy + ns;
        int ng = 0; double pvy = 0, pvx = 0;
        for (int i = 0; i < ns; i++) {
            if (!sl[i].segok) continue;
            double mid[KV][2]; umb_midline(sl[i].p, sl[i].n, sl[i].seg, KV, mid);
            const double vy0 = sin(sl[i].seg[2]), vx0 = cos(sl[i].seg[2]);
            const int flip = ng && vy0 * pvy + vx0 * pvx < 0;   /* one orientation along z (the segment is unsigned) */
            pvy = flip ? -vy0 : vy0; pvx = flip ? -vx0 : vx0;
            for (int k = 0; k < KV; k++) { const int kk = flip ? KV - 1 - k : k; gy[(size_t)k * ns + ng] = mid[kk][0]; gx[(size_t)k * ns + ng] = mid[kk][1]; }
            gz[ng++] = sl[i].z;
        }
        if (!ng) { fprintf(stderr, "umbilicus: --core: no slice gave a segment\n"); return 1; }
        int nfmax = 0;
        for (int k = 0; k < KV; k++) {
            int nf = 0;
            if (zfit > 0) umb_zfit(gz, gy + (size_t)k * ns, gx + (size_t)k * ns, ng, qz, ns, zfit, 3, oy, ox, &nf);
            else for (int i = 0, m = 0; i < ns; i++) { if (m < ng && gz[m] == qz[i]) { oy[i] = gy[(size_t)k * ns + m]; ox[i] = gx[(size_t)k * ns + m]; m++; } else oy[i] = ox[i] = NAN; }
            for (int i = 0; i < ns; i++) { ly[(size_t)i * KV + k] = oy[i]; lx[(size_t)i * KV + k] = ox[i]; }
            if (nf > nfmax) nfmax = nf;
        }
        free(ty);
        if (nfmax) UFSM_DEFAULTED("umbilicus: --core: up to %d slices kept their own midline vertex (fewer than 3 weighted estimates within +-%.1f mm)", nfmax, zfit / v);
        double lm = 0; int nl = 0;
        for (int i = 0; i < ns; i++) { if (isnan(ly[(size_t)i * KV])) continue; double a = 0; for (int k = 1; k < KV; k++) a += hypot(ly[(size_t)i * KV + k] - ly[(size_t)i * KV + k - 1], lx[(size_t)i * KV + k] - lx[(size_t)i * KV + k - 1]); lm += a; nl++; }
        fprintf(stderr, "umbilicus: --core: %d slices with a core, mean fitted core length %.2f mm (%d-vertex midline)\n", ng, nl ? lm / nl / v : 0.0, KV);
        for (int i = 0; i < ns; i++) { wy[i] = fy[i]; wx[i] = fx[i]; const double cy0 = ly[(size_t)i * KV + KV / 2], cx0 = lx[(size_t)i * KV + KV / 2];
            if (!isnan(cy0) && !isnan(cx0)) { fy[i] = cy0; fx[i] = cx0; } else fy[i] = fx[i] = NAN; }
    }
    FILE *f = fopen(out, "w");
    if (!f) { fprintf(stderr, "umbilicus: cannot write %s\n", out); return 1; }
    fprintf(f, "{\"control_points\":[");
    int nw = 0, nnan = 0;
    for (int i = 0; i < ns; i++) {
        if (isnan(fy[i]) || isnan(fx[i])) { nnan++; continue; }
        json_fprintf(f, "%s{\"z\":%.1f,\"y\":%.2f,\"x\":%.2f,\"raw_y\":%.2f,\"raw_x\":%.2f,\"cen_y\":%.2f,\"cen_x\":%.2f,\"points\":%d,\"inside\":%d", nw++ ? "," : "", sl[i].z, fy[i], fx[i],
                     sl[i].ok ? sl[i].est[0] : NAN, sl[i].ok ? sl[i].est[1] : NAN, sl[i].cen[0], sl[i].cen[1], sl[i].n, sl[i].inside);
        if (core) {
            double cl = 0; for (int k = 1; k < KV; k++) cl += hypot(ly[(size_t)i * KV + k] - ly[(size_t)i * KV + k - 1], lx[(size_t)i * KV + k] - lx[(size_t)i * KV + k - 1]);
            fprintf(f, ",\"core\":[");
            for (int k = 0; k < KV; k++) json_fprintf(f, "%s[%.2f,%.2f]", k ? "," : "", ly[(size_t)i * KV + k], lx[(size_t)i * KV + k]);
            json_fprintf(f, "],\"core_len_mm\":%.3f,\"vote_y\":%.2f,\"vote_x\":%.2f,\"seg\":[%.2f,%.2f,%.4f,%.2f]", cl / v, wy[i], wx[i],
                         sl[i].segok ? sl[i].seg[0] : NAN, sl[i].segok ? sl[i].seg[1] : NAN, sl[i].segok ? sl[i].seg[2] : NAN, sl[i].segok ? sl[i].seg[3] : NAN);
        }
        fputc('}', f);
    }
    json_fprintf(f, "],\"method\":\"ufsm umbilicus: sheet-normal voting per slice (villa vc_gen_umbilicus port) + LOWESS along z\",\"source\":\"%s\","
                 "%s\"um0\":%.4f,\"dz_mm\":%.3f,\"rows\":%d,\"zfit_mm\":%.3f,\"uncrush\":%.3f,\"samples\":%d,\"cands\":%d,\"near_mm\":%.3f,\"seed\":%llu}\n",
                 src_desc, core ? "\"core\":\"umb_segment per slice, its 9-vertex midline (umb_midline) LOWESS-fitted vertex by vertex; y / x = the middle vertex\"," : "", um0, dz / v, rows, zfit / v, cfg.uncrush, cfg.nsamp, cfg.ncand, cfg.near / v, (unsigned long long)seed);
    if (fclose(f)) { fprintf(stderr, "umbilicus: write error %s\n", out); return 1; }
    if (nnan) fprintf(stderr, "umbilicus: %d slices without a fitted point (no estimate within the window) left out\n", nnan);
    fprintf(stderr, "umbilicus: %d control points -> %s\n", nw, out);
    const char *csv = opt(argc, argv, "--csv", nullptr);
    if (csv) {
        FILE *c = fopen(csv, "w");
        if (!c) { fprintf(stderr, "umbilicus: cannot write %s\n", csv); return 1; }
        fprintf(c, "z,fit_y,fit_x,raw_y,raw_x,cen_y,cen_x,points,inside,score\n");
        for (int i = 0; i < ns; i++) fprintf(c, "%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%.6g\n", sl[i].z, fy[i], fx[i], sl[i].est[0], sl[i].est[1], sl[i].cen[0], sl[i].cen[1], sl[i].n, sl[i].inside, sl[i].score);
        fclose(c);
    }
    const char *ref = opt(argc, argv, "--ref", nullptr);
    if (ref) {
        umb_axis ra;
        if (ax_load(&ra, ref)) { fprintf(stderr, "umbilicus: cannot load --ref %s\n", ref); return 1; }
        double *ry = malloc((size_t)ns * 4 * sizeof *ry), *rx = ry + ns, *cy = rx + ns, *cx = cy + ns;
        for (int i = 0; i < ns; i++) {
            const int g = sl[i].ok && sl[i].inside; ry[i] = g ? sl[i].est[0] : NAN; rx[i] = g ? sl[i].est[1] : NAN;
            const int gc = sl[i].ncen > 0; cy[i] = gc ? sl[i].cen[0] : NAN; cx[i] = gc ? sl[i].cen[1] : NAN;
        }
        double s1[4], s2[4], s3[4];
        dist_stats(&ra, qz, fy, fx, ns, um0, s1); dist_stats(&ra, qz, ry, rx, ns, um0, s2); dist_stats(&ra, qz, cy, cx, ns, um0, s3);
        printf("vs %s (z %.0f..%.0f)   n   median mm   p90 mm   max mm\n", ref, ra.z[0], ra.z[ra.n - 1]);
        printf("  vote + zfit        %4d   %8.3f   %7.3f   %7.3f\n", (int)s1[0], s1[1], s1[2], s1[3]);
        printf("  vote per slice     %4d   %8.3f   %7.3f   %7.3f\n", (int)s2[0], s2[1], s2[2], s2[3]);
        printf("  centroid           %4d   %8.3f   %7.3f   %7.3f\n", (int)s3[0], s3[1], s3[2], s3[3]);
        free(ry); umb_axis_free(&ra);
    }
    for (int i = 0; i < ns; i++) free(sl[i].p);
    free(sl); free(ez); free(cbuf);
    store_close(st);
    return 0;
}
