/* ufsm umbilicus (src/umbfind.c, villa vc_gen_umbilicus port) on synthetic scrolls with a known tilted + curved axis. CPU only.
   - CT path: per slice a rendered Archimedean spiral (pitch 24 level-0 voxels, 12 turns, level-1 pixels, noise, CT 0 outside the
     roll) around c(z) = c0 + tilt z + bow sin(pi z / Z); umb_ct_points -> umb_estimate -> umb_zfit recovers c(z): median and max error
     median < 2, max < 4 level-0 voxels (measured 0.74 / 1.54; pitch 24, so < 1/10 turn spacing).
   - a crushed roll (x squeezed 0.6), uncrush 0 and 1.5: median < 3, max < 6 (measured 0.81 / 1.29 and 1.03 / 1.28).
   - zfit: a linear axis comes back exactly (local-linear); one slice 400 voxels off is rejected (bisquare) at its z.
   - determinism: the same seed gives the same estimate.
   - the collapsed core (2026-11-28): umb_stadium on known points (side / cap arcs, a == b = theta / 2 pi) and one turn per circuit;
     a stadium spiral (rings at distance d from a 200-voxel segment, phase (d - R0) / pitch - s) recovered by umb_segment: centre
     < 3 voxels, length within 15 %, direction within 3 deg (measured 0.34, 200.8 of 200, 0.92 deg); a round roll's segment
     stays under a pitch (20.5 of 24); umb_midline's 9 vertices lie on the true core (< 6 voxels); umb_stadium_poly equals umb_stadium on a straight 3-vertex
     core and makes one turn per circuit around a bent one. */
#include "umbfind.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)

enum { NZ = 24, S = 2, HP = 400 };   /* slices, level-0 voxels per pixel, pixels per side */
static const double ZSTEP = 200, PITCH = 24, R0 = 20, RMAX = 300;
static void axis_true(double z, double *cy, double *cx) {
    const double t = z / (NZ * ZSTEP);
    *cy = 380 + 60 * t + 25 * sin(M_PI * t);   /* tilt 60 voxels over the stack, bow 25 */
    *cx = 420 - 40 * t + 30 * sin(M_PI * t);
}
static uint64_t rs = 12345;
static double nrand(void) {   /* ~N(0, 1) from 12 uniforms */
    double s = 0; for (int i = 0; i < 12; i++) { rs = rs * 6364136223846793005ull + 1442695040888963407ull; s += (double)(rs >> 11) / 9007199254740992.0; }
    return s - 6;
}
/* level-1 image of a spiral r = R0 + PITCH (theta + 2 pi k) / 2 pi around (cy, cx); sx squeezes x (crush) */
static void render(float *img, double cy, double cx, double sx) {
    for (int i = 0; i < HP; i++) for (int j = 0; j < HP; j++) {
        const double y = i * S + 0.5 * (S - 1), x = j * S + 0.5 * (S - 1), dy = y - cy, dx = (x - cx) / sx, r = hypot(dy, dx);
        float v = 0;
        if (r <= RMAX) {
            const double th = atan2(dy, dx), ph = (r - R0) / PITCH - th / (2 * M_PI), c = cos(2 * M_PI * ph);
            v = (float)(60 + 150 * pow(fmax(0, c), 4) + 8 * nrand());
            if (v < 1) v = 1;
        }
        img[(size_t)i * HP + j] = v;
    }
}

static void run_stack(double sx, double uncrush, double *med, double *mx, double *medraw) {
    umb_cfg cfg; umb_cfg_default(&cfg, 7.91); cfg.uncrush = uncrush;
    float *img = malloc(sizeof(float) * HP * HP);
    double z[NZ], ey[NZ], ex[NZ], fy[NZ], fx[NZ], err[NZ], errr[NZ]; int n = 0;
    for (int k = 0; k < NZ; k++) {
        const double zz = (k + 0.5) * ZSTEP; double cy, cx; axis_true(zz, &cy, &cx);
        render(img, cy, cx, sx);
        umb_pt *p; double cen[2]; long long nc;
        const int np = umb_ct_points(img, HP, HP, S, 0, 1, 3, 2, 0.2, &p, cen, &nc);
        CHECK(np > 1000, "slice %d: only %d points", k, np);
        double est[2], sc; int in;
        CHECK(umb_estimate(p, np, &cfg, 7 + k, est, &sc, &in) == 0 && in, "slice %d: no estimate inside", k);
        z[n] = zz; ey[n] = est[0]; ex[n] = est[1]; errr[n] = hypot(est[0] - cy, est[1] - cx); n++;
        free(p);
    }
    umb_zfit(z, ey, ex, n, z, n, 1000, 3, fy, fx, nullptr);
    *mx = 0;
    for (int k = 0; k < n; k++) { double cy, cx; axis_true(z[k], &cy, &cx); err[k] = hypot(fy[k] - cy, fx[k] - cx); *mx = fmax(*mx, err[k]); }
    for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) { if (err[b] < err[a]) { double t = err[a]; err[a] = err[b]; err[b] = t; } if (errr[b] < errr[a]) { double t = errr[a]; errr[a] = errr[b]; errr[b] = t; } }
    *med = 0.5 * (err[n / 2 - 1] + err[n / 2]); *medraw = 0.5 * (errr[n / 2 - 1] + errr[n / 2]);
    free(img);
}

/* level-1 image of a stadium spiral: rings at distance d from the segment a -> b, phase (d - R0) / PITCH - s (umb_stadium) */
static void render_stadium(float *img, const double a[2], const double b[2]) {
    for (int i = 0; i < HP; i++) for (int j = 0; j < HP; j++) {
        const double y = i * S + 0.5 * (S - 1), x = j * S + 0.5 * (S - 1); double d, st; umb_stadium(a, b, y, x, &d, &st);
        float v = 0;
        if (d <= 260) { const double c = cos(2 * M_PI * ((d - R0) / PITCH - st)); v = (float)(60 + 150 * pow(fmax(0, c), 4) + 8 * nrand()); if (v < 1) v = 1; }
        img[(size_t)i * HP + j] = v;
    }
}
static void stadium_checks(void) {
    const double a[2] = {0, 0}, b[2] = {0, 10}; double d, st;   /* (y, x): u = +x, left = +y */
    umb_stadium(a, b, 5, 15, &d, &st); CHECK(fabs(d - sqrt(50)) < 1e-9 && fabs(st - d * M_PI / 4 / (20 + 2 * M_PI * d)) < 1e-9, "cap b: d %.4f s %.6f", d, st);
    umb_stadium(a, b, 3, 4, &d, &st); CHECK(fabs(d - 3) < 1e-9 && fabs(st - (1.5 * M_PI + 6) / (20 + 6 * M_PI)) < 1e-9, "left side: d %.4f s %.6f", d, st);
    umb_stadium(a, b, -3, 4, &d, &st); CHECK(fabs(st - (4.5 * M_PI + 14) / (20 + 6 * M_PI)) < 1e-9, "right side: s %.6f", st);
    umb_stadium(a, a, 1, -1, &d, &st); CHECK(fabs(d - sqrt(2)) < 1e-9 && fabs(st - 0.375) < 1e-9, "a == b: d %.4f s %.4f (theta 3 pi / 4)", d, st);
    { const double v2[2][2] = {{0, 0}, {0, 10}}, v3[3][2] = {{0, 0}, {0, 5}, {0, 10}}; double d2, s2, d3, s3, worst = 0;   /* poly == segment */
      for (int k = 0; k < 400; k++) { const double yy = 20 * sin(k * 0.37) , xx = 5 + 25 * cos(k * 0.53);
          umb_stadium(v2[0], v2[1], yy, xx, &d2, &s2); umb_stadium_poly(v3, 3, yy, xx, &d3, &s3); worst = fmax(worst, fabs(d2 - d3) + fabs(s2 - s3)); }
      CHECK(worst < 1e-9, "umb_stadium_poly on a straight 3-vertex core differs from umb_stadium by %.3g", worst);
      /* a core bent by 20 deg: one turn per circuit (a sharp bend with d beyond its edge lengths lets the two caps meet on the
         inside: the coordinate is meant for mild bends, d below the core's own length) */
      const double vb[3][2] = {{0, 0}, {0, 100}, {34.2, 194}}; int wr = 0; double pv = -1, mj = 0, dd, ss;
      for (int k = 0; k <= 7200; k++) { const double ph = 2 * M_PI * k / 7200; umb_stadium_poly(vb, 3, 10 + 60 * sin(ph), 100 + 150 * cos(ph), &dd, &ss);
          if (pv >= 0) { double q = ss - pv; if (q < -0.5) { wr++; q += 1; } mj = fmax(mj, fabs(q)); } pv = ss; }
      CHECK(wr == 1 && mj < 0.02, "bent core circuit: %d wraps, largest step %.4f", wr, mj); }
    int wraps = 0; double prev = -1, maxjump = 0;
    for (int k = 0; k <= 3600; k++) { const double ph = 2 * M_PI * k / 3600; umb_stadium(a, b, 30 * sin(ph), 5 + 30 * cos(ph), &d, &st);
        if (prev >= 0) { double dd = st - prev; if (dd < -0.5) { wraps++; dd += 1; } maxjump = fmax(maxjump, fabs(dd)); } prev = st; }
    CHECK(wraps == 1 && maxjump < 0.01, "a circuit: %d wraps (want 1), largest step %.4f", wraps, maxjump);
    /* the stadium spiral */
    const double ca = 0.5, L = 100, c0[2] = {410, 390}, A[2] = {c0[0] - L * sin(ca), c0[1] - L * cos(ca)}, B[2] = {c0[0] + L * sin(ca), c0[1] + L * cos(ca)};
    float *img = malloc(sizeof(float) * HP * HP); render_stadium(img, A, B);
    umb_pt *p; double cen[2]; long long nc; const int np = umb_ct_points(img, HP, HP, S, 0, 1, 3, 2, 0.2, &p, cen, &nc);
    umb_cfg cfg; umb_cfg_default(&cfg, 7.91); cfg.uncrush = 1.5;
    double est[2], sc, seg[4]; int in;
    CHECK(umb_estimate(p, np, &cfg, 5, est, &sc, &in) == 0, "stadium: no point estimate");
    CHECK(umb_segment(p, np, &cfg, 5, est, seg, &sc) == 0, "stadium: no segment");
    double dth = fabs(seg[2] - ca); dth = fmin(dth, M_PI - dth);
    printf("stadium spiral (core 200 voxels, 28.6 deg): point estimate off %.2f; segment centre off %.2f, length %.1f, direction off %.2f deg\n",
           hypot(est[0] - c0[0], est[1] - c0[1]), hypot(seg[0] - c0[0], seg[1] - c0[1]), 2 * seg[3], dth * 180 / M_PI);
    CHECK(hypot(seg[0] - c0[0], seg[1] - c0[1]) < 3 && fabs(2 * seg[3] - 2 * L) < 0.15 * 2 * L && dth < 3 * M_PI / 180, "stadium: segment (%.1f %.1f) L %.1f theta %.3f", seg[0], seg[1], seg[3], seg[2]);
    { double mid[9][2], worst = 0; umb_midline(p, np, seg, 9, mid);
      for (int k = 0; k < 9; k++) { double d, st; umb_stadium(A, B, mid[k][0], mid[k][1], &d, &st); worst = fmax(worst, d); }
      printf("stadium midline: 9 vertices, farthest %.2f voxels from the true core\n", worst);
      CHECK(worst < 6, "stadium midline: a vertex %.2f voxels off the core (< 6)", worst); }
    /* a round roll: the segment collapses to (nearly) a point */
    render(img, 400, 400, 1); free(p); const int nr = umb_ct_points(img, HP, HP, S, 0, 1, 3, 2, 0.2, &p, cen, &nc);
    umb_estimate(p, nr, &cfg, 6, est, &sc, &in); umb_segment(p, nr, &cfg, 6, est, seg, &sc);
    printf("round roll: segment length %.1f voxels (pitch %.0f)\n", 2 * seg[3], PITCH);
    CHECK(2 * seg[3] < PITCH, "round roll: segment length %.1f >= a pitch", 2 * seg[3]);
    free(p); free(img);
}

int main(void) {
    stadium_checks();
    double med, mx, medraw;
    run_stack(1.0, 0, &med, &mx, &medraw);
    printf("round roll: per-slice median %.2f, fitted median %.2f max %.2f level-0 voxels (pitch %.0f)\n", medraw, med, mx, PITCH);
    CHECK(med < 2 && mx < 4, "round roll: fitted median %.2f (< 2) max %.2f (< 4)", med, mx);
    double medc, mxc, medrc;
    run_stack(0.6, 0, &medc, &mxc, &medrc);
    double medu, mxu, medru;
    run_stack(0.6, 1.5, &medu, &mxu, &medru);
    printf("crushed x0.6: uncrush 0 median %.2f max %.2f; uncrush 1.5 median %.2f max %.2f\n", medc, mxc, medu, mxu);
    CHECK(medc < 3 && medu < 3 && mxc < 6 && mxu < 6, "crushed roll: medians %.2f / %.2f (< 3), max %.2f / %.2f (< 6)", medc, medu, mxc, mxu);

    /* zfit: exact on a line; an outlier rejected */
    double z[30], y[30], x[30], fy[30], fx[30];
    for (int i = 0; i < 30; i++) { z[i] = 100.0 * i; y[i] = 500 + 0.1 * z[i]; x[i] = 300 - 0.05 * z[i]; }
    umb_zfit(z, y, x, 30, z, 30, 450, 3, fy, fx, nullptr);
    double e = 0; for (int i = 0; i < 30; i++) e = fmax(e, hypot(fy[i] - y[i], fx[i] - x[i]));
    CHECK(e < 1e-6, "zfit on a line: max error %.3g", e);
    y[15] += 400;
    umb_zfit(z, y, x, 30, z, 30, 450, 3, fy, fx, nullptr);
    CHECK(fabs(fy[15] - (500 + 0.1 * z[15])) < 5, "zfit outlier at z %.0f: fitted y %.2f, want %.2f", z[15], fy[15], 500 + 0.1 * z[15]);

    /* determinism */
    float *img = malloc(sizeof(float) * HP * HP); render(img, 400, 400, 1);
    umb_pt *p; double cen[2]; long long nc; const int np = umb_ct_points(img, HP, HP, S, 0, 1, 3, 2, 0.2, &p, cen, &nc);
    umb_cfg cfg; umb_cfg_default(&cfg, 7.91);
    double a[2], b[2], sc; int in;
    umb_estimate(p, np, &cfg, 99, a, &sc, &in); umb_estimate(p, np, &cfg, 99, b, &sc, &in);
    CHECK(a[0] == b[0] && a[1] == b[1], "same seed, different estimates (%.3f %.3f) vs (%.3f %.3f)", a[0], a[1], b[0], b[1]);
    CHECK(hypot(cen[0] - 400, cen[1] - 400) < 3, "CT>0 centroid of a centred roll %.2f %.2f", cen[0], cen[1]);
    free(p); free(img);
    if (fails) { fprintf(stderr, "test_umbfind: %d FAILED\n", fails); return 1; }
    printf("test_umbfind: OK\n");
    return 0;
}
