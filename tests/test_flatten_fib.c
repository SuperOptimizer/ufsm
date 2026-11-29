/* test_flatten_fib: the fibre-alignment term of SLIM (flat_opts.fib / fib_w, research ledger #11, 2026-11-29).
   1. gradient: flat_fib_energy's analytic gradient against central differences on a curved (cylinder patch) grid with random per-vertex
      3D fibre directions and a perturbed uv (max relative error < 1e-6; the u components are 0);
   2. frame: a fibre along the triangle's first edge has f = (1, 0) and c = 1; one along the normal has c = 0;
   3. effect: a flat 3D sheet whose fibres wave by +-12 deg along the columns (angle = 12 sin(2 pi c / 40) deg from the column direction):
      plain SLIM keeps the grid map (isometric) and the fibres' mean |angle| from u stays ~7.6 deg; fib_w 10 must halve it while the
      map stays flip-free, and fib_w 0 must leave the map bit-identical to a run without fib (the term is off). */
#include "flatten.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned rs = 12345u;
static double rnd(void) { rs = rs * 1664525u + 1013904223u; return (rs >> 8) / 16777216.0; }

int main(void) {
    int bad = 0;
    /* 1. gradient */
    {
        const int W = 12, H = 10, nv = W * H; double *P = malloc((size_t)nv * 3 * 8), *uv = malloc((size_t)nv * 2 * 8), *fv = malloc((size_t)nv * 3 * 8);
        for (int r = 0; r < H; r++) for (int c = 0; c < W; c++) {
            const int v = r * W + c; const double th = 0.08 * c;
            P[3 * v] = 50 * cos(th); P[3 * v + 1] = 50 * sin(th); P[3 * v + 2] = 4.0 * r;
            uv[2 * v] = 4.0 * c + 0.3 * (rnd() - 0.5); uv[2 * v + 1] = 4.0 * r + 0.3 * (rnd() - 0.5);
            const double a = 0.6 * (rnd() - 0.5);   /* a tangent-ish direction: mostly along the columns, some z, a little off-surface */
            fv[3 * v] = -sin(th) * cos(a) + 0.05 * (rnd() - 0.5); fv[3 * v + 1] = cos(th) * cos(a); fv[3 * v + 2] = sin(a);
        }
        int nt = 0; int *tri = malloc((size_t)(W - 1) * (H - 1) * 6 * sizeof(int));
        for (int r = 0; r + 1 < H; r++) for (int c = 0; c + 1 < W; c++) {
            const int a = r * W + c, b = a + 1, cc = a + W, d = cc + 1;
            tri[3 * nt] = a; tri[3 * nt + 1] = b; tri[3 * nt + 2] = d; nt++; tri[3 * nt] = a; tri[3 * nt + 1] = d; tri[3 * nt + 2] = cc; nt++;
        }
        double *f = malloc((size_t)nt * 2 * 8), *cw = malloc((size_t)nt * 8), *g = malloc((size_t)nv * 2 * 8);
        flat_fib_frame(P, tri, nt, fv, f, cw);
        for (int t = 0; t < nt; t++) cw[t] *= 0.7;
        const double E = flat_fib_energy(P, nv, tri, nt, f, cw, uv, g);
        double emax = 0, gmax = 0, umax = 0;
        for (int i = 0; i < 2 * nv; i++) {
            const double h = 1e-5, x0 = uv[i]; uv[i] = x0 + h; const double ep = flat_fib_energy(P, nv, tri, nt, f, cw, uv, nullptr);
            uv[i] = x0 - h; const double em = flat_fib_energy(P, nv, tri, nt, f, cw, uv, nullptr); uv[i] = x0;
            const double fd = (ep - em) / (2 * h); emax = fmax(emax, fabs(fd - g[i])); gmax = fmax(gmax, fabs(g[i])); if (!(i & 1)) umax = fmax(umax, fabs(g[i]));
        }
        const double rel = emax / (gmax > 0 ? gmax : 1);
        if (!(E > 0) || !(rel < 1e-6) || umax != 0) { printf("FAIL gradient: E %.4g, max |fd - grad| / max |grad| %.3g, max |grad_u| %.3g\n", E, rel, umax); bad = 1; }
        else printf("ok   gradient: E %.4g, central differences rel err %.2g over %d coordinates, u components 0\n", E, rel, 2 * nv);
        free(P); free(uv); free(fv); free(tri); free(f); free(cw); free(g);
    }
    /* 2. frame */
    {
        const double P[9] = {0, 0, 0, 3, 0, 0, 0, 2, 0}; const int tri[3] = {0, 1, 2};
        double fv[9] = {2, 0, 0, 1, 0, 0, 5, 0, 0}, f[2], c[1];
        flat_fib_frame(P, tri, 1, fv, f, c);
        const int ok1 = fabs(f[0] - 1) < 1e-12 && fabs(f[1]) < 1e-12 && fabs(c[0] - 1) < 1e-12;
        for (int k = 0; k < 3; k++) { fv[3 * k] = 0; fv[3 * k + 2] = 1; }
        flat_fib_frame(P, tri, 1, fv, f, c); const int ok2 = c[0] == 0;
        for (int k = 0; k < 3; k++) { fv[3 * k] = k == 1 ? -1 : 1; fv[3 * k + 1] = 1; fv[3 * k + 2] = 0; }   /* (opposite signs: one axis) */
        fv[3] = -1; fv[4] = -1; flat_fib_frame(P, tri, 1, fv, f, c); const int ok3 = fabs(fabs(f[0]) - M_SQRT1_2) < 1e-12 && fabs(fabs(f[1]) - M_SQRT1_2) < 1e-12;
        if (!ok1 || !ok2 || !ok3) { printf("FAIL frame: edge %d normal %d sign-aligned %d\n", ok1, ok2, ok3); bad = 1; } else printf("ok   frame: edge fibre (1, 0) c 1, normal fibre c 0, opposite signs averaged as one axis\n");
    }
    /* 3. effect */
    {
        const int W = 81, H = 41; const size_t n = (size_t)W * H; float *X = malloc(n * 4), *Y = malloc(n * 4), *Z = malloc(n * 4), *fib = malloc(n * 12);
        for (int r = 0; r < H; r++) for (int c = 0; c < W; c++) {
            const size_t i = (size_t)r * W + c; X[i] = 2.0f * c; Y[i] = 7.0f; Z[i] = 2.0f * r;
            const double a = 12 * M_PI / 180 * sin(2 * M_PI * c / 40.0); fib[3 * i] = (float)cos(a); fib[3 * i + 1] = 0; fib[3 * i + 2] = (float)sin(a);
        }
        flat_mesh m0, m1, m2; flat_stats b0, a0, b1, a1, b2, a2; double dev[3], an[3]; long long fl[3];
        for (int run = 0; run < 3; run++) {
            flat_opts o = flat_opts_default(); o.nthreads = 4; o.iters = 30; o.min_verts = 500;
            if (run >= 1) o.fib = fib;
            if (run == 2) o.fib_w = getenv("FIBW") ? atof(getenv("FIBW")) : 10;
            flat_mesh *m = run == 0 ? &m0 : run == 1 ? &m1 : &m2; flat_stats *b = run == 0 ? &b0 : run == 1 ? &b1 : &b2, *a = run == 0 ? &a0 : run == 1 ? &a1 : &a2;
            if (flat_grid(X, Y, Z, W, H, 2.0, &o, m, b, a)) { printf("FAIL flat_grid run %d\n", run); return 1; }
            dev[run] = a->fib_dev; an[run] = a->aniso_p95; fl[run] = a->flips;
        }
        const int same = m0.nv == m1.nv && !memcmp(m0.uv, m1.uv, (size_t)m0.nv * 2 * 8);
        printf("     effect: fib_dev grid %.2f deg, plain SLIM %.2f, fib_w 10 %.2f; aniso p95 %.4f -> %.4f; flips %lld / %lld\n", b1.fib_dev, dev[1], dev[2], an[1], an[2], fl[1], fl[2]);
        if (!same) { printf("FAIL fib with fib_w 0 changed the map\n"); bad = 1; }
        if (!(dev[1] > 6 && dev[2] < 0.5 * dev[1]) || fl[2] != 0) { printf("FAIL effect: the term did not halve the fibre deviation flip-free\n"); bad = 1; }
        else printf("ok   effect: the term halves the mapped fibres' deviation (%.2f -> %.2f deg), flip-free; fib_w 0 bit-identical to no term\n", dev[1], dev[2]);
        flat_mesh_free(&m0); flat_mesh_free(&m1); flat_mesh_free(&m2); free(X); free(Y); free(Z); free(fib);
    }
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad;
}
