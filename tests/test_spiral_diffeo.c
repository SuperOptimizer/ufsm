/* ufsm spiral-diffeo (src/diffeo.c):
   1. the analytic gradient of every loss term against central differences (dfo_gradcheck);
   2. a synthetic spiral (dir +1, pitch 24 native voxels, axis outside the box) warped by a known radial diffeomorphism (a radial wave of
      +-5 voxels and a tangential wobble of +-4), with one injected spurious sheet: in a patch of about half the box (arc +-120 voxels) the phase makes one extra turn
      over a radial band of one pitch (the density there doubled too, as a network that sees an extra sheet reports it). From the ideal
      spiral init (no warp, the right count, an arbitrary gauge) the fit must
      - recover the warp: |W - W_true - gauge| < 0.1 turn on >= 95 % of the cells outside the patch;
      - stay invertible: det J > 0, and W strictly increasing outward along the model's rays (no violations);
      - reject the spurious sheet: beyond the band, inside the patch, the integer is the true one (|W - W_true - gauge| < 0.25 turn on
        >= 95 % of those cells). */
#include "diffeo.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

enum { D = 24, H = 160, W = 160, h = 2 };
static const double p = 24, CY = -300, CX = 160, R1 = 450; static double PATCH = 120;   /* about half the box: ufsm fit --uw-repair 8 adopts this sheet (0 of the cells beyond the band right, 2026-11-27) */   /* native voxels; patch: |arc from the box centre ray| < PATCH */
static double TC;
static double Utrue(double z, double y, double x) {
    const double r = hypot(y - CY, x - CX), th = atan2(y - CY, x - CX), arc = (th - TC) * 480;
    const double u = 5 * sin(2 * M_PI * (r - 300) / 120) * (1 + 0.5 * cos(arc / 90)) + 4 * sin(2 * M_PI * arc / 200 + z / 40);
    return (r + u) / p;
}
static double Wtrue(double z, double y, double x) { return Utrue(z, y, x) - atan2(y - CY, x - CX) / (2 * M_PI); }
static int in_patch(double y, double x) { return fabs((atan2(y - CY, x - CX) - TC) * 480) < PATCH; }
static double spur(double y, double x) {   /* the injected extra turn: 0 inside of the band, 1 beyond it */
    if (!in_patch(y, x)) return 0; const double r = hypot(y - CY, x - CX); return r < R1 ? 0 : r > R1 + p ? 1 : (r - R1) / p;
}

int main(void) {
    const int gb = dfo_gradcheck(getenv("DFO_VERBOSE") != nullptr); CHECK(gb == 0, "gradient check: %d parameters off", gb);
    if (getenv("DFO_PATCH")) PATCH = atof(getenv("DFO_PATCH"));   /* (control: a wider spurious patch) */
    TC = atan2(H * h / 2.0 - CY, W * h / 2.0 - CX);
    const size_t n = (size_t)D * H * W; uint8_t *a[10]; for (int k = 0; k < 10; k++) a[k] = calloc(n, 1);
    for (int z = 0; z < D; z++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const size_t i = ((size_t)z * H + y) * W + x; const double pz = (z + 0.5) * h, py = (y + 0.5) * h, px = (x + 0.5) * h, e = 0.25;
        const double gz = (Wtrue(pz + e, py, px) - Wtrue(pz - e, py, px)) / (2 * e), gy = (Wtrue(pz, py + e, px) - Wtrue(pz, py - e, px)) / (2 * e), gx = (Wtrue(pz, py, px + e) - Wtrue(pz, py, px - e)) / (2 * e);
        const double gl = sqrt(gz * gz + gy * gy + gx * gx), nz = gz / gl, ny = gy / gl, nx = gx / gl, s = spur(py, px), band = s > 0 && s < 1;
        const double ph = 2 * M_PI * (Wtrue(pz, py, px) + s);
        a[0][i] = (uint8_t)lrint(128 + 127 * 0.9 * cos(ph)); a[1][i] = (uint8_t)lrint(128 + 127 * 0.9 * sin(ph));
        a[2][i] = (uint8_t)lrint(255 * nz * nz); a[3][i] = (uint8_t)lrint(255 * ny * ny); a[4][i] = (uint8_t)lrint(255 * nx * nx);
        a[5][i] = (uint8_t)lrint(255 * (0.5 + nz * ny)); a[6][i] = (uint8_t)lrint(255 * (0.5 + nz * nx)); a[7][i] = (uint8_t)lrint(255 * (0.5 + ny * nx));
        a[8][i] = (uint8_t)fmin(255, lrint(8 / (gl * h * (band ? 2 : 1)))); a[9][i] = 255;
    }
    const int na = D * h + 1; float *cy = malloc(na * sizeof(float)), *cx = malloc(na * sizeof(float)); for (int k = 0; k < na; k++) { cy[k] = (float)CY; cx[k] = (float)CX; }
    fit_fields f = {.D = D, .H = H, .W = W, .h = h, .pc = a[0], .ps = a[1], .sp = a[8], .w = a[9], .cy = cy, .cx = cx}; for (int k = 0; k < 6; k++) f.t[k] = a[2 + k];
    /* the init: the ideal spiral r / p, gauge +0.3 turn */
    fit_model im = {.dir = 1, .nk = 1, .knot_dz = D * h, .L = 64, .lz = 2, .ly = 2, .lx = 2, .D = D, .H = H, .W = W, .h = h, .cy = cy, .cx = cx};
    float pit = (float)p, off = 0.3f, del[8] = {0}; im.pitch = &pit; im.offset = &off; im.delta = del;
    dfo_cfg c = dfo_cfg_default(); c.init = &im; c.dir = 1; c.threads = 4; c.verbose = getenv("DFO_VERBOSE") ? 2 : 1;
    if (getenv("DFO_REG")) { const float k = (float)atof(getenv("DFO_REG")); c.reg_r *= k; c.reg_t *= k; c.reg_z *= k; c.reg_a *= k; c.reg_0 *= k; }   /* (control: the elastic energy scaled) */
    if (getenv("DFO_LT")) c.Lt = c.Lz = atof(getenv("DFO_LT"));
    dfo_src s = {&f, 1, {0, 0, 0}, 1}; dfo_stats st;
    /* (controls by hand: DFO_SAVE=DIR writes the fields for ufsm fit; DFO_MODEL=DIR checks that model instead of running the diffeo) */
    if (getenv("DFO_SAVE")) { const long long o[3] = {0, 0, 0}; const int sh[3] = {D, H, W}; if (fit_fields_save(getenv("DFO_SAVE"), o, sh, h, 9.6, a, cy, cx, na)) fprintf(stderr, "cannot save\n"); }
    memset(&st, 0, sizeof st); st.jac_min = 1;
    fit_model *m = getenv("DFO_MODEL") ? fit_load(getenv("DFO_MODEL")) : dfo_run(&s, 1, &c, &st); CHECK(m != nullptr, "dfo_run failed");
    if (m) {
        double gs = 0; long long gn = 0;
        for (int z = 2; z < D * h - 2; z += 4) for (int y = 4; y < H * h - 4; y += 4) for (int x = 4; x < W * h - 4; x += 4) if (!in_patch(y, x)) { gs += fit_W(m, z, y, x) - Wtrue(z, y, x); gn++; }
        const double gauge = gs / gn; long long n1 = 0, ok1 = 0, n2 = 0, ok2 = 0, n3 = 0, ok3 = 0, viol = 0, nv = 0;
        for (int z = 2; z < D * h - 2; z += 4) for (int y = 4; y < H * h - 4; y += 4) for (int x = 4; x < W * h - 4; x += 4) {
            const double d = fabs(fit_W(m, z, y, x) - Wtrue(z, y, x) - gauge), r = hypot(y - CY, x - CX);
            if (!in_patch(y, x)) { n1++; ok1 += d < 0.1; }
            else if (r > R1 + p + 10) { n2++; ok2 += d < 0.25; }
            else if (r >= R1 && r <= R1 + p) { n3++; ok3 += d < 0.25; }
            const double ry = (y - CY) / r, rx = (x - CX) / r; nv++; viol += !(fit_W(m, z, y + ry, x + rx) > fit_W(m, z, y, x));
        }
        fprintf(stderr, "test_spiral_diffeo: gauge %.3f; warp recovered (< 0.1 turn) %.4f of %lld; beyond the spurious band right %.4f of %lld; in the band %.4f of %lld; "
                        "det J min %.4f; outward-decreasing W %lld of %lld; phase off 1/4 turn %.4f -> %.4f, recount %.4f\n",
                gauge, (double)ok1 / n1, n1, (double)ok2 / n2, n2, (double)ok3 / n3, n3, st.jac_min, viol, nv, st.disagree0, st.disagree1, st.recount);
        CHECK((double)ok1 / n1 >= 0.95, "warp not recovered: %.4f", (double)ok1 / n1);
        CHECK((double)ok2 / n2 >= 0.95, "spurious sheet not rejected: %.4f right beyond the band", (double)ok2 / n2);
        CHECK(st.jac_min > 0 && viol == 0, "not invertible: det J min %.4f, %lld outward-decreasing samples", st.jac_min, viol);
        fit_free(m);
    }
    for (int k = 0; k < 10; k++) free(a[k]); free(cy); free(cx);
    printf("test_spiral_diffeo: %s\n", fails ? "FAIL" : "ok");
    return fails != 0;
}
