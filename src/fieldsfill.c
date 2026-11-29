/* ufsm field-fill IN OUT [--conf 0.3] [--reach 1] [--reach-max 16] [--tol 0.25] [--fill-scale 1] [--one-sided 0] [--threads N]
   Hole fill of the phase planes before the fitter (research ledger #10, 2026-11-29): every material cell (w > 0) whose phase confidence
   |z| (z = (pc - 128, ps - 128) / 127) is below --conf gets a phase interpolated along the sheet normal from the nearest confident cells
   (|z| >= --conf, w > 0) on both sides. The other planes are links to IN's, fields.json a copy; pc / ps are written (lossless, fill 128).

   Per hole cell x: n = the principal eigenvector of the normal tensor (t0..t5, power iteration), s = the sheet spacing in cells (sp / 8;
   sp 0: skipped). Walk x +- k n / 2 (nearest cell) up to R = min(--reach s, --reach-max) cells each way to the first confident cells,
   at distances d+ / d- with phases p+ / p- (turns). The phase runs at 1 / s turns per cell along n with a sign the normal does not give:
   sigma = the sign of the local phase derivative along +n at the two hits (one cell further out, where confident; else the sign whose
   unwrapped difference fits L / s better, L = d+ + d-). The unwrapped difference D = sigma L / s + wrap(p+ - p- - sigma L / s); a residual
   |wrap(..)| > --tol turns rejects the cell (the sides disagree on the turn count between them: a merge or a slip, left as it was).
   The filled phase p- + D d- / L gets the confidence --fill-scale min(c+, c-) and replaces the cell only where that exceeds its own.
   --one-sided 1 also extrapolates from a single side (p -+ sigma d / s, sigma from that hit's derivative only) within R / 2.
   Reads only IN (no cascading: deterministic for any --threads). Whole-box in memory (wbench boxes, slabs); refuses > --max-gb. */
#include "fit.h"
#include "optcheck.h"
#include "store.h"
#include "z3w.h"
#include "zarr3.h"
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { FF_S = 128 };
static const char *ff_opt(int argc, char **argv, const char *k, const char *d) { for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(k))) return argv[i + 1]; return d; }

typedef struct {
    const uint8_t *pc, *ps, *t[6], *sp, *w; uint8_t *opc, *ops; int D, H, W;
    double conf, reach, rmax, tol, scale; int one;
    atomic_long nmat, nlow, nfill, nfill1, nnosp, nnohit, nrej, nweak;
} ff_job;

static inline double ff_wrap(double a) { return a - floor(a + 0.5); }   /* to [-0.5, 0.5) turns */
static inline double ff_c(const ff_job *J, size_t i, double *ph) {   /* confidence |z| and phase (turns) of cell i */
    const double x = (J->pc[i] - 128.0) / 127.0, y = (J->ps[i] - 128.0) / 127.0;
    if (ph) *ph = atan2(y, x) / (2 * M_PI);
    return hypot(x, y);
}
static inline long ff_cell(const ff_job *J, const double p[3]) {   /* nearest cell, -1 outside */
    const long a = lrint(p[0]), b = lrint(p[1]), c = lrint(p[2]);
    if (a < 0 || b < 0 || c < 0 || a >= J->D || b >= J->H || c >= J->W) return -1;
    return ((long)a * J->H + b) * J->W + c;
}
static inline int ff_good(const ff_job *J, long i) { return i >= 0 && J->w[i] && ff_c(J, (size_t)i, nullptr) >= J->conf; }
/* the first confident cell along x0 + k e / 2, k = 1 .. 2R: its distance (cells), phase, confidence and the phase derivative along e one
   cell further out (*g, *hg = 0 when that cell is not confident). 0: none within R */
static int ff_hit(const ff_job *J, const double x0[3], const double e[3], double R, double *d, double *ph, double *c, double *g, int *hg) {
    const int K = (int)floor(2 * R);
    for (int k = 1; k <= K; k++) {
        const double p[3] = {x0[0] + 0.5 * k * e[0], x0[1] + 0.5 * k * e[1], x0[2] + 0.5 * k * e[2]};
        const long i = ff_cell(J, p); if (i < 0) return 0;
        if (!ff_good(J, i)) continue;
        *d = 0.5 * k; *c = ff_c(J, (size_t)i, ph);
        const double q[3] = {p[0] + e[0], p[1] + e[1], p[2] + e[2]}; const long j = ff_cell(J, q); double pj;
        *hg = j >= 0 && j != i && ff_good(J, j); if (*hg) { ff_c(J, (size_t)j, &pj); *g = ff_wrap(pj - *ph); } else *g = 0;
        return 1;
    }
    return 0;
}
static void ff_normal(const ff_job *J, size_t i, double n[3]) {   /* principal eigenvector of n n^T (power iteration from the largest diagonal axis) */
    const double a = J->t[0][i] / 255.0, b = J->t[1][i] / 255.0, c = J->t[2][i] / 255.0;
    const double zy = J->t[3][i] / 255.0 - 0.5, zx = J->t[4][i] / 255.0 - 0.5, yx = J->t[5][i] / 255.0 - 0.5;
    double v[3] = {a >= b && a >= c, b > a && b >= c, c > a && c > b};
    for (int it = 0; it < 12; it++) {
        const double u[3] = {a * v[0] + zy * v[1] + zx * v[2], zy * v[0] + b * v[1] + yx * v[2], zx * v[0] + yx * v[1] + c * v[2]};
        const double l = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]); if (l < 1e-12) break;
        v[0] = u[0] / l; v[1] = u[1] / l; v[2] = u[2] / l;
    }
    n[0] = v[0]; n[1] = v[1]; n[2] = v[2];
}

static void ff_rows(void *ctx, int z0, int z1, int t) {
    (void)t; ff_job *J = ctx; long nmat = 0, nlow = 0, nfill = 0, nfill1 = 0, nnosp = 0, nnohit = 0, nrej = 0, nweak = 0;
    for (int z = z0; z < z1; z++) for (int y = 0; y < J->H; y++) for (int x = 0; x < J->W; x++) {
        const size_t i = ((size_t)z * J->H + y) * J->W + x;
        if (!J->w[i]) continue;
        nmat++; const double c0 = ff_c(J, i, nullptr); if (c0 >= J->conf) continue;
        nlow++;
        const double s = J->sp[i] / 8.0; if (s <= 0) { nnosp++; continue; }
        double n[3]; ff_normal(J, i, n); const double m[3] = {-n[0], -n[1], -n[2]}, x0[3] = {z, y, x};
        const double R = fmin(J->reach * s, J->rmax);
        double dp, pp, cp, gp, dm, pm, cm, gm; int hp, hm;
        const int a = ff_hit(J, x0, n, R, &dp, &pp, &cp, &gp, &hp), b = ff_hit(J, x0, m, R, &dm, &pm, &cm, &gm, &hm);
        double ph, cf;
        if (a && b) {
            const double g = (hp ? gp : 0) - (hm ? gm : 0), L = dp + dm, Dw = pp - pm;   /* gm is along -n */
            double sg;
            if (hp || hm) sg = g >= 0 ? 1 : -1;
            else sg = fabs(ff_wrap(Dw - L / s)) <= fabs(ff_wrap(Dw + L / s)) ? 1 : -1;
            const double res = ff_wrap(Dw - sg * L / s);
            if (fabs(res) > J->tol) { nrej++; continue; }
            ph = pm + (sg * L / s + res) * dm / L; cf = J->scale * fmin(cp, cm);
            nfill++;
        } else if (J->one && (a || b)) {
            const double d = a ? dp : dm, p0 = a ? pp : pm, c1 = a ? cp : cm; const int hg = a ? hp : hm; const double g = a ? gp : gm;
            if (!hg || d > 0.5 * R) { nnohit++; continue; }
            ph = p0 - (g >= 0 ? 1 : -1) * d / s; cf = J->scale * c1;   /* g is the derivative away from x along the walk */
            nfill1++;
        } else { nnohit++; continue; }
        if (cf <= c0) { nweak++; continue; }
        cf = fmin(cf, 1.0);
        J->opc[i] = (uint8_t)lrint(fmin(255, fmax(1, 128 + 127 * cf * cos(2 * M_PI * ph))));
        J->ops[i] = (uint8_t)lrint(fmin(255, fmax(1, 128 + 127 * cf * sin(2 * M_PI * ph))));
    }
    J->nmat += nmat; J->nlow += nlow; J->nfill += nfill; J->nfill1 += nfill1; J->nnosp += nnosp; J->nnohit += nnohit; J->nrej += nrej; J->nweak += nweak;
}

static int ff_link_dir(const char *in, const char *out) {   /* links to every entry of IN except pc / ps; fields.json copied */
    if (mkdir(out, 0775) && errno != EEXIST) { fprintf(stderr, "field-fill: cannot create %s\n", out); return 1; }
    DIR *d = opendir(in); if (!d) return 1; struct dirent *e; int rc = 0;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.' || !strcmp(e->d_name, "pc") || !strcmp(e->d_name, "ps")) continue;
        char a[2048], b[2048]; snprintf(b, sizeof b, "%s/%s", out, e->d_name);
        if (!strcmp(e->d_name, "fields.json")) {
            snprintf(a, sizeof a, "%s/%s", in, e->d_name); FILE *f = fopen(a, "rb"), *g = fopen(b, "wb"); if (!f || !g) { rc = 1; if (f) fclose(f); if (g) fclose(g); break; }
            char buf[65536]; size_t r; while ((r = fread(buf, 1, sizeof buf, f)) > 0) fwrite(buf, 1, r, g); fclose(f); if (fclose(g)) rc = 1; continue;
        }
        char *rp = realpath(in, nullptr); snprintf(a, sizeof a, "%s/%s", rp ? rp : in, e->d_name); free(rp);
        unlink(b); if (symlink(a, b)) { fprintf(stderr, "field-fill: cannot link %s\n", b); rc = 1; break; }
    }
    closedir(d); return rc;
}

int cmd_field_fill(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: ufsm field-fill IN OUT [--conf 0.3] [--reach 1] [--reach-max 16] [--tol 0.25] [--fill-scale 1] [--one-sided 0] [--threads N] [--max-gb 8]\n"
                        "  hole fill of the phase planes along the sheet normal from confident neighbours (zarr fields; other planes linked; src/fieldsfill.c)\n");
        return 2;
    }
    const char *in = argv[2], *out = argv[3];
    ff_job J = {.conf = opt_atof("--conf", ff_opt(argc, argv, "--conf", "0.3")), .reach = opt_atof("--reach", ff_opt(argc, argv, "--reach", "1")),
                .rmax = opt_atof("--reach-max", ff_opt(argc, argv, "--reach-max", "16")), .tol = opt_atof("--tol", ff_opt(argc, argv, "--tol", "0.25")),
                .scale = opt_atof("--fill-scale", ff_opt(argc, argv, "--fill-scale", "1")), .one = opt_atoi("--one-sided", ff_opt(argc, argv, "--one-sided", "0"))};
    const double maxgb = opt_atof("--max-gb", ff_opt(argc, argv, "--max-gb", "8"));
    fit_set_threads(opt_atoi("--threads", ff_opt(argc, argv, "--threads", "0")));
    if (J.conf <= 0 || J.conf > 1 || J.reach <= 0 || J.rmax < 0.5 || J.tol <= 0 || J.tol > 0.5 || J.scale <= 0) { fprintf(stderr, "field-fill: bad --conf / --reach / --reach-max / --tol / --fill-scale\n"); return 2; }
    store *st = store_open(in); if (!st) { fprintf(stderr, "field-fill: cannot open %s\n", in); return 1; }
    static const char *nm[10] = {"pc", "ps", "t0", "t1", "t2", "t3", "t4", "t5", "sp", "w"};
    z3 *z[10]; for (int k = 0; k < 10; k++) if (!(z[k] = z3_open(st, nm[k], nullptr))) { fprintf(stderr, "field-fill: %s: no zarr plane %s (zarr fields only)\n", in, nm[k]); return 1; }
    const z3_meta *mt = z3_meta_of(z[0]); J.D = (int)mt->shape[0]; J.H = (int)mt->shape[1]; J.W = (int)mt->shape[2];
    const size_t nc = (size_t)J.D * J.H * J.W;
    if (12.0 * nc / 1e9 > maxgb) { fprintf(stderr, "field-fill: %d x %d x %d cells need %.1f GB > --max-gb %.1f (whole-box only)\n", J.D, J.H, J.W, 12.0 * nc / 1e9, maxgb); return 1; }
    uint8_t *pl[10]; const int64_t o0[3] = {0, 0, 0}, n0[3] = {J.D, J.H, J.W};
    for (int k = 0; k < 10; k++) {
        if (!(pl[k] = malloc(nc)) || z3_read(z[k], o0, n0, pl[k], 0)) { fprintf(stderr, "field-fill: read %s/%s failed\n", in, nm[k]); return 1; }
        z3_close(z[k]);
    }
    J.pc = pl[0]; J.ps = pl[1]; for (int k = 0; k < 6; k++) J.t[k] = pl[2 + k]; J.sp = pl[8]; J.w = pl[9];
    J.opc = malloc(nc); J.ops = malloc(nc); if (!J.opc || !J.ops) return 1;
    memcpy(J.opc, J.pc, nc); memcpy(J.ops, J.ps, nc);
    fit_par(J.D, ff_rows, &J);
    if (ff_link_dir(in, out)) return 1;
    char at[512]; snprintf(at, sizeof at, "{\"ufsm\":{\"content\":\"winding fitter fields (src/fit.h), ufsm field-fill conf %g reach %g/%g tol %g scale %g one-sided %d\"}}",
                           J.conf, J.reach, J.rmax, J.tol, J.scale, J.one);
    int rc = 0; uint8_t *sb = malloc((size_t)FF_S * FF_S * FF_S); if (!sb) return 1;
    for (int k = 0; k < 2 && !rc; k++) {
        char p[2048]; snprintf(p, sizeof p, "%s/%s", out, nm[k]);
        z3w *zw = z3w_create(p, n0, FF_S, 0, 128, at); if (!zw) { fprintf(stderr, "field-fill: %s\n", z3w_error()); rc = 1; break; }
        const uint8_t *src = k ? J.ops : J.opc;
        for (int sz = 0; sz * FF_S < J.D && !rc; sz++) for (int sy = 0; sy * FF_S < J.H && !rc; sy++) for (int sx = 0; sx * FF_S < J.W && !rc; sx++) {
            memset(sb, 128, (size_t)FF_S * FF_S * FF_S);
            for (int a = 0; a < FF_S && sz * FF_S + a < J.D; a++) for (int b = 0; b < FF_S && sy * FF_S + b < J.H; b++) {
                const int x0 = sx * FF_S, nx = J.W - x0 < FF_S ? J.W - x0 : FF_S;
                memcpy(sb + ((size_t)a * FF_S + b) * FF_S, src + (((size_t)(sz * FF_S + a)) * J.H + sy * FF_S + b) * J.W + x0, (size_t)nx);
            }
            if (z3w_write_shard(zw, sz, sy, sx, sb, 0)) { fprintf(stderr, "field-fill: write: %s\n", z3w_error()); rc = 1; }
        }
        if (z3w_close(zw)) rc = 1;
    }
    const long lw = J.nlow ? J.nlow : 1;
    fprintf(stderr, "field-fill: %ld material cells, %ld (%.4f) below conf %.2f: filled %ld (%.3f) two-sided + %ld one-sided; left: %ld no hit, %ld rejected "
                    "(residual > %.2f turn), %ld weaker than their own, %ld no spacing%s\n", (long)J.nmat, (long)J.nlow, J.nmat ? (double)J.nlow / J.nmat : 0.0, J.conf,
            (long)J.nfill, (double)J.nfill / lw, (long)J.nfill1, (long)J.nnohit, (long)J.nrej, J.tol, (long)J.nweak, (long)J.nnosp, rc ? ": FAILED" : "");
    free(sb); for (int k = 0; k < 10; k++) free(pl[k]); free(J.opc); free(J.ops);
    return rc;
}
