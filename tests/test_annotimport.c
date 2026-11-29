/* ufsm annot-import (src/annotimport.c) on a synthetic annotator db: a ray (W + 1 per point, one point outside the box), a trace
   (W equal), a link (dk), an unsure ray, a mark of another scroll; records in the FIELDS frame (origin, 2.4 um volume -> 9.6 um
   native: x 0.25), weights, pins U' = w + k + dir theta / 2 pi, the umbilicus offset from the axis (axisfix.txt). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int cmd_annot_import(int argc, char **argv);
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static const double org[3] = {10, 20, 30}, cy0 = 40, cx0 = 44;   /* box origin (native z y x), axis (box-local) */
static double L0(double native, int k) { return (native + org[k]) * 4; }   /* box-local native -> level-0 of the 2.4 um volume */
static void put(const char *path, const char *text) { FILE *f = fopen(path, "w"); if (f) { fputs(text, f); fclose(f); } }
static float *rd(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) { *n = 0; return nullptr; } fseek(f, 0, SEEK_END); const long b = ftell(f); fseek(f, 0, SEEK_SET);
    float *v = malloc(b > 0 ? (size_t)b : 4); *n = fread(v, 4, (size_t)b / 4, f); fclose(f); return v;
}

int main(void) {
    char tmpl[] = "/tmp/test_annotimport_XXXXXX"; char *dir = mkdtemp(tmpl); if (!dir) return 1;
    char p[1024], fl[600], db[600], out[600], t[8192];
    snprintf(fl, sizeof fl, "%s/fields", dir); snprintf(db, sizeof db, "%s/db", dir); snprintf(out, sizeof out, "%s/out", dir);
    mkdir(fl, 0775); mkdir(db, 0775); snprintf(p, sizeof p, "%s/marks", db); mkdir(p, 0775); snprintf(p, sizeof p, "%s/umbilicus", db); mkdir(p, 0775);
    {   /* fields.json: 8 x 48 x 48 cells of h 2, the axis at (40, 44) on all 17 native z */
        int k = snprintf(t, sizeof t, "{\"format\": \"zarr\", \"origin\": [10, 20, 30], \"shape\": [8, 48, 48], \"h\": 2, \"um\": 9.6, \"axis\": [");
        for (int i = 0; i < 17; i++) k += snprintf(t + k, sizeof t - k, "%s[%.1f, %.1f]", i ? ", " : "", cy0, cx0);
        snprintf(t + k, sizeof t - k, "]}\n"); snprintf(p, sizeof p, "%s/fields.json", fl); put(p, t);
    }
    const double z = 6, uy = 43, ux = 48;   /* the slice (native z), the hand umbilicus (box-local): 5 voxels off the axis */
    const char *vol = "S/volumes/20250101-2.4um-0.2m-78keV.zarr";
    snprintf(t, sizeof t, "{\"by\": \"u\", \"scroll\": \"S\", \"t\": 1, \"x\": %.1f, \"y\": %.1f, \"z\": %.1f}\n", L0(ux, 2), L0(uy, 1), L0(z, 0));
    snprintf(p, sizeof p, "%s/umbilicus/s1.json", db); put(p, t);
    /* ray: 4 points along +x from the umbilicus, the 4th outside the box (x > 96) -> 2 steps; w 3 */
    const double rx[4] = {60, 68, 76, 120};
    snprintf(t, sizeof t, "{\"kind\": \"ray\", \"scroll\": \"S\", \"slice\": \"s1\", \"volume\": \"%s\", \"z\": %.1f, \"w\": 3, \"unsure\": false, \"note\": \"\", "
             "\"origin\": [%.1f, %.1f], \"dir\": [1, 0], \"pts\": [[%.1f, %.1f], [%.1f, %.1f], [%.1f, %.1f], [%.1f, %.1f]]}\n", vol, L0(z, 0), L0(ux, 2), L0(uy, 1),
             L0(rx[0], 2), L0(uy, 1), L0(rx[1], 2), L0(uy, 1), L0(rx[2], 2), L0(uy, 1), L0(rx[3], 2), L0(uy, 1));
    snprintf(p, sizeof p, "%s/marks/a-ray.json", db); put(p, t);
    /* trace: 3 points, w null, no z of its own (the slice's umbilicus z) */
    snprintf(t, sizeof t, "{\"kind\": \"trace\", \"scroll\": \"S\", \"slice\": \"s1\", \"volume\": \"%s\", \"w\": null, \"unsure\": false, "
             "\"pts\": [[%.1f, %.1f], [%.1f, %.1f], [%.1f, %.1f]]}\n", vol, L0(70, 2), L0(20, 1), L0(72, 2), L0(24, 1), L0(74, 2), L0(28, 1));
    snprintf(p, sizeof p, "%s/marks/b-trace.json", db); put(p, t);
    /* link dk -2, unsure */
    snprintf(t, sizeof t, "{\"kind\": \"link\", \"scroll\": \"S\", \"slice\": \"s1\", \"volume\": \"%s\", \"z\": %.1f, \"unsure\": true, \"a\": [%.1f, %.1f], \"b\": [%.1f, %.1f], \"dk\": -2}\n",
             vol, L0(z, 0), L0(30, 2), L0(70, 1), L0(36, 2), L0(60, 1));
    snprintf(p, sizeof p, "%s/marks/c-link.json", db); put(p, t);
    /* another scroll's ray: ignored */
    snprintf(t, sizeof t, "{\"kind\": \"ray\", \"scroll\": \"T\", \"slice\": \"s1\", \"volume\": \"%s\", \"z\": 4, \"w\": null, \"pts\": [[1, 1], [2, 2]]}\n", vol);
    snprintf(p, sizeof p, "%s/marks/d-other.json", db); put(p, t);

    char *av[] = {"ufsm", "annot-import", db, "S", fl, out, "--pins", "1", "--dir", "-1", "--w-off", "0.5", "--no-gate", "1", nullptr};
    CHECK(cmd_annot_import(14, av) == 0, "annot-import failed");
    size_t n; snprintf(p, sizeof p, "%s/pairs.f32", out); float *pr = rd(p, &n);
    CHECK(pr && n == 5 * 8, "pairs: %zu floats, want 5 records (2 ray steps, 2 trace steps, 1 link)", n);
    if (pr && n == 40) {
        /* ray steps: (z, uy, 60) -> (z, uy, 68) dW 1 n 1, (68) -> (76) */
        const float *r0 = pr, *r1 = pr + 8, *t0 = pr + 16, *l0 = pr + 32;
        CHECK(fabsf(r0[0] - z) < 1e-3f && fabsf(r0[1] - uy) < 1e-3f && fabsf(r0[2] - 60) < 1e-3f && fabsf(r0[5] - 68) < 1e-3f && r0[6] == 1 && r0[7] == 1,
              "ray step 0: %g %g %g -> %g %g %g dW %g n %g", r0[0], r0[1], r0[2], r0[3], r0[4], r0[5], r0[6], r0[7]);
        CHECK(fabsf(r1[2] - 68) < 1e-3f && fabsf(r1[5] - 76) < 1e-3f && r1[6] == 1, "ray step 1: x %g -> %g dW %g", r1[2], r1[5], r1[6]);
        CHECK(fabsf(t0[0] - z) < 1e-3f && fabsf(t0[1] - 20) < 1e-3f && fabsf(t0[2] - 70) < 1e-3f && fabsf(t0[4] - 24) < 1e-3f && t0[6] == 0 && t0[7] == 1,
              "trace step 0: z %g y %g x %g -> y %g dW %g n %g", t0[0], t0[1], t0[2], t0[4], t0[6], t0[7]);
        CHECK(fabsf(l0[1] - 70) < 1e-3f && fabsf(l0[2] - 30) < 1e-3f && fabsf(l0[4] - 60) < 1e-3f && fabsf(l0[5] - 36) < 1e-3f && l0[6] == -2 && l0[7] == 0.5f,
              "link: y %g x %g -> y %g x %g dk %g n %g (unsure: 0.5)", l0[1], l0[2], l0[4], l0[5], l0[6], l0[7]);
    }
    free(pr);
    snprintf(p, sizeof p, "%s/pins.f32", out); float *pi = rd(p, &n);
    CHECK(pi && n == 3 * 5, "pins: %zu floats, want the ray's 3 in-box points", n);
    for (int k = 0; pi && n == 15 && k < 3; k++) {
        const double th = atan2(uy - cy0, rx[k] - cx0), want = 3 + k + 0.5 - th / (2 * M_PI);
        CHECK(fabs(pi[5 * k + 3] - want) < 1e-4, "pin %d: U' %g, want %g", k, pi[5 * k + 3], want);
    }
    free(pi);
    snprintf(p, sizeof p, "%s/axisfix.txt", out); FILE *f = fopen(p, "r"); double fz = 0, fy = 0, fx = 0;
    CHECK(f && fscanf(f, "%lf %lf %lf", &fz, &fy, &fx) == 3 && fabs(fz - z) < 1e-3 && fabs(fy - uy) < 1e-3 && fabs(fx - ux) < 1e-3, "axisfix: %g %g %g", fz, fy, fx);
    if (f) fclose(f);
    snprintf(p, sizeof p, "%s/annot.json", out); f = fopen(p, "r"); size_t m = f ? fread(t, 1, sizeof t - 1, f) : 0; t[m] = 0; if (f) fclose(f);
    CHECK(strstr(t, "\"offset_vox\": 5.00") && strstr(t, "\"other_scroll\": 1") && strstr(t, "\"dropped_outside\": 1"), "annot.json: %s", t);
    /* --pins without --dir: refused */
    char *bv[] = {"ufsm", "annot-import", db, "S", fl, out, "--pins", "1", "--no-gate", "1", nullptr};
    CHECK(cmd_annot_import(10, bv) != 0, "--pins 1 without --dir accepted");
    char *cv[] = {"ufsm", "annot-import", db, "S", fl, out, nullptr};
    CHECK(cmd_annot_import(6, cv) != 0, "no --ref and no --no-gate accepted");
    if (!fails) { char cmd[700]; snprintf(cmd, sizeof cmd, "rm -rf %s", dir); if (system(cmd)) {} }
    printf("test_annotimport: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
