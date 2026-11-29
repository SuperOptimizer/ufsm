/* ufsm count-field (src/countfield.c) on a synthetic spiral: W = r / p - theta / 2 pi, radial normals, the true density; the phase
   skips every other sheet in one quadrant (it rotates at half the rate there). W from the density must count every sheet there,
   the output phase (R 0) must follow frac(W) where the phase is right, and --model must reproduce W (fit_W). */
#include "fit.h"
#include "fm_tol.h"
#include "afv.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/stat.h>

int cmd_count_field(int argc, char **argv);
int cmd_cf_demod(int argc, char **argv);
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

enum { D = 6, H = 96, W = 96, h = 2 };
static const double p = 8.0, cy0 = 48 * h, cx0 = 48 * h;   /* pitch (native voxels), axis at the box centre */
static int bad_quadrant(double th) { return th > 0.2 && th < M_PI / 2 - 0.2; }
static double trueW(double y, double x) { return hypot(y - cy0, x - cx0) / p - atan2(y - cy0, x - cx0) / (2 * M_PI); }

/* --cf-gpu 1 (src/nn_cf.cu) vs the CPU on the cf-ref recipe (--model-only, R 0, --phase-w 4, strided chunks): a 3D spiral with
   z-varying normals and phase noise. Pooled sums (--pool-cache) equal to ~1e-4 relative (the GPU sheet normal is fp32); the model's delta (U + gauge) agrees
   to << 1e-3 turn, like the CPU at another thread count (the CG sums in another order) */
int cf_gpu_ok(void) __attribute__((weak));
static float *read_f32(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) return nullptr; fseek(f, 0, SEEK_END); const long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *v = malloc(sz); *n = (size_t)sz / 4; if (fread(v, 1, sz, f) != (size_t)sz) { free(v); v = nullptr; } fclose(f); return v;
}
static void gpu_vs_cpu(const char *dir) {
    if (!cf_gpu_ok || !cf_gpu_ok()) { printf("test_countfield: no GPU, CPU only\n"); return; }
    enum { D2 = 40, H2 = 88, W2 = 104 };
    const size_t n = (size_t)D2 * H2 * W2; uint8_t *a[10]; for (int k = 0; k < 10; k++) a[k] = calloc(n, 1);
    unsigned rs = 7;
    for (int z = 0; z < D2; z++) for (int y = 0; y < H2; y++) for (int x = 0; x < W2; x++) {
        const size_t i = ((size_t)z * H2 + y) * W2 + x; const double cy = 44 * h + 6 * sin(z * 0.1), cx = 50 * h + 4 * cos(z * 0.07);
        const double py = (y + 0.5) * h, px = (x + 0.5) * h, ry = py - cy, rx = px - cx, r = hypot(ry, rx); if (r < 2 * p) continue;
        rs = rs * 1664525u + 1013904223u; const double nse = ((rs >> 8) / 16777216.0 - 0.5) * 0.3;
        const double Wt = r / p - atan2(ry, rx) / (2 * M_PI) + 0.02 * z, ph = Wt + nse, cf = 0.4 + 0.55 * fabs(sin(0.3 * x + 0.2 * z));
        a[0][i] = (uint8_t)lrint(128 + 127 * cf * cos(2 * M_PI * ph)); a[1][i] = (uint8_t)lrint(128 + 127 * cf * sin(2 * M_PI * ph));
        const double t = 0.3 * sin(0.05 * z), nz = sin(t), ny = cos(t) * ry / r, nx = cos(t) * rx / r;
        a[2][i] = (uint8_t)lrint(255 * nz * nz); a[3][i] = (uint8_t)lrint(255 * ny * ny); a[4][i] = (uint8_t)lrint(255 * nx * nx);
        a[5][i] = (uint8_t)lrint(255 * (0.5 + nz * ny)); a[6][i] = (uint8_t)lrint(255 * (0.5 + nz * nx)); a[7][i] = (uint8_t)lrint(255 * (0.5 + ny * nx));
        a[8][i] = (uint8_t)lrint(8 * p / h * (1 + 0.2 * sin(0.1 * y))); a[9][i] = (uint8_t)(150 + (rs >> 26));
    }
    const int na = D2 * h + 1; float *cyv = malloc(na * sizeof(float)), *cxv = malloc(na * sizeof(float));
    for (int k = 0; k < na; k++) { cyv[k] = (float)(44 * h + 6 * sin(k / (double)h * 0.1)); cxv[k] = (float)(50 * h + 4 * cos(k / (double)h * 0.07)); }
    char in[600]; snprintf(in, sizeof in, "%s/in3", dir);
    const long long org[3] = {0, 0, 0}; const int shp[3] = {D2, H2, W2};
    if (fit_fields_save(in, org, shp, h, 9.6, a, cyv, cxv, na)) { fails++; fprintf(stderr, "FAIL: cannot write the 3D input\n"); return; }
    /* 8-row chunks (--mem-gb: 12 B per cell held), every 2nd chunk for the model gauge */
    char mg[32]; snprintf(mg, sizeof mg, "%.9f", 8.5 * 12.0 * H2 * W2 / 1e9);
    static const char *tag[4] = {"cpu4", "cpu1", "gpu", "gpu-lowmem"}; static const char *thr[4] = {"4", "1", "4", "2"}, *gp[4] = {"0", "0", "1", "1"};
    float *dl[4] = {0}, *pcache[4] = {0}; size_t nd[4] = {0}, npc[4] = {0};
    for (int r = 0; r < 4; r++) {
        char mdir[640], pcf[640], pth[700]; snprintf(mdir, sizeof mdir, "%s/m-%s", dir, tag[r]); snprintf(pcf, sizeof pcf, "%s/pool-%s.bin", dir, tag[r]);
        char *av[] = {"ufsm", "count-field", in, "-", "--R", "0", "--pool", "4", "--phase-w", "4", "--iters", "1200", "--model", mdir, "--model-only", "1",
                      "--model-stride", "2", "--threads", (char *)thr[r], "--mem-gb", mg, "--cf-gpu", (char *)gp[r], "--pool-cache", pcf, "--rmin-um", "50", nullptr};
        if (r == 3) { setenv("UFSM_CF_POOL_GZ", "1", 1); setenv("UFSM_CF_CG_NOAP", "1", 1); }   /* (one solve row per upload group: double buffers; the CG without a stored A p) */
        CHECK(cmd_count_field(28, av) == 0, "count-field %s failed", tag[r]);
        unsetenv("UFSM_CF_POOL_GZ"); unsetenv("UFSM_CF_CG_NOAP");
        snprintf(pth, sizeof pth, "%s/delta.f32", mdir); dl[r] = read_f32(pth, &nd[r]); pcache[r] = read_f32(pcf, &npc[r]);
        CHECK(dl[r] && pcache[r], "%s: no model / pool cache", tag[r]);
    }
    if (dl[0] && dl[1] && dl[2] && pcache[0] && pcache[2] && nd[0] == nd[2] && nd[1] == nd[0] && npc[0] == npc[2]) {
        size_t pdiff = 0; double prel = 0;
        for (size_t i = 8; i < npc[0]; i++) if (pcache[0][i] != pcache[2][i]) { pdiff++; prel = fmax(prel, fabs(pcache[0][i] - pcache[2][i]) / fmax(1e-6, fabs(pcache[0][i]))); }
        double dg = 0, dt = 0; size_t ig = 0;
        for (size_t i = 0; i < nd[0]; i++) { dg = fmax(dg, fabs(dl[2][i] - dl[0][i])); dt = fmax(dt, fabs(dl[1][i] - dl[0][i])); ig += lround(dl[2][i]) != lround(dl[0][i]); }
        printf("test_countfield: GPU vs CPU: pooled sums %zu of %zu differ (max rel %.1e); model delta max |GPU - CPU| %.2e turn (CPU 1 vs 4 threads %.2e), integers differ at %zu of %zu lattice points\n",
               pdiff, npc[0] - 8, prel, dg, dt, ig, nd[0]);
        CHECK(prel < 1e-3, "pooled sums: %zu differ, max rel %.2e", pdiff, prel);   /* (the GPU's sheet normal is fp32: last-bit sums, rel ~1e-4 near zero) */
        CHECK(dg < 1e-3, "model delta GPU vs CPU max %.3e turn", dg);
        /* bit-identical under UFSM_STRICT_MATH; under fast math the two paths' kernels (k_cg1 / k_cg2, each inlining d_apply) contract
           differently, so the GPU-vs-CPU bounds above apply: delta within 1e-3 turn, pooled sums rel 1e-3 (tests/fm_tol.h) */
        CHECK(dl[3] && nd[3] == nd[2] && !fm_cmp_f32("low-memory delta", dl[2], dl[3], nd[2], 0, 1e-3) && pcache[3]
              && !fm_cmp_f32("low-memory pooled sums", pcache[2] + 8, pcache[3] + 8, npc[2] - 8, 1e-3, 1e-6),
              "GPU low-memory paths (upload groups, CG without A p) not identical to the default GPU run");
    } else CHECK(0, "model / pool cache sizes differ");
    for (int r = 0; r < 4; r++) { free(dl[r]); free(pcache[r]); }
    for (int k = 0; k < 10; k++) free(a[k]);
    free(cyv); free(cxv);
}

/* pass 1 / the GPU model pass in shard pieces (UFSM_CF_PIECE_ROWS, memopt 2026-11-18) against whole chunks (0): the pooled sums and
   the model's delta byte for byte, pieces dividing the 24-row chunks or not (8, 12, 16: the last piece short), the model pass in pieces
   (hh x w = 512 solve cells a row: any piece is whole 128-cell blocks); a piece whose GPU pooling fails redoes its chunk on the CPU */
static void pieces_vs_chunks(const char *dir) {
    if (!cf_gpu_ok || !cf_gpu_ok()) { printf("test_countfield: no GPU, pieces not tested\n"); return; }
    enum { D2 = 48, H2 = 64, W2 = 128 };
    const size_t n = (size_t)D2 * H2 * W2; uint8_t *a[10]; for (int k = 0; k < 10; k++) a[k] = calloc(n, 1);
    unsigned rs = 11;
    for (int z = 0; z < D2; z++) for (int y = 0; y < H2; y++) for (int x = 0; x < W2; x++) {
        const size_t i = ((size_t)z * H2 + y) * W2 + x; const double cy = 32 * h + 3 * sin(z * 0.1), cx = 64 * h + 5 * cos(z * 0.07);
        const double py = (y + 0.5) * h, px = (x + 0.5) * h, ry = py - cy, rx = px - cx, r = hypot(ry, rx); if (r < 2 * p) continue;
        rs = rs * 1664525u + 1013904223u; const double nse = ((rs >> 8) / 16777216.0 - 0.5) * 0.3;
        const double Wt = r / p - atan2(ry, rx) / (2 * M_PI) + 0.02 * z, ph = Wt + nse, cf = 0.4 + 0.55 * fabs(sin(0.3 * x + 0.2 * z));
        a[0][i] = (uint8_t)lrint(128 + 127 * cf * cos(2 * M_PI * ph)); a[1][i] = (uint8_t)lrint(128 + 127 * cf * sin(2 * M_PI * ph));
        const double t = 0.3 * sin(0.05 * z), nz = sin(t), ny = cos(t) * ry / r, nx = cos(t) * rx / r;
        a[2][i] = (uint8_t)lrint(255 * nz * nz); a[3][i] = (uint8_t)lrint(255 * ny * ny); a[4][i] = (uint8_t)lrint(255 * nx * nx);
        a[5][i] = (uint8_t)lrint(255 * (0.5 + nz * ny)); a[6][i] = (uint8_t)lrint(255 * (0.5 + nz * nx)); a[7][i] = (uint8_t)lrint(255 * (0.5 + ny * nx));
        a[8][i] = (uint8_t)lrint(8 * p / h * (1 + 0.2 * sin(0.1 * y))); a[9][i] = (uint8_t)(150 + (rs >> 26));
    }
    const int na = D2 * h + 1; float *cyv = malloc(na * sizeof(float)), *cxv = malloc(na * sizeof(float));
    for (int k = 0; k < na; k++) { cyv[k] = (float)(32 * h + 3 * sin(k / (double)h * 0.1)); cxv[k] = (float)(64 * h + 5 * cos(k / (double)h * 0.07)); }
    char in[600]; snprintf(in, sizeof in, "%s/in5", dir);
    const long long org[3] = {0, 0, 0}; const int shp[3] = {D2, H2, W2};
    if (fit_fields_save(in, org, shp, h, 9.6, a, cyv, cxv, na)) { fails++; fprintf(stderr, "FAIL: cannot write the pieces input\n"); return; }
    char mg[32]; snprintf(mg, sizeof mg, "%.9f", 24.5 * 12.0 * H2 * W2 / 1e9);   /* 24-row chunks (--model-only: 12 B per cell) */
    static const char *rp[7] = {"0", "8", "12", "16", "16", "8", "0"}, *pf[7] = {"", "", "", "", "", "32", ""};   /* (run 5: the piece at row 32 fails; run 6: the CPU) */
    float *dl[7] = {0}, *pc[7] = {0}; size_t nd[7] = {0}, npc[7] = {0};
    for (int r = 0; r < 7; r++) {
        char mdir[640], pcf[640], pth[700]; snprintf(mdir, sizeof mdir, "%s/m5-%d", dir, r); snprintf(pcf, sizeof pcf, "%s/pool5-%d.bin", dir, r);
        char *av[] = {"ufsm", "count-field", in, "-", "--R", "0", "--pool", "4", "--phase-w", "4", "--iters", "600", "--model", mdir, "--model-only", "1",
                      "--model-stride", r == 4 ? "2" : "1", "--threads", "4", "--mem-gb", mg, "--cf-gpu", r == 6 ? "0" : "1", "--pool-cache", pcf, "--rmin-um", "50", nullptr};
        setenv("UFSM_CF_PIECE_ROWS", rp[r], 1); if (*pf[r]) setenv("UFSM_CF_TEST_PFAIL", pf[r], 1);
        CHECK(cmd_count_field(28, av) == 0, "count-field pieces %s failed", rp[r]);
        unsetenv("UFSM_CF_PIECE_ROWS"); unsetenv("UFSM_CF_TEST_PFAIL");
        snprintf(pth, sizeof pth, "%s/delta.f32", mdir); dl[r] = read_f32(pth, &nd[r]); pc[r] = read_f32(pcf, &npc[r]);
        CHECK(dl[r] && pc[r], "pieces %s: no model / pool cache", rp[r]);
    }
    for (int r = 1; r < 4; r++) if (dl[r] && pc[r] && dl[0] && pc[0]) {
        size_t pd = 0, dd = 0, fp = (size_t)-1; for (size_t i = 0; i < npc[0] && npc[r] == npc[0]; i++) if (pc[r][i] != pc[0][i]) { pd++; if (fp == (size_t)-1) fp = i; }
        for (size_t i = 0; i < nd[0] && nd[r] == nd[0]; i++) dd += dl[r][i] != dl[0][i];
        if (pd || dd) printf("test_countfield: pieces %s: %zu pooled values differ (first %zu), %zu delta values\n", rp[r], pd, fp, dd);
        CHECK(nd[r] == nd[0] && npc[r] == npc[0] && !memcmp(dl[r], dl[0], nd[0] * 4) && !memcmp(pc[r], pc[0], npc[0] * 4),
              "pieces of %s rows: pooled sums / model delta not the whole-chunk bytes", rp[r]); }
    {   /* the stride-2 model pass in pieces vs whole chunks (the pool cache from run 0 is the same sums: read back) */
        char mdir[640], pcf[640], pth[700]; snprintf(mdir, sizeof mdir, "%s/m5-s2", dir); snprintf(pcf, sizeof pcf, "%s/pool5-3.bin", dir);
        char *av[] = {"ufsm", "count-field", in, "-", "--R", "0", "--pool", "4", "--phase-w", "4", "--iters", "600", "--model", mdir, "--model-only", "1",
                      "--model-stride", "2", "--threads", "4", "--mem-gb", mg, "--cf-gpu", "1", "--pool-cache", pcf, "--rmin-um", "50", nullptr};
        setenv("UFSM_CF_PIECE_ROWS", "0", 1); CHECK(cmd_count_field(28, av) == 0, "count-field stride 2 whole chunks failed"); unsetenv("UFSM_CF_PIECE_ROWS");
        size_t ns2 = 0; snprintf(pth, sizeof pth, "%s/delta.f32", mdir); float *d2 = read_f32(pth, &ns2);
        CHECK(d2 && dl[4] && ns2 == nd[4] && !memcmp(d2, dl[4], ns2 * 4), "stride-2 model pass in pieces not the whole-chunk bytes");
        free(d2);
    }
    if (pc[5] && pc[0] && pc[6] && npc[5] == npc[0] && npc[6] == npc[0]) {   /* the failed piece's chunk on the CPU: the CPU run's bytes there, the GPU's elsewhere */
        const size_t cells = (size_t)(H2 / 4) * (W2 / 4), nl0 = (size_t)(D2 / 4) * cells; size_t ndiff = 0, ncpu = 0;   /* (S, G0..G2 after the 8-float header; chunk [24, 48) = solve rows 6..11) */
        for (size_t i = 8; i < npc[0]; i++) { const size_t zr = (i - 8) % nl0 / cells; const int in_c = zr >= 6 && zr < 12; ndiff += pc[5][i] != (in_c ? pc[6][i] : pc[0][i]); ncpu += in_c && pc[6][i] != pc[0][i]; }
        printf("test_countfield: pieces: a failed piece's chunk on the CPU: %zu values off (the CPU's in the chunk, %zu of them differ from the GPU's)\n", ndiff, ncpu);
        CHECK(!ndiff && ncpu, "piece CPU fallback: %zu values are neither the CPU's in the chunk nor the GPU's outside", ndiff);
    } else CHECK(0, "piece CPU fallback: no pool cache");
    printf("test_countfield: pieces of 8 / 12 / 16 rows: pooled sums and model delta equal the whole-chunk run byte for byte\n");
    for (int r = 0; r < 7; r++) { free(dl[r]); free(pc[r]); }
    for (int k = 0; k < 10; k++) free(a[k]);
    free(cyv); free(cxv);
}

/* no direction evidence (2026-11-14): no rings for the prior (all-zero fields), no --dir, no phase / w4 loops: count-field REFUSES (returns 2)
   instead of guessing +1 (fibfit: a wrong hand hops two sheets per turn), strict or not; --dir-default-ok 1 is the explicit opt-in. The child
   passes the return value through (a strict-defaults exit(3) would show as 3, i.e. a guess that was not refused). */
static void defaulted_dir(const char *dir) {
    enum { D3 = 6, H3 = 48, W3 = 48 }; const size_t n = (size_t)D3 * H3 * W3; uint8_t *a[10]; for (int k = 0; k < 10; k++) a[k] = calloc(n, 1);
    const int na = D3 * h + 1; float *cyv = calloc(na, sizeof(float)), *cxv = calloc(na, sizeof(float));
    char in[600], out[600]; snprintf(in, sizeof in, "%s/in0", dir); snprintf(out, sizeof out, "%s/out0", dir);
    const long long org[3] = {0, 0, 0}; const int shp[3] = {D3, H3, W3};
    if (fit_fields_save(in, org, shp, h, 9.6, a, cyv, cxv, na)) { fails++; fprintf(stderr, "FAIL: cannot write the empty input\n"); return; }
    fflush(stdout); fflush(stderr);
    const pid_t c = fork();
    if (c == 0) {
        char *av[] = {"ufsm", "count-field", in, out, "--R", "0", "--pool", "1", "--threads", "1", "--rmin-um", "0", "--cf-gpu", "0", nullptr};
        setenv("UFSM_STRICT_DEFAULTS", "1", 1); freopen("/dev/null", "w", stdout);
        const int r = cmd_count_field(14, av); _exit(r < 0 ? 255 : r & 255);
    }
    int st = 0; waitpid(c, &st, 0);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 2, "count-field without rings or --dir: want the direction REFUSED (2), got exit %d (raw status %d)", WIFEXITED(st) ? WEXITSTATUS(st) : -1, st);
    for (int k = 0; k < 10; k++) free(a[k]);
    free(cyv); free(cxv);
}

/* --cf-robust (globwind 11-27): a density defect inside a bounded lens of the spiral (r ra..rb cells, theta 0.2..1.4; sp x fac: merged
   sheets fac 2 / 4 under-count, extra sheets fac 1/2 over-count, a thin 2-sheet lens at fac 2 misses one sheet) and the true phase
   everywhere. Least squares spreads the lens' missing / extra turns over the sector beyond it; the L1 (IRLS) edges carry the count
   around the lens. Returns the share of sector cells beyond the lens (r rb + 2 .. 44 cells, theta 0.4..1.2) whose W is > 0.5 turn
   off (gauge from the defect-free lower half); *inside: the same inside the lens */
static double lens_err(const char *dir, const char *tag, double fac, double ra, double rb, const char *rk, double *inside) {
    const size_t n = (size_t)D * H * W; uint8_t *a[10]; for (int k = 0; k < 10; k++) a[k] = calloc(n, 1);
    for (int z = 0; z < D; z++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const size_t i = ((size_t)z * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, ry = py - cy0, rx = px - cx0, r = hypot(ry, rx);
        if (r < 3 * p) continue;
        const double th = atan2(ry, rx), Wt = trueW(py, px), ny = ry / r, nx = rx / r;
        a[0][i] = (uint8_t)lrint(128 + 127 * 0.9 * cos(2 * M_PI * Wt)); a[1][i] = (uint8_t)lrint(128 + 127 * 0.9 * sin(2 * M_PI * Wt));
        a[3][i] = (uint8_t)lrint(255 * ny * ny); a[4][i] = (uint8_t)lrint(255 * nx * nx); a[5][i] = a[6][i] = 128; a[7][i] = (uint8_t)lrint(255 * (0.5 + ny * nx));
        const int in = r > ra * h && r < rb * h && th > 0.2 && th < 1.4;
        a[8][i] = (uint8_t)lrint((in ? fac : 1) * 8 * p / h); a[9][i] = 255;
    }
    const int na = D * h + 1; float cy[D * h + 1], cx[D * h + 1]; for (int k = 0; k < na; k++) { cy[k] = (float)cy0; cx[k] = (float)cx0; }
    const long long org[3] = {0, 0, 0}; const int shp[3] = {D, H, W};
    char in[600], o[700], pth[800]; snprintf(in, sizeof in, "%s/in_lens_%s", dir, tag); snprintf(o, sizeof o, "%s/out_lens_%s_%s", dir, tag, rk);
    CHECK(!fit_fields_save(in, org, shp, h, 9.6, a, cy, cx, na), "save the lens fields");
    for (int k = 0; k < 10; k++) free(a[k]);
    char *av[] = {"ufsm", "count-field", in, o, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--cf-robust", (char *)rk, nullptr};
    CHECK(cmd_count_field(18, av) == 0, "count-field (lens %s, --cf-robust %s) failed", tag, rk);
    snprintf(pth, sizeof pth, "%s/wc.f32", o); size_t nw = 0; float *w3 = read_f32(pth, &nw);
    if (!w3 || nw != n) { CHECK(0, "no wc.f32 (lens %s)", tag); free(w3); *inside = 1; return 1; }
    double gs = 0; int gc = 0, ne = 0, nb = 0, ni = 0, nbi = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
        if (w3[i] == w3[i] && r > 8 * h && r < 44 * h && th < -0.4 && th > -2.7) { gs += w3[i] - trueW(py, px); gc++; }
    }
    const double g0 = gc ? gs / gc : 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
        if (!(w3[i] == w3[i]) || th < 0.4 || th > 1.2) continue;
        const int off = fabs(w3[i] - trueW(py, px) - g0) > 0.5;
        if (r > (rb + 2) * h && r < 44 * h) { ne++; nb += off; }
        if (r > (ra + 1) * h && r < (rb - 1) * h) { ni++; nbi += off; }
    }
    free(w3); *inside = ni ? (double)nbi / ni : 1;
    return ne ? (double)nb / ne : 1;
}
static void robust_lens(const char *dir) {
    static const struct { const char *tag; double fac, ra, rb; } L[] = {{"merge4", 4, 16, 28}, {"merge2", 2, 16, 28}, {"extra", 0.5, 16, 28}, {"miss1", 2, 20, 28}};
    for (int c = 0; c < 4; c++) {
        double i0, i1; const double e0 = lens_err(dir, L[c].tag, L[c].fac, L[c].ra, L[c].rb, "0", &i0), e1 = lens_err(dir, L[c].tag, L[c].fac, L[c].ra, L[c].rb, "8", &i1);
        printf("test_countfield: lens %-6s (sp x %.2g, r %.0f..%.0f cells): W off > 0.5 turn beyond the lens: L2 %.3f, --cf-robust 8 %.3f; inside %.3f / %.3f\n",
               L[c].tag, L[c].fac, L[c].ra, L[c].rb, e0, e1, i0, i1);
        CHECK(e1 < 0.05, "lens %s: --cf-robust leaves %.3f of the cells beyond the lens > 0.5 turn off (L2 %.3f)", L[c].tag, e1, e0);
        if (c == 0 || c == 2) CHECK(e0 > 0.5, "lens %s: the defect should break L2 beyond the lens (%.3f off)", L[c].tag, e0);
    }
}
/* --orient psi (globwind 11-28): a flattened spiral (an Archimedean spiral squashed to 0.2 of its height, the axis 8 cells off its centre
   inside the core), the kind of cross-section PHerc1299 has. A guard: psi orientation must count this ideal spiral as well as the radial
   one does (an affine squash never flips n . r, so radial is right here too; the real gain is on folded / warped sheets, measured on
   PHerc1299 with ufsm xs-wind). Share of material cells whose W is > 0.5 turn off the truth (modal integer gauge) */
static double flat_err(const char *dir, const char *orient) {
    enum { FD = 4, FH = 80, FW = 200 }; const double fp = 24.0, sq = 0.2, fcy = 40 * h, fcx = 100 * h, aoff = 8;   /* (axis 8 cells off the spiral centre, inside the core) */
    const size_t n = (size_t)FD * FH * FW; uint8_t *a[10]; for (int k = 0; k < 10; k++) a[k] = calloc(n, 1);
    double *Wt = malloc(n / FD * sizeof(double));
    for (int y = 0; y < FH; y++) for (int x = 0; x < FW; x++) {
        const double py = (y + 0.5) * h - fcy, px = (x + 0.5) * h - fcx, uy = py / sq, r = hypot(uy, px);
        const size_t j = (size_t)y * FW + x; Wt[j] = NAN; if (r < 3 * fp || r > 92 * h) continue;
        const double th = atan2(uy, px), W_ = r / fp - th / (2 * M_PI);
        /* grad W in the squashed frame: d/dy = (dW/duy) / sq */
        const double gx = px / (r * fp) + uy / (r * r) / (2 * M_PI), gu = uy / (r * fp) - px / (r * r) / (2 * M_PI), gy = gu / sq, gl = hypot(gy, gx);
        const double ny = gy / gl, nx = gx / gl; Wt[j] = W_;
        for (int z = 0; z < FD; z++) { const size_t i = (size_t)z * FH * FW + j;
            a[0][i] = (uint8_t)lrint(128 + 127 * 0.9 * cos(2 * M_PI * W_)); a[1][i] = (uint8_t)lrint(128 + 127 * 0.9 * sin(2 * M_PI * W_));
            a[3][i] = (uint8_t)lrint(255 * ny * ny); a[4][i] = (uint8_t)lrint(255 * nx * nx); a[5][i] = a[6][i] = 128; a[7][i] = (uint8_t)lrint(255 * (0.5 + ny * nx));
            const double spc = 8.0 / (h * gl); a[8][i] = (uint8_t)lrint(spc > 255 ? 255 : spc); a[9][i] = 255; }
    }
    const int na = FD * h + 1; float cy[FD * h + 1], cx[FD * h + 1]; for (int k = 0; k < na; k++) { cy[k] = (float)fcy; cx[k] = (float)(fcx + aoff * h); }
    const long long org[3] = {0, 0, 0}; const int shp[3] = {FD, FH, FW};
    char in[600], o[700], pth[800]; snprintf(in, sizeof in, "%s/in_flat", dir); snprintf(o, sizeof o, "%s/out_flat_%s", dir, orient);
    CHECK(!fit_fields_save(in, org, shp, h, 9.6, a, cy, cx, na), "save the flat fields");
    for (int k = 0; k < 10; k++) free(a[k]);
    char *av[] = {"ufsm", "count-field", in, o, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--orient", (char *)orient, nullptr};
    CHECK(cmd_count_field(18, av) == 0, "count-field (flat, --orient %s) failed", orient);
    snprintf(pth, sizeof pth, "%s/wc.f32", o); size_t nw = 0; float *w3 = read_f32(pth, &nw);
    if (!w3 || nw != n) { CHECK(0, "no wc.f32 (flat %s)", orient); free(w3); free(Wt); return 1; }
    double gr = 0, gi = 0; for (size_t j = 0; j < n / FD; j++) { const float v = w3[(size_t)2 * FH * FW + j]; if (Wt[j] == Wt[j] && v == v) { gr += cos(2 * M_PI * (v - Wt[j])); gi += sin(2 * M_PI * (v - Wt[j])); } }
    const double g = atan2(gi, gr) / (2 * M_PI); size_t nc = 0, nb = 0; double off[64] = {0}; int noff[64] = {0};
    for (size_t j = 0; j < n / FD; j++) { const float v = w3[(size_t)2 * FH * FW + j]; if (!(Wt[j] == Wt[j]) || !(v == v)) continue;
        const double e = v - Wt[j] - g; const long k = lround(e); if (k > -32 && k < 32) { off[k + 32] += 1; noff[k + 32]++; } (void)off; }
    int km = 32; for (int k = 0; k < 64; k++) if (noff[k] > noff[km]) km = k;   /* the integer gauge: the modal offset */
    for (size_t j = 0; j < n / FD; j++) { const float v = w3[(size_t)2 * FH * FW + j]; if (!(Wt[j] == Wt[j]) || !(v == v)) continue; nc++; nb += fabs(v - Wt[j] - g - (km - 32)) > 0.5; }
    free(w3); free(Wt); return nc ? (double)nb / nc : 1;
}
static void flat_orient(const char *dir) {
    const double er = flat_err(dir, "radial"), ep = flat_err(dir, "psi");
    printf("test_countfield: flattened spiral (squash 0.2, axis off-centre): W > 0.5 turn off: --orient radial %.3f, psi %.3f\n", er, ep);
    CHECK(ep < 0.02 && er < 0.02, "flattened spiral: %.3f (psi) / %.3f (radial) of the cells > 0.5 turn off", ep, er);
}
int main(void) {
    setenv("UFSM_STRICT_DEFAULTS", "1", 1);   /* the golden runs guess nothing */
    char tmpl[] = "/tmp/test_countfield_XXXXXX"; char *dir = mkdtemp(tmpl); if (!dir) return 1;
    char in[512], out[512], mdir[512]; snprintf(in, sizeof in, "%s/in", dir); snprintf(out, sizeof out, "%s/out", dir); snprintf(mdir, sizeof mdir, "%s/model", dir);
    const size_t n = (size_t)D * H * W; uint8_t *a[10]; for (int k = 0; k < 10; k++) a[k] = calloc(n, 1);
    for (int z = 0; z < D; z++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const size_t i = ((size_t)z * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, ry = py - cy0, rx = px - cx0, r = hypot(ry, rx);
        if (r < 3 * p) continue;
        const double th = atan2(ry, rx), Wt = trueW(py, px), ph = bad_quadrant(th) ? Wt / 2 : Wt;   /* the phase skips sheets in one quadrant */
        a[0][i] = (uint8_t)lrint(128 + 127 * 0.9 * cos(2 * M_PI * ph)); a[1][i] = (uint8_t)lrint(128 + 127 * 0.9 * sin(2 * M_PI * ph));
        const double nz = 0, ny = ry / r, nx = rx / r;   /* n n^T planes: n_z^2 n_y^2 n_x^2, 0.5 + n_z n_y, 0.5 + n_z n_x, 0.5 + n_y n_x */
        a[2][i] = (uint8_t)lrint(255 * nz * nz); a[3][i] = (uint8_t)lrint(255 * ny * ny); a[4][i] = (uint8_t)lrint(255 * nx * nx);
        a[5][i] = (uint8_t)lrint(255 * (0.5 + nz * ny)); a[6][i] = (uint8_t)lrint(255 * (0.5 + nz * nx)); a[7][i] = (uint8_t)lrint(255 * (0.5 + ny * nx));
        a[8][i] = (uint8_t)lrint(8 * p / h); a[9][i] = 255;   /* sp = 8 spacing / h; material */
    }
    const int na = D * h + 1; float *cy = malloc(na * sizeof(float)), *cx = malloc(na * sizeof(float)); for (int k = 0; k < na; k++) { cy[k] = (float)cy0; cx[k] = (float)cx0; }
    const long long org[3] = {0, 0, 0}; const int shp[3] = {D, H, W};
    if (fit_fields_save(in, org, shp, h, 9.6, a, cy, cx, na)) { fprintf(stderr, "cannot write the input\n"); return 1; }
    char *av[] = {"ufsm", "count-field", in, out, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--model", mdir, "--model-R", "4", "--rmin-um", "0", nullptr};
    CHECK(cmd_count_field(18, av) == 0, "count-field failed");
    char pth[600]; snprintf(pth, sizeof pth, "%s/wc.f32", out); FILE *f = fopen(pth, "rb"); float *wc = malloc(n * sizeof(float));
    CHECK(f && fread(wc, sizeof(float), n, f) == n, "no wc.f32"); if (f) fclose(f);
    fit_fields_buf ob; CHECK(fit_fields_load(out, 0, 0, 1, &ob) == 0, "cannot load the output");
    /* counts along radial segments (r 12 .. 36 cells) in the bad quadrant: W_out vs truth, and the input phase's count */
    double emax = 0, ph_err = 0, gerr = 0; int ng = 0;
    for (int k = 0; k < 8; k++) {
        const double th = 0.3 + k * (M_PI / 2 - 0.6) / 7, r0 = 12 * h, r1 = 36 * h;
        const int y0 = (int)((cy0 + r0 * sin(th)) / h), x0 = (int)((cx0 + r0 * cos(th)) / h), y1 = (int)((cy0 + r1 * sin(th)) / h), x1 = (int)((cx0 + r1 * cos(th)) / h);
        const size_t i0 = ((size_t)2 * H + y0) * W + x0, i1 = ((size_t)2 * H + y1) * W + x1;
        const double tw = trueW((y1 + 0.5) * h, (x1 + 0.5) * h) - trueW((y0 + 0.5) * h, (x0 + 0.5) * h), cw = wc[i1] - wc[i0];
        if (fabs(cw - tw) > emax) emax = fabs(cw - tw);
        ph_err = fmax(ph_err, fabs(tw / 2 - tw));
    }
    CHECK(emax < 0.3, "bad-quadrant count: W off by %.3f turns over 24 cells (the phase alone by %.2f)", emax, ph_err);
    /* the good quadrants: the output phase = the input phase (= frac W) up to the gauge, little error */
    for (int y = 0; y < H; y += 3) for (int x = 0; x < W; x += 3) {
        const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
        if (r < 6 * p || r > 44 * h || th > -0.2) continue;   /* lower half: phase right */
        const double po = atan2((ob.f.ps[i] - 128) / 127.0, (ob.f.pc[i] - 128) / 127.0) / (2 * M_PI); double e = po - trueW(py, px); e -= round(e);
        gerr += fabs(e); ng++;
    }
    CHECK(ng > 100 && gerr / ng < 0.08, "output phase vs frac W where the phase is right: mean |error| %.3f turns (%d cells)", ng ? gerr / ng : 1, ng);
    /* the model: fit_W reproduces W_out's differences */
    fit_model *m = fit_load(mdir); CHECK(m != nullptr, "no model");
    if (m) {
        double me = 0; int nm = 0;
        for (int k = 0; k < 200; k++) {
            const double th = -2.9 + 2.6 * k / 200, r = (14 + (k % 20)) * h, py = cy0 + r * sin(th), px = cx0 + r * cos(th);
            const int y = (int)(py / h), x = (int)(px / h); const size_t i = ((size_t)3 * H + y) * W + x; if (!(wc[i] == wc[i])) continue;
            const double d = fit_W(m, 3.5 * h, (y + 0.5) * h, (x + 0.5) * h) - wc[i]; me += fabs(d - round(d)); nm++;
        }
        CHECK(nm > 100 && me / nm < 0.15, "model W vs wc: mean |frac error| %.3f (%d points)", nm ? me / nm : 1, nm);
        /* ufsm cf-demod (audit ugeom #2 / #5): the model with a 0.3-turn sub-turn error -> --out restores the phase's sub-turn where the
           phase is right (lower half), integers kept; no z drift on this z-invariant spiral; a model with W rising 0.1 turn per native
           voxel of height (along the radial sheets) trips --drift-max */
        char m2[600], m3[600], m4[600]; snprintf(m2, sizeof m2, "%s/model_off", dir); snprintf(m3, sizeof m3, "%s/model_dm", dir); snprintf(m4, sizeof m4, "%s/model_dz", dir);
        const size_t nl = (size_t)m->lz * m->ly * m->lx;
        for (size_t j = 0; j < nl; j++) m->delta[j] += 0.3f;
        CHECK(fit_save(m, m2) == 0, "cannot save the offset model");
        char *ad[] = {"ufsm", "cf-demod", m2, in, "--out", m3, "--R", "1", "--step", "1", "--band", "2", "--drift-max", "0.3", "--threads", "2", nullptr};
        CHECK(cmd_cf_demod(16, ad) == 0, "cf-demod on the z-invariant spiral failed or saw a drift");
        fit_model *md = fit_load(m3), *mo = fit_load(m2); CHECK(md && mo, "no cf-demod model");
        if (md && mo) {
            double eo = 0, ed = 0, ei = 0; int nd = 0;
            for (int y = 0; y < H; y += 3) for (int x = 0; x < W; x += 3) {
                const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
                if (r < 6 * p || r > 44 * h || th > -0.3) continue;
                double a = fit_W(mo, 3.5 * h, py, px) - trueW(py, px), b = fit_W(md, 3.5 * h, py, px) - trueW(py, px);
                ei += fabs(round(b) - round(a - 0.3)); a -= round(a); b -= round(b); eo += fabs(a); ed += fabs(b); nd++;
            }
            printf("test_countfield: cf-demod: |frac error| %.3f -> %.3f turn over %d cells, integer changes %.3f\n", eo / nd, ed / nd, nd, ei / nd);
            CHECK(nd > 100 && ed / nd < 0.08 && eo / nd > 0.2 && ei / nd < 0.05, "cf-demod: |frac error| %.3f -> %.3f, integer changes %.3f", eo / nd, ed / nd, ei / nd);
        }
        if (md) fit_free(md);
        {   /* --L 1: the same on a lattice refined 2x (the model's delta resampled exactly) */
            char m5[600]; snprintf(m5, sizeof m5, "%s/model_dm1", dir);
            char *al[] = {"ufsm", "cf-demod", m2, in, "--out", m5, "--R", "2", "--L", "1", "--step", "1", "--threads", "2", nullptr};
            CHECK(cmd_cf_demod(14, al) == 0, "cf-demod --L 1 failed");
            fit_model *m1 = fit_load(m5); CHECK(m1 && m1->L == 1, "cf-demod --L 1: no model / lattice %d", m1 ? m1->L : -1);
            if (m1 && mo) { double ed = 0; int nd = 0;
                for (int y = 0; y < H; y += 3) for (int x = 0; x < W; x += 3) {
                    const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
                    if (r < 6 * p || r > 44 * h || th > -0.3) continue;
                    double b = fit_W(m1, 3.5 * h, py, px) - trueW(py, px); b -= round(b); ed += fabs(b); nd++; }
                CHECK(nd > 100 && ed / nd < 0.08, "cf-demod --L 1: |frac error| %.3f", ed / nd); }
            if (m1) fit_free(m1);
        }
        if (mo) fit_free(mo);
        for (int a = 0; a < m->lz; a++) for (size_t j = 0; j < (size_t)m->ly * m->lx; j++) m->delta[(size_t)a * m->ly * m->lx + j] += (float)(0.1 * a * m->L);
        CHECK(fit_save(m, m4) == 0, "cannot save the drift model");
        char *az[] = {"ufsm", "cf-demod", m4, in, "--step", "1", "--band", "2", "--drift-max", "0.3", "--threads", "2", nullptr};
        CHECK(cmd_cf_demod(12, az) == 3, "cf-demod: a W rising 0.1 turn per voxel of height did not trip --drift-max");
        fit_free(m);
    }
    fit_fields_free(&ob);
    {   /* --rho-scale 0.75: the density count scaled (radial W differences x 0.75 in the lower half; W only, no phase targets) */
        char out2[600]; snprintf(out2, sizeof out2, "%s/out_rs", dir);
        char *av2[] = {"ufsm", "count-field", in, out2, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--rho-scale", "0.75", "--cf-gpu", "0", nullptr};
        CHECK(cmd_count_field(18, av2) == 0, "count-field --rho-scale failed");
        snprintf(pth, sizeof pth, "%s/wc.f32", out2); FILE *f2 = fopen(pth, "rb"); float *w2 = malloc(n * sizeof(float));
        CHECK(f2 && fread(w2, sizeof(float), n, f2) == n, "no wc.f32 (--rho-scale)"); if (f2) fclose(f2);
        double rs = 0; int nr = 0;
        for (int k = 0; k < 8; k++) {
            const double th = -2.8 + k * 2.4 / 7, r0 = 12 * h, r1 = 36 * h;
            const int y0 = (int)((cy0 + r0 * sin(th)) / h), x0 = (int)((cx0 + r0 * cos(th)) / h), y1 = (int)((cy0 + r1 * sin(th)) / h), x1 = (int)((cx0 + r1 * cos(th)) / h);
            const size_t i0 = ((size_t)2 * H + y0) * W + x0, i1 = ((size_t)2 * H + y1) * W + x1;
            const double tw = trueW((y1 + 0.5) * h, (x1 + 0.5) * h) - trueW((y0 + 0.5) * h, (x0 + 0.5) * h);
            if (w2[i0] == w2[i0] && w2[i1] == w2[i1] && tw > 1) { rs += (w2[i1] - w2[i0]) / tw; nr++; }
        }
        CHECK(nr >= 4 && fabs(rs / nr - 0.75) < 0.05, "--rho-scale 0.75: radial count ratio %.3f (%d segments)", nr ? rs / nr : 0, nr);
        /* --pool-split / --rho-solve / --rho-map (geocount 11-15): the density term's sums kept apart, rescaled at the solve without
           re-pooling. No --phase-w here, so G is the density term alone and K x the split sums is --rho-scale K's pooling up to float
           rounding (K x a sum vs a sum of K x terms): wc equal to << 1e-3 turn. Run A pools once into --pool-cache (+ .dens) unscaled;
           B (--rho-solve 0.75) and C (--rho-map, 0.75 in every cell) reuse it */
        char pc[640], o7[640], o8[640], o9[640], rmap[640]; snprintf(pc, sizeof pc, "%s/pool_split.bin", dir); snprintf(rmap, sizeof rmap, "%s/rho_map.f32", dir);
        snprintf(o7, sizeof o7, "%s/out_ps", dir); snprintf(o8, sizeof o8, "%s/out_rsolve", dir); snprintf(o9, sizeof o9, "%s/out_rmap", dir);
        char *a7[] = {"ufsm", "count-field", in, o7, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--pool-split", "1", "--pool-cache", pc, nullptr};
        CHECK(cmd_count_field(20, a7) == 0, "count-field --pool-split 1 failed");
        int hd[6] = {0}; FILE *pf = fopen(pc, "rb"); CHECK(pf && fread(hd, sizeof hd, 1, pf) == 1, "no --pool-cache header"); if (pf) fclose(pf);
        char dn[700]; snprintf(dn, sizeof dn, "%s.dens", pc); size_t ndn = 0; float *dens = read_f32(dn, &ndn);
        const size_t nl0 = (size_t)hd[0] * hd[1] * hd[2];
        CHECK(dens && nl0 > 0 && ndn == 4 * nl0, "--pool-split: %s holds %zu floats, want 4 x %zu", dn, ndn, nl0); free(dens);
        float *km = malloc(nl0 * sizeof(float)); for (size_t i = 0; i < nl0; i++) km[i] = 0.75f;
        FILE *mf = fopen(rmap, "wb"); CHECK(mf && fwrite(km, sizeof(float), nl0, mf) == nl0, "write the --rho-map"); if (mf) fclose(mf); free(km);
        char *a8[] = {"ufsm", "count-field", in, o8, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--rho-solve", "0.75", "--pool-cache", pc, nullptr};
        CHECK(cmd_count_field(20, a8) == 0, "count-field --rho-solve 0.75 failed");
        char *a9[] = {"ufsm", "count-field", in, o9, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--rho-map", rmap, "--pool-cache", pc, nullptr};
        CHECK(cmd_count_field(20, a9) == 0, "count-field --rho-map failed");
        /* --rho-r (fix0332 11-17): a flat radial profile 0.75 == --rho-solve 0.75 (same solve, K per cell); a bad profile refused */
        char o10[640]; snprintf(o10, sizeof o10, "%s/out_rhor", dir);
        char *a10[] = {"ufsm", "count-field", in, o10, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--rho-r", "0:0.75,5:0.75", "--pool-cache", pc, nullptr};
        CHECK(cmd_count_field(20, a10) == 0, "count-field --rho-r failed");
        char o11[640]; snprintf(o11, sizeof o11, "%s/out_rhor_bad", dir);
        char *a11[] = {"ufsm", "count-field", in, o11, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--rho-r", "2:1.1,1:1.2", "--pool-cache", pc, nullptr};
        CHECK(cmd_count_field(20, a11) != 0, "count-field --rho-r with decreasing radii accepted");
        { snprintf(pth, sizeof pth, "%s/wc.f32", o10); size_t n10 = 0; float *w10 = read_f32(pth, &n10); snprintf(pth, sizeof pth, "%s/wc.f32", o8); size_t n8 = 0; float *w8 = read_f32(pth, &n8);
          CHECK(w10 && w8 && n10 == n && n8 == n, "no wc.f32 (--rho-r / --rho-solve)");
          if (w10 && w8 && n10 == n && n8 == n) { double d = 0; for (size_t i = 0; i < n; i++) if (w8[i] == w8[i]) d = fmax(d, fabs(w10[i] - w8[i]));
              printf("test_countfield: --rho-r flat 0.75 vs --rho-solve 0.75 %.2e turn\n", d); CHECK(d < 1e-5, "--rho-r flat vs --rho-solve: %.3e turn", d); }
          free(w10); free(w8); }
        const char *ov[3] = {o7, o8, o9}; float *wv[3] = {0}; size_t nv[3] = {0};
        for (int v = 0; v < 3; v++) { snprintf(pth, sizeof pth, "%s/wc.f32", ov[v]); wv[v] = read_f32(pth, &nv[v]); CHECK(wv[v] && nv[v] == n, "no wc.f32 in %s", ov[v]); }
        if (wv[0] && wv[1] && wv[2] && nv[0] == n && nv[1] == n && nv[2] == n) {
            double d0 = 0, d1 = 0, d2 = 0; size_t nn = 0;   /* d0: split, unscaled vs the plain run (wc); d1 / d2: --rho-solve / --rho-map vs --rho-scale */
            for (size_t i = 0; i < n; i++) { if (!(w2[i] == w2[i]) || !(wc[i] == wc[i])) continue; nn++;
                d0 = fmax(d0, fabs(wv[0][i] - wc[i])); d1 = fmax(d1, fabs(wv[1][i] - w2[i])); d2 = fmax(d2, fabs(wv[2][i] - w2[i])); }
            printf("test_countfield: --pool-split vs plain %.2e, --rho-solve 0.75 vs --rho-scale 0.75 %.2e, --rho-map vs --rho-scale %.2e turn (%zu cells)\n", d0, d1, d2, nn);
            CHECK(nn > n / 4 && d0 < 1e-3 && d1 < 1e-3 && d2 < 1e-3, "split / rho-solve / rho-map wc vs the pooled references: %.3e %.3e %.3e turn", d0, d1, d2);
        }
        for (int v = 0; v < 3; v++) free(wv[v]);
        free(w2);
    }
    {   /* same-sheet pairs (--fibers --cf-fib): the density under-counts a band (r 16..28 cells) in one sector (sp x 4: 0.75 of its 3 sheets),
           so W beyond it is off there; fibres along the true sheets (arcs across the sector, every 4th sheet, r 20..44 cells) tie the
           sector to its neighbours. Integer W errors (wc - W true - gauge, rounded) beyond the band in the sector: without vs with */
        char in3[600], o3[700], o4[700], fibp[700]; snprintf(in3, sizeof in3, "%s/in_band", dir); snprintf(o3, sizeof o3, "%s/out_nofib", dir); snprintf(o4, sizeof o4, "%s/out_fib", dir); snprintf(fibp, sizeof fibp, "%s/arcs.fib", dir);
        uint8_t sp0[D * H * W]; memcpy(sp0, a[8], n);
        for (int z = 0; z < D; z++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            const size_t i = ((size_t)z * H + y) * W + x; const double ry = (y + 0.5) * h - cy0, rx = (x + 0.5) * h - cx0, r = hypot(ry, rx), th = atan2(ry, rx);
            if (a[9][i] && r > 16 * h && r < 28 * h && th > 0.2 && th < 1.4) a[8][i] = (uint8_t)lrint(4 * 8 * p / h);
        }
        uint8_t *ph0 = malloc(2 * n); memcpy(ph0, a[0], n); memcpy(ph0 + n, a[1], n);
        for (size_t i = 0; i < n; i++) if (a[9][i]) {   /* (the true phase everywhere here: the pairs' job is the count, not the phase skip) */
            const int y = (int)(i / W % H), x = (int)(i % W); const double Wt = trueW((y + 0.5) * h, (x + 0.5) * h);
            a[0][i] = (uint8_t)lrint(128 + 127 * 0.9 * cos(2 * M_PI * Wt)); a[1][i] = (uint8_t)lrint(128 + 127 * 0.9 * sin(2 * M_PI * Wt)); }
        CHECK(!fit_fields_save(in3, org, shp, h, 9.6, a, cy, cx, na), "save the band fields");
        memcpy(a[8], sp0, n); memcpy(a[0], ph0, n); memcpy(a[1], ph0 + n, n); free(ph0);
        fib_set fs = {0}; int cap = 4096; fs.off = malloc(512 * sizeof(int)); fs.fam = calloc(512, 1); fs.pts = malloc((size_t)cap * 3 * sizeof(float)); fs.off[0] = 0;
        for (int k = 3; k < 12; k += 1) for (int zz = 1; zz < D * h; zz += 4) {   /* sheet W = k: r = p (k + th / 2 pi), th -0.6 .. 2.2 */
            for (double th = -0.6; th <= 2.2; th += 0.02) {
                const double r = p * (k + th / (2 * M_PI)); if (r < 20 * h || r > 44 * h) continue;
                if (fs.npts == cap) { cap *= 2; fs.pts = realloc(fs.pts, (size_t)cap * 3 * sizeof(float)); }
                fs.pts[3 * fs.npts] = (float)(zz + 0.5); fs.pts[3 * fs.npts + 1] = (float)(cy0 + r * sin(th)); fs.pts[3 * fs.npts + 2] = (float)(cx0 + r * cos(th)); fs.npts++;
            }
            if (fs.npts > fs.off[fs.n]) { fs.n++; fs.off[fs.n] = fs.npts; }
        }
        CHECK(!fib_save(fibp, &fs), "save the arcs"); const int nfib = fs.n; free(fs.off); free(fs.fam); free(fs.pts);
        double err[2] = {1, 1};
        for (int v = 0; v < 2; v++) {
            char *av3[] = {"ufsm", "count-field", in3, v ? o4 : o3, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--fibers", fibp, "--cf-fib", v ? "4" : "0", nullptr};
            CHECK(cmd_count_field(20, av3) == 0, "count-field (band, --cf-fib %s) failed", v ? "4" : "0");
            snprintf(pth, sizeof pth, "%s/wc.f32", v ? o4 : o3); FILE *f3 = fopen(pth, "rb"); float *w3 = malloc(n * sizeof(float));
            CHECK(f3 && fread(w3, sizeof(float), n, f3) == n, "no wc.f32 (band)"); if (f3) fclose(f3);
            double gs = 0, gc = 0; int ne = 0, nb = 0; double me = 0;   /* the gauge from the lower half (no band there), then the sector beyond the band */
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
                if (!(w3[i] == w3[i]) || r < 8 * h || r > 44 * h) continue;
                if (th < -0.4 && th > -2.7) { gs += w3[i] - trueW(py, px); gc++; }
            }
            const double g0 = gc ? gs / gc : 0;
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
                if (!(w3[i] == w3[i]) || r < 30 * h || r > 44 * h || th < 0.4 || th > 1.2) continue;
                ne++; nb += fabs(w3[i] - trueW(py, px) - g0) > 0.5; me += fabs(w3[i] - trueW(py, px) - g0);
            }
            err[v] = ne ? (double)nb / ne : 1; free(w3);
            printf("band under-count, --cf-fib %s (%d arcs): W off by > 0.5 turn on %.3f of %d sector cells beyond the band, mean |error| %.3f\n", v ? "4" : "0", nfib, err[v], ne, ne ? me / ne : 0);
        }
        CHECK(err[0] > 0.3, "the band under-count should break the sector without pairs (%.3f off)", err[0]);
        CHECK(err[1] < 0.05, "the fibre pairs should restore the sector (%.3f off with --cf-fib 4)", err[1]);
    }
    {   /* --cf-fib-split (ledger #5): the band under-count above, its arcs now hop one sheet out at th 0.8 (a tracer crossing a gap:
           every arc ties sheet k to k + 1 as one). Unsplit, the wrong ties break the sector; --cf-fib-split 0.5 cuts each arc at the hop
           (the turn estimate rho n . dx along it jumps ~1 there) and the halves restore it as the clean arcs do; the clean arcs keep
           every pair (no cut: n . dx ~ 0 along a sheet). Same error measure as the band test. */
        char in3[600], fh[700], fc[700]; snprintf(in3, sizeof in3, "%s/in_band", dir); snprintf(fh, sizeof fh, "%s/arcs_hop.fib", dir); snprintf(fc, sizeof fc, "%s/arcs.fib", dir);
        fib_set fs = {0}; int cap = 4096; fs.off = malloc(512 * sizeof(int)); fs.fam = calloc(512, 1); fs.pts = malloc((size_t)cap * 3 * sizeof(float)); fs.off[0] = 0;
        for (int k = 3; k < 12; k += 1) for (int zz = 1; zz < D * h; zz += 4) {
            for (double th = -0.6; th <= 2.2; th += 0.02) {
                const double r = p * (k + (th > 0.8) + th / (2 * M_PI)); if (r < 20 * h || r > 44 * h) continue;
                if (fs.npts == cap) { cap *= 2; fs.pts = realloc(fs.pts, (size_t)cap * 3 * sizeof(float)); }
                fs.pts[3 * fs.npts] = (float)(zz + 0.5); fs.pts[3 * fs.npts + 1] = (float)(cy0 + r * sin(th)); fs.pts[3 * fs.npts + 2] = (float)(cx0 + r * cos(th)); fs.npts++;
            }
            if (fs.npts > fs.off[fs.n]) { fs.n++; fs.off[fs.n] = fs.npts; }
        }
        CHECK(!fib_save(fh, &fs), "save the hopping arcs"); free(fs.off); free(fs.fam); free(fs.pts);
        const char *vf[3] = {fh, fh, fc}, *vs[3] = {"0", "0.5", "0.5"}, *vn[3] = {"hopping arcs, no split", "hopping arcs, --cf-fib-split 0.5", "clean arcs, --cf-fib-split 0.5"}; double err[3] = {1, 1, 1};
        for (int v = 0; v < 3; v++) {
            char o[700]; snprintf(o, sizeof o, "%s/out_fsplit%d", dir, v);
            char *av[] = {"ufsm", "count-field", in3, o, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--fibers", (char *)vf[v], "--cf-fib", "4",
                          "--cf-fib-split", (char *)vs[v], nullptr};
            CHECK(cmd_count_field(22, av) == 0, "count-field (%s) failed", vn[v]);
            snprintf(pth, sizeof pth, "%s/wc.f32", o); size_t nw = 0; float *w3 = read_f32(pth, &nw); CHECK(w3 && nw == n, "no wc.f32 (%s)", vn[v]); if (!w3 || nw != n) { free(w3); continue; }
            double gs = 0, gc = 0, me = 0; int ne = 0, nb = 0;
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
                if (!(w3[i] == w3[i]) || r < 8 * h || r > 44 * h) continue;
                if (th < -0.4 && th > -2.7) { gs += w3[i] - trueW(py, px); gc++; }
            }
            const double g0 = gc ? gs / gc : 0;
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
                if (!(w3[i] == w3[i]) || r < 30 * h || r > 44 * h || th < 0.4 || th > 1.2) continue;
                ne++; nb += fabs(w3[i] - trueW(py, px) - g0) > 0.5; me += fabs(w3[i] - trueW(py, px) - g0);
            }
            err[v] = ne ? (double)nb / ne : 1; free(w3);
            printf("band under-count, %s: W off by > 0.5 turn on %.3f of %d sector cells beyond the band, mean |error| %.3f\n", vn[v], err[v], ne, ne ? me / ne : 0);
        }
        CHECK(err[0] > 0.3, "the hopping arcs should break the sector unsplit (%.3f off)", err[0]);
        CHECK(err[1] < 0.05, "--cf-fib-split 0.5 should restore the sector from the hopping arcs (%.3f off)", err[1]);
        CHECK(err[2] < 0.05, "--cf-fib-split 0.5 on the clean arcs should keep them working (%.3f off)", err[2]);
    }
    {   /* GT anchors (--anchor-pairs / --anchor-pins, ufsm gt-anchors' records; anchors-20261118) on the band under-count above: radial
           pairs 2 sheets apart across the band in the sector (dU = 2, gauge-free), or pins U' = r / p (U = W + theta / 2 pi) in and out
           of the sector; both should restore the sector beyond the band as the fibres do. A wrong pair target (dU = 1) should not. */
        char in3[600], pa[700], pi_[700], pw[700]; snprintf(in3, sizeof in3, "%s/in_band", dir); snprintf(pa, sizeof pa, "%s/anc_pairs.f32", dir); snprintf(pi_, sizeof pi_, "%s/anc_pins.f32", dir); snprintf(pw, sizeof pw, "%s/anc_wrong.f32", dir);
        FILE *fa = fopen(pa, "wb"), *fi = fopen(pi_, "wb"), *fw = fopen(pw, "wb"); int npa = 0, npi = 0;
        for (int zz = 2; zz < D * h; zz += 8) for (double th = 0.25; th < 1.4; th += 0.1) for (int k = 2; k < 12; k++) {
            const double ra = p * (k + th / (2 * M_PI)), rb = p * (k + 2 + th / (2 * M_PI)); if (ra < 12 * h || rb > 40 * h) continue;
            const float rec[8] = {zz + 0.5f, (float)(cy0 + ra * sin(th)), (float)(cx0 + ra * cos(th)), zz + 0.5f, (float)(cy0 + rb * sin(th)), (float)(cx0 + rb * cos(th)), 2, 1};
            fwrite(rec, 4, 8, fa); npa++; float rw[8]; memcpy(rw, rec, sizeof rw); rw[6] = 1; fwrite(rw, 4, 8, fw);
        }
        for (int zz = 2; zz < D * h; zz += 8) for (double th = -3.0; th < 3.1; th += 0.15) for (double r = 10 * h; r < 44 * h; r += 2.5 * h) {
            const float rec[5] = {zz + 0.5f, (float)(cy0 + r * sin(th)), (float)(cx0 + r * cos(th)), (float)(r / p), 1}; fwrite(rec, 4, 5, fi); npi++;
        }
        fclose(fa); fclose(fi); fclose(fw);
        const char *vf[3] = {"--anchor-pairs", "--anchor-pins", "--anchor-pairs"}, *vp[3] = {pa, pi_, pw}, *vn[3] = {"pairs dU 2", "pins", "pairs dU 1 (wrong)"}; double err[3];
        for (int v = 0; v < 3; v++) {
            char o[700]; snprintf(o, sizeof o, "%s/out_anc%d", dir, v);
            char *av[] = {"ufsm", "count-field", in3, o, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", (char *)vf[v], (char *)vp[v], "--anchor-w", "10", nullptr};
            CHECK(cmd_count_field(20, av) == 0, "count-field (band, %s) failed", vn[v]);
            snprintf(pth, sizeof pth, "%s/wc.f32", o); FILE *f3 = fopen(pth, "rb"); float *w3 = malloc(n * sizeof(float));
            CHECK(f3 && fread(w3, sizeof(float), n, f3) == n, "no wc.f32 (anchors)"); if (f3) fclose(f3);
            double gs = 0, gc = 0; int ne = 0, nb = 0;
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
                if (!(w3[i] == w3[i]) || r < 8 * h || r > 44 * h) continue;
                if (th < -0.4 && th > -2.7) { gs += w3[i] - trueW(py, px); gc++; }
            }
            const double g0 = gc ? gs / gc : 0;
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
                if (!(w3[i] == w3[i]) || r < 30 * h || r > 40 * h || th < 0.4 || th > 1.2) continue;
                ne++; nb += fabs(w3[i] - trueW(py, px) - g0) > 0.5;
            }
            err[v] = ne ? (double)nb / ne : 1; free(w3);
            printf("band under-count, GT anchors %s (%d pairs / %d pins): W off by > 0.5 turn on %.3f of %d sector cells beyond the band\n", vn[v], npa, npi, err[v], ne);
        }
        CHECK(err[0] < 0.05, "radial GT pairs (dU 2) should restore the sector (%.3f off)", err[0]);
        CHECK(err[1] < 0.05, "GT pins should restore the sector (%.3f off)", err[1]);
        CHECK(err[2] > 0.3, "wrong pairs (dU 1) should not (%.3f off)", err[2]);
    }
    {   /* annotator rays (ufsm annot-import, annotcf-20261128) on the band under-count: a db of hand rays from the umbilicus through the
           sector, one point per sheet (W + 1 per point) in level-0 voxels of a 2.4 um volume (the fields are 9.6 um: x 4), imported as
           --anchor-pairs; they should restore the sector beyond the band as the GT pairs do. --axis-fix with the umbilicus on the axis
           moves nothing */
        int cmd_annot_import(int argc, char **argv);
        char in3[600], db[700], ad[700], o[700], q[800]; snprintf(in3, sizeof in3, "%s/in_band", dir); snprintf(db, sizeof db, "%s/annot_db", dir); snprintf(ad, sizeof ad, "%s/annot_out", dir);
        mkdir(db, 0775); snprintf(q, sizeof q, "%s/marks", db); mkdir(q, 0775); snprintf(q, sizeof q, "%s/umbilicus", db); mkdir(q, 0775);
        int nray = 0;
        for (int zz = 2; zz < D * h; zz += 4) {
            const double zl = (zz + 0.5) * 4;
            snprintf(q, sizeof q, "%s/umbilicus/z%d.json", db, zz); FILE *fu = fopen(q, "w");
            if (fu) { fprintf(fu, "{\"scroll\": \"S\", \"x\": %.2f, \"y\": %.2f, \"z\": %.2f}\n", cx0 * 4, cy0 * 4, zl); fclose(fu); }
            for (double th = 0.3; th < 1.35; th += 0.15) {
                snprintf(q, sizeof q, "%s/marks/r%d_%03d.json", db, zz, (int)lrint(th * 100)); FILE *fm = fopen(q, "w"); if (!fm) continue;
                fprintf(fm, "{\"kind\": \"ray\", \"scroll\": \"S\", \"slice\": \"z%d\", \"volume\": \"S/volumes/x-2.4um-y.zarr\", \"z\": %.2f, \"w\": null, \"unsure\": false, "
                            "\"origin\": [%.2f, %.2f], \"pts\": [", zz, zl, cx0 * 4, cy0 * 4);
                int np = 0;
                for (int k = 1; k < 12; k++) { const double r = p * (k + th / (2 * M_PI)); if (r < 12 * h || r > 42 * h) continue;
                    fprintf(fm, "%s[%.2f, %.2f]", np++ ? ", " : "", (cx0 + r * cos(th)) * 4, (cy0 + r * sin(th)) * 4); }
                fprintf(fm, "]}\n"); fclose(fm); nray++;
            }
        }
        int nwrong = 0;   /* a ray that skips every other sheet (lower half, where the solve is right): its steps should be held out */
        {   snprintf(q, sizeof q, "%s/marks/wrong.json", db); FILE *fm = fopen(q, "w");
            if (fm) { const double th = -1.5; fprintf(fm, "{\"kind\": \"ray\", \"scroll\": \"S\", \"slice\": \"z2\", \"volume\": \"S/volumes/x-2.4um-y.zarr\", \"z\": %.2f, \"w\": null, \"pts\": [", 2.5 * 4);
                int np = 0; for (int k = 2; k < 12; k += 2) { const double r = p * (k + th / (2 * M_PI)); if (r < 12 * h || r > 42 * h) continue;
                    fprintf(fm, "%s[%.2f, %.2f]", np++ ? ", " : "", (cx0 + r * cos(th)) * 4, (cy0 + r * sin(th)) * 4); }
                fprintf(fm, "]}\n"); fclose(fm); nwrong = np - 1; } }
        char mb[800]; snprintf(mb, sizeof mb, "%s/annot_base_model", dir); snprintf(o, sizeof o, "%s/out_annot_base", dir);
        char *ab[] = {"ufsm", "count-field", in3, o, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--model", mb, nullptr};
        CHECK(cmd_count_field(18, ab) == 0, "count-field (band, the ref for the gate) failed");
        char *ai[] = {"ufsm", "annot-import", db, "S", in3, ad, "--ref", mb, nullptr};
        CHECK(cmd_annot_import(8, ai) == 0, "annot-import (band) failed");
        {   char rv[800], t[16384]; snprintf(rv, sizeof rv, "%s/review.json", ad); FILE *fr = fopen(rv, "r"); const size_t m = fr ? fread(t, 1, sizeof t - 1, fr) : 0; t[m] = 0; if (fr) fclose(fr);
            int held = 0, heldw = 0; for (const char *c = strstr(t, "\"mark\""); c; c = strstr(c + 1, "\"mark\"")) { held++; heldw += !strncmp(c, "\"mark\": \"wrong\"", 15); }
            printf("annot-import gate: %d ray steps held for review (%d of the %d steps of the sheet-skipping ray)\n", held, heldw, nwrong);
            /* (the band's own true steps are held too where the ref under-counts them by >= 0.5 per step: the review list's job) */
            CHECK(nwrong >= 2 && heldw == nwrong, "the gate should hold the skipping ray's %d steps (held %d, %d of them its)", nwrong, held, heldw); }
        {   /* after the review: the skipping ray deleted, the band rays kept (--no-gate) */
            snprintf(q, sizeof q, "%s/marks/wrong.json", db); unlink(q);
            char *ac[] = {"ufsm", "annot-import", db, "S", in3, ad, "--no-gate", "1", nullptr}; CHECK(cmd_annot_import(8, ac) == 0, "annot-import --no-gate (band) failed"); }
        char pf[800], af[800]; snprintf(pf, sizeof pf, "%s/pairs.f32", ad); snprintf(af, sizeof af, "%s/axisfix.txt", ad);
        double err = 1; snprintf(o, sizeof o, "%s/out_annot", dir);
        char *av[] = {"ufsm", "count-field", in3, o, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--anchor-pairs", pf, "--anchor-w", "10",
                      "--axis-fix", af, "--model", q, nullptr};
        snprintf(q, sizeof q, "%s/out_annot_model", dir);
        CHECK(cmd_count_field(24, av) == 0, "count-field (band, annotator rays) failed");
        { int cmd_annot_check(int argc, char **argv); char *ac[] = {"ufsm", "annot-check", pf, q, nullptr}; CHECK(cmd_annot_check(4, ac) == 0, "annot-check failed"); }
        snprintf(pth, sizeof pth, "%s/wc.f32", o); FILE *f3 = fopen(pth, "rb"); float *w3 = malloc(n * sizeof(float));
        CHECK(f3 && fread(w3, sizeof(float), n, f3) == n, "no wc.f32 (annotator rays)"); if (f3) fclose(f3);
        double gs = 0, gc = 0; int ne = 0, nb = 0;
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
            if (!(w3[i] == w3[i]) || r < 8 * h || r > 44 * h) continue;
            if (th < -0.4 && th > -2.7) { gs += w3[i] - trueW(py, px); gc++; }
        }
        const double g0 = gc ? gs / gc : 0;
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
            if (!(w3[i] == w3[i]) || r < 30 * h || r > 40 * h || th < 0.4 || th > 1.2) continue;
            ne++; nb += fabs(w3[i] - trueW(py, px) - g0) > 0.5;
        }
        err = ne ? (double)nb / ne : 1; free(w3);
        printf("band under-count, annotator rays (%d rays via annot-import): W off by > 0.5 turn on %.3f of %d sector cells beyond the band\n", nray, err, ne);
        CHECK(err < 0.05, "annotator rays should restore the sector (%.3f off)", err);
    }
    {   /* a masked outer sector (geo-outer 2026-11-14: a zeroed CT under a tight SAM mask): r > MR cells and th in (0.2, 1.4) carry no
           data (material 0). Same-sheet arcs (every sheet, r 20..44 cells, th -0.6..2.2) run from the data into it. W has no data there
           (its edges hold only the theta term: radially flat), so with the arcs kept (--cf-fib-nodata keep) the sheets' data parts beside
           the sector are pulled; dropped (default), the pairs on data cells only, W there follows the density. Integer W errors in the
           data cells beside the sector (r 30..44, th 1.5..2.2 and -0.6..0.1), the gauge from the lower half */
        char in4[600], o5[700], o6[700], fibq[700]; snprintf(in4, sizeof in4, "%s/in_mask", dir); snprintf(o5, sizeof o5, "%s/out_mkeep", dir); snprintf(o6, sizeof o6, "%s/out_mdrop", dir); snprintf(fibq, sizeof fibq, "%s/arcs_m.fib", dir);
        const double MR = 30;
        uint8_t *sv[10]; for (int k = 0; k < 10; k++) { sv[k] = malloc(n); memcpy(sv[k], a[k], n); }
        for (size_t i = 0; i < n; i++) {
            const int y = (int)(i / W % H), x = (int)(i % W); const double ry = (y + 0.5) * h - cy0, rx = (x + 0.5) * h - cx0, r = hypot(ry, rx), th = atan2(ry, rx);
            if (a[9][i]) { const double Wt = trueW((y + 0.5) * h, (x + 0.5) * h);   /* (the true phase: the count is what is tested) */
                a[0][i] = (uint8_t)lrint(128 + 127 * 0.9 * cos(2 * M_PI * Wt)); a[1][i] = (uint8_t)lrint(128 + 127 * 0.9 * sin(2 * M_PI * Wt)); }
            if (r > MR * h && th > 0.2 && th < 1.4) { for (int k = 0; k < 10; k++) a[k][i] = 0; a[0][i] = a[1][i] = 128; }
        }
        CHECK(!fit_fields_save(in4, org, shp, h, 9.6, a, cy, cx, na), "save the masked fields");
        for (int k = 0; k < 10; k++) { memcpy(a[k], sv[k], n); free(sv[k]); }
        fib_set fs = {0}; int cap = 4096; fs.off = malloc(1024 * sizeof(int)); fs.fam = calloc(1024, 1); fs.pts = malloc((size_t)cap * 3 * sizeof(float)); fs.off[0] = 0;
        for (int k = 3; k < 12; k++) for (int zz = 1; zz < D * h; zz += 4) {
            for (double th = -0.6; th <= 2.2; th += 0.02) {
                const double r = p * (k + th / (2 * M_PI)); if (r < 20 * h || r > 44 * h) continue;
                if (fs.npts == cap) { cap *= 2; fs.pts = realloc(fs.pts, (size_t)cap * 3 * sizeof(float)); }
                fs.pts[3 * fs.npts] = (float)(zz + 0.5); fs.pts[3 * fs.npts + 1] = (float)(cy0 + r * sin(th)); fs.pts[3 * fs.npts + 2] = (float)(cx0 + r * cos(th)); fs.npts++;
            }
            if (fs.npts > fs.off[fs.n]) { fs.n++; fs.off[fs.n] = fs.npts; }
        }
        CHECK(!fib_save(fibq, &fs), "save the masked-test arcs"); free(fs.off); free(fs.fam); free(fs.pts);
        double err[2] = {1, 1}, msk[2] = {0, 0};
        for (int v = 0; v < 2; v++) {
            char *av5[] = {"ufsm", "count-field", in4, v ? o6 : o5, "--R", "0", "--dir", "1", "--pool", "1", "--threads", "4", "--rmin-um", "0", "--cf-gpu", "0", "--fibers", fibq, "--cf-fib", "4",
                           "--cf-fib-nodata", v ? "drop" : "keep", nullptr};
            CHECK(cmd_count_field(22, av5) == 0, "count-field (masked sector, %s) failed", v ? "drop" : "keep");
            snprintf(pth, sizeof pth, "%s/wc.f32", v ? o6 : o5); FILE *f5 = fopen(pth, "rb"); float *w5 = malloc(n * sizeof(float));
            CHECK(f5 && fread(w5, sizeof(float), n, f5) == n, "no wc.f32 (masked)"); if (f5) fclose(f5);
            double gs = 0, gc = 0; int ne = 0, nb = 0, nm = 0, nmb = 0;
            for (int pass = 0; pass < 2; pass++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                const size_t i = ((size_t)3 * H + y) * W + x; const double py = (y + 0.5) * h, px = (x + 0.5) * h, r = hypot(py - cy0, px - cx0), th = atan2(py - cy0, px - cx0);
                if (!(w5[i] == w5[i]) || r < 8 * h || r > 44 * h) continue;
                const double e = w5[i] - trueW(py, px);
                if (!pass) { if (th < -0.9 && th > -2.7 && r < MR * h) { gs += e; gc++; } continue; }
                const double g0 = gc ? gs / gc : 0;
                if (r > MR * h && th > 0.2 && th < 1.4) { nm++; nmb += fabs(e - g0) > 0.5; continue; }
                if (r < 31 * h || !((th > 1.5 && th < 2.2) || (th > -0.6 && th < 0.1))) continue;
                ne++; nb += fabs(e - g0) > 0.5;
            }
            err[v] = ne ? (double)nb / ne : 1; msk[v] = nm ? (double)nmb / nm : 0; free(w5);
            printf("masked sector, pairs %s: W off by > 0.5 turn on %.3f of %d data cells beside the sector (%.3f of %d masked cells)\n", v ? "dropped" : "kept", err[v], ne, msk[v], nm);
        }
        CHECK(err[1] < 0.05, "no-data pairs dropped: the data cells beside the masked sector should keep their count (%.3f off)", err[1]);
    }
    robust_lens(dir);
    flat_orient(dir);
    gpu_vs_cpu(dir);
    pieces_vs_chunks(dir);
    defaulted_dir(dir);
    char cmd[700]; snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir); if (system(cmd)) {}
    for (int k = 0; k < 10; k++) free(a[k]);
    free(cy); free(cx); free(wc);
    if (fails) { fprintf(stderr, "test_countfield: %d failures\n", fails); return 1; }
    printf("test_countfield: OK (bad-quadrant count error %.3f turns vs the phase's %.2f)\n", emax, ph_err);
    return 0;
}
