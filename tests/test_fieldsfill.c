/* field-fill (src/fieldsfill.c): a planar phase field (normal n, period P cells) with a hole slab across the sheets (phase 128 / 128):
   - where both sides agree, every hole cell gets the true phase back (|error| <= 0.03 turn) at a confidence >= --conf;
   - where the far side is slipped by 0.4 turn (a turn-count disagreement), the hole stays empty (rejected, not smeared);
   - cells without material stay 128; the confident cells are unchanged; the other planes are links. */
#include "store.h"
#include "z3w.h"
#include "zarr3.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int cmd_field_fill(int argc, char **argv);
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)

enum { D = 40, H = 36, W = 44 };
static uint8_t *rd(const char *dir, const char *k) {
    store *s = store_open(dir); z3 *z = s ? z3_open(s, k, nullptr) : nullptr; if (!z) return nullptr;
    uint8_t *o = malloc((size_t)D * H * W); const int64_t org[3] = {0, 0, 0}, n[3] = {D, H, W};
    if (z3_read(z, org, n, o, 1)) { free(o); o = nullptr; }
    z3_close(z); return o;
}
static const double n[3] = {0.6, 0.0, 0.8}, P = 16.0;   /* the sheet normal (z, y, x) and the period in cells */
static double u_of(int a, int b, int c) { (void)b; return n[0] * a + n[1] * b + n[2] * c; }
static int hole(int a, int b, int c) { const double u = u_of(a, b, c); return u >= 20 && u < 26; }
static int slip(int a, int b, int c) { return b >= 18 && u_of(a, b, c) >= 26; }
static double truth(int a, int b, int c) { return u_of(a, b, c) / P + (slip(a, b, c) ? 0.4 : 0); }   /* turns */

int main(void) {
    char tmp[] = "/tmp/test_fieldsfill_XXXXXX"; if (!mkdtemp(tmp)) return 1;
    char in[600], out[600], p[700]; snprintf(in, sizeof in, "%s/in", tmp); snprintf(out, sizeof out, "%s/out", tmp); mkdir(in, 0755);
    static const char *nm[10] = {"pc", "ps", "t0", "t1", "t2", "t3", "t4", "t5", "sp", "w"};
    const double tv[6] = {255 * n[0] * n[0], 255 * n[1] * n[1], 255 * n[2] * n[2], 255 * (0.5 + n[0] * n[1]), 255 * (0.5 + n[0] * n[2]), 255 * (0.5 + n[1] * n[2])};
    const int64_t sh[3] = {D, H, W}; uint8_t *sb = calloc(128 * 128 * 128, 1);
    for (int k = 0; k < 10; k++) {
        snprintf(p, sizeof p, "%s/%s", in, nm[k]); z3w *z = z3w_create(p, sh, 128, 0, k < 2 ? 128 : 0, nullptr); CHECK(z, "z3w %s", nm[k]);
        memset(sb, k < 2 ? 128 : 0, 128 * 128 * 128);
        for (int a = 0; a < D; a++) for (int b = 0; b < H; b++) for (int c = 0; c < W; c++) {
            const int mat = c >= 2; const double ph = 2 * M_PI * truth(a, b, c), cf = 0.9; uint8_t v = 0;
            if (k < 2) v = mat && !hole(a, b, c) ? (uint8_t)lround(128 + 127 * cf * (k ? sin(ph) : cos(ph))) : 128;
            else if (k < 8) v = mat ? (uint8_t)lround(tv[k - 2]) : 0;
            else if (k == 8) v = mat ? (uint8_t)lround(8 * P) : 0;
            else v = mat ? 255 : 0;
            sb[((size_t)a * 128 + b) * 128 + c] = v;
        }
        CHECK(z3w_write_shard(z, 0, 0, 0, sb, 1) == 0, "shard %s", nm[k]); z3w_close(z);
    }
    free(sb);
    snprintf(p, sizeof p, "%s/fields.json", in); FILE *f = fopen(p, "w");
    fprintf(f, "{\"format\": \"zarr\", \"origin\": [0, 0, 0], \"shape\": [%d, %d, %d], \"h\": 2, \"um\": 9.6, \"axis\": [[0, 0]]}\n", D, H, W); fclose(f);

    char *av[] = {"ufsm", "field-fill", in, out, "--conf", "0.3", "--threads", "3", nullptr};
    CHECK(cmd_field_fill(8, av) == 0, "field-fill");
    uint8_t *pc = rd(out, "pc"), *ps = rd(out, "ps"), *ipc = rd(in, "pc"), *ips = rd(in, "ps"); CHECK(pc && ps && ipc && ips, "read"); if (!pc || !ps || !ipc || !ips) return 1;
    double emax = 0, cmin = 1; long nh = 0, nfill = 0, nslip = 0, slipfilled = 0, changed = 0, nonmat = 0;
    for (int a = 0; a < D; a++) for (int b = 0; b < H; b++) for (int c = 0; c < W; c++) {
        const size_t i = ((size_t)a * H + b) * W + c; const int mat = c >= 2;
        if (!mat) { nonmat += pc[i] != 128 || ps[i] != 128; continue; }
        if (!hole(a, b, c)) { changed += pc[i] != ipc[i] || ps[i] != ips[i]; continue; }
        const double x = (pc[i] - 128.0) / 127, y = (ps[i] - 128.0) / 127, cf = hypot(x, y);
        /* the hole cell's walk along -n / +n stays in the box and on one side of the slip boundary (y < 18 cells far from it): judged */
        const int far = b < 15, near = b > 20;
        if (far && a >= 4 && a < D - 4 && c >= 8 && c < W - 4) {
            nh++; if (cf > 0) { nfill++; double e = atan2(y, x) / (2 * M_PI) - truth(a, b, c); e -= floor(e + 0.5); e = fabs(e); if (e > emax) emax = e; if (cf < cmin) cmin = cf; }
        }
        if (near && a >= 4 && a < D - 4 && c >= 8 && c < W - 4) { nslip++; slipfilled += cf > 0; }
    }
    CHECK(nh > 100 && nfill == nh, "filled %ld of %ld agreeing hole cells", nfill, nh);
    CHECK(emax <= 0.03, "max phase error %.4f turn", emax);
    CHECK(cmin >= 0.3, "min filled confidence %.3f", cmin);
    CHECK(nslip > 100 && slipfilled == 0, "%ld of %ld slipped hole cells filled (want 0: rejected)", slipfilled, nslip);
    CHECK(changed == 0, "%ld confident cells changed", changed);
    CHECK(nonmat == 0, "%ld cells without material changed", nonmat);
    char lk[700]; snprintf(p, sizeof p, "%s/t0", out); CHECK(readlink(p, lk, sizeof lk - 1) > 0, "t0 is not a link");
    snprintf(p, sizeof p, "%s/pc", out); struct stat st; CHECK(lstat(p, &st) == 0 && !S_ISLNK(st.st_mode), "pc should be written, not linked");
    printf("test_fieldsfill: hole %ld cells, max error %.4f turn, min conf %.3f, slipped %ld / %ld filled\n", nh, emax, cmin, slipfilled, nslip);
    free(pc); free(ps); free(ipc); free(ips);
    char cmd[700]; snprintf(cmd, sizeof cmd, "rm -rf -- '%s'", tmp); if (!strncmp(tmp, "/tmp/test_fieldsfill_", 21)) (void)!system(cmd);
    printf("%s\n", fails ? "test_fieldsfill: FAIL" : "test_fieldsfill: OK");
    return fails != 0;
}
