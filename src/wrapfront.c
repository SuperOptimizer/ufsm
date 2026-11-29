/* ufsm wrap-front <wraps-dir> --box z,y,x,nz,ny,nx --phase ROOT KEY [--phase-div S] --ct ROOT KEY --axis A.json [--axis-div D] [--iso 64]
                   [--face-d 2] [--tag T] [--out F.tsv]
   How close wrap surfaces sit to the GT sheet FRONTS (2026-11-28, user: "snap the windings to the fronts of sheets"; the front metric
   of the atlas-mini snap eval). The GT recto face is atlas-rvscore --gt-face recto's (src/atlas.c): papyrus (CT >= --iso) on the GT
   phase raster's recto half-turn (phase < 126, known: not 255) whose voxel --face-d towards the axis is void (CT < iso), over the box
   + 16. For every wrap vertex (wNNN.sfc or tifxyz directories of <wraps-dir>; coordinates = the CT's voxels, the box's frame) inside the
   box on known GT phase: its distance to the nearest GT face voxel (exact EDT, trilinear-free: the vertex's nearest voxel). Prints the
   median, p90, mean and the shares within 1 / 2 / 4 voxels, over all vertices ("all") and per wrap with --per 1; --out appends a row:
   tag box n median p90 mean le1 le2 le4. Axis z / y / x are divided by --axis-div (an axis in finer voxels than the CT). CPU. */
#include "edt.h"
#include "imgops.h"
#include "optcheck.h"
#include "sources.h"
#include "store.h"
#include "tiffw.h"
#include "zarr3.h"
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *wf_opt(int argc, char **argv, const char *name, const char *def) { for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(name))) return argv[i + 1]; return def; }
static int wf_idx(int argc, char **argv, const char *name) { for (int i = 2; i < argc; i++) if (!strcmp(argv[i], opt_n(name))) return i; return -1; }
static int wf_cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static float *wf_plain(const char *p, int *w, int *h) { return img_read_f32(p, w, h); }

/* a uint8 box of ROOT KEY (out of the array: 0) */
static uint8_t *wf_load(const char *root, const char *key, const int64_t o[3], const int64_t n[3]) {
    store *s = store_open(root); if (!s) { fprintf(stderr, "wrap-front: cannot open %s\n", root); return nullptr; }
    z3 *z = z3_open(s, key, nullptr); if (!z) { fprintf(stderr, "wrap-front: cannot open %s %s: %s\n", root, key, z3_error()); store_close(s); return nullptr; }
    const z3_meta *m = z3_meta_of(z); uint8_t *out = calloc((size_t)n[0] * n[1] * n[2], 1);
    int64_t a[3], b[3], k[3]; int ok = 1;
    for (int d = 0; d < 3; d++) { a[d] = o[d] < 0 ? 0 : o[d]; b[d] = o[d] + n[d] > m->shape[d] ? m->shape[d] : o[d] + n[d]; k[d] = b[d] - a[d]; if (k[d] <= 0) ok = 0; }
    if (out && ok) {
        uint8_t *t = malloc((size_t)k[0] * k[1] * k[2]);
        if (!t || z3_read(z, a, k, t, 8)) { fprintf(stderr, "wrap-front: read %s %s: %s\n", root, key, z3_error()); free(t); free(out); out = nullptr; }
        else { for (int64_t zz = 0; zz < k[0]; zz++) for (int64_t yy = 0; yy < k[1]; yy++)
                   memcpy(out + (((size_t)(zz + a[0] - o[0]) * n[1] + (yy + a[1] - o[1])) * n[2] + (a[2] - o[2])), t + ((size_t)zz * k[1] + yy) * k[2], (size_t)k[2]);
               free(t); }
    }
    z3_close(z); store_close(s); return out;
}

int cmd_wrap_front(int argc, char **argv) {
    const int pi = wf_idx(argc, argv, "--phase"), ci = wf_idx(argc, argv, "--ct"), qi = wf_idx(argc, argv, "--codes");
    const char *bs = wf_opt(argc, argv, "--box", nullptr), *axp = wf_opt(argc, argv, "--axis", nullptr);
    if (argc < 3 || ((pi < 0 || pi + 2 >= argc) && (qi < 0 || qi + 2 >= argc)) || ci < 0 || ci + 2 >= argc || !bs || !axp) {
        fprintf(stderr, "usage: ufsm wrap-front <wraps-dir> --box z,y,x,nz,ny,nx --phase ROOT KEY [--phase-div S] --ct ROOT KEY --axis A.json [--axis-div D] [--iso 64] [--face-d 2] [--tag T] [--out F.tsv] [--per 1]\n");
        return 2;
    }
    int64_t b[6]; if (sscanf(bs, "%ld,%ld,%ld,%ld,%ld,%ld", &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) != 6 || b[3] < 1 || b[4] < 1 || b[5] < 1) { fprintf(stderr, "wrap-front: --box z,y,x,nz,ny,nx\n"); return 2; }
    const int S = opt_atoi("--phase-div", wf_opt(argc, argv, "--phase-div", "1")), iso = opt_atoi("--iso", wf_opt(argc, argv, "--iso", "64")), per = opt_atoi("--per", wf_opt(argc, argv, "--per", "0"));
    const double fd = opt_atof("--face-d", wf_opt(argc, argv, "--face-d", "2")), adiv = opt_atof("--axis-div", wf_opt(argc, argv, "--axis-div", "1"));
    if (S < 1 || !(adiv > 0)) { fprintf(stderr, "wrap-front: --phase-div >= 1, --axis-div > 0\n"); return 2; }
    axis ax = {0}; if (axis_load(&ax, axp)) { fprintf(stderr, "wrap-front: cannot load the axis %s\n", axp); return 1; }
    const int64_t MG = 16, ro[3] = {b[0] - MG, b[1] - MG, b[2] - MG}, rn[3] = {b[3] + 2 * MG, b[4] + 2 * MG, b[5] + 2 * MG};
    const int64_t po[3] = {ro[0] / S, ro[1] / S, ro[2] / S}, pn[3] = {(ro[0] + rn[0] + S - 1) / S - ro[0] / S + 1, (ro[1] + rn[1] + S - 1) / S - ro[1] / S + 1, (ro[2] + rn[2] + S - 1) / S - ro[2] / S + 1};
    uint8_t *ct = wf_load(argv[ci + 1], argv[ci + 2], ro, rn), *ph = pi >= 0 ? wf_load(argv[pi + 1], argv[pi + 2], po, pn) : nullptr;
    if (!ct || (pi >= 0 && !ph)) return 1;
    if (qi >= 0) {
        /* --codes ROOT KEY [--codes-up U] --dir D: the GT phase from the winding codes (wraps --winding-mod14: q = round(18 U) mod 252, U = W +
           dir theta / 2 pi, 255 unknown), for scrolls without a phase raster (PHerc1667: only the atlas boxes have one): W = q / 18 - dir
           theta / 2 pi, phase = round(252 frac(W)) (the phase raster's coding: sheet centre 0, recto half-turn < 126). Code voxel = box
           voxel x U (--codes-up, e.g. 2 for 4.8 um codes on a 9.6 um box). With --phase too: the agreement with the raster is printed
           (a check of the derivation) and the raster is used. */
        const int up = opt_atoi("--codes-up", wf_opt(argc, argv, "--codes-up", "1")), dir = opt_atoi("--dir", wf_opt(argc, argv, "--dir", "0"));
        if (up < 1 || (dir != 1 && dir != -1)) { fprintf(stderr, "wrap-front: --codes needs --dir 1|-1 and --codes-up >= 1\n"); return 2; }
        if (S != 1) { fprintf(stderr, "wrap-front: --codes with --phase-div 1 only\n"); return 2; }
        const int64_t qo[3] = {ro[0] * up, ro[1] * up, ro[2] * up}, qn[3] = {pn[0] * up, pn[1] * up, pn[2] * up};
        uint8_t *q = wf_load(argv[qi + 1], argv[qi + 2], qo, qn); if (!q) return 1;
        uint8_t *cp = malloc((size_t)pn[0] * pn[1] * pn[2]); long agree = 0, both = 0;
        for (int64_t z = 0; z < pn[0]; z++) {
            double ay, axx; axis_at(&ax, (ro[0] + z) * adiv, &ay, &axx); ay /= adiv; axx /= adiv;
            for (int64_t y = 0; y < pn[1]; y++) for (int64_t x = 0; x < pn[2]; x++) {
                const size_t i = ((size_t)z * pn[1] + y) * pn[2] + x; const int c = q[((size_t)(z * up) * qn[1] + y * up) * qn[2] + x * up];
                if (c >= 252) { cp[i] = 255; continue; }
                const double th = atan2(ro[1] + y - ay, ro[2] + x - axx), W = c / 18.0 - dir * th / (2 * M_PI);
                cp[i] = (uint8_t)(((long)lround(252 * (W - floor(W)))) % 252);
                if (ph && ph[i] != 255) { both++; const int d = abs((int)cp[i] - ph[i]); agree += (d < 126 ? d : 252 - d) <= 14; }
            }
        }
        free(q);
        if (ph) { fprintf(stderr, "wrap-front: codes-derived phase vs the --phase raster: %.4f within 1/18 turn (%ld voxels known in both)\n", both ? (double)agree / both : 0, both); free(cp); }
        else ph = cp;
    }
    const size_t nv = (size_t)rn[0] * rn[1] * rn[2];
    uint8_t *G = calloc(nv, 1), *K = calloc(nv, 1); float *dg = malloc(nv * sizeof *dg);
    if (!G || !K || !dg) { fprintf(stderr, "wrap-front: out of memory\n"); return 1; }
    #define CT(z, y, x) ((z) < 0 || (y) < 0 || (x) < 0 || (z) >= rn[0] || (y) >= rn[1] || (x) >= rn[2] ? -1 : (int)ct[((size_t)(z) * rn[1] + (y)) * rn[2] + (x)])
    #define PH(Z, Y, X) ((int)ph[((size_t)((Z) / S - po[0]) * pn[1] + ((Y) / S - po[1])) * pn[2] + ((X) / S - po[2])])
    long ng = 0;
    for (int64_t z = 0; z < rn[0]; z++) {
        double ay, axx; axis_at(&ax, (ro[0] + z) * adiv, &ay, &axx); ay /= adiv; axx /= adiv;
        for (int64_t y = 0; y < rn[1]; y++) for (int64_t x = 0; x < rn[2]; x++) {
            const int64_t Z = ro[0] + z, Y = ro[1] + y, X = ro[2] + x; const size_t i = ((size_t)z * rn[1] + y) * rn[2] + x;
            if (Z < 0 || Y < 0 || X < 0) continue;
            const int p = PH(Z, Y, X);
            if (Z >= b[0] && Y >= b[1] && X >= b[2] && Z < b[0] + b[3] && Y < b[1] + b[4] && X < b[2] + b[5]) K[i] = p != 255;
            if (p >= 126 || ct[i] < iso) continue;
            const double dy = Y - ay, dx = X - axx, r = hypot(dy, dx); if (!(r > 1e-6)) continue;
            const int q = CT(z, (int64_t)llround(y - fd * dy / r), (int64_t)llround(x - fd * dx / r));   /* towards the axis */
            if (q >= 0 && q < iso) { G[i] = 1; ng += K[i]; }
        }
    }
    if (!ng) { fprintf(stderr, "wrap-front: no GT recto face voxels in the box (phase / CT / axis?)\n"); return 1; }
    if (edt_sq(G, rn, dg, 8)) { fprintf(stderr, "wrap-front: EDT out of memory\n"); return 1; }
    /* the wraps */
    DIR *dd = opendir(argv[2]); if (!dd) { fprintf(stderr, "wrap-front: cannot open %s\n", argv[2]); return 1; }
    size_t cap = 1 << 20, n = 0; float *ds = malloc(cap * sizeof *ds); struct dirent *de; int nw = 0;
    char **names = nullptr; int nn = 0;
    while ((de = readdir(dd))) { int id; if (sscanf(de->d_name, "w%d", &id) != 1) continue; names = realloc(names, (nn + 1) * sizeof *names); names[nn++] = strdup(de->d_name); }
    closedir(dd);
    for (int a = 0; a < nn; a++) {
        char p[2200]; const char *ax3[3] = {"x", "y", "z"}; float *X[3] = {0}; int w = 0, h = 0, bad = 0;
        for (int c = 0; c < 3; c++) { int w2, h2; snprintf(p, sizeof p, "%s/%s/%s.tif", argv[2], names[a], ax3[c]); X[c] = tfx_axis_read(p, &w2, &h2, wf_plain); if (!X[c] || (c && (w2 != w || h2 != h))) bad = 1; w = w2; h = h2; }
        if (bad) { for (int c = 0; c < 3; c++) free(X[c]); continue; }
        const size_t n0 = n;
        for (size_t i = 0; i < (size_t)w * h; i++) {
            if (!(X[2][i] >= 0)) continue;
            const int64_t Z = llround(X[2][i]), Y = llround(X[1][i]), XX = llround(X[0][i]);
            if (Z < b[0] || Y < b[1] || XX < b[2] || Z >= b[0] + b[3] || Y >= b[1] + b[4] || XX >= b[2] + b[5]) continue;
            const size_t j = ((size_t)(Z - ro[0]) * rn[1] + (Y - ro[1])) * rn[2] + (XX - ro[2]); if (!K[j]) continue;
            if (n == cap) { cap *= 2; ds = realloc(ds, cap * sizeof *ds); }
            ds[n++] = sqrtf(dg[j]);
        }
        if (n > n0) nw++;
        if (per && n - n0 >= 100) { const size_t m = n - n0; float *c = malloc(m * sizeof *c); memcpy(c, ds + n0, m * sizeof *c); qsort(c, m, sizeof *c, wf_cmpf);
            printf("wrap-front\t%s\tn\t%zu\tmedian\t%.3f\tp90\t%.3f\n", names[a], m, c[m / 2], c[m * 9 / 10]); free(c); }
        for (int c = 0; c < 3; c++) free(X[c]);
    }
    for (int a = 0; a < nn; a++) free(names[a]); free(names);
    if (!n) { fprintf(stderr, "wrap-front: no wrap vertices in the box on known GT phase (%d wraps)\n", nw); return 1; }
    qsort(ds, n, sizeof *ds, wf_cmpf);
    double sm = 0; size_t l1 = 0, l2 = 0, l4 = 0; for (size_t i = 0; i < n; i++) { sm += ds[i]; l1 += ds[i] <= 1; l2 += ds[i] <= 2; l4 += ds[i] <= 4; }
    const char *tag = wf_opt(argc, argv, "--tag", "-"), *outp = wf_opt(argc, argv, "--out", nullptr);
    printf("wrap-front\t%s\tall\t%s\tn\t%zu\twraps\t%d\tmedian\t%.3f\tp90\t%.3f\tmean\t%.3f\tle1\t%.4f\tle2\t%.4f\tle4\t%.4f\tgt_face_vox\t%ld\n", tag, bs, n, nw, ds[n / 2], ds[n * 9 / 10], sm / n,
           (double)l1 / n, (double)l2 / n, (double)l4 / n, ng);
    if (outp) { FILE *f = fopen(outp, "a"); if (!f) { fprintf(stderr, "wrap-front: cannot write %s\n", outp); return 1; }
        fprintf(f, "%s\t%s\t%zu\t%.3f\t%.3f\t%.3f\t%.4f\t%.4f\t%.4f\n", tag, bs, n, ds[n / 2], ds[n * 9 / 10], sm / n, (double)l1 / n, (double)l2 / n, (double)l4 / n); fclose(f); }
    free(ds); free(G); free(K); free(dg); free(ct); free(ph);
    return 0;
}
