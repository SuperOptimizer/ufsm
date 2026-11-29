/* ufsm model-slice <out.jpg> <model-or-set> --ct ROOT KEY --z Z [--crop y,x,h,w] [--max-px 2000] [--mask FIELDS-DIR] [--mark Y,X]..
   A winding model's W on one axial slice, over the CT (2026-11-28, PHerc1299 u2 "why is so much missing" diagnosis, lead): every pixel of
   the slice (the CT array KEY's voxels = the model's native voxels; Z and the crop in those voxels) coloured by its integer turn floor(W)
   (12 hues cycling) at 45 % over the grey CT, a white line where W is within 0.04 of an integer (the wrap level sets), black where W is
   not finite (outside the model). --mask FIELDS-DIR: pixels whose field cell has no density (plane w == 0, the fields' empty / skipped
   tiles) are left plain grey, so the image shows which part the model covers but the fields never saw. --mark draws a red cross (the
   axis). The model is a fit set or a single model directory (fit_set_load); coordinates are made box-local with the global model's
   origin. Output: RGB JPEG q90; stderr: the W range and the share of CT pixels (> 0) that are finite / masked. CPU. */
#include "fit.h"
#include "imgops.h"
#include "optcheck.h"
#include "store.h"
#include "zarr3.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *ms_opt(int argc, char **argv, const char *name, const char *dflt) {
    for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(name))) return argv[i + 1];
    return dflt;
}

int cmd_model_slice(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: ufsm model-slice <out.jpg> <model-or-set> --ct ROOT KEY --z Z [--crop y,x,h,w] [--max-px 2000] [--mask FIELDS-DIR] [--mark Y,X]..\n");
        return 2;
    }
    const char *out = argv[2], *mdir = argv[3], *root = nullptr, *key = nullptr;
    for (int i = 3; i + 2 < argc; i++) if (!strcmp(argv[i], opt_n("--ct"))) { root = argv[i + 1]; key = argv[i + 2]; }
    const char *zs = ms_opt(argc, argv, "--z", nullptr), *cs = ms_opt(argc, argv, "--crop", nullptr), *fm = ms_opt(argc, argv, "--mask", nullptr);
    const int maxpx = atoi(ms_opt(argc, argv, "--max-px", "2000"));
    if (!root || !key || !zs) { fprintf(stderr, "model-slice: --ct ROOT KEY and --z are required\n"); return 2; }
    fit_set *S = fit_set_load(mdir); if (!S) { fprintf(stderr, "model-slice: cannot load %s\n", mdir); return 1; }
    const long long *org = S->global->origin;
    store *s = store_open(root); if (!s) { fprintf(stderr, "model-slice: cannot open %s\n", root); return 1; }
    z3 *v = z3_open(s, key, nullptr); if (!v) { fprintf(stderr, "model-slice: cannot open %s %s: %s\n", root, key, z3_error()); return 1; }
    const z3_meta *m = z3_meta_of(v);
    int64_t cy = 0, cx = 0, ch = m->shape[1], cw = m->shape[2]; const int64_t Z = atoll(zs);
    if (cs && sscanf(cs, "%ld,%ld,%ld,%ld", &cy, &cx, &ch, &cw) != 4) { fprintf(stderr, "model-slice: --crop y,x,h,w\n"); return 2; }
    if (Z < 0 || Z >= m->shape[0] || cy < 0 || cx < 0 || ch <= 0 || cw <= 0 || cy + ch > m->shape[1] || cx + cw > m->shape[2]) { fprintf(stderr, "model-slice: z / crop outside the volume\n"); return 2; }
    const int W = (int)cw, H = (int)ch; uint8_t *g = malloc((size_t)W * H), *rgb = malloc((size_t)W * H * 3);
    const int64_t o[3] = {Z, cy, cx}, n[3] = {1, ch, cw};
    if (!g || !rgb || z3_read(v, o, n, g, 8)) { fprintf(stderr, "model-slice: slice read failed: %s\n", z3_error()); return 1; }
    /* --mask: the fields' density plane w on this z (cells of h native voxels) */
    uint8_t *wm = nullptr; int64_t fo[3] = {0, 0, 0}; int fh = 1, fsy = 0, fsx = 0;
    if (fm) {
        char p[2100]; snprintf(p, sizeof p, "%s/fields.json", fm);
        FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "model-slice: cannot read %s\n", p); return 1; }
        char buf[4096]; size_t nr = fread(buf, 1, sizeof buf - 1, f); buf[nr] = 0; fclose(f);
        const char *q = strstr(buf, "\"origin\""); long long a, b, c; int sz, sy, sx;
        if (!q || sscanf(strchr(q, '[') + 1, "%lld , %lld , %lld", &a, &b, &c) != 3) { fprintf(stderr, "model-slice: no origin in %s\n", p); return 1; }
        fo[0] = a; fo[1] = b; fo[2] = c;
        q = strstr(buf, "\"shape\""); if (!q || sscanf(strchr(q, '[') + 1, "%d , %d , %d", &sz, &sy, &sx) != 3) { fprintf(stderr, "model-slice: no shape in %s\n", p); return 1; }
        q = strstr(buf, "\"h\""); if (!q || sscanf(strchr(q, ':') + 1, "%d", &fh) != 1 || fh < 1) { fprintf(stderr, "model-slice: no h in %s\n", p); return 1; }
        fsy = sy; fsx = sx; const int64_t zc = (Z - fo[0]) / fh;
        if (zc >= 0 && zc < sz) {
            store *fs = store_open(fm); z3 *fv = fs ? z3_open(fs, "w", nullptr) : nullptr;
            wm = malloc((size_t)sy * sx); const int64_t oo[3] = {zc, 0, 0}, nn[3] = {1, sy, sx};
            if (!fv || !wm || z3_read(fv, oo, nn, wm, 8)) { fprintf(stderr, "model-slice: cannot read %s w: %s\n", fm, z3_error()); return 1; }
            z3_close(fv); store_close(fs);
        } else fprintf(stderr, "model-slice: z %ld outside the mask fields (cells 0..%d): no mask\n", (long)Z, sz);
    }
    size_t hist[256] = {0}, nz = 0; for (size_t i = 0; i < (size_t)W * H; i++) if (g[i]) { hist[g[i]]++; nz++; }
    int lo = 1, hi = 255; size_t acc = 0;
    for (int k = 1; k < 256; k++) { acc += hist[k]; if (acc * 100 >= nz) { lo = k; break; } }
    acc = 0; for (int k = 1; k < 256; k++) { acc += hist[k]; if (acc * 100 >= nz * 99) { hi = k; break; } }
    if (hi <= lo) hi = lo + 1;
    static const uint8_t hue[12][3] = {{230, 25, 75}, {60, 180, 75}, {255, 225, 25}, {0, 130, 200}, {245, 130, 48}, {145, 30, 180},
                                       {70, 240, 240}, {240, 50, 230}, {210, 245, 60}, {250, 190, 212}, {0, 128, 128}, {170, 110, 40}};
    double wmin = 1e30, wmax = -1e30; size_t fin = 0, ct = 0, masked = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const size_t i = (size_t)y * W + x; int t = (g[i] - lo) * 255 / (hi - lo); t = t < 0 ? 0 : t > 255 ? 255 : t;
        uint8_t *q = rgb + 3 * i; q[0] = q[1] = q[2] = (uint8_t)t;
        if (g[i]) ct++;
        const int64_t Y = cy + y, X = cx + x;
        if (wm) { const int64_t yc = (Y - fo[1]) / fh, xc = (X - fo[2]) / fh;
            if (yc < 0 || xc < 0 || yc >= fsy || xc >= fsx || !wm[(size_t)yc * fsx + xc]) { if (g[i]) masked++; continue; } }
        const double w = fit_set_W(S, (double)(Z - org[0]), (double)(Y - org[1]), (double)(X - org[2]));
        if (!isfinite(w)) { q[0] = q[1] = q[2] = 0; continue; }
        if (g[i]) fin++;
        if (w < wmin) wmin = w; if (w > wmax) wmax = w;
        const double fr = w - floor(w);
        if (fr < 0.04 || fr > 0.96) { q[0] = q[1] = q[2] = 255; continue; }
        const int k = (int)(((long long)floor(w) % 12 + 12) % 12);
        for (int c = 0; c < 3; c++) q[c] = (uint8_t)(0.55 * q[c] + 0.45 * hue[k][c]);
    }
    for (int a = 3; a + 1 < argc; a++) if (!strcmp(argv[a], opt_n("--mark"))) {
        long my, mx; if (sscanf(argv[a + 1], "%ld,%ld", &my, &mx) != 2) continue; my -= cy; mx -= cx;
        for (int d = -12; d <= 12; d++) for (int e = -1; e <= 1; e++) {
            const long pts[2][2] = {{my + d, mx + e}, {my + e, mx + d}};
            for (int p = 0; p < 2; p++) if (pts[p][0] >= 0 && pts[p][0] < H && pts[p][1] >= 0 && pts[p][1] < W) {
                uint8_t *q = rgb + 3 * ((size_t)pts[p][0] * W + pts[p][1]); q[0] = 255; q[1] = 0; q[2] = 0; }
        }
    }
    /* --rays N: from the first --mark, N rays (theta = atan2(dy, dx) in the slice, -pi + 2 pi (b + .5) / N): the W range on CT material
       (g > 0) along each ray, and how often W turns back (sign changes of dW/dr over 8-voxel steps, |dW| > 0.02): a wrap traced as one
       root of W = k per ray (ufsm wraps) needs W monotone in r on the ray */
    const int nrays = atoi(ms_opt(argc, argv, "--rays", "0"));
    const char *mk0 = ms_opt(argc, argv, "--mark", nullptr); long ay = 0, ax = 0;
    if (nrays > 0 && mk0 && sscanf(mk0, "%ld,%ld", &ay, &ax) == 2)
        for (int b = 0; b < nrays; b++) {
            const double th = -M_PI + 2 * M_PI * (b + 0.5) / nrays; double wa = NAN, wl = NAN, wlo = 1e30, whi = -1e30, prev = NAN; int sg = 0, flips = 0; double rlast = 0;
            for (double r = 0; ; r += 8) {
                const double Y = ay + r * sin(th), X = ax + r * cos(th); const long yy = lround(Y) - cy, xx = lround(X) - cx;
                if (yy < 0 || xx < 0 || yy >= H || xx >= W) break;
                if (!g[(size_t)yy * W + xx]) continue;
                const double w = fit_set_W(S, (double)(Z - org[0]), Y - org[1], X - org[2]); if (!isfinite(w)) continue;
                if (isnan(wa)) wa = w; wl = w; rlast = r; if (w < wlo) wlo = w; if (w > whi) whi = w;
                if (!isnan(prev) && fabs(w - prev) > 0.02) { const int s = w > prev ? 1 : -1; if (sg && s != sg) flips++; sg = s; }
                prev = w;
            }
            fprintf(stderr, "ray theta %+6.1f deg: r to %5.0f, W first %7.2f last %7.2f, min %7.2f max %7.2f, turn-backs %d\n", th * 180 / M_PI, rlast, wa, wl, wlo, whi, flips);
        }
    int ow = W, oh = H;
    if (img_fit_rgb(&rgb, &ow, &oh, maxpx, 8) || jpeg_write_rgb(out, ow, oh, rgb, 90)) { fprintf(stderr, "model-slice: cannot write %s\n", out); return 1; }
    fprintf(stderr, "model-slice: z %ld: W %.2f .. %.2f; of %zu CT pixels %.3f finite, %.3f without field density -> %s (%d x %d)\n", (long)Z, wmin, wmax, ct,
            ct ? (double)fin / ct : 0, ct ? (double)masked / ct : 0, out, ow, oh);
    free(g); free(rgb); free(wm); z3_close(v); store_close(s); fit_set_free(S);
    return 0;
}
