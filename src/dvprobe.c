/* ufsm dinovol-probe (lead 11-24): is ink linearly readable from the frozen scrollprize dinovol features on our coarse scans?
   feats: per ink-devcrops crop (tifxyz + labels / mask, src/inksplat.c), the dinovol features at the surface points of a pixel lattice:
          patch tokens (E, trilinear between token centres 8 k + 3.5), the dense head's unit dense (nd) and ink (ni) vectors at the point.
          Tiles of the training crop (192), the volume-wide robust normalisation of dinovol-embed; each point from the tile it is most
          central in (>= margin voxels from every face where the volume allows).
   fit:   a weighted logistic probe (soft label = the cell's ink share, weight = its supervised px) on standardised features, Newton steps
          with an L2 ridge; feature blocks by --feat.
   apply: probe logits on another feature file -> one uint8 map per crop on the crop's 256 px canvas (bilinear over the lattice, then
          the sigmoid), ink-score's input (dev/devscore.sh's scoring, scripted outside). */
#include "dinovol.h"
#include "dn_far.h"
#include "dn_pot.h"
#include "meshcodes.h"
#include "nn.h"
#include "imgops.h"
#include "json.h"
#include "optcheck.h"
#include "store.h"
#include "sysinfo.h"
#include "tiffw.h"
#include "xnet.h"
#include "zarr3.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static const char *opt(int argc, char **argv, const char *name, const char *dflt) {
    for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(name))) return argv[i + 1];
    return dflt;
}
static double pnow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint16_t f2h(float f) {   /* round to nearest even fp16 (finite inputs) */
    uint32_t x; memcpy(&x, &f, 4); const uint32_t s = (x >> 16) & 0x8000u; int e = (int)((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    if (e <= 0) { if (e < -10) return (uint16_t)s; m |= 0x800000u; const int sh = 14 - e; uint32_t r = m >> sh; const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) r++; return (uint16_t)(s | r); }
    uint32_t r = ((uint32_t)e << 10) | (m >> 13); const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) r++;
    return (uint16_t)(s | r);
}
static float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16; int e = (h >> 10) & 0x1f; uint32_t m = h & 0x3ffu, x;
    if (!e) { if (!m) x = s; else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3ffu; x = s | ((uint32_t)(e + 112) << 23) | (m << 13); } }
    else if (e == 31) x = s | 0x7f800000u | (m << 13);
    else x = s | ((uint32_t)(e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &x, 4); return f;
}

/* ---- feature file: header, crop names, rows {crop, r, c, label, weight, F fp16} ---- */

/* a crop: surface grid, labels / mask on the canvas, its CT key and voxel size */
typedef struct { int w, h, N; float *X, *Y, *Z; double scale; uint8_t *lab, *msk; char ct[512]; double um; } pcrop;
static void pcrop_free(pcrop *c) { free(c->X); free(c->Y); free(c->Z); free(c->lab); free(c->msk); }
static int pcrop_load(pcrop *c, const char *dir) {
    memset(c, 0, sizeof *c); char p[1400];
    snprintf(p, sizeof p, "%s/crop.json", dir); FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "dinovol-probe: cannot read %s\n", p); return -1; }
    char t[8192]; size_t n = fread(t, 1, sizeof t - 1, f); fclose(f); t[n] = 0;
    json *j = json_parse(t, n); if (!j) { fprintf(stderr, "dinovol-probe: bad %s\n", p); return -1; }
    snprintf(c->ct, sizeof c->ct, "%s", json_str(json_get(j, "ct"), "")); c->um = json_num(json_get(j, "um"), 0); c->N = (int)json_num(json_get(j, "win"), 256);
    json_free(j);
    snprintf(p, sizeof p, "%s/meta.json", dir); f = fopen(p, "rb"); if (!f) { fprintf(stderr, "dinovol-probe: cannot read %s\n", p); return -1; }
    n = fread(t, 1, sizeof t - 1, f); fclose(f); t[n] = 0;
    j = json_parse(t, n); if (!j) { fprintf(stderr, "dinovol-probe: bad %s\n", p); return -1; }
    c->scale = json_num(json_at(json_get(j, "scale"), 0), 0); json_free(j);
    static const char *const nm[3] = {"x", "y", "z"}; float **A[3] = {&c->X, &c->Y, &c->Z};
    for (int k = 0; k < 3; k++) { int w, h; snprintf(p, sizeof p, "%s/%s.tif", dir, nm[k]); *A[k] = img_read_f32(p, &w, &h);
        if (!*A[k] || (k && (w != c->w || h != c->h))) { fprintf(stderr, "dinovol-probe: cannot read %s\n", p); return -1; } c->w = w; c->h = h; }
    int lw, lh, mw, mh; snprintf(p, sizeof p, "%s/labels.tif", dir); c->lab = img_read_u8(p, &lw, &lh);
    snprintf(p, sizeof p, "%s/mask.tif", dir); c->msk = img_read_u8(p, &mw, &mh);
    if (!c->lab || !c->msk || lw != c->N || lh != c->N || mw != c->N || mh != c->N || !c->ct[0] || !(c->scale > 0)) {
        fprintf(stderr, "dinovol-probe: %s: labels / mask not %d^2, or no ct / scale\n", dir, c->N); return -1; }
    return 0;
}
/* the surface point at canvas pixel (r, c) (bilinear over the grid at (c scale, r scale)); (z, y, x); 0 when the cell is valid */
static int pcrop_point(const pcrop *s, double r, double c, double P[3]) {
    const double gu = c * s->scale, gv = r * s->scale;
    if (gu < 0 || gv < 0 || gu > s->w - 1 || gv > s->h - 1) return -1;
    int c0 = (int)gu, r0 = (int)gv; if (c0 >= s->w - 1) c0 = s->w - 2; if (r0 >= s->h - 1) r0 = s->h - 2;
    const double fu = gu - c0, fv = gv - r0; const size_t i00 = (size_t)r0 * s->w + c0, i01 = i00 + 1, i10 = i00 + s->w, i11 = i10 + 1;
    if (s->Z[i00] < 0 || s->Z[i01] < 0 || s->Z[i10] < 0 || s->Z[i11] < 0) return -1;
    const float *A[3] = {s->Z, s->Y, s->X};
    for (int d = 0; d < 3; d++) P[d] = (1 - fv) * ((1 - fu) * A[d][i00] + fu * A[d][i01]) + fv * ((1 - fu) * A[d][i10] + fu * A[d][i11]);
    return 0;
}

/* per-scan normalisation statistics, cached as text files (dinovol-embed's: median, scale, p99) */
static int scan_stats(const char *dir, const char *key, z3 *ct, int nthreads, float S[3]) {
    char p[1400], k2[600]; snprintf(k2, sizeof k2, "%s", key); for (char *q = k2; *q; q++) if (*q == '/') *q = '_';
    snprintf(p, sizeof p, "%s/stats_%s.txt", dir, k2);
    FILE *f = fopen(p, "r"); double m, s, h;
    if (f) { const int ok = fscanf(f, "%lf %lf %lf", &m, &s, &h) == 3; fclose(f); if (ok) { S[0] = (float)m; S[1] = (float)s; S[2] = (float)h; return 0; } }
    const double t0 = pnow();
    if (dv_ct_stats(ct, 8, nthreads, &m, &s, &h)) return -1;
    fprintf(stderr, "dinovol-probe: %s: median %.2f scale %.3f p99 %.1f (%.0f s)\n", key, m, s, h, pnow() - t0);
    f = fopen(p, "w"); if (f) { fprintf(f, "%.17g %.17g %.17g\n", m, s, h); fclose(f); }
    S[0] = (float)m; S[1] = (float)s; S[2] = (float)h; return 0;
}

static int cmd_feats(int argc, char **argv) {
    const char *ck = opt(argc, argv, "--ckpt", nullptr), *root = opt(argc, argv, "--root", "/vesuvius/ufsm/v2/ct"), *cdir = opt(argc, argv, "--crops", nullptr),
               *list = opt(argc, argv, "--list", nullptr), *out = opt(argc, argv, "--out", nullptr), *cache = opt(argc, argv, "--cache", nullptr);
    int T = opt_atoi("--tile", opt(argc, argv, "--tile", "0")); const int M = opt_atoi("--margin", opt(argc, argv, "--margin", "32")),
              st = opt_atoi("--px-stride", opt(argc, argv, "--px-stride", "4")), onlysup = opt_atoi("--sup-only", opt(argc, argv, "--sup-only", "1")),
              maxc = opt_atoi("--max-crops", opt(argc, argv, "--max-crops", "0"));
    const int nthreads = ufsm_threads(opt_atoi("--threads", opt(argc, argv, "--threads", "0")), 6);
    if (!ck || !cdir || !out || T % 16 || M < 0 || (T && 2 * M >= T) || st < 1) {
        fprintf(stderr, "usage: ufsm dinovol-probe feats --ckpt PT --crops DIR [--list crops.tsv] --out F.dvf [--root CTROOT] [--tile T (0: the model's training crop)] [--margin 32]\n"
                        "         [--px-stride 4] [--sup-only 1] [--max-crops N] [--stats-dir DIR] [--gpu 0] [--gpu-mem 7] [--threads 6] [--cache DIR]\n");
        return 2; }
    char lp[1400]; if (!list) { snprintf(lp, sizeof lp, "%s/crops.tsv", cdir); list = lp; }
    FILE *lf = fopen(list, "r"); if (!lf) { fprintf(stderr, "dinovol-probe: cannot read %s\n", list); return 1; }
    int nc = 0, cap = 256; char (*names)[DVF_NAME] = malloc((size_t)cap * DVF_NAME); char line[4096];
    while (fgets(line, sizeof line, lf)) { if (line[0] == '#' || line[0] == '\n') continue; char *tab = strchr(line, '\t'); if (tab) *tab = 0; else line[strcspn(line, "\n")] = 0;
        if (nc == cap) { cap *= 2; names = realloc(names, (size_t)cap * DVF_NAME); } snprintf(names[nc++], DVF_NAME, "%s", line); if (maxc > 0 && nc >= maxc) break; }
    fclose(lf);
    if (!nc) { fprintf(stderr, "dinovol-probe: no crops in %s\n", list); return 1; }
    const char *sdir = opt(argc, argv, "--stats-dir", cdir);
    if (xnet_init(opt_atoi("--gpu", opt(argc, argv, "--gpu", "0")))) return 1;
    xnet_set_budget((size_t)(opt_atof("--gpu-mem", opt(argc, argv, "--gpu-mem", "7")) * 1e9));
    store_global_init();
    dv_net *net = dv_load(ck); if (!net) return 1;
    if (!T) T = dv_train_tile(net);
    if (2 * M >= T) { fprintf(stderr, "dinovol-probe: margin %d too large for tile %d\n", M, T); return 2; }
    fprintf(stderr, "dinovol-probe: tile %d, margin %d\n", T, M);
    int nd = 0, ni = 0; dv_dense_dims(net, &nd, &ni); const int E = dv_embed_dim(net), F = E + nd + ni, g = T / 8;
    FILE *fo = fopen(out, "wb"); if (!fo) { fprintf(stderr, "dinovol-probe: cannot write %s\n", out); return 1; }
    dvf_head H = {{'D', 'V', 'P', 'F', '0', '0', '0', '1'}, F, E, nd, ni, nc, st, 0, 0};
    fwrite(&H, sizeof H, 1, fo); fwrite(names, DVF_NAME, (size_t)nc, fo);
    uint8_t *u8 = malloc((size_t)T * T * T), *u8d = xmalloc_dev((size_t)T * T * T);
    uint16_t *tok = malloc((size_t)g * g * g * E * 2);
    const int NP = 65536; float *pts = malloc((size_t)NP * 3 * 4), *ptsd = xmalloc_dev((size_t)NP * 3 * 4), *acc = xmalloc_dev((size_t)NP * (nd + ni) * 4),
        *acch = malloc((size_t)NP * (nd + ni) * 4);
    uint16_t *rowf = malloc((size_t)F * 2); long nrows = 0; int rc = 0; const double t0 = pnow(); long ntiles = 0;
    char curkey[512] = ""; store *s = store_open(root); z3 *ct = nullptr; float S[3] = {0};
    for (int ci = 0; ci < nc && !rc; ci++) {
        char d[1400]; snprintf(d, sizeof d, "%s/%s", cdir, names[ci]);
        pcrop C; if (pcrop_load(&C, d)) { rc = 1; break; }
        if (strcmp(curkey, C.ct)) {
            if (ct) z3_close(ct);
            char ak[600]; snprintf(ak, sizeof ak, "%s/0", C.ct);   /* (crop.json "ct" is the scan's group: level 0) */
            ct = s ? z3_open(s, ak, cache) : nullptr;
            if (!ct || scan_stats(sdir, C.ct, ct, nthreads, S)) { fprintf(stderr, "dinovol-probe: cannot open / normalise %s %s\n", root, C.ct); pcrop_free(&C); rc = 1; break; }
            snprintf(curkey, sizeof curkey, "%s", C.ct);
        }
        const z3_meta *zm = z3_meta_of(ct);
        /* lattice points (cell centres of st x st pixel blocks) with label share / supervised weight */
        const int G = C.N / st; int np = 0; double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        double *P = malloc(sizeof(double) * 3 * G * G); float *lab = malloc(sizeof(float) * G * G), *wg = malloc(sizeof(float) * G * G); int *rr = malloc(sizeof(int) * G * G * 2);
        for (int a = 0; a < G; a++) for (int b = 0; b < G; b++) {
            int sup = 0, ink = 0;
            for (int y = a * st; y < (a + 1) * st; y++) for (int x = b * st; x < (b + 1) * st; x++) { const size_t k = (size_t)y * C.N + x; if (C.msk[k] >= 128) { sup++; ink += C.lab[k] >= 128; } }
            if (onlysup && !sup) continue;
            double q[3]; if (pcrop_point(&C, a * st + (st - 1) * 0.5, b * st + (st - 1) * 0.5, q)) continue;
            for (int dd = 0; dd < 3; dd++) { P[3 * np + dd] = q[dd]; if (q[dd] < lo[dd]) lo[dd] = q[dd]; if (q[dd] > hi[dd]) hi[dd] = q[dd]; }
            lab[np] = sup ? (float)ink / sup : 0.f; wg[np] = (float)sup; rr[2 * np] = a; rr[2 * np + 1] = b; np++;
        }
        if (!np) { free(P); free(lab); free(wg); free(rr); pcrop_free(&C); continue; }
        /* tiles: per axis one centred tile, or evenly spaced ones covering [lo - M, hi + M]; origins clamped into the volume */
        int nt[3]; int64_t org[3][16];
        for (int dd = 0; dd < 3; dd++) {
            const double a0 = floor(lo[dd]) - M, a1 = ceil(hi[dd]) + 1 + M, ext = a1 - a0;
            nt[dd] = ext <= T ? 1 : (int)ceil((ext - T) / (double)(T - 2 * M)) + 1; if (nt[dd] > 16) nt[dd] = 16;
            for (int k = 0; k < nt[dd]; k++) {
                double o = nt[dd] == 1 ? 0.5 * (a0 + a1) - T / 2.0 : a0 + (ext - T) * k / (nt[dd] - 1);
                int64_t oi = (int64_t)floor(o); if (oi > zm->shape[dd] - T) oi = zm->shape[dd] - T; if (oi < 0) oi = 0; org[dd][k] = oi;
            }
        }
        int *own = malloc(sizeof(int) * np);   /* the tile index each point is most central in */
        for (int i = 0; i < np; i++) { double best = -1e300; own[i] = 0;
            for (int kz = 0; kz < nt[0]; kz++) for (int ky = 0; ky < nt[1]; ky++) for (int kx = 0; kx < nt[2]; kx++) {
                const int64_t o[3] = {org[0][kz], org[1][ky], org[2][kx]}; double m = 1e300;
                for (int dd = 0; dd < 3; dd++) { const double u = P[3 * i + dd] - o[dd], e = u < T - 1 - u ? u : T - 1 - u; if (e < m) m = e; }
                if (m > best) { best = m; own[i] = (kz * nt[1] + ky) * nt[2] + kx; } } }
        for (int ti = 0; ti < nt[0] * nt[1] * nt[2] && !rc; ti++) {
            int cnt = 0; for (int i = 0; i < np; i++) cnt += own[i] == ti;
            if (!cnt) continue;
            const int kz = ti / (nt[1] * nt[2]), ky = ti / nt[2] % nt[1], kx = ti % nt[2];
            const int64_t o[3] = {org[0][kz], org[1][ky], org[2][kx]}, n3[3] = {T, T, T};
            if (z3_read(ct, o, n3, u8, nthreads)) { fprintf(stderr, "dinovol-probe: CT read: %s\n", z3_error()); rc = 1; break; }
            xh2d(u8d, u8, (size_t)T * T * T);
            if (dv_forward(net, u8d, T, S[0], S[1], S[2])) { rc = 1; break; }
            ntiles++;
            xd2h(tok, dv_tokens(net), (size_t)g * g * g * E * 2);
            int done = 0;
            while (done < cnt && !rc) {   /* points of this tile, in chunks of NP */
                int m = 0; static int sel[65536];   /* mgpu: main (dinovol-probe's tile loop, one thread) */
                for (int i = 0, seen = 0; i < np && m < NP; i++) if (own[i] == ti) { if (seen++ < done) continue; sel[m] = i; for (int dd = 0; dd < 3; dd++) pts[3 * m + dd] = (float)(P[3 * i + dd] - o[dd]); m++; }
                xh2d(ptsd, pts, (size_t)m * 12);
                if (dv_net_points(net, ptsd, nullptr, nullptr, m, acc)) { rc = 1; break; }
                xd2h(acch, acc, (size_t)m * (nd + ni) * 4);
                for (int q = 0; q < m; q++) {
                    const int i = sel[q]; float w8[8]; size_t ix[8]; int c0[3]; float fr[3];
                    for (int dd = 0; dd < 3; dd++) { double u = (pts[3 * q + dd] - 3.5) / 8; if (u < 0) u = 0; if (u > g - 1) u = g - 1;
                        c0[dd] = (int)u; if (c0[dd] > g - 2) c0[dd] = g - 2; fr[dd] = (float)(u - c0[dd]); }
                    for (int k = 0; k < 8; k++) { const int dz = k >> 2, dy = (k >> 1) & 1, dx = k & 1;
                        w8[k] = (dz ? fr[0] : 1 - fr[0]) * (dy ? fr[1] : 1 - fr[1]) * (dx ? fr[2] : 1 - fr[2]);
                        ix[k] = (((size_t)(c0[0] + dz) * g + c0[1] + dy) * g + c0[2] + dx) * E; }
                    for (int e = 0; e < E; e++) { float v = 0; for (int k = 0; k < 8; k++) v += w8[k] * h2f(tok[ix[k] + e]); rowf[e] = f2h(v); }
                    for (int e = 0; e < nd + ni; e++) rowf[E + e] = f2h(acch[(size_t)q * (nd + ni) + e]);
                    const dvf_row R = {ci, (int16_t)rr[2 * i], (int16_t)rr[2 * i + 1], lab[i], wg[i]};
                    if (fwrite(&R, sizeof R, 1, fo) != 1 || fwrite(rowf, 2, (size_t)F, fo) != (size_t)F) { fprintf(stderr, "dinovol-probe: write failed\n"); rc = 1; break; }
                    nrows++;
                }
                done += m;
            }
        }
        free(own); free(P); free(lab); free(wg); free(rr); pcrop_free(&C);
        if ((ci + 1) % 10 == 0 || ci + 1 == nc) fprintf(stderr, "dinovol-probe: %d / %d crops, %ld rows, %ld tiles, %.0f s\n", ci + 1, nc, nrows, ntiles, pnow() - t0);
    }
    if (ct) z3_close(ct);
    if (fclose(fo)) rc = 1;
    free(u8); xfree_dev(u8d); free(tok); free(pts); xfree_dev(ptsd); xfree_dev(acc); free(acch); free(rowf); free(names); dv_free(net);
    return rc;
}

/* ---- reading a feature file; the selected feature columns as float ---- */
typedef struct { dvf_head H; char (*names)[DVF_NAME]; long n; dvf_row *R; float *X; int Fs; } dvf;
static int feat_cols(const dvf_head *H, const char *spec, int *cols) {   /* "tok,dense,ink" -> column indices */
    int n = 0; char b[128]; snprintf(b, sizeof b, "%s", spec);
    char *sv = nullptr; for (char *t = strtok_r(b, ",", &sv); t; t = strtok_r(nullptr, ",", &sv)) {
        int a = -1, e = -1;
        if (!strcmp(t, "tok")) { a = 0; e = H->E; } else if (!strcmp(t, "dense")) { a = H->E; e = H->E + H->nd; } else if (!strcmp(t, "ink")) { a = H->E + H->nd; e = H->F; }
        else { fprintf(stderr, "dinovol-probe: --feat: tok, dense, ink\n"); return -1; }
        for (int k = a; k < e; k++) cols[n++] = k;
    }
    return n;
}
static int dvf_read(dvf *D, const char *path, const char *spec) {
    memset(D, 0, sizeof *D); FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "dinovol-probe: cannot read %s\n", path); return -1; }
    if (fread(&D->H, sizeof D->H, 1, f) != 1 || memcmp(D->H.magic, "DVPF0001", 8)) { fprintf(stderr, "dinovol-probe: %s: not a feature file\n", path); fclose(f); return -1; }
    D->names = malloc((size_t)D->H.ncrop * DVF_NAME);
    if (fread(D->names, DVF_NAME, (size_t)D->H.ncrop, f) != (size_t)D->H.ncrop) { fclose(f); return -1; }
    const long p0 = ftell(f); fseek(f, 0, SEEK_END); const long rb = (long)sizeof(dvf_row) + 2L * D->H.F; D->n = (ftell(f) - p0) / rb; fseek(f, p0, SEEK_SET);
    int *cols = malloc(sizeof(int) * D->H.F); D->Fs = feat_cols(&D->H, spec, cols); if (D->Fs <= 0) { fclose(f); free(cols); return -1; }
    D->R = malloc(sizeof(dvf_row) * D->n); D->X = malloc(sizeof(float) * D->n * D->Fs); uint16_t *b = malloc(2L * D->H.F);
    for (long i = 0; i < D->n; i++) {
        if (fread(&D->R[i], sizeof(dvf_row), 1, f) != 1 || fread(b, 2, (size_t)D->H.F, f) != (size_t)D->H.F) { fprintf(stderr, "dinovol-probe: %s: short read\n", path); fclose(f); return -1; }
        for (int k = 0; k < D->Fs; k++) D->X[i * D->Fs + k] = h2f(b[cols[k]]);
    }
    free(b); free(cols); fclose(f); return 0;
}
static void dvf_free(dvf *D) { free(D->names); free(D->R); free(D->X); }
/* the selected columns of a feature file as a malloc'd [n][F] float array (merge-flag --dense-cos reads the dense block this way) */
float *dvp_read_cols(const char *path, const char *spec, long *n, int *F) {
    dvf D; if (dvf_read(&D, path, spec)) return nullptr;
    float *X = D.X; *n = D.n; *F = D.Fs; D.X = nullptr; dvf_free(&D); return X;
}

/* ---- the weighted logistic probe: standardised x, logit = w . z + b; Newton with ridge lam on w ---- */
typedef struct { const float *X; const dvf_row *R; long a, b; int F; const double *mu, *sd, *w; double *g, *Hm, loss; } nt_job;
static void *nt_main(void *p) {
    nt_job *J = p; const int F = J->F, K = F + 1; double *z = malloc(sizeof(double) * K);
    for (long i = J->a; i < J->b; i++) {
        const double y = J->R[i].lab, wt = J->R[i].wgt; if (!(wt > 0)) continue;
        for (int k = 0; k < F; k++) z[k] = (J->X[i * F + k] - J->mu[k]) / J->sd[k]; z[F] = 1;
        double t = 0; for (int k = 0; k < K; k++) t += J->w[k] * z[k];
        const double pr = 1 / (1 + exp(-t)), r = wt * (pr - y), h = wt * pr * (1 - pr);
        J->loss += wt * (t > 0 ? t + log1p(exp(-t)) - y * t : log1p(exp(t)) - y * t);
        for (int k = 0; k < K; k++) { J->g[k] += r * z[k]; const double hz = h * z[k]; double *Hr = J->Hm + (size_t)k * K; for (int l = 0; l <= k; l++) Hr[l] += hz * z[l]; }
    }
    free(z); return nullptr;
}
static int chol_solve(double *A, double *b, int n) {   /* A (lower) = L L^T in place; b <- A^-1 b */
    for (int j = 0; j < n; j++) { double s = A[(size_t)j * n + j]; for (int k = 0; k < j; k++) s -= A[(size_t)j * n + k] * A[(size_t)j * n + k];
        if (!(s > 0)) return -1; const double d = sqrt(s); A[(size_t)j * n + j] = d;
        for (int i = j + 1; i < n; i++) { double t = A[(size_t)i * n + j]; for (int k = 0; k < j; k++) t -= A[(size_t)i * n + k] * A[(size_t)j * n + k]; A[(size_t)i * n + j] = t / d; } }
    for (int i = 0; i < n; i++) { double t = b[i]; for (int k = 0; k < i; k++) t -= A[(size_t)i * n + k] * b[k]; b[i] = t / A[(size_t)i * n + i]; }
    for (int i = n - 1; i >= 0; i--) { double t = b[i]; for (int k = i + 1; k < n; k++) t -= A[(size_t)k * n + i] * b[k]; b[i] = t / A[(size_t)i * n + i]; }
    return 0;
}
/* weighted ROC AUC of scores s against soft labels: each row splits into an ink part (w y) and a non-ink part (w (1 - y)) */
typedef struct { double s, p, q; } auc_it;
static int auc_cmp(const void *a, const void *b) { const double x = ((const auc_it *)a)->s, y = ((const auc_it *)b)->s; return x < y ? -1 : x > y; }
double dvp_wauc(const double *s, const dvf_row *R, long n) {
    auc_it *v = malloc(sizeof *v * n); long m = 0;
    for (long i = 0; i < n; i++) if (R[i].wgt > 0) v[m++] = (auc_it){s[i], R[i].wgt * R[i].lab, R[i].wgt * (1 - R[i].lab)};
    qsort(v, m, sizeof *v, auc_cmp); double P = 0, Q = 0, A = 0, q = 0;
    for (long i = 0; i < m;) { long j = i; double dp = 0, dq = 0; while (j < m && v[j].s == v[i].s) { dp += v[j].p; dq += v[j].q; j++; }
        A += dp * (q + 0.5 * dq); q += dq; P += dp; Q += dq; i = j; }
    free(v); return P > 0 && Q > 0 ? A / (P * Q) : NAN;
}
int dvp_fit(const float *X, const dvf_row *R, long n, int F, double lam, int iters, int nthreads, double *mu, double *sd, double *w) {
    const int K = F + 1; double W = 0;
    for (int k = 0; k < F; k++) { mu[k] = 0; sd[k] = 0; }
    for (long i = 0; i < n; i++) { if (!(R[i].wgt > 0)) continue; W += R[i].wgt; for (int k = 0; k < F; k++) mu[k] += R[i].wgt * X[i * F + k]; }
    if (!(W > 0)) return -1;
    for (int k = 0; k < F; k++) mu[k] /= W;
    for (long i = 0; i < n; i++) { if (!(R[i].wgt > 0)) continue; for (int k = 0; k < F; k++) { const double d = X[i * F + k] - mu[k]; sd[k] += R[i].wgt * d * d; } }
    for (int k = 0; k < F; k++) { sd[k] = sqrt(sd[k] / W); if (!(sd[k] > 1e-8)) sd[k] = 1; }
    for (int k = 0; k < K; k++) w[k] = 0;
    if (nthreads < 1) nthreads = 1; if (nthreads > 64) nthreads = 64;
    nt_job J[64]; pthread_t th[64]; double *g = malloc(sizeof(double) * K), *Hm = malloc(sizeof(double) * K * K); double prev = 1e300;
    for (int it = 0; it < iters; it++) {
        for (int t = 0; t < nthreads; t++) { J[t] = (nt_job){X, R, n * t / nthreads, n * (t + 1) / nthreads, F, mu, sd, w, calloc(K, sizeof(double)), calloc((size_t)K * K, sizeof(double)), 0};
            pthread_create(&th[t], nullptr, nt_main, &J[t]); }
        memset(g, 0, sizeof(double) * K); memset(Hm, 0, sizeof(double) * K * K); double loss = 0;
        for (int t = 0; t < nthreads; t++) { pthread_join(th[t], nullptr); loss += J[t].loss; for (int k = 0; k < K; k++) g[k] += J[t].g[k];
            for (size_t k = 0; k < (size_t)K * K; k++) Hm[k] += J[t].Hm[k]; free(J[t].g); free(J[t].Hm); }
        loss /= W; for (int k = 0; k < K; k++) g[k] /= W; for (size_t k = 0; k < (size_t)K * K; k++) Hm[k] /= W;
        double reg = 0; for (int k = 0; k < F; k++) { reg += 0.5 * lam * w[k] * w[k]; g[k] += lam * w[k]; Hm[(size_t)k * K + k] += lam; }
        Hm[(size_t)F * K + F] += 1e-9;
        fprintf(stderr, "dinovol-probe: Newton %d: loss %.6f (+ ridge %.6f)\n", it, loss, reg);
        if (chol_solve(Hm, g, K)) { fprintf(stderr, "dinovol-probe: Hessian not positive definite\n"); free(g); free(Hm); return -1; }
        for (int k = 0; k < K; k++) w[k] -= g[k];
        if (fabs(prev - (loss + reg)) < 1e-7) break; prev = loss + reg;
    }
    free(g); free(Hm); return 0;
}
static void dvp_scores(const float *X, long n, int F, const double *mu, const double *sd, const double *w, double *s) {
    for (long i = 0; i < n; i++) { double t = w[F]; for (int k = 0; k < F; k++) t += w[k] * (X[i * F + k] - mu[k]) / sd[k]; s[i] = t; }
}

static int cmd_fit(int argc, char **argv) {
    const char *in = argc > 3 ? argv[3] : nullptr, *out = opt(argc, argv, "--out", nullptr), *spec = opt(argc, argv, "--feat", "tok,dense,ink");
    const double lam = opt_atof("--l2", opt(argc, argv, "--l2", "1e-3")); const int iters = opt_atoi("--iters", opt(argc, argv, "--iters", "12"));
    const int nthreads = ufsm_threads(opt_atoi("--threads", opt(argc, argv, "--threads", "0")), 6);
    if (!in || in[0] == '-' || !out) { fprintf(stderr, "usage: ufsm dinovol-probe fit TRAIN.dvf --out PROBE.txt [--feat tok,dense,ink] [--l2 1e-3] [--iters 12] [--threads 6]\n"); return 2; }
    dvf D; if (dvf_read(&D, in, spec)) return 1;
    const int F = D.Fs; double *mu = malloc(sizeof(double) * F), *sd = malloc(sizeof(double) * F), *w = malloc(sizeof(double) * (F + 1)), *s = malloc(sizeof(double) * D.n);
    double W = 0, Y = 0; for (long i = 0; i < D.n; i++) { W += D.R[i].wgt; Y += D.R[i].wgt * D.R[i].lab; }
    fprintf(stderr, "dinovol-probe fit: %ld rows over %d crops, %d features (%s), ink share %.3f, l2 %g\n", D.n, D.H.ncrop, F, spec, Y / W, lam);
    if (dvp_fit(D.X, D.R, D.n, F, lam, iters, nthreads, mu, sd, w)) return 1;
    dvp_scores(D.X, D.n, F, mu, sd, w, s);
    fprintf(stderr, "dinovol-probe fit: train AUC %.4f\n", dvp_wauc(s, D.R, D.n));
    FILE *f = fopen(out, "w"); if (!f) { fprintf(stderr, "dinovol-probe: cannot write %s\n", out); return 1; }
    fprintf(f, "dvprobe1 %s %d\n", spec, F); for (int k = 0; k < F; k++) fprintf(f, "%.17g %.17g %.17g\n", mu[k], sd[k], w[k]); fprintf(f, "%.17g\n", w[F]);
    const int rc = fclose(f) != 0;
    free(mu); free(sd); free(w); free(s); dvf_free(&D); return rc;
}

static int cmd_apply(int argc, char **argv) {
    const char *in = argc > 3 ? argv[3] : nullptr, *pf = opt(argc, argv, "--probe", nullptr), *out = opt(argc, argv, "--out", nullptr);
    if (!in || in[0] == '-' || !pf || !out) { fprintf(stderr, "usage: ufsm dinovol-probe apply DEV.dvf --probe PROBE.txt --out DIR   (DIR/<crop>.tif, uint8 canvas maps)\n"); return 2; }
    FILE *f = fopen(pf, "r"); char spec[128]; int F = 0;
    if (!f || fscanf(f, "dvprobe1 %127s %d", spec, &F) != 2 || F <= 0) { fprintf(stderr, "dinovol-probe: bad probe %s\n", pf); if (f) fclose(f); return 1; }
    double *mu = malloc(sizeof(double) * F), *sd = malloc(sizeof(double) * F), *w = malloc(sizeof(double) * (F + 1));
    for (int k = 0; k < F; k++) if (fscanf(f, "%lf %lf %lf", &mu[k], &sd[k], &w[k]) != 3) { fclose(f); return 1; }
    if (fscanf(f, "%lf", &w[F]) != 1) { fclose(f); return 1; } fclose(f);
    dvf D; if (dvf_read(&D, in, spec)) return 1;
    if (D.Fs != F) { fprintf(stderr, "dinovol-probe: %s has %d %s features, the probe %d\n", in, D.Fs, spec, F); return 1; }
    double *s = malloc(sizeof(double) * D.n); dvp_scores(D.X, D.n, F, mu, sd, w, s);
    mkdir(out, 0755);
    const int st = D.H.stride, N = 256, G = N / st; double *L = malloc(sizeof(double) * G * G); uint8_t *has = malloc((size_t)G * G), *map = malloc((size_t)N * N);
    int rc = 0; long i = 0;
    for (int c = 0; c < D.H.ncrop && !rc; c++) {
        memset(has, 0, (size_t)G * G);
        while (i < D.n && D.R[i].crop < c) i++;
        for (; i < D.n && D.R[i].crop == c; i++) { const int a = D.R[i].r, b = D.R[i].c; if (a < G && b < G) { L[a * G + b] = s[i]; has[a * G + b] = 1; } }
        int any = 0; for (int k = 0; k < G * G; k++) any |= has[k]; if (!any) continue;
        for (int k = 0; k < G * G; k++) if (!has[k]) {   /* (cells without a point: the nearest one's logit, for the bilinear blend) */
            const int a = k / G, b = k % G; int bd = 1 << 30; for (int q = 0; q < G * G; q++) if (has[q]) { const int d = (q / G - a) * (q / G - a) + (q % G - b) * (q % G - b); if (d < bd) { bd = d; L[k] = L[q]; } } }
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            double u = (y - (st - 1) * 0.5) / st, v = (x - (st - 1) * 0.5) / st; if (u < 0) u = 0; if (v < 0) v = 0; if (u > G - 1) u = G - 1; if (v > G - 1) v = G - 1;
            int a = (int)u, b = (int)v; if (a > G - 2) a = G - 2; if (b > G - 2) b = G - 2; const double fu = u - a, fv = v - b;
            const double t = (1 - fu) * ((1 - fv) * L[a * G + b] + fv * L[a * G + b + 1]) + fu * ((1 - fv) * L[(a + 1) * G + b] + fv * L[(a + 1) * G + b + 1]);
            map[(size_t)y * N + x] = (uint8_t)lrint(255 / (1 + exp(-t)));
        }
        char p[1400]; snprintf(p, sizeof p, "%s/%s.tif", out, D.names[c]); if (tiffw_write(p, N, N, 1, map, 1)) { fprintf(stderr, "dinovol-probe: cannot write %s\n", p); rc = 1; }
    }
    fprintf(stderr, "dinovol-probe apply: %ld rows, pooled AUC %.4f -> %s\n", D.n, dvp_wauc(s, D.R, D.n), out);
    free(L); free(has); free(map); free(s); free(mu); free(sd); free(w); dvf_free(&D); return rc;
}

/* pfeats: the same features at arbitrary points (float32 [n][3] z y x, native voxels of ARRAY) in the file's order: a lattice of tiles
   (stride tile - 2 margin, origins clamped into the volume); each point from the tile whose interior cell holds it. Rows keep crop 0,
   label / weight 0; the dvf's single "crop" name is the array key. (merge-flag --sheet-pairs' points; the sheet-identity check) */
typedef struct { int64_t cell; int i; } pf_ent;
static int pf_cmp(const void *a, const void *b) { const int64_t x = ((const pf_ent *)a)->cell, y = ((const pf_ent *)b)->cell; return x < y ? -1 : x > y ? 1 : ((const pf_ent *)a)->i - ((const pf_ent *)b)->i; }
static int cmd_pfeats(int argc, char **argv) {
    const char *ck = opt(argc, argv, "--ckpt", nullptr), *root = opt(argc, argv, "--root", "/vesuvius/ufsm/v2/ct"), *key = opt(argc, argv, "--key", nullptr),
               *pts = opt(argc, argv, "--points", nullptr), *out = opt(argc, argv, "--out", nullptr), *cache = opt(argc, argv, "--cache", nullptr), *sdir = opt(argc, argv, "--stats-dir", ".");
    int T = opt_atoi("--tile", opt(argc, argv, "--tile", "0")); const int M = opt_atoi("--margin", opt(argc, argv, "--margin", "32"));
    const int nthreads = ufsm_threads(opt_atoi("--threads", opt(argc, argv, "--threads", "0")), 6);
    const int donly = opt(argc, argv, "--dense-only", nullptr) != nullptr;   /* only the dense block (merge-flag --dense-cos: 128 B a row, not ~1.1 kB) */
    if (!ck || !key || !pts || !out || T % 16 || M < 0) {
        fprintf(stderr, "usage: ufsm dinovol-probe pfeats --ckpt PT --root CTROOT --key ARRAY --points P.f32 --out F.dvf [--tile T] [--margin 32] [--stats-dir DIR]\n"
                        "         [--gpu 0] [--gpu-mem 7] [--threads 6] [--cache DIR] [--dense-only] [--ft FT.bin (dinovol-probe ft)]\n"); return 2; }
    FILE *f = fopen(pts, "rb"); if (!f) { fprintf(stderr, "dinovol-probe: cannot read %s\n", pts); return 1; }
    fseek(f, 0, SEEK_END); const long nb = ftell(f); fseek(f, 0, SEEK_SET); const int n = (int)(nb / 12); float *P = malloc((size_t)n * 12 + 12);
    if (fread(P, 12, (size_t)n, f) != (size_t)n) { fclose(f); return 1; } fclose(f);
    if (xnet_init(opt_atoi("--gpu", opt(argc, argv, "--gpu", "0")))) return 1;
    xnet_set_budget((size_t)(opt_atof("--gpu-mem", opt(argc, argv, "--gpu-mem", "7")) * 1e9));
    store_global_init(); store *s = store_open(root); z3 *ct = s ? z3_open(s, key, cache) : nullptr; float S[3];
    if (!ct || scan_stats(sdir, key, ct, nthreads, S)) { fprintf(stderr, "dinovol-probe: cannot open / normalise %s %s\n", root, key); return 1; }
    dv_net *net = dv_load(ck); if (!net) return 1;
    const char *ftf = opt(argc, argv, "--ft", nullptr); float *fth = nullptr; int fthd = 0;   /* dinovol-probe ft's file: its blocks, the tok block = its head */
    if (ftf && (nn_init(opt_atoi("--gpu", opt(argc, argv, "--gpu", "0"))) || dv_ft_load(net, ftf, &fth, &fthd))) return 1;
    if (ftf) fprintf(stderr, "dinovol-probe pfeats: --ft %s: %d fine-tuned blocks, head %d\n", ftf, dv_ft_blocks(net), fthd);
    if (!T) T = dv_train_tile(net);
    if (2 * M >= T) { fprintf(stderr, "dinovol-probe: margin %d too large for tile %d\n", M, T); return 2; }
    int nd = 0, ni = 0; dv_dense_dims(net, &nd, &ni); const int NI = ni, ET = dv_embed_dim(net), E = donly ? 0 : fthd ? fthd : ET, g = T / 8, SS = T - 2 * M;
    if (donly) ni = 0;
    const int F = E + nd + ni;
    const z3_meta *zm = z3_meta_of(ct); int64_t nc[3]; for (int d = 0; d < 3; d++) nc[d] = zm->shape[d] / SS + 2;
    pf_ent *ent = malloc(sizeof(pf_ent) * (size_t)n);
    for (int i = 0; i < n; i++) { int64_t c[3]; for (int d = 0; d < 3; d++) { c[d] = (int64_t)floor(P[3 * i + d] / SS); if (c[d] < 0) c[d] = 0; if (c[d] >= nc[d]) c[d] = nc[d] - 1; }
        ent[i] = (pf_ent){(c[0] * nc[1] + c[1]) * nc[2] + c[2], i}; }
    qsort(ent, (size_t)n, sizeof *ent, pf_cmp);
    uint16_t *rows = malloc((size_t)n * F * 2); uint8_t *u8 = malloc((size_t)T * T * T), *u8d = xmalloc_dev((size_t)T * T * T); uint16_t *tok = malloc((size_t)g * g * g * (E ? ET : 1) * 2);
    float *tv = malloc((size_t)ET * 4);
    const int NP = 65536; float *pp = malloc((size_t)NP * 12), *ppd = xmalloc_dev((size_t)NP * 12), *acc = xmalloc_dev((size_t)NP * (nd + NI) * 4), *acch = malloc((size_t)NP * (nd + NI) * 4);
    int rc = 0, ntile = 0; const double t0 = pnow();
    for (int a = 0; a < n && !rc;) {
        int b = a; while (b < n && ent[b].cell == ent[a].cell) b++;
        const int64_t cell = ent[a].cell, c3[3] = {cell / (nc[1] * nc[2]), cell / nc[2] % nc[1], cell % nc[2]}; int64_t o[3];
        for (int d = 0; d < 3; d++) { o[d] = c3[d] * SS - M; if (o[d] > zm->shape[d] - T) o[d] = zm->shape[d] - T; if (o[d] < 0) o[d] = 0; }
        const int64_t n3[3] = {T, T, T};
        if (z3_read(ct, o, n3, u8, nthreads)) { fprintf(stderr, "dinovol-probe: CT read: %s\n", z3_error()); rc = 1; break; }
        xh2d(u8d, u8, (size_t)T * T * T);
        if (dv_forward(net, u8d, T, S[0], S[1], S[2])) { rc = 1; break; }
        if (E) xd2h(tok, dv_tokens(net), (size_t)g * g * g * ET * 2);
        ntile++;
        for (int c0 = a; c0 < b && !rc; c0 += NP) {
            const int m = b - c0 < NP ? b - c0 : NP;
            for (int q = 0; q < m; q++) for (int d = 0; d < 3; d++) pp[3 * q + d] = P[3 * ent[c0 + q].i + d] - (float)o[d];
            xh2d(ppd, pp, (size_t)m * 12);
            if (dv_net_points(net, ppd, nullptr, nullptr, m, acc)) { rc = 1; break; }
            xd2h(acch, acc, (size_t)m * (nd + NI) * 4);
            for (int q = 0; q < m; q++) {
                uint16_t *rw = rows + (size_t)ent[c0 + q].i * F; float w8[8]; size_t ix[8]; int ci[3]; float fr[3];
                for (int d = 0; d < 3; d++) { double u = (pp[3 * q + d] - 3.5) / 8; if (u < 0) u = 0; if (u > g - 1) u = g - 1; ci[d] = (int)u; if (ci[d] > g - 2) ci[d] = g - 2; fr[d] = (float)(u - ci[d]); }
                for (int k = 0; k < 8; k++) { const int dz = k >> 2, dy = (k >> 1) & 1, dx = k & 1;
                    w8[k] = (dz ? fr[0] : 1 - fr[0]) * (dy ? fr[1] : 1 - fr[1]) * (dx ? fr[2] : 1 - fr[2]); ix[k] = (((size_t)(ci[0] + dz) * g + ci[1] + dy) * g + ci[2] + dx) * ET; }
                if (E) for (int e = 0; e < ET; e++) { float v = 0; for (int k = 0; k < 8; k++) v += w8[k] * h2f(tok[ix[k] + e]); tv[e] = v; }
                if (fth) for (int o = 0; o < E; o++) { const float *w = fth + (size_t)o * (ET + 1); float a = w[ET]; for (int e = 0; e < ET; e++) a += w[e] * tv[e]; rw[o] = f2h(a); }
                else for (int e = 0; e < E; e++) rw[e] = f2h(tv[e]);
                for (int e = 0; e < nd + ni; e++) rw[E + e] = f2h(acch[(size_t)q * (nd + NI) + e]);
            }
        }
        if (ntile % 100 == 0) fprintf(stderr, "dinovol-probe pfeats: %d / %d points, %d tiles, %.0f s\n", b, n, ntile, pnow() - t0);
        a = b;
    }
    FILE *fo = rc ? nullptr : fopen(out, "wb");
    if (!rc && fo) { dvf_head H = {{'D', 'V', 'P', 'F', '0', '0', '0', '1'}, F, E, nd, ni, 1, 0, 0, 0}; char nm[DVF_NAME] = {0}; snprintf(nm, sizeof nm, "%s", key);
        fwrite(&H, sizeof H, 1, fo); fwrite(nm, DVF_NAME, 1, fo);
        for (int i = 0; i < n; i++) { const dvf_row R = {0, 0, 0, 0.f, 0.f}; fwrite(&R, sizeof R, 1, fo); fwrite(rows + (size_t)i * F, 2, (size_t)F, fo); }
        if (fclose(fo)) rc = 1; }
    else if (!rc) { fprintf(stderr, "dinovol-probe: cannot write %s\n", out); rc = 1; }
    fprintf(stderr, "dinovol-probe pfeats: %d points, %d tiles, %.0f s -> %s\n", n, ntile, pnow() - t0, out);
    free(P); free(ent); free(rows); free(u8); xfree_dev(u8d); free(tok); free(tv); free(fth); free(pp); xfree_dev(ppd); xfree_dev(acc); free(acch); z3_close(ct); dv_free(net);
    return rc;
}

/* triplets: sheet identity from a pfeats file of merge-flag --sheet-pairs points (rows a, s, b per triplet) and its tsv: per feature block
   (tok, dense, ink: cosine) the triplet accuracy P(cos(a, s) > cos(a, b)) and the pair AUC (same-sheet pairs' cosines vs adjacent pairs'),
   pooled and by GT gap bin; try9 beside it from the tsv (score -|turns|). --scroll S: the tsv rows of that scroll (the pts file's order). */
static double cosf16(const float *a, const float *b, int n) { double ab = 0, aa = 0, bb = 0; for (int k = 0; k < n; k++) { ab += (double)a[k] * b[k]; aa += (double)a[k] * a[k]; bb += (double)b[k] * b[k]; } return ab / (sqrt(aa * bb) + 1e-30); }
static double pair_auc(const double *pos, const double *neg, long n) {   /* P(pos > neg) over all pos x neg, ties 0.5 (rank based) */
    auc_it *v = malloc(sizeof *v * 2 * n); for (long i = 0; i < n; i++) { v[2 * i] = (auc_it){pos[i], 1, 0}; v[2 * i + 1] = (auc_it){neg[i], 0, 1}; }
    qsort(v, 2 * n, sizeof *v, auc_cmp); double A = 0, q = 0, P = 0, Q = 0;
    for (long i = 0; i < 2 * n;) { long j = i; double dp = 0, dq = 0; while (j < 2 * n && v[j].s == v[i].s) { dp += v[j].p; dq += v[j].q; j++; } A += dp * (q + 0.5 * dq); q += dq; P += dp; Q += dq; i = j; }
    free(v); return P > 0 && Q > 0 ? A / (P * Q) : NAN;
}
static int cmd_triplets(int argc, char **argv) {
    const char *in = argc > 3 ? argv[3] : nullptr, *tsv = opt(argc, argv, "--pairs", nullptr), *sc = opt(argc, argv, "--scroll", nullptr), *tag = opt(argc, argv, "--tag", "");
    if (!in || in[0] == '-' || !tsv || !sc) { fprintf(stderr, "usage: ufsm dinovol-probe triplets F.dvf --pairs PAIRS.tsv --scroll S [--tag T]\n"); return 2; }
    dvf D; if (dvf_read(&D, in, "tok,dense,ink")) return 1;
    FILE *f = fopen(tsv, "r"); if (!f) return 1; char ln[2048]; long n = 0, cap = 1024; float *gap = malloc(sizeof(float) * cap), *ts = malloc(sizeof(float) * cap), *tb = malloc(sizeof(float) * cap);
    while (fgets(ln, sizeof ln, f)) { if (ln[0] == '#') continue; char box[64], s2[32]; float gg, ds, db, a1, a2;
        if (sscanf(ln, "%63s %31s %f %f %f %f %f", box, s2, &gg, &ds, &db, &a1, &a2) != 7 || strcmp(s2, sc)) continue;
        if (n == cap) { cap *= 2; gap = realloc(gap, sizeof(float) * cap); ts = realloc(ts, sizeof(float) * cap); tb = realloc(tb, sizeof(float) * cap); }
        gap[n] = gg; ts[n] = a1; tb[n] = a2; n++; }
    fclose(f);
    if (D.n != 3 * n) { fprintf(stderr, "dinovol-probe triplets: %ld feature rows for %ld %s triplets\n", D.n, n, sc); return 1; }
    const int blk[4][2] = {{0, D.H.E}, {D.H.E, D.H.E + D.H.nd}, {D.H.E + D.H.nd, D.H.F}, {-1, -1}}; const char *bn[4] = {"tok", "dense", "ink", "try9"};
    const double ge[5] = {0, 50, 100, 200, 1e30}; double *ps = malloc(sizeof(double) * n), *ng = malloc(sizeof(double) * n);
    for (int k = 0; k < 4; k++) {
        printf("triplets %s %-10s %-6s", tag, sc, bn[k]);
        for (int bin = -1; bin < 4; bin++) {
            long m = 0, win = 0;
            for (long i = 0; i < n; i++) { if (bin >= 0 && !(gap[i] >= ge[bin] && gap[i] < ge[bin + 1])) continue;
                double cs, cb;
                if (k < 3) { const float *a = D.X + (size_t)(3 * i) * D.Fs + blk[k][0], *s = D.X + (size_t)(3 * i + 1) * D.Fs + blk[k][0], *b = D.X + (size_t)(3 * i + 2) * D.Fs + blk[k][0];
                    cs = cosf16(a, s, blk[k][1] - blk[k][0]); cb = cosf16(a, b, blk[k][1] - blk[k][0]); }
                else { cs = -ts[i]; cb = -tb[i]; }
                ps[m] = cs; ng[m] = cb; win += cs > cb; m++; }
            if (bin < 0) printf(" | all n %6ld acc %.3f auc %.3f", m, m ? (double)win / m : NAN, pair_auc(ps, ng, m));
            else printf(" | %g-%g n %5ld acc %.3f auc %.3f", ge[bin], ge[bin + 1] > 1e29 ? INFINITY : ge[bin + 1], m, m ? (double)win / m : NAN, pair_auc(ps, ng, m));
        }
        printf("\n");
    }
    free(ps); free(ng); free(gap); free(ts); free(tb); dvf_free(&D); return 0;
}

/* tricmp: two sheet-identity features on the same triplets (merge-flag --sheet-pairs tsv + pfeats-order feature files), paired: per gap bin
   both accuracies P(score(a, s) > score(a, b)), their difference with a paired bootstrap 95 % interval (triplets resampled with
   replacement, --boot draws), and both pair AUCs. A feature is FILE.dvf:BLOCK (tok | dense | ink; default dense: the whole row of a
   dino-pfeats file) or try9 (-|phase turns| from the tsv). --boxes LIST (comma-separated tsv box names, or @FILE one per line): only those */
static int tri_feat(const char *spec, dvf *D, int *a0, int *a1) {   /* 0 dvf block, 1 try9, -1 error */
    if (!strcmp(spec, "try9")) return 1;
    char p[1024]; snprintf(p, sizeof p, "%s", spec); char *c = strrchr(p, ':'); const char *blk = "dense";
    if (c && (!strcmp(c + 1, "tok") || !strcmp(c + 1, "dense") || !strcmp(c + 1, "ink"))) { *c = 0; blk = c + 1; }
    if (dvf_read(D, p, "tok,dense,ink")) return -1;
    if (!strcmp(blk, "tok")) { *a0 = 0; *a1 = D->H.E; } else if (!strcmp(blk, "dense")) { *a0 = D->H.E; *a1 = D->H.E + D->H.nd; } else { *a0 = D->H.E + D->H.nd; *a1 = D->H.F; }
    if (*a1 <= *a0) { fprintf(stderr, "dinovol-probe tricmp: %s: empty %s block\n", p, blk); return -1; }
    return 0;
}
static int cmd_tricmp(int argc, char **argv) {
    const char *tsv = opt(argc, argv, "--pairs", nullptr), *sc = opt(argc, argv, "--scroll", nullptr), *fa = opt(argc, argv, "--a", nullptr), *fb = opt(argc, argv, "--b", nullptr);
    const char *bx = opt(argc, argv, "--boxes", ""), *tag = opt(argc, argv, "--tag", ""); const int nboot = opt_atoi("--boot", opt(argc, argv, "--boot", "2000"));
    if (!tsv || !sc || !fa || !fb) { fprintf(stderr, "usage: ufsm dinovol-probe tricmp --pairs PAIRS.tsv --scroll S --a F.dvf[:tok|dense|ink]|try9 --b ... [--boxes B1,B2|@FILE] [--boot 2000] [--tag T]\n"); return 2; }
    char (*keep)[64] = nullptr; int nkeep = 0;
    if (bx[0]) { keep = malloc(sizeof *keep * 4096);
        if (bx[0] == '@') { FILE *kf = fopen(bx + 1, "r"); char l[256]; if (!kf) { fprintf(stderr, "dinovol-probe tricmp: cannot read %s\n", bx + 1); return 1; }
                            while (nkeep < 4096 && fgets(l, sizeof l, kf)) { l[strcspn(l, " \t\r\n")] = 0; if (l[0] && l[0] != '#') snprintf(keep[nkeep++], 64, "%s", l); } fclose(kf); }
        else { char *t = strdup(bx), *sv = nullptr; for (char *q = strtok_r(t, ",", &sv); q && nkeep < 4096; q = strtok_r(nullptr, ",", &sv)) snprintf(keep[nkeep++], 64, "%s", q); free(t); } }
    dvf DA = {0}, DB = {0}; int a0 = 0, a1 = 0, b0 = 0, b1 = 0; const int ka = tri_feat(fa, &DA, &a0, &a1), kb = tri_feat(fb, &DB, &b0, &b1);
    if (ka < 0 || kb < 0) return 1;
    FILE *f = fopen(tsv, "r"); if (!f) return 1; char ln[2048]; long n = 0, cap = 1024, row = 0;
    float *gap = malloc(sizeof(float) * cap), *ts = malloc(sizeof(float) * cap), *tb = malloc(sizeof(float) * cap); long *ri = malloc(sizeof(long) * cap);
    while (fgets(ln, sizeof ln, f)) { if (ln[0] == '#') continue; char box[64], s2[32]; float gg, ds, db, t1, t2;
        if (sscanf(ln, "%63s %31s %f %f %f %f %f", box, s2, &gg, &ds, &db, &t1, &t2) != 7 || strcmp(s2, sc)) continue;
        const long r = row++; int ok = !nkeep; for (int k = 0; k < nkeep && !ok; k++) ok = !strcmp(keep[k], box);
        if (!ok) continue;
        if (n == cap) { cap *= 2; gap = realloc(gap, sizeof(float) * cap); ts = realloc(ts, sizeof(float) * cap); tb = realloc(tb, sizeof(float) * cap); ri = realloc(ri, sizeof(long) * cap); }
        gap[n] = gg; ts[n] = t1; tb[n] = t2; ri[n] = r; n++; }
    fclose(f);
    if ((!ka && DA.n != 3 * row) || (!kb && DB.n != 3 * row)) { fprintf(stderr, "dinovol-probe tricmp: feature rows %ld / %ld for %ld %s triplets\n", DA.n, DB.n, row, sc); return 1; }
    /* per triplet: score pairs (same, adjacent) of both features */
    double *sa = malloc(sizeof(double) * n * 4);
    for (long i = 0; i < n; i++) for (int w = 0; w < 2; w++) {
        const int k = w ? kb : ka; const dvf *D = w ? &DB : &DA; const int c0 = w ? b0 : a0, c1 = w ? b1 : a1; double cs, cb;
        if (k == 1) { cs = -ts[i]; cb = -tb[i]; }
        else { const long r = ri[i]; const float *a = D->X + (size_t)(3 * r) * D->Fs + c0, *s = D->X + (size_t)(3 * r + 1) * D->Fs + c0, *b = D->X + (size_t)(3 * r + 2) * D->Fs + c0;
               cs = cosf16(a, s, c1 - c0); cb = cosf16(a, b, c1 - c0); }
        sa[4 * i + 2 * w] = cs; sa[4 * i + 2 * w + 1] = cb; }
    const double ge[5] = {0, 50, 100, 200, 1e30}; long *idx = malloc(sizeof(long) * n); double *p1 = malloc(sizeof(double) * n), *g1 = malloc(sizeof(double) * n), *bd = malloc(sizeof(double) * (nboot > 0 ? nboot : 1));
    uint64_t rs = 0x9e3779b97f4a7c15ull;
    for (int bin = -1; bin < 4; bin++) {
        long m = 0; for (long i = 0; i < n; i++) if (bin < 0 || (gap[i] >= ge[bin] && gap[i] < ge[bin + 1])) idx[m++] = i;
        double wa = 0, wb = 0; for (long j = 0; j < m; j++) { const double *q = sa + 4 * idx[j]; wa += q[0] > q[1]; wb += q[2] > q[3]; }
        double aucv[2]; for (int w = 0; w < 2; w++) { for (long j = 0; j < m; j++) { p1[j] = sa[4 * idx[j] + 2 * w]; g1[j] = sa[4 * idx[j] + 2 * w + 1]; } aucv[w] = pair_auc(p1, g1, m); }
        for (int t = 0; t < nboot && m; t++) { double d = 0;
            for (long j = 0; j < m; j++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; const double *q = sa + 4 * idx[rs % (uint64_t)m]; d += (double)(q[0] > q[1]) - (double)(q[2] > q[3]); }
            bd[t] = d / m; }
        for (int i = 1; i < nboot; i++) { const double v = bd[i]; int j = i - 1; while (j >= 0 && bd[j] > v) { bd[j + 1] = bd[j]; j--; } bd[j + 1] = v; }
        const double lo = nboot && m ? bd[(int)(0.025 * nboot)] : NAN, hi = nboot && m ? bd[(int)(0.975 * nboot) < nboot ? (int)(0.975 * nboot) : nboot - 1] : NAN;
        if (bin < 0) printf("tricmp %s %s all     ", tag, sc); else printf("tricmp %s %s %g-%g%*s", tag, sc, ge[bin], ge[bin + 1] > 1e29 ? INFINITY : ge[bin + 1], bin == 3 ? 4 : bin == 0 ? 3 : 1, "");
        printf(" n %6ld | acc a %.3f b %.3f d %+.3f [%+.3f, %+.3f] | auc a %.3f b %.3f\n", m, m ? wa / m : NAN, m ? wb / m : NAN, m ? (wa - wb) / m : NAN, lo, hi, aucv[0], aucv[1]);
    }
    free(sa); free(idx); free(p1); free(g1); free(bd); free(gap); free(ts); free(tb); free(ri); free(keep); if (!ka) dvf_free(&DA); if (!kb) dvf_free(&DB);
    return 0;
}

/* stats: the normalisation statistics of every scan a crop list uses, CPU only (so feats does not hold a GPU while it reads them) */
static int cmd_stats(int argc, char **argv) {
    const char *root = opt(argc, argv, "--root", "/vesuvius/ufsm/v2/ct"), *cdir = opt(argc, argv, "--crops", nullptr), *list = opt(argc, argv, "--list", nullptr),
               *cache = opt(argc, argv, "--cache", nullptr);
    const int nthreads = ufsm_threads(opt_atoi("--threads", opt(argc, argv, "--threads", "0")), 6);
    if (!cdir) { fprintf(stderr, "usage: ufsm dinovol-probe stats --crops DIR [--list crops.tsv] [--stats-dir DIR] [--root CTROOT] [--threads 6] [--cache DIR]\n"); return 2; }
    const char *sdir = opt(argc, argv, "--stats-dir", cdir);
    char lp[1400]; if (!list) { snprintf(lp, sizeof lp, "%s/crops.tsv", cdir); list = lp; }
    FILE *lf = fopen(list, "r"); if (!lf) { fprintf(stderr, "dinovol-probe: cannot read %s\n", list); return 1; }
    store_global_init(); store *s = store_open(root); char line[4096], done[64][512]; int nd = 0, rc = 0;
    while (fgets(line, sizeof line, lf) && !rc) {   /* crops.tsv column 7: the CT key */
        if (line[0] == '#') continue; line[strcspn(line, "\n")] = 0; char *f = line; for (int k = 0; k < 6 && f; k++) { f = strchr(f, '\t'); if (f) f++; }
        if (!f || !*f) continue; int seen = 0; for (int k = 0; k < nd; k++) seen |= !strcmp(done[k], f);
        if (seen || nd >= 64) continue; snprintf(done[nd++], 512, "%s", f);
        char ak[600]; snprintf(ak, sizeof ak, "%s/0", f); z3 *ct = s ? z3_open(s, ak, cache) : nullptr; float S[3];
        if (!ct || scan_stats(sdir, f, ct, nthreads, S)) { fprintf(stderr, "dinovol-probe: cannot open / normalise %s %s\n", root, f); rc = 1; }
        if (ct) z3_close(ct);
    }
    fclose(lf); return rc;
}

/* ---- ft (lead 11-30): fine-tune the last K transformer blocks of a dinovol checkpoint (+ a linear head E -> hd) on sheet-identity
   triplets built on the fly from GT winding codes, outside the scored boxes. Per step one T^3 tile of the CT level the net runs on
   (--key), the codes at twice its resolution (--codes-key: wrap = (code - 1) / 18 mod 14, as merge-flag --sheet-pairs). Anchors a: random
   labelled voxels; b the nearest labelled voxel one turn off (ft_dw) (distance d, 2..--dmax tile voxels); s a voxel of a's wrap at |a - s| within
   [0.75, 1.25] d (merge-flag's matched distance, any direction). Features: the final-LayerNorm patch tokens trilinear between token centres
   8 k + 3.5 (dino-pfeats' readout), then the head; loss softplus(tau (cos(a, b) - cos(a, s))). Tiles overlapping any --pairs box of
   --scroll (their triplets' bounding box + 16) are never drawn. K 0: the head alone on frozen tokens. Out: a dv_ft_save file
   (dino-pfeats --ft FILE scores it: the tok block is then the head's output). ---- */
typedef struct { int64_t o[3]; uint8_t *ct; int np; float *pt; uint8_t *wr; int32_t *ak; } ft_item;   /* ak: absolute winding k = round(18 q) (--pot-mesh), INT32_MIN unknown */
typedef struct {
    z3 *ct, *cz[2], *cc[2]; int ncz, T, minlab, nbox, Q;   /* cz: one or two code rasters (a voxel's code: the first non-zero); cc: their meshes' coarse turn arrays (--pot-mesh) */ int64_t (*box)[6]; uint64_t rng; int64_t shp[3]; int nth;
    int ncand; int64_t (*cand)[3];   /* code shards (L1 origins) holding data */
    ft_item ring[2]; int head, count, stop; pthread_mutex_t mu; pthread_cond_t cv; long tried;
} ft_feed;
static uint64_t ft_rand(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }
static int ft_draw(ft_feed *F, ft_item *it) {
    const int T = F->T, T2 = 2 * T, mg = 8; const int64_t n2[3] = {T2, T2, T2}, n1[3] = {T, T, T};
    const size_t V2 = (size_t)T2 * T2 * T2;
    uint8_t *code = malloc(V2), *code2 = F->ncz > 1 ? malloc(V2) : nullptr, *src = F->ncz > 1 ? malloc(V2) : nullptr, *crs = F->cc[0] ? malloc(V2) : nullptr, *crs2 = F->cc[1] ? malloc(V2) : nullptr;
#define FT_FREE() do { free(code); free(code2); free(src); free(crs); free(crs2); } while (0)
    for (;;) {
        if (F->stop) { FT_FREE(); return -1; }
        F->tried++;
        const int64_t *c = F->cand[ft_rand(&F->rng) % (uint64_t)F->ncand]; int64_t o[3];
        for (int d = 0; d < 3; d++) { int64_t v = (c[d] + (int64_t)(ft_rand(&F->rng) % 512)) / 2 - T / 2; if (v > F->shp[d] - T) v = F->shp[d] - T; if (v < 0) v = 0; o[d] = v; }
        int bad = 0;
        for (int b = 0; b < F->nbox && !bad; b++) { int in = 1; for (int d = 0; d < 3; d++) in &= o[d] < F->box[b][3 + d] + 16 && o[d] + T > F->box[b][d] - 16; bad = in; }
        if (bad) continue;
        const int64_t o2[3] = {2 * o[0], 2 * o[1], 2 * o[2]};
        if (z3_read(F->cz[0], o2, n2, code, F->nth) || (code2 && z3_read(F->cz[1], o2, n2, code2, F->nth))) { fprintf(stderr, "dinovol-probe ft: code read: %s\n", z3_error()); FT_FREE(); return -1; }
        if (code2) for (size_t i = 0; i < V2; i++) { src[i] = 0; if (!code[i] || code[i] == 255) { if (code2[i] && code2[i] != 255) { code[i] = code2[i]; src[i] = 1; } } }
        for (size_t i = 0; i < V2; i++) if (code[i] == 255) code[i] = 0;   /* (a mesh conflict: unlabelled) */
        long nl = 0; for (int z = 2 * mg; z < T2 - 2 * mg; z++) for (int y = 2 * mg; y < T2 - 2 * mg; y++) { const uint8_t *r = code + ((size_t)z * T2 + y) * T2; for (int x = 2 * mg; x < T2 - 2 * mg; x++) nl += r[x] != 0; }
        if (nl < F->minlab) continue;
        if (crs && (z3_read(F->cc[0], o2, n2, crs, F->nth) || (crs2 && z3_read(F->cc[1], o2, n2, crs2, F->nth)))) { fprintf(stderr, "dinovol-probe ft: coarse turn read: %s\n", z3_error()); FT_FREE(); return -1; }
        /* up to Q labelled voxels, uniformly (reservoir), in tile coordinates (L1 voxel q -> q / 2 - 0.25) */
        it->np = 0; long seen = 0;
        for (int z = 2 * mg; z < T2 - 2 * mg; z++) for (int y = 2 * mg; y < T2 - 2 * mg; y++) { const uint8_t *r = code + ((size_t)z * T2 + y) * T2;
            for (int x = 2 * mg; x < T2 - 2 * mg; x++) { if (!r[x]) continue;
                const long i = seen++, j = i < F->Q ? i : (long)(ft_rand(&F->rng) % (uint64_t)(i + 1));
                if (j >= F->Q) continue;
                if (i < F->Q) it->np = (int)i + 1;
                it->pt[3 * j] = z * 0.5f - 0.25f; it->pt[3 * j + 1] = y * 0.5f - 0.25f; it->pt[3 * j + 2] = x * 0.5f - 0.25f; it->wr[j] = (uint8_t)(r[x] - 1);
                if (crs) { const size_t vi = (size_t)(r - code) + x; const uint8_t cb = src && src[vi] ? (crs2 ? crs2[vi] : 0) : crs[vi];
                    it->ak[j] = cb > 1 && cb < 254 ? 252 * ((int32_t)cb - 101) + r[x] - 1 : INT32_MIN; } } }
        if (z3_read(F->ct, o, n1, it->ct, F->nth)) { fprintf(stderr, "dinovol-probe ft: CT read: %s\n", z3_error()); FT_FREE(); return -1; }
        memcpy(it->o, o, sizeof o); FT_FREE(); return 0;
#undef FT_FREE
    }
}
static void *ft_worker(void *arg) {
    ft_feed *F = arg;
    for (;;) {
        pthread_mutex_lock(&F->mu);
        while (F->count == 2 && !F->stop) pthread_cond_wait(&F->cv, &F->mu);
        if (F->stop) { pthread_mutex_unlock(&F->mu); return nullptr; }
        ft_item *it = &F->ring[(F->head + F->count) % 2];
        pthread_mutex_unlock(&F->mu);
        const int rc = ft_draw(F, it);
        pthread_mutex_lock(&F->mu);
        if (rc) { F->stop = 2; pthread_cond_broadcast(&F->cv); pthread_mutex_unlock(&F->mu); return nullptr; }
        F->count++; pthread_cond_broadcast(&F->cv); pthread_mutex_unlock(&F->mu);
    }
}
/* the winding difference a - b of two codes (GT rasters 1..252: 18 steps a turn, 14 turns) in steps, -126..125. Along a sheet it changes
   slowly (the turn fraction is the angle), across a sheet gap by ~18: a plain (code - 1) / 18 wrap index would call the same sheet on either
   side of the seam one turn apart */
static int ft_dw(int a, int b) { return (a - b + 126 + 252) % 252 - 126; }
/* the triplets of one tile: (a, s, b) point indices, at most A */
static int ft_triplets(const ft_item *it, int A, float dmax, uint64_t *rng, int *tri, const int *ins, int nin) {   /* ins: points inside blanked blocks (half the anchors) */
    int n = 0;
    for (int t = 0; t < 4 * A && n < A; t++) {
        const int a = nin && (t & 1) == 0 ? ins[ft_rand(rng) % (uint64_t)nin] : (int)(ft_rand(rng) % (uint64_t)it->np); const float *pa = it->pt + 3 * a; const int wa = it->wr[a];
        int b = -1; float db = dmax * dmax;
        for (int j = 0; j < it->np; j++) { const int dw = abs(ft_dw(it->wr[j], wa)); if (dw < 11 || dw > 25) continue;   /* one turn off (+-0.4) */
            const float *q = it->pt + 3 * j; const float d2 = (q[0] - pa[0]) * (q[0] - pa[0]) + (q[1] - pa[1]) * (q[1] - pa[1]) + (q[2] - pa[2]) * (q[2] - pa[2]);
            if (d2 < db && d2 >= 4.f) { db = d2; b = j; } }
        if (b < 0) continue;
        const float d = sqrtf(db), lo = 0.75f * d, hi = 1.25f * d; int sj = -1, cnt = 0;
        for (int j = 0; j < it->np; j++) { if (abs(ft_dw(it->wr[j], wa)) > 7) continue;   /* the same turn (within 0.4) */
            const float *q = it->pt + 3 * j; const float d2 = (q[0] - pa[0]) * (q[0] - pa[0]) + (q[1] - pa[1]) * (q[1] - pa[1]) + (q[2] - pa[2]) * (q[2] - pa[2]);
            if (d2 < lo * lo || d2 > hi * hi) continue;
            if (ft_rand(rng) % (uint64_t)(++cnt) == 0) sj = j; }
        if (sj < 0) continue;
        tri[3 * n] = a; tri[3 * n + 1] = sj; tri[3 * n + 2] = b; n++;
    }
    return n;
}
/* trilinear token weights at tile point p (pfeats' clamp) */
static void ft_w8(const float *p, int g, int E, float *w8, size_t *ix) {
    int ci[3]; float fr[3];
    for (int d = 0; d < 3; d++) { double u = (p[d] - 3.5) / 8; if (u < 0) u = 0; if (u > g - 1) u = g - 1; ci[d] = (int)u; if (ci[d] > g - 2) ci[d] = g - 2; fr[d] = (float)(u - ci[d]); }
    for (int k = 0; k < 8; k++) { const int dz = k >> 2, dy = (k >> 1) & 1, dx = k & 1;
        w8[k] = (dz ? fr[0] : 1 - fr[0]) * (dy ? fr[1] : 1 - fr[1]) * (dx ? fr[2] : 1 - fr[2]); ix[k] = (size_t)(5 + ((ci[0] + dz) * g + ci[1] + dy) * g + ci[2] + dx) * E; }
}
static void ft_adam(float *p, const float *g, float *m, float *v, size_t n, float lr, int step) {
    const float b1 = 0.9f, b2 = 0.999f, c1 = 1.f - powf(b1, (float)step), c2 = 1.f - powf(b2, (float)step);
    for (size_t i = 0; i < n; i++) { m[i] = b1 * m[i] + (1 - b1) * g[i]; v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i]; p[i] -= lr * (m[i] / c1) / (sqrtf(v[i] / c2) + 1e-8f); }
}
static int cmd_ft(int argc, char **argv) {
    const char *ck = opt(argc, argv, "--ckpt", nullptr), *root = opt(argc, argv, "--root", "/vesuvius/ufsm/v2/ct"), *key = opt(argc, argv, "--key", nullptr),
               *croot = opt(argc, argv, "--codes-root", nullptr), *ckey = opt(argc, argv, "--codes-key", "4.798"), *pairs = opt(argc, argv, "--pairs", nullptr),
               *sc = opt(argc, argv, "--scroll", "1667"), *out = opt(argc, argv, "--out", nullptr), *sdir = opt(argc, argv, "--stats-dir", "."), *init = opt(argc, argv, "--init", nullptr);
    const int K = opt_atoi("--K", opt(argc, argv, "--K", "2")), hd = opt_atoi("--hd", opt(argc, argv, "--hd", "64")), T = opt_atoi("--tile", opt(argc, argv, "--tile", "128")),
              A = opt_atoi("--anchors", opt(argc, argv, "--anchors", "256")), steps = opt_atoi("--steps", opt(argc, argv, "--steps", "0")),
              every = opt_atoi("--log-every", opt(argc, argv, "--log-every", "25")), warm = opt_atoi("--warmup", opt(argc, argv, "--warmup", "50"));
    const double minutes = opt_atof("--minutes", opt(argc, argv, "--minutes", "25")), lr = opt_atof("--lr", opt(argc, argv, "--lr", "1e-5")),
                 hlr = opt_atof("--hlr", opt(argc, argv, "--hlr", "1e-3")), tau = opt_atof("--tau", opt(argc, argv, "--tau", "10")), dmax = opt_atof("--dmax", opt(argc, argv, "--dmax", "40"));
    const int nthreads = ufsm_threads(opt_atoi("--threads", opt(argc, argv, "--threads", "0")), 6);
    if (!ck || !key || !croot || !pairs || !out || T % 16 || T < 64 || K < 0 || hd < 0 || (!K && !hd) || A < 8 || A > 256) {
        fprintf(stderr, "usage: ufsm dinovol-probe ft --ckpt PT --key CTKEY --codes-root DIR --pairs PAIRS.tsv --out FT.bin [--root CTROOT] [--codes-key 4.798] [--scroll 1667]\n"
                        "         [--K 2] [--hd 64 (0: no head)] [--tile 128] [--anchors 256 (8..256)] [--minutes 25] [--steps 0] [--lr 1e-5] [--hlr 1e-3] [--warmup 50] [--tau 10]\n"
                        "         [--dmax 40] [--init FT.bin] [--min-labelled 4000] [--dry N (CPU: N tiles' data only)] [--stats-dir DIR] [--gpu 0] [--seed 1] [--threads 6] [--log-every 25]\n"
                        "         [--near-w 3 (triplets with |a - b| <= 50 um)] [--um 9.596] [--blank 0 (share of blanked input blocks)] [--blank-block 32]\n"
                        "         [--pot-mesh QA[,QB] (the --codes-root rasters' meshes: absolute winding, the dn_pot head) [--pot-scale 16] [--pot-delta 0.25]]\n"
                        "         [--pair-w 0 (far-pair winding head, src/dn_far.h)] [--pair-n 256] [--pair-mm 1,2.4]   (--codes-root A[,B]: the first non-zero code)\n"); return 2; }
    /* excluded boxes: the bounding boxes of each --pairs box's triplet points (tsv columns 8-14: az ay ax sy sx by bx) */
    FILE *pf = fopen(pairs, "r"); if (!pf) { fprintf(stderr, "dinovol-probe ft: cannot read %s\n", pairs); return 1; }
    int nbox = 0; int64_t (*box)[6] = malloc(sizeof *box * 256); char nm[256][64]; char ln[2048];
    while (fgets(ln, sizeof ln, pf)) { if (ln[0] == '#') continue; char bn[64], s2[32]; float v[12];
        if (sscanf(ln, "%63s %31s %f %f %f %f %f %f %f %f %f %f %f %f", bn, s2, v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6, v + 7, v + 8, v + 9, v + 10, v + 11) != 14 || strcmp(s2, sc)) continue;
        int b = 0; while (b < nbox && strcmp(nm[b], bn)) b++;
        if (b == nbox) { if (nbox == 256) continue; snprintf(nm[nbox], 64, "%s", bn); for (int d = 0; d < 3; d++) { box[nbox][d] = INT64_MAX; box[nbox][3 + d] = INT64_MIN; } nbox++; }
        const float pz[3] = {v[5], v[5], v[5]}, py[3] = {v[6], v[8], v[10]}, px[3] = {v[7], v[9], v[11]};
        for (int k = 0; k < 3; k++) { const float q[3] = {pz[k], py[k], px[k]};
            for (int d = 0; d < 3; d++) { if ((int64_t)floorf(q[d]) < box[b][d]) box[b][d] = (int64_t)floorf(q[d]); if ((int64_t)ceilf(q[d]) + 1 > box[b][3 + d]) box[b][3 + d] = (int64_t)ceilf(q[d]) + 1; } } }
    fclose(pf);
    fprintf(stderr, "dinovol-probe ft: %d excluded %s boxes from %s\n", nbox, sc, pairs);
    store_global_init(); store *s = store_open(root);
    ft_feed FD = {0}; FD.ct = s ? z3_open(s, key, nullptr) : nullptr; float S[3];
    if (!FD.ct || scan_stats(sdir, key, FD.ct, nthreads, S)) { fprintf(stderr, "dinovol-probe ft: cannot open / normalise %s %s\n", root, key); return 1; }
    const z3_meta *zm = z3_meta_of(FD.ct);
    char crl[2][1024]; FD.ncz = 0;
    for (const char *c0 = croot; c0 && *c0 && FD.ncz < 2;) { const char *c1 = strchr(c0, ','); const size_t L = c1 ? (size_t)(c1 - c0) : strlen(c0);
        snprintf(crl[FD.ncz], sizeof crl[0], "%.*s", (int)L, c0); FD.ncz++; c0 = c1 ? c1 + 1 : nullptr; }
    FD.cand = malloc(sizeof *FD.cand * 65536);
    for (int r = 0; r < FD.ncz; r++) {
        store *cs = store_open(crl[r]); FD.cz[r] = cs ? z3_open(cs, ckey, nullptr) : nullptr;
        if (!FD.cz[r]) { fprintf(stderr, "dinovol-probe ft: cannot open codes %s %s\n", crl[r], ckey); return 1; }
        const z3_meta *cm = z3_meta_of(FD.cz[r]);
        for (int d = 0; d < 3; d++) { FD.shp[d] = zm->shape[d]; if (cm->shape[d] < 2 * zm->shape[d] - 2) { fprintf(stderr, "dinovol-probe ft: codes %lld are not at twice the CT's resolution (%lld)\n", (long long)cm->shape[d], (long long)zm->shape[d]); return 1; } }
        /* shards with data (a local codes root: the files c/i/j/k of the 512^3 chunk grid) */
        for (int64_t i = 0; i * 512 < cm->shape[0]; i++) for (int64_t j = 0; j * 512 < cm->shape[1]; j++) for (int64_t k = 0; k * 512 < cm->shape[2]; k++) {
            char p[1600]; snprintf(p, sizeof p, "%s/%s/c/%lld/%lld/%lld", crl[r], ckey, (long long)i, (long long)j, (long long)k); struct stat st;
            if (!stat(p, &st) && st.st_size > 4096 && FD.ncand < 65536) { FD.cand[FD.ncand][0] = i * 512; FD.cand[FD.ncand][1] = j * 512; FD.cand[FD.ncand][2] = k * 512; FD.ncand++; } }
    }
    const char *pmesh = opt(argc, argv, "--pot-mesh", nullptr);   /* the meshes of each --codes-root, in order: their coarse turn arrays -> absolute winding */
    if (pmesh) {
        char ck1[1100]; snprintf(ck1, sizeof ck1, "%s", key); char *sl = strrchr(ck1, '/'); if (!sl) { fprintf(stderr, "dinovol-probe ft: --pot-mesh needs a --key ending in /LEVEL\n"); return 2; }
        snprintf(sl + 1, sizeof ck1 - (size_t)(sl + 1 - ck1), "1");
        int r = 0;
        for (const char *c0 = pmesh; c0 && *c0 && r < 2; r++) { const char *c1 = strchr(c0, ','); const size_t L = c1 ? (size_t)(c1 - c0) : strlen(c0); char dir[1024];
            snprintf(dir, sizeof dir, "%.*s", (int)L, c0); c0 = c1 ? c1 + 1 : nullptr;
            z3 *l1 = s ? z3_open(s, ck1, nullptr) : nullptr;
            FD.cc[r] = l1 ? mesh_codes_open(dir, "q.tif", nullptr, 1, l1, -2) : nullptr;
            if (!FD.cc[r]) { fprintf(stderr, "dinovol-probe ft: --pot-mesh %s: cannot open its coarse turn array (CT %s)\n", dir, ck1); return 1; } }
        if (r != FD.ncz) { fprintf(stderr, "dinovol-probe ft: --pot-mesh names %d mesh dirs for %d --codes-root rasters\n", r, FD.ncz); return 2; }
    }
    if (!FD.ncand) { fprintf(stderr, "dinovol-probe ft: no code shards under %s/%s/c (local zarr v3 rasters with 512^3 shards expected)\n", croot, ckey); return 1; }
    FD.T = T; FD.minlab = opt_atoi("--min-labelled", opt(argc, argv, "--min-labelled", "4000")); FD.nbox = nbox; FD.box = box; FD.Q = 8192; FD.nth = nthreads;
    FD.rng = strtoull(opt(argc, argv, "--seed", "1"), nullptr, 10) * 0x9E3779B97F4A7C15ull + 7;
    for (int r = 0; r < 2; r++) { FD.ring[r].ct = malloc((size_t)T * T * T); FD.ring[r].pt = malloc((size_t)FD.Q * 12); FD.ring[r].wr = malloc((size_t)FD.Q); FD.ring[r].ak = malloc(sizeof(int32_t) * FD.Q); }
    pthread_mutex_init(&FD.mu, nullptr); pthread_cond_init(&FD.cv, nullptr);
    fprintf(stderr, "dinovol-probe ft: %d code shards with data; CT %s median %.1f scale %.2f\n", FD.ncand, key, S[0], S[1]);
    const int dry = opt_atoi("--dry", opt(argc, argv, "--dry", "0"));
    if (dry > 0) {   /* CPU only: draw tiles, report their labelled voxels and triplets (no GPU, no net) */
        uint64_t r2 = FD.rng ^ 0xABCDEF; int *tr = malloc(sizeof(int) * 3 * A); const double t0 = pnow();
        for (int k = 0; k < dry; k++) {
            if (ft_draw(&FD, &FD.ring[0])) return 1;
            const ft_item *it = &FD.ring[0]; const int nt = ft_triplets(it, A, (float)dmax, &r2, tr, nullptr, 0); double dm = 0, wr[14] = {0};
            for (int i = 0; i < nt; i++) { const float *a = it->pt + 3 * tr[3 * i], *b = it->pt + 3 * tr[3 * i + 2]; dm += sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])); }
            for (int i = 0; i < it->np; i++) wr[it->wr[i] / 18]++;
            int nw = 0; for (int w = 0; w < 14; w++) nw += wr[w] > 0;
            if (FD.cc[0]) { int na = 0, bad = 0; int32_t lo = INT32_MAX, hi = INT32_MIN;
                for (int i = 0; i < it->np; i++) { const int32_t k = it->ak[i]; if (k == INT32_MIN) continue; na++; if (k < lo) lo = k; if (k > hi) hi = k;
                    if (((k % 252) + 252) % 252 != it->wr[i]) bad++; }
                fprintf(stderr, "dinovol-probe ft dry: absolute winding on %d / %d points, %.1f turns spanned, %d inconsistent with the fine code\n", na, it->np, na ? (hi - lo) / 18.0 : 0, bad); }
            fprintf(stderr, "dinovol-probe ft dry: tile %lld %lld %lld: %d points, %d wraps, %d triplets, mean |a - b| %.1f voxels (%ld draws, %.1f s)\n",
                    (long long)it->o[0], (long long)it->o[1], (long long)it->o[2], it->np, nw, nt, nt ? dm / nt : 0, FD.tried, pnow() - t0);
        }
        return 0;
    }
    if (xnet_init(opt_atoi("--gpu", opt(argc, argv, "--gpu", "0"))) || nn_init(opt_atoi("--gpu", opt(argc, argv, "--gpu", "0")))) return 1;
    dv_net *net = dv_load(ck); if (!net) return 1;
    const int E = dv_embed_dim(net), g = T / 8, N = g * g * g + 5, HD = hd ? hd : E;
    pthread_t th; pthread_create(&th, nullptr, ft_worker, &FD);
    uint8_t *u8d = xmalloc_dev((size_t)T * T * T);
    /* the head (hd 0: identity), host fp32, Adam state */
    float *Wh = calloc((size_t)HD * (E + 1), 4), *gW = calloc((size_t)HD * (E + 1), 4), *mW = calloc((size_t)HD * (E + 1), 4), *vW = calloc((size_t)HD * (E + 1), 4);
    uint64_t hr = FD.rng ^ 0x5555;
    if (hd) for (size_t i = 0; i < (size_t)HD * E; i++) { const double u1 = (ft_rand(&hr) >> 11) * 0x1.0p-53 + 1e-300, u2 = (ft_rand(&hr) >> 11) * 0x1.0p-53;
        Wh[(i / E) * (E + 1) + i % E] = (float)(sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2) / sqrt((double)E)); }
    int rc = 0; ft_item *it = nullptr;
    #define FT_NEXT() do { pthread_mutex_lock(&FD.mu); if (it) { FD.head = (FD.head + 1) % 2; FD.count--; pthread_cond_broadcast(&FD.cv); } \
        while (!FD.count && !FD.stop) pthread_cond_wait(&FD.cv, &FD.mu); it = FD.count ? &FD.ring[FD.head] : nullptr; pthread_mutex_unlock(&FD.mu); } while (0)
    /* parity: the first tile through the fp16 blocks, then through the fp32 at_block ones */
    FT_NEXT(); if (!it) { fprintf(stderr, "dinovol-probe ft: no training tile\n"); return 1; }
    xh2d(u8d, it->ct, (size_t)T * T * T);
    size_t ntok = (size_t)(N - 5) * E; uint16_t *t16 = malloc(ntok * 2), *t16b = malloc(ntok * 2);
    if (dv_forward(net, u8d, T, S[0], S[1], S[2])) return 1;
    xd2h(t16, dv_tokens(net), ntok * 2);
    if (init) { int ihd = 0; float *ih = nullptr; if (dv_ft_load(net, init, &ih, &ihd)) return 1;
        if (dv_ft_blocks(net) != K || ihd != hd) { fprintf(stderr, "dinovol-probe ft: --init %s has K %d hd %d, not %d / %d\n", init, dv_ft_blocks(net), ihd, K, hd); return 1; }
        if (ih) { memcpy(Wh, ih, (size_t)HD * (E + 1) * 4); free(ih); } }
    else if (dv_ft_init(net, ck, K)) return 1;
    if (K) {
        if (dv_forward(net, u8d, T, S[0], S[1], S[2])) return 1;
        xd2h(t16b, dv_tokens(net), ntok * 2);
        double num = 0, den = 0, cs = 0; for (int r = 0; r < N - 5; r++) { double ab = 0, aa = 0, bb = 0;
            for (int e = 0; e < E; e++) { const double a = h2f(t16[(size_t)r * E + e]), b = h2f(t16b[(size_t)r * E + e]); num += (a - b) * (a - b); den += a * a; ab += a * b; aa += a * a; bb += b * b; }
            cs += ab / sqrt(aa * bb + 1e-30); }
        fprintf(stderr, "dinovol-probe ft: parity fp16 blocks vs fp32 at_block (K %d%s): token rel L2 %.2e, mean cos %.6f\n", K, init ? ", --init" : "", sqrt(num / den), cs / (N - 5));
    }
    free(t16); free(t16b);
    size_t np = 0; float *P = dv_ft_params(net, &np), *G = dv_ft_grads(net), *m1 = np ? nn_malloc(np * 4) : nullptr, *v1 = np ? nn_malloc(np * 4) : nullptr;
    if (np) { nn_zero(m1, np * 4); nn_zero(v1, np * 4); }
    fprintf(stderr, "dinovol-probe ft: K %d (%zu parameters), head %d, tile %d, %d anchors, lr %g / %g, tau %g\n", K, np, hd, T, A, lr, hlr, tau);
    dv_ft_train(net, 1);
    float *tok = malloc((size_t)N * E * 4), *dtok = malloc((size_t)N * E * 4), *dtokd = K ? nn_malloc((size_t)N * E * 4) : nullptr;
    /* far context (lead 11-30): input blank-out (--blank: the share of bb^3 blocks set to the scan median, half the anchors and pair
       points inside them), the near-gap weight of triplets (--near-w for |a - b| <= 50 um), the pairwise winding loss (src/dvpair.h)
       on pairs --pair-mm apart: rv-dinodist's far-pair head (src/dn_far.h) on the unit head embeddings (--pair-w) */
    const double blank = opt_atof("--blank", opt(argc, argv, "--blank", "0")), nearw = opt_atof("--near-w", opt(argc, argv, "--near-w", "3")),
                 um = opt_atof("--um", opt(argc, argv, "--um", "9.596")), pw = opt_atof("--pair-w", opt(argc, argv, "--pair-w", "0"));
    const int bb = opt_atoi("--blank-block", opt(argc, argv, "--blank-block", "32")), PN = opt_atoi("--pair-n", opt(argc, argv, "--pair-n", "256"));
    float pmin = 1.f, pmax = 2.4f; sscanf(opt(argc, argv, "--pair-mm", "1,2.4"), "%f,%f", &pmin, &pmax);
    if (blank < 0 || blank > 0.9 || bb < 8 || T % bb || PN < 1 || PN > 1024 || !(pmax > pmin) || !(um > 0)) { fprintf(stderr, "dinovol-probe ft: bad --blank / --blank-block / --pair-n / --pair-mm / --um\n"); return 2; }
    const float nearv = (float)(50.0 / um), pdmin = (float)(pmin * 1000 / um), pdmax = (float)(pmax * 1000 / um);
    if (pw > 0 && pdmax > T - 16) fprintf(stderr, "DEFAULTED: dinovol-probe ft: --pair-mm up to %.2f mm (%.0f voxels) does not fit tile %d: pairs only up to the tile's own spread\n", pmax, pdmax, T);
    fprintf(stderr, "dinovol-probe ft: blank %.2f (%d^3 blocks), near-gap weight %.1f (<= %.1f voxels), pairs %s (w %.2f, %d a step, %.0f-%.0f voxels)\n", blank, bb, nearw, nearv, pw > 0 ? "on" : "off", pw, PN, pdmin, pdmax);
    const int MP = 3 * A + 2 * PN, Q = FD.Q;
    int *tri = malloc(sizeof(int) * 3 * A), *prs = malloc(sizeof(int) * 2 * PN), *ins = malloc(sizeof(int) * Q); uint8_t *inb = calloc((size_t)Q, 1), *u8h = malloc((size_t)T * T * T);
    float (*w8)[8] = malloc(sizeof *w8 * MP); size_t (*ix)[8] = malloc(sizeof *ix * MP);
    float *tv = malloc((size_t)MP * E * 4), *gtv = malloc((size_t)MP * E * 4), *fv = malloc((size_t)3 * A * HD * 4), *gf = malloc((size_t)3 * A * HD * 4), *twt = malloc(sizeof(float) * A);
    /* the pair term: with --pot-mesh rv-dinodist's potential head on the ABSOLUTE winding (src/dn_pot.h: Huber on u_j - u_i - dk / 18 / S;
       1667 holds ~30 turns in 3 mm, mod 14 aliases), else the mod-14 dn_far head */
    const int usepot = FD.cc[0] != nullptr; const double pscale = opt_atof("--pot-scale", opt(argc, argv, "--pot-scale", "16")), pdelta = opt_atof("--pot-delta", opt(argc, argv, "--pot-delta", "0.25"));
    dn_far far = {0}; dn_pot pot = {0}; double spdk = 0, spe = 0;
    if (pw > 0 && (!hd || hd > FAR_MAXD || (usepot ? pot_init(&pot, HD, 128, FD.rng ^ 0x77) : far_init(&far, HD, 64, FD.rng ^ 0x77)))) { fprintf(stderr, "dinovol-probe ft: --pair-w needs a head of 1..%d (--hd)\n", FAR_MAXD); return 2; }
    if (pw > 0) fprintf(stderr, "dinovol-probe ft: pair term %s\n", usepot ? "dn_pot (absolute winding)" : "dn_far (mod 14 turns)");
    int *pvid = malloc(sizeof(int) * Q), *pdum = malloc(sizeof(int) * Q), *pxall = malloc(sizeof(int) * 3 * Q), *ppi = malloc(sizeof(int) * PN), *ppj = malloc(sizeof(int) * PN), *pcode = malloc(sizeof(int) * 2 * PN), *pxyz = malloc(sizeof(int) * 6 * PN);
    float *pe = malloc((size_t)2 * PN * HD * 4), *pge = malloc((size_t)2 * PN * HD * 4); double spb[2 * FAR_NB] = {0};
    const uint8_t fill = (uint8_t)(S[0] < 0 ? 0 : S[0] > 255 ? 255 : lrintf(S[0]));
    uint64_t trng = FD.rng ^ 0xABCDEF; const double t0 = pnow(); double sl = 0, sacc = 0, snacc = 0, snn = 0, spl = 0, sperr = 0; long sn = 0, stile = 0, spn = 0;
    int step = 0;
    for (; !rc; step++) {
        if (steps > 0 ? step >= steps : pnow() - t0 > minutes * 60) break;
        if (step) { FT_NEXT(); if (!it) { rc = 1; break; } }
        int nin = 0;
        if (blank > 0) {
            memcpy(u8h, it->ct, (size_t)T * T * T); const int gb = T / bb, nbk = gb * gb * gb, nb = (int)lrint(blank * nbk); uint8_t *bm = calloc((size_t)nbk, 1);
            for (int k = 0, t = 0; k < nb && t < 64 * nbk; t++) { const int c = (int)(ft_rand(&trng) % (uint64_t)nbk); if (bm[c]) continue; bm[c] = 1; k++;
                const int z0 = c / (gb * gb) * bb, y0 = c / gb % gb * bb, x0 = c % gb * bb;
                for (int z = z0; z < z0 + bb; z++) for (int y = y0; y < y0 + bb; y++) memset(u8h + ((size_t)z * T + y) * T + x0, fill, (size_t)bb); }
            for (int i = 0; i < it->np; i++) { int c3[3]; for (int d = 0; d < 3; d++) { int v = (int)floorf((it->pt[3 * i + d] + 0.5f) / bb); c3[d] = v < 0 ? 0 : v >= gb ? gb - 1 : v; }
                inb[i] = bm[(c3[0] * gb + c3[1]) * gb + c3[2]]; if (inb[i]) ins[nin++] = i; }
            free(bm);
        }
        xh2d(u8d, blank > 0 ? u8h : it->ct, (size_t)T * T * T);
        const int nt = ft_triplets(it, A, (float)dmax, &trng, tri, nin ? ins : nullptr, nin);
        int npr = 0;
        if (pw > 0 && usepot) {   /* pot_pairs on the points with an absolute winding (different k, distance-matched) */
            int nv = 0; for (int i = 0; i < it->np; i++) if (it->ak[i] != INT32_MIN) { pvid[nv] = i; pdum[nv] = it->ak[i]; for (int d = 0; d < 3; d++) pxall[3 * nv + d] = (int)lrintf(it->pt[3 * i + d]); nv++; }
            npr = pot_pairs(pdum, pxall, nv, pdmin, pdmax, PN, &trng, ppi, ppj);
            for (int k = 0; k < npr; k++) { prs[2 * k] = pvid[ppi[k]]; prs[2 * k + 1] = pvid[ppj[k]]; }
        } else if (pw > 0) {   /* far_pairs on the labelled points (one dummy component: distance-matched only), the pair's codes are set below */
            for (int i = 0; i < it->np; i++) { pdum[i] = 1 << 8; for (int d = 0; d < 3; d++) pxall[3 * i + d] = (int)lrintf(it->pt[3 * i + d]); }
            npr = far_pairs(pdum, pxall, it->np, pdmin, pdmax, PN, &trng, ppi, ppj);
            for (int k = 0; k < npr; k++) { prs[2 * k] = ppi[k]; prs[2 * k + 1] = ppj[k]; }
        }
        if (nt < 8) continue;
        if (K) { if (dv_forward(net, u8d, T, S[0], S[1], S[2])) { rc = 1; break; } int n2 = 0; nn_d2h(tok, dv_ft_tokens32(net, &n2), (size_t)N * E * 4); }
        else {   /* frozen: the fp16 tokens (the scored readout) */
            if (dv_forward(net, u8d, T, S[0], S[1], S[2])) { rc = 1; break; }
            uint16_t *th16 = malloc(ntok * 2); xd2h(th16, dv_tokens(net), ntok * 2);
            for (size_t i = 0; i < ntok; i++) tok[5 * (size_t)E + i] = h2f(th16[i]); free(th16); }
        /* features: the triplets' 3 nt points, then the pairs' 2 npr */
        const int nq = 3 * nt + 2 * npr;
        for (int q = 0; q < nq; q++) {
            const int pi = q < 3 * nt ? tri[q] : prs[q - 3 * nt]; ft_w8(it->pt + 3 * pi, g, E, w8[q], ix[q]);
            float *t = tv + (size_t)q * E; for (int e = 0; e < E; e++) { float v = 0; for (int k = 0; k < 8; k++) v += w8[q][k] * tok[ix[q][k] + e]; t[e] = v; }
            float *f = fv + (size_t)q * HD;
            if (hd) for (int o = 0; o < HD; o++) { const float *w = Wh + (size_t)o * (E + 1); float a = w[E]; for (int e = 0; e < E; e++) a += w[e] * t[e]; f[o] = a; }
            else memcpy(f, t, (size_t)E * 4);
        }
        /* triplet loss (weighted toward near gaps) and d features */
        double W = 0; int nnear = 0, wnear = 0;
        for (int i = 0; i < nt; i++) { const float *a = it->pt + 3 * tri[3 * i], *b = it->pt + 3 * tri[3 * i + 2];
            const float d = sqrtf((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])); twt[i] = d <= nearv ? (float)nearw : 1.f; W += twt[i]; }
        memset(gf, 0, (size_t)3 * nt * HD * 4); double L = 0; int win = 0;
        for (int i = 0; i < nt; i++) {
            const float *fa = fv + (size_t)(3 * i) * HD, *fs = fa + HD, *fb = fs + HD; double na = 0, ns = 0, nb = 0, as = 0, ab = 0;
            for (int o = 0; o < HD; o++) { na += fa[o] * fa[o]; ns += fs[o] * fs[o]; nb += fb[o] * fb[o]; as += fa[o] * fs[o]; ab += fa[o] * fb[o]; }
            na = sqrt(na) + 1e-12; ns = sqrt(ns) + 1e-12; nb = sqrt(nb) + 1e-12;
            const double cas = as / (na * ns), cab = ab / (na * nb), z = tau * (cab - cas), l = z > 30 ? z : log1p(exp(z)), dz = tau / (1 + exp(-z)) * twt[i] / W;
            L += l; win += cas > cab; if (twt[i] != 1.f) { nnear++; wnear += cas > cab; }
            float *ga = gf + (size_t)(3 * i) * HD, *gs = ga + HD, *gb = gs + HD;
            for (int o = 0; o < HD; o++) {   /* d cos(u, v) / d u = v / (|u||v|) - cos u / |u|^2 */
                const double dcas_a = fs[o] / (na * ns) - cas * fa[o] / (na * na), dcas_s = fa[o] / (na * ns) - cas * fs[o] / (ns * ns);
                const double dcab_a = fb[o] / (na * nb) - cab * fa[o] / (na * na), dcab_b = fa[o] / (na * nb) - cab * fb[o] / (nb * nb);
                ga[o] += (float)(dz * (dcab_a - dcas_a)); gs[o] += (float)(-dz * dcas_s); gb[o] += (float)(dz * dcab_b); }
        }
        sl += L / nt; sacc += (double)win / nt; snacc += wnear; snn += nnear; sn++; stile++;
        /* back through the head into the token features */
        memset(gW, 0, (size_t)HD * (E + 1) * 4);
        for (int q = 0; q < 3 * nt; q++) {
            const float *f = gf + (size_t)q * HD, *t = tv + (size_t)q * E; float *gt = gtv + (size_t)q * E;
            if (hd) { memset(gt, 0, (size_t)E * 4);
                for (int o = 0; o < HD; o++) { const float go = f[o]; if (go == 0.f) continue; const float *w = Wh + (size_t)o * (E + 1); float *gw = gW + (size_t)o * (E + 1);
                    for (int e = 0; e < E; e++) { gw[e] += go * t[e]; gt[e] += go * w[e]; } gw[E] += go; } }
            else memcpy(gt, f, (size_t)E * 4);
        }
        if (npr) {   /* the far-pair winding head (src/dn_far.c, rv-dinodist's train --distill-far: an MLP on the two unit head embeddings, the
                        difference mod 4 turns on the circle); per pair two entries whose codes carry the GT difference (63 codes a turn) */
            for (int k = 0; k < npr; k++) for (int side = 0; side < 2; side++) {
                const int q = 3 * nt + 2 * k + side; const float *f = fv + (size_t)q * HD; double nn2 = 0; for (int o = 0; o < HD; o++) nn2 += f[o] * f[o];
                const float inv = (float)(1 / (sqrt(nn2) + 1e-12)); float *e = pe + (size_t)(2 * k + side) * HD; for (int o = 0; o < HD; o++) e[o] = f[o] * inv;
                const int pi = prs[2 * k + side]; for (int d = 0; d < 3; d++) pxyz[3 * (2 * k + side) + d] = (int)lrintf(it->pt[3 * pi + d]);
                pcode[2 * k + side] = usepot ? it->ak[prs[2 * k + side]] : 1 << 8 | (side ? ((int)lrint(ft_dw(it->wr[prs[2 * k + 1]], it->wr[prs[2 * k]]) * 3.5) % 252 + 252) % 252 : 0);
                ppi[k] = 2 * k; ppj[k] = 2 * k + 1; }
            memset(pge, 0, (size_t)2 * npr * HD * 4); double acc[2 + 2 * POT_NB + 2 + 2 * FAR_NB] = {0};
            if (usepot) { spl += pot_loss_grad(&pot, pe, pcode, pxyz, pdmin, pdmax, ppi, ppj, npr, (float)pw, (float)pscale, (float)pdelta, pge, acc); spdk += acc[0] ? acc[2 + 2 * POT_NB] / acc[0] : 0; spe += acc[0] ? acc[3 + 2 * POT_NB] / acc[0] : 0; }
            else spl += far_loss_grad(&far, pe, pcode, pxyz, pdmin, pdmax, ppi, ppj, npr, (float)pw, pge, acc);
            spn++; sperr += acc[0] ? acc[1] / acc[0] : 0;
            for (int b = 0; b < FAR_NB; b++) { spb[2 * b] += acc[2 + 2 * b]; spb[2 * b + 1] += acc[3 + 2 * b]; }
            if (usepot) pot_adam(&pot, (float)(hlr * (step < warm ? (step + 1.0) / warm : 1.0))); else far_adam(&far, (float)(hlr * (step < warm ? (step + 1.0) / warm : 1.0)));
            for (int k = 0; k < 2 * npr; k++) {   /* through the normalisation: d f = (g - (g . e) e) / |f| */
                const int q = 3 * nt + k; const float *f = fv + (size_t)q * HD, *e = pe + (size_t)k * HD, *ge = pge + (size_t)k * HD; float *g2 = gf + (size_t)q * HD;
                double nn2 = 0, ge_e = 0; for (int o = 0; o < HD; o++) { nn2 += f[o] * f[o]; ge_e += ge[o] * e[o]; }
                const double inv = 1 / (sqrt(nn2) + 1e-12); for (int o = 0; o < HD; o++) g2[o] = (float)((ge[o] - ge_e * e[o]) * inv); }
            for (int q = 3 * nt; q < nq; q++) {   /* and through the head */
                const float *f = gf + (size_t)q * HD, *t = tv + (size_t)q * E; float *gt = gtv + (size_t)q * E; memset(gt, 0, (size_t)E * 4);
                for (int o = 0; o < HD; o++) { const float go = f[o]; if (go == 0.f) continue; const float *w = Wh + (size_t)o * (E + 1); float *gw = gW + (size_t)o * (E + 1);
                    for (int e = 0; e < E; e++) { gw[e] += go * t[e]; gt[e] += go * w[e]; } gw[E] += go; } }
        }
        if (K) { memset(dtok, 0, (size_t)N * E * 4);
            for (int q = 0; q < nq; q++) { const float *gt = gtv + (size_t)q * E; for (int k = 0; k < 8; k++) { float *d = dtok + ix[q][k]; const float w = w8[q][k]; for (int e = 0; e < E; e++) d[e] += w * gt[e]; } } }
        const double ramp = step < warm ? (step + 1.0) / warm : 1.0;
        if (hd) ft_adam(Wh, gW, mW, vW, (size_t)HD * (E + 1), (float)(hlr * ramp), step + 1);
        if (K) { nn_h2d(dtokd, dtok, (size_t)N * E * 4); nn_zero(G, np * 4);
            if (dv_ft_backward(net, dtokd)) { rc = 1; break; }
            nn_adamw(P, G, m1, v1, np, (float)(lr * ramp), 0.9f, 0.999f, 1e-8f, 0.f, step + 1); nn_sync(); }
        if (every > 0 && (step + 1) % every == 0) {
            fprintf(stderr, "dinovol-probe ft: step %d loss %.4f train acc %.3f near %.3f (%.0f)", step + 1, sl / sn, sacc / sn, snn ? snacc / snn : NAN, snn);
            if (spn) { fprintf(stderr, " | %s loss %.4f acc %.3f", usepot ? "pot" : "far", spl / spn, sperr / spn);
                if (usepot) fprintf(stderr, " |dk| %.1f |err| %.2f turns", spdk / spn, spe / spn);
                fprintf(stderr, " (thirds");
                for (int b = 0; b < FAR_NB; b++) fprintf(stderr, " %.3f", spb[2 * b] ? spb[2 * b + 1] / spb[2 * b] : NAN); fprintf(stderr, ")"); memset(spb, 0, sizeof spb); }
            fprintf(stderr, " (%ld tiles, %d triplets, %d pairs, %d in blanks, %ld draws) %.2f s/step\n", stile, nt, npr, nin, FD.tried, (pnow() - t0) / (step + 1));
            sl = sacc = snacc = snn = spl = sperr = spdk = spe = 0; sn = spn = 0; }
    }
    pthread_mutex_lock(&FD.mu); if (FD.stop == 2) rc = 1; FD.stop = 1; pthread_cond_broadcast(&FD.cv); pthread_mutex_unlock(&FD.mu); pthread_join(th, nullptr);
    if (!rc) rc = dv_ft_save(net, out, hd ? Wh : nullptr, hd) ? 1 : 0;
    fprintf(stderr, "dinovol-probe ft: %d steps, %.0f s%s -> %s\n", step, pnow() - t0, rc ? " FAILED" : "", out);
    return rc;
}

int cmd_dinovol_probe(int argc, char **argv) {
    const char *m = argc > 2 ? argv[2] : "";
    if (!strcmp(m, "stats")) return cmd_stats(argc, argv);
    if (!strcmp(m, "pfeats")) return cmd_pfeats(argc, argv);
    if (!strcmp(m, "ft")) return cmd_ft(argc, argv);
    if (!strcmp(m, "triplets")) return cmd_triplets(argc, argv);
    if (!strcmp(m, "tricmp")) return cmd_tricmp(argc, argv);
    if (!strcmp(m, "feats")) return cmd_feats(argc, argv);
    if (!strcmp(m, "fit")) return cmd_fit(argc, argv);
    if (!strcmp(m, "apply")) return cmd_apply(argc, argv);
    fprintf(stderr, "usage: ufsm dinovol-probe stats|feats|fit|apply|pfeats|ft|triplets|tricmp ...   linear ink probe of frozen dinovol features on ink-devcrops crops\n");
    return 2;
}

/* ---- ufsm ssl-probe (2026-11-26, the DINO-for-ink plan): the same weighted logistic probe on any feature file set (dinovol-probe feats,
   predict --surf-feats: our trunk's level-0 features on the crops' surface lattice), several files concatenated (one per crop run);
   apply writes each crop's map on its own canvas (the mesh's canvas, what ink-score reads), not the 256 label grid ---- */
static int ssl_read(dvf *D, const char *list) {   /* comma-separated .dvf files, every column, crop indices offset; one feature count */
    memset(D, 0, sizeof *D); char *cp = strdup(list); int rc = 0;
    char *sv = nullptr;   /* (strtok_r: dvf_read -> feat_cols tokenises too; with strtok only the first file was read, 11-26 E0-avg probe: 3 of 99 dev maps) */
    for (char *t = strtok_r(cp, ",", &sv); t && !rc; t = strtok_r(nullptr, ",", &sv)) {
        dvf E; if (dvf_read(&E, t, "tok")) { rc = -1; break; }
        if (E.H.E != E.H.F) { fprintf(stderr, "ssl-probe: %s: %d of %d columns are tokens: give one feature set per file (E = F)\n", t, E.H.E, E.H.F); dvf_free(&E); rc = -1; break; }
        if (D->H.ncrop && (E.H.F != D->H.F || E.H.stride != D->H.stride)) { fprintf(stderr, "ssl-probe: %s: %d features / stride %d, the first file %d / %d\n", t, E.H.F, E.H.stride, D->H.F, D->H.stride); dvf_free(&E); rc = -1; break; }
        const int c0 = D->H.ncrop; if (!c0) D->H = E.H, D->H.ncrop = 0; D->Fs = E.Fs;
        D->names = realloc(D->names, (size_t)(c0 + E.H.ncrop) * DVF_NAME); memcpy(D->names + c0, E.names, (size_t)E.H.ncrop * DVF_NAME);
        D->R = realloc(D->R, sizeof(dvf_row) * (D->n + E.n)); D->X = realloc(D->X, sizeof(float) * (size_t)(D->n + E.n) * E.Fs);
        for (long i = 0; i < E.n; i++) { D->R[D->n + i] = E.R[i]; D->R[D->n + i].crop += c0; }
        memcpy(D->X + (size_t)D->n * E.Fs, E.X, sizeof(float) * (size_t)E.n * E.Fs);
        D->n += E.n; D->H.ncrop = c0 + E.H.ncrop; dvf_free(&E);
    }
    free(cp);
    if (!rc && !D->n) { fprintf(stderr, "ssl-probe: no rows in %s\n", list); rc = -1; }
    return rc;
}
static int ssl_fit(int argc, char **argv) {
    const char *out = argc > 3 ? argv[3] : nullptr, *in = argc > 4 ? argv[4] : nullptr;
    const double lam = opt_atof("--l2", opt(argc, argv, "--l2", "1e-3")); const int iters = opt_atoi("--iters", opt(argc, argv, "--iters", "12"));
    const int nthreads = ufsm_threads(opt_atoi("--threads", opt(argc, argv, "--threads", "0")), 6);
    if (!out || !in || out[0] == '-' || in[0] == '-') { fprintf(stderr, "usage: ufsm ssl-probe fit OUT.probe A.dvf[,B.dvf,..] [--l2 1e-3] [--iters 12] [--threads 6]   (training crops' feature files)\n"); return 2; }
    dvf D; if (ssl_read(&D, in)) return 1;
    const int F = D.Fs; double *mu = malloc(sizeof(double) * F), *sd = malloc(sizeof(double) * F), *w = malloc(sizeof(double) * (F + 1)), *s = malloc(sizeof(double) * D.n);
    double W = 0, Y = 0; for (long i = 0; i < D.n; i++) { W += D.R[i].wgt; Y += D.R[i].wgt * D.R[i].lab; }
    fprintf(stderr, "ssl-probe fit: %ld rows over %d crops, %d features, ink share %.3f, l2 %g\n", D.n, D.H.ncrop, F, W > 0 ? Y / W : 0, lam);
    if (!(Y > 0) || !(W - Y > 0)) { fprintf(stderr, "ssl-probe fit: ALERT: the training rows hold one class only\n"); return 1; }
    if (dvp_fit(D.X, D.R, D.n, F, lam, iters, nthreads, mu, sd, w)) return 1;
    dvp_scores(D.X, D.n, F, mu, sd, w, s);
    fprintf(stderr, "ssl-probe fit: train AUC %.4f\n", dvp_wauc(s, D.R, D.n));
    FILE *f = fopen(out, "w"); if (!f) { fprintf(stderr, "ssl-probe: cannot write %s\n", out); return 1; }
    fprintf(f, "dvprobe1 tok %d\n", F); for (int k = 0; k < F; k++) fprintf(f, "%.17g %.17g %.17g\n", mu[k], sd[k], w[k]); fprintf(f, "%.17g\n", w[F]);
    const int rc = fclose(f) != 0;
    free(mu); free(sd); free(w); free(s); dvf_free(&D); return rc;
}
static int ssl_apply(int argc, char **argv) {
    const char *pf = argc > 3 ? argv[3] : nullptr, *in = argc > 4 ? argv[4] : nullptr, *cdir = opt(argc, argv, "--crops", nullptr), *out = opt(argc, argv, "--out", nullptr);
    if (!pf || !in || pf[0] == '-' || in[0] == '-' || !cdir || !out) { fprintf(stderr, "usage: ufsm ssl-probe apply PROBE A.dvf[,B.dvf,..] --crops DIR --out MAPDIR   (MAPDIR/<crop>.tif on the crop's canvas)\n"); return 2; }
    FILE *f = fopen(pf, "r"); char spec[128]; int F = 0;
    if (!f || fscanf(f, "dvprobe1 %127s %d", spec, &F) != 2 || F <= 0) { fprintf(stderr, "ssl-probe: bad probe %s\n", pf); if (f) fclose(f); return 1; }
    double *mu = malloc(sizeof(double) * F), *sd = malloc(sizeof(double) * F), *w = malloc(sizeof(double) * (F + 1));
    for (int k = 0; k < F; k++) if (fscanf(f, "%lf %lf %lf", &mu[k], &sd[k], &w[k]) != 3) { fclose(f); return 1; }
    if (fscanf(f, "%lf", &w[F]) != 1) { fclose(f); return 1; } fclose(f);
    dvf D; if (ssl_read(&D, in)) return 1;
    if (D.Fs != F) { fprintf(stderr, "ssl-probe: %s has %d features, the probe %d\n", in, D.Fs, F); return 1; }
    double *s = malloc(sizeof(double) * D.n); dvp_scores(D.X, D.n, F, mu, sd, w, s);
    mkdir(out, 0755);
    const int st = D.H.stride; int rc = 0, nmap = 0;
    long *first = malloc(sizeof(long) * (D.H.ncrop + 1)); for (int c = 0; c <= D.H.ncrop; c++) first[c] = D.n;
    for (long i = D.n - 1; i >= 0; i--) first[D.R[i].crop] = i;
    for (int c = 0; c < D.H.ncrop && !rc; c++) {
        char d[1400]; snprintf(d, sizeof d, "%s/%s", cdir, D.names[c]); pcrop C; if (pcrop_load(&C, d)) { rc = 1; break; }
        const int G = C.N / st, cw = (int)ceil(C.w / C.scale), chh = (int)ceil(C.h / C.scale); const double Fl = 0.5 * ((double)cw / C.N + (double)chh / C.N);
        double *L = malloc(sizeof(double) * G * G); uint8_t *has = calloc((size_t)G * G, 1), *map = calloc((size_t)cw * chh, 1); int any = 0;
        for (long i = first[c]; i < D.n && D.R[i].crop == c; i++) { const int a = D.R[i].r, b = D.R[i].c; if (a < G && b < G) { L[a * G + b] = s[i]; has[a * G + b] = 1; any = 1; } }
        if (any) {
            for (int k = 0; k < G * G; k++) if (!has[k]) {   /* (cells without a row: the nearest row's logit, for the bilinear blend) */
                const int a = k / G, b = k % G; int bd = 1 << 30; for (int q = 0; q < G * G; q++) if (has[q]) { const int dd = (q / G - a) * (q / G - a) + (q % G - b) * (q % G - b); if (dd < bd) { bd = dd; L[k] = L[q]; } } }
            for (int y = 0; y < chh; y++) for (int x = 0; x < cw; x++) {
                const double ly = (y + 0.5) / Fl - 0.5, lx = (x + 0.5) / Fl - 0.5;   /* the canvas px's label-grid point, then the lattice cell coordinate */
                double u = (ly - (st - 1) * 0.5) / st, v = (lx - (st - 1) * 0.5) / st; if (u < 0) u = 0; if (v < 0) v = 0; if (u > G - 1) u = G - 1; if (v > G - 1) v = G - 1;
                int a = (int)u, b = (int)v; if (a > G - 2) a = G - 2; if (b > G - 2) b = G - 2; const double fu = u - a, fv = v - b;
                const double t = (1 - fu) * ((1 - fv) * L[a * G + b] + fv * L[a * G + b + 1]) + fu * ((1 - fv) * L[(a + 1) * G + b] + fv * L[(a + 1) * G + b + 1]);
                map[(size_t)y * cw + x] = (uint8_t)(1 + lrint(254 / (1 + exp(-t))));
            }
            char p[1400]; snprintf(p, sizeof p, "%s/%s.tif", out, D.names[c]); if (tiffw_write(p, cw, chh, 1, map, 1)) { fprintf(stderr, "ssl-probe: cannot write %s\n", p); rc = 1; } else nmap++;
        } else fprintf(stderr, "ssl-probe apply: ALERT: %s has no feature rows: no map\n", D.names[c]);
        free(L); free(has); free(map); pcrop_free(&C);
    }
    fprintf(stderr, "ssl-probe apply: %ld rows, %d maps, pooled lattice AUC %.4f -> %s\n", D.n, nmap, dvp_wauc(s, D.R, D.n), out);
    free(first); free(s); free(mu); free(sd); free(w); dvf_free(&D); return rc;
}
int cmd_ssl_probe(int argc, char **argv) {
    const char *m = argc > 2 ? argv[2] : "";
    if (!strcmp(m, "fit")) return ssl_fit(argc, argv);
    if (!strcmp(m, "apply")) return ssl_apply(argc, argv);
    fprintf(stderr, "usage: ufsm ssl-probe fit|apply ...   linear ink probe on feature files (predict --surf-feats, dinovol-probe feats)\n"
                    "  ufsm ssl-probe fit OUT.probe A.dvf[,B.dvf,..] [--l2 1e-3] [--iters 12] [--threads 6]\n"
                    "  ufsm ssl-probe apply PROBE A.dvf[,..] --crops DIR --out MAPDIR\n");
    return 2;
}
