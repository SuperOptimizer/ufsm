/* ufsm strip-fibdir <strip-dir> <out.f32> --ct ROOT KEY [--sub 4] [--sigma 8] [--depth 2] [--coh 0.25] [--maxdeg 30] [--tile 64] [--threads 6]
   The horizontal fibre direction on a strip's vertex grid from the CT texture (research ledger #11, 2026-11-29: the input of strip-flatten
   --fib). The strip grid (strip.sfc: columns along the wraps, rows ~ z, step voxels apart) is resampled as an image in its own parameter
   space, --sub pixels per grid cell (bilinear in the grid's xyz, the CT trilinear at the strip's voxel size: KEY must be the CT level of
   the strip's voxel_size_um), each pixel the mean over 2 --depth + 1 samples one voxel apart along the grid normal. Per tile of --tile^2
   vertices (+ a margin of 3 sigma), the structure tensor (central differences, Gaussian window sigma px) gives the texture orientation:
   the eigenvector of the smaller eigenvalue (the direction the grey level changes least: along the fibres), its coherence
   (l1 - l2) / (l1 + l2). A vertex gets a fibre when the coherence is >= --coh and the orientation is within --maxdeg of the column
   direction (the horizontal family; a near-vertical texture is the other family or noise: none); its 3D direction is
   cos a T_c + sin a T_r with T_c / T_r the grid's column / row tangents (central differences). Output: float32 x, y, z per grid vertex,
   row-major h x w (the strip's grid), NaN where none; the summary line gives the covered share, the coherence and the angle quantiles.
   CPU, tiles on --threads threads. */
#include "optcheck.h"
#include "store.h"
#include "sysinfo.h"
#include "zarr3.h"
#include "surfcomp.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *sfo(int argc, char **argv, const char *k, const char *d) { for (int i = 4; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(k))) return argv[i + 1]; return d; }
static int sfo_idx(int argc, char **argv, const char *k) { for (int i = 4; i < argc; i++) if (!strcmp(argv[i], opt_n(k))) return i; return -1; }
static double mnum(const char *m, const char *key, double def) { const char *q = m ? strstr(m, key) : nullptr; if (!q) return def; q += strlen(key); while (*q == ' ' || *q == ':' || *q == '[' || *q == '"') q++; return atof(q); }

typedef struct {
    int w, h, sub, tile, depth, ntx, nty; double sigma, coh, maxdeg; const float *X, *Y, *Z; float *out; z3 *ct; int64_t shape[3];
    _Atomic int next, fail; _Atomic long nfib, nval; double *hist_ang, *hist_coh;   /* (per worker in its own slots) */
    pthread_mutex_t mu; double ang_sum[91], coh_sum[101];
} sf_job;

static inline int gok(const sf_job *J, int r, int c) { if (r < 0 || c < 0 || r >= J->h || c >= J->w) return 0; const size_t i = (size_t)r * J->w + c; return J->Z[i] >= 0 && isfinite(J->X[i]); }
/* the CT trilinear at (x, y, z) from the box vol (origin o, size n); NAN outside */
static inline float tri(const uint8_t *vol, const int64_t o[3], const int64_t n[3], double x, double y, double z) {
    const double fz = z - o[0], fy = y - o[1], fx = x - o[2]; const int64_t iz = (int64_t)floor(fz), iy = (int64_t)floor(fy), ix = (int64_t)floor(fx);
    if (iz < 0 || iy < 0 || ix < 0 || iz + 1 >= n[0] || iy + 1 >= n[1] || ix + 1 >= n[2]) return NAN;
    const double dz = fz - iz, dy = fy - iy, dx = fx - ix; const size_t sy = (size_t)n[2], sz = (size_t)n[1] * n[2], b = (size_t)iz * sz + (size_t)iy * sy + (size_t)ix;
    const double c00 = vol[b] * (1 - dx) + vol[b + 1] * dx, c01 = vol[b + sy] * (1 - dx) + vol[b + sy + 1] * dx, c10 = vol[b + sz] * (1 - dx) + vol[b + sz + 1] * dx, c11 = vol[b + sz + sy] * (1 - dx) + vol[b + sz + sy + 1] * dx;
    return (float)((c00 * (1 - dy) + c01 * dy) * (1 - dz) + (c10 * (1 - dy) + c11 * dy) * dz);
}
/* separable Gaussian blur of a (n x m) in place, sigma px (borders clamped) */
static void gblur(float *a, int n, int m, double s) {
    const int R = (int)ceil(3 * s); float *k = malloc((size_t)(2 * R + 1) * 4), *t = malloc((size_t)(n > m ? n : m) * 4); double ks = 0;
    for (int i = -R; i <= R; i++) ks += k[i + R] = (float)exp(-0.5 * i * i / (s * s));
    for (int i = 0; i <= 2 * R; i++) k[i] /= (float)ks;
    for (int r = 0; r < n; r++) { float *row = a + (size_t)r * m; for (int c = 0; c < m; c++) { double v = 0; for (int i = -R; i <= R; i++) { int q = c + i; q = q < 0 ? 0 : q >= m ? m - 1 : q; v += k[i + R] * row[q]; } t[c] = (float)v; } memcpy(row, t, (size_t)m * 4); }
    for (int c = 0; c < m; c++) { for (int r = 0; r < n; r++) { double v = 0; for (int i = -R; i <= R; i++) { int q = r + i; q = q < 0 ? 0 : q >= n ? n - 1 : q; v += k[i + R] * a[(size_t)q * m + c]; } t[r] = (float)v; } for (int r = 0; r < n; r++) a[(size_t)r * m + c] = t[r]; }
    free(k); free(t);
}
static void *sf_worker(void *arg) {
    sf_job *J = arg; const int K = J->sub, T = J->tile, M = (int)ceil(3 * J->sigma / K) + 2;   /* margin in vertices */
    double ang[91] = {0}, coh[101] = {0};
    for (int t; (t = atomic_fetch_add(&J->next, 1)) < J->ntx * J->nty && !atomic_load(&J->fail);) {
        const int r0 = (t / J->ntx) * T, c0 = (t % J->ntx) * T, r1 = r0 + T < J->h ? r0 + T : J->h, c1 = c0 + T < J->w ? c0 + T : J->w;
        const int R0 = r0 - M < 0 ? 0 : r0 - M, C0 = c0 - M < 0 ? 0 : c0 - M, R1 = r1 + M > J->h ? J->h : r1 + M, C1 = c1 + M > J->w ? J->w : c1 + M;
        double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY}; long nv = 0, nin = 0;
        for (int r = R0; r < R1; r++) for (int c = C0; c < C1; c++) if (gok(J, r, c)) {
            const size_t i = (size_t)r * J->w + c; const double p[3] = {J->Z[i], J->Y[i], J->X[i]}; nv++;
            if (r >= r0 && r < r1 && c >= c0 && c < c1) nin++;
            for (int d = 0; d < 3; d++) { if (p[d] < lo[d]) lo[d] = p[d]; if (p[d] > hi[d]) hi[d] = p[d]; }
        }
        if (!nin) continue;
        int64_t o[3], n[3];
        for (int d = 0; d < 3; d++) { o[d] = (int64_t)floor(lo[d]) - J->depth - 2; int64_t e = (int64_t)ceil(hi[d]) + J->depth + 3; if (o[d] < 0) o[d] = 0; if (e > J->shape[d]) e = J->shape[d]; n[d] = e - o[d]; }
        if (n[0] <= 1 || n[1] <= 1 || n[2] <= 1) continue;
        uint8_t *vol = malloc((size_t)(n[0] * n[1] * n[2])); if (!vol || z3_read(J->ct, o, n, vol, 1)) { free(vol); atomic_store(&J->fail, 1); break; }
        const int ph = (R1 - R0 - 1) * K + 1, pw = (C1 - C0 - 1) * K + 1;
        float *I = malloc((size_t)ph * pw * 4); uint8_t *ok = calloc((size_t)ph * pw, 1); float *gxx = malloc((size_t)ph * pw * 4), *gxy = malloc((size_t)ph * pw * 4), *gyy = malloc((size_t)ph * pw * 4);
        double mean = 0; long nm = 0;
        for (int pr = 0; pr < ph; pr++) for (int pc = 0; pc < pw; pc++) {   /* the image: bilinear xyz in the cell, mean CT along the normal */
            const int r = R0 + pr / K, c = C0 + pc / K, rr = r + 1 < R1 ? r + 1 : r, cc = c + 1 < C1 ? c + 1 : c; const double fr = (double)(pr % K) / K, fc = (double)(pc % K) / K;
            if (!gok(J, r, c) || !gok(J, rr, c) || !gok(J, r, cc) || !gok(J, rr, cc)) continue;
            const size_t a = (size_t)r * J->w + c, b = (size_t)r * J->w + cc, d = (size_t)rr * J->w + c, e = (size_t)rr * J->w + cc;
            double p[3], tc[3], tr[3]; const float *A3[3] = {J->X, J->Y, J->Z};
            for (int q = 0; q < 3; q++) { const float *V = A3[q]; p[q] = (V[a] * (1 - fc) + V[b] * fc) * (1 - fr) + (V[d] * (1 - fc) + V[e] * fc) * fr; tc[q] = V[b] - V[a] + V[e] - V[d]; tr[q] = V[d] - V[a] + V[e] - V[b]; }
            double nn[3] = {tc[1] * tr[2] - tc[2] * tr[1], tc[2] * tr[0] - tc[0] * tr[2], tc[0] * tr[1] - tc[1] * tr[0]}; const double nl = sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
            if (!(nl > 0)) continue;
            for (int q = 0; q < 3; q++) nn[q] /= nl;
            double s = 0; int ns = 0;
            for (int k = -J->depth; k <= J->depth; k++) { const float v = tri(vol, o, n, p[0] + k * nn[0], p[1] + k * nn[1], p[2] + k * nn[2]); if (isfinite(v)) { s += v; ns++; } }
            if (!ns) continue;
            const size_t q = (size_t)pr * pw + pc; I[q] = (float)(s / ns); ok[q] = 1; mean += I[q]; nm++;
        }
        free(vol);
        if (nm < 16) { free(I); free(ok); free(gxx); free(gxy); free(gyy); continue; }
        mean /= nm;
        for (size_t q = 0; q < (size_t)ph * pw; q++) if (!ok[q]) I[q] = (float)mean;   /* (holes at the mean: no false edges of their own beyond the rim) */
        for (int pr = 0; pr < ph; pr++) for (int pc = 0; pc < pw; pc++) {
            const size_t q = (size_t)pr * pw + pc; const int pl = pc > 0 ? pc - 1 : pc, pR = pc + 1 < pw ? pc + 1 : pc, pu = pr > 0 ? pr - 1 : pr, pd = pr + 1 < ph ? pr + 1 : pr;
            const float gx = (I[(size_t)pr * pw + pR] - I[(size_t)pr * pw + pl]) / (float)(pR - pl > 0 ? pR - pl : 1), gy = (I[(size_t)pd * pw + pc] - I[(size_t)pu * pw + pc]) / (float)(pd - pu > 0 ? pd - pu : 1);
            gxx[q] = gx * gx; gxy[q] = gx * gy; gyy[q] = gy * gy;
        }
        gblur(gxx, ph, pw, J->sigma); gblur(gxy, ph, pw, J->sigma); gblur(gyy, ph, pw, J->sigma);
        for (int r = r0; r < r1; r++) for (int c = c0; c < c1; c++) {
            if (!gok(J, r, c)) continue;
            atomic_fetch_add(&J->nval, 1);
            const size_t q = (size_t)(r - R0) * K * pw + (size_t)(c - C0) * K; if (!ok[q]) continue;
            const double a = gxx[q], b = gxy[q], d = gyy[q], tr2 = a + d, df = sqrt((a - d) * (a - d) + 4 * b * b);
            if (!(tr2 > 0)) continue;
            const double l1 = 0.5 * (tr2 + df), l2 = 0.5 * (tr2 - df), ch = (l1 - l2) / (l1 + l2);
            /* the eigenvector of l2 (along the fibres): orthogonal to the gradient's main direction (angle 0.5 atan2(2b, a - d)) */
            const double th = 0.5 * atan2(2 * b, a - d) + M_PI / 2; double ca = cos(th), sa = sin(th);   /* (x = columns, y = rows) */
            double deg = fabs(atan2(sa, ca)) * 180 / M_PI; if (deg > 90) deg = 180 - deg;
            coh[(int)fmin(100, floor(ch * 100))]++;
            if (ch < J->coh || deg > J->maxdeg) continue;
            ang[(int)fmin(90, floor(deg))]++;
            if (ca < 0) { ca = -ca; sa = -sa; }
            const int cl = gok(J, r, c - 1) ? c - 1 : c, cr = gok(J, r, c + 1) ? c + 1 : c, ru = gok(J, r - 1, c) ? r - 1 : r, rd = gok(J, r + 1, c) ? r + 1 : r;
            if (cl == cr || ru == rd) continue;
            const size_t il = (size_t)r * J->w + cl, ir = (size_t)r * J->w + cr, iu = (size_t)ru * J->w + c, id = (size_t)rd * J->w + c; const float *A3[3] = {J->X, J->Y, J->Z};
            float *o3 = J->out + 3 * ((size_t)r * J->w + c);
            for (int k = 0; k < 3; k++) o3[k] = (float)(ca * (A3[k][ir] - A3[k][il]) / (cr - cl) + sa * (A3[k][id] - A3[k][iu]) / (rd - ru));
            atomic_fetch_add(&J->nfib, 1);
        }
        free(I); free(ok); free(gxx); free(gxy); free(gyy);
    }
    pthread_mutex_lock(&J->mu); for (int k = 0; k <= 90; k++) J->ang_sum[k] += ang[k]; for (int k = 0; k <= 100; k++) J->coh_sum[k] += coh[k]; pthread_mutex_unlock(&J->mu);
    return nullptr;
}
static double hq(const double *h, int n, double q) { double t = 0; for (int i = 0; i < n; i++) t += h[i]; double c = 0; for (int i = 0; i < n; i++) { c += h[i]; if (c >= q * t) return i + 0.5; } return n; }

int cmd_strip_fibdir(int argc, char **argv) {
    const int ci = sfo_idx(argc, argv, "--ct");
    if (argc < 4 || ci < 0 || ci + 2 >= argc) { fprintf(stderr, "usage: ufsm strip-fibdir <strip-dir> <out.f32> --ct ROOT KEY [--sub 4] [--sigma 8] [--depth 2] [--coh 0.25] [--maxdeg 30] [--tile 64] [--threads 6]\n"); return 2; }
    sf_job J; memset(&J, 0, sizeof J); pthread_mutex_init(&J.mu, nullptr);
    J.sub = opt_atoi("--sub", sfo(argc, argv, "--sub", "4")); J.sigma = opt_atof("--sigma", sfo(argc, argv, "--sigma", "8")); J.depth = opt_atoi("--depth", sfo(argc, argv, "--depth", "2"));
    J.coh = opt_atof("--coh", sfo(argc, argv, "--coh", "0.25")); J.maxdeg = opt_atof("--maxdeg", sfo(argc, argv, "--maxdeg", "30")); J.tile = opt_atoi("--tile", sfo(argc, argv, "--tile", "64"));
    const int nth = ufsm_threads(opt_atoi("--threads", sfo(argc, argv, "--threads", "6")), 6);
    if (J.sub < 1 || !(J.sigma > 0) || J.depth < 0 || J.tile < 8) { fprintf(stderr, "strip-fibdir: --sub >= 1, --sigma > 0, --depth >= 0, --tile >= 8\n"); return 2; }
    char path[1400]; snprintf(path, sizeof path, "%s/strip.sfc", argv[2]);
    sfc_reader *rd; if (sfc_open_file(path, &rd)) { fprintf(stderr, "strip-fibdir: cannot open %s\n", path); return 1; }
    int cx = sfc_find_channel(rd, "x"); if (cx < 0) cx = 0;
    const sfc_channel *ch = sfc_channel_info(rd, (uint32_t)cx); J.w = (int)ch->width; J.h = (int)ch->height;
    const uint64_t ml = sfc_metadata_size(rd); char *meta = calloc(ml + 1, 1); if (ml) sfc_read_metadata(rd, meta, ml);
    const double um = mnum(meta, "\"voxel_size_um\"", 0); free(meta);
    store *s = store_open(argv[ci + 1]); J.ct = s ? z3_open(s, argv[ci + 2], nullptr) : nullptr;
    if (!J.ct) { fprintf(stderr, "strip-fibdir: cannot open the CT %s %s: %s\n", argv[ci + 1], argv[ci + 2], z3_error()); return 1; }
    memcpy(J.shape, z3_meta_of(J.ct)->shape, sizeof J.shape);
    const size_t n = (size_t)J.w * J.h; float *X = malloc(n * 4), *Y = malloc(n * 4), *Z = malloc(n * 4); J.out = malloc(n * 12);
    if (!X || !Y || !Z || !J.out) { fprintf(stderr, "strip-fibdir: no memory\n"); return 1; }
    sfc_cache *ca; if (sfc_cache_create(rd, (size_t)256 << 20, &ca)) return 1;
    float *xyz = malloc((size_t)J.w * 64 * 12); uint8_t *v = malloc((size_t)J.w * 64);
    for (int r0 = 0; r0 < J.h; r0 += 64) {
        const int nr = J.h - r0 < 64 ? J.h - r0 : 64;
        if (sfc_cache_read_xyz_region(ca, (uint32_t)cx, 0, (uint64_t)r0, (uint32_t)J.w, (uint32_t)nr, xyz, 12, (size_t)J.w * 12, v)) { fprintf(stderr, "strip-fibdir: read failed\n"); return 1; }
        for (size_t q = 0; q < (size_t)nr * J.w; q++) { const size_t i = (size_t)r0 * J.w + q; if (v[q] && xyz[3 * q + 2] >= 0) { X[i] = xyz[3 * q]; Y[i] = xyz[3 * q + 1]; Z[i] = xyz[3 * q + 2]; } else X[i] = Y[i] = Z[i] = -1.f; }
        sfc_cache_clear(ca);
    }
    free(xyz); free(v); sfc_cache_destroy(ca); sfc_close(rd);
    for (size_t i = 0; i < 3 * n; i++) J.out[i] = NAN;
    J.X = X; J.Y = Y; J.Z = Z; J.ntx = (J.w + J.tile - 1) / J.tile; J.nty = (J.h + J.tile - 1) / J.tile;
    fprintf(stderr, "strip-fibdir: grid %d x %d (%.3f um voxels, CT %s %s %lld x %lld x %lld), %d tiles on %d threads\n", J.w, J.h, um, argv[ci + 1], argv[ci + 2],
            (long long)J.shape[0], (long long)J.shape[1], (long long)J.shape[2], J.ntx * J.nty, nth);
    pthread_t th[64]; const int m = nth > 64 ? 64 : nth;
    for (int t = 0; t < m; t++) pthread_create(&th[t], nullptr, sf_worker, &J);
    for (int t = 0; t < m; t++) pthread_join(th[t], nullptr);
    if (J.fail) { fprintf(stderr, "strip-fibdir: CT read failed: %s\n", z3_error()); return 1; }
    FILE *f = fopen(argv[3], "wb"); if (!f || fwrite(J.out, 12, n, f) != n || fclose(f)) { fprintf(stderr, "strip-fibdir: cannot write %s\n", argv[3]); return 1; }
    printf("strip-fibdir: %d x %d grid, fibres on %.4f of the %ld valid vertices (coherence >= %.2f, within %.0f deg of the columns); coherence p50 %.2f p90 %.2f; "
           "kept angle p50 %.1f p90 %.1f deg -> %s\n", J.w, J.h, J.nval ? (double)J.nfib / J.nval : 0, (long)J.nval, J.coh, J.maxdeg, hq(J.coh_sum, 101, 0.5) / 100, hq(J.coh_sum, 101, 0.9) / 100,
           hq(J.ang_sum, 91, 0.5), hq(J.ang_sum, 91, 0.9), argv[3]);
    free(X); free(Y); free(Z); free(J.out);
    return 0;
}
