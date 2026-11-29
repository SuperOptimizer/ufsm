/* A whole scroll as ONE continuous surface (ufsm strip), flattened as one long sheet (ufsm strip-flatten), rendered as stripes and an
   overview (ufsm strip-mosaic).

   Why concatenating the wraps is the spiral: the fitter's winding coordinate is W = U - dir theta / 2 pi with U smooth and single valued
   (src/fit.h) and theta = atan2 in (-pi, pi]. Wrap k (ufsm wraps) is {W = k} on rays theta in [-pi, pi]: at theta -> -pi it has
   U = k - dir / 2, at theta -> +pi U = k + dir / 2. U is continuous across the cut, so wrap k's theta = -pi edge IS wrap k - dir's
   theta = +pi edge: the integer level sets are consecutive revolutions of one sheet, joined at the cut. Walking them in that order (for
   dir = +1 from the outermost wrap inwards) is walking the sheet continuously; the strip's column is the unrolled angle Theta (per wrap
   uniform in theta at that wrap's arc step, so the column pitch is about the arc step everywhere) and its row is z. ufsm wraps' column 0
   is theta = th0 + (cols - 1) dth >= pi: its ray, beyond the cut, meets the same wrap's other end one turn further in, so it is dropped
   (measured: strip prints its jump in units of the column pitch). The junction order (which wrap's -pi edge meets which wrap's +pi
   edge) is not taken from the model: both pairings are measured and the one whose edges coincide wins, which also reports the seam gaps.

   ufsm strip <wraps-dir> <out-dir> [--first K] [--last K] [--every E] [--err 0.25] [--threads 8]
     -> <out-dir>/strip.sfc (one surface-compressor file: x y z, rows z, columns Theta, joint XYZ within --err voxels, region-readable
        64 x 64 blocks: readers stream column ranges) + strip.tsv (segments: wrap, first strip column, columns, seam gap) + strip.json.
   ufsm strip-flatten <strip-dir> [--out DIR] [--decim D] [--stride S] [--iters 30] [--cg 200] [--threads 16] [--ostep S]
                      [--stripe-px 60000] [--px-scale 1] [--flip-rows 1] [--max-edge 3] [--nomesh-max 0.001]
     Hierarchical flattening of the whole strip (global SLIM on ~1e9 vertices is infeasible and would not stay a straight band):
     1. the global frame: T(c, r) = (U(c), r step), U(c) the cumulative median (over rows) 3D distance between consecutive columns: an
        arc-length parametrisation shared by every row, so the strip stays one straight band of the scroll's height;
     2. chunks of 2 S columns centred every S columns (full height): each SLIM-flattened (src/flatten.h, every connected component,
        multilevel, flip-free) and every component rigidly aligned (rotation + translation, no scale) onto T;
     3. partition of unity: each lattice vertex's uv = sum over chunks of w(c) x that chunk's uv (cos^2 windows of half-width S, summing to 1,
        zero slope at chunk centres and edges; --blend hat: the linear hats before 2026-11-14, whose slope jumps there):
        neighbouring chunks agree on their overlap, the residual bend of the true development is spread smoothly instead of torn. Holes
        and disconnected pieces cannot tear the layout: every piece is placed by T.
     4. distortion of T and of the result on the lattice mesh (area-weighted aniso p50 / p95, flips) overall and per stride segment;
     5. the uv map resampled on an isometric grid of pitch --ostep, written as stripes <out>/stripes/wsNNN (tifxyz + gu.tif / gv.tif =
        the strip's source column / row, as ufsm flatten) of at most --stripe-px pixels at render --scale px-scale: ufsm render
        <out>/stripes renders them (each < the JPEG limit).
   ufsm strip-mosaic <flat-dir> <render-dir> <out-dir> [--ct-level 80] [--overview-px 16000] [--rows 10] [--tile-cm 1] [--quality 88]
     stripes (CT over ink, global contrast stretch) as JPEGs, the whole unrolled scroll as a folded overview JPEG and one long strip
     JPEG, and the on-papyrus share along the strip (CT >= ct-level within 3 x 3 px around the surface point) per 1 cm column and per
     wrap (strip_papyrus.tsv, papyrus_wraps.tsv): where the surface leaves the papyrus is reported, never cut.
     Look flags (default off, 2026-11-14): --ct-stretch-papyrus 1: the CT window from pixels >= --ct-level only (air no longer sets its low end);
     --ink-fixed 1: ink grey = probability (no percentile stretch: one p -> grey map across runs and models). */
#include "flatten.h"
#include "defaulted.h"
#include "optcheck.h"
#include "sysinfo.h"
#include "imgops.h"
#include "tiff.h"
#include "jpegpar.h"
#include "tiffw.h"
#include "surfcomp.h"
#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double snow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static const char *sopt(int argc, char **argv, const char *name, const char *def) { for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(name))) return argv[i + 1]; return def; }
static double meta_num(const char *m, const char *key, double def) { const char *q = m ? strstr(m, key) : nullptr; if (!q) return def; q += strlen(key); while (*q == ' ' || *q == ':' || *q == '[' || *q == '"') q++; return atof(q); }
static int cmp_f32(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y; }
static float median_f32(float *v, int n) { if (n <= 0) return NAN; qsort(v, (size_t)n, 4, cmp_f32); return v[n / 2]; }
/* the same value as median_f32 (the n / 2-th order statistic) by quickselect, v reordered; values must not be NaN */
static float select_f32(float *v, int n) {
    if (n <= 0) return NAN;
    int lo = 0, hi = n - 1; const int k = n / 2;
    while (lo < hi) {
        const float a = v[lo], b = v[(lo + hi) / 2], c = v[hi], piv = a < b ? (b < c ? b : a < c ? c : a) : (a < c ? a : b < c ? c : b);
        int i = lo, j = hi;
        while (i <= j) { while (v[i] < piv) i++; while (v[j] > piv) j--; if (i <= j) { const float t = v[i]; v[i] = v[j]; v[j] = t; i++; j--; } }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return v[k];
}

/* ---- a static parallel for ---- */
typedef void (*sp_fn)(void *ctx, long lo, long hi);
typedef struct { sp_fn f; void *ctx; long n; int nt, t; } sp_arg;
static void *sp_run(void *a) { sp_arg *p = a; p->f(p->ctx, p->n * p->t / p->nt, p->n * (p->t + 1) / p->nt); return nullptr; }
static void spfor(long n, int nt, sp_fn f, void *ctx) {
    if (nt > 64) nt = 64;
    if (nt > n) nt = (int)n;
    if (nt <= 1) { if (n > 0) f(ctx, 0, n); return; }
    pthread_t th[64]; sp_arg a[64];
    for (int t = 0; t < nt; t++) { a[t] = (sp_arg){f, ctx, n, nt, t}; if (t) pthread_create(&th[t], nullptr, sp_run, &a[t]); }
    sp_run(&a[0]);
    for (int t = 1; t < nt; t++) pthread_join(th[t], nullptr);
}

/* ======================= ufsm strip ======================= */
/* a wrap: X / Y / Z h x m row-major (m = w when fully loaded; streamed: m stored columns, cm[c] = the stored index of column c or -1:
   the columns the junction / seam / pitch measures read). Streamed: rd = the open .sfc, w0 / h0 its grid (before --every) */
typedef struct { int id, w, h, m, *cm; float *X, *Y, *Z; double step, um; char name[256]; sfc_reader *rd; int cx, w0, h0; } st_wrap;
static inline int vok(const st_wrap *s, size_t i) { return s->Z[i] >= 0 && isfinite(s->X[i]) && isfinite(s->Y[i]) && isfinite(s->Z[i]); }
static inline size_t st_ix(const st_wrap *s, int r, int c) { return (size_t)r * s->m + (s->cm ? s->cm[c] : c); }
typedef struct { const char *dir; char (*names)[256]; st_wrap *W; int n, every; _Atomic int next, fail; } st_load_job;
static void *st_load_worker(void *arg) {
    st_load_job *J = arg;
    for (int k; (k = atomic_fetch_add(&J->next, 1)) < J->n;) {
        st_wrap *s = &J->W[k]; char p[1400]; snprintf(s->name, sizeof s->name, "%s", J->names[k]);
        snprintf(p, sizeof p, "%s/%s/meta.json", J->dir, s->name); char *m = tfx_meta_read(p);
        const double sc = meta_num(m, "\"scale\"", 1); s->um = meta_num(m, "\"voxel_size_um\"", 0); s->id = (int)meta_num(m, "\"winding\"", atoi(s->name + 1)); free(m);
        s->step = sc > 0 ? 1 / sc : 1;
        static const char *ax[3] = {"x", "y", "z"}; float *A[3] = {0}; int w = 0, h = 0, ok = 1;
        for (int a = 0; a < 3 && ok; a++) { int w2, h2; snprintf(p, sizeof p, "%s/%s/%s.tif", J->dir, s->name, ax[a]); A[a] = img_read_f32(p, &w2, &h2); ok = A[a] && (!a || (w2 == w && h2 == h)); w = w2; h = h2; }
        if (!ok) { fprintf(stderr, "strip: cannot read %s/%s\n", J->dir, s->name); for (int a = 0; a < 3; a++) free(A[a]); atomic_store(&J->fail, 1); continue; }
        const int E = J->every;
        if (E > 1) {   /* every E-th vertex in both directions (a step-4 set as step 8) */
            const int ow = (w - 1) / E + 1, oh = (h - 1) / E + 1;
            for (int a = 0; a < 3; a++) { float *o = malloc((size_t)ow * oh * 4); for (int r = 0; r < oh; r++) for (int c = 0; c < ow; c++) o[(size_t)r * ow + c] = A[a][(size_t)r * E * w + (size_t)c * E]; free(A[a]); A[a] = o; }
            w = ow; h = oh; s->step *= E;
        }
        s->X = A[0]; s->Y = A[1]; s->Z = A[2]; s->w = w; s->h = h; s->m = w;
    }
    return nullptr;
}
/* ---- streamed strip (default for .sfc wraps; UFSM_STRIP_FULL=1: every wrap decoded whole into memory, as before): the wraps stay open
   and are decoded twice by 64-row bands, never whole: (1) per wrap, the columns the junction / seam / pitch measures read (first 10,
   last 10, 17 from the middle) and the valid count + bbox of columns [1, w - 1) and of column w - 1; (2) while strip.sfc is encoded,
   each 64-row band of the strip (every wrap's columns of that band) is decoded into one of K band slots by the encoder workers that
   need it. Same values as the whole decode (the .sfc tiles decode independently), same bytes; memory ~K bands (strip columns x 64 x 13
   bytes) instead of every wrap's whole grid (P4-size strips 23-53 GB). */
typedef struct { size_t n; double lo[3], hi[3]; } st_bbox_part;
static void bb_init(st_bbox_part *P) { P->n = 0; for (int a = 0; a < 3; a++) { P->lo[a] = INFINITY; P->hi[a] = -INFINITY; } }
static void bb_add(st_bbox_part *P, const float v[3]) { P->n++; for (int a = 0; a < 3; a++) { if (v[a] < P->lo[a]) P->lo[a] = v[a]; if (v[a] > P->hi[a]) P->hi[a] = v[a]; } }
static void bb_merge(st_bbox_part *P, const st_bbox_part *Q) { P->n += Q->n; for (int a = 0; a < 3; a++) { if (Q->lo[a] < P->lo[a]) P->lo[a] = Q->lo[a]; if (Q->hi[a] > P->hi[a]) P->hi[a] = Q->hi[a]; } }
/* rows [r0, r0 + nr) (strip rows) x wrap columns [c0, c1) (strip-wrap columns, before x every) of s into xyz (nr x (c1 - c0) x 3, invalid
   -1 like the whole decode's tfx_axis) */
static int st_band_read(const st_wrap *s, int every, int r0, int nr, int c0, int c1, float *xyz) {
    const int nc = c1 - c0, E = every, wx0 = c0 * E, wy0 = r0 * E;
    const int wnx = (c1 - 1) * E + 1 - wx0, wny = (r0 + nr - 1) * E + 1 - wy0;
    float *t = E > 1 ? malloc((size_t)wnx * wny * 12) : xyz; uint8_t *v = malloc((size_t)wnx * wny);
    sfc_cache *ca = nullptr; int rc = !t || !v || sfc_cache_create(s->rd, (size_t)64 << 20, &ca);
    if (!rc) rc = sfc_cache_read_xyz_region(ca, (uint32_t)s->cx, (uint64_t)wx0, (uint64_t)wy0, (uint32_t)wnx, (uint32_t)wny, t, 12, (size_t)wnx * 12, v) != 0;
    if (ca) sfc_cache_destroy(ca);
    if (!rc) for (int r = 0; r < nr; r++) for (int c = 0; c < nc; c++) {
        const size_t q = (size_t)r * E * wnx + (size_t)c * E, o = (size_t)r * nc + c;
        if (v[q]) { if (E > 1) { xyz[3 * o] = t[3 * q]; xyz[3 * o + 1] = t[3 * q + 1]; xyz[3 * o + 2] = t[3 * q + 2]; } }
        else xyz[3 * o] = xyz[3 * o + 1] = xyz[3 * o + 2] = -1.f;
    }
    if (E > 1) free(t);
    free(v); return rc ? -1 : 0;
}
static inline int vok3(const float *p) { return p[2] >= 0 && isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]); }
typedef struct { const char *dir; char (*names)[256]; st_wrap *W; st_bbox_part *A, *B; int n, every; _Atomic int next, fail; } st_scan_job;
static void *st_scan_worker(void *arg) {   /* phase 1: open, meta, the measured columns, the counts / bbox */
    st_scan_job *J = arg;
    for (int k; (k = atomic_fetch_add(&J->next, 1)) < J->n;) {
        st_wrap *s = &J->W[k]; char p[1400]; snprintf(s->name, sizeof s->name, "%s", J->names[k]);
        snprintf(p, sizeof p, "%s/%s.sfc", J->dir, s->name);
        if (sfc_open_file(p, &s->rd)) { fprintf(stderr, "strip: cannot read %s\n", p); atomic_store(&J->fail, 1); continue; }
        s->cx = sfc_find_channel(s->rd, "x"); if (s->cx < 0) s->cx = 0;
        const sfc_channel *ch = sfc_channel_info(s->rd, (uint32_t)s->cx); s->w0 = (int)ch->width; s->h0 = (int)ch->height;
        const uint64_t ml = sfc_metadata_size(s->rd); char *m = calloc(ml + 1, 1); if (ml && m) sfc_read_metadata(s->rd, m, ml);
        const double sc = meta_num(m, "\"scale\"", 1); s->um = meta_num(m, "\"voxel_size_um\"", 0); s->id = (int)meta_num(m, "\"winding\"", atoi(s->name + 1)); free(m);
        s->step = sc > 0 ? 1 / sc : 1;
        const int E = J->every, w = (s->w0 - 1) / E + 1, h = (s->h0 - 1) / E + 1; s->w = w; s->h = h; if (E > 1) s->step *= E;
        if (w < 4) continue;   /* (rejected by the caller) */
        s->cm = malloc((size_t)w * sizeof *s->cm); for (int c = 0; c < w; c++) s->cm[c] = -1;
        int nm = 0; const int win[3][2] = {{0, 10}, {w - 10, w}, {w / 2, w / 2 + 17}};
        for (int c = 0; c < w; c++) for (int q = 0; q < 3; q++) if (c >= win[q][0] && c < win[q][1]) { s->cm[c] = nm++; break; }
        s->m = nm; s->X = malloc((size_t)h * nm * 4); s->Y = malloc((size_t)h * nm * 4); s->Z = malloc((size_t)h * nm * 4);
        float *xyz = malloc((size_t)64 * w * 12); bb_init(&J->A[k]); bb_init(&J->B[k]);
        for (int r0 = 0; r0 < h && xyz; r0 += 64) {
            const int nr = h - r0 < 64 ? h - r0 : 64;
            if (st_band_read(s, E, r0, nr, 0, w, xyz)) { fprintf(stderr, "strip: decode of %s failed\n", p); atomic_store(&J->fail, 1); break; }
            for (int r = 0; r < nr; r++) for (int c = 0; c < w; c++) {
                const float *v = xyz + ((size_t)r * w + c) * 3;
                if (s->cm[c] >= 0) { const size_t i = (size_t)(r0 + r) * nm + s->cm[c]; s->X[i] = v[0]; s->Y[i] = v[1]; s->Z[i] = v[2]; }
                if (c >= 1 && vok3(v)) bb_add(c < w - 1 ? &J->A[k] : &J->B[k], v);
            }
        }
        if (!xyz) atomic_store(&J->fail, 1);
        free(xyz);
    }
    return nullptr;
}
/* phase 2: the band slots */
typedef struct { _Atomic int band; _Atomic int next, ndone; float *xyz; } st_band;
typedef struct {
    const st_wrap *W; const int *ord, *cb, *ce; const long long *col0; int n, w, h, every, K; st_band *B;
    pthread_mutex_t mu; pthread_cond_t cv; _Atomic int fail;
} st_stream;
/* band by's slot (taken over from its old band: that one is fully encoded, since a worker fills patch q only when q < appended + R and
   K - 2 bands span at least R patches); then up to `max` of its segments decoded by this caller (all: the band is needed now; 1: prefetch) */
static st_band *st_band_help(st_stream *T, int by, int max) {
    st_band *b = &T->B[by % T->K];
    pthread_mutex_lock(&T->mu);
    if (atomic_load(&b->band) != by) { atomic_store(&b->next, 0); atomic_store(&b->ndone, 0); atomic_store(&b->band, by); }
    pthread_mutex_unlock(&T->mu);
    const int r0 = by * 64, nr = T->h - r0 < 64 ? T->h - r0 : 64;
    for (int k = 0, q; k < max && (q = atomic_fetch_add(&b->next, 1)) < T->n; k++) {
        const st_wrap *s = &T->W[T->ord[q]]; const int nc = T->ce[q] - T->cb[q];
        float *t = malloc((size_t)nr * nc * 12);
        if (!t || st_band_read(s, T->every, r0, nr, T->cb[q], T->ce[q], t)) atomic_store(&T->fail, 1);
        else for (int r = 0; r < nr; r++) memcpy(b->xyz + ((size_t)r * T->w + T->col0[q]) * 3, t + (size_t)r * nc * 3, (size_t)nc * 12);
        free(t);
        pthread_mutex_lock(&T->mu); if (atomic_fetch_add(&b->ndone, 1) + 1 == T->n) pthread_cond_broadcast(&T->cv); pthread_mutex_unlock(&T->mu);
    }
    return b;
}
static const float *st_band_get(st_stream *T, int by) {
    st_band *b = &T->B[by % T->K];
    if (atomic_load(&b->band) != by || atomic_load(&b->ndone) < T->n) {
        b = st_band_help(T, by, T->n);
        pthread_mutex_lock(&T->mu); while (atomic_load(&b->ndone) < T->n) pthread_cond_wait(&T->cv, &T->mu); pthread_mutex_unlock(&T->mu);
    }
    /* prefetch: one segment of the next band per patch (its slot's old band by + 1 - K is encoded: K >= 3 and (K - 2) bands >= R patches) */
    const int nby = (T->h + 63) / 64;
    if (by + 1 < nby && T->K >= 3) { st_band *nb = &T->B[(by + 1) % T->K]; if (atomic_load(&nb->band) != by + 1 || atomic_load(&nb->next) < T->n) st_band_help(T, by + 1, 1); }
    return b->xyz;
}
static void st_fill_stream(void *ctx, int bx, int by, float (*joint)[3], uint8_t *valid) {
    st_stream *T = ctx; const float *xyz = st_band_get(T, by);
    for (int q = 0; q < 4096; q++) {
        const int c = bx * 64 + q % 64, r = by * 64 + q / 64; if (c >= T->w || r >= T->h) continue;
        const float *v = xyz + ((size_t)(r - by * 64) * T->w + c) * 3;
        if (!vok3(v) || !(v[2] > 0)) continue;
        joint[q][0] = v[0]; joint[q][1] = v[1]; joint[q][2] = v[2]; valid[q] = 1;
    }
}
/* the median over rows of the 3D distance between column ca of a and column cb of b (rows valid in both); nan when < 8 rows */
static double col_dist(const st_wrap *a, int ca, const st_wrap *b, int cb, float *buf) {
    int n = 0;
    for (int r = 0; r < a->h; r++) {
        const size_t i = st_ix(a, r, ca), j = st_ix(b, r, cb); if (!vok(a, i) || !vok(b, j)) continue;
        const double dx = a->X[i] - b->X[j], dy = a->Y[i] - b->Y[j], dz = a->Z[i] - b->Z[j]; buf[n++] = (float)sqrt(dx * dx + dy * dy + dz * dz);
    }
    return n >= 8 ? median_f32(buf, n) : NAN;
}
/* the median column pitch of wrap a over columns [c0, c1) (nan without data) */
static double col_pitch(const st_wrap *a, int c0, int c1, float *buf) {
    double acc[64]; int n = 0;
    for (int c = c0; c < c1 && c + 1 < a->w && n < 64; c++) { const double d = col_dist(a, c, a, c + 1, buf); if (isfinite(d)) acc[n++] = d; }
    if (!n) return NAN;
    float v[64]; for (int k = 0; k < n; k++) v[k] = (float)acc[k];
    return median_f32(v, n);
}

typedef struct { const st_wrap *W; const int *ord, *cb, *ce; int h; st_bbox_part *part; } st_bbox_ctx;
static void k_bbox(void *ctx, long q0, long q1) {
    const st_bbox_ctx *B = ctx;
    for (long q = q0; q < q1; q++) {
        const st_wrap *s = &B->W[B->ord[q]]; st_bbox_part *P = &B->part[q];
        P->n = 0; for (int a = 0; a < 3; a++) { P->lo[a] = INFINITY; P->hi[a] = -INFINITY; }
        for (int r = 0; r < B->h; r++) for (int c = B->cb[q]; c < B->ce[q]; c++) {
            const size_t i = (size_t)r * s->w + c; if (!vok(s, i)) continue; P->n++;
            const float v[3] = {s->X[i], s->Y[i], s->Z[i]}; for (int a = 0; a < 3; a++) { if (v[a] < P->lo[a]) P->lo[a] = v[a]; if (v[a] > P->hi[a]) P->hi[a] = v[a]; }
        }
    }
}
typedef struct { const st_wrap *W; const int *mw, *mc; int w, h; } st_fill_ctx;
static void st_fill(void *ctx, int bx, int by, float (*joint)[3], uint8_t *valid) {   /* one strip.sfc patch (tfx_sfc_write) */
    const st_fill_ctx *F = ctx;
    for (int q = 0; q < 4096; q++) {
        const int c = bx * 64 + q % 64, r = by * 64 + q / 64; if (c >= F->w || r >= F->h) continue;
        const st_wrap *s = &F->W[F->mw[c]]; const size_t i = (size_t)r * s->w + F->mc[c];
        if (!vok(s, i) || !(s->Z[i] > 0)) continue;
        joint[q][0] = s->X[i]; joint[q][1] = s->Y[i]; joint[q][2] = s->Z[i]; valid[q] = 1;
    }
}
int cmd_strip(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: ufsm strip <wraps-dir> <out-dir> [--first K] [--last K] [--every E] [--err 0.25] [--threads 8]\n"); return 2; }
    const char *wd = argv[2], *od = argv[3];
    const int first = opt_atoi("--first", sopt(argc, argv, "--first", "-1000000")), last = opt_atoi("--last", sopt(argc, argv, "--last", "1000000")), every = opt_atoi("--every", sopt(argc, argv, "--every", "1"));
    const int nth = ufsm_threads(opt_atoi("--threads", sopt(argc, argv, "--threads", "0")), 8); const double err = opt_atof("--err", sopt(argc, argv, "--err", "0.25"));
    if (every < 1 || !(err > 0)) { fprintf(stderr, "strip: --every >= 1, --err > 0\n"); return 2; }
    const double t0 = snow();
    DIR *d = opendir(wd); if (!d) { fprintf(stderr, "strip: cannot open %s\n", wd); return 1; }
    int n = 0, cap = 512; char (*names)[256] = malloc((size_t)cap * 256); struct dirent *de;
    while ((de = readdir(d))) {
        if (de->d_name[0] != 'w' || de->d_name[1] < '0' || de->d_name[1] > '9') continue;
        char nm[256]; snprintf(nm, sizeof nm, "%s", de->d_name); const size_t l = strlen(nm); if (l > 4 && !strcmp(nm + l - 4, ".sfc")) nm[l - 4] = 0;
        const int id = atoi(nm + 1); if (id < first || id > last) continue;
        int dup = 0; for (int k = 0; k < n; k++) dup |= !strcmp(names[k], nm); if (dup) continue;
        if (n == cap) { cap *= 2; names = realloc(names, (size_t)cap * 256); }
        snprintf(names[n++], 256, "%s", nm);
    }
    closedir(d);
    if (n < 1) { fprintf(stderr, "strip: no wraps in %s\n", wd); return 1; }
    /* by winding id */
    for (int a = 1; a < n; a++) for (int b = a; b > 0 && atoi(names[b] + 1) < atoi(names[b - 1] + 1); b--) { char t[256]; memcpy(t, names[b], 256); memcpy(names[b], names[b - 1], 256); memcpy(names[b - 1], t, 256); }
    st_wrap *W = calloc((size_t)n, sizeof *W);
    /* streamed when every wrap is a .sfc (UFSM_STRIP_FULL=1: whole decodes) */
    int stream = !(getenv("UFSM_STRIP_FULL") && atoi(getenv("UFSM_STRIP_FULL")));
    for (int k = 0; k < n && stream; k++) { char p[1400]; struct stat sb; snprintf(p, sizeof p, "%s/%s.sfc", wd, names[k]); stream = !stat(p, &sb) && S_ISREG(sb.st_mode); }
    st_bbox_part *BA = stream ? calloc((size_t)n, sizeof *BA) : nullptr, *BB = stream ? calloc((size_t)n, sizeof *BB) : nullptr;
    if (stream) {
        st_scan_job SJ = {wd, names, W, BA, BB, n, every, 0, 0};
        pthread_t th[64]; const int m = nth < 1 ? 1 : nth > 64 ? 64 : nth; for (int t = 0; t < m; t++) pthread_create(&th[t], nullptr, st_scan_worker, &SJ); for (int t = 0; t < m; t++) pthread_join(th[t], nullptr);
        if (SJ.fail) return 1;
        int narrow = 0; for (int k = 0; k < n; k++) narrow |= W[k].w >= 4 && W[k].w < 10;
        if (narrow) {   /* (a wrap under 10 columns: the seam measure reads columns w - 10..: the whole-decode path, as before) */
            for (int k = 0; k < n; k++) { free(W[k].X); free(W[k].Y); free(W[k].Z); free(W[k].cm); if (W[k].rd) sfc_close(W[k].rd); }
            memset(W, 0, (size_t)n * sizeof *W); free(BA); free(BB); BA = BB = nullptr; stream = 0;
        }
    }
    if (!stream) {
        st_load_job LJ = {wd, names, W, n, every, 0, 0};
        pthread_t th[64]; const int m = nth < 1 ? 1 : nth > 64 ? 64 : nth; for (int t = 0; t < m; t++) pthread_create(&th[t], nullptr, st_load_worker, &LJ); for (int t = 0; t < m; t++) pthread_join(th[t], nullptr);
        if (LJ.fail) return 1;
    }
    const int h = W[0].h; const double step = W[0].step, um = W[0].um;
    for (int k = 0; k < n; k++) if (W[k].h != h || fabs(W[k].step - step) > 1e-6 || fabs(W[k].um - um) > 1e-9 || W[k].w < 4) {
        fprintf(stderr, "strip: %s is %dx%d step %g um %g, %s %d rows step %g um %g: one model's wraps needed\n", W[k].name, W[k].w, W[k].h, W[k].step, W[k].um, W[0].name, h, step, um); return 1; }
    fprintf(stderr, "strip: %d wraps %s..%s, %d rows, step %g (%g um), %s in %.1fs\n", n, W[0].name, W[n - 1].name, h, step, um, stream ? "scanned (streamed)" : "loaded", snow() - t0);
    float *buf = malloc((size_t)h * 4);
    /* column 0 (beyond the cut): its jump from column 1 vs the pitch */
    { float *jr = malloc((size_t)n * 4); int nj = 0;
      for (int k = 0; k < n; k++) { const double j0 = col_dist(&W[k], 0, &W[k], 1, buf), p = col_pitch(&W[k], 1, 9, buf); if (isfinite(j0) && p > 0) jr[nj++] = (float)(j0 / p); }
      fprintf(stderr, "strip: column 0 to 1 distance / column pitch: median %.2f over %d wraps (column 0 dropped: it lies past the cut)\n", nj ? median_f32(jr, nj) : NAN, nj); free(jr); }
    /* the junction order: A = wrap k's last column against wrap k+1's column 1 (ascending walk), B = wrap k+1's last column against wrap
       k's column 1 (descending walk); only id-consecutive pairs */
    int va = 0, vb = 0;
    for (int k = 0; k + 1 < n; k++) {
        if (W[k + 1].id != W[k].id + 1) continue;
        const double a = col_dist(&W[k], W[k].w - 1, &W[k + 1], 1, buf), b = col_dist(&W[k + 1], W[k + 1].w - 1, &W[k], 1, buf);
        if (isfinite(a) && isfinite(b)) { if (a < b) va++; else vb++; }
    }
    const int desc = vb > va;   /* descending ids: dir = +1 (outermost first) */
    fprintf(stderr, "strip: junction votes ascending %d descending %d -> walk %s (column 0 = wrap %s's first column)\n", va, vb, desc ? "outermost first (descending ids)" : "innermost first (ascending ids)", desc ? W[n - 1].name : W[0].name);
    /* the sequence: per wrap columns [1, w) (minus its last when the junction is closer than half a pitch) */
    int *ord = malloc((size_t)n * 4); for (int k = 0; k < n; k++) ord[k] = desc ? n - 1 - k : k;
    int *cb = malloc((size_t)n * 4), *ce = malloc((size_t)n * 4); double *gap = malloc((size_t)n * 8);
    for (int q = 0; q < n; q++) { cb[q] = 1; ce[q] = W[ord[q]].w; gap[q] = NAN; }
    int nbad = 0; float *gr = malloc((size_t)n * 4); int ng = 0;
    for (int q = 0; q + 1 < n; q++) {
        const st_wrap *a = &W[ord[q]], *b = &W[ord[q + 1]];
        if (abs(a->id - b->id) != 1) { fprintf(stderr, "strip: wraps %s -> %s are not consecutive: the strip has a gap there\n", a->name, b->name); continue; }
        const double p = col_pitch(a, a->w - 10, a->w - 1, buf); double g = col_dist(a, a->w - 1, b, 1, buf);
        if (isfinite(g) && p > 0 && g < 0.5 * p) { ce[q]--; g = col_dist(a, a->w - 2, b, 1, buf); }
        gap[q] = p > 0 ? g / p : NAN;
        if (isfinite(gap[q])) { gr[ng++] = (float)gap[q]; if (gap[q] > 2.5) { nbad++; fprintf(stderr, "strip: seam %s -> %s: gap %.2f column pitches\n", a->name, b->name, gap[q]); } }
    }
    fprintf(stderr, "strip: seam gaps / pitch: median %.2f over %d seams, %d above 2.5\n", ng ? median_f32(gr, ng) : NAN, ng, nbad);
    free(gr);
    long long Wt = 0; for (int q = 0; q < n; q++) Wt += ce[q] - cb[q];
    if (Wt > 0x7fffffffLL) { fprintf(stderr, "strip: %lld columns: too many\n", Wt); return 1; }
    const int w = (int)Wt;
    int *mw = malloc((size_t)w * 4), *mc = malloc((size_t)w * 4);
    { int c = 0; for (int q = 0; q < n; q++) for (int k = cb[q]; k < ce[q]; k++) { mw[c] = ord[q]; mc[c] = k; c++; } }
    char cmd[1500]; snprintf(cmd, sizeof cmd, "mkdir -p '%s'", od); if (system(cmd)) return 1;
    char p[1500];
    snprintf(p, sizeof p, "%s/strip.tsv", od); FILE *tf = fopen(p, "w"); if (!tf) return 1;
    fprintf(tf, "seg\twrap\tname\tcol0\tncols\twrap_col0\tseam_gap_pitch\n");
    { long long c = 0; for (int q = 0; q < n; q++) { fprintf(tf, "%d\t%d\t%s\t%lld\t%d\t%d\t%.3f\n", q, W[ord[q]].id, W[ord[q]].name, c, ce[q] - cb[q], cb[q], gap[q]); c += ce[q] - cb[q]; } }
    fclose(tf);
    /* strip.sfc, written block row by block row */
    /* the valid count and bbox: per segment over its rows (row-major runs of the wrap's arrays), segments on threads (min / max and
       counts: exact in any order) */
    size_t nvalid = 0; double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    { st_bbox_ctx BC = {W, ord, cb, ce, h, calloc((size_t)n, sizeof(st_bbox_part))};
      if (stream) for (int q = 0; q < n; q++) {   /* columns [1, ce): [1, w - 1) plus column w - 1 when the segment keeps it */
          const int k = ord[q]; BC.part[q] = BA[k]; if (ce[q] == W[k].w) bb_merge(&BC.part[q], &BB[k]); }
      else spfor(n, nth, k_bbox, &BC);
      for (int q = 0; q < n; q++) { const st_bbox_part *P = &BC.part[q]; nvalid += P->n; for (int a = 0; a < 3; a++) { if (P->lo[a] < lo[a]) lo[a] = P->lo[a]; if (P->hi[a] > hi[a]) hi[a] = P->hi[a]; } }
      free(BC.part); }
    char meta[2048];
    snprintf(meta, sizeof meta, "{\"format\": \"tifxyz\", \"type\": \"strip\", \"uuid\": \"strip\", \"scale\": [%.9g, %.9g], \"bbox\": [[%.3f, %.3f, %.3f], [%.3f, %.3f, %.3f]], "
             "\"voxel_size_um\": %.6g, \"winding\": -1, \"wraps\": [%d, %d], \"walk\": \"%s\", \"valid_vertices\": %zu, \"source\": \"ufsm strip (consecutive wraps joined at the theta cut)\"}\n",
             1 / step, 1 / step, lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], um, W[ord[0]].id, W[ord[n - 1]].id, desc ? "descending" : "ascending", nvalid);
    snprintf(p, sizeof p, "%s/strip.json", od); { FILE *f = fopen(p, "w"); if (f) { fputs(meta, f); fclose(f); } }
    char sp[1500]; snprintf(sp, sizeof sp, "%s/strip.sfc", od);
    const double tw = snow(); st_fill_ctx FC = {W, mw, mc, w, h};
    if (stream) {   /* K band slots: more than the encoder's ring (<= 32 x 64 patches) ahead of its appends, plus the band in hand */
        const long long nbx = (w + 63) / 64; long long K = (2048 + nbx - 1) / nbx + 2; const int nby = (h + 63) / 64; if (K > nby) K = nby;
        st_stream T = {.W = W, .ord = ord, .cb = cb, .ce = ce, .n = n, .w = w, .h = h, .every = every, .K = (int)K};
        long long *c0 = malloc((size_t)n * sizeof *c0); { long long c = 0; for (int q = 0; q < n; q++) { c0[q] = c; c += ce[q] - cb[q]; } } T.col0 = c0;
        T.B = calloc((size_t)K, sizeof *T.B); int ok = !!T.B;
        for (long long k = 0; k < K && ok; k++) { atomic_init(&T.B[k].band, -1); ok = !!(T.B[k].xyz = malloc((size_t)64 * w * 12)); }
        pthread_mutex_init(&T.mu, nullptr); pthread_cond_init(&T.cv, nullptr);
        if (!ok) { fprintf(stderr, "strip: out of memory for %lld band slots of %d columns\n", K, w); return 1; }
        fprintf(stderr, "strip: streamed write: %lld band slots of 64 rows (%.2f GB)\n", K, K * 64.0 * w * 12 / 1073741824.0);
        const int rc = tfx_sfc_write(sp, w, h, err, meta, st_fill_stream, &T, nth);
        for (long long k = 0; k < K; k++) free(T.B[k].xyz);
        free(T.B); free(c0);
        pthread_mutex_destroy(&T.mu); pthread_cond_destroy(&T.cv);
        if (rc || atomic_load(&T.fail)) { fprintf(stderr, "strip: sfc write %s failed\n", sp); if (!rc) unlink(sp); return 1; }
    } else if (tfx_sfc_write(sp, w, h, err, meta, st_fill, &FC, nth)) { fprintf(stderr, "strip: sfc write %s failed\n", sp); return 1; }
    struct stat st; stat(sp, &st);
    double pmed = 0; { float *pv = malloc((size_t)n * 4); int np = 0; for (int k = 0; k < n; k++) { const double pk = col_pitch(&W[k], W[k].w / 2, W[k].w / 2 + 16, buf); if (pk > 0) pv[np++] = (float)pk; } pmed = np ? median_f32(pv, np) : step; free(pv); }
    printf("strip: %d wraps -> %s: %d x %d (columns x rows), %zu valid vertices, column pitch median %.2f voxels (step %g), length ~%.1f cm, %.1f MB, write %.1fs, total %.1fs\n",
           n, sp, w, h, nvalid, pmed, step, w * pmed * um * 1e-4, st.st_size / 1e6, snow() - tw, snow() - t0);
    for (int k = 0; k < n; k++) { free(W[k].X); free(W[k].Y); free(W[k].Z); free(W[k].cm); if (W[k].rd) sfc_close(W[k].rd); }
    free(W); free(names); free(BA); free(BB); free(buf); free(ord); free(cb); free(ce); free(gap); free(mw); free(mc);
    return 0;
}

/* ======================= reading a strip ======================= */
typedef struct { sfc_reader *r; int cx, w, h; double step, um; char path[1400]; } st_strip;
static int st_open(const char *dir, st_strip *S) {
    memset(S, 0, sizeof *S); snprintf(S->path, sizeof S->path, "%s/strip.sfc", dir);
    if (sfc_open_file(S->path, &S->r)) { fprintf(stderr, "strip: cannot open %s\n", S->path); return -1; }
    S->cx = sfc_find_channel(S->r, "x"); if (S->cx < 0) S->cx = 0;
    const sfc_channel *c = sfc_channel_info(S->r, (uint32_t)S->cx); S->w = (int)c->width; S->h = (int)c->height;
    const uint64_t ml = sfc_metadata_size(S->r); char *m = calloc(ml + 1, 1); if (ml) sfc_read_metadata(S->r, m, ml);
    const double sc = meta_num(m, "\"scale\"", 1); S->step = sc > 0 ? 1 / sc : 1; S->um = meta_num(m, "\"voxel_size_um\"", 1); free(m);
    return 0;
}
static void st_close(st_strip *S) { if (S->r) sfc_close(S->r); S->r = nullptr; }
typedef struct { st_strip *S; int c0, nc; float *X, *Y, *Z; _Atomic int next, fail; } st_read_job;
static void *st_read_worker(void *arg) {
    st_read_job *J = arg; sfc_cache *ca = nullptr; if (sfc_cache_create(J->S->r, (size_t)64 << 20, &ca)) { atomic_store(&J->fail, 1); return nullptr; }
    float *xyz = malloc((size_t)J->nc * 64 * 12); uint8_t *v = malloc((size_t)J->nc * 64);
    for (int b; (b = atomic_fetch_add(&J->next, 1)) * 64 < J->S->h;) {
        const int r0 = b * 64, nr = J->S->h - r0 < 64 ? J->S->h - r0 : 64;
        if (sfc_cache_read_xyz_region(ca, (uint32_t)J->S->cx, (uint64_t)J->c0, (uint64_t)r0, (uint32_t)J->nc, (uint32_t)nr, xyz, 12, (size_t)J->nc * 12, v)) { atomic_store(&J->fail, 1); break; }
        for (int r = 0; r < nr; r++) for (int c = 0; c < J->nc; c++) {
            const size_t i = (size_t)(r0 + r) * J->nc + c, q = (size_t)r * J->nc + c;
            if (v[q]) { J->X[i] = xyz[3 * q]; J->Y[i] = xyz[3 * q + 1]; J->Z[i] = xyz[3 * q + 2]; } else J->X[i] = J->Y[i] = J->Z[i] = -1.f;
        }
        sfc_cache_clear(ca);
    }
    free(xyz); free(v); sfc_cache_destroy(ca);
    return nullptr;
}
/* columns [c0, c0 + nc) x all rows into X / Y / Z (h x nc, row-major; invalid -1), decoded by 64-row bands on nth threads */
static int st_read(st_strip *S, int c0, int nc, int nth, float *X, float *Y, float *Z) {
    st_read_job J = {S, c0, nc, X, Y, Z, 0, 0};
    pthread_t th[64]; const int m = nth < 1 ? 1 : nth > 64 ? 64 : nth;
    for (int t = 0; t < m; t++) pthread_create(&th[t], nullptr, st_read_worker, &J);
    for (int t = 0; t < m; t++) pthread_join(th[t], nullptr);
    return J.fail ? -1 : 0;
}
typedef struct { int wrap; long long c0; int n; } st_seg;
static int st_segs(const char *dir, st_seg **out) {   /* strip.tsv */
    char p[1400]; snprintf(p, sizeof p, "%s/strip.tsv", dir); FILE *f = fopen(p, "r"); if (!f) return -1;
    char line[1024]; int n = 0, cap = 256; st_seg *s = malloc((size_t)cap * sizeof *s);
    if (!fgets(line, sizeof line, f)) { fclose(f); free(s); return -1; }
    while (fgets(line, sizeof line, f)) {
        int q, wr, nc, wc; long long c0; char nm[256];
        if (sscanf(line, "%d\t%d\t%255s\t%lld\t%d\t%d", &q, &wr, nm, &c0, &nc, &wc) != 6) continue;
        if (n == cap) { cap *= 2; s = realloc(s, (size_t)cap * sizeof *s); }
        s[n++] = (st_seg){wr, c0, nc};
    }
    fclose(f); *out = s; return n;
}
static int seg_wrap(const st_seg *s, int n, double col) {   /* the wrap of a strip column */
    int lo = 0, hi = n - 1; if (n <= 0) return -1;
    while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (s[mid].c0 <= col) lo = mid; else hi = mid - 1; }
    return s[lo].wrap;
}

/* ======================= distortion on the lattice ======================= */
/* the Jacobian of the map from a 3D triangle (its own 2D frame) to uv: singular values s1 >= s2, det sign */
static int tri_sv(const double p[3][3], const double uv[3][2], double *s1, double *s2, double *area, double *det) {
    double e1[3], e2[3]; for (int d = 0; d < 3; d++) { e1[d] = p[1][d] - p[0][d]; e2[d] = p[2][d] - p[0][d]; }
    const double l1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    const double nn[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    const double nl = sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]); if (!(l1 > 0) || !(nl > 0)) return -1;
    const double qx = (e2[0] * e1[0] + e2[1] * e1[1] + e2[2] * e1[2]) / l1, qy = nl / l1;
    /* frame coords: p0 (0,0), p1 (l1, 0), p2 (qx, qy); J = [du dv] [frame]^-1 */
    const double a = uv[1][0] - uv[0][0], b = uv[2][0] - uv[0][0], c = uv[1][1] - uv[0][1], e = uv[2][1] - uv[0][1];
    const double J0 = a / l1, J1 = (b - J0 * qx) / qy, J2 = c / l1, J3 = (e - J2 * qx) / qy;
    *det = J0 * J3 - J1 * J2;
    const double E = (J0 + J3) / 2, F = (J0 - J3) / 2, G = (J2 + J1) / 2, H = (J2 - J1) / 2, Q = hypot(E, H), R = hypot(F, G);
    *s1 = Q + R; *s2 = Q - R; *area = 0.5 * nl; return 0;
}
enum { HB = 2000 };   /* aniso histogram: log(s1/s2) in [0, 2) over HB bins */
typedef struct { double area, flips_area, energy, a12; double h[HB + 1]; long long nt, flips; double s12, fdev, farea; } dstat;   /* s12: s1 > 1.2 or s2 < 1 / 1.2; fdev / farea: --fib's mapped fibres' |angle| from u (deg) x area, their area */
static void dstat_add(dstat *s, double s1, double s2, double area, double det) {
    s->nt++; s->area += area;
    if (!(det > 0) || !(s2 > 0)) { s->flips++; s->flips_area += area; return; }
    const double r = s1 / s2; int b = (int)(log(r) / 2.0 * HB); if (b < 0) b = 0; if (b > HB) b = HB; s->h[b] += area;
    if (r > 1.2) s->a12 += area;
    if (s1 > 1.2 || s2 < 1 / 1.2) s->s12 += area;
    s->energy += area * (s1 * s1 + 1 / (s1 * s1) + s2 * s2 + 1 / (s2 * s2));
}
static double dstat_q(const dstat *s, double q) {
    double tot = 0; for (int b = 0; b <= HB; b++) tot += s->h[b]; if (!(tot > 0)) return NAN;
    double c = 0; for (int b = 0; b <= HB; b++) { c += s->h[b]; if (c >= q * tot) return exp((b + 0.5) * 2.0 / HB); }
    return exp(2.0);
}
static void dstat_print(FILE *f, const char *label, const dstat *s) {
    const double ok = s->area - s->flips_area;
    fprintf(f, "%s: aniso p50/p95/p99 %.3f/%.3f/%.3f aniso>1.2 %.2f%% energy %.4f flips %lld (%.4f%% area) tris %lld\n", label, dstat_q(s, 0.5), dstat_q(s, 0.95), dstat_q(s, 0.99),
            ok > 0 ? 100 * s->a12 / ok : 0, ok > 0 ? s->energy / ok : 0, s->flips, s->area > 0 ? 100 * s->flips_area / s->area : 0, s->nt);
}

/* ======================= ufsm strip-flatten ======================= */
typedef struct {
    st_strip S; int w, h, D, lw, lh, Sst; double step, max_edge;
    const float *fib; double fib_w;   /* --fib FILE (strip-fibdir: 3 floats per strip grid vertex, h x w) and --fib-w: the fibre term (ledger #11; opt-in) */
    double *U;              /* per strip column: the frame's arc length (voxels) */
    float *du, *dv, *wt;    /* per lattice vertex: the blended uv minus the frame T, and the weight sum (after: du / dv final, wt 1 or 0) */
} sflat;
static inline double T_u(const sflat *F, int c) { return F->U[c]; }
static inline double T_v(const sflat *F, int r) { return r * F->step; }

typedef struct { const float *X, *Y, *Z; int nc, h; float *med; } cpj;
static void k_colpitch(void *ctx, long lo, long hi) {
    cpj *J = ctx; float *buf = malloc((size_t)J->h * 4);
    for (long c = lo; c < hi; c++) {
        int n = 0;
        for (int r = 0; r < J->h; r++) {
            const size_t i = (size_t)r * J->nc + c; if (J->Z[i] < 0 || J->Z[i + 1] < 0) continue;
            const double dx = J->X[i + 1] - J->X[i], dy = J->Y[i + 1] - J->Y[i], dz = J->Z[i + 1] - J->Z[i]; buf[n++] = (float)sqrt(dx * dx + dy * dy + dz * dz);
        }
        J->med[c] = n >= 1 ? select_f32(buf, n) : NAN;
    }
    free(buf);
}

/* per chunk: the components of its mesh, each rigidly aligned onto the frame T */
static void align_components(const sflat *F, flat_mesh *m, int c0, int nc) {
    int *par = malloc((size_t)m->nv * 4); for (int v = 0; v < m->nv; v++) par[v] = v;
    for (int t = 0; t < m->nt; t++) for (int k = 1; k < 3; k++) {
        int a = m->tri[3 * t], b = m->tri[3 * t + k];
        while (par[a] != a) a = par[a] = par[par[a]];
        while (par[b] != b) b = par[b] = par[par[b]];
        if (a != b) par[b] = a;
    }
    for (int v = 0; v < m->nv; v++) { int a = v; while (par[a] != a) a = par[a]; par[v] = a; }
    /* per root: centroids and cross terms */
    double *acc = calloc((size_t)m->nv * 7, 8);   /* n, su, sv, st, sw, (sum later) */
    for (int v = 0; v < m->nv; v++) {
        const int g = m->gi[v], c = g % nc, r = g / nc; double *a = acc + 7 * (size_t)par[v];
        a[0] += 1; a[1] += m->uv[2 * v]; a[2] += m->uv[2 * v + 1]; a[3] += T_u(F, c0 + c); a[4] += T_v(F, r);
    }
    for (int v = 0; v < m->nv; v++) {
        const int g = m->gi[v], c = g % nc, r = g / nc; double *a = acc + 7 * (size_t)par[v];
        const double ax = m->uv[2 * v] - a[1] / a[0], ay = m->uv[2 * v + 1] - a[2] / a[0], bx = T_u(F, c0 + c) - a[3] / a[0], by = T_v(F, r) - a[4] / a[0];
        a[5] += ax * bx + ay * by; a[6] += ax * by - ay * bx;
    }
    for (int v = 0; v < m->nv; v++) {
        const double *a = acc + 7 * (size_t)par[v]; const double th = atan2(a[6], a[5]), cs = cos(th), sn = sin(th);
        const double ax = m->uv[2 * v] - a[1] / a[0], ay = m->uv[2 * v + 1] - a[2] / a[0];
        m->uv[2 * v] = cs * ax - sn * ay + a[3] / a[0]; m->uv[2 * v + 1] = sn * ax + cs * ay + a[4] / a[0];
    }
    free(par); free(acc);
}

/* the lattice mesh's distortion over lattice columns [l0, l1), T (frame) and the blended map; per segment of segl lattice columns */
typedef struct { const sflat *F; int l0, l1; const float *X, *Y, *Z; int c0, nc; dstat *before, *after; int segl, seg0; dstat *segs; } dsj;
static void lattice_stats(const sflat *F, const float *X, const float *Y, const float *Z, int c0, int nc, int l0, int l1, dstat *before, dstat *after, dstat *segs, int segl) {
    const int D = F->D, lw = F->lw; const double sp = D * F->step, lmax2 = (F->max_edge * sp * 1.4143) * (F->max_edge * sp * 1.4143), amin = 1e-4 * sp * sp;
    for (int i = 0; i + 1 < F->lh; i++) for (int j = l0; j < l1 && j + 1 < lw; j++) {
        const int LC[4][2] = {{i, j}, {i, j + 1}, {i + 1, j}, {i + 1, j + 1}}; int ok[4], nok = 0; size_t li[4], gi[4];
        for (int k = 0; k < 4; k++) {
            li[k] = (size_t)LC[k][0] * lw + LC[k][1]; const int c = LC[k][1] * D - c0, r = LC[k][0] * D; gi[k] = (size_t)r * nc + c;
            ok[k] = c >= 0 && c < nc && Z[gi[k]] >= 0 && F->wt[li[k]] > 0; nok += ok[k];
        }
        int cand[2][3], ncnd = 0;
        if (nok == 4) { cand[0][0] = 0; cand[0][1] = 1; cand[0][2] = 3; cand[1][0] = 0; cand[1][1] = 3; cand[1][2] = 2; ncnd = 2; }
        else if (nok == 3) { static const int one[4][3] = {{1, 3, 2}, {0, 3, 2}, {0, 1, 3}, {0, 1, 2}}; for (int k = 0; k < 4; k++) if (!ok[k]) { memcpy(cand[0], one[k], sizeof cand[0]); ncnd = 1; } }
        for (int q = 0; q < ncnd; q++) {
            double p[3][3], u0[3][2], u1[3][2]; int bad = 0;
            for (int k = 0; k < 3; k++) {
                const int v = cand[q][k]; p[k][0] = X[gi[v]]; p[k][1] = Y[gi[v]]; p[k][2] = Z[gi[v]];
                u0[k][0] = T_u(F, LC[v][1] * D); u0[k][1] = T_v(F, LC[v][0] * D); u1[k][0] = u0[k][0] + F->du[li[v]]; u1[k][1] = u0[k][1] + F->dv[li[v]];
            }
            for (int k = 0; k < 3 && !bad; k++) { const double *a = p[k], *b = p[(k + 1) % 3]; bad = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]) > lmax2; }
            if (bad) continue;
            double s1, s2, ar, det;
            if (tri_sv(p, u0, &s1, &s2, &ar, &det) || ar < amin) continue;
            dstat_add(before, s1, s2, ar, det);
            if (tri_sv(p, u1, &s1, &s2, &ar, &det)) continue;
            dstat_add(after, s1, s2, ar, det);
            if (segs) dstat_add(&segs[j / segl], s1, s2, ar, det);
            if (F->fib) {   /* --fib: the mapped fibre's angle from u in the frame T (before) and the result (after) */
                double d[3] = {0, 0, 0}; int nd = 0;
                for (int k = 0; k < 3; k++) {
                    const int v = cand[q][k]; const float *fv = F->fib + 3 * ((size_t)LC[v][0] * D * F->w + (size_t)LC[v][1] * D);
                    if (!isfinite(fv[0]) || !isfinite(fv[1]) || !isfinite(fv[2])) continue;
                    const double sg = nd && fv[0] * d[0] + fv[1] * d[1] + fv[2] * d[2] < 0 ? -1 : 1; for (int c = 0; c < 3; c++) d[c] += sg * fv[c]; nd++;
                }
                if (nd) {
                    double e1[3], e2[3]; for (int c = 0; c < 3; c++) { e1[c] = p[1][c] - p[0][c]; e2[c] = p[2][c] - p[0][c]; }
                    const double a11 = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2], a12 = e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2], a22 = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2];
                    const double b1 = d[0] * e1[0] + d[1] * e1[1] + d[2] * e1[2], b2 = d[0] * e2[0] + d[1] * e2[1] + d[2] * e2[2], dt = a11 * a22 - a12 * a12;
                    if (dt > 0) {
                        const double al = (b1 * a22 - b2 * a12) / dt, be = (b2 * a11 - b1 * a12) / dt;   /* d's in-plane part = al e1 + be e2 */
                        for (int pass = 0; pass < 2; pass++) {
                            double (*uu)[2] = pass ? u1 : u0; const double mu = al * (uu[1][0] - uu[0][0]) + be * (uu[2][0] - uu[0][0]), mv = al * (uu[1][1] - uu[0][1]) + be * (uu[2][1] - uu[0][1]);
                            if (!(fabs(mu) + fabs(mv) > 0)) continue;
                            dstat *ds = pass ? after : before; ds->fdev += ar * atan(fabs(mv) / fmax(fabs(mu), 1e-300)) * 180 / M_PI; ds->farea += ar;
                        }
                    }
                }
            }
        }
    }
}

typedef struct {   /* stripe rasterisation */
    const sflat *F; const float *X, *Y, *Z; int c0, nc;   /* the full-res region */
    int la, lb;     /* lattice columns */
    double u0, v0, os; int ow, oh;
    float *gu, *gv, *ox, *oy, *oz;
    uint8_t *fmask; _Atomic long long nflip;   /* pass 0: the pixels flipped triangles (det < 0) would cover, and their count (audit 11-14 #7) */
    uint32_t *own; int pass;   /* pass 0: own[pixel] = the highest ticket (quad q, triangle t: 2 q + t + 1) covering it; pass 1: only that one writes
                                  (the serial order's last writer: the same pixels on any thread count; before, threads raced on shared edges) */
} rsj;
static void k_rast(void *ctx, long lo, long hi) {
    rsj *R = ctx; const sflat *F = R->F; const int D = F->D, lw = F->lw, nc = R->nc;
    const double sp = D * F->step, lmax2 = (F->max_edge * sp * 1.4143) * (F->max_edge * sp * 1.4143);
    for (long q = lo; q < hi; q++) {
        const int i = (int)(q / (R->lb - R->la)), j = R->la + (int)(q % (R->lb - R->la)); if (i + 1 >= F->lh || j + 1 >= lw) continue;
        const int LC[4][2] = {{i, j}, {i, j + 1}, {i + 1, j}, {i + 1, j + 1}}; int ok[4], nok = 0; size_t li[4], gi[4];
        for (int k = 0; k < 4; k++) {
            li[k] = (size_t)LC[k][0] * lw + LC[k][1]; const int c = LC[k][1] * D - R->c0, r = LC[k][0] * D; gi[k] = (size_t)r * nc + c;
            ok[k] = c >= 0 && c < nc && R->Z[gi[k]] >= 0 && F->wt[li[k]] > 0; nok += ok[k];
        }
        int cand[2][3], ncnd = 0;
        if (nok == 4) { cand[0][0] = 0; cand[0][1] = 1; cand[0][2] = 3; cand[1][0] = 0; cand[1][1] = 3; cand[1][2] = 2; ncnd = 2; }
        else if (nok == 3) { static const int one[4][3] = {{1, 3, 2}, {0, 3, 2}, {0, 1, 3}, {0, 1, 2}}; for (int k = 0; k < 4; k++) if (!ok[k]) { memcpy(cand[0], one[k], sizeof cand[0]); ncnd = 1; } }
        for (int t = 0; t < ncnd; t++) {
            const uint32_t tk = (uint32_t)(2 * q + t + 1);
            double U[3], V[3], P[3][3], GC[3], GR[3]; int bad = 0;
            for (int k = 0; k < 3; k++) {
                const int v = cand[t][k]; const int c = LC[v][1] * D, r = LC[v][0] * D;
                U[k] = (T_u(F, c) + F->du[li[v]] - R->u0) / R->os; V[k] = (T_v(F, r) + F->dv[li[v]] - R->v0) / R->os;
                P[k][0] = R->X[gi[v]]; P[k][1] = R->Y[gi[v]]; P[k][2] = R->Z[gi[v]]; GC[k] = c; GR[k] = r;
            }
            for (int k = 0; k < 3 && !bad; k++) { const double *a = P[k], *b = P[(k + 1) % 3]; bad = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]) > lmax2; }
            if (bad) continue;
            const double det = (U[1] - U[0]) * (V[2] - V[0]) - (V[1] - V[0]) * (U[2] - U[0]);
            if (!(det > 1e-12)) {   /* flipped / degenerate: left out of the raster. Pass 0 marks a flipped one's pixels: the holes it leaves
                                       (no other triangle covers them) are counted per stripe, as render --fill-grid later bridges them */
                if (R->pass == 0 && det < -1e-12) {
                    atomic_fetch_add_explicit(&R->nflip, 1, memory_order_relaxed);
                    const int x0 = (int)ceil(fmin(U[0], fmin(U[1], U[2])) - 1e-9), x1 = (int)floor(fmax(U[0], fmax(U[1], U[2])) + 1e-9);
                    const int y0 = (int)ceil(fmin(V[0], fmin(V[1], V[2])) - 1e-9), y1 = (int)floor(fmax(V[0], fmax(V[1], V[2])) + 1e-9);
                    for (int y = y0 < 0 ? 0 : y0; y <= y1 && y < R->oh; y++) for (int x = x0 < 0 ? 0 : x0; x <= x1 && x < R->ow; x++) {
                        const double l1 = ((x - U[0]) * (V[2] - V[0]) - (y - V[0]) * (U[2] - U[0])) / det, l2 = ((U[1] - U[0]) * (y - V[0]) - (V[1] - V[0]) * (x - U[0])) / det;
                        if (l1 < -1e-7 || l2 < -1e-7 || 1 - l1 - l2 < -1e-7) continue;
                        __atomic_store_n(&R->fmask[(size_t)y * R->ow + x], 1, __ATOMIC_RELAXED);
                    }
                }
                continue;
            }
            const int x0 = (int)ceil(fmin(U[0], fmin(U[1], U[2])) - 1e-9), x1 = (int)floor(fmax(U[0], fmax(U[1], U[2])) + 1e-9);
            const int y0 = (int)ceil(fmin(V[0], fmin(V[1], V[2])) - 1e-9), y1 = (int)floor(fmax(V[0], fmax(V[1], V[2])) + 1e-9);
            for (int y = y0 < 0 ? 0 : y0; y <= y1 && y < R->oh; y++) for (int x = x0 < 0 ? 0 : x0; x <= x1 && x < R->ow; x++) {
                const double l1 = ((x - U[0]) * (V[2] - V[0]) - (y - V[0]) * (U[2] - U[0])) / det, l2 = ((U[1] - U[0]) * (y - V[0]) - (V[1] - V[0]) * (x - U[0])) / det, l0 = 1 - l1 - l2;
                if (l0 < -1e-7 || l1 < -1e-7 || l2 < -1e-7) continue;
                if (R->pass == 0) {   /* atomic max of the ticket */
                    uint32_t *w = &R->own[(size_t)y * R->ow + x], cur = __atomic_load_n(w, __ATOMIC_RELAXED);
                    while (cur < tk && !__atomic_compare_exchange_n(w, &cur, tk, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
                    continue;
                }
                const double L[3] = {l0, l1, l2}; double gc = 0, gr = 0, p[3] = {0, 0, 0};
                for (int k = 0; k < 3; k++) { gc += L[k] * GC[k]; gr += L[k] * GR[k]; for (int d = 0; d < 3; d++) p[d] += L[k] * P[k][d]; }
                /* the full-res grid's bilinear surface where its 4 corners are valid (as ufsm render samples a grid) */
                int cc = (int)floor(gc) - R->c0, rr = (int)floor(gr);
                if (cc > nc - 2) cc = nc - 2;
                if (rr > F->h - 2) rr = F->h - 2;
                if (cc >= 0 && rr >= 0) {
                    const size_t g = (size_t)rr * nc + cc; const double fu = gc - R->c0 - cc, fv = gr - rr;
                    if (R->Z[g] >= 0 && R->Z[g + 1] >= 0 && R->Z[g + nc] >= 0 && R->Z[g + nc + 1] >= 0) {
                        const float *A[3] = {R->X, R->Y, R->Z};
                        for (int d = 0; d < 3; d++) p[d] = (1 - fv) * ((1 - fu) * A[d][g] + fu * A[d][g + 1]) + fv * ((1 - fu) * A[d][g + nc] + fu * A[d][g + nc + 1]);
                    }
                }
                const size_t o = (size_t)y * R->ow + x;
                if (R->pass == 1 && R->own[o] != tk) continue;
                R->gu[o] = (float)gc; R->gv[o] = (float)gr; R->ox[o] = (float)p[0]; R->oy[o] = (float)p[1]; R->oz[o] = (float)p[2];
            }
        }
    }
}

/* strip-flatten's chunks on worker threads: chunk j = columns [j S - S, j S + S] (full height), SLIM-flattened and aligned onto T, then its
   hat-weighted uv added to the lattice (in chunk order: the float sums do not depend on the worker count) */
typedef struct {
    sflat *F; int nchunk, S, nth, ngpu, iters, cg, verbose; double tol; FILE *cf;
    pthread_mutex_t mu; pthread_cond_t cv; int j0, commit; _Atomic int fail; int j1; _Atomic int next;
    _Atomic int nomesh, nomesh_full;   /* chunks flat_grid gave no mesh: any (the narrow last chunk can be legitimate), full-size ones (fail) */
    int hat;   /* --blend hat: the old partition of unity (linear hats); default cos^2 */
    _Atomic size_t nval_seen, nval_dropped;   /* valid vertices of every chunk read / of the full-size chunks without a mesh (each with the chunks' 2x overlap) */
} sf_ctx;
typedef struct { sf_ctx *X; int w; } sf_warg;
static void *sf_worker(void *arg) {
    sf_warg *A = arg; sf_ctx *X = A->X; sflat *F = X->F; const int S = X->S;
    for (int j; (j = atomic_fetch_add(&X->next, 1)) <= X->j1;) {
        const double tc = snow();
        const int C = j * S, a = C - S < 0 ? 0 : C - S, b = C + S > F->w - 1 ? F->w - 1 : C + S, nc = b - a + 1;
        flat_mesh m; memset(&m, 0, sizeof m); flat_stats sb, sa; int have = 0;
        if (nc >= 4 && !atomic_load(&X->fail)) {
            const size_t n = (size_t)nc * F->h; float *Xs = malloc(n * 4), *Ys = malloc(n * 4), *Zs = malloc(n * 4);
            if (!Xs || !Ys || !Zs || st_read(&F->S, a, nc, X->nth, Xs, Ys, Zs)) atomic_store(&X->fail, 1);
            else {
                { size_t nv0 = 0; for (size_t k = 0; k < n; k++) nv0 += Zs[k] >= 0; atomic_fetch_add(&X->nval_seen, nv0); }
                flat_opts o = flat_opts_default(); o.decim = F->D; o.iters = X->iters; o.cg_iters = X->cg; o.nthreads = X->nth; o.max_edge = F->max_edge;
                o.all_components = 1; o.verbose = X->verbose; o.tol = X->tol; o.gpu = X->ngpu > 0; o.gpu_dev = X->ngpu > 0 ? A->w % X->ngpu : -1;
                double *cu = malloc((size_t)nc * 8); for (int c = 0; c < nc; c++) cu[c] = T_u(F, a + c) - T_u(F, a); o.col_u = cu;   /* SLIM from the frame */
                float *fc = nullptr;
                if (F->fib) {   /* the chunk's columns of --fib */
                    fc = malloc(n * 12); if (!fc) atomic_store(&X->fail, 1);
                    else for (int r = 0; r < F->h; r++) memcpy(fc + 3 * (size_t)r * nc, F->fib + 3 * ((size_t)r * F->w + a), (size_t)nc * 12);
                    o.fib = fc; o.fib_w = F->fib_w;
                }
                if (flat_grid(Xs, Ys, Zs, nc, F->h, F->step, &o, &m, &sb, &sa)) {
                    /* (audit 11-14 #7: this was skipped with exit 0. A full-size chunk (2 S + 1 columns) with surface in it that gives no mesh
                       leaves its columns to the neighbours' hat tails alone: fail. A narrow edge chunk (1299: the last, 11 columns) is counted) */
                    size_t nvalid = 0; for (size_t k = 0; k < n; k++) nvalid += Zs[k] >= 0;
                    const int full = nc == 2 * S + 1 && nvalid >= 3;
                    /* (11-18, lead: proportional. The stage fails when the full-size chunks without a mesh hold more than --nomesh-max (0.1 %) of
                       the strip's valid vertices; below, a DEFAULTED line and their columns from the neighbours: the 1667 z band 3072+1024 failed on
                       one chunk of 204 scattered vertices) */
                    atomic_fetch_add(&X->nomesh, 1); if (full) { atomic_fetch_add(&X->nomesh_full, 1); atomic_fetch_add(&X->nval_dropped, nvalid); }
                    fprintf(stderr, "strip-flatten: chunk %d (columns %d..%d, %zu valid vertices): no mesh%s\n", j, a, b, nvalid, full ? " (a full-size chunk: counted against --nomesh-max)" : " (narrow chunk: its columns from the neighbours)");
                }
                else { align_components(F, &m, a, nc); have = 1; }
                free(cu); free(fc);
            }
            free(Xs); free(Ys); free(Zs);
        }
        const double sec = snow() - tc;
        pthread_mutex_lock(&X->mu);
        while (X->commit != j) pthread_cond_wait(&X->cv, &X->mu);
        if (have) {
            for (int v = 0; v < m.nv; v++) {
                const int g = m.gi[v], c = g % nc, r = g / nc, gc = a + c; if (gc % F->D || r % F->D) continue;
                /* the chunk weight: cos^2 (default) or the hat; both sum to 1 over neighbouring chunks, but the hat's slope jumps at every chunk
                   centre and edge (multiples of S), so the blended map had a kink there wherever two chunks' layouts disagree: 1667 folded 2.6x
                   more within 0.5 cm of those columns (urender audit 11-14 #7); cos^2 has zero slope at both */
                const double x = fabs((double)gc - C) / S; if (!(x < 1)) continue;
                const double wgt = X->hat ? 1 - x : cos(0.5 * M_PI * x) * cos(0.5 * M_PI * x); if (!(wgt > 0)) continue;
                const size_t li = (size_t)(r / F->D) * F->lw + gc / F->D;
                F->du[li] += (float)(wgt * (m.uv[2 * v] - T_u(F, gc))); F->dv[li] += (float)(wgt * (m.uv[2 * v + 1] - T_v(F, r))); F->wt[li] += (float)wgt;
            }
            fprintf(stderr, "strip-flatten: chunk %d/%d columns %d..%d: %d vertices %d triangles, aniso p50/p95 %.3f/%.3f -> %.3f/%.3f, flips %lld, %.1fs\n",
                    j + 1, X->nchunk, a, b, m.nv, m.nt, sb.aniso_p50, sb.aniso_p95, sa.aniso_p50, sa.aniso_p95, sa.flips, sec);
            if (X->cf) { fprintf(X->cf, "%d\t%d\t%d\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%lld\t%.1f\n", j, a, nc, m.nv, m.nt, sb.aniso_p50, sb.aniso_p95, sa.aniso_p50, sa.aniso_p95, sa.flips, sec); fflush(X->cf); }
        }
        X->commit = j + 1; pthread_cond_broadcast(&X->cv);
        pthread_mutex_unlock(&X->mu);
        if (have) flat_mesh_free(&m);
    }
    return nullptr;
}

/* strip-flatten's output stripes on worker threads: stripe s = output columns [s (SW - 1), + SW) rasterised from the blended lattice, written
   as a tifxyz + gu / gv; stripes.tsv rows appended in stripe order */
typedef struct {
    const sflat *F; const char *od; FILE *sf; const st_seg *segs; int nseg, SW, OW, OH, nstripe, nth, flip; double umin, vmin, ostep, um;
    const float *cumin, *cumax; pthread_mutex_t mu; pthread_cond_t cv; int commit; long long nval, nflip, nfhole; _Atomic int next, fail;
} ss_ctx;
static void *ss_worker(void *arg) {
    ss_ctx *Q = arg; const sflat *F = Q->F; const int SW = Q->SW, OW = Q->OW, OH = Q->OH; const double ostep = Q->ostep, um = Q->um;
    for (int s; (s = atomic_fetch_add(&Q->next, 1)) < Q->nstripe;) {
        const double ts = snow(); char row[512] = ""; long long nv = 0, nfl = 0, nfh = 0;
        const int oc0 = s * (SW - 1), ow = oc0 + SW <= OW ? SW : OW - oc0; const double u0 = Q->umin + oc0 * ostep, u1 = u0 + (ow - 1) * ostep;
        int la = F->lw, lb = -1;
        for (int j = 0; j < F->lw; j++) if (Q->cumax[j] >= u0 - 4 * ostep && Q->cumin[j] <= u1 + 4 * ostep) { if (j < la) la = j; if (j > lb) lb = j; }
        if (lb >= la && !atomic_load(&Q->fail)) {
            la = la > 0 ? la - 1 : 0; lb = lb + 2 < F->lw ? lb + 2 : F->lw;   /* [la, lb): the quads' left columns */
            const int c0 = la * F->D, c1 = ((lb - 1) * F->D + F->D < F->w - 1 ? (lb - 1) * F->D + F->D : F->w - 1), nc = c1 - c0 + 1;
            const size_t n = (size_t)nc * F->h, on = (size_t)ow * OH; float *X = malloc(n * 4), *Y = malloc(n * 4), *Z = malloc(n * 4), *A[5] = {0}; int ok = X && Y && Z;
            for (int k = 0; k < 5 && ok; k++) { A[k] = malloc(on * 4); if (!A[k]) ok = 0; else for (size_t i = 0; i < on; i++) A[k][i] = -1.f; }
            if (!ok || st_read((st_strip *)&F->S, c0, nc, Q->nth, X, Y, Z)) ok = 0;
            if (ok) {
                const long nq = (long)(lb - la) * (F->lh - 1);
                rsj R = {F, X, Y, Z, c0, nc, la, lb, u0, Q->vmin, ostep, ow, OH, A[0], A[1], A[2], A[3], A[4], calloc(on, 1), 0, calloc(on, sizeof(uint32_t)), 0};
                if (!R.own || !R.fmask || 2 * nq + 2 > 0xffffffffL) ok = 0;
                else { spfor(nq, Q->nth, k_rast, &R); R.pass = 1; spfor(nq, Q->nth, k_rast, &R);
                       nfl = atomic_load(&R.nflip); for (size_t i = 0; i < on; i++) nfh += R.fmask[i] && !R.own[i]; }
                free(R.own); free(R.fmask);
            }
            free(X); free(Y); free(Z);
            if (ok) {
                double gmin = INFINITY, gmax = -INFINITY;
                for (size_t i = 0; i < on; i++) if (A[4][i] >= 0) { nv++; if (A[0][i] < gmin) gmin = A[0][i]; if (A[0][i] > gmax) gmax = A[0][i]; }
                if (Q->flip) for (int k = 0; k < 5; k++) for (int y = 0; y < OH / 2; y++) { float *ra = A[k] + (size_t)y * ow, *rb = A[k] + (size_t)(OH - 1 - y) * ow;
                    for (int x = 0; x < ow; x++) { const float t = ra[x]; ra[x] = rb[x]; rb[x] = t; } }
                char sn[64], dd[1500], p[1600]; snprintf(sn, sizeof sn, "ws%03d", s); snprintf(dd, sizeof dd, "%s/stripes/%s", Q->od, sn);
                if (tifxyz_write(dd, ow, OH, A[2], A[3], A[4], ostep, um, -1, "ufsm strip-flatten (whole-scroll strip: chunk SLIM blended, isometric uv grid)")) { fprintf(stderr, "strip-flatten: cannot write %s\n", dd); ok = 0; }
                snprintf(p, sizeof p, "%s/gu.tif", dd); if (ok && tiffw_write(p, ow, OH, 3, A[0], 1)) ok = 0;
                snprintf(p, sizeof p, "%s/gv.tif", dd); if (ok && tiffw_write(p, ow, OH, 3, A[1], 1)) ok = 0;
                const double vcm2 = nv * ostep * ostep * um * um * 1e-8;
                snprintf(row, sizeof row, "%s\t%d\t%d\t%d\t%.3f\t%.3f\t%.3f\t%.0f\t%.0f\t%d\t%d\n", sn, oc0, ow, OH, oc0 * ostep * um * 1e-4, (ow - 1) * ostep * um * 1e-4, vcm2, gmin, gmax,
                         Q->nseg > 0 && nv ? seg_wrap(Q->segs, Q->nseg, gmin) : -1, Q->nseg > 0 && nv ? seg_wrap(Q->segs, Q->nseg, gmax) : -1);
                if (ok) fprintf(stderr, "strip-flatten: stripe %s: %lld flipped triangles left out, %lld holes they leave (px; render --fill-grid bridges them: flag >= 100)\n", sn, nfl, nfh);
                if (ok) fprintf(stderr, "strip-flatten: stripe %s %d x %d (u %.1f..%.1f cm), %.2f cm2 valid, strip columns %.0f..%.0f, %.1fs\n", sn, ow, OH, oc0 * ostep * um * 1e-4, (oc0 + ow - 1) * ostep * um * 1e-4, vcm2, gmin, gmax, snow() - ts);
            }
            for (int k = 0; k < 5; k++) free(A[k]);
            if (!ok) atomic_store(&Q->fail, 1);
        }
        pthread_mutex_lock(&Q->mu);
        while (Q->commit != s) pthread_cond_wait(&Q->cv, &Q->mu);
        if (*row && Q->sf) { fputs(row, Q->sf); fflush(Q->sf); }
        Q->nval += nv; Q->nflip += nfl; Q->nfhole += nfh; Q->commit = s + 1; pthread_cond_broadcast(&Q->cv);
        pthread_mutex_unlock(&Q->mu);
    }
    return nullptr;
}

int cmd_strip_flatten(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: ufsm strip-flatten <strip-dir> [--out DIR] [--decim D] [--stride S] [--iters 30] [--cg 200] [--threads 16] [--ostep S] [--stripe-px 60000] [--px-scale 1] [--flip-rows 1] [--max-edge 3] [--nomesh-max 0.001] [--blend cos2|hat] [--reuse 1] [--gpu 1] [--jobs J] [--stripe-jobs 3] [--chunks J0,J1] [--tol 1e-5 (CG relative tolerance)] [--verbose 0] [--fib FIELD.f32 --fib-w W (the fibre term, CPU; strip-fibdir)]\n"); return 2; }
    const char *sd = argv[2]; char od[1400]; snprintf(od, sizeof od, "%s", sopt(argc, argv, "--out", "")); if (!*od) snprintf(od, sizeof od, "%s/flat", sd);
    sflat F; memset(&F, 0, sizeof F);
    if (st_open(sd, &F.S)) return 1;
    F.w = F.S.w; F.h = F.S.h; F.step = F.S.step; F.D = opt_atoi("--decim", sopt(argc, argv, "--decim", "1")); if (F.D < 1) F.D = 1;
    F.max_edge = opt_atof("--max-edge", sopt(argc, argv, "--max-edge", "3"));
    F.fib_w = opt_atof("--fib-w", sopt(argc, argv, "--fib-w", "0"));
    if (sopt(argc, argv, "--fib", nullptr)) {   /* the fibre field (ufsm strip-fibdir) */
        const size_t nf = (size_t)F.w * F.h * 3; float *fb = malloc(nf * 4); FILE *ff = fopen(sopt(argc, argv, "--fib", ""), "rb");
        if (!fb || !ff || fread(fb, 4, nf, ff) != nf || fgetc(ff) != EOF) { fprintf(stderr, "strip-flatten: --fib %s is not a %d x %d x 3 float32 field of this strip\n", sopt(argc, argv, "--fib", ""), F.w, F.h); return 1; }
        fclose(ff); F.fib = fb;
        if (F.fib_w > 0) fprintf(stderr, "strip-flatten: the fibre term on (--fib-w %g): SLIM on the CPU (the GPU solver has no term)\n", F.fib_w);
    } else if (F.fib_w > 0) { fprintf(stderr, "strip-flatten: --fib-w needs --fib FILE\n"); return 2; }
    const int nth = ufsm_threads(opt_atoi("--threads", sopt(argc, argv, "--threads", "0")), 16);
    int S = opt_atoi("--stride", sopt(argc, argv, "--stride", "0")); if (S <= 0) S = F.h / 2; S = S / F.D * F.D; if (S < 4 * F.D) S = 4 * F.D; F.Sst = S;
    F.lw = (F.w - 1) / F.D + 1; F.lh = (F.h - 1) / F.D + 1;
    const double um = F.S.um, ostep = opt_atof("--ostep", sopt(argc, argv, "--ostep", "0")) > 0 ? opt_atof("--ostep", sopt(argc, argv, "--ostep", "0")) : F.step;
    const double pxs = opt_atof("--px-scale", sopt(argc, argv, "--px-scale", "1")); const int stripe_px = opt_atoi("--stripe-px", sopt(argc, argv, "--stripe-px", "60000")), flip = opt_atoi("--flip-rows", sopt(argc, argv, "--flip-rows", "0"));
    char cmd[1500], p[1600]; snprintf(cmd, sizeof cmd, "mkdir -p '%s/stripes'", od); if (system(cmd)) return 1;
    st_seg *segs = nullptr; const int nseg = st_segs(sd, &segs);
    const double t0 = snow();
    fprintf(stderr, "strip-flatten: %s %d x %d step %g (%g um), lattice every %d -> %d x %d, chunks of %d columns every %d\n", F.S.path, F.w, F.h, F.step, um, F.D, F.lw, F.lh, 2 * S, S);
    /* 1. the frame U(c) */
    F.U = malloc(((size_t)F.w + 1) * 8); float *med = malloc((size_t)F.w * 4);
    const int band = 8192;
    for (int c0 = 0; c0 < F.w - 1; c0 += band) {
        const int nc = c0 + band + 1 < F.w ? band + 1 : F.w - c0; const size_t n = (size_t)nc * F.h;
        float *X = malloc(n * 4), *Y = malloc(n * 4), *Z = malloc(n * 4);
        if (!X || !Y || !Z || st_read(&F.S, c0, nc, nth, X, Y, Z)) { fprintf(stderr, "strip-flatten: read failed\n"); return 1; }
        cpj J = {X, Y, Z, nc, F.h, med + c0}; spfor(nc - 1, nth, k_colpitch, &J);
        free(X); free(Y); free(Z);
    }
    { long long nb = 0; F.U[0] = 0; for (int c = 0; c + 1 < F.w; c++) { double d = med[c]; if (!isfinite(d) || !(d > 0)) { d = 0.02 * F.step; nb++; }   /* (no surface between them: a gap of 0.02 step, so empty runs of spurious outer wraps take no length) */ else if (d > 3 * F.step) d = 3 * F.step; F.U[c + 1] = F.U[c] + d; }
      fprintf(stderr, "strip-flatten: frame: length %.2f cm (%lld column pairs without data, 0.02 step each), %.1fs\n", F.U[F.w - 1] * um * 1e-4, nb, snow() - t0); }
    free(med);
    /* 2. chunks */
    int nomesh_all = 0;   /* chunks without a mesh (a --reuse run: 0, not recomputed) */
    const size_t ln = (size_t)F.lw * F.lh;
    F.du = calloc(ln, 4); F.dv = calloc(ln, 4); F.wt = calloc(ln, 4);
    if (!F.du || !F.dv || !F.wt) { fprintf(stderr, "strip-flatten: out of memory for the lattice\n"); return 1; }
    char lp[1600]; snprintf(lp, sizeof lp, "%s/lattice.f32", od);
    int reused = 0;
    if (opt_atoi("--reuse", sopt(argc, argv, "--reuse", "0"))) {   /* the chunks' blended lattice of an earlier run (output stage only) */
        FILE *f = fopen(lp, "rb");
        if (f && fread(F.du, 4, ln, f) == ln && fread(F.dv, 4, ln, f) == ln && fread(F.wt, 4, ln, f) == ln) reused = 1;
        if (f) fclose(f);
        fprintf(stderr, "strip-flatten: %s %s\n", lp, reused ? "reused" : "not readable: recomputing");
    }
    const int nchunk = (F.w - 1 + S - 1) / S + 1;
    int j0 = 0, j1 = nchunk - 1; sscanf(sopt(argc, argv, "--chunks", ""), "%d,%d", &j0, &j1);   /* (a benchmark: only these chunks, stats over their span) */
    if (j0 < 0) j0 = 0;
    if (j1 > nchunk - 1) j1 = nchunk - 1;
    const int sub = j0 > 0 || j1 < nchunk - 1;
    snprintf(p, sizeof p, "%s/chunks.tsv", od); FILE *cf = reused ? nullptr : fopen(p, "w");
    if (cf) fprintf(cf, "chunk\tcol0\tncols\tverts\ttris\tbefore_aniso_p50\tbefore_aniso_p95\tafter_aniso_p50\tafter_aniso_p95\tflips\tseconds\n");
    if (!reused) {
        /* chunks on --jobs workers (each --threads / jobs CPU threads; with --gpu 1 the SLIM iterations on device worker % devices), blended
           into the lattice strictly in chunk order: the sums are the same whatever the job count */
        const int ngpu = opt_atoi("--gpu", sopt(argc, argv, "--gpu", "1")) ? flat_gpu_devices() : 0;
        if (sopt(argc, argv, "--cg-fp32", nullptr)) setenv("UFSM_FLAT_CG_FP32", sopt(argc, argv, "--cg-fp32", "1"), 1);   /* (flat_opts_default reads it; 0: fp64) */
        int jobs = opt_atoi("--jobs", sopt(argc, argv, "--jobs", "0"));
        /* default with GPUs: 3 per GPU or one per 3 threads, the larger (a job's chunk prep and blend are CPU work: the GPU sat at
           11-13% with 3 jobs; 0490B desk 120 chunks at 20 threads: 3 jobs 151-158 s, 6 jobs 96-134 s, 12 jobs 113-121 s; same files) */
        if (jobs <= 0) jobs = ngpu > 0 ? (3 * ngpu > nth / 3 ? 3 * ngpu : nth / 3) : 1;
        if (jobs > 64) jobs = 64;
        if (jobs > j1 - j0 + 1) jobs = j1 - j0 + 1 > 0 ? j1 - j0 + 1 : 1;
        sf_ctx X = {&F, nchunk, S, nth / jobs > 0 ? nth / jobs : 1, ngpu, opt_atoi("--iters", sopt(argc, argv, "--iters", "30")), opt_atoi("--cg", sopt(argc, argv, "--cg", "200")),
                    opt_atoi("--verbose", sopt(argc, argv, "--verbose", "0")), opt_atof("--tol", sopt(argc, argv, "--tol", "1e-5")), cf, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, j0, j0, 0, j1};
        atomic_store(&X.next, j0);
        const double nomesh_max = opt_atof("--nomesh-max", sopt(argc, argv, "--nomesh-max", "0.001"));   /* the share of the strip's valid vertices full-size no-mesh chunks may hold */
        { const char *bl = sopt(argc, argv, "--blend", "cos2"); X.hat = !strcmp(bl, "hat"); if (!X.hat && strcmp(bl, "cos2")) { fprintf(stderr, "strip-flatten: --blend cos2 | hat\n"); return 2; } }
        fprintf(stderr, "strip-flatten: chunks %d..%d on %d jobs x %d threads, SLIM on %s\n", j0, j1, jobs, X.nth, ngpu ? "the GPU" : "the CPU");
        pthread_t th[64]; sf_warg wa[64];
        for (int k = 0; k < jobs; k++) { wa[k] = (sf_warg){&X, k}; pthread_create(&th[k], nullptr, sf_worker, &wa[k]); }
        for (int k = 0; k < jobs; k++) pthread_join(th[k], nullptr);
        nomesh_all = atomic_load(&X.nomesh);
        if (atomic_load(&X.fail)) { fprintf(stderr, "strip-flatten: FAILED: read failed\n"); return 1; }
        if (atomic_load(&X.nomesh_full)) {
            const size_t dr = atomic_load(&X.nval_dropped), se = atomic_load(&X.nval_seen); const double fr = se ? (double)dr / se : 1;
            if (fr > nomesh_max) { fprintf(stderr, "strip-flatten: FAILED: full-size chunks without a mesh (above) hold %zu of %zu valid vertices (%.4f %% > --nomesh-max %.4g %%)\n", dr, se, 100 * fr, 100 * nomesh_max); return 1; }
            UFSM_DEFAULTED("strip-flatten: %d full-size chunks without a mesh, %zu of %zu valid vertices (%.4f %% <= --nomesh-max %.4g %%): their columns from the neighbouring chunks",
                           atomic_load(&X.nomesh_full), dr, se, 100 * fr, 100 * nomesh_max);
        }
    }
    if (cf) fclose(cf);
    if (!reused) {
        for (size_t i = 0; i < ln; i++) if (F.wt[i] > 1e-6f) { F.du[i] /= F.wt[i]; F.dv[i] /= F.wt[i]; F.wt[i] = 1; } else { F.du[i] = F.dv[i] = 0; F.wt[i] = 0; }
        FILE *f = fopen(lp, "wb"); if (!f || fwrite(F.du, 4, ln, f) != ln || fwrite(F.dv, 4, ln, f) != ln || fwrite(F.wt, 4, ln, f) != ln) fprintf(stderr, "strip-flatten: cannot write %s\n", lp);
        if (f) fclose(f);
    }
    fprintf(stderr, "strip-flatten: chunks done, %.1fs\n", snow() - t0);
    /* 3. distortion (frame T and the result) on the lattice mesh, per segment of S columns; the uv extent per lattice column */
    const int segl = S / F.D; const int nsg = (F.lw + segl - 1) / segl;
    dstat *before = calloc(1, sizeof(dstat)), *after = calloc(1, sizeof(dstat)), *sg = calloc((size_t)nsg, sizeof(dstat));
    float *cumin = malloc((size_t)F.lw * 4), *cumax = malloc((size_t)F.lw * 4); double umin = INFINITY, umax = -INFINITY, vmin = INFINITY, vmax = -INFINITY;
    for (int j = 0; j < F.lw; j++) {
        float lo = INFINITY, hi = -INFINITY;
        for (int i = 0; i < F.lh; i++) { const size_t li = (size_t)i * F.lw + j; if (!(F.wt[li] > 0)) continue;
            const double u = T_u(&F, j * F.D) + F.du[li], v = T_v(&F, i * F.D) + F.dv[li]; if (u < lo) lo = (float)u; if (u > hi) hi = (float)u; if (v < vmin) vmin = v; if (v > vmax) vmax = v; }
        cumin[j] = lo; cumax[j] = hi; if (lo < umin) umin = lo; if (hi > umax) umax = hi;
    }
    {
        const int lband = 4096;   /* lattice columns per read */
        const int la0 = sub ? (j0 * S - S > 0 ? (j0 * S - S) / F.D : 0) : 0, la1 = sub ? ((j1 * S + S) / F.D < F.lw - 1 ? (j1 * S + S) / F.D : F.lw - 1) : F.lw - 1;
        for (int l0 = la0; l0 < la1; l0 += lband) {
            const int l1 = l0 + lband < la1 ? l0 + lband : la1, c0 = l0 * F.D, c1 = (l1 * F.D < F.w - 1 ? l1 * F.D : F.w - 1), nc = c1 - c0 + 1;
            const size_t n = (size_t)nc * F.h; float *X = malloc(n * 4), *Y = malloc(n * 4), *Z = malloc(n * 4);
            if (!X || !Y || !Z || st_read(&F.S, c0, nc, nth, X, Y, Z)) { fprintf(stderr, "strip-flatten: read failed\n"); return 1; }
            lattice_stats(&F, X, Y, Z, c0, nc, l0, l1, before, after, sg, segl);
            free(X); free(Y); free(Z);
        }
    }
    const double L_cm = (umax - umin) * um * 1e-4, H_cm = (vmax - vmin) * um * 1e-4, A_cm2 = after->area * um * um * 1e-8;
    printf("strip-flatten: strip %d x %d step %g, flattened length %.2f cm x height %.2f cm, mesh area %.2f cm2\n", F.w, F.h, F.step, L_cm, H_cm, A_cm2);
    dstat_print(stdout, "strip-flatten: frame T (arc-length columns x z) ", before);
    dstat_print(stdout, "strip-flatten: flattened (chunk SLIM + blend)", after);
    if (F.fib) printf("strip-flatten: fibre term w %g: fibres on %.4f of the area; mapped fibre |angle| from u: frame T %.3f deg, flattened %.3f deg; stretch>1.2 frame %.2f%% flattened %.2f%%\n",
                      F.fib_w, after->area > 0 ? after->farea / after->area : 0, before->farea > 0 ? before->fdev / before->farea : 0, after->farea > 0 ? after->fdev / after->farea : 0,
                      before->area > 0 ? 100 * before->s12 / before->area : 0, after->area > 0 ? 100 * after->s12 / after->area : 0);
    fflush(stdout);
    if (sub) { printf("strip-flatten: chunks %d..%d only (lattice columns %d..%d): no stripes, %.1fs\n", j0, j1, j0 * S / F.D, j1 * S / F.D, snow() - t0);
               free(before); free(after); free(sg); free(cumin); free(cumax); free(F.U); free(F.du); free(F.dv); free(F.wt); free(segs); st_close(&F.S); return 0; }
    snprintf(p, sizeof p, "%s/segments.tsv", od); FILE *gf = fopen(p, "w");
    if (gf) {
        fprintf(gf, "seg\tcol0\tcol1\tu_cm\twrap0\twrap1\tarea_cm2\taniso_p50\taniso_p95\tflips\n");
        for (int s = 0; s < nsg; s++) {
            const int c0 = s * segl * F.D, c1 = ((s + 1) * segl * F.D < F.w ? (s + 1) * segl * F.D : F.w) - 1;
            fprintf(gf, "%d\t%d\t%d\t%.2f\t%d\t%d\t%.3f\t%.4f\t%.4f\t%lld\n", s, c0, c1, (T_u(&F, c0) - umin) * um * 1e-4, nseg > 0 ? seg_wrap(segs, nseg, c0) : -1, nseg > 0 ? seg_wrap(segs, nseg, c1) : -1,
                    sg[s].area * um * um * 1e-8, dstat_q(&sg[s], 0.5), dstat_q(&sg[s], 0.95), sg[s].flips);
        }
        fclose(gf);
    }
    /* 4. stripes on an isometric grid */
    const double gs = ostep * pxs; int SW = (int)floor((stripe_px - 1) / gs) + 1; if (SW < 16) SW = 16;
    const int OW = (int)floor((umax - umin) / ostep) + 1, OH = (int)floor((vmax - vmin) / ostep) + 1;
    const int nstripe = OW <= SW ? 1 : (OW - 1 + SW - 2) / (SW - 1);
    snprintf(p, sizeof p, "%s/stripes.tsv", od); FILE *sf = fopen(p, "w");
    if (sf) fprintf(sf, "stripe\tout_col0\tout_cols\tout_rows\tu0_cm\tlength_cm\tvalid_cm2\tsrc_col0\tsrc_col1\twrap0\twrap1\n");
    long long nval_all = 0, nflip_all = 0, nfhole_all = 0;
    {   /* stripes on --stripe-jobs workers (each --threads / jobs threads), stripes.tsv rows in stripe order: the same files */
        int sj = opt_atoi("--stripe-jobs", sopt(argc, argv, "--stripe-jobs", "3")); if (sj < 1) sj = 1;
        if (sj > nstripe) sj = nstripe > 0 ? nstripe : 1;
        if (sj > 64) sj = 64;
        ss_ctx Q = {&F, od, sf, segs, nseg, SW, OW, OH, nstripe, nth / sj > 0 ? nth / sj : 1, flip, umin, vmin, ostep, um, cumin, cumax,
                    PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0, 0, 0};
        pthread_t th[64];
        for (int k = 0; k < sj; k++) pthread_create(&th[k], nullptr, ss_worker, &Q);
        for (int k = 0; k < sj; k++) pthread_join(th[k], nullptr);
        if (atomic_load(&Q.fail)) { fprintf(stderr, "strip-flatten: stripe output failed\n"); return 1; }
        nval_all = Q.nval; nflip_all = Q.nflip; nfhole_all = Q.nfhole;
    }
    if (sf) fclose(sf);
    printf("strip-flatten: %d stripes of <= %d columns (%d px at render --scale %g), output grid %d x %d step %g, valid area %.2f cm2, %.1fs\n",
           nstripe, SW, render_out_px(SW, gs), pxs, OW, OH, ostep, nval_all * ostep * ostep * um * um * 1e-8, snow() - t0);
    printf("strip-flatten: holes from failures: %d chunks without a mesh; %lld flipped triangles left out of the raster, leaving %lld px holes (%.4f of the valid "
           "area; render --fill-grid bridges them as flag >= 100, strip-mosaic hatches / tints them)\n", nomesh_all, nflip_all, nfhole_all, nval_all ? (double)nfhole_all / nval_all : 0.0);
    snprintf(p, sizeof p, "%s/flatten.txt", od); FILE *ff = fopen(p, "w");
    if (ff) {
        fprintf(ff, "strip %d x %d step %g um %g decim %d stride %d\nlength_cm %.3f height_cm %.3f mesh_area_cm2 %.3f output %d x %d step %g valid_cm2 %.3f stripes %d flip_rows %d px_scale %g\n",
                F.w, F.h, F.step, um, F.D, S, L_cm, H_cm, A_cm2, OW, OH, ostep, nval_all * ostep * ostep * um * um * 1e-8, nstripe, flip, pxs);
        dstat_print(ff, "frame T", before); dstat_print(ff, "flattened", after);
        fprintf(ff, "failures: nomesh_chunks %d raster_flipped_tris %lld flip_hole_px %lld\n", nomesh_all, nflip_all, nfhole_all); fclose(ff);
    }
    snprintf(p, sizeof p, "%s/flat.json", od); ff = fopen(p, "w");   /* (ufsm strip-mosaic reads it) */
    if (ff) { fprintf(ff, "{\"um\": %.9g, \"ostep\": %.9g, \"px_scale\": %.9g, \"flip_rows\": %d, \"stripes\": %d, \"length_cm\": %.4f, \"height_cm\": %.4f, \"decim\": %d, \"stride\": %d, "
                  "\"aniso_p50\": %.4f, \"aniso_p95\": %.4f, \"frame_aniso_p50\": %.4f, \"frame_aniso_p95\": %.4f, \"flips\": %lld, \"nomesh_chunks\": %d, "
                  "\"raster_flipped_tris\": %lld, \"flip_hole_px\": %lld}\n",
                  um, ostep, pxs, flip, nstripe, L_cm, H_cm, F.D, S, dstat_q(after, 0.5), dstat_q(after, 0.95), dstat_q(before, 0.5), dstat_q(before, 0.95), after->flips,
                  nomesh_all, nflip_all, nfhole_all); fclose(ff); }
    free(before); free(after); free(sg); free(cumin); free(cumax); free(F.U); free(F.du); free(F.dv); free(F.wt); free(segs); st_close(&F.S);
    return 0;
}

/* ======================= ufsm strip-mosaic ======================= */
/* Every stripe is decoded once and worked on by --threads threads at a time (TIFF strips, mask rows, pixel row bands), --stripe-jobs
   stripes in flight; every accumulated quantity is an integer (counts, sums of 8-bit values), so the band / stripe order cannot change
   a bit of the output: the files are the same as the one-thread run's. One pass can write two mosaics (grey + --papyrus-dir). */
typedef struct { char name[64]; int ow, oh, gw, gh; double u0cm, gs; long long src0, src1; } ms_stripe;
static void hist_q(const double *h, double lo, double hi, int *a, int *b) {
    double t = 0; for (int k = 0; k < 256; k++) t += h[k]; double c = 0; *a = 0; *b = 255;
    for (int k = 0; k < 256; k++) { c += h[k]; if (c < lo * t) *a = k + 1; if (c >= hi * t) { *b = k; break; } }
    if (*b <= *a) *b = *a + 1;
}
static inline uint8_t stretch(int v, int a, int b) { const int o = (v - a) * 255 / (b - a); return (uint8_t)(o < 0 ? 0 : o > 255 ? 255 : o); }
/* fn(u, i) for i in [0, n) on nt threads (the caller is one of them) */
typedef struct { void (*fn)(void *, int); void *u; int n; _Atomic int next; } ms_pf;
static void *ms_pf_run(void *a) { ms_pf *P = a; for (int i; (i = atomic_fetch_add(&P->next, 1)) < P->n;) P->fn(P->u, i); return nullptr; }
static void ms_parfor(int nt, int n, void (*fn)(void *, int), void *u) {
    if (nt > n) nt = n;
    if (nt > 64) nt = 64;
    if (nt <= 1) { for (int i = 0; i < n; i++) fn(u, i); return; }
    ms_pf P = {.fn = fn, .u = u, .n = n}; atomic_init(&P.next, 0); pthread_t th[64]; int nc = 0;
    for (int t = 1; t < nt; t++) if (!pthread_create(&th[nc], nullptr, ms_pf_run, &P)) nc++;
    ms_pf_run(&P); for (int t = 0; t < nc; t++) pthread_join(th[t], nullptr);
}
/* a single-sample TIFF (bits 8, or float 32 when f32) decoded strip-parallel from a mapped file (the same bytes as img_read_u8 /
   img_read_f32; tiled files and .sfc-backed wraps through those) */
typedef struct { const tiff *t; uint8_t *out; size_t rowb; int rps; _Atomic int fail; } ms_tr;
static void ms_tr_strip(void *u, int si) {
    ms_tr *R = u; uint8_t *scr = nullptr; size_t cap = 0;
    if (tiff_read_strip(R->t, 0, si, R->out + (size_t)si * R->rps * R->rowb, &scr, &cap)) atomic_store(&R->fail, 1);
    free(scr);
}
static void *ms_read(const char *path, int f32, int nt, int *w, int *h) {
    if (f32 && access(path, F_OK)) return img_read_f32(path, w, h);
    tiff *t = tiff_open_lazy(path); tiff_page pg; int rps, nst;
    if (!t) return nullptr;
    if (tiff_page_info(t, 0, &pg) || pg.spp != 1 || (f32 ? pg.fmt != 3 || pg.bits != 32 : pg.bits != 8)) { tiff_close(t); return nullptr; }
    const size_t bps = f32 ? 4 : 1; uint8_t *d = malloc((size_t)pg.w * pg.h * bps); int rc = !d;
    if (!rc && tiff_strip_rows(t, 0, &rps, &nst)) rc = tiff_read_page(t, 0, d);   /* tiled */
    else if (!rc) { ms_tr R = {.t = t, .out = d, .rowb = (size_t)pg.w * bps, .rps = rps}; atomic_init(&R.fail, 0);
                    if ((long long)rps * nst < pg.h) rc = 1; else { ms_parfor(nt, nst, ms_tr_strip, &R); rc = atomic_load(&R.fail); } }
    tiff_close(t);
    if (rc) { free(d); return nullptr; }
    *w = pg.w; *h = pg.h; return d;
}
/* the stripe's valid mask at pixel resolution (a grid cell with 4 valid corners, as render) from the flat stripe's z grid; --fill-maps:
   pixels render --fill rendered (flag < RFILL_NONE: on the surface, filled along the normal, in a bridged grid hole, inpainted) join
   it, so the bridged grid holes show in the mosaic. Mask 2: a filled pixel (flag >= RFILL_GRID: grid-bridged incl. the holes that
   flipped flattening triangles leave, or inpainted RFILL_INPAINT) -- no real surface was seen there: the stripe images hatch it, the
   overview / long strip tint cells magenta by their filled share (unroll audit 11-14 #6 / #7) */
typedef struct { const float *Z; uint8_t *cv, *m; const uint8_t *fl; const int *cidx; int w, h, ow, oh, br; double gs; } ms_mk;
static void ms_mk_cells(void *u, int r) {   /* grid row r: cell (r, c) valid */
    const ms_mk *K = u; const float *a = K->Z + (size_t)r * K->w, *b = a + K->w; uint8_t *o = K->cv + (size_t)r * (K->w - 1);
    for (int c = 0; c < K->w - 1; c++) o[c] = a[c] >= 0 && a[c + 1] >= 0 && b[c] >= 0 && b[c + 1] >= 0;
}
static void ms_mk_rows(void *u, int b) {
    const ms_mk *K = u; const int y1 = (b + 1) * K->br < K->oh ? (b + 1) * K->br : K->oh;
    for (int y = b * K->br; y < y1; y++) {
        int r = (int)(y / K->gs); if (r > K->h - 2) r = K->h - 2;
        const uint8_t *c = K->cv + (size_t)r * (K->w - 1); uint8_t *o = K->m + (size_t)y * K->ow;
        for (int x = 0; x < K->ow; x++) o[x] = c[K->cidx[x]];
        if (K->fl) { const uint8_t *f = K->fl + (size_t)y * K->ow;   /* 2: filled, not seen (a bridged grid hole + RFILL_GRID, inpainted RFILL_INPAINT) */
                     for (int x = 0; x < K->ow; x++) if (f[x] < RFILL_NONE) o[x] = f[x] >= RFILL_GRID ? 2 : 1; }
    }
}
static uint8_t *ms_mask(const char *dir, const char *fillp, int ow, int oh, double gs, int nt) {
    char p[1500]; snprintf(p, sizeof p, "%s/z.tif", dir); int w, h; float *Z = ms_read(p, 1, nt, &w, &h); if (!Z) return nullptr;
    uint8_t *fl = nullptr; int fw, fh;
    if (fillp && (fl = ms_read(fillp, 0, nt, &fw, &fh)) && (fw != ow || fh != oh)) { free(fl); fl = nullptr; }
    uint8_t *m = malloc((size_t)ow * oh), *cv = malloc((size_t)(w - 1) * (h - 1)); int *cidx = malloc((size_t)ow * sizeof *cidx);
    if (m && cv && cidx) {
        for (int x = 0; x < ow; x++) { int c = (int)(x / gs); if (c > w - 2) c = w - 2; cidx[x] = c; }
        ms_mk K = {.Z = Z, .cv = cv, .m = m, .fl = fl, .cidx = cidx, .w = w, .h = h, .ow = ow, .oh = oh, .br = 64, .gs = gs};
        ms_parfor(nt, h - 1, ms_mk_cells, &K); ms_parfor(nt, (oh + K.br - 1) / K.br, ms_mk_rows, &K);
    } else { free(m); m = nullptr; }
    free(Z); free(fl); free(cv); free(cidx); return m;
}
/* one mosaic: the grey one (CT band over ink band) or, pgain > 0, the papyrus look (img_pap_rgb; CT 0 is off the papyrus) */
typedef struct {
    const char *od; float pgain; int pbg, pbg_raw, ovpx;   /* pbg_raw: --papyrus-bg as given (the stripe JPEGs), pbg clamped (overview, long strip) */
    int ds, ovw, bandh, rowh; double *ovs; float *ovn, *ovf; double *lsum; float *lcnt, *lfil;   /* ovf / lfil: filled pixels (mask 2) per cell */
    uint8_t *plut;   /* pgain > 0: (ct << 8 | ink) -> RGB of the stretched pair, bg where the CT is 0 */
} ms_out;
typedef struct {
    ms_stripe *st; int ns; const char *rd, *fd, *fmd; double gs; double hc[256], hi[256];   /* fmd: --fill-maps DIR or nullptr */
    int ca, cb, ia, ib, ctl, q, wstripes, nin, prof; double pxum; const st_seg *segs; int nseg;
    int rows; long long rowlen; int lds, lw, lh, tpx; long long ntile; double *tv, *tp; long long *tw0, *tw1;
    int wmin, nwr; double *wv, *wp, vtot, ptot, ftot;   /* ftot: filled pixels (mask 2) among the vtot valid */
    int nout; ms_out out[2]; uint8_t sc[256], si[256];
    int wait, rm;   /* --wait-renders: a stripe is taken when <render-dir>/<stripe>.done exists; --rm-renders: its two TIFFs deleted after use */
    pthread_mutex_t mu; _Atomic int next, fail, miss;   /* miss: stripes without their renders (a gap in the mosaic) */
} ms_ctx;
static char *ms_fillpath(const ms_ctx *C, const char *name, char *p, size_t n) { if (!C->fmd) return nullptr; snprintf(p, n, "%s/%s_fill.tif", C->fmd, name); return p; }
/* pass 1: histograms of the valid pixels, row bands */
typedef struct { ms_ctx *C; const uint8_t *ct, *ink, *m; size_t n; } ms_hj;
static void ms_hist_band(void *u, int b) {
    ms_hj *J = u; const size_t i0 = (size_t)b << 22, i1 = i0 + (1 << 22) < J->n ? i0 + (1 << 22) : J->n; long long hc[256] = {0}, hi[256] = {0};
    for (size_t i = i0; i < i1; i++) if (J->m[i]) { hc[J->ct[i]]++; hi[J->ink[i]]++; }
    pthread_mutex_lock(&J->C->mu); for (int k = 0; k < 256; k++) { J->C->hc[k] += (double)hc[k]; J->C->hi[k] += (double)hi[k]; } pthread_mutex_unlock(&J->C->mu);
}
static void *ms_pass1(void *arg) {
    ms_ctx *C = arg; char p[1600], fp[1600];
    for (int s; (s = atomic_fetch_add(&C->next, 1)) < C->ns;) {
        ms_stripe *S = &C->st[s];
        int w1, h1, w2, h2; snprintf(p, sizeof p, "%s/%s_ct.tif", C->rd, S->name); uint8_t *ct = ms_read(p, 0, C->nin, &w1, &h1);
        snprintf(p, sizeof p, "%s/%s.tif", C->rd, S->name); uint8_t *ink = ms_read(p, 0, C->nin, &w2, &h2);
        if (!ct || !ink || w1 != w2 || h1 != h2) { fprintf(stderr, "strip-mosaic: missing renders for %s\n", S->name); atomic_fetch_add(&C->miss, 1); free(ct); free(ink); S->ow = 0; continue; }
        snprintf(p, sizeof p, "%s/stripes/%s", C->fd, S->name); uint8_t *m = ms_mask(p, ms_fillpath(C, S->name, fp, sizeof fp), w1, h1, C->gs, C->nin);
        if (m) { ms_hj J = {C, ct, ink, m, (size_t)w1 * h1}; ms_parfor(C->nin, (int)((J.n + (1 << 22) - 1) >> 22), ms_hist_band, &J); }
        S->ow = w1; S->oh = h1; free(ct); free(ink); free(m);
    }
    return nullptr;
}
/* pass 2 on one stripe: per-column keys (overview cell, long-strip column, tile, grid column), then row bands with private sums
   over their own cells, merged under the lock */
typedef struct {
    ms_ctx *C; const uint8_t *ct, *ink, *m; const float *gu; int w, h, uw, uh, xs, br;
    int *kov[2], *lrel, *trel, *gcol; long long ka[2], la, ta; int nk[2], nl, nt;
} ms_sj;
static void ms_band(void *u, int b) {
    const ms_sj *J = u; ms_ctx *C = J->C; const int w = J->w, h = J->h, y0 = b * J->br, y1 = y0 + J->br < h ? y0 + J->br : h, no = C->nout;
    int oy0[2], noy[2]; long long *os[2] = {0}, *ls[2] = {0}; int *on[2] = {0}, *lc[2] = {0}, *of[2] = {0}, *lf[2] = {0};
    const int ly0 = y0 / C->lds, nly = (y1 - 1) / C->lds - ly0 + 1;
    for (int o = 0; o < no; o++) {
        oy0[o] = y0 / C->out[o].ds; noy[o] = (y1 - 1) / C->out[o].ds - oy0[o] + 1;
        os[o] = calloc((size_t)J->nk[o] * noy[o] * 2, 8); on[o] = calloc((size_t)J->nk[o] * noy[o], 4); of[o] = calloc((size_t)J->nk[o] * noy[o], 4);
        ls[o] = calloc((size_t)J->nl * nly * 2, 8); lc[o] = calloc((size_t)J->nl * nly, 4); lf[o] = calloc((size_t)J->nl * nly, 4);
    }
    long long *tvc = calloc((size_t)J->nt * 2, 8), *tpc = tvc + J->nt, *tw = malloc((size_t)J->nt * 2 * 8), *wvc = calloc((size_t)C->nwr * 2 + 2, 8), *wpc = wvc + C->nwr + 1, vt = 0, pt = 0, ft = 0;
    for (int t = 0; t < J->nt; t++) { tw[2 * t] = 1 << 30; tw[2 * t + 1] = -(1 << 30); }
    uint8_t *vm = malloc((size_t)w + 2); int *wrow = malloc((size_t)J->uw * sizeof *wrow), cgr = -1;
    vm[0] = vm[w + 1] = 0;   /* (the 3x3 max: zero pads the row ends, as values are >= 0) */
    for (int y = y0; y < y1; y++) {
        const uint8_t *cr = J->ct + (size_t)y * w, *up = y > 0 ? cr - w : cr, *dn = y < h - 1 ? cr + w : cr, *mr = J->m + (size_t)y * w, *ir = J->ink + (size_t)y * w;
        int any = 0; for (int x = J->xs; x < w; x++) any |= mr[x];
        if (!any) continue;
        for (int x = 0; x < w; x++) { uint8_t v = up[x] > cr[x] ? up[x] : cr[x]; vm[x + 1] = dn[x] > v ? dn[x] : v; }
        int gr = (int)(y / C->gs); if (gr > J->uh - 1) gr = J->uh - 1;
        if (C->nseg > 0 && gr != cgr) { const float *g = J->gu + (size_t)gr * J->uw; for (int c = 0; c < J->uw; c++) wrow[c] = g[c] >= 0 ? seg_wrap(C->segs, C->nseg, g[c]) : INT32_MIN; cgr = gr; }
        int oyr[2] = {0, 0}; for (int o = 0; o < no; o++) oyr[o] = y / C->out[o].ds - oy0[o];
        const int ly = y / C->lds, lyr = ly - ly0, lok = ly < C->lh;
        for (int x = J->xs; x < w; x++) {
            if (!mr[x]) continue;
            int mx = vm[x] > vm[x + 1] ? vm[x] : vm[x + 1]; if (vm[x + 2] > mx) mx = vm[x + 2];
            const int pap = mx >= C->ctl, t = J->trel[x]; tvc[t]++; tpc[t] += pap; vt++; pt += pap; ft += mr[x] == 2;
            if (C->nseg > 0) { const int wr = wrow[J->gcol[x]];
                if (wr != INT32_MIN) { if (wr < tw[2 * t]) tw[2 * t] = wr; if (wr > tw[2 * t + 1]) tw[2 * t + 1] = wr; wvc[wr - C->wmin]++; wpc[wr - C->wmin] += pap; } }
            const int c = cr[x], k = ir[x], sc = C->sc[c], si = C->si[k], lx = J->lrel[x];
            for (int o = 0; o < no; o++) {
                if (C->out[o].pgain > 0 && !c) continue;   /* --papyrus: CT 0 stays out of the overview means (shown as bg) */
                const int kk = J->kov[o][x];
                const int fil = mr[x] == 2;
                if (kk >= 0) { const size_t a = (size_t)kk * noy[o] + oyr[o]; os[o][2 * a] += sc; os[o][2 * a + 1] += si; on[o][a]++; of[o][a] += fil; }
                if (lx >= 0 && lok) { const size_t a = (size_t)lx * nly + lyr; ls[o][2 * a] += sc; ls[o][2 * a + 1] += si; lc[o][a]++; lf[o][a] += fil; }
            }
        }
    }
    pthread_mutex_lock(&C->mu);
    for (int o = 0; o < no; o++) { const ms_out *O = &C->out[o];
        for (int k = 0; k < J->nk[o]; k++) {
            const long long key = J->ka[o] + k, row = key / O->ovw, ox = key % O->ovw; if (row >= C->rows) continue;
            for (int r = 0; r < noy[o]; r++) { const size_t a = (size_t)k * noy[o] + r; if (!on[o][a]) continue;
                const size_t g = (size_t)(row * O->rowh + oy0[o] + r) * O->ovw + ox, g2 = (size_t)(row * O->rowh + O->bandh + oy0[o] + r) * O->ovw + ox;
                O->ovs[g] += (double)os[o][2 * a]; O->ovn[g] += (float)on[o][a]; O->ovs[g2] += (double)os[o][2 * a + 1]; O->ovn[g2] += (float)on[o][a];
                O->ovf[g] += (float)of[o][a]; O->ovf[g2] += (float)of[o][a]; }
        }
        for (int l = 0; l < J->nl; l++) for (int r = 0; r < nly; r++) { const size_t a = (size_t)l * nly + r; if (!lc[o][a]) continue;
            const size_t g = (size_t)(ly0 + r) * C->lw + J->la + l; O->lsum[2 * g] += (double)ls[o][2 * a]; O->lsum[2 * g + 1] += (double)ls[o][2 * a + 1]; O->lcnt[g] += (float)lc[o][a];
            O->lfil[g] += (float)lf[o][a]; }
    }
    for (int t = 0; t < J->nt; t++) { const long long g = J->ta + t; C->tv[g] += (double)tvc[t]; C->tp[g] += (double)tpc[t]; if (tw[2 * t] < C->tw0[g]) C->tw0[g] = tw[2 * t]; if (tw[2 * t + 1] > C->tw1[g]) C->tw1[g] = tw[2 * t + 1]; }
    for (int k = 0; k < C->nwr; k++) { C->wv[k] += (double)wvc[k]; C->wp[k] += (double)wpc[k]; }
    C->vtot += (double)vt; C->ptot += (double)pt; C->ftot += (double)ft;
    pthread_mutex_unlock(&C->mu);
    for (int o = 0; o < no; o++) { free(os[o]); free(on[o]); free(ls[o]); free(lc[o]); free(of[o]); free(lf[o]); }
    free(tvc); free(tw); free(wvc); free(vm); free(wrow);
}
typedef struct { int w, h; const uint8_t *ct, *ink, *m, *sc, *si, *plut; int bg; } ms_rows;
static void ms_grey_row(const ms_rows *R, int k, int y, int x0, int n, uint8_t *dst) {   /* k 0: CT, 1: ink; stretched, 0 off the surface */
    const size_t o = (size_t)y * R->w + x0;
    const uint8_t *src = (k ? R->ink : R->ct) + o, *L = k ? R->si : R->sc, *m = R->m + o;
    for (int x = 0; x < n; x++) dst[x] = m[x] == 2 && ((x0 + x + y) & 7) < 2 ? 255 : m[x] ? L[src[x]] : 0;   /* filled: white diagonal hatch */
}
static void ms_ct_row(void *u, int y, int x0, int n, uint8_t *dst) { ms_grey_row(u, 0, y, x0, n, dst); }    /* <stripe>_ct.jpg (encoder threads) */
static void ms_ink_row(void *u, int y, int x0, int n, uint8_t *dst) { ms_grey_row(u, 1, y, x0, n, dst); }   /* <stripe>_ink.jpg */
static void ms_pap_row(void *u, int y, int x0, int n, uint8_t *dst) {   /* --papyrus: the CT ramp under the ink, bg off the surface / CT 0 */
    const ms_rows *R = u; const size_t o = (size_t)y * R->w + x0; const uint8_t *c = R->ct + o, *k = R->ink + o, *m = R->m + o, bg = (uint8_t)R->bg;
    for (int x = 0; x < n; x++) { uint8_t *d = dst + 3 * x;
        if (!m[x]) { d[0] = d[1] = d[2] = bg; continue; }
        if (m[x] == 2 && ((x0 + x + y) & 7) < 2) { d[0] = 255; d[1] = 0; d[2] = 255; continue; }   /* filled: magenta diagonal hatch */
        const uint8_t *l = R->plut + 3 * ((size_t)c[x] << 8 | k[x]); d[0] = l[0]; d[1] = l[1]; d[2] = l[2]; }
}
static void *ms_pass2(void *arg) {
    ms_ctx *C = arg; char p[1600], fp[1600];
    for (int s; (s = atomic_fetch_add(&C->next, 1)) < C->ns;) {
        ms_stripe *S = &C->st[s]; if (!S->ow) continue;
        if (C->wait) { snprintf(p, sizeof p, "%s/%s.done", C->rd, S->name); while (access(p, F_OK)) sleep(5); }
        const double ts = snow(); const int w = S->ow, h = S->oh; double tq[6]; tq[0] = ts;
        int w1 = 0, h1 = 0, w2 = 0, h2 = 0; snprintf(p, sizeof p, "%s/%s_ct.tif", C->rd, S->name); uint8_t *ct = ms_read(p, 0, C->nin, &w1, &h1);
        snprintf(p, sizeof p, "%s/%s.tif", C->rd, S->name); uint8_t *ink = ms_read(p, 0, C->nin, &w2, &h2); tq[1] = snow();
        snprintf(p, sizeof p, "%s/stripes/%s", C->fd, S->name); uint8_t *m = ms_mask(p, ms_fillpath(C, S->name, fp, sizeof fp), w, h, C->gs, C->nin);
        snprintf(p, sizeof p, "%s/stripes/%s/gu.tif", C->fd, S->name); int uw, uh; float *gu = ms_read(p, 1, C->nin, &uw, &uh); tq[2] = snow();
        if (!ct || !ink || !m || !gu || w1 != w || h1 != h || w2 != w || h2 != h) {
            fprintf(stderr, "strip-mosaic: %s unreadable\n", S->name); atomic_store(&C->fail, 1); free(ct); free(ink); free(m); free(gu); continue; }
        const long long x0 = (long long)(S->u0cm * 1e4 / C->pxum + 0.5); const int xs = s ? 1 : 0;   /* (stripes share their first column with the previous one's last) */
        const long long Xa = x0 + xs, Xb = x0 + w - 1;
        ms_sj J = {.C = C, .ct = ct, .ink = ink, .m = m, .gu = gu, .w = w, .h = h, .uw = uw, .uh = uh, .xs = xs};
        J.lrel = malloc((size_t)w * 4 * sizeof(int)); J.trel = J.lrel + w; J.gcol = J.trel + w; J.kov[0] = J.gcol + w; J.kov[1] = malloc((size_t)w * sizeof(int));
        J.la = Xa / C->lds; J.nl = (int)(Xb / C->lds - J.la + 1); J.ta = Xa / C->tpx; J.nt = (int)(Xb / C->tpx - J.ta + 1);
        size_t cells = 0;   /* overview + long-strip cells of one band row */
        for (int o = 0; o < C->nout; o++) { const ms_out *O = &C->out[o];
            #define OVK(X) ((long long)((X) / C->rowlen) * O->ovw + (long long)(((X) - ((X) / C->rowlen) * C->rowlen) / O->ds))
            J.ka[o] = OVK(Xa); J.nk[o] = (int)(OVK(Xb) - J.ka[o] + 1);
            for (int x = xs; x < w; x++) { const long long X = x0 + x, row = X / C->rowlen, ox = (X - row * C->rowlen) / O->ds;
                J.kov[o][x] = row < C->rows && ox < O->ovw ? (int)(OVK(X) - J.ka[o]) : -1; }
            #undef OVK
        }
        for (int x = xs; x < w; x++) { const long long X = x0 + x, lx = X / C->lds; J.lrel[x] = lx < C->lw ? (int)(lx - J.la) : -1; J.trel[x] = (int)(X / C->tpx - J.ta);
                                       int gc = (int)(x / C->gs); if (gc > uw - 1) gc = uw - 1; J.gcol[x] = gc; }
        /* band rows: 256, fewer when the private overview cells would get large (small ds) */
        J.br = 256;
        for (;;) { cells = 0; for (int o = 0; o < C->nout; o++) cells += (size_t)J.nk[o] * (size_t)(J.br / C->out[o].ds + 2) + (size_t)J.nl * (size_t)(J.br / C->lds + 2);
                   if (cells <= ((size_t)1 << 20) || J.br <= 8) break;
                   J.br /= 2; }
        ms_parfor(C->nin, (h + J.br - 1) / J.br, ms_band, &J); tq[3] = snow();
        free(J.lrel); free(J.kov[1]); free(gu);
        for (int o = 0; o < C->nout && C->wstripes; o++) { const ms_out *O = &C->out[o];
            ms_rows R = {.w = w, .h = h, .ct = ct, .ink = ink, .m = m, .sc = C->sc, .si = C->si, .plut = O->plut, .bg = O->pbg_raw};
            if (O->pgain > 0) { snprintf(p, sizeof p, "%s/%s_papyrus.jpg", O->od, S->name); if (jpar_write(p, w, h, 3, C->q, nullptr, ms_pap_row, &R, 0)) fprintf(stderr, "strip-mosaic: cannot write %s\n", p); }
            else {   /* grey mode: the CT and the 3D ink as two separate JPEGs (was one CT-over-ink _ct_ink.jpg) */
                snprintf(p, sizeof p, "%s/%s_ct.jpg", O->od, S->name); if (jpar_write(p, w, h, 1, C->q, nullptr, ms_ct_row, &R, 0)) fprintf(stderr, "strip-mosaic: cannot write %s\n", p);
                snprintf(p, sizeof p, "%s/%s_ink.jpg", O->od, S->name); if (jpar_write(p, w, h, 1, C->q, nullptr, ms_ink_row, &R, 0)) fprintf(stderr, "strip-mosaic: cannot write %s\n", p);
            }
        }
        tq[4] = snow();
        if (C->prof) fprintf(stderr, "strip-mosaic prof %s: tiffs %.2f mask+gu %.2f pixels %.2f jpeg %.2f s\n", S->name, tq[1] - tq[0], tq[2] - tq[1], tq[3] - tq[2], tq[4] - tq[3]);
        fprintf(stderr, "strip-mosaic: %s %dx%d done, %.1fs\n", S->name, w, h, snow() - ts);
        free(ct); free(ink); free(m);
        if (C->rm) { snprintf(p, sizeof p, "%s/%s_ct.tif", C->rd, S->name); unlink(p); snprintf(p, sizeof p, "%s/%s.tif", C->rd, S->name); unlink(p); }
    }
    return nullptr;
}
/* a cell's colour toward magenta by its filled share f (0: unchanged; all filled: halfway) */
static void ms_tint(uint8_t *o, float f) { if (!(f > 0)) return; const float a = 0.5f * (f > 1 ? 1 : f); o[0] = (uint8_t)lroundf(o[0] + a * (255 - o[0])); o[1] = (uint8_t)lroundf(o[1] * (1 - a)); o[2] = (uint8_t)lroundf(o[2] + a * (255 - o[2])); }
/* the overview / long-strip images from the sums (rows of cells on threads; each cell computed as before) */
typedef struct { const ms_ctx *C; const ms_out *O; uint8_t *ov, *ln; int orowh, ovh; } ms_img;
static void ms_ov_row(void *u, int i) {   /* overview image row band r*rowh .. : grey mode the cell means, papyrus the ramp */
    const ms_img *I = u; const ms_out *O = I->O; const int x1 = O->ovw;
    if (!(O->pgain > 0)) { const int y = i; for (int x = 0; x < x1; x++) { const size_t a = (size_t)y * x1 + x; if (O->ovn[a] > 0) { const uint8_t v = (uint8_t)lround(O->ovs[a] / O->ovn[a]); I->ov[3 * a] = I->ov[3 * a + 1] = I->ov[3 * a + 2] = v; ms_tint(I->ov + 3 * a, O->ovf[a] / O->ovn[a]); } } return; }
    const int r = i / O->bandh, b = i % O->bandh;
    for (int x = 0; x < x1; x++) {
        const size_t a = (size_t)(r * O->rowh + b) * x1 + x, k = (size_t)(r * O->rowh + O->bandh + b) * x1 + x; if (!(O->ovn[a] > 0)) continue;
        img_pap_rgb((int)lround(O->ovs[a] / O->ovn[a]), img_pap_ink((int)lround(O->ovs[k] / O->ovn[k]), O->pgain), I->ov + 3 * ((size_t)(r * I->orowh + b) * x1 + x));
        ms_tint(I->ov + 3 * ((size_t)(r * I->orowh + b) * x1 + x), O->ovf[a] / O->ovn[a]);
    }
}
static void ms_ln_row(void *u, int y) {
    const ms_img *I = u; const ms_out *O = I->O; const ms_ctx *C = I->C; const int lw = C->lw, lh = C->lh;
    if (O->pgain > 0) { for (int x = 0; x < lw; x++) { const size_t a = (size_t)y * lw + x; uint8_t *o = I->ln + 3 * a;
        if (O->lcnt[a] > 0) { img_pap_rgb((int)lround(O->lsum[2 * a] / O->lcnt[a]), img_pap_ink((int)lround(O->lsum[2 * a + 1] / O->lcnt[a]), O->pgain), o); ms_tint(o, O->lfil[a] / O->lcnt[a]); } else o[0] = o[1] = o[2] = (uint8_t)O->pbg; }
        return; }
    for (int x = 0; x < lw; x++) { const size_t a = (size_t)y * lw + x; const uint8_t c = O->lcnt[a] > 0 ? (uint8_t)lround(O->lsum[2 * a] / O->lcnt[a]) : 24, k = O->lcnt[a] > 0 ? (uint8_t)lround(O->lsum[2 * a + 1] / O->lcnt[a]) : 24;
        const size_t i0 = (size_t)y * lw + x, i1 = (size_t)(lh + y) * lw + x; I->ln[3 * i0] = I->ln[3 * i0 + 1] = I->ln[3 * i0 + 2] = c; I->ln[3 * i1] = I->ln[3 * i1 + 1] = I->ln[3 * i1 + 2] = k;
        if (O->lcnt[a] > 0) { ms_tint(I->ln + 3 * i0, O->lfil[a] / O->lcnt[a]); ms_tint(I->ln + 3 * i1, O->lfil[a] / O->lcnt[a]); } }
}
static void ms_write_out(ms_ctx *C, ms_out *O, long long Ltot, int ns, int barh) {
    char p[1600]; const int pap = O->pgain > 0, rows = C->rows, ovw = O->ovw, ds = O->ds, tpx = C->tpx; const long long rowlen = C->rowlen, ntile = C->ntile;
    /* the overview: per row CT band, ink band, papyrus bar (green on papyrus .. red off, grey no surface); --papyrus: per row one
       papyrus-look band (the cell's mean stretched CT and ink through img_pap_rgb, bg where no CT) above the bar */
    const int orowh = pap ? O->bandh + barh + 10 : O->rowh, oovh = rows * orowh, bary = pap ? O->bandh + 2 : 2 * O->bandh + 2;
    uint8_t *ov = malloc((size_t)ovw * oovh * 3); memset(ov, pap ? O->pbg : 24, (size_t)ovw * oovh * 3);
    ms_img I = {.C = C, .O = O, .ov = ov, .orowh = orowh, .ovh = rows * O->rowh};
    ms_parfor(C->nin, pap ? rows * O->bandh : rows * O->rowh, ms_ov_row, &I);
    for (int r = 0; r < rows; r++) for (int x = 0; x < ovw; x++) {
        const long long X0 = (long long)r * rowlen + (long long)x * ds, t = X0 / tpx; if (X0 >= Ltot || t >= ntile) continue;
        uint8_t col[3] = {90, 90, 90};
        if (C->tv[t] > 0) { const double fr = C->tp[t] / C->tv[t]; col[0] = (uint8_t)lround(255 * fmin(1, 2 * (1 - fr))); col[1] = (uint8_t)lround(255 * fmin(1, 2 * fr)); col[2] = 0; }
        for (int y = 0; y < barh; y++) { const size_t i = (size_t)(r * orowh + bary + y) * ovw + x; memcpy(ov + 3 * i, col, 3); }
        if (t * tpx >= X0 && t * tpx < X0 + ds && t % 10 == 0) for (int y = 0; y < 3; y++) { const size_t i = (size_t)(r * orowh + bary + barh + y) * ovw + x; ov[3 * i] = ov[3 * i + 1] = ov[3 * i + 2] = 230; }   /* 10 cm ticks */
    }
    snprintf(p, sizeof p, "%s/overview.jpg", O->od); if (jpeg_write_rgb(p, ovw, oovh, ov, C->q)) fprintf(stderr, "strip-mosaic: cannot write %s\n", p);
    free(ov);
    uint8_t *ln = malloc((size_t)C->lw * C->lh * 2 * 3); I.ln = ln;
    ms_parfor(C->nin, C->lh, ms_ln_row, &I);
    snprintf(p, sizeof p, "%s/strip_long.jpg", O->od); if (jpeg_write_rgb(p, C->lw, pap ? C->lh : 2 * C->lh, ln, C->q)) fprintf(stderr, "strip-mosaic: cannot write %s\n", p);
    free(ln);
    snprintf(p, sizeof p, "%s/papyrus_wraps.tsv", O->od); FILE *pf = fopen(p, "w");
    if (pf) { fprintf(pf, "wrap\tvalid_cm2\ton_papyrus\n"); for (int k = 0; k < C->nwr; k++) if (C->wv[k] > 0) fprintf(pf, "w%03d\t%.3f\t%.4f\n", C->wmin + k, C->wv[k] * C->pxum * C->pxum * 1e-8, C->wp[k] / C->wv[k]); fclose(pf); }
    printf("strip-mosaic: %d stripes, length %.2f cm, valid %.2f cm2, on papyrus (CT >= %d within 3x3 px) %.4f; overview %s/overview.jpg %dx%d (%d rows, 1:%d), long strip %dx%d (1:%d)\n",
           ns, Ltot * C->pxum * 1e-4, C->vtot * C->pxum * C->pxum * 1e-8, C->ctl, C->vtot > 0 ? C->ptot / C->vtot : 0, O->od, ovw, oovh, rows, ds, C->lw, pap ? C->lh : 2 * C->lh, C->lds);
    snprintf(p, sizeof p, "%s/filled.tsv", O->od); FILE *flf = fopen(p, "w");
    if (flf) { fprintf(flf, "filled_cm2\tfilled_share\n%.4f\t%.6f\n", C->ftot * C->pxum * C->pxum * 1e-8, C->vtot > 0 ? C->ftot / C->vtot : 0); fclose(flf); }
    printf("strip-mosaic: filled, not seen (grid-bridged / inpainted, --fill-maps flag >= %d): %.2f cm2 = %.4f of the valid area (hatched in the stripe images, "
           "tinted magenta in the overview / long strip)\n", RFILL_GRID, C->ftot * C->pxum * C->pxum * 1e-8, C->vtot > 0 ? C->ftot / C->vtot : 0);
}
int cmd_strip_mosaic(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: ufsm strip-mosaic <flat-dir> <render-dir> <out-dir> [--strip DIR] [--ct-level 80] [--overview-px 16000] [--rows 10] [--tile-cm 1] [--quality 88] [--stripes 1] [--threads 8] [--stripe-jobs 2] [--stretch CA,CB,IA,IB] [--stretch-only 1] [--wait-renders 1] [--rm-renders 1] [--papyrus GAIN [--papyrus-bg 128]] [--papyrus-dir DIR [--papyrus-gain 1] [--papyrus-overview-px PX]] [--fill-maps DIR] [--allow-missing 1]\n"
                          "  exit 3: stripes without their renders (missing / unreadable TIFFs): the mosaic has gaps (--allow-missing 1: exit 0)\n"
                          "  --fill-maps DIR: <stripe>_fill.tif of render --fill: its rendered pixels (bridged grid holes, fills) join the stripe mask\n"
                          "  --papyrus GAIN: papyrus-look RGB stripe JPEGs (<stripe>_papyrus.jpg), overview and long strip (ink-compare --papyrus colours,\n"
                          "  the mosaic's stretch, ink x GAIN; CT 0 / no surface in grey --papyrus-bg)\n"
                          "  --papyrus-dir DIR: the papyrus-look mosaic too, from the same reads, into DIR (the files of a separate --papyrus run with\n"
                          "  --papyrus-gain, --papyrus-bg, --overview-px --papyrus-overview-px)\n"
                          "  --threads: threads per stripe (TIFF decode, mask, pixels); --stripe-jobs: stripes in flight (memory capped)\n"); return 2; }
    const char *fd = argv[2], *rd = argv[3], *od = argv[4];
    const int ctl = opt_atoi("--ct-level", sopt(argc, argv, "--ct-level", "80")), ovpx = opt_atoi("--overview-px", sopt(argc, argv, "--overview-px", "16000")), rows = opt_atoi("--rows", sopt(argc, argv, "--rows", "10")), q = opt_atoi("--quality", sopt(argc, argv, "--quality", "88"));
    const double tilecm = opt_atof("--tile-cm", sopt(argc, argv, "--tile-cm", "1")); const int wstripes = opt_atoi("--stripes", sopt(argc, argv, "--stripes", "1"));
    int nthr = ufsm_threads(opt_atoi("--threads", sopt(argc, argv, "--threads", "0")), 8); if (nthr < 1) nthr = 1; if (nthr > 64) nthr = 64;
    int nsj = opt_atoi("--stripe-jobs", sopt(argc, argv, "--stripe-jobs", "2")); if (nsj < 1) nsj = 1; if (nsj > 64) nsj = 64;
    const char *pdir = sopt(argc, argv, "--papyrus-dir", nullptr);
    if (pdir && opt_atof("--papyrus", sopt(argc, argv, "--papyrus", "0")) > 0) { fprintf(stderr, "strip-mosaic: --papyrus-dir with a grey main mosaic only (no --papyrus)\n"); return 2; }
    char p[1600], cmd[3300]; snprintf(cmd, sizeof cmd, "mkdir -p '%s'%s%s%s", od, pdir ? " '" : "", pdir ? pdir : "", pdir ? "'" : ""); if (system(cmd)) return 1;
    /* the strip's segments (wrap per source column): <flat-dir>/../strip.tsv or --strip */
    char sdir[1400]; snprintf(sdir, sizeof sdir, "%s", sopt(argc, argv, "--strip", "")); if (!*sdir) snprintf(sdir, sizeof sdir, "%s/..", fd);
    st_seg *segs = nullptr; const int nseg = st_segs(sdir, &segs);
    snprintf(p, sizeof p, "%s/stripes.tsv", fd); FILE *f = fopen(p, "r"); if (!f) { fprintf(stderr, "strip-mosaic: no %s\n", p); return 1; }
    snprintf(p, sizeof p, "%s/flat.json", fd); FILE *ft = fopen(p, "r"); double um = 0, ostep = 0, pxs = 1;
    if (ft) { char b[4096] = {0}; const size_t nr = fread(b, 1, sizeof b - 1, ft); (void)nr; fclose(ft); um = meta_num(b, "\"um\"", 0); ostep = meta_num(b, "\"ostep\"", 0); pxs = meta_num(b, "\"px_scale\"", 1); }
    if (!(um > 0) || !(ostep > 0)) { fprintf(stderr, "strip-mosaic: no %s (ufsm strip-flatten writes it)\n", p); fclose(f); return 1; }
    ms_stripe *st = calloc(4096, sizeof *st); int ns = 0; char line[2048];
    if (!fgets(line, sizeof line, f)) { fclose(f); return 1; }
    while (ns < 4096 && fgets(line, sizeof line, f)) {
        ms_stripe *s = &st[ns]; int oc0, oc, orr; double u0, len, vc; double g0, g1;
        if (sscanf(line, "%63s %d %d %d %lf %lf %lf %lf %lf", s->name, &oc0, &oc, &orr, &u0, &len, &vc, &g0, &g1) != 9) continue;
        s->gw = oc; s->gh = orr; s->u0cm = u0; s->src0 = (long long)g0; s->src1 = (long long)g1; ns++;
    }
    fclose(f);
    const double gs = ostep * pxs, pxum = um / pxs;   /* render pixels per grid step, um per pixel */
    fprintf(stderr, "strip-mosaic: %d stripes, %.2f um/px, CT level %d\n", ns, pxum, ctl);
    if (nsj > ns) nsj = ns > 0 ? ns : 1;
    {   /* each stripe in flight holds its CT + ink + mask (~3.3 B per render pixel; a whole-scroll stripe of 60000 x 24000 px: ~5 GB):
           no more stripes than 70% of the memory this process may still allocate allows (cgroup aware) */
        double mpx = 0; for (int k = 0; k < ns; k++) { const double px = (double)st[k].gw * gs * st[k].gh * gs; if (px > mpx) mpx = px; }
        const double av = (double)ufsm_mem_available(), per = 3.3 * mpx + 64e6;
        if (av > 0 && per > 0 && nsj > 1 && nsj * per > 0.7 * av) {
            int n = (int)(0.7 * av / per); if (n < 1) n = 1;
            if (n < nsj) { fprintf(stderr, "strip-mosaic: %d stripe jobs (not %d): ~%.1f GB per stripe, %.1f GB available\n", n, nsj, per / 1e9, av / 1e9); nsj = n; }
        }
    }
    ms_ctx *Cp = calloc(1, sizeof *Cp); ms_ctx *const C = Cp;
    C->st = st; C->ns = ns; C->rd = rd; C->fd = fd; C->gs = gs; C->nin = nthr; C->prof = getenv("UFSM_MOSAIC_PROF") != nullptr;
    C->fmd = sopt(argc, argv, "--fill-maps", nullptr);
    pthread_mutex_init(&C->mu, nullptr); atomic_init(&C->next, 0); atomic_init(&C->fail, 0); atomic_init(&C->miss, 0);
    /* pass 1: global contrast (CT and ink over valid pixels; integer counts: the sum is the same in any order) */
    int ca, cb, ia, ib; const char *fs = sopt(argc, argv, "--stretch", nullptr);
    if (fs) {   /* --stretch CA,CB,IA,IB: given (no pass 1: the renders need not exist yet; their sizes from the stripe grids) */
        if (sscanf(fs, "%d,%d,%d,%d", &ca, &cb, &ia, &ib) != 4 || cb <= ca || ib <= ia) { fprintf(stderr, "strip-mosaic: --stretch CA,CB,IA,IB\n"); return 2; }
        for (int s = 0; s < ns; s++) { st[s].ow = render_out_px(st[s].gw, gs); st[s].oh = render_out_px(st[s].gh, gs); }
    } else {
        { pthread_t th[64]; for (int t = 0; t < nsj; t++) pthread_create(&th[t], nullptr, ms_pass1, C); for (int t = 0; t < nsj; t++) pthread_join(th[t], nullptr); }
        /* --ct-stretch-papyrus 1: the CT window from the papyrus pixels only (CT >= --ct-level): air on the surface (render --fill-ct 1 renders
           sample it on ~half of 1667's surface, urender audit 11-14 #2) otherwise sets the low end (1667: 1..202, papyrus on 101..220) */
        if (opt_atoi("--ct-stretch-papyrus", sopt(argc, argv, "--ct-stretch-papyrus", "0"))) { double h[256]; for (int k = 0; k < 256; k++) h[k] = k >= ctl ? C->hc[k] : 0; hist_q(h, 0.005, 0.998, &ca, &cb); }
        else hist_q(C->hc, 0.005, 0.998, &ca, &cb);
        hist_q(C->hi, 0.01, 0.999, &ia, &ib);
    }
    /* --ink-fixed 1: ink grey = the probability (0..255 -> 0..255), the same p -> grey in every run and model (the percentile stretch makes a
       grey mean a different probability per run); overrides the ink half of --stretch */
    if (opt_atoi("--ink-fixed", sopt(argc, argv, "--ink-fixed", "0"))) { ia = 0; ib = 255; }
    fprintf(stderr, "strip-mosaic: stretch CT %d..%d, ink %d..%d\n", ca, cb, ia, ib);
    if (opt_atoi("--stretch-only", sopt(argc, argv, "--stretch-only", "0"))) { printf("stretch %d,%d,%d,%d\n", ca, cb, ia, ib); return 0; }   /* (from the renders present) */
    C->wait = opt_atoi("--wait-renders", sopt(argc, argv, "--wait-renders", "0")); C->rm = opt_atoi("--rm-renders", sopt(argc, argv, "--rm-renders", "0"));
    /* the mosaics: the main one (grey, or --papyrus) and --papyrus-dir */
    C->nout = pdir ? 2 : 1;
    C->out[0] = (ms_out){.od = od, .pgain = (float)opt_atof("--papyrus", sopt(argc, argv, "--papyrus", "0")), .pbg = opt_atoi("--papyrus-bg", sopt(argc, argv, "--papyrus-bg", "128")), .ovpx = ovpx};
    if (pdir) C->out[1] = (ms_out){.od = pdir, .pgain = (float)opt_atof("--papyrus-gain", sopt(argc, argv, "--papyrus-gain", "1")), .pbg = opt_atoi("--papyrus-bg", sopt(argc, argv, "--papyrus-bg", "128")),
                                   .ovpx = opt_atoi("--papyrus-overview-px", sopt(argc, argv, "--papyrus-overview-px", sopt(argc, argv, "--overview-px", "16000")))};
    if (pdir && !(C->out[1].pgain > 0)) { fprintf(stderr, "strip-mosaic: --papyrus-gain > 0\n"); return 2; }
    for (int o = 0; o < C->nout; o++) { snprintf(p, sizeof p, "%s/stretch.txt", C->out[o].od); FILE *sf = fopen(p, "w"); if (sf) { fprintf(sf, "%d,%d,%d,%d\n", ca, cb, ia, ib); fclose(sf); } }   /* (for --stretch) */
    for (int v = 0; v < 256; v++) { C->sc[v] = stretch(v, ca, cb); C->si[v] = stretch(v, ia, ib); }
    /* overview geometry: the whole length (pixels) folded into --rows rows of at most --overview-px */
    long long Ltot = 0; int Hpx = 0; for (int s = 0; s < ns; s++) if (st[s].ow) { Ltot = (long long)(st[s].u0cm * 1e4 / pxum + 0.5) + st[s].ow; if (st[s].oh > Hpx) Hpx = st[s].oh; }
    const long long rowlen = (Ltot + rows - 1) / rows; const int barh = 6;
    for (int o = 0; o < C->nout; o++) { ms_out *O = &C->out[o];
        int ds = (int)((rowlen + O->ovpx - 1) / O->ovpx); if (ds < 1) ds = 1;
        while ((long long)rows * (2 * ((Hpx + ds - 1) / ds) + 16) > 65000) ds++;   /* (the JPEG limit on the folded height) */
        O->ds = ds; O->ovw = (int)((rowlen + ds - 1) / ds); O->bandh = (Hpx + ds - 1) / ds; O->rowh = 2 * O->bandh + barh + 10;
        O->ovs = calloc((size_t)O->ovw * rows * O->rowh, 8); O->ovn = calloc((size_t)O->ovw * rows * O->rowh, 4); O->ovf = calloc((size_t)O->ovw * rows * O->rowh, 4);
        O->pbg_raw = O->pbg; O->pbg = O->pbg < 0 ? 0 : O->pbg > 255 ? 255 : O->pbg;
        if (O->pgain > 0) { O->plut = malloc(65536 * 3);
            for (int c = 0; c < 256; c++) for (int k = 0; k < 256; k++) { uint8_t *l = O->plut + 3 * (c << 8 | k);
                if (!c) l[0] = l[1] = l[2] = (uint8_t)O->pbg_raw; else img_pap_rgb(C->sc[c], img_pap_ink(C->si[k], O->pgain), l); } }
    }
    const int lds = (int)((Ltot + 65000 - 1) / 65000) < 1 ? 1 : (int)((Ltot + 65000 - 1) / 65000);   /* the one-row strip */
    const int lw = (int)((Ltot + lds - 1) / lds), lh = (Hpx + lds - 1) / lds;
    for (int o = 0; o < C->nout; o++) { C->out[o].lsum = calloc((size_t)lw * lh * 2, 8); C->out[o].lcnt = calloc((size_t)lw * lh, 4); C->out[o].lfil = calloc((size_t)lw * lh, 4); }
    /* papyrus along the strip: per tile-cm column of the strip (all rows) and per wrap */
    const int tpx = (int)lround(tilecm * 1e4 / pxum); const long long ntile = Ltot / tpx + 1;
    double *tv = calloc((size_t)ntile, 8), *tp = calloc((size_t)ntile, 8); long long *tw0 = malloc((size_t)ntile * 8), *tw1 = malloc((size_t)ntile * 8);
    for (long long t = 0; t < ntile; t++) { tw0[t] = 1 << 30; tw1[t] = -(1 << 30); }
    int wmin = 1 << 30, wmax = -(1 << 30); for (int k = 0; k < nseg; k++) { if (segs[k].wrap < wmin) wmin = segs[k].wrap; if (segs[k].wrap > wmax) wmax = segs[k].wrap; }
    const int nwr = nseg > 0 ? wmax - wmin + 1 : 0; double *wv = calloc((size_t)nwr + 1, 8), *wp = calloc((size_t)nwr + 1, 8);
    C->ca = ca; C->cb = cb; C->ia = ia; C->ib = ib; C->ctl = ctl; C->q = q; C->wstripes = wstripes; C->pxum = pxum; C->segs = segs; C->nseg = nseg;
    C->rows = rows; C->rowlen = rowlen; C->lds = lds; C->lw = lw; C->lh = lh; C->tpx = tpx; C->ntile = ntile; C->tv = tv; C->tp = tp; C->tw0 = tw0; C->tw1 = tw1;
    C->wmin = wmin; C->nwr = nwr; C->wv = wv; C->wp = wp; atomic_store(&C->next, 0);
    { pthread_t th[64]; for (int t = 0; t < nsj; t++) pthread_create(&th[t], nullptr, ms_pass2, C); for (int t = 0; t < nsj; t++) pthread_join(th[t], nullptr); }
    if (atomic_load(&C->fail)) return 1;
    const double tw = snow();
    for (int o = 0; o < C->nout; o++) {
        ms_out *O = &C->out[o]; ms_write_out(C, O, Ltot, ns, barh);
        snprintf(p, sizeof p, "%s/strip_papyrus.tsv", O->od); FILE *pf = fopen(p, "w");
        if (pf) { fprintf(pf, "u_cm\tvalid_cm2\ton_papyrus\twrap_lo\twrap_hi\n");
                  for (long long t = 0; t < ntile; t++) if (tv[t] > 0) fprintf(pf, "%.2f\t%.4f\t%.4f\t%lld\t%lld\n", t * tilecm, tv[t] * pxum * pxum * 1e-8, tp[t] / tv[t], tw0[t], tw1[t]);
                  fclose(pf); }
        free(O->ovs); free(O->ovn); free(O->ovf); free(O->lsum); free(O->lcnt); free(O->lfil); free(O->plut);
    }
    if (C->prof) fprintf(stderr, "strip-mosaic prof: overview / long strip / tables %.2f s\n", snow() - tw);
    /* a stripe without its renders is a gap in the mosaic: written, but the exit says so (the run scripts stop on it; audit 11-14 #11) */
    const int miss = atomic_load(&C->miss), allow = opt_atoi("--allow-missing", sopt(argc, argv, "--allow-missing", "0"));
    if (miss) fprintf(stderr, "strip-mosaic: %d of %d stripes missing renders (a gap in the mosaic)%s\n", miss, ns, allow ? ", allowed (--allow-missing)" : "");
    free(st); free(tv); free(tp); free(tw0); free(tw1); free(wv); free(wp); free(segs); pthread_mutex_destroy(&C->mu); free(C);
    return miss && !allow ? 3 : 0;
}

/* ufsm strip-crop <in.tif> <out.jpg> x,y,w,h [--stretch 1]: a rectangle of a big uint8 render TIFF (stripes are 60000 px wide: past the
   usual image tools' limits) as a grayscale JPEG, percentile-stretched over its nonzero pixels */
int cmd_strip_crop(int argc, char **argv) {
    int c[4];
    if (argc < 5 || sscanf(argv[4], "%d,%d,%d,%d", c, c + 1, c + 2, c + 3) != 4) { fprintf(stderr, "usage: ufsm strip-crop <in.tif> <out.jpg> x,y,w,h [--stretch 1]\n"); return 2; }
    int w, h; uint8_t *im = img_read_u8(argv[2], &w, &h); if (!im) { fprintf(stderr, "strip-crop: cannot read %s\n", argv[2]); return 1; }
    if (c[0] < 0) c[0] = 0;
    if (c[1] < 0) c[1] = 0;
    if (c[0] + c[2] > w) c[2] = w - c[0];
    if (c[1] + c[3] > h) c[3] = h - c[1];
    if (c[2] < 1 || c[3] < 1) { fprintf(stderr, "strip-crop: empty rectangle\n"); free(im); return 2; }
    uint8_t *o = malloc((size_t)c[2] * c[3]), *m = malloc((size_t)c[2] * c[3]);
    for (int y = 0; y < c[3]; y++) for (int x = 0; x < c[2]; x++) { const uint8_t v = im[(size_t)(c[1] + y) * w + c[0] + x]; o[(size_t)y * c[2] + x] = v; m[(size_t)y * c[2] + x] = v > 0; }
    if (opt_atoi("--stretch", sopt(argc, argv, "--stretch", "1"))) img_stretch(o, m, (size_t)c[2] * c[3], 0.01, 0.995);
    const int rc = jpeg_write_gray(argv[3], c[2], c[3], o, 90);
    free(im); free(o); free(m); return rc ? 1 : 0;
}
