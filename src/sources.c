#include "sources.h"
#include "fiberraster.h"
#include "fuse.h"
#include "band_onfly.h"
#include "inksplat.h"
#include "dcache.h"
#include "z3w.h"
#include <stdlib.h>
/* weak: the sampler test binaries link sources.o without inksplat.o / dcache.o (an onfly ink target then fails to open) */
[[gnu::weak]] z3 *inkfly_open(z3 *, const char *, const inksplat_cfg *, size_t, const char *, void **);
[[gnu::weak]] z3 *inkfly_open_pooled(z3 *, z3 *, int);
[[gnu::weak]] int inkfly_prewarm(const char *const *, int, int);
[[gnu::weak]] void inkfly_prewarm_release(void);
[[gnu::weak]] int inkfly_holdouts(const char *, const char *, inksplat_cfg *);
[[gnu::weak]] int inkfly_map_coarse(const char *, char *, size_t, double *);
[[gnu::weak]] int inkfly_map_boxes(const char *, int64_t (*)[6], int, double);
[[gnu::weak]] void inksplat_defaults(inksplat_cfg *);
[[gnu::weak]] const char *dcache_default_dir(void);
[[gnu::weak]] z3 *z3_open_cached(z3 *, const char *, const char *, int, size_t);
[[gnu::weak]] int dcache_set_batch(z3 *, int);
[[gnu::weak]] int dcache_set_phase(z3 *, int);
[[gnu::weak]] z3 *z3_open_cached_pool(z3 *, const char *, const char *, int, dcache_pool *);
[[gnu::weak]] dcache_pool *dcache_pool_shared(const char *, size_t);
/* the computed cells of every onfly phase array share one memory LRU (dcache pool "phase", 2026-11-13): a private 1 GB LRU per spec
   ("cache_mb") was up to 19 GB of host RAM for scratch1's 19 specs (the sampler-only warm OOM-killed at 30 GB). --onfly-cache-mb /
   $UFSM_ONFLY_CACHE_MB, default 2048; set before the first source opens. The size only changes hit rates, never values. */
static size_t g_phase_mb;
void sources_set_onfly_cache_mb(size_t mb) { g_phase_mb = mb; }
static dcache_pool *phase_pool(void) {
    if (!dcache_pool_shared) return nullptr;
    size_t mb = g_phase_mb; if (!mb) { const char *e = getenv("UFSM_ONFLY_CACHE_MB"); mb = e && atol(e) > 0 ? (size_t)atol(e) : 2048; }
    return dcache_pool_shared("phase", mb);
}
#include "meshcodes.h"
[[gnu::weak]] z3 *mesh_codes_open(const char *, const char *, const char *, int, z3 *, int);   /* (weak: binaries without meshcodes.o: "meshes" then fails to open) */
[[gnu::weak]] const char *mesh_codes_key(const z3 *);
#include "json.h"
#include "label_versions.h"
#include <dirent.h>
#include "votes.h"
#include "srpair.h"
#include <sys/stat.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>
#include <stdatomic.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

static const char *g_cache;   /* chunk cache dir for HTTPS stores; from the sources file or sources_set_cache */

int rung_of_um(double um) { return (int)lround(log2(um / 0.6)); }

/* ---- held-out boxes ---- */
/* eval audit 11-14 #7: a malformed box is an error, not a silent skip (a held-out box that is not one leaks its labels into training) */
static int src_add_hold_v(source *s, const int64_t v[6], int rej, int nos);
static int src_add_hold(source *s, const json *b, int rej, int nos) {   /* one [z, y, x, nz, ny, nx] (level 0); the first one is also hold_o / hold_n */
    if (!b || b->type != J_ARR || b->n != 6) { fprintf(stderr, "sources: %s: a held-out box is not [z, y, x, nz, ny, nx] (level 0)\n", s->name); return 1; }
    int64_t v[6]; for (int d = 0; d < 6; d++) { const json *q = json_at(b, (size_t)d); if (!q || q->type != J_NUM) { fprintf(stderr, "sources: %s: held-out box entry %d is not a number\n", s->name, d); return 1; }
                                                v[d] = (int64_t)json_num(q, 0); }
    return src_add_hold_v(s, v, rej, nos);
}
static int src_add_hold_v(source *s, const int64_t v[6], int rej, int nos) {
    if (v[3] <= 0 || v[4] <= 0 || v[5] <= 0 || v[0] < 0 || v[1] < 0 || v[2] < 0) {
        fprintf(stderr, "sources: %s: held-out box [%lld %lld %lld %lld %lld %lld]: origin < 0 or extent <= 0\n", s->name, (long long)v[0], (long long)v[1], (long long)v[2], (long long)v[3], (long long)v[4], (long long)v[5]); return 1; }
    s->hold = realloc(s->hold, (size_t)(s->nhold + 1) * sizeof *s->hold); s->hold_rej = realloc(s->hold_rej, (size_t)(s->nhold + 1));
    s->hold_nos = realloc(s->hold_nos, (size_t)(s->nhold + 1)); s->hold_nos[s->nhold] = (uint8_t)(nos != 0);
    s->hold_rej[s->nhold] = (uint8_t)(rej != 0); memcpy(s->hold[s->nhold++], v, 6 * sizeof *v);
    if (s->nhold == 1) for (int d = 0; d < 3; d++) { s->hold_o[d] = v[d]; s->hold_n[d] = v[3 + d]; }
    return 0;
}
static int g_hold_strict;   /* "holdout_strict": 1 (top level) or UFSM_HOLD_STRICT=1: a holdout_file with no box for a source is fatal */   /* mgpu: config */
static const char *src_base(const char *p) {   /* the last path component, ignoring trailing slashes and a trailing "/<level digits>" */
    static _Thread_local char b[512]; snprintf(b, sizeof b, "%s", p ? p : "");
    for (;;) {
        size_t n = strlen(b); while (n && b[n - 1] == '/') b[--n] = 0;
        char *sl = strrchr(b, '/'); const char *t = sl ? sl + 1 : b; int dig = *t != 0;
        for (const char *c = t; *c; c++) dig &= *c >= '0' && *c <= '9';
        if (dig && sl) { *sl = 0; continue; }
        return t;
    }
}
/* "holdout_file": the boxes of a wbench holdouts.json ({"boxes": [{"ct": KEY, "l0": [6]}...]}) whose ct basename is this source's */
static int src_hold_file(source *s, const char *path, const json *rejn, const char *map, double pad) {   /* map: boxes named by its coarse scan, mapped in */
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "sources: %s: cannot open holdout_file %s\n", s->name, path); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); char *t = malloc((size_t)n + 1);
    const size_t got = t ? fread(t, 1, (size_t)n, f) : 0; fclose(f);
    json *j = got == (size_t)n ? json_parse(t, (size_t)n) : nullptr; free(t);
    const json *bx = j ? json_get(j, "boxes") : nullptr;
    if (!bx || bx->type != J_ARR) { fprintf(stderr, "sources: %s: holdout_file %s: no \"boxes\" array\n", s->name, path); json_free(j); return 1; }
    char me[512]; snprintf(me, sizeof me, "%s", src_base(s->ct_key)); int added = 0, nrej = 0, nnos = 0;
    if (map) { char ck[512]; if (!inkfly_map_coarse || inkfly_map_coarse(map, ck, sizeof ck, nullptr)) { json_free(j); return 1; } snprintf(me, sizeof me, "%s", src_base(ck)); s->hold_mapped = 1; }
    for (size_t k = 0; k < bx->n; k++) { const json *e = json_at(bx, k);
        if (!strcmp(src_base(json_str(json_get(e, "ct"), "")), me)) {
            const char *nm = json_str(json_get(e, "name"), ""); int rej = 0;
            for (size_t q = 0; rejn && rejn->type == J_ARR && q < rejn->n; q++) rej |= *nm && !strcmp(nm, json_str(json_at(rejn, q), ""));
            const int nos = json_num(json_get(e, "score"), 1) == 0; nnos += nos;
            if (map) {   /* (the coarse scan's box -> this scan's, as the onfly target's exclusions) */
                const json *l0 = json_get(e, "l0"); int64_t v[1][6];
                if (!l0 || l0->type != J_ARR || l0->n != 6) { fprintf(stderr, "sources: %s: holdout_file %s box %zu is not [z, y, x, nz, ny, nx]\n", s->name, path, k); json_free(j); return 1; }
                for (int d = 0; d < 6; d++) v[0][d] = (int64_t)json_num(json_at(l0, (size_t)d), 0);
                if (inkfly_map_boxes(map, v, 1, pad) || src_add_hold_v(s, v[0], rej, nos)) { fprintf(stderr, "sources: %s: holdout_file %s box %zu (%s) through the map\n", s->name, path, k, nm); json_free(j); return 1; }
            } else if (src_add_hold(s, json_get(e, "l0"), rej, nos)) { fprintf(stderr, "sources: %s: holdout_file %s box %zu (%s)\n", s->name, path, k, nm); json_free(j); return 1; }
            added++; nrej += rej;
            if (rej) fprintf(stderr, "sources: %s: held-out box %s rejects training windows (holdout_reject)\n", s->name, nm); } }
    json_free(j);
    fprintf(stderr, "sources: %s: %d held-out boxes from %s (%d reject, %d not scored)%s\n", s->name, added, path, nrej, nnos,
            added ? "" : g_hold_strict ? ": none match this CT (basename), fatal under holdout_strict" : ": WARNING none match this CT (basename): nothing held out");
    return !added && g_hold_strict;
}

/* ---- axis ---- */

static int cmp_z(const void *a, const void *b) {
    const double *p = a, *q = b;
    return (p[0] > q[0]) - (p[0] < q[0]);
}

int axis_load(axis *a, const char *path) {
    memset(a, 0, sizeof *a);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *txt = n >= 0 ? malloc((size_t)n + 1) : nullptr;
    if (!txt || fread(txt, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(txt); return -1; }
    txt[n] = 0;
    fclose(f);
    json *j = json_parse(txt, (size_t)n);
    free(txt);
    const json *cp = json_get(j, "control_points");
    if (!cp) cp = j && j->type == J_ARR ? j : nullptr;
    if (!cp || cp->n == 0) { json_free(j); return -1; }
    double (*pts)[3] = malloc(cp->n * sizeof *pts);
    for (size_t i = 0; i < cp->n; i++) {
        const json *p = json_at(cp, i);
        pts[i][0] = json_num(json_get(p, "z"), 0);
        pts[i][1] = json_num(json_get(p, "y"), 0);
        pts[i][2] = json_num(json_get(p, "x"), 0);
    }
    qsort(pts, cp->n, sizeof *pts, cmp_z);
    a->n = (int)cp->n;
    a->z = malloc(cp->n * sizeof(double));
    a->y = malloc(cp->n * sizeof(double));
    a->x = malloc(cp->n * sizeof(double));
    for (size_t i = 0; i < cp->n; i++) { a->z[i] = pts[i][0]; a->y[i] = pts[i][1]; a->x[i] = pts[i][2]; }
    free(pts);
    json_free(j);
    return 0;
}

void axis_at(const axis *a, double z, double *y, double *x) {
    if (a->n == 0) { *y = *x = 0; return; }
    if (z <= a->z[0]) { *y = a->y[0]; *x = a->x[0]; return; }
    if (z >= a->z[a->n - 1]) { *y = a->y[a->n - 1]; *x = a->x[a->n - 1]; return; }
    int lo = 0, hi = a->n - 1;
    while (hi - lo > 1) { int m = (lo + hi) / 2; if (a->z[m] <= z) lo = m; else hi = m; }
    double t = a->z[hi] > a->z[lo] ? (z - a->z[lo]) / (a->z[hi] - a->z[lo]) : 0;
    *y = a->y[lo] + t * (a->y[hi] - a->y[lo]);
    *x = a->x[lo] + t * (a->x[hi] - a->x[lo]);
}

/* ---- sources ---- */

const char *const SHNAME[SH_N] = {"phase", "normal", "density", "wind4", "rv", "ink", "fibre"};
static const char *CHNAME[NTG] = {"recto", "sheet", "fibre", "fibre_h", "fibre_v"};

static char *sdup(const char *s) { return s ? strdup(s) : nullptr; }

/* an "onfly" phase spec ({root, key, rmax[, pool2]} or {"sets": [...], "tol"}) opened with `extra` more 2x poolings of its codes at rmax / 2^extra
   (extra 1: the phase of the next coarser level). *rmx: the largest rmax used. nullptr (reported) on failure */
/* the codes of an "onfly" phase spec (or one of its "sets"): a stored array {root, key[, pool2]} pooled pool2 + extra times, or
   {"meshes": {"dir", "value" ("q.tif"), "map" (a reg.json: the meshes' scan -> this source's), "level" (the codes' CT level; default plev)}}:
   the codes rasterised on read from the q-assigned meshes (meshcodes.h mesh_codes_open) at level + extra directly (a stored level-L+1
   raster, not the pooled level L: 8x fewer voxels rasterised), then pool2 poolings. key: the dcache key of the phase derived from them
   (stored codes: their path, zarr.json size / mtime and poolings; "" over http: not cached). nullptr (reported) on failure */
/* a stored array's generation for the derived-cache key: every file under dir (the zarr.json, the shards / chunks), their count, total
   bytes and newest mtime in ns (the dcache audit 2026-11-14 #3: zarr.json is written when a raster starts, so a chunk-only rewrite, a
   resumed raster or an mtime-keeping rsync kept the old key). ~8 k files of a codes array: tens of ms, once per source open. */
static void arr_generation(const char *dir, int depth, long long *nf, long long *bytes, long long *mt) {
    DIR *d = depth < 8 ? opendir(dir) : nullptr; if (!d) return;
    for (struct dirent *e; (e = readdir(d));) {
        if (e->d_name[0] == '.' && (!e->d_name[1] || (e->d_name[1] == '.' && !e->d_name[2]))) continue;
        char p[2400]; struct stat st; snprintf(p, sizeof p, "%s/%s", dir, e->d_name); if (stat(p, &st)) continue;
        if (S_ISDIR(st.st_mode)) { arr_generation(p, depth + 1, nf, bytes, mt); continue; }
        const long long t = (long long)st.st_mtim.tv_sec * 1000000000ll + st.st_mtim.tv_nsec;
        (*nf)++; *bytes += (long long)st.st_size; if (t > *mt) *mt = t;
    }
    closedir(d);
}
/* a recto target from q-assigned (or any) surface meshes on the fly (2026-11-28, atlas: ATLAS recto patches for train --task band_affinity
   --verso): "targets": {"recto": {"onfly": {"meshes": {"dir", "value" ("q.tif"), "map", "level" (0)}, "thick" (1), "known" (4)}}}. The
   mesh codes (meshcodes.h) of a box are stamped; the label is prob254: 254 within "thick" voxels (Euclidean) of a stamped voxel, 0 within
   "known" voxels (a cube) of one, 255 (unknown) beyond, so the unlabelled sheets around a patch are never taught "not recto". */
/* neg (2026-11-28, atlas verso sources): a second mesh-codes volume (the ATLAS recto faces) whose band is a known negative (0) where the
   positives do not reach (both: 255), for the reversed-direction verso windows (sources "radial_sign": -1) */
/* half (2026-11-29, atlas: the user's dense recto / verso formulation): "onfly": {"meshes": {recto faces}, "half": {"dir": the same sheets'
   verso faces (atlas-verso (a) meshes), "value", "reach" (12)}} labels EVERY papyrus voxel (CT >= the source's iso) of a sheet whose two faces
   are both meshed: 254 in the recto (axis-facing) half, 0 in the verso half, 255 elsewhere (void, unmeshed sheets). A voxel belongs to a
   sheet when, along the radial direction (the source's axis), the recto face is reached inward and the verso face outward through papyrus
   (one void voxel allowed past the papyrus: a stamp on the first void voxel) within "reach" voxels and the two distances sum to at most
   "maxsum" (14 = above atlas-verso's thickness q90 11.5 at level 0: a sheet in contact with the next one, whose own verso face is unmeshed,
   would otherwise reach the next sheet's); the nearer face names the half (a tie: 255). Balanced by construction: each meshed sheet splits at its mid-surface. Faces then follow from the labels (atlas-rvscore --half). */
typedef struct { int thick, known; z3 *neg; int half, reach, maxsum, iso, L; z3 *ct; const axis *ax; } mrecto_ctx;
static void mrecto_free(void *p) { mrecto_ctx *c = p; if (c && c->neg) z3_close(c->neg); if (c && c->ct) z3_close(c->ct); free(c); }
static int mrecto_codes(z3 *base, const int64_t po[3], const int64_t pn[3], uint8_t *S, int nthreads) {   /* S (pn, zeroed) = code != 0 */
    const z3_meta *m = z3_meta_of(base); int64_t lo[3], ln[3];
    for (int k = 0; k < 3; k++) { lo[k] = po[k] < 0 ? 0 : po[k]; const int64_t e = po[k] + pn[k] > m->shape[k] ? m->shape[k] : po[k] + pn[k]; ln[k] = e - lo[k]; }
    if (ln[0] > 0 && ln[1] > 0 && ln[2] > 0) {
        uint8_t *rb = malloc((size_t)ln[0] * ln[1] * ln[2]);
        if (!rb || z3_read(base, lo, ln, rb, nthreads)) { free(rb); return -1; }
        for (int64_t z = 0; z < ln[0]; z++) for (int64_t y = 0; y < ln[1]; y++) for (int64_t x = 0; x < ln[2]; x++)
            S[((size_t)(z + lo[0] - po[0]) * pn[1] + (y + lo[1] - po[1])) * pn[2] + (x + lo[2] - po[2])] = rb[((size_t)z * ln[1] + y) * ln[2] + x] != 0;
        free(rb);
    }
    return 0;
}
static int mrecto_vals(z3 *a, const int64_t po[3], const int64_t pn[3], uint8_t *S, int nthreads) {   /* S (pn, zeroed) = the array's values */
    const z3_meta *m = z3_meta_of(a); int64_t lo[3], ln[3];
    for (int k = 0; k < 3; k++) { lo[k] = po[k] < 0 ? 0 : po[k]; const int64_t e = po[k] + pn[k] > m->shape[k] ? m->shape[k] : po[k] + pn[k]; ln[k] = e - lo[k]; }
    if (ln[0] <= 0 || ln[1] <= 0 || ln[2] <= 0) return 0;
    uint8_t *rb = malloc((size_t)ln[0] * ln[1] * ln[2]);
    if (!rb || z3_read(a, lo, ln, rb, nthreads)) { free(rb); return -1; }
    for (int64_t z = 0; z < ln[0]; z++) for (int64_t y = 0; y < ln[1]; y++)
        memcpy(S + ((size_t)(z + lo[0] - po[0]) * pn[1] + (y + lo[1] - po[1])) * pn[2] + (lo[2] - po[2]), rb + ((size_t)z * ln[1] + y) * ln[2], (size_t)ln[2]);
    free(rb);
    return 0;
}
/* the half labels (see mrecto_ctx): S recto stamps, G verso stamps, both dilated by one voxel (a cube) so a voxel-stepped ray cannot slip
   between the stamps of an oblique mesh */
static int mhalf_read(const mrecto_ctx *c, z3 *base, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads) {
    if (!c->ax || c->ax->n == 0) { fprintf(stderr, "sources: onfly \"half\" needs the source's \"axis\"\n"); return -1; }
    const int R = c->reach + 2; int64_t po[3], pn[3];
    for (int k = 0; k < 3; k++) { po[k] = o[k] - R; pn[k] = n[k] + 2 * R; }
    const size_t np = (size_t)pn[0] * pn[1] * pn[2];
    uint8_t *S = calloc(np, 1), *G = calloc(np, 1), *C = calloc(np, 1), *A = malloc(np), *B = malloc(np);
    int bad = !S || !G || !C || !A || !B || mrecto_codes(base, po, pn, S, nthreads) || mrecto_codes(c->neg, po, pn, G, nthreads) || mrecto_vals(c->ct, po, pn, C, nthreads);
    const int64_t st[3] = {pn[1] * pn[2], pn[2], 1};
    for (int w = 0; w < 2 && !bad; w++) {   /* the one-voxel cube dilation of S, then G (separable max, three passes: the result back in place) */
        uint8_t *M = w ? G : S; const uint8_t *src = M; uint8_t *dst = A;
        for (int ax = 2; ax >= 0; ax--) {
            for (size_t i = 0; i < np; i++) {
                const int64_t q = (int64_t)(i / st[ax]) % pn[ax]; uint8_t v = src[i];
                if (!v && q > 0) v = src[i - st[ax]];
                if (!v && q + 1 < pn[ax]) v = src[i + st[ax]];
                dst[i] = v;
            }
            src = dst; dst = dst == A ? B : A;
        }
        memcpy(M, src, np);
    }
    if (bad) { free(S); free(G); free(C); free(A); free(B); return -1; }
    /* the candidates: within a cube of radius reach of a recto stamp AND of a verso stamp (running counts along each axis, O(1) a voxel;
       the march then runs on the few percent of the papyrus near both: the half dry run was sampler-bound at 27 s a window) */
    for (int w = 0; w < 2; w++) {
        const uint8_t *src0 = w ? G : S; uint8_t *res = w ? B : A; uint8_t *tmp = malloc(np), *t2 = malloc(np);
        if (!tmp || !t2) { free(tmp); free(t2); free(S); free(G); free(C); free(A); free(B); return -1; }
        const uint8_t *src = src0; uint8_t *bufs[3] = {tmp, t2, res};
        for (int ax = 2, pass = 0; ax >= 0; ax--, pass++) {
            uint8_t *dst = bufs[pass]; const int64_t L = pn[ax], sa = st[ax];
            const int64_t na = ax == 0 ? pn[1] : pn[0], nb = ax == 2 ? pn[1] : pn[2];
            for (int64_t a = 0; a < na; a++) for (int64_t b = 0; b < nb; b++) {
                const size_t base = ax == 0 ? (size_t)a * pn[2] + b : ax == 1 ? (size_t)a * pn[1] * pn[2] + b : ((size_t)a * pn[1] + b) * pn[2];
                int cnt = 0;
                for (int64_t q = 0; q < L && q < c->reach; q++) cnt += src[base + q * sa] != 0;
                for (int64_t q = 0; q < L; q++) {
                    if (q + c->reach < L) cnt += src[base + (q + c->reach) * sa] != 0;
                    if (q - c->reach - 1 >= 0) cnt -= src[base + (q - c->reach - 1) * sa] != 0;
                    dst[base + q * sa] = cnt > 0;
                }
            }
            src = dst;
        }
        free(tmp); free(t2);
    }
    const double sc = (double)(1 << c->L);   /* (the axis is in level-0 voxels) */
    for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) for (int64_t x = 0; x < n[2]; x++) {
        const int64_t Z = z + R, Y = y + R, X = x + R; uint8_t v = 255;
        const size_t ic = ((size_t)Z * pn[1] + Y) * pn[2] + X;
        if (A[ic] && B[ic] && C[ic] >= c->iso) {
            double cy, cx; axis_at(c->ax, (o[0] + z + 0.5) * sc, &cy, &cx); cy = cy / sc - 0.5; cx = cx / sc - 0.5;
            const double dy = o[1] + y - cy, dx = o[2] + x - cx, l = sqrt(dy * dy + dx * dx);
            if (l > 0) {
                int dist[2] = {-1, -1};
                for (int w = 0; w < 2; w++) {   /* w 0: inward to a recto stamp, 1: outward to a verso stamp */
                    const double sg = w ? 1.0 : -1.0; const uint8_t *M = w ? G : S; int voids = 0;
                    for (int k = 0; k <= c->reach; k++) {
                        const int64_t yy = Y + (int64_t)llround(sg * k * dy / l), xx = X + (int64_t)llround(sg * k * dx / l);
                        const size_t i = ((size_t)Z * pn[1] + yy) * pn[2] + xx;
                        if (M[i]) { dist[w] = k; break; }
                        if (C[i] < c->iso && ++voids > 1) break;
                    }
                }
                if (dist[0] >= 0 && dist[1] >= 0 && dist[0] != dist[1] && dist[0] + dist[1] <= c->maxsum) v = dist[0] < dist[1] ? 254 : 0;
            }
        }
        out[((size_t)z * n[1] + y) * n[2] + x] = v;
    }
    if (getenv("UFSM_HALF_STATS")) {   /* (dry runs: the label shares of each read) */
        size_t h[3] = {0, 0, 0}, pap = 0; const size_t nn = (size_t)n[0] * n[1] * n[2];
        for (size_t i = 0; i < nn; i++) h[out[i] == 254 ? 0 : out[i] == 0 ? 1 : 2]++;
        for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) for (int64_t x = 0; x < n[2]; x++) pap += C[((size_t)(z + R) * pn[1] + (y + R)) * pn[2] + (x + R)] >= c->iso;
        fprintf(stderr, "half stats: %zu voxels, papyrus %.4f, recto half %.4f, verso half %.4f (of papyrus: labelled %.4f, recto / verso %.3f)\n", nn, (double)pap / nn,
                (double)h[0] / nn, (double)h[1] / nn, pap ? (double)(h[0] + h[1]) / pap : 0.0, h[1] ? (double)h[0] / h[1] : 0.0);
    }
    free(S); free(G); free(C); free(A); free(B);
    return 0;
}
static int mrecto_read(void *ctx, z3 *base, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads) {
    const mrecto_ctx *c = ctx; if (c->half) return mhalf_read(c, base, o, n, out, nthreads);
    const int R = c->known > c->thick ? c->known : c->thick, T = c->thick;
    int64_t po[3], pn[3];
    for (int k = 0; k < 3; k++) { po[k] = o[k] - R; pn[k] = n[k] + 2 * R; }
    const size_t np = (size_t)pn[0] * pn[1] * pn[2]; uint8_t *S = calloc(np, 1), *A = malloc(np), *B = malloc(np), *G = c->neg ? calloc(np, 1) : nullptr;
    if (!S || !A || !B || (c->neg && !G) || mrecto_codes(base, po, pn, S, nthreads) || (G && mrecto_codes(c->neg, po, pn, G, nthreads))) { free(S); free(A); free(B); free(G); return -1; }
    /* the known cube: separable running max of S, radius R, along x, y, z (A <- S, B <- A, A <- B) */
    const int64_t st[3] = {pn[1] * pn[2], pn[2], 1};
    const uint8_t *src = S; uint8_t *dst = A;
    for (int ax = 2; ax >= 0; ax--) {
        for (size_t i = 0; i < np; i++) {
            const int64_t q = (int64_t)(i / st[ax]) % pn[ax]; uint8_t v = 0;
            for (int d = -R; d <= R && !v; d++) { const int64_t qq = q + d; if (qq >= 0 && qq < pn[ax]) v = src[(int64_t)i + d * st[ax]]; }
            dst[i] = v;
        }
        src = dst; dst = dst == A ? B : A;
    }
    const uint8_t *K = src;   /* (three passes: the result is in A) */
    for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) for (int64_t x = 0; x < n[2]; x++) {
        const int64_t Z = z + R, Y = y + R, X = x + R; const size_t i = ((size_t)Z * pn[1] + Y) * pn[2] + X; uint8_t v = 255;
        if (K[i]) {
            v = 0;
            for (int a = -T; a <= T && !v; a++) for (int b = -T; b <= T && !v; b++) for (int d = -T; d <= T && !v; d++)
                if (a * a + b * b + d * d <= T * T && S[((size_t)(Z + a) * pn[1] + (Y + b)) * pn[2] + (X + d)]) v = 254;
        }
        if (G) {   /* the negatives' band (radius thick): 0, or 255 where a positive is there too */
            int g = 0; for (int a = -T; a <= T && !g; a++) for (int b = -T; b <= T && !g; b++) for (int d = -T; d <= T && !g; d++)
                g = a * a + b * b + d * d <= T * T && G[((size_t)(Z + a) * pn[1] + (Y + b)) * pn[2] + (X + d)];
            if (g) v = v == 254 ? 255 : 0;
        }
        out[((size_t)z * n[1] + y) * n[2] + x] = v;
    }
    free(S); free(A); free(B); free(G);
    return 0;
}

static z3 *onfly_codes_open(const source *s, const json *e, const json *of, int extra, int plev, char *key, size_t nkey) {
    key[0] = 0;
    const json *mj = json_get(e, "meshes"); if (!mj && e != of) mj = json_get(of, "meshes");
    const int npool = (int)json_num(json_get(e, "pool2"), json_num(json_get(of, "pool2"), 0));
    z3 *cz = nullptr;
    if (mj) {
        const char *md = json_str(json_get(mj, "dir"), nullptr), *mv = json_str(json_get(mj, "value"), "q.tif"), *mm = json_str(json_get(mj, "map"), nullptr);
        int lv = (int)json_num(json_get(mj, "level"), plev) + extra, pool = 0;
        z3 *ct = md && lv >= 0 && lv < MAXLEV && s->s ? pyramid_open_level(s->s, s->ct_key, lv, s->um, g_cache) : nullptr;
        /* (the CT level only gives the codes' grid: a level only the "ct_mirror" holds, e.g. level 0 of a 2.4 um scan kept on the NAS, w24 2026-11-26) */
        if (!ct && md && lv >= 0 && lv < MAXLEV && s->ct_ms) ct = pyramid_open_level(s->ct_ms, s->ct_mkey, lv, s->um, g_cache);
        if (!ct && extra > 0 && md && s->s && (ct = pyramid_open_level(s->s, s->ct_key, lv - extra, s->um, g_cache))) { lv -= extra; pool = extra; }   /* (no CT level there: the level's codes pooled) */
        cz = ct && mesh_codes_open ? mesh_codes_open(md, mv, mm, lv, ct, 0) : nullptr;
        if (ct && !mesh_codes_open) z3_close(ct);
        if (!cz) { fprintf(stderr, "sources: %s: phase onfly \"meshes\": cannot open %s (value %s, level %d of the CT)\n", s->name, md ? md : "?", mv, lv); return nullptr; }
        const char *mk = mesh_codes_key ? mesh_codes_key(cz) : nullptr;   /* ("b": the bin-search pooling, codes_pool.h, 2026-11-12; now LBL_CODES_POOL) */
        if (mk && snprintf(key, nkey, "%s stamp-v%d pool-v%d-pool%d%s", mk, LBL_MESHCODES_STAMP, LBL_CODES_POOL, npool + pool, npool + pool ? "b" : "") >= (int)nkey) key[0] = 0;   /* (truncated: no cache) */
        for (int q2 = 0; cz && q2 < pool; q2++) { z3 *q = codes_pool2_open(cz); if (!q) { z3_close(cz); cz = nullptr; } else cz = q; }
    } else {
        const char *cr = json_str(json_get(e, "root"), nullptr), *ck = json_str(json_get(e, "key"), "");
        store *cs = cr ? store_open(cr) : nullptr; cz = cs ? z3_open(cs, ck, nullptr) : nullptr;
        if (!cz) { fprintf(stderr, "sources: %s: phase onfly: cannot open the codes %s/%s\n", s->name, cr ? cr : "?", ck); return nullptr; }
        /* the dcache key of stored codes (2026-11-13, scratch1: the stored phase rasters replaced by their codes): the array's path, its
           zarr.json's size and mtime (a rewritten array: a new key), the poolings; since 11-14 also every file of the array (count, bytes,
           newest mtime in ns: a chunk rewritten in place is a new key) and the pooling code's version */
        { char zp[1100], ad[1100]; struct stat st; snprintf(zp, sizeof zp, "%s/%s/zarr.json", cr, ck); snprintf(ad, sizeof ad, "%s/%s", cr, ck);
          if (!strstr(cr, "://") && !stat(zp, &st)) {
              long long nf = 0, nb = 0, mt = 0; arr_generation(ad, 0, &nf, &nb, &mt);
              if (snprintf(key, nkey, "codes %s/%s size %lld mtime %lld files %lld bytes %lld newest %lld pool-v%d pool%db", cr, ck, (long long)st.st_size, (long long)st.st_mtime,
                           nf, nb, mt, LBL_CODES_POOL, extra + npool) >= (int)nkey) key[0] = 0;   /* (truncated: no cache) */
          } }
        for (int q2 = 0; cz && q2 < extra; q2++) { z3 *q = codes_pool2_open(cz); if (!q) { z3_close(cz); cz = nullptr; } else cz = q; }
    }
    for (int q2 = 0; cz && q2 < npool; q2++) { z3 *q = codes_pool2_open(cz); if (!q) { z3_close(cz); cz = nullptr; } else cz = q; }
    if (!cz) fprintf(stderr, "sources: %s: phase onfly: cannot pool the codes\n", s->name);
    return cz;
}
/* the phase of codes cz at rmax rm (owned); behind the derived-array cache when key names the codes (meshes): "cache_dir" (default
   $UFSM_DERIVED_CACHE / ~/.cache/ufsm/derived), "cache_mb" (1024) */
/* c1 (owned; "pair_coarse": 1): the same codes one level coarser, the two-level pair rule (band_onfly.h phase_onfly_open2, level-0 tiles
   with a halo of "pair_h0" voxels, default 12: a 536^3 tile, one 512^3 dcache cell, fits 3072 MB; w24 2026-11-27: the 2.4 um rung's rmax
   160 halo made the onfly labels ~30 s a window; vs the level-0 rule within 2 codes on >= 99.87 % of the voxels, DESIGN.md) */
static z3 *onfly_phase_of(z3 *cz, z3 *c1, float rm, const char *key_, const json *of) {
    const int h0 = (int)json_num(json_get(of, "pair_h0"), 12);
    const int ls = (int)json_num(json_get(of, "pair_coarse"), 1);   /* ("pair_coarse": L, the codes L levels coarser: 1 (2.4 um, w24) or 2 (1.1 um, w11) */
    z3 *z = c1 ? phase_onfly_open2(cz, c1, rm, h0, ls) : phase_onfly_open(cz, rm);
    if (!z) { z3_close(cz); return nullptr; }
    char key[1100];   /* (the two-level rule: its own dcache key) */
    if (snprintf(key, sizeof key, c1 && key_[0] ? (ls == 1 ? "%s two-level-v1 h0 %d" : "%s two-level-v1 h0 %d coarse %d") : "%s", key_, h0, ls) >= (int)sizeof key) return z;   /* (truncated: no cache) */
    if (!key[0] || !z3_open_cached || json_num(json_get(of, "cache"), 1) == 0) return z;   /* ("cache": 0: computed per read, no cache) */

    const char *dcd = json_str(json_get(of, "cache_dir"), dcache_default_dir ? dcache_default_dir() : nullptr);
    /* the cell: the pair rule reads its codes with a halo of rmax + 2, so a 128^3 cell at rmax 160 (the 2.4 um rung) computed 44x its voxels
       (10 workers made no P 1280 batch in 8 minutes on the pod); cells of >= 3 rmax (up to 512: 4.3x at rmax 160) */
    int cell = (int)json_num(json_get(of, "cache_cell"), 0);
    if (cell <= 0) { cell = 128; while (cell < 3 * rm && cell < 512) cell *= 2; }
    /* UFSM_DCACHE_PHASE_DELTA (or "cache_delta"): the cells near-lossless within +-delta (dcache_set_phase; 0 exact, the old key) */
    const char *pde = getenv("UFSM_DCACHE_PHASE_DELTA"); const int pdelta = (int)json_num(json_get(of, "cache_delta"), pde && *pde ? atoi(pde) : 0);
    char k2[1400];   /* (the cell size: the disk files' layout; the pair rule's version: label_versions.h, v1 until 11-14) */
    if (snprintf(k2, sizeof k2, "phase-onfly-pair-v%d rmax %.9g codes %s cell %d", LBL_PHASE_PAIR, rm, key, cell) >= (int)sizeof k2) return z;   /* (truncated: no cache) */
    if (pdelta > 0 && dcache_set_phase) { const size_t l = strlen(k2); snprintf(k2 + l, sizeof k2 - l, " near-lossless delta %d udc-v%d", pdelta, LBL_UDC_CODEC); }
    dcache_pool *pp = json_get(of, "cache_mb") || !z3_open_cached_pool ? nullptr : phase_pool();   /* (an explicit "cache_mb": that spec's own LRU, as before) */
    z3 *zc = pp ? z3_open_cached_pool(z, dcd && *dcd ? dcd : nullptr, k2, cell, pp) : z3_open_cached(z, dcd && *dcd ? dcd : nullptr, k2, cell, (size_t)json_num(json_get(of, "cache_mb"), 1024));
    /* a read's missed cells computed together in boxes of up to "cache_batch" voxels (UFSM_DC_BATCH; default 384: 3^3 cells of 128, the halo
       share 4.5x -> 1.8x at rmax 40; 0 = cell by cell). The onfly phase does not depend on the box read (byte-identical across tilings) */
    const char *eb = getenv("UFSM_DC_BATCH");
    const int be = (int)json_num(json_get(of, "cache_batch"), eb && *eb ? atof(eb) : 384);
    if (zc && be > 0 && dcache_set_batch) dcache_set_batch(zc, be);
    if (zc && pdelta > 0 && dcache_set_phase && dcache_set_phase(zc, pdelta)) fprintf(stderr, "sources: phase onfly: the near-lossless cache (delta %d) is not available on this array\n", pdelta);
    return zc;
}
/* an "onfly" phase spec ({root, key, rmax[, pool2]}, {meshes, rmax}, or {"sets": [...], "tol"}) opened with `extra` more 2x levels of its
   codes at rmax / 2^extra (extra 1: the phase of the next coarser level). plev: the phase's level (the meshes' default codes level).
   *rmx: the largest rmax used. nullptr (reported) on failure */
static z3 *onfly_phase_open(const source *s, const json *of, int extra, int plev, float *rmx) {
    const char *name = s->name;
    const float rm = (float)json_num(json_get(of, "rmax"), 0), div = (float)(1 << extra);
    const json *sj = json_get(of, "sets");   /* "sets": [{"root", "key", "rmax"} | {"meshes", "rmax"}, ...] + "tol" (0.1): the sets' phases fused per
                                                voxel as phase-fuse (band_onfly.h phase_onfly_fuse_open); "root" / "key" then unused */
    *rmx = 0; char key[1024], k1[1024];
    const int coarse = (int)json_num(json_get(of, "pair_coarse"), 0);   /* the two-level pair rule (onfly_phase_of): its codes `coarse` levels coarser */
    if (coarse < 0 || coarse > 3) { fprintf(stderr, "sources: %s: \"pair_coarse\": 0..3\n", name); return nullptr; }
    if (sj && sj->type == J_ARR) {
        z3 *ph[FUSE_MAX]; int np = 0, bad = !sj->n || sj->n > FUSE_MAX;
        for (size_t k = 0; !bad && k < sj->n; k++) {
            const json *e2 = json_at(sj, k);
            const float rm2 = (float)json_num(json_get(e2, "rmax"), rm) / div;
            z3 *c2 = onfly_codes_open(s, e2, of, extra, plev, key, sizeof key), *c21 = c2 && rm2 > 0 && coarse ? onfly_codes_open(s, e2, of, extra + coarse, plev, k1, sizeof k1) : nullptr;
            if (c2 && coarse && !c21) { z3_close(c2); c2 = nullptr; }
            z3 *p2 = c2 && rm2 > 0 ? onfly_phase_of(c2, c21, rm2, key, of) : nullptr;
            if (!p2) { if (c2 && !(rm2 > 0)) z3_close(c2);   /* (onfly_phase_of closes its codes on failure) */ fprintf(stderr, "sources: %s: phase onfly set %zu: no codes or no \"rmax\" > 0\n", name, k); bad = 1; break; }
            ph[np++] = p2; if (rm2 * div > *rmx) *rmx = rm2 * div;
        }
        z3 *z = bad ? nullptr : phase_onfly_fuse_open(ph, np, (float)json_num(json_get(of, "tol"), 0.1));
        if (bad) for (int k = 0; k < np; k++) z3_close(ph[k]);
        if (!z) fprintf(stderr, "sources: %s: phase onfly \"sets\": 1..%d sets of {root, key, rmax} / {meshes, rmax}, one shape\n", name, FUSE_MAX);
        return z;
    }
    z3 *cz = onfly_codes_open(s, of, of, extra, plev, key, sizeof key), *c1 = cz && rm > 0 && coarse ? onfly_codes_open(s, of, of, extra + coarse, plev, k1, sizeof k1) : nullptr;
    if (cz && coarse && rm > 0 && !c1) { z3_close(cz); cz = nullptr; }
    z3 *z = cz && rm > 0 ? onfly_phase_of(cz, c1, rm / div, key, of) : nullptr;
    if (!z) { if (cz && !(rm > 0)) z3_close(cz); fprintf(stderr, "sources: %s: phase onfly: no codes or no \"rmax\" > 0\n", name); }
    *rmx = rm;
    return z;
}
static int g_strict;   /* mgpu: config */
void sources_set_strict(int on) { g_strict = on; }
static void sources_unread_cb(const char *p, void *u) { (void)u; fprintf(stderr, "sources: WARNING: key \"%s\" is not one sources_load reads (a typo?)\n", p); }
static sources *sources_load_(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "sources: cannot open %s\n", path); return nullptr; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *txt = n >= 0 ? malloc((size_t)n + 1) : nullptr;
    if (!txt || fread(txt, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "sources: cannot read %s\n", path); fclose(f); free(txt); return nullptr; }
    txt[n] = 0;
    fclose(f);
    json *j = json_parse(txt, (size_t)n);
    if (!j) {   /* (mini/json 8: a syntax error was reported as a missing "sources" array) */
        const size_t off = json_error_offset(); size_t line = 1, col = 1; for (size_t q = 0; q < off && q < (size_t)n; q++) { if (txt[q] == '\n') { line++; col = 1; } else col++; }
        fprintf(stderr, "sources: %s is not valid JSON (byte %zu, line %zu column %zu; duplicate keys and nan / inf numbers are errors)\n", path, off, line, col);
        free(txt); return nullptr; }
    free(txt);
    const json *arr = json_get(j, "sources");
    if (!arr || arr->type != J_ARR) { fprintf(stderr, "sources: no \"sources\" array in %s\n", path); json_free(j); return nullptr; }
    if (!arr->n) { fprintf(stderr, "sources: the \"sources\" array of %s is empty\n", path); json_free(j); return nullptr; }
    sources *S = calloc(1, sizeof *S);
    S->cache = sdup(json_str(json_get(j, "cache"), nullptr));
    { const char *hs = getenv("UFSM_HOLD_STRICT"); g_hold_strict = (hs && atoi(hs)) || json_num(json_get(j, "holdout_strict"), 0) != 0; }
    if (S->cache) g_cache = S->cache;
    S->n = (int)arr->n;
    S->src = calloc(arr->n, sizeof *S->src);
    if (inkfly_prewarm) {   /* the onfly ink meshes of every source decoded up front on parallel workers (R1E: 57 sources, 399 segments, 70 s serial) */
        const char **sg = calloc(arr->n * NTG + 1, sizeof *sg); int ns = 0;
        for (size_t i = 0; sg && i < arr->n; i++) { const json *tg = json_get(json_at(arr, i), "targets");
            for (size_t k = 0; tg && tg->type == J_OBJ && k < tg->n; k++) { const json *of = tg->items[k] && tg->items[k]->type == J_OBJ ? json_get(tg->items[k], "onfly") : nullptr;
                const char *p = of && !json_get(of, "map") ? json_str(json_get(of, "segments"), nullptr) : nullptr; if (p) sg[ns++] = p; } }
        if (ns) inkfly_prewarm(sg, ns, 0);
        free(sg);
    }
    for (size_t i = 0; i < arr->n; i++) {
        const json *e = json_at(arr, i);
        source *s = &S->src[i];
        {   /* required: "name", "root", "ct" as strings (mini/json 3: a missing root opened the cwd, a missing ct an empty key) */
            const char *rq[3] = {"name", "root", "ct"};
            for (int q = 0; q < 3; q++) { const json *v = json_get(e, rq[q]);
                if (!v || v->type != J_STR || !*v->str) { fprintf(stderr, "sources: %s: source %zu (%s): \"%s\" is required (a non-empty string)\n", path, i,
                                                               json_str(json_get(e, "name"), "unnamed"), rq[q]); json_free(j); sources_free(S); return nullptr; } }
        }
        s->name = sdup(json_str(json_get(e, "name"), "?"));
        s->s = store_open(json_str(json_get(e, "root"), "."));
        s->ct_key = sdup(json_str(json_get(e, "ct"), ""));
        {   /* the per-source numbers: a present key of another type, or a non-finite value, is an error (mini/json 2 / 5b / 7: "weight": "2.0" trained at 1) */
            const char *nk[] = {"um", "weight", "ink_weight", "surf_weight", "surf_only", "trust_band", "iso", "papyrus", "head", "min_level", "max_level", "geometry", "crush_fine", "ct_only", "radial_sign"};
            for (size_t q = 0; q < sizeof nk / sizeof *nk; q++) { const json *v = json_get(e, nk[q]);
                if (v && ((v->type != J_NUM && v->type != J_BOOL) || !isfinite(v->num))) {
                    fprintf(stderr, "sources: %s: \"%s\" must be a finite number\n", s->name, nk[q]); json_free(j); sources_free(S); return nullptr; } }
            const char *sk[] = {"scope", "axis", "holdout_file", "holdout_mode"};
            for (size_t q = 0; q < sizeof sk / sizeof *sk; q++) { const json *v = json_get(e, sk[q]);
                if (v && v->type != J_STR) { fprintf(stderr, "sources: %s: \"%s\" must be a string\n", s->name, sk[q]); json_free(j); sources_free(S); return nullptr; } }
        }
        { const json *mj = json_get(e, "ct_mirror"); const char *mr = json_str(json_get(mj, "root"), nullptr);
          if (mr) { s->ct_ms = store_open(mr); s->ct_mkey = sdup(json_str(json_get(mj, "ct"), s->ct_key)); } }
        { const json *lj = json_get(e, "latvol"); const char *lr = json_str(json_get(lj, "root"), nullptr);
          if (lr) { s->lv_s = store_open(lr); s->lv_key = sdup(json_str(json_get(lj, "ct"), s->ct_key)); } }
        s->um = json_num(json_get(e, "um"), 0);
        s->weight = json_num(json_get(e, "weight"), 1.0);
        s->ink_weight = json_num(json_get(e, "ink_weight"), 1.0);
        s->surf_weight = json_num(json_get(e, "surf_weight"), 1.0); s->surf_only = (int)json_num(json_get(e, "surf_only"), 0);
        if (!(s->surf_weight >= 0)) { fprintf(stderr, "sources: %s: surf_weight must be >= 0\n", s->name); json_free(j); sources_free(S); return nullptr; }
        if (!(s->weight >= 0) || !(s->ink_weight >= 0) || !(s->um >= 0)) { fprintf(stderr, "sources: %s: weight, ink_weight and um must be >= 0\n", s->name); json_free(j); sources_free(S); return nullptr; }
        s->trust_band = (int)json_num(json_get(e, "trust_band"), 0);
        { const char *sc = json_str(json_get(e, "scope"), "global");
          if (!strcmp(sc, "local")) s->scope_local = 1;
          else if (!strcmp(sc, "w4")) s->scope_local = 2;
          else if (strcmp(sc, "global")) { fprintf(stderr, "sources: %s: \"scope\" must be \"local\", \"w4\" or \"global\"\n", s->name); json_free(j); sources_free(S); return nullptr; } }
        s->iso = (int)json_num(json_get(e, "iso"), 0);
        s->pap_level = (int)json_num(json_get(e, "papyrus"), s->iso);
        {   /* "heads": per-head loss multipliers (a number, or {"on": 0|1, "lambda": x}); unknown names are refused (a typo would train a head silently) */
            for (int h = 0; h < SH_N; h++) s->head_w[h] = 1.f;
            const json *hj = json_get(e, "heads"); json_mark_read(hj);   /* (its keys are checked by name below) */
            if (hj && hj->type != J_OBJ) { fprintf(stderr, "sources: %s: \"heads\" must be an object {\"phase\": 1, \"rv\": 0, ...}\n", s->name); json_free(j); sources_free(S); return nullptr; }
            for (size_t k = 0; hj && k < hj->n; k++) {
                const char *nm = hj->keys[k]; const json *v = hj->items[k]; int h = 0;
                while (h < SH_N && strcmp(SHNAME[h], nm)) h++;
                double w = v && v->type == J_NUM ? v->num : v && v->type == J_OBJ ? json_num(json_get(v, "lambda"), 1) * (json_num(json_get(v, "on"), 1) != 0) : -1;
                if (h == SH_N || !(w >= 0 && w <= 1000)) {
                    fprintf(stderr, "sources: %s: \"heads\": \"%s\": a head of", s->name, nm); for (int q = 0; q < SH_N; q++) fprintf(stderr, " %s", SHNAME[q]);
                    fprintf(stderr, ", value a lambda 0..1000 or {\"on\": 0|1, \"lambda\": x}\n"); json_free(j); sources_free(S); return nullptr;
                }
                s->head_w[h] = (float)w;
            }
        }
        s->head = (int)json_num(json_get(e, "head"), 0);
        if (s->head < 0 || s->head > 6) { fprintf(stderr, "sources: %s: head 0..6\n", s->name); json_free(j); sources_free(S); return nullptr; }
        s->min_level = (int)json_num(json_get(e, "min_level"), 0);
        s->max_level = (int)json_num(json_get(e, "max_level"), -1);
        s->geometry = (int)json_num(json_get(e, "geometry"), 1);
        s->crush_fine = (int)json_num(json_get(e, "crush_fine"), -1);
        if (s->crush_fine > 3) { fprintf(stderr, "sources: %s: crush_fine 0..3\n", s->name); json_free(j); sources_free(S); return nullptr; }
        for (int l = 0; l < MAXLEV; l++) s->ct_present[l] = -1; /* unknown until probed */
        const json *tg = json_get(e, "targets");
        for (int c = 0; c < NTG; c++) {
            const json *t = json_get(tg, CHNAME[c]);
            if (!t && c == CH_SHEET) t = json_get(tg, "ink");   /* task unwrap: the ink teacher (prob) in target slot 1 */
            if (!t && c == CH_FIB) t = json_get(tg, "fiber");
            if (!t && c == CH_FIBH) t = json_get(tg, "fiber_h");
            if (!t && c == CH_FIBV) t = json_get(tg, "fiber_v");
            for (int l = 0; l < MAXLEV; l++) s->tgt_present[c][l] = -1;
            if (!t) continue;
            if (t->type == J_OBJ && json_get(t, "onfly") && json_get(json_get(t, "onfly"), "meshes")) {   /* the recto band from meshes (mrecto_read) */
                const json *of = json_get(t, "onfly"), *mj = json_get(of, "meshes");
                const char *md = json_str(json_get(mj, "dir"), nullptr), *mv = json_str(json_get(mj, "value"), "q.tif"), *mm = json_str(json_get(mj, "map"), nullptr);
                const int L = (int)json_num(json_get(mj, "level"), json_num(json_get(of, "level"), 0));
                mrecto_ctx *mc = calloc(1, sizeof *mc); if (mc) { mc->thick = (int)json_num(json_get(of, "thick"), 1); mc->known = (int)json_num(json_get(of, "known"), 4); }
                const json *hj = json_get(of, "half");
                const char *nd = json_str(json_get(json_get(of, "neg"), "dir"), nullptr), *nv = json_str(json_get(json_get(of, "neg"), "value"), "q.tif");
                if (hj && mc) {   /* the half labels: the verso faces take the negatives' slot */
                    if (nd) { fprintf(stderr, "sources: %s/%s: onfly \"half\" and \"neg\" exclude each other\n", s->name, CHNAME[c]); free(mc); json_free(j); sources_free(S); return nullptr; }
                    nd = json_str(json_get(hj, "dir"), nullptr); nv = json_str(json_get(hj, "value"), "q.tif");
                    mc->half = 1; mc->reach = (int)json_num(json_get(hj, "reach"), 12); mc->maxsum = (int)json_num(json_get(hj, "maxsum"), 14); mc->iso = s->iso > 0 ? s->iso : 64; mc->L = L;
                    mc->ax = &s->ax;   /* (loaded after the targets; checked below) */
                    if (!nd || mc->reach < 1 || mc->reach > 32 || mc->maxsum < 2) { fprintf(stderr, "sources: %s/%s: onfly \"half\" needs a \"dir\", reach 1..32, maxsum >= 2\n", s->name, CHNAME[c]); free(mc); json_free(j); sources_free(S); return nullptr; }
                    if (!(mc->ct = pyramid_open_level(s->s, s->ct_key, L, s->um, g_cache))) { fprintf(stderr, "sources: %s/%s: onfly \"half\": cannot open CT level %d\n", s->name, CHNAME[c], L); free(mc); json_free(j); sources_free(S); return nullptr; }
                }
                if (c != CH_RECTO || !md || !mc || L < 0 || L >= MAXLEV || mc->thick < 0 || mc->known < 1 || mc->known > 32 || !mesh_codes_open) {
                    fprintf(stderr, "sources: %s/%s: an onfly \"meshes\" target is \"recto\" with a \"dir\", level 0..%d, thick >= 0, known 1..32 (and meshcodes.o)\n", s->name, CHNAME[c], MAXLEV - 1);
                    mrecto_free(mc); json_free(j); sources_free(S); return nullptr; }
                z3 *ct = pyramid_open_level(s->s, s->ct_key, L, s->um, g_cache), *cz = ct ? mesh_codes_open(md, mv, mm, L, ct, 0) : nullptr;
                if (cz && nd) {   /* (its own CT handle: a mesh-codes array owns and closes its base) */
                    z3 *ct2 = pyramid_open_level(s->s, s->ct_key, L, s->um, g_cache);
                    if (!ct2 || !(mc->neg = mesh_codes_open(nd, nv, mm, L, ct2, 0))) { z3_close(cz); cz = nullptr; }   /* (ct2: taken over, closed on failure too) */
                }
                z3 *z = cz ? z3_open_derived(cz, 255, mrecto_read, mc, mrecto_free) : nullptr;
                if (!z) { if (cz) z3_close(cz); mrecto_free(mc); fprintf(stderr, "sources: %s/%s: cannot open the onfly meshes %s (level %d of the CT)\n", s->name, CHNAME[c], md, L); json_free(j); sources_free(S); return nullptr; }
                if (mc->half) fprintf(stderr, "sources: %s/%s: recto / verso HALVES on the fly: recto faces %s, verso faces %s (level %d): papyrus (CT >= %d) of the sheets with both faces "
                                      "within %d radial voxels each (sum <= %d): 254 recto half, 0 verso half, 255 elsewhere\n", s->name, CHNAME[c], md, nd, L, mc->iso, mc->reach, mc->maxsum);
                else fprintf(stderr, "sources: %s/%s: recto on the fly from the meshes %s (value %s, level %d): 254 within %d voxels, 0 within %d, unknown beyond%s%s\n",
                        s->name, CHNAME[c], md, mv, L, mc->thick, mc->known, nd ? "; 0 on the negatives " : "", nd ? nd : "");
                s->tgt_prob[c] = s->tgt_prob254[c] = 1; s->tgt_min_level[c] = L; s->tgt_key[c] = strdup("onfly");
                for (int l = 0; l < MAXLEV; l++) s->tgt_present[c][l] = 0;
                s->tgt[c][L] = z; s->tgt_present[c][L] = 1;
                continue;
            }
            if (t->type == J_OBJ && json_get(t, "onfly")) {   /* {"onfly": {"segments", "level", "iso", "face", "holdout_file", "cache_mb"}}: the human-ink splat
                                                                 computed per chunk on first read (inksplat.h inkfly_open; == ink-splat --face --merge) */
                if (!inkfly_open) { fprintf(stderr, "sources: %s/%s: an onfly ink target needs inksplat.o in this binary\n", s->name, CHNAME[c]); json_free(j); sources_free(S); return nullptr; }
                const json *of = json_get(t, "onfly"); inksplat_cfg ic; inksplat_defaults(&ic); ic.face = 1; ic.soft_y = s->surf_only;
                ic.level = (int)json_num(json_get(of, "level"), 1); ic.iso = (int)json_num(json_get(of, "iso"), s->iso > 0 ? s->iso : 64); ic.ct_um = s->um; ic.cache = g_cache;
                { const char *vm = json_str(json_get(of, "validation"), "exclude"); ic.val_mode = !strcmp(vm, "only") ? 2 : !strcmp(vm, "off") ? 0 : 1; }   /* the segments' "validation" rasters: held out per pixel */
                const json *fa = json_get(of, "face"); if (fa && fa->n == 2) { ic.face_a = json_num(json_at(fa, 0), -6); ic.face_b = json_num(json_at(fa, 1), 0); }
                const char *sg = json_str(json_get(of, "segments"), nullptr), *hf = json_str(json_get(of, "holdout_file"), json_str(json_get(e, "holdout_file"), nullptr));
                const int L = ic.level;
                /* "map": a reg.json from the segments' scan to this one (1.1 um teachers from the 2.4 um human segments, 2026-11-22): the meshes
                   through it, the face distances x "map_dist" (default the affine's scale), the held-out boxes named by the map's coarse scan mapped
                   in (inkfly_map_boxes, + "map_pad" voxels, default 4) */
                ic.map = json_str(json_get(of, "map"), nullptr); ic.map_dist = json_num(json_get(of, "map_dist"), 0);
                char hkey[512]; snprintf(hkey, sizeof hkey, "%s", s->ct_key);
                if (ic.map && inkfly_map_coarse(ic.map, hkey, sizeof hkey, nullptr)) { json_free(j); sources_free(S); return nullptr; }
                if (!sg || !(s->um > 0) || L < 0 || L + 1 >= MAXLEV || (hf && inkfly_holdouts(hf, hkey, &ic)) ||
                    (ic.map && inkfly_map_boxes(ic.map, ic.excl, ic.nexcl, json_num(json_get(of, "map_pad"), 4)))) {
                    fprintf(stderr, "sources: %s/%s: onfly needs \"segments\", the source's \"um\", level 0..%d (and a readable holdout_file / map)\n", s->name, CHNAME[c], MAXLEV - 2);
                    json_free(j); sources_free(S); return nullptr; }
                if (ic.map) fprintf(stderr, "sources: %s/%s: the segments through the map %s (%d held-out boxes of %s mapped)\n", s->name, CHNAME[c], ic.map, ic.nexcl, src_base(hkey));
                ic.excl_cells_only = 1;   /* (eval audit #2: the boxes are masked by the sampler, every label type; the ink inside them stays for validation) */
                z3 *ct = pyramid_open_level(s->s, s->ct_key, L, s->um, g_cache), *ct1 = pyramid_open_level(s->s, s->ct_key, L + 1, s->um, g_cache);
                ic.ct_root = json_str(json_get(e, "root"), "."); ic.ct_key = s->ct_key;   /* (named in the derived cache's key) */
                const char *dcd = json_str(json_get(of, "cache_dir"), dcache_default_dir ? dcache_default_dir() : nullptr);   /* the disk cache (dcache.h): "cache_dir" ("off": none), $UFSM_DERIVED_CACHE, ~/.cache/ufsm/derived */
                z3 *z = ct ? inkfly_open(ct, sg, &ic, (size_t)json_num(json_get(of, "cache_mb"), 2048), dcd && *dcd && strcmp(dcd, "off") && strcmp(dcd, "0") ? dcd : nullptr, &s->ink_fly[c]) : nullptr;
                if (!z) { if (ct1) z3_close(ct1); fprintf(stderr, "sources: %s/%s: cannot open the onfly ink target %s\n", s->name, CHNAME[c], sg); json_free(j); sources_free(S); return nullptr; }
                s->tgt_prob[c] = s->tgt_prob254[c] = 1; s->tgt_min_level[c] = L; s->tgt_key[c] = strdup("onfly");
                {   /* (the stored-set keys an onfly entry may carry: "encoding" must say what onfly makes, "min_level" its level) */
                    const json *ej = json_get(t, "encoding"), *mj = json_get(t, "min_level");
                    if ((ej && strcmp(json_str(ej, ""), "prob254")) || (mj && (int)json_num(mj, -1) != L)) {
                        fprintf(stderr, "sources: %s/%s: an onfly ink target is \"encoding\": \"prob254\" at \"min_level\" %d (its \"level\")\n", s->name, CHNAME[c], L);
                        json_free(j); sources_free(S); return nullptr; } }
                for (int l = 0; l < MAXLEV; l++) s->tgt_present[c][l] = 0;
                s->tgt[c][L] = z; s->tgt_present[c][L] = 1;
                if (ct1) { s->tgt[c][L + 1] = inkfly_open_pooled(ct1, z, 0); s->tgt_present[c][L + 1] = s->tgt[c][L + 1] != nullptr; }   /* (closed before level L: sources_free goes up the levels? see below) */
                if (hf && ic.nexcl > 0 && json_num(json_get(of, "val_twin"), 1) != 0) {   /* the validation twin: the same labels with no held-out exclusions (a failure leaves the val ink unknown, as before) */
                    inksplat_cfg iv = ic; iv.nexcl = 0;
                    z3 *cv = pyramid_open_level(s->s, s->ct_key, L, s->um, g_cache), *cv1 = pyramid_open_level(s->s, s->ct_key, L + 1, s->um, g_cache), *zv = nullptr;
                    void *hv = nullptr;
                    if (cv) zv = inkfly_open(cv, sg, &iv, (size_t)json_num(json_get(of, "cache_mb"), 2048), dcd && *dcd && strcmp(dcd, "off") && strcmp(dcd, "0") ? dcd : nullptr, &hv);
                    if (zv) { s->tgt_val[c][L] = zv; if (cv1) s->tgt_val[c][L + 1] = inkfly_open_pooled(cv1, zv, 0); }
                    else { if (cv1) z3_close(cv1); fprintf(stderr, "sources: %s/%s: the validation twin of the ink target failed (val ink stays unknown in the holdouts)\n", s->name, CHNAME[c]); } }
                continue;
            }
            if (t->type == J_STR) { s->tgt_key[c] = strdup(t->str); continue; }
            const json *fj = json_get(t, "fibre");
            if (fj) {   /* the fibre planes on the fly: no stored raster */
                struct fib_spec *f = calloc(1, sizeof *f); const char *pl = json_str(json_get(fj, "plane"), "");
                f->afv = sdup(json_str(json_get(fj, "afv"), nullptr)); f->extra = sdup(json_str(json_get(fj, "extra"), ""));
                f->map = sdup(json_str(json_get(fj, "map"), nullptr)); f->tr = sdup(json_str(json_get(fj, "tr"), nullptr));
                f->rad = json_num(json_get(fj, "radius"), 2); f->guard = json_num(json_get(fj, "guard"), 3); f->ring = json_num(json_get(fj, "ring"), 0);
                f->iso = (int)json_num(json_get(fj, "iso"), 64); f->plane = !strcmp(pl, "V");
                f->piso = (int)json_num(json_get(fj, "pos_iso"), s->iso > 0 ? s->iso : 64);   /* (data audit lower: positives below it are unknown; "pos_iso": -1 keeps them) */
                if (!f->afv || (strcmp(pl, "H") && strcmp(pl, "V")) || !(f->rad > 0) || f->guard < 0 || f->ring < 0 || f->rad + f->guard + f->ring > 15) {
                    fprintf(stderr, "sources: %s/%s: \"fibre\": {\"afv\": PATH, \"plane\": \"H\" | \"V\", radius 2, guard 3, ring 0 (radius + guard + ring <= 15), iso 64, extra, map | tr}\n", s->name, CHNAME[c]);
                    free(f); json_free(j); sources_free(S); return nullptr;
                }
                s->tgt_fib[c] = f; s->tgt_key[c] = strdup("#fibre"); s->tgt_prob[c] = s->tgt_prob254[c] = 1;
                continue;
            }
            {   /* mini/json 4: an unknown encoding ("Binary", "prob_254") read the target as raw bytes */
                const json *ej = json_get(t, "encoding"); const char *en = json_str(ej, "");
                if ((ej && ej->type != J_STR) || (*en && strcmp(en, "binary") && strcmp(en, "prob254") && strcmp(en, "prob") && strcmp(en, "side-votes") && strcmp(en, "side"))) {
                    fprintf(stderr, "sources: %s/%s: \"encoding\" is one of binary, prob254, prob, side, side-votes (absent: raw bytes), not \"%s\"\n", s->name, CHNAME[c], en);
                    json_free(j); sources_free(S); return nullptr; }
            }
            s->tgt_binary[c] = !strcmp(json_str(json_get(t, "encoding"), ""), "binary");
            s->tgt_prob254[c] = !strcmp(json_str(json_get(t, "encoding"), ""), "prob254");   /* p * 254, 255 = unknown: read as stored */
            s->tgt_prob[c] = !strcmp(json_str(json_get(t, "encoding"), ""), "prob") || s->tgt_prob254[c];
            s->tgt_votes[c] = !strcmp(json_str(json_get(t, "encoding"), ""), "side-votes");
            s->tgt_side[c] = !strcmp(json_str(json_get(t, "encoding"), ""), "side") || s->tgt_votes[c];
            if (s->tgt_votes[c]) {   /* src/votes.h: a side array is a vote array of one set, so either kind of array works here */
                const json *vj = json_get(t, "votes");
                const char *rule = json_str(json_get(vj, "rule"), "unanimous");
                const double vmin = json_num(json_get(vj, "min"), 1), soft = json_num(json_get(vj, "soft"), 0);
                const int majority = !strcmp(rule, "majority");
                if ((!majority && strcmp(rule, "unanimous")) || !(vmin >= 1 && vmin <= VOTE_MAX) || vmin != (int)vmin || (soft != 0 && soft != 1)) {
                    fprintf(stderr, "sources: %s: \"votes\": {\"rule\": \"unanimous\" | \"majority\", \"min\": 1..15, \"soft\": 0 | 1}\n", s->name);
                    json_free(j); sources_free(S); return nullptr;
                }
                s->tgt_votes_soft[c] = soft != 0;
                if (soft) for (int k = 0; k < 256; k++) {
                    int r, v; vote_split((uint8_t)k, &r, &v);
                    s->tgt_vote_lut[c][k] = r + v >= (int)vmin ? (uint8_t)((254 * r + (r + v) / 2) / (r + v)) : 255;
                } else vote_side_lut(majority ? VOTE_MAJORITY : VOTE_UNANIMOUS, (int)vmin, s->tgt_vote_lut[c]);
            }
            if (s->tgt_side[c] && (c != CH_RECTO || s->iso <= 0)) {
                fprintf(stderr, "sources: %s: \"encoding\": \"side\" is a recto target and needs the source's void cutoff \"iso\"\n", s->name); json_free(j); sources_free(S); return nullptr;
            }
            double target_min = json_num(json_get(t, "min_level"), 0);
            if (!isfinite(target_min) || target_min < 0 || target_min >= MAXLEV || target_min != (int)target_min ||
                (target_min && !s->tgt_binary[c] && !s->tgt_prob[c] && !s->tgt_side[c])) {
                fprintf(stderr, "sources: %s/%s: invalid target min_level (binary or prob targets only)\n", s->name, CHNAME[c]);
                json_free(j); sources_free(S); return nullptr;
            }
            s->tgt_min_level[c] = (int)target_min;
            s->tgt_erode[c] = (int)json_num(json_get(t, "erode"), 0); s->tgt_dilate[c] = (int)json_num(json_get(t, "dilate"), 0);
            if (s->tgt_erode[c] < 0 || s->tgt_erode[c] > 84 || s->tgt_dilate[c] < 0 || s->tgt_dilate[c] > 84 || ((s->tgt_erode[c] || s->tgt_dilate[c]) && !s->tgt_binary[c])) {
                fprintf(stderr, "sources: %s/%s: erode / dilate 0..84 voxels, binary targets only\n", s->name, CHNAME[c]); json_free(j); sources_free(S); return nullptr;
            }
            const char *troot = json_str(json_get(t, "root"), nullptr);
            if (troot) s->tgt_store[c] = store_open(troot);
            const char *grp = json_str(json_get(t, "group"), nullptr);
            if (grp) { s->tgt_key[c] = strdup(grp); continue; }
            const json *org = json_get(t, "origins");
            if (!org || org->type != J_ARR) { fprintf(stderr, "sources: %s/%s: need a string, {root, group} or {regions|array, size, origins}\n", s->name, CHNAME[c]); json_free(j); sources_free(S); return nullptr; }
            for (size_t k = 0; k < org->n; k++) { const json *oe = json_at(org, k); int ok = oe && oe->type == J_ARR && (oe->n == 3 || oe->n == 4);
                for (size_t d = 0; ok && d < oe->n; d++) ok = json_at(oe, d)->type == J_NUM;
                if (!ok) { fprintf(stderr, "sources: %s/%s: origin %zu is not [z, y, x] or [z, y, x, size] numbers\n", s->name, CHNAME[c], k); json_free(j); sources_free(S); return nullptr; } }
            regions *r = calloc(1, sizeof *r);
            r->dir = sdup(json_str(json_get(t, "regions"), ""));
            r->array = sdup(json_str(json_get(t, "array"), nullptr));
            r->size = (int)json_num(json_get(t, "size"), 1024);
            r->n = (int)org->n;
            r->origin = calloc(org->n, sizeof *r->origin);
            r->rsize = calloc(org->n, sizeof *r->rsize);
            for (size_t k = 0; k < org->n; k++) {
                for (int d = 0; d < 3; d++) r->origin[k][d] = (int64_t)json_num(json_at(json_at(org, k), (size_t)d), 0);
                r->rsize[k] = (int)json_num(json_at(json_at(org, k), 3), r->size);
            }
            s->reg[c] = r;
            s->reg_z[c] = calloc(org->n, sizeof(z3 *));
        }
        const json *bt = json_get(tg, "band");
        if (bt) {
            const char *broot = json_str(json_get(bt, "root"), nullptr), *bkey = json_str(json_get(bt, "key"), "4.8");
            s->band_radius = (float)json_num(json_get(bt, "radius"), 80); s->band_span = (float)json_num(json_get(bt, "span"), 75);
            const json *pt0 = json_get(bt, "phase");
            s->phase_only = !broot && pt0 && json_get(pt0, "level");   /* (also an "onfly" phase: the codes are read through it) */   /* phase-only: the band handle aliases the stored phase (below) */
            store *bs = broot ? store_open(broot) : nullptr;
            s->band = bs ? z3_open(bs, bkey, nullptr) : nullptr;
            if ((!s->band && !s->phase_only) || !(s->band_radius > 0) || !(s->band_span >= 0)) {
                fprintf(stderr, "sources: %s: cannot open band target %s/%s (%s)\n", s->name, broot ? broot : "?", bkey, z3_error());
                json_free(j); sources_free(S); return nullptr;
            }
            const json *pt = json_get(bt, "phase");
            if (pt) {
                const char *proot = json_str(json_get(pt, "root"), nullptr), *pkey = json_str(json_get(pt, "key"), "4.8");
                store *ps = proot ? store_open(proot) : nullptr;
                s->phase = ps ? z3_open(ps, pkey, nullptr) : nullptr;
                if (s->phase) { char *e = nullptr; const double ku = strtod(pkey, &e); if (e && !*e && ku > 0) { s->phase_store = ps; s->phase_key_um = ku; } }
                const json *of = json_get(pt, "onfly");   /* {"root", "key", "rmax"}: the pair-rule phase computed from these codes on read
                                                             (band_onfly.h; byte-identical to phase-raster --pair 1 on the codes' grid) */
                if (of && !s->phase) {
                    float rmx = 0;
                    if (!(s->phase = onfly_phase_open(s, of, 0, (int)json_num(json_get(pt, "level"), 1), &rmx))) { json_free(j); sources_free(S); return nullptr; }
                    s->phase_onfly = rmx;
                }
                const json *wp = json_get(e, "wpts");   /* the GT winding points: the fine + coarse mesh codes of the onfly sets listed, at the phase's level (a "root" / "key" array: tests) */
                if (wp) {
                    const json *sj2 = of ? json_get(of, "sets") : nullptr, *lst = json_get(wp, "sets"); const char *wr2 = json_str(json_get(wp, "root"), nullptr);
                    const int plv = (int)json_num(json_get(pt, "level"), 1); int bad = 0;
                    if (wr2) { store *ws2 = store_open(wr2); s->wcodes[0] = ws2 ? z3_open(ws2, json_str(json_get(wp, "key"), "0"), nullptr) : nullptr; s->nwc = s->wcodes[0] ? 1 : 0; bad = !s->nwc; }
                    else {
                        const int nl = lst && lst->type == J_ARR ? (int)lst->n : 1;
                        for (int q = 0; q < nl && q < 2 && !bad; q++) {
                            const int kk = lst && lst->type == J_ARR ? (int)json_num(json_at(lst, (size_t)q), 0) : (int)json_num(json_get(wp, "set"), 0);
                            const json *e2 = sj2 && sj2->type == J_ARR ? json_at(sj2, (size_t)kk) : of, *mj = e2 ? json_get(e2, "meshes") : nullptr;
                            const char *md = mj ? json_str(json_get(mj, "dir"), nullptr) : nullptr, *mv = mj ? json_str(json_get(mj, "value"), "q.tif") : "q.tif", *mm = mj ? json_str(json_get(mj, "map"), nullptr) : nullptr;
                            z3 *c1 = md && plv >= 0 && plv < MAXLEV && s->s ? pyramid_open_level(s->s, s->ct_key, plv, s->um, g_cache) : nullptr, *c2 = md && plv >= 0 && plv < MAXLEV && s->s ? pyramid_open_level(s->s, s->ct_key, plv, s->um, g_cache) : nullptr;
                            if (!c1 && md && s->ct_ms) c1 = pyramid_open_level(s->ct_ms, s->ct_mkey, plv, s->um, g_cache);
                            if (!c2 && md && s->ct_ms) c2 = pyramid_open_level(s->ct_ms, s->ct_mkey, plv, s->um, g_cache);
                            if (!c1 || !c2 || !mesh_codes_open) { z3_close(c1); z3_close(c2); bad = 1; break; }
                            s->wcodes[q] = mesh_codes_open(md, mv, mm, plv, c1, 0); s->wcoarse[q] = mesh_codes_open(md, mv, mm, plv, c2, -2);
                            if (!s->wcodes[q] || !s->wcoarse[q]) bad = 1; else s->nwc = q + 1;
                        }
                    }
                    if (bad) { fprintf(stderr, "sources: %s: \"wpts\": cannot open the fine / coarse mesh codes of the onfly sets (level %d)\n", s->name, plv); json_free(j); sources_free(S); return nullptr; }
                }
                s->phase_level = (int)json_num(json_get(pt, "level"), 1); s->phase_direct = json_get(pt, "level") != nullptr;
                if (of && s->phase_onfly > 0 && s->phase_level + 1 < MAXLEV) {   /* the next coarser level (the scale rungs): the same rule on the codes
                    pooled once more at half rmax (byte-identical to phase-raster --gs 4 of a 2x coarser raster), not the phase pooled */
                    float r1 = 0; s->phase_pl[s->phase_level + 1] = onfly_phase_open(s, of, 1, s->phase_level, &r1);
                    if (!s->phase_pl[s->phase_level + 1]) { json_free(j); sources_free(S); return nullptr; }
                }
                const double sg = json_num(json_get(pt, "phase_sign"), 1);
                if (sg != 1 && sg != -1) { fprintf(stderr, "sources: %s: \"phase_sign\" must be 1 or -1\n", s->name); json_free(j); sources_free(S); return nullptr; }
                s->phase_sign = (int)sg;
                if (s->phase_only) {
                    if (!s->phase || s->phase_level < 0 || s->phase_level >= MAXLEV) {
                        fprintf(stderr, "sources: %s: phase-only band: cannot open the stored phase %s/%s, or level not 0..%d\n", s->name, proot ? proot : "?", pkey, MAXLEV - 1);
                        json_free(j); sources_free(S); return nullptr;
                    }
                    s->band = s->phase;   /* (sources_free closes it once) */
                }
                const z3_meta *bm = z3_meta_of(s->band), *pm = s->phase ? z3_meta_of(s->phase) : nullptr;
                const int sh = s->phase_level - 1;   /* the label grid is level 1: shapes halve per level above it */
                if (s->phase_only) {}
                else if (pm && sh == -1) {   /* the phase on the level-0 grid (labels at the training level): twice the label grid */
                    if ((pm->shape[0] + 1) >> 1 != bm->shape[0] || (pm->shape[1] + 1) >> 1 != bm->shape[1] || (pm->shape[2] + 1) >> 1 != bm->shape[2]) {
                        fprintf(stderr, "sources: %s: the level-0 stored phase %s/%s is not twice the band codes' shape\n", s->name, proot ? proot : "?", pkey);
                        json_free(j); sources_free(S); return nullptr;
                    }
                }
                else if (!pm || sh < 0 || sh > 4 ||pm->shape[0] != (bm->shape[0] + (1 << sh) - 1) >> sh || pm->shape[1] != (bm->shape[1] + (1 << sh) - 1) >> sh || pm->shape[2] != (bm->shape[2] + (1 << sh) - 1) >> sh) {
                    fprintf(stderr, "sources: %s: cannot open the stored phase %s/%s or its shape differs from the band codes'\n", s->name, proot ? proot : "?", pkey);
                    json_free(j); sources_free(S); return nullptr;
                }
                const json *ig = json_get(pt, "ignore");   /* a mask on the stored phase's grid: nonzero = not trained on */
                if (ig) {
                    const char *ir = json_str(json_get(ig, "root"), nullptr), *ik = json_str(json_get(ig, "key"), "");
                    store *is = ir ? store_open(ir) : nullptr; s->phase_ign = is ? z3_open(is, ik, nullptr) : nullptr;
                    const z3_meta *im = s->phase_ign ? z3_meta_of(s->phase_ign) : nullptr;
                    if (!im || memcmp(im->shape, pm->shape, sizeof im->shape)) {
                        fprintf(stderr, "sources: %s: cannot open the phase ignore mask %s/%s or its shape differs from the stored phase's\n", s->name, ir ? ir : "?", ik);
                        json_free(j); sources_free(S); return nullptr;
                    }
                }
                const json *pw = json_get(pt, "weight");   /* confidence on the stored phase's grid: 0..255 = keep probability per 8^3 block */
                if (pw) {
                    const char *wr = json_str(json_get(pw, "root"), nullptr), *wk = json_str(json_get(pw, "key"), "");
                    store *ws = wr ? store_open(wr) : nullptr; s->phase_wt = ws ? z3_open(ws, wk, nullptr) : nullptr;
                    const z3_meta *wm = s->phase_wt ? z3_meta_of(s->phase_wt) : nullptr;
                    if (!wm || memcmp(wm->shape, pm->shape, sizeof wm->shape)) {
                        fprintf(stderr, "sources: %s: cannot open the phase weight %s/%s or its shape differs from the stored phase's\n", s->name, wr ? wr : "?", wk);
                        json_free(j); sources_free(S); return nullptr;
                    }
                }
                const json *wt = json_get(bt, "winding");   /* the winding mod 14 on the stored phase's grid */
                if (wt) {
                    const char *wroot = json_str(json_get(wt, "root"), nullptr), *wkey = json_str(json_get(wt, "key"), pkey);
                    store *ws = wroot ? store_open(wroot) : nullptr;
                    s->wind = ws ? z3_open(ws, wkey, nullptr) : nullptr;
                    const z3_meta *wm = s->wind ? z3_meta_of(s->wind) : nullptr;
                    if (!wm || memcmp(wm->shape, pm->shape, sizeof wm->shape)) {
                        fprintf(stderr, "sources: %s: cannot open the winding raster %s/%s or its shape differs from the stored phase's\n", s->name, wroot ? wroot : "?", wkey);
                        json_free(j); sources_free(S); return nullptr;
                    }
                }
            }
        }
        const json *aj = json_get(e, "aux");
        if (aj) {
            const char *ar = json_str(json_get(aj, "root"), nullptr), *ak = json_str(json_get(aj, "key"), "9.6");
            store *as = ar ? store_open(ar) : nullptr;
            s->aux = as ? z3_open(as, ak, nullptr) : nullptr; s->aux_level = (int)json_num(json_get(aj, "level"), 2);
            if (!s->aux) { fprintf(stderr, "sources: %s: cannot open the aux volume %s/%s\n", s->name, ar ? ar : "?", ak); json_free(j); sources_free(S); return nullptr; }
        }
        const json *vj = json_get(e, "view");   /* scan fusion: the second-scan view (opened by the sampler, src/view.h) */
        if (vj) { s->view = 1; s->view_level = (int)json_num(json_get(vj, "level"), 0); const char *vm = json_str(json_get(vj, "map"), nullptr); s->view_map = vm ? strdup(vm) : nullptr; }
        const json *xj = json_get(e, "xscan");   /* --aug-xscan partner scans (opened by the sampler) */
        if (xj && xj->type == J_ARR) for (size_t k = 0; k < xj->n && s->nxs < 4; k++) {
            const json *xe = json_at(xj, k); const char *xm = xe && xe->type == J_STR ? json_str(xe, nullptr) : json_str(json_get(xe, "map"), nullptr);
            if (!xm) { fprintf(stderr, "sources: %s: xscan entries are {\"map\": REG.json}\n", s->name); json_free(j); sources_free(S); return nullptr; }
            s->xs_map[s->nxs++] = strdup(xm);
        }
        const json *fj = json_get(e, "focus");   /* {"map": RAW, "w": K}: the sampler's packing focus (map grid in RAW.json) */
        if (fj) {
            const char *fp = json_str(json_get(fj, "map"), nullptr); s->focus_w = (float)json_num(json_get(fj, "w"), 0);
            char jp[1200]; snprintf(jp, sizeof jp, "%s.json", fp ? fp : "");
            FILE *jf = fp ? fopen(jp, "rb") : nullptr; char jb[4096] = {0}; size_t jn = jf ? fread(jb, 1, sizeof jb - 1, jf) : 0; if (jf) fclose(jf);
            json *g = jn ? json_parse(jb, jn) : nullptr; size_t tot = 1;
            for (int d = 0; d < 3; d++) { s->focus_grid[d] = g ? (int64_t)json_num(json_at(json_get(g, "grid"), (size_t)d), 0) : 0; tot *= (size_t)(s->focus_grid[d] > 0 ? s->focus_grid[d] : 0); }
            json_free(g);
            FILE *mf = tot && fp ? fopen(fp, "rb") : nullptr;
            s->focus = mf ? malloc(tot) : nullptr;
            if (!s->focus || fread(s->focus, 1, tot, mf) != tot || !(s->focus_w >= 0)) {
                fprintf(stderr, "sources: %s: cannot read the focus map %s (and %s with its grid), or w < 0\n", s->name, fp ? fp : "?", jp);
                if (mf) { fclose(mf); } json_free(j); sources_free(S); return nullptr;
            }
            fclose(mf);
        }
        const json *hj = json_get(e, "hard");   /* {"map": RAW, "frac": F}: hard-spot draws (ufsm hard-map; grid, lev, um in RAW.json) */
        if (hj) {
            const char *hp = json_str(json_get(hj, "map"), nullptr); s->hard_frac = (float)json_num(json_get(hj, "frac"), -1);
            char jp[1200]; snprintf(jp, sizeof jp, "%s.json", hp ? hp : "");
            FILE *jf = hp ? fopen(jp, "rb") : nullptr; char jb[4096] = {0}; size_t jn = jf ? fread(jb, 1, sizeof jb - 1, jf) : 0; if (jf) fclose(jf);
            json *g = jn ? json_parse(jb, jn) : nullptr; size_t tot = 1;
            for (int d = 0; d < 3; d++) { s->hard_grid[d] = g ? (int64_t)json_num(json_at(json_get(g, "grid"), (size_t)d), 0) : 0; tot *= (size_t)(s->hard_grid[d] > 0 ? s->hard_grid[d] : 0); }
            s->hard_lev = g ? (int)json_num(json_get(g, "lev"), -1) : -1; s->hard_um = g ? json_num(json_get(g, "um"), 0) : 0;
            const char *hct = g ? json_str(json_get(g, "ct"), "") : "";   /* (the map's scan, when it names one: the same CT basename) */
            if (hct && *hct) { char a[512]; snprintf(a, sizeof a, "%s", src_base(hct));
                if (strcmp(a, src_base(s->ct_key))) { fprintf(stderr, "sources: %s: the hard map %s is of the scan %s, not this source's %s\n", s->name, hp, a, src_base(s->ct_key)); json_free(g); json_free(j); sources_free(S); return nullptr; } }
            json_free(g);
            FILE *hf = tot && hp && s->hard_lev >= 0 && s->hard_lev < 20 && s->hard_um > 0 ? fopen(hp, "rb") : nullptr;
            s->hard = hf ? malloc(tot) : nullptr;
            if (!s->hard || fread(s->hard, 1, tot, hf) != tot || !(s->hard_frac >= 0 && s->hard_frac <= 1)) {
                fprintf(stderr, "sources: %s: cannot read the hard map %s (and %s with its grid, lev and um), or \"frac\" missing / outside [0, 1]\n", s->name, hp ? hp : "?", jp);
                if (hf) { fclose(hf); } json_free(j); sources_free(S); return nullptr;
            }
            fclose(hf);
        }
        { const json *zb = json_get(e, "zboost"); if (zb) { s->zb_below = (int64_t)json_num(json_get(zb, "below"), 0); s->zb_k = (float)json_num(json_get(zb, "k"), 1); } }
        const json *mj = json_get(e, "mask");   /* {"map": RAW, "min": 2}: ufsm scanprep's cell mask (grid and lev in RAW.json) */
        if (mj) {
            const char *mp = json_str(json_get(mj, "map"), nullptr); s->mask_min = (int)json_num(json_get(mj, "min"), 2);
            char jp[1200]; snprintf(jp, sizeof jp, "%s.json", mp ? mp : "");
            FILE *jf = mp ? fopen(jp, "rb") : nullptr; char jb[4096] = {0}; size_t jn = jf ? fread(jb, 1, sizeof jb - 1, jf) : 0; if (jf) fclose(jf);
            json *g = jn ? json_parse(jb, jn) : nullptr; size_t tot = 1;
            for (int d = 0; d < 3; d++) { s->mask_grid[d] = g ? (int64_t)json_num(json_at(json_get(g, "grid"), (size_t)d), 0) : 0; tot *= (size_t)(s->mask_grid[d] > 0 ? s->mask_grid[d] : 0); }
            s->mask_lev = g ? (int)json_num(json_get(g, "lev"), -1) : -1;
            json_free(g);
            FILE *mf = tot && mp && s->mask_lev >= 0 ? fopen(mp, "rb") : nullptr;
            s->mask = mf ? malloc(tot) : nullptr;
            if (!s->mask || fread(s->mask, 1, tot, mf) != tot || tot >= 4294967295u) {
                fprintf(stderr, "sources: %s: cannot read the mask %s (and %s with its grid and lev)\n", s->name, mp ? mp : "?", jp);
                if (mf) { fclose(mf); } json_free(j); sources_free(S); return nullptr;
            }
            fclose(mf);
        }
        s->ct_only = (int)json_num(json_get(e, "ct_only"), 0);
        s->radial_sign = (int)json_num(json_get(e, "radial_sign"), 1);
        if (s->radial_sign != 1 && s->radial_sign != -1) { fprintf(stderr, "sources: %s: radial_sign 1 or -1\n", s->name); json_free(j); sources_free(S); return nullptr; }
        const json *zs = json_get(e, "ct_zslabs");   /* ct_only: [[z0, z1], ...] level-0 z ranges (half-open) its draw cells are restricted to */
        if (zs) {
            if (!s->ct_only || zs->type != J_ARR || !zs->n || zs->n > 8) { fprintf(stderr, "sources: %s: \"ct_zslabs\" needs \"ct_only\": 1 and 1..8 [z0, z1] ranges\n", s->name); json_free(j); sources_free(S); return nullptr; }
            for (size_t k = 0; k < zs->n; k++) { const json *r = json_at(zs, k);
                if (!r || r->type != J_ARR || r->n != 2 || !(json_num(json_at(r, 1), 0) > json_num(json_at(r, 0), 0))) { fprintf(stderr, "sources: %s: \"ct_zslabs\" entry %zu is not [z0, z1] with z1 > z0\n", s->name, k); json_free(j); sources_free(S); return nullptr; }
                s->zslab[k][0] = (int64_t)json_num(json_at(r, 0), 0); s->zslab[k][1] = (int64_t)json_num(json_at(r, 1), 0); }
            s->nzslab = (int)zs->n;
        }
        const json *nj = json_get(e, "norm");   /* {"center": c, "scale": s}: a fixed per-scan CT normalisation instead of the window z-score */
        if (nj) {
            s->norm_c = (float)json_num(json_get(nj, "center"), 0); s->norm_s = (float)json_num(json_get(nj, "scale"), 0);
            if (!(s->norm_s > 0)) { fprintf(stderr, "sources: %s: \"norm\" needs \"scale\" > 0\n", s->name); json_free(j); sources_free(S); return nullptr; }
        }
        const json *ej = json_get(e, "emb");   /* {"groups": [DIR, ...], "name": "pca64", "level": L}: train --distill feature targets */
        if (ej) {
            const json *gj = json_get(ej, "groups");
            if (gj && gj->type == J_ARR) for (size_t k = 0; k < gj->n && s->nemb < 8; k++) { const char *g = json_str(json_at(gj, k), nullptr); if (g) s->emb_grp[s->nemb++] = strdup(g); }
            s->emb_name = strdup(json_str(json_get(ej, "name"), "pca64")); s->emb_level = (int)json_num(json_get(ej, "level"), -1);
            if (!s->nemb || s->emb_level < 0) { fprintf(stderr, "sources: %s: \"emb\" needs \"groups\": [DIR, ...] and \"level\" >= 0\n", s->name); json_free(j); sources_free(S); return nullptr; }
        }
        const json *cj = json_get(e, "cond");   /* {"fields": [DIR, ...]}: train --cond-fields conditioning planes (sample_cond.h) */
        if (cj) {
            const json *fj = json_get(cj, "fields");
            if (fj && fj->type == J_ARR) for (size_t k = 0; k < fj->n && s->ncond < 16; k++) { const char *g = json_str(json_at(fj, k), nullptr); if (g) s->cond_dir[s->ncond++] = strdup(g); }
            if (!s->ncond) { fprintf(stderr, "sources: %s: \"cond\" needs \"fields\": [DIR, ...]\n", s->name); json_free(j); sources_free(S); return nullptr; }
        }
        const json *ho = json_get(e, "holdout"); int hbad = 0;
        if (ho && ho->type == J_ARR && ho->n == 6 && json_at(ho, 0)->type != J_ARR) hbad = src_add_hold(s, ho, 0, 0);
        else if (ho && ho->type == J_ARR) for (size_t k = 0; k < ho->n && !hbad; k++) hbad = src_add_hold(s, json_at(ho, k), 0, 0);
        else if (ho) hbad = src_add_hold(s, ho, 0, 0);
        if (hbad) { json_free(j); sources_free(S); return nullptr; }
        const char *hf = json_str(json_get(e, "holdout_file"), nullptr);
        if (!hf) {   /* eval audit #7: an onfly ink target's "holdout_file" alone held out only its ink; lifted to the source (every label type) */
            const json *tg = json_get(e, "targets");
            for (size_t q = 0; tg && tg->type == J_OBJ && q < tg->n && !hf; q++) { const json *t = tg->items[q];
                const json *of = t && t->type == J_OBJ ? json_get(t, "onfly") : nullptr; if (of) hf = json_str(json_get(of, "holdout_file"), nullptr); }
            if (hf) fprintf(stderr, "sources: %s: the onfly target's holdout_file %s holds out every label of the source\n", s->name, hf);
        }
        const char *hmap = nullptr; double hpad = 4;   /* an onfly target's "map": the file's boxes are the map's coarse scan's, mapped into this one */
        { const json *tg = json_get(e, "targets");
          for (size_t q = 0; tg && tg->type == J_OBJ && q < tg->n && !hmap; q++) { const json *t = tg->items[q];
              const json *of = t && t->type == J_OBJ ? json_get(t, "onfly") : nullptr; if (of) { hmap = json_str(json_get(of, "map"), nullptr); hpad = json_num(json_get(of, "map_pad"), 4); } } }
        if (hf && src_hold_file(s, hf, json_get(e, "holdout_reject"), hmap, hpad)) { json_free(j); sources_free(S); return nullptr; }
        const char *hm = json_str(json_get(e, "holdout_mode"), nullptr);
        if (hm) { s->hold_mode = !strcmp(hm, "mask") ? 1 : !strcmp(hm, "reject") ? 2 : -1;
                  if (s->hold_mode < 0) { fprintf(stderr, "sources: %s: \"holdout_mode\" is \"mask\" or \"reject\", not \"%s\"\n", s->name, hm); json_free(j); sources_free(S); return nullptr; } }
        const json *bx = json_get(e, "boxes");   /* task restore: level-0 boxes [z, y, x, nz, ny, nx] that hold local CT (training windows lie inside one) */
        if (bx && bx->type == J_ARR && bx->n) {
            s->box = calloc(bx->n, sizeof *s->box);
            for (size_t k = 0; k < bx->n; k++) { const json *b = json_at(bx, k);
                if (!b || b->type != J_ARR || b->n != 6) { fprintf(stderr, "sources: %s: \"boxes\" entry %zu is not [z, y, x, nz, ny, nx]\n", s->name, k); json_free(j); sources_free(S); return nullptr; }
                for (int d = 0; d < 6; d++) s->box[s->nbox][d] = (int64_t)json_num(json_at(b, (size_t)d), 0);
                s->nbox++; }
        }
        const json *sj = json_get(e, "sr_pair");   /* a real SR pair directory (ufsm sr-pairs output) at "root" */
        if (sj) {
            s->srp = srpair_open(json_str(json_get(e, "root"), "."), json_str(json_get(sj, "role"), "train"), (int)json_num(json_get(sj, "lut"), 1), (int)json_num(json_get(sj, "cache"), 0));
            if (!s->srp) { json_free(j); sources_free(S); return nullptr; }
            for (int l = 0; l < MAXLEV; l++) s->ct_present[l] = 0;
            for (int c = 0; c < NTG; c++) for (int l = 0; l < MAXLEV; l++) s->tgt_present[c][l] = 0;
        }
        const char *ap = json_str(json_get(e, "axis"), nullptr);
        if (ap && axis_load(&s->ax, ap)) { fprintf(stderr, "sources: %s: cannot load axis %s\n", s->name, ap); json_free(j); sources_free(S); return nullptr; }   /* (mini/json 6: it trained without one) */
        if (s->um <= 0) {
            z3 *z0 = source_ct(s, 0);
            if (z0) s->um = z3_meta_of(z0)->scale_um;
        }
        if (s->um <= 0 && !s->srp) { fprintf(stderr, "sources: %s: unknown voxel size (set \"um\")\n", s->name); json_free(j); sources_free(S); return nullptr; }
    }
    {   /* mini/json 1: keys nothing read (typos: "holdout_fil", "wieght", a target "rekto") trained at the defaults silently. A warning;
           fatal under sources_set_strict (train --strict-sources 1) */
        int u = 0;
        const int nu = json_unread(j, "", sources_unread_cb, &u);
        if (nu) fprintf(stderr, "sources: %s: %d unknown / unused key%s above%s\n", path, nu, nu > 1 ? "s" : "", g_strict ? ": fatal (--strict-sources 1)" : " (ignored; --strict-sources 1 makes this fatal)");
        if (nu && g_strict) { json_free(j); sources_free(S); return nullptr; }
    }
    json_free(j);
    return S;
}

void sources_free(sources *S) {
    if (!S) return;
    for (int i = 0; i < S->n; i++) {
        source *s = &S->src[i];
        for (int l = 0; l < MAXLEV; l++) z3_close(s->ct[l]);
        for (int l = 0; l < MAXLEV; l++) z3_close(s->lv[l]);
        for (int l = MAXLEV - 1; l >= 0; l--) { z3_close(s->phase_pl[l]); z3_close(s->phase_ign_pl[l]); }   /* (the pooled views borrow phase / ignore: closed first) */
        if (s->band != s->phase) z3_close(s->band); z3_close(s->phase); z3_close(s->wind); for (int q = 0; q < 2; q++) { z3_close(s->wcodes[q]); z3_close(s->wcoarse[q]); } z3_close(s->aux); z3_close(s->phase_ign); z3_close(s->phase_wt); free(s->box); free(s->hold); free(s->hold_rej); free(s->hold_nos); free(s->focus); free(s->mask); free(s->hard); srpair_free(s->srp);
        for (int c = 0; c < NTG; c++) {
            for (int l = 0; l < MAXLEV; l++) z3_close(s->tgt[c][l]);
            for (int l = 0; l < MAXLEV; l++) z3_close(s->tgt_val[c][l]);
            if (s->reg[c]) {
                for (int k = 0; k < s->reg[c]->n; k++) z3_close(s->reg_z[c][k]);
                free(s->reg_z[c]);
                z3_close(s->reg_shared[c]);
                free(s->reg[c]->dir);
                free(s->reg[c]->array);
                free(s->reg[c]->origin);
                free(s->reg[c]->rsize);
                free(s->reg[c]);
            }
            free(s->tgt_key[c]);
            if (s->tgt_fib[c]) { free(s->tgt_fib[c]->afv); free(s->tgt_fib[c]->extra); free(s->tgt_fib[c]->map); free(s->tgt_fib[c]->tr); free(s->tgt_fib[c]); }
            store_close(s->tgt_store[c]);
        }
        free(s->ax.z); free(s->ax.y); free(s->ax.x);
        free(s->name); free(s->ct_key); free(s->ct_mkey); free(s->view_map);
        free(s->lv_key); if (s->lv_s) store_close(s->lv_s);
        for (int k = 0; k < s->nxs; k++) free(s->xs_map[k]);
        for (int k = 0; k < s->nemb; k++) free(s->emb_grp[k]);
        for (int k = 0; k < s->ncond; k++) free(s->cond_dir[k]);
        free(s->emb_name);
        store_close(s->s);
    }
    free(S->src);
    free(S->cache);
    free(S);
}

/* open level `level` of a pyramid group: try the integer name, then the OME level whose voxel size is um0 * 2^level */
z3 *pyramid_open_level(store *st, const char *group, int level, double um0, const char *cache) {
    char k[1024];
    z3_level lv[16];
    int nl = z3_group_levels(st, group, lv, 16);
    if (nl > 0 && um0 > 0 && lv[0].um > 0) {        /* OME group: match by voxel size (absolute um, or relative 2^l factors) */
        /* relative form: every listed scale an exact power of two (1, 2, 4, ...) and none the source's um x 2^l. The old test needed level 0
           listed (scale 1.0), so a relative group without a local level 0 (the mirror's json over PHerc1667's levels 1-5, 2026-11-12) was read
           as absolute: 2.0 taken as um, every level off, the source silently excluded */
        /* level-index names: every dataset path is its index ("0", "1", ...). Then an absolute match must sit at its own name: the mirror's
           relative PHerc0172 (7.91 um) json lists "3" at scale 8 = 7.91 um x 2^0 within 2 %, which read the group as absolute and opened
           level 3 as level 0 (11-24, "level 3 listed but cannot be opened" in DINO round 1). Other names (um-named "8", "16" ...) as before */
        int idxn = 1;
        for (int i = 0; i < nl; i++) { char *pe; const long pl = strtol(lv[i].path, &pe, 10); idxn &= pe != lv[i].path && *pe == 0 && pl == i; }
        int relf = 1, absf = 0;
        for (int i = 0; i < nl; i++) {
            const double e = log2(lv[i].um); relf &= lv[i].um >= 1.0 && fabs(e - round(e)) < 1e-9;
            for (int l = 0; l < 16; l++) absf |= fabs(lv[i].um - um0 * (1 << l)) < 0.02 * um0 * (1 << l) && (!idxn || i == l);
        }
        const int rel_mode = relf && !absf;
        double want = rel_mode ? (double)(1 << level) : um0 * (1 << level);
        for (int i = 0; i < nl; i++)
            if (fabs(lv[i].um - want) < 0.02 * want) { snprintf(k, sizeof k, "%s/%s", group, lv[i].path); return z3_open(st, k, cache); }
        if (!relf && !absf) {   /* neither form: a group whose scales are not the store's voxel size x 2^l (a wrong "um", or a broken json) */
            static int warned; if (!warned++) { fprintf(stderr, "pyramid: %s: the group's scales (", group); for (int i = 0; i < nl; i++) fprintf(stderr, "%s%g", i ? " " : "", lv[i].um);
                                                 fprintf(stderr, ") are neither %g um x 2^l nor relative 2^l factors\n", um0); }
        }
        return nullptr;
    }
    snprintf(k, sizeof k, "%s/%d", group, level);   /* plain integer level names */
    return z3_open(st, k, cache);
}
/* does the group's multiscales metadata list a dataset for this level (by voxel size), or a plain integer level key exist?
   Used only to decide whether an open failure is worth retrying. */
static int level_listed(store *st, const char *group, int level, double um0) {
    z3_level lv[16]; int nl = z3_group_levels(st, group, lv, 16);
    if (nl <= 0 || um0 <= 0 || lv[0].um <= 0) return level < 8;
    double want = um0 * (1 << level), rel = (double)(1 << level);
    for (int i = 0; i < nl; i++) if (fabs(lv[i].um - want) < 0.02 * want || (lv[0].um == 1.0 && fabs(lv[i].um - rel) < 0.02 * rel)) return 1;
    return 0;
}
static z3 *open_level(store *st, const char *group, int level, double um0) {
    static atomic_uint n_open; unsigned k = atomic_fetch_add(&n_open, 1);
    double t0 = 0; if (getenv("UFSM_OPEN_TRACE")) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); t0 = t.tv_sec + t.tv_nsec * 1e-9; }
    z3 *z = pyramid_open_level(st, group, level, um0, g_cache);
    /* transient failures (remote metadata fetches, many opens in parallel at sampler start) must not silently disable a
       level for the whole run: retry with backoff; a level that is genuinely absent fails all attempts (~3.5 s, once) */
    for (int attempt = 0; !z && attempt < 3 && level_listed(st, group, level, um0); attempt++) {
        usleep((useconds_t)(500000u << attempt));
        z = pyramid_open_level(st, group, level, um0, g_cache);
        if (z) fprintf(stderr, "open %s level %d: succeeded on retry %d\n", group, level, attempt + 1);
    }
    if (!z && level_listed(st, group, level, um0)) fprintf(stderr, "WARNING: %s level %d is listed but cannot be opened: %s\n", group, level, z3_error());
    if (t0) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); fprintf(stderr, "open #%u %s level %d: %s in %.0f ms\n", k, group, level, z ? "ok" : "FAILED", (t.tv_sec + t.tv_nsec * 1e-9 - t0) * 1e3); }
    return z;
}
/* the lazy opens below are called from every sampler worker: one lock (opens are rare, reads never take it).
   Without it two workers racing on the same level both opened it, one handle leaked, and a failed open under the race
   marked the level absent for the whole run (seen as workers spinning forever on draws with no usable level). */
static pthread_mutex_t g_open_mu = PTHREAD_MUTEX_INITIALIZER;
static void open_failed(const source *s, const char *what, int level) { if (getenv("UFSM_DEBUG")) fprintf(stderr, "source %s: %s level %d not available: %s\n", s->name, what, level, z3_error()); }

/* eager parallel open of every level and target of every source (each remote open is a metadata fetch of 70-500 ms; done
   lazily from the sampler workers they serialise on g_open_mu). The lazy path stays as the fallback. */
typedef struct { sources *S; int from, to; } oa_arg;
static void *oa_worker(void *p) {
    oa_arg *a = p;
    for (int k = a->from; k < a->to; k++) {
        int si = k / (MAXLEV * (NTG + 1)), rem = k % (MAXLEV * (NTG + 1)), l = rem / (NTG + 1), c = rem % (NTG + 1);
        source *s = &a->S->src[si];
        if (c == NTG) source_ct(s, l); else if (s->tgt_key[c]) source_tgt(s, c, l);
    }
    return nullptr;
}
void sources_open_all(sources *S, int nthreads) {
    int total = S->n * MAXLEV * (NTG + 1); if (nthreads > total) nthreads = total; if (nthreads < 1) nthreads = 1;
    pthread_t *th = malloc(nthreads * sizeof *th); oa_arg *args = malloc(nthreads * sizeof *args);
    for (int t = 0; t < nthreads; t++) { args[t] = (oa_arg){S, total * t / nthreads, total * (t + 1) / nthreads}; pthread_create(&th[t], nullptr, oa_worker, &args[t]); }
    for (int t = 0; t < nthreads; t++) pthread_join(th[t], nullptr);
    free(th); free(args);
}
/* the open (a remote metadata fetch) runs outside the lock; the lock only publishes the pointer. A racing duplicate open is
   closed. ct_present is cleared on failure so a missing level is not retried per draw. */
/* a CT level: the source's store, else its "ct_mirror" */
static z3 *open_ct_level(source *s, int level) {
    z3 *z = open_level(s->s, s->ct_key, level, s->um);
    if (!z && s->ct_ms) { z = open_level(s->ct_ms, s->ct_mkey, level, s->um); if (z) fprintf(stderr, "source %s: CT level %d from the mirror\n", s->name, level); }
    return z;
}
/* The lazily opened arrays are published under g_open_mu and read without it on the fast path: acquire loads / release stores (as
   source_lat's lv_tried), so a reader that sees the pointer sees the opened array (threads audit #3) */
#define OPEN_LD(x) __atomic_load_n(&(x), __ATOMIC_ACQUIRE)
#define OPEN_ST(x, v) __atomic_store_n(&(x), (v), __ATOMIC_RELEASE)
z3 *source_ct(source *s, int level) {
    if (level < 0 || level >= MAXLEV || OPEN_LD(s->ct_present[level]) == 0) return nullptr;
    z3 *have = OPEN_LD(s->ct[level]); if (have) return have;
    z3 *z = open_ct_level(s, level);
    pthread_mutex_lock(&g_open_mu);
    if (!s->ct[level]) { OPEN_ST(s->ct[level], z); z = nullptr; if (!s->ct[level]) { OPEN_ST(s->ct_present[level], 0); open_failed(s, "ct", level); } }
    have = s->ct[level];
    const int chk = have && !s->hold_checked; if (chk) s->hold_checked = 1;
    pthread_mutex_unlock(&g_open_mu);
    if (chk) for (int k = 0; k < s->nhold; k++) { const int64_t *sh = z3_meta_of(have)->shape;   /* eval audit #7: a held-out box outside the scan (another scan's coordinates, a level-l box) holds nothing out */
        const int64_t *b = s->hold[k]; int out = 0;
        for (int d = 0; d < 3; d++) out |= b[d] >= (sh[d] << level);
        if (out) { fprintf(stderr, "sources: %s: held-out box %d [%lld %lld %lld +%lld %lld %lld] lies outside the CT (level %d shape %lld %lld %lld = level 0 ~%lld %lld %lld)\n",
                           s->name, k, (long long)b[0], (long long)b[1], (long long)b[2], (long long)b[3], (long long)b[4], (long long)b[5], level,
                           (long long)sh[0], (long long)sh[1], (long long)sh[2],
                           (long long)(sh[0] << level), (long long)(sh[1] << level), (long long)(sh[2] << level));
                   if (!s->hold_mapped) exit(1);
                   fprintf(stderr, "sources: %s: (a box mapped from the segments' scan: outside this scan's extent it holds nothing out; kept)\n", s->name); }
    }
    if (z) z3_close(z);
    return have;
}

z3 *source_lat(source *s, int level) {
    if (!s->lv_s || level < 0 || level >= MAXLEV) return nullptr;
    if (!__atomic_load_n(&s->lv_tried[level], __ATOMIC_ACQUIRE)) {
        z3 *ct = source_ct(s, level), *z = ct ? open_level(s->lv_s, s->lv_key, level, s->um) : nullptr;
        if (z && (!z3_latvol(z) || memcmp(z3_meta_of(z)->shape, z3_meta_of(ct)->shape, sizeof z3_meta_of(ct)->shape))) {
            fprintf(stderr, "source %s: latvol level %d is not a latvol array of the CT's shape: not used\n", s->name, level); z3_close(z); z = nullptr; }
        pthread_mutex_lock(&g_open_mu);
        if (!s->lv_tried[level]) { s->lv[level] = z; z = nullptr; __atomic_store_n(&s->lv_tried[level], 1, __ATOMIC_RELEASE); }   /* (lv[] before the flag's release) */
        pthread_mutex_unlock(&g_open_mu);
        if (z) z3_close(z);
    }
    return s->lv[level];
}

static int fib_same(const struct fib_spec *a, const struct fib_spec *b) {
    const int ss = !strcmp(a->afv, b->afv) && !strcmp(a->extra, b->extra) && !strcmp(a->map ? a->map : "", b->map ? b->map : "") && !strcmp(a->tr ? a->tr : "", b->tr ? b->tr : "");
    return ss && a->rad == b->rad && a->guard == b->guard && a->ring == b->ring && a->iso == b->iso && a->piso == b->piso;
}
/* a "fibre" target: both planes from one computation; the other plane goes to a channel with the same options and the other plane */
static z3 *source_tgt_fibre(source *s, int ch, int level) {
    { z3 *have = OPEN_LD(s->tgt[ch][level]); if (have) return have; }
    const struct fib_spec *f = s->tgt_fib[ch]; z3 *pl[2];
    z3 *c0 = open_ct_level(s, level), *c1 = c0 ? open_ct_level(s, level) : nullptr, *c2 = c1 ? open_ct_level(s, level) : nullptr;
    const int bad = fiber_onfly_open(f->afv, f->extra, f->map, f->tr, f->rad, f->guard, f->ring, f->iso, f->piso, level, c0, c1, c2, pl);
    pthread_mutex_lock(&g_open_mu);
    if (bad) { if (!s->tgt[ch][level]) OPEN_ST(s->tgt_present[ch][level], 0); z3 *r = s->tgt[ch][level]; pthread_mutex_unlock(&g_open_mu); return r; }
    if (!s->tgt[ch][level]) { OPEN_ST(s->tgt[ch][level], pl[f->plane]); pl[f->plane] = nullptr; }
    for (int c = 0; c < NTG; c++) if (c != ch && s->tgt_fib[c] && s->tgt_fib[c]->plane != f->plane && fib_same(s->tgt_fib[c], f) && !s->tgt[c][level] && pl[!f->plane]) {
        OPEN_ST(s->tgt[c][level], pl[!f->plane]); pl[!f->plane] = nullptr; }
    z3 *r = s->tgt[ch][level];
    pthread_mutex_unlock(&g_open_mu);
    z3_close(pl[0]); z3_close(pl[1]);
    return r;
}
z3 *source_phase_at(source *s, int level, int ign) {
    z3 *b = ign ? s->phase_ign : s->phase;
    if (!b || level < s->phase_level || level >= MAXLEV) return nullptr;
    if (level == s->phase_level) return b;
    z3 **pl = ign ? s->phase_ign_pl : s->phase_pl;
    if (!pl[level] && !ign && s->phase_onfly > 0) return nullptr;   /* (an on-the-fly phase: its next level is made from the pooled codes at
                                                                       load, deeper none; pooling the derived phase would derive 8x the voxels) */
    z3 *have = OPEN_LD(pl[level]);
    if (!have) {
        z3 *under = source_phase_at(s, level - 1, ign); if (!under) return nullptr;
        pthread_mutex_lock(&g_open_mu);
        if (!pl[level] && !ign && s->phase_store && s->phase_key_um > 0) {   /* the level stored once (ufsm downsample <root> <key> <root> <um> --mode phase):
            the view's circular mean in double sums (phase_pool2_box: float sums): Paris4-july's 19.2 um array equals the view on all but ~0.02 % of
            the known voxels and within 1 code (3-4 % of them differ by 1), read instead of 8x the voxels decoded and pooled per window (1536^3
            phase bytes and an atan2 per coarse voxel at P 768; datafix 2026-11-14) */
            char key[32]; z3w_level_name(s->phase_key_um * ldexp(1.0, level - s->phase_level), key, sizeof key);
            z3 *st = z3_open(s->phase_store, key, nullptr); const z3_meta *um_ = z3_meta_of(under), *sm = st ? z3_meta_of(st) : nullptr; int ok = sm != nullptr;
            for (int d = 0; d < 3 && ok; d++) ok = sm->shape[d] == (um_->shape[d] + 1) / 2;
            if (ok) { OPEN_ST(pl[level], st); fprintf(stderr, "sources: %s: phase level %d from the stored array \"%s\" (not pooled per read)\n", s->name, level, key); }
            else if (st) { fprintf(stderr, "sources: %s: stored phase \"%s\" has the wrong shape for level %d: pooled per read instead\n", s->name, key, level); z3_close(st); }
        }
        if (!pl[level]) OPEN_ST(pl[level], phase_pool2_view(under, ign));   /* (cheap: no I/O; under the lock so one view per level) */
        have = pl[level];
        pthread_mutex_unlock(&g_open_mu);
    }
    return have;
}
z3 *source_tgt(source *s, int ch, int level) {
    if (!s->tgt_key[ch] || level < s->tgt_min_level[ch] || level < 0 || level >= MAXLEV || OPEN_LD(s->tgt_present[ch][level]) == 0) return nullptr;
    if (s->tgt_fib[ch]) return source_tgt_fibre(s, ch, level);
    z3 *have = OPEN_LD(s->tgt[ch][level]); if (have) return have;
    z3 *z = open_level(s->tgt_store[ch] ? s->tgt_store[ch] : s->s, s->tgt_key[ch], level, s->um);
    pthread_mutex_lock(&g_open_mu);
    if (!s->tgt[ch][level]) { OPEN_ST(s->tgt[ch][level], z); z = nullptr; if (!s->tgt[ch][level]) { OPEN_ST(s->tgt_present[ch][level], 0); open_failed(s, "target", level); } }
    have = s->tgt[ch][level];
    pthread_mutex_unlock(&g_open_mu);
    if (z) z3_close(z);
    return have;
}

z3 *source_tgt_for_level(source *s, int ch, int level, int *stored_level) {
    if (ch < 0 || ch >= NTG || level < 0 || level >= MAXLEV) return nullptr;
    int actual = (s->tgt_binary[ch] || s->tgt_prob[ch] || s->tgt_side[ch]) && level < s->tgt_min_level[ch] ? s->tgt_min_level[ch] : level;   /* coarser: upsampled */
    if (stored_level) *stored_level = actual;
    return source_tgt(s, ch, actual);
}

/* the cell of a grid stored 2^shift coarser that fine voxel q reads. A binary mask's base level is point-sampled (the rasteriser rounds mesh
   points, floor(q + 0.5): base cell j centred on fine j 2^shift, so q rounds), but its pyramid levels above the base are any-of blocks of the
   level below (ingest.c pool2_mask: cell a covers base cells a 2^pooled .. (a + 1) 2^pooled - 1). pooled = how many of the shift levels are
   such blocks (z3_meta label_pooled; side labels: all of them, a pooled grid): round to the base, then floor. Rounding through a pooled level
   (pooled = 0 for every stored level) shifted the mask half a coarse cell against the any-of blocks (audit mini/coords #1). */
static int64_t label_cell(int64_t q, int shift, int pooled, int64_t size) {
    if (pooled > shift) pooled = shift;
    const int r = shift - pooled;   /* (an arithmetic >> floors negative q too) */
    int64_t v = (r ? (q + ((int64_t)1 << (r - 1))) >> r : q) >> pooled;
    return v < 0 ? 0 : v >= size ? size - 1 : v;
}

/* a probability target stored 2^shift coarser: trilinear between the coarse cell centres (cell j's centre sits at fine
   coordinate f j + (f - 1) / 2, a pooled grid's), clamped at the edges; separable, two interpolated coarse planes at a time.
   (2026-11-26 review) 255 is the unknown code, not a probability: a fine voxel with any weight > 0 on a 255 corner is unknown (255)
   (it used to blend 255 into the known codes: 255 next to 0 gave ~128, "known"); the unknown flags ride the same separable passes */
static int read_prob_trilinear(z3 *z, int shift, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads) {
    const z3_meta *m = z3_meta_of(z); const int64_t f = (int64_t)1 << shift;
    int64_t lo[3], cnt[3];
    int32_t *i0[3]; float *wt[3];
    for (int d = 0; d < 3; d++) {
        i0[d] = malloc((size_t)n[d] * sizeof **i0); wt[d] = malloc((size_t)n[d] * sizeof **wt);
        if (!i0[d] || !wt[d]) { for (int e = 0; e <= d; e++) { free(i0[e]); free(wt[e]); } return -1; }
        int64_t mn = INT64_MAX, mx = INT64_MIN;
        for (int64_t k = 0; k < n[d]; k++) {
            const double u = ((double)(o[d] + k) + 0.5) / (double)f - 0.5;   /* coarse coordinate of the fine voxel centre */
            int64_t a = (int64_t)floor(u); double t = u - (double)a;
            if (a < 0) { a = 0; t = 0; } if (a >= m->shape[d] - 1) { a = m->shape[d] - 1; t = 0; }
            i0[d][k] = (int32_t)a; wt[d][k] = (float)t;
            if (a < mn) mn = a; if (a + (t > 0) > mx) mx = a + (t > 0);
        }
        lo[d] = mn; cnt[d] = mx - mn + 1;
        for (int64_t k = 0; k < n[d]; k++) i0[d][k] -= (int32_t)lo[d];
    }
    const size_t cplane = (size_t)cnt[1] * cnt[2], fplane = (size_t)n[1] * n[2];
    uint8_t *low = malloc((size_t)cnt[0] * cplane); float *rx = malloc((size_t)cnt[1] * n[2] * sizeof *rx), *pl[2] = {malloc(fplane * sizeof(float)), malloc(fplane * sizeof(float))};
    uint8_t *ux = malloc((size_t)cnt[1] * n[2]), *pu[2] = {malloc(fplane), malloc(fplane)};   /* unknown flags of rx / pl */
    int rc = -1; int32_t have[2] = {-1, -1};
    if (!low || !rx || !pl[0] || !pl[1] || !ux || !pu[0] || !pu[1] || z3_read(z, lo, cnt, low, nthreads)) goto done;
    for (int64_t zc = 0; zc < n[0]; zc++) {
        const int32_t za = i0[0][zc], zb = za + (wt[0][zc] > 0); const float tz = wt[0][zc];
        for (int s = 0; s < 2; s++) {   /* the two coarse planes this output plane needs, each interpolated in y and x once */
            const int32_t want = s ? zb : za; int slot = have[0] == want ? 0 : have[1] == want ? 1 : -1;
            if (slot >= 0) continue;
            slot = have[0] == (s ? za : zb) ? 1 : 0;   /* keep the other one */
            const uint8_t *L = low + (size_t)want * cplane;
            for (int64_t yl = 0; yl < cnt[1]; yl++) for (int64_t x = 0; x < n[2]; x++) {
                const int32_t xa = i0[2][x]; const float tx = wt[2][x]; const uint8_t *r = L + (size_t)yl * cnt[2];
                rx[(size_t)yl * n[2] + x] = tx > 0 ? r[xa] + tx * ((float)r[xa + 1] - r[xa]) : r[xa];
                ux[(size_t)yl * n[2] + x] = r[xa] == 255 || (tx > 0 && r[xa + 1] == 255);
            }
            float *P = pl[slot]; uint8_t *PU = pu[slot];
            for (int64_t y = 0; y < n[1]; y++) {
                const int32_t ya = i0[1][y]; const float ty = wt[1][y]; const float *ra = rx + (size_t)ya * n[2], *rb = ty > 0 ? ra + n[2] : ra;
                const uint8_t *ua = ux + (size_t)ya * n[2], *ub = ty > 0 ? ua + n[2] : ua;
                float *q = P + (size_t)y * n[2]; uint8_t *qu = PU + (size_t)y * n[2];
                for (int64_t x = 0; x < n[2]; x++) { q[x] = ra[x] + ty * (rb[x] - ra[x]); qu[x] = ua[x] | ub[x]; }
            }
            have[slot] = want;
        }
        const float *A = pl[have[0] == za ? 0 : 1], *Bp = pl[have[0] == zb ? 0 : 1];
        const uint8_t *AU = pu[have[0] == za ? 0 : 1], *BU = pu[have[0] == zb ? 0 : 1];
        uint8_t *dst = out + (size_t)zc * fplane;
        for (size_t k = 0; k < fplane; k++) {
            if (AU[k] || (tz > 0 && BU[k])) { dst[k] = 255; continue; }
            const float v = A[k] + tz * (Bp[k] - A[k]); dst[k] = (uint8_t)(v < 0 ? 0 : v > 254 ? 254 : v + 0.5f); }
    }
    rc = 0;
done:
    free(low); free(rx); free(pl[0]); free(pl[1]); free(ux); free(pu[0]); free(pu[1]);
    for (int d = 0; d < 3; d++) { free(i0[d]); free(wt[d]); }
    return rc;
}

int z3_read_label_grid(z3 *z, int binary, int shift, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads) {
    if (!z || shift < 0 || shift >= MAXLEV) return -1;
    if (!binary && shift) return read_prob_trilinear(z, shift, o, n, out, nthreads);   /* probabilities: trilinear, not nearest (binary 2: raw codes, nearest) */
    for (int d = 0; d < 3; d++) if (n[d] <= 0) return -1;
    size_t nv = (size_t)n[0] * n[1] * n[2];
    if (!shift) {
        if (z3_read(z, o, n, out, nthreads)) return -1;
        if (binary == 1) for (size_t k = 0; k < nv; k++) out[k] = out[k] ? 254 : 0;
        return 0;
    }
    const z3_meta *m = z3_meta_of(z); int64_t f = (int64_t)1 << shift, co[3], cn[3];
    const int kp = binary == 2 ? shift : m->label_pooled;   /* side labels: pooled grids; masks: point-sampled base + pooled levels */
    for (int d = 0; d < 3; d++) {
        if (n[d] <= 0 || m->shape[d] <= 0) return -1;
        co[d] = label_cell(o[d], shift, kp, m->shape[d]);
        cn[d] = label_cell(o[d] + n[d] - 1, shift, kp, m->shape[d]) - co[d] + 1;
    }
    uint8_t *low = malloc((size_t)cn[0] * cn[1] * cn[2]);
    int32_t *ixm = malloc((size_t)n[2] * sizeof *ixm);   /* per output x: low-row index, -1 outside the volume */
    if (!low || !ixm) { free(low); free(ixm); return -1; }
    if (z3_read(z, co, cn, low, nthreads)) { free(low); free(ixm); return -1; }
    for (int64_t x = 0; x < n[2]; x++) { int64_t gx = o[2] + x; ixm[x] = gx >= 0 && gx < m->shape[2] * f ? (int32_t)(label_cell(gx, shift, kp, m->shape[2]) - co[2]) : -1; }
    /* consecutive output rows (planes) that read the same low row (plane) are copies: 2^shift of each */
    const size_t rowb = (size_t)n[1] * n[2];
    int64_t pz = -2;
    for (int64_t zc = 0; zc < n[0]; zc++) {
        int64_t gz = o[0] + zc, iz = gz >= 0 && gz < m->shape[0] * f ? label_cell(gz, shift, kp, m->shape[0]) - co[0] : -1;
        uint8_t *plane = out + (size_t)zc * rowb;
        if (zc && iz == pz) { memcpy(plane, plane - rowb, rowb); continue; }
        pz = iz;
        int64_t py = -2;
        for (int64_t y = 0; y < n[1]; y++) {
            int64_t gy = o[1] + y, iy = gy >= 0 && gy < m->shape[1] * f ? label_cell(gy, shift, kp, m->shape[1]) - co[1] : -1;
            uint8_t *dst = plane + (size_t)y * n[2];
            if (y && iy == py) { memcpy(dst, dst - n[2], (size_t)n[2]); continue; }
            py = iy;
            if (iz < 0 || iy < 0) { memset(dst, 0, (size_t)n[2]); continue; }
            const uint8_t *row = low + ((size_t)iz * cn[1] + iy) * cn[2];
            for (int64_t x = 0; x < n[2]; x++) { const uint8_t v = ixm[x] >= 0 ? row[ixm[x]] : 0; dst[x] = binary == 1 ? (v ? 254 : 0) : v; }   /* prob / side codes: the value */
        }
    }
    free(low); free(ixm); return 0;
}

static _Thread_local int tl_val_read;
void source_set_val_read(int on) { tl_val_read = on; }
int source_read_target(source *s, int ch, int level, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads) {
    int actual = level; z3 *z = source_tgt_for_level(s, ch, level, &actual);
    if (!z) return -1;
    if (tl_val_read && actual >= 0 && actual < MAXLEV && s->tgt_val[ch][actual]) z = s->tgt_val[ch][actual];   /* (validation: the twin without the holdout exclusions) */
    int rc = z3_read_label_grid(z, s->tgt_side[ch] ? 2 : s->tgt_binary[ch] || (z && z3_meta_of(z)->label_binary), actual - level, o, n, out, nthreads);
    if (!rc && s->tgt_votes[ch] && !s->tgt_votes_soft[ch]) {   /* vote codes -> side codes (RV_*): the rest of the sampler sees a side array */
        const size_t nv = (size_t)n[0] * n[1] * n[2]; const uint8_t *lut = s->tgt_vote_lut[ch];
        for (size_t k = 0; k < nv; k++) out[k] = lut[out[k]];
    }
    if (!rc && s->tgt_prob[ch] && !s->tgt_prob254[ch]) {   /* p * 255 -> p * 254: 255 is the ignore code downstream */
        size_t nv = (size_t)n[0] * n[1] * n[2];
        for (size_t k = 0; k < nv; k++) out[k] = (uint8_t)((out[k] * 254 + 127) / 255);
    }
    return rc;
}

int source_region_shared(const source *s, int ch) { return s->reg[ch] && s->reg[ch]->array != nullptr; }

z3 *source_region(source *s, int ch, int i) {
    regions *r = s->reg[ch];
    if (!r || i < 0 || i >= r->n) return nullptr;
    store *st = s->tgt_store[ch] ? s->tgt_store[ch] : s->s;
    if (r->array) {
        if (!s->reg_shared[ch]) { pthread_mutex_lock(&g_open_mu); if (!s->reg_shared[ch]) { s->reg_shared[ch] = open_level(st, r->array, 0, s->um); if (!s->reg_shared[ch]) open_failed(s, "region array", 0); } pthread_mutex_unlock(&g_open_mu); }
        return s->reg_shared[ch];
    }
    if (!s->reg_z[ch][i]) {
        pthread_mutex_lock(&g_open_mu);
        if (s->reg_z[ch][i]) { pthread_mutex_unlock(&g_open_mu); return s->reg_z[ch][i]; }
        char k[1024];
        snprintf(k, sizeof k, "%s/region_%lld_%lld_%lld.zarr", r->dir, (long long)r->origin[i][0],
                 (long long)r->origin[i][1], (long long)r->origin[i][2]);
        s->reg_z[ch][i] = z3_open(st, k, g_cache);
        if (!s->reg_z[ch][i]) open_failed(s, "region", i);
        pthread_mutex_unlock(&g_open_mu);
    }
    return s->reg_z[ch][i];
}

void sources_set_cache(const char *dir) { g_cache = dir; }
sources *sources_load(const char *path) {
    sources *S = sources_load_(path);
    if (inkfly_prewarm_release) inkfly_prewarm_release();   /* (the meshes no source took are freed) */
    return S;
}
