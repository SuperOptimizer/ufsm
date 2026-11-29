/* src/band_onfly.h: the pair-rule winding phase computed from the codes on read. */
#include "band_onfly.h"
#include "labcomp.h"
#include "fuse.h"
#include "band.h"
#include "bandgpu.h"
#include "codes_pool.h"
#include "volcomp.h"
#include "zarr3.h"
/* (weak: binaries without meshcodes.o, the tests: the meshes' codes then go through the host path) */
[[gnu::weak]] int mesh_codes_stamp_dev(z3 *z, const int64_t o[3], const int64_t n[3], uint8_t *dst, int ddev, const int dn[3], const int dof[3]);
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
__attribute__((weak)) int lbc_decode(const void *enc, size_t n, uint8_t *dst);   /* (labcomp.c; absent: zarr3.c refuses labcomp arrays at open) */
#include <string.h>
#include <time.h>

typedef struct { float rmax; int halo; z3 *c1; int h0, h1, ls; } onfly_ctx;   /* (c1: the two-level pair rule's level-1 codes, phase_onfly_open2; h0 / h1 its halos) */
static int g_gpu = -1, g_slots = 2, g_budget_mb = 1024;
static int g_cpu_decode;   /* UFSM_ONFLY_CPU_DECODE=1: the codes decoded on the CPU (A/B) */
static _Atomic uint64_t g_gputiles, g_reads, g_tiles, g_skipped, g_vout, g_vtile, g_ns_pair, g_ns_read, g_ns_wait;
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

/* device bytes of one tile of edge E (nn_band.cu bg_run: codes + phase + two int32 feature arrays, the envelope scratch of 4 int32 /
   float arrays over (L + 1) x the chunk's lines: ~4 B per voxel, nn_band.cu bg_lines) */
static double tile_bytes(double E) { double lines = E * E * E / (3 * (E + 1)); if (lines < 32768) lines = 32768; if (lines > E * E) lines = E * E; return E * E * E * 11 + 12 * (E + 1) * lines + (1 << 26); }   /* (+1 B / voxel and 64 MB: the codes decode scratch, blob) */
int phase_onfly_tile_edge(float rmax) {
    const int h = (int)ceilf(rmax) + 2; int E = 2 * h + 32;
    while (tile_bytes(E + 8) <= (double)g_budget_mb * (1 << 20)) E += 8;
    return E;
}
static int g_gpu2 = -1;
void phase_onfly_second_gpu(int gpu) { g_gpu2 = gpu; }
int phase_onfly_config(int gpu, int slots, int budget_mb, int reserve) {
    g_cpu_decode = getenv("UFSM_ONFLY_CPU_DECODE") && atoi(getenv("UFSM_ONFLY_CPU_DECODE"));
    g_gpu = gpu; g_slots = slots < 1 ? 1 : slots; g_budget_mb = budget_mb < 64 ? 64 : budget_mb;
    if (gpu < 0) return 0;
    if (!band_pair_gpu) return -1;   /* (a binary without nn_band.o) */
    if (g_gpu2 >= 0 && band_pair_gpu_devices) { const int d[2] = {gpu, g_gpu2}; band_pair_gpu_devices(d, 2, g_slots); }
    else band_pair_gpu_slots(g_slots, gpu);
    if (reserve && band_pair_gpu_reserve && band_pair_gpu_reserve(phase_onfly_tile_edge(0))) return -1;
    return 0;
}
void phase_onfly_get_stats(phase_onfly_stats *st) {
    st->reads = g_reads; st->tiles = g_tiles; st->skipped = g_skipped; st->vox_out = g_vout; st->vox_tile = g_vtile;
    st->gpu_tiles = g_gputiles; st->s_pair = 1e-9 * (double)g_ns_pair; st->s_read = 1e-9 * (double)g_ns_read;
    st->s_wait = 1e-9 * (double)g_ns_wait;
}

static int pair_tile(const uint8_t *codes, const int n[3], float rmax, uint8_t *phase) {
    if (g_gpu >= 0 && band_pair_gpu && !band_pair_gpu(codes, n, rmax, phase)) return 0;
    return band_field_phase_pair(codes, n, rmax, phase, nullptr);
}

/* tile buffer sets, a pool of --onfly-slots shared by the reading threads (each read takes one for its tiles), kept between reads
   (2026-11-11: fresh 1.2 GB mallocs per window page-faulted ~1 s on the pod) and pinned when the pair rule runs on the GPU (the codes up
   and the phase down at the PCIe rate: the pageable D2H of a 1064^3 tile took 0.9-1.1 s) */
typedef struct { uint8_t *cb, *pb, *rb; size_t cap; int pinned, busy; } onfly_buf;
enum { OB_MAX = 16 };
static onfly_buf g_ob[OB_MAX]; static pthread_mutex_t g_obmu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_obcv = PTHREAD_COND_INITIALIZER;
static void ob_release(onfly_buf *B) { if (B->pinned) { band_pair_gpu_host_free(B->cb); band_pair_gpu_host_free(B->pb); } else { free(B->cb); free(B->pb); } free(B->rb); B->cb = B->pb = B->rb = nullptr; B->cap = 0; }
static onfly_buf *ob_take(size_t cap) {
    const int n = g_slots < OB_MAX ? g_slots : OB_MAX; onfly_buf *B = nullptr;
    const double tw = now_s();
    pthread_mutex_lock(&g_obmu);
    for (;;) { for (int k = 0; k < n; k++) if (!g_ob[k].busy) { B = &g_ob[k]; break; } if (B) break; pthread_cond_wait(&g_obcv, &g_obmu); }
    B->busy = 1; pthread_mutex_unlock(&g_obmu);
    atomic_fetch_add(&g_ns_wait, (uint64_t)(1e9 * (now_s() - tw)));   /* (the queue for a tile buffer: --onfly-slots against the workers) */
    if (cap > B->cap) {
        ob_release(B);
        B->pinned = g_gpu >= 0 && band_pair_gpu_host_alloc && band_pair_gpu_host_free;
        if (B->pinned) { B->cb = band_pair_gpu_host_alloc(cap); B->pb = band_pair_gpu_host_alloc(cap); }
        if (!B->pinned || !B->cb || !B->pb) { if (B->pinned) { band_pair_gpu_host_free(B->cb); band_pair_gpu_host_free(B->pb); } B->pinned = 0; B->cb = malloc(cap); B->pb = malloc(cap); }
        B->rb = malloc(cap);
        if (!B->cb || !B->pb || !B->rb) { ob_release(B); pthread_mutex_lock(&g_obmu); B->busy = 0; pthread_cond_signal(&g_obcv); pthread_mutex_unlock(&g_obmu); return nullptr; }
        B->cap = cap;
    }
    return B;
}
static void ob_give(onfly_buf *B) { pthread_mutex_lock(&g_obmu); B->busy = 0; pthread_cond_signal(&g_obcv); pthread_mutex_unlock(&g_obmu); }


/* the GPU path for one tile: the codes chunks over the clipped box (ro, rn) fetched raw (z3_chunk_raw: the CPU only reads), parsed and
   packed (tables, aligned substreams) for band_pair_gpu_codes, which decodes them on the device, runs the pair rule and copies the crop
   (the tile interior, at h .. h + tn of the box) down into out. 0 done; 2 no labelled chunk (the tile stays unknown); 1 / -1 / -2: the
   CPU path (a chunk the GPU did not decode, a CUDA failure, codes not in 128^3 volcomp lossless chunks). */
typedef struct { uint8_t *b; size_t n, cap; bg_lchunk *ch; int nch, ccap; } onfly_pack;
static thread_local onfly_pack t_pk;
/* the pack buffer back to nothing after a tile that grew it past the floor (UFSM_ONFLY_PACK_MB, default 64): it doubled up to the largest
   tile's encoded bytes and stayed, per reading thread (a pooled tile packs 8^k times the chunks; hard cap 4 GB by the 32-bit offsets) */
static void pk_trim(void) {
    static _Atomic long long fl = -1; long long v = atomic_load(&fl);
    if (v < 0) { const char *e = getenv("UFSM_ONFLY_PACK_MB"); v = e && *e ? atoll(e) << 20 : (long long)64 << 20; if (v < 0) v = 0; atomic_store(&fl, v); }
    if (t_pk.cap > (size_t)v) { free(t_pk.b); t_pk.b = nullptr; t_pk.cap = t_pk.n = 0; }
}
static size_t pk_put(onfly_pack *K, const void *src, size_t n, size_t align) {
    size_t o = (K->n + align - 1) & ~(align - 1);
    if (o + n + 64 > K->cap) { size_t c = K->cap ? K->cap : 1 << 20; while (c < o + n + 64) c *= 2; uint8_t *nb = realloc(K->b, c); if (!nb) return SIZE_MAX; K->b = nb; K->cap = c; }
    if (src) memcpy(K->b + o, src, n);
    K->n = o + n; return o;
}
static int g_pool2_tag;   /* (the pooled codes views' ctx, codes_pool2_open: tile_gpu pools them on the device) */
/* the GPU path for derived codes (the meshes' codes rasterised on read, meshcodes.c; no stored chunks to hand the device decoder): the
   clipped box read on the host (z3_read: the meshes stamped on the GPU, mc_read_gpu), cut into its 128^3 chunks of the box grid as raw
   chunks (all-zero ones dropped, as the stored path drops const-0 chunks), then the same band_pair_gpu_codes. Before (w24 2026-11-26) such
   tiles fell to the CPU pair rule: at the 2.4 um rung (rmax 160) no P 896 window in 12 minutes on the desk. Same returns as tile_gpu. */
static thread_local struct { uint8_t *b; size_t cap; } t_drb;
/* band_pair_gpu_fill's fill: the meshes' codes of the clipped box stamped on the device into the tile at the box's offset */
typedef struct { z3 *codes; const int64_t *ro, *rn; int lo[3]; } dfill_ctx;
static int dfill(void *vp, uint8_t *dcodes, int dev, const int n[3]) {
    const dfill_ctx *F = vp; return mesh_codes_stamp_dev(F->codes, F->ro, F->rn, dcodes, dev, n, F->lo);
}
static int tile_gpu_derived(z3 *codes, const int64_t co[3], const int64_t cn[3], const int64_t ro[3], const int64_t rn[3], int h, const int64_t tn[3], float rmax, uint8_t *out) {
    /* the meshes' codes stamped straight into the device tile (w24 2026-11-27): the stamp + host chunking + upload were ~230 of a 388^3
       tile's ~294 ms, the pair rule ~60. Any other derived codes, or a stamp off this GPU (-2), take the host path below */
    if (mesh_codes_stamp_dev && band_pair_gpu_fill) {
        const dfill_ctx F = {codes, ro, rn, {(int)(ro[0] - co[0]), (int)(ro[1] - co[1]), (int)(ro[2] - co[2])}};
        const int n[3] = {(int)cn[0], (int)cn[1], (int)cn[2]}, cro[3] = {h, h, h}, crn[3] = {(int)tn[0], (int)tn[1], (int)tn[2]};
        const int r = band_pair_gpu_fill(dfill, (void *)&F, n, rmax, cro, crn, out);
        if (r == 0 || r == 2) return r;
        if (r != -2) return r;   /* (-1: a CUDA failure, the caller's CPU path) */
    }
    const size_t rnn = (size_t)rn[0] * rn[1] * rn[2];
    if (rnn > t_drb.cap) { free(t_drb.b); t_drb.cap = 0; if (!(t_drb.b = malloc(rnn))) return -1; t_drb.cap = rnn; }
    uint8_t *rb = t_drb.b;
    if (z3_read(codes, ro, rn, rb, 1)) return -1;
    size_t lab = 0; for (size_t q = 0; q < rnn && !lab; q++) lab = rb[q] > 0 && rb[q] < 255;
    if (!lab) return 2;
    onfly_pack *K = &t_pk; K->n = 0; K->nch = 0;
    for (int64_t z0 = 0; z0 < rn[0]; z0 += 128) for (int64_t y0 = 0; y0 < rn[1]; y0 += 128) for (int64_t x0 = 0; x0 < rn[2]; x0 += 128) {
        const int64_t nz = rn[0] - z0 < 128 ? rn[0] - z0 : 128, ny = rn[1] - y0 < 128 ? rn[1] - y0 : 128, nx = rn[2] - x0 < 128 ? rn[2] - x0 : 128;
        int any = 0;
        for (int64_t z = 0; z < nz && !any; z++) for (int64_t y = 0; y < ny && !any; y++) { const uint8_t *r = rb + ((size_t)(z0 + z) * rn[1] + (y0 + y)) * rn[2] + x0;
            for (int64_t x = 0; x < nx; x++) if (r[x]) { any = 1; break; } }
        if (!any) continue;
        const size_t off = pk_put(K, nullptr, VOLCOMP_CHUNK_VOXELS, 16); if (off == SIZE_MAX) return -1;
        uint8_t *c = K->b + off; memset(c, 0, VOLCOMP_CHUNK_VOXELS);   /* (past the box edge: 0, no codes, as the CPU path's zero fill) */
        for (int64_t z = 0; z < nz; z++) for (int64_t y = 0; y < ny; y++)
            memcpy(c + ((size_t)z * 128 + y) * 128, rb + ((size_t)(z0 + z) * rn[1] + (y0 + y)) * rn[2] + x0, (size_t)nx);
        bg_lchunk C; memset(&C, 0, sizeof C);
        C.o[0] = (int32_t)(ro[0] + z0 - co[0]); C.o[1] = (int32_t)(ro[1] + y0 - co[1]); C.o[2] = (int32_t)(ro[2] + x0 - co[2]);
        C.mode = VLL_MODE_RAW; C.raw_off = (uint32_t)off;
        if (K->nch == K->ccap) { const int cc = K->ccap ? 2 * K->ccap : 256; bg_lchunk *nc = realloc(K->ch, (size_t)cc * sizeof *nc); if (!nc) return -1; K->ch = nc; K->ccap = cc; }
        K->ch[K->nch++] = C;
    }
    if (K->n > UINT32_MAX - 64) return -2;
    if (!K->nch) return 2;
    const int n[3] = {(int)cn[0], (int)cn[1], (int)cn[2]}, lo[3] = {(int)(ro[0] - co[0]), (int)(ro[1] - co[1]), (int)(ro[2] - co[2])};
    const int hi[3] = {lo[0] + (int)rn[0], lo[1] + (int)rn[1], lo[2] + (int)rn[2]}, cro[3] = {h, h, h}, crn[3] = {(int)tn[0], (int)tn[1], (int)tn[2]};
    return band_pair_gpu_codes(K->ch, K->nch, K->b, K->n, n, lo, hi, rmax, cro, crn, out);
}
static int tile_gpu(z3 *codes, const int64_t co_[3], const int64_t cn_[3], const int64_t ro_[3], const int64_t rn_[3], int h, const int64_t tn[3], float rmax, uint8_t *out) {
    /* pooled views (up to 3 deep) of stored codes: the base chunks of the 2^k box, decoded and pooled k times on the device (before:
       decoded and pooled on the CPU, only the pair rule on the GPU; the pod's 9.6 / 19.2 um rungs, 2026-11-12) */
    int k = 0; z3 *base = codes;
    while (k < 3 && z3_derived_ctx(base) == &g_pool2_tag) { base = z3_base_of(base); k++; }
    if (!k && z3_derived_ctx(base)) return tile_gpu_derived(codes, co_, cn_, ro_, rn_, h, tn, rmax, out);
    if (z3_derived_ctx(base) || (k && !band_pair_gpu_codes_pool)) return -2;
    const z3_meta *m = z3_meta_of(base);
    if (m->chunk[0] != 128 || m->chunk[1] != 128 || m->chunk[2] != 128 || m->esize != 1 || (m->q != 0 && !m->lbc)) return -2;
    int64_t co[3], cn[3], ro[3], rn[3];   /* in the base's voxels */
    for (int d = 0; d < 3; d++) {
        co[d] = co_[d] * (1 << k); cn[d] = cn_[d] * (1 << k); ro[d] = ro_[d] * (1 << k);
        const int64_t e = (ro_[d] + rn_[d]) * (1 << k) < m->shape[d] ? (ro_[d] + rn_[d]) * (1 << k) : m->shape[d]; rn[d] = e - ro[d];
        if (rn[d] <= 0) return 2;
    }
    if (k > 3) return -2;   /* (k <= 3 as the walk above; 2dd6744 had k > 2, which sent every 8x tile to the CPU and failed test_lldec pool 3) (the base box, 8^k the tile's voxels, decoded and pooled in z slabs of the reserved slab buffer: nn_band.cu bg_codes_run; before 2026-11-13 boxes above 2x --onfly-mb took the CPU) */
    onfly_pack *K = &t_pk; K->n = 0; K->nch = 0;
    for (int64_t cz = ro[0] / 128; cz * 128 < ro[0] + rn[0]; cz++) for (int64_t cy = ro[1] / 128; cy * 128 < ro[1] + rn[1]; cy++) for (int64_t cx = ro[2] / 128; cx * 128 < ro[2] + rn[2]; cx++) {
        uint8_t *buf = nullptr; size_t len = 0; const int r = z3_chunk_raw(base, cz, cy, cx, &buf, &len);
        if (r < 0) return -1;
        if (!r) continue;
        uint32_t mode; bg_lchunk C; memset(&C, 0, sizeof C); C.o[0] = (int32_t)(cz * 128 - co[0]); C.o[1] = (int32_t)(cy * 128 - co[1]); C.o[2] = (int32_t)(cx * 128 - co[2]);
        if (m->lbc) {   /* labcomp codes (labcomp.h): decoded here into the pack, uploaded as a raw chunk (no device decoder yet) */
            const size_t ln = len;   /* (z3_chunk_raw strips the crc32c) */
            const size_t ro_ = pk_put(K, nullptr, VOLCOMP_CHUNK_VOXELS, 16); if (ro_ == SIZE_MAX) { free(buf); return -1; }
            if (lbc_decode(buf, ln, K->b + ro_)) { free(buf); return -2; }
            free(buf); C.mode = VLL_MODE_RAW; C.raw_off = (uint32_t)ro_;
            if (K->nch == K->ccap) { const int c = K->ccap ? 2 * K->ccap : 256; bg_lchunk *nc = realloc(K->ch, (size_t)c * sizeof *nc); if (!nc) return -1; K->ch = nc; K->ccap = c; }
            K->ch[K->nch++] = C; continue;
        }
        if (vll_chunk_mode(buf, len, &mode) != VOLCOMP_OK || (mode != VLL_MODE_CODED && mode != VLL_MODE_RAW && mode != VLL_MODE_CONST)) { free(buf); return -2; }
        C.mode = mode;
        if (mode == VLL_MODE_CONST) { if (len != VF_HDR_BYTES + 1u) { free(buf); return -2; } C.value = buf[VF_HDR_BYTES]; if (!C.value) { free(buf); continue; } }
        else if (mode == VLL_MODE_RAW) { if (len != VF_HDR_BYTES + (size_t)VOLCOMP_CHUNK_VOXELS) { free(buf); return -2; } if ((C.raw_off = (uint32_t)pk_put(K, buf + VF_HDR_BYTES, VOLCOMP_CHUNK_VOXELS, 16)) == UINT32_MAX) { free(buf); return -1; } }
        else {
            static thread_local vll_parsed lp;
            if (vll_parse(buf, len, &lp) != VOLCOMP_OK) { free(buf); return -2; }
            const size_t to = pk_put(K, nullptr, 8 * 1024 * 4, 16); if (to == SIZE_MAX) { free(buf); return -1; }
            uint32_t *T = (uint32_t *)(K->b + to);
            for (int q = 0; q < 8; q++) for (int i = 0; i < 1024; i++) { const vf_dentry e = lp.models[q].dt[i]; T[q * 1024 + i] = e.ns | (uint32_t)e.sym << 16 | (uint32_t)e.nb << 24; }
            C.tab_off = (uint32_t)to;
            for (int q = 0; q < 32; q++) {
                const size_t a = pk_put(K, lp.payload + lp.off[q], lp.tok_n[q], 4), b = pk_put(K, lp.payload + lp.off[q] + lp.tok_n[q], lp.byp_n[q], 4);
                if (a == SIZE_MAX || b == SIZE_MAX) { free(buf); return -1; }
                C.tok_off[q] = (uint32_t)a; C.tok_n[q] = lp.tok_n[q]; C.byp_off[q] = (uint32_t)b; C.byp_n[q] = lp.byp_n[q];
            }
        }
        free(buf);
        if (K->nch == K->ccap) { const int c = K->ccap ? 2 * K->ccap : 256; bg_lchunk *nc = realloc(K->ch, (size_t)c * sizeof *nc); if (!nc) return -1; K->ch = nc; K->ccap = c; }
        K->ch[K->nch++] = C;
    }
    if (K->n > UINT32_MAX - 64) return -2;
    if (!K->nch) return 2;
    const int n[3] = {(int)cn[0], (int)cn[1], (int)cn[2]}, lo[3] = {(int)(ro[0] - co[0]), (int)(ro[1] - co[1]), (int)(ro[2] - co[2])};
    const int hi[3] = {lo[0] + (int)rn[0], lo[1] + (int)rn[1], lo[2] + (int)rn[2]}, cro[3] = {h, h, h}, crn[3] = {(int)tn[0], (int)tn[1], (int)tn[2]};
    return k ? band_pair_gpu_codes_pool(K->ch, K->nch, K->b, K->n, n, lo, hi, k, rmax, cro, crn, out) : band_pair_gpu_codes(K->ch, K->nch, K->b, K->n, n, lo, hi, rmax, cro, crn, out);
}

static thread_local struct { uint8_t *p; size_t cap; int pinned; } t_gpb;   /* the GPU path's tile interior (per reading thread) */
static int onfly_read2(const onfly_ctx *C, z3 *codes, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads);
static int onfly_read(void *vctx, z3 *codes, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads) {
    const onfly_ctx *C = vctx; const z3_meta *m = z3_meta_of(codes); const int h = C->halo;
    atomic_fetch_add(&g_reads, 1);
    const size_t N = (size_t)n[0] * n[1] * n[2]; memset(out, PHASE_UNKNOWN, N);
    if (C->c1) { const int r = onfly_read2(C, codes, o, n, out, nthreads); atomic_fetch_add(&g_vout, N); return r; }
    int64_t lo[3], hi[3];   /* the part of the box inside the codes' shape (outside: the stored array's fill) */
    for (int d = 0; d < 3; d++) { lo[d] = o[d] < 0 ? 0 : o[d]; hi[d] = o[d] + n[d] < m->shape[d] ? o[d] + n[d] : m->shape[d]; if (hi[d] <= lo[d]) return 0; }
    const int E = phase_onfly_tile_edge(C->rmax), T = E - 2 * h;
    int cnt[3], ts[3];
    for (int d = 0; d < 3; d++) { const int64_t L = hi[d] - lo[d]; cnt[d] = (int)((L + T - 1) / T); ts[d] = (int)((L + cnt[d] - 1) / cnt[d]); }
    const size_t cap = (size_t)(ts[0] + 2 * h) * (ts[1] + 2 * h) * (ts[2] + 2 * h);
    /* the tile buffer set only for the CPU path, taken at its first tile: a window held one of the --onfly-slots sets for all its tiles,
       GPU tiles included, so 2 sets served 10 workers and 8 queued (pod, P 1024: the phase 74% of the window time, 3.25 busy cores of
       40). The GPU path's per-tile interior lands in a per-thread pinned buffer; the device contexts are taken per tile (band_pair_gpu_codes) */
    onfly_buf *B = nullptr; uint8_t *cb = nullptr, *pb = nullptr, *rb = nullptr;
    int rc = 0;
    for (int a = 0; a < cnt[0] && !rc; a++) for (int b = 0; b < cnt[1] && !rc; b++) for (int c = 0; c < cnt[2] && !rc; c++) {
        const int ti[3] = {a, b, c}; int64_t to[3], tn[3], co[3], cn[3], ro[3], rn[3]; int ni[3];
        for (int d = 0; d < 3; d++) {
            to[d] = lo[d] + (int64_t)ti[d] * ts[d]; tn[d] = (to[d] + ts[d] < hi[d] ? to[d] + ts[d] : hi[d]) - to[d];
            co[d] = to[d] - h; cn[d] = tn[d] + 2 * h; ni[d] = (int)cn[d];
            ro[d] = co[d] < 0 ? 0 : co[d]; rn[d] = (co[d] + cn[d] < m->shape[d] ? co[d] + cn[d] : m->shape[d]) - ro[d];
        }
        const int any = z3_box_any(codes, ro, rn);
        if (any < 0) { rc = -1; break; }
        if (!any) { atomic_fetch_add(&g_skipped, 1); continue; }
        const double t0 = now_s();
        if (g_gpu >= 0 && band_pair_gpu_codes && !g_cpu_decode) {   /* the codes decoded on the device, only the tile interior comes down */
            const size_t tnn = (size_t)tn[0] * tn[1] * tn[2];
            if (tnn > t_gpb.cap) {   /* (the thread's pinned interior buffer: grown once to the largest tile) */
                if (t_gpb.p) { if (t_gpb.pinned) band_pair_gpu_host_free(t_gpb.p); else free(t_gpb.p); }
                t_gpb.pinned = band_pair_gpu_host_alloc && band_pair_gpu_host_free; t_gpb.p = t_gpb.pinned ? band_pair_gpu_host_alloc(tnn) : nullptr;
                if (!t_gpb.p) { t_gpb.pinned = 0; t_gpb.p = malloc(tnn); }
                t_gpb.cap = t_gpb.p ? tnn : 0; if (!t_gpb.p) { rc = -1; break; }
            }
            const int g = tile_gpu(codes, co, cn, ro, rn, h, tn, C->rmax, t_gpb.p); pk_trim();
            if (g == 2) { atomic_fetch_add(&g_skipped, 1); continue; }
            if (!g) {
                atomic_fetch_add(&g_ns_pair, (uint64_t)(1e9 * (now_s() - t0))); atomic_fetch_add(&g_tiles, 1); atomic_fetch_add(&g_vtile, (uint64_t)cn[0] * cn[1] * cn[2]); atomic_fetch_add(&g_gputiles, 1);
                for (int64_t z = 0; z < tn[0]; z++) for (int64_t y = 0; y < tn[1]; y++)
                    memcpy(out + ((size_t)(to[0] - o[0] + z) * n[1] + (to[1] - o[1] + y)) * n[2] + (to[2] - o[2]), t_gpb.p + ((size_t)z * tn[1] + y) * tn[2], (size_t)tn[2]);
                continue;
            }
        }
        if (!B) { if (!(B = ob_take(cap))) { rc = -1; break; } cb = B->cb; pb = B->pb; rb = B->rb; }   /* (the CPU path: a buffer set) */
        const size_t rnn = (size_t)rn[0] * rn[1] * rn[2], cnn = (size_t)cn[0] * cn[1] * cn[2];
        if (z3_read(codes, ro, rn, rb, nthreads)) { rc = -1; break; }
        size_t lab = 0; for (size_t k = 0; k < rnn; k++) lab += rb[k] > 0 && rb[k] < 255;
        if (!lab) { atomic_fetch_add(&g_skipped, 1); atomic_fetch_add(&g_ns_read, (uint64_t)(1e9 * (now_s() - t0))); continue; }
        memset(cb, 0, cnn);   /* (outside the shape: no codes, as phase-raster's zero-filled block) */
        for (int64_t z = 0; z < rn[0]; z++) for (int64_t y = 0; y < rn[1]; y++)
            memcpy(cb + ((size_t)(z + ro[0] - co[0]) * cn[1] + (y + ro[1] - co[1])) * cn[2] + (ro[2] - co[2]), rb + ((size_t)z * rn[1] + y) * rn[2], (size_t)rn[2]);
        const double t1 = now_s();
        if (pair_tile(cb, ni, C->rmax, pb)) { rc = -1; break; }
        atomic_fetch_add(&g_ns_read, (uint64_t)(1e9 * (t1 - t0))); atomic_fetch_add(&g_ns_pair, (uint64_t)(1e9 * (now_s() - t1)));
        atomic_fetch_add(&g_tiles, 1); atomic_fetch_add(&g_vtile, cnn);
        for (int64_t z = 0; z < tn[0]; z++) for (int64_t y = 0; y < tn[1]; y++)
            memcpy(out + ((size_t)(to[0] - o[0] + z) * n[1] + (to[1] - o[1] + y)) * n[2] + (to[2] - o[2]), pb + ((size_t)(z + h) * cn[1] + (y + h)) * cn[2] + h, (size_t)tn[2]);
    }
    atomic_fetch_add(&g_vout, N);
    if (B) ob_give(B);
    return rc;
}

/* ---- the two-level pair rule (option 3, w24 2026-11-27; band.h band_field_phase_pair2): tiles of level-0 codes with a small halo h0 and
   the level-1 codes over the same region with a halo of rmax / 2 + 2. At rmax 160 (2.4 um) a full-halo tile of edge 588 kept a 264^3
   interior; with h0 32 the same budget keeps ~520^3 plus a ~430^3 level-1 tile ---- */
static double tile2_bytes(int E0, int h1, int ls) { const double E1 = (E0 >> ls) + 2 * h1 + 2; return tile_bytes(E0) + 9 * E1 * E1 * E1; }
static int tile2_edge(int h0, int h1, int ls) { int E = 2 * h0 + 32; while (tile2_bytes(E + 8, h1, ls) <= (double)g_budget_mb * (1 << 20)) E += 8; return E; }
static int64_t fdivk(int64_t a, int ls) { const int64_t k = (int64_t)1 << ls; return a >= 0 ? a / k : -((k - 1 - a) / k); }   /* floor(a / 2^ls) */
static _Atomic int g_two_cpu_said;
static thread_local struct { uint8_t *c0, *c1, *ph, *rb; size_t cap0, cap1, caprb; } t_two;   /* the two-level CPU path's buffers (per reading thread) */
/* the box (co, cn) of codes into the zeroed host buffer dst (outside the codes' shape: 0) */
static int two_read(z3 *codes, const int64_t co[3], const int64_t cn[3], uint8_t *dst, int nthreads) {
    const int64_t *sh = z3_meta_of(codes)->shape; int64_t ro[3], rn[3];
    for (int d = 0; d < 3; d++) { ro[d] = co[d] < 0 ? 0 : co[d]; rn[d] = (co[d] + cn[d] < sh[d] ? co[d] + cn[d] : sh[d]) - ro[d]; if (rn[d] <= 0) return 0; }
    const size_t rnn = (size_t)rn[0] * rn[1] * rn[2];
    if (rnn > t_two.caprb) { free(t_two.rb); t_two.caprb = 0; if (!(t_two.rb = malloc(rnn))) return -1; t_two.caprb = rnn; }
    if (z3_read(codes, ro, rn, t_two.rb, nthreads)) return -1;
    for (int64_t z = 0; z < rn[0]; z++) for (int64_t y = 0; y < rn[1]; y++)
        memcpy(dst + ((size_t)(z + ro[0] - co[0]) * cn[1] + (y + ro[1] - co[1])) * cn[2] + (ro[2] - co[2]), t_two.rb + ((size_t)z * rn[1] + y) * rn[2], (size_t)rn[2]);
    return 0;
}
static int onfly_read2(const onfly_ctx *C, z3 *codes, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads) {
    const z3_meta *m = z3_meta_of(codes), *m1 = z3_meta_of(C->c1); const int h = C->h0, h1 = C->h1;
    int64_t lo[3], hi[3];
    for (int d = 0; d < 3; d++) { lo[d] = o[d] < 0 ? 0 : o[d]; hi[d] = o[d] + n[d] < m->shape[d] ? o[d] + n[d] : m->shape[d]; if (hi[d] <= lo[d]) return 0; }
    const int ls = C->ls, E = tile2_edge(h, h1, ls), T = E - 2 * h;
    int cnt[3], ts[3];
    for (int d = 0; d < 3; d++) { const int64_t L = hi[d] - lo[d]; cnt[d] = (int)((L + T - 1) / T); ts[d] = (int)((L + cnt[d] - 1) / cnt[d]); }
    int rc = 0;
    for (int a = 0; a < cnt[0] && !rc; a++) for (int b = 0; b < cnt[1] && !rc; b++) for (int c = 0; c < cnt[2] && !rc; c++) {
        const int ti[3] = {a, b, c}; int64_t to[3], tn[3], co[3], cn[3], ro[3], rn[3], c1o[3], c1n[3], r1o[3], r1n[3]; int n0[3], n1[3], off[3];
        for (int d = 0; d < 3; d++) {
            to[d] = lo[d] + (int64_t)ti[d] * ts[d]; tn[d] = (to[d] + ts[d] < hi[d] ? to[d] + ts[d] : hi[d]) - to[d];
            co[d] = to[d] - h; cn[d] = tn[d] + 2 * h; n0[d] = (int)cn[d];
            ro[d] = co[d] < 0 ? 0 : co[d]; rn[d] = (co[d] + cn[d] < m->shape[d] ? co[d] + cn[d] : m->shape[d]) - ro[d];
            c1o[d] = fdivk(co[d], ls) - h1; c1n[d] = fdivk(co[d] + cn[d] + ((1 << ls) - 1), ls) + h1 - c1o[d]; n1[d] = (int)c1n[d]; off[d] = (int)(co[d] - ((int64_t)c1o[d] << ls));
            r1o[d] = c1o[d] < 0 ? 0 : c1o[d]; r1n[d] = (c1o[d] + c1n[d] < m1->shape[d] ? c1o[d] + c1n[d] : m1->shape[d]) - r1o[d];
        }
        if (r1n[0] <= 0 || r1n[1] <= 0 || r1n[2] <= 0) { atomic_fetch_add(&g_skipped, 1); continue; }
        const int any = z3_box_any(C->c1, r1o, r1n);
        if (any < 0) { rc = -1; break; }
        if (!any) { atomic_fetch_add(&g_skipped, 1); continue; }
        const double t0 = now_s(); const size_t tnn = (size_t)tn[0] * tn[1] * tn[2];
        int g = -2;
        if (g_gpu >= 0 && band_pair_gpu_fill2 && mesh_codes_stamp_dev && !g_cpu_decode) {
            if (tnn > t_gpb.cap) {
                if (t_gpb.p) { if (t_gpb.pinned) band_pair_gpu_host_free(t_gpb.p); else free(t_gpb.p); }
                t_gpb.pinned = band_pair_gpu_host_alloc && band_pair_gpu_host_free; t_gpb.p = t_gpb.pinned ? band_pair_gpu_host_alloc(tnn) : nullptr;
                if (!t_gpb.p) { t_gpb.pinned = 0; t_gpb.p = malloc(tnn); }
                t_gpb.cap = t_gpb.p ? tnn : 0; if (!t_gpb.p) { rc = -1; break; }
            }
            const dfill_ctx F0 = {codes, ro, rn, {(int)(ro[0] - co[0]), (int)(ro[1] - co[1]), (int)(ro[2] - co[2])}};
            const dfill_ctx F1 = {C->c1, r1o, r1n, {(int)(r1o[0] - c1o[0]), (int)(r1o[1] - c1o[1]), (int)(r1o[2] - c1o[2])}};
            const int cro[3] = {h, h, h}, crn[3] = {(int)tn[0], (int)tn[1], (int)tn[2]};
            g = rn[0] > 0 && rn[1] > 0 && rn[2] > 0 ? band_pair_gpu_fill2(dfill, (void *)&F0, n0, dfill, (void *)&F1, n1, off, ls, C->rmax, cro, crn, t_gpb.p) : -2;
            if (g == 2) { atomic_fetch_add(&g_skipped, 1); continue; }
            if (!g) {
                atomic_fetch_add(&g_ns_pair, (uint64_t)(1e9 * (now_s() - t0))); atomic_fetch_add(&g_tiles, 1); atomic_fetch_add(&g_gputiles, 1);
                atomic_fetch_add(&g_vtile, (uint64_t)cn[0] * cn[1] * cn[2] + (uint64_t)c1n[0] * c1n[1] * c1n[2]);
                for (int64_t z = 0; z < tn[0]; z++) for (int64_t y = 0; y < tn[1]; y++)
                    memcpy(out + ((size_t)(to[0] - o[0] + z) * n[1] + (to[1] - o[1] + y)) * n[2] + (to[2] - o[2]), t_gpb.p + ((size_t)z * tn[1] + y) * tn[2], (size_t)tn[2]);
                continue;
            }
        }
        /* the host path: both tiles read (z3_read), band_field_phase_pair2 */
        if (g_gpu >= 0 && !atomic_exchange(&g_two_cpu_said, 1))
            fprintf(stderr, "DEFAULTED: phase onfly (two-level pair rule): a tile on the CPU (GPU fill2 returned %d; reported once)\n", g);
        const size_t N0 = (size_t)n0[0] * n0[1] * n0[2], N1 = (size_t)n1[0] * n1[1] * n1[2];
        if (N0 > t_two.cap0) { free(t_two.c0); free(t_two.ph); t_two.cap0 = 0; t_two.c0 = malloc(N0); t_two.ph = malloc(N0); if (!t_two.c0 || !t_two.ph) { rc = -1; break; } t_two.cap0 = N0; }
        if (N1 > t_two.cap1) { free(t_two.c1); t_two.cap1 = 0; if (!(t_two.c1 = malloc(N1))) { rc = -1; break; } t_two.cap1 = N1; }
        memset(t_two.c0, 0, N0); memset(t_two.c1, 0, N1);
        if (two_read(codes, co, cn, t_two.c0, nthreads) || two_read(C->c1, c1o, c1n, t_two.c1, nthreads)) { rc = -1; break; }
        const double t1 = now_s();
        if (band_field_phase_pair2(t_two.c0, n0, t_two.c1, n1, off, ls, C->rmax, t_two.ph)) { rc = -1; break; }
        atomic_fetch_add(&g_ns_read, (uint64_t)(1e9 * (t1 - t0))); atomic_fetch_add(&g_ns_pair, (uint64_t)(1e9 * (now_s() - t1)));
        atomic_fetch_add(&g_tiles, 1); atomic_fetch_add(&g_vtile, (uint64_t)N0 + N1);
        for (int64_t z = 0; z < tn[0]; z++) for (int64_t y = 0; y < tn[1]; y++)
            memcpy(out + ((size_t)(to[0] - o[0] + z) * n[1] + (to[1] - o[1] + y)) * n[2] + (to[2] - o[2]), t_two.ph + ((size_t)(z + h) * cn[1] + (y + h)) * cn[2] + h, (size_t)tn[2]);
    }
    return rc;
}
static void onfly_ctx_free(void *p) { onfly_ctx *C = p; if (C->c1) z3_close(C->c1); free(C); }
z3 *phase_onfly_open2(z3 *codes, z3 *codes1, float rmax, int h0, int ls) {
    if (!codes || !codes1 || !(rmax > 0) || h0 < 1 || ls < 1 || ls > 3) { z3_close(codes1); return nullptr; }
    onfly_ctx *C = calloc(1, sizeof *C); if (!C) { z3_close(codes1); return nullptr; }
    C->rmax = rmax; C->halo = h0; C->c1 = codes1; C->h0 = h0; C->ls = ls; C->h1 = (int)ceilf(rmax / (float)(1 << ls)) + 2;
    z3 *z = z3_open_derived(codes, PHASE_UNKNOWN, onfly_read, C, onfly_ctx_free);
    if (!z) onfly_ctx_free(C);
    return z;
}
z3 *phase_onfly_open(z3 *codes, float rmax) {
    if (!codes || !(rmax > 0)) return nullptr;
    onfly_ctx *C = calloc(1, sizeof *C); if (!C) return nullptr;   // (calloc: C->c1 nullptr = the one-level path; malloc left it garbage, which glibc's fresh pages hid)
    C->rmax = rmax; C->halo = (int)ceilf(rmax) + 2;
    z3 *z = z3_open_derived(codes, PHASE_UNKNOWN, onfly_read, C, free);
    if (!z) free(C);
    return z;
}

/* the 2x pooling of winding_mod14 codes (phase-raster --gs 4 / codes-pool2): codes_pool.h cp_pool8 per 2^3 block (the device twin:
   nn_band.cu k_codes_pool2, used by tile_gpu for the pooled views) */
static float g_cpT[4 * CP_P]; static _Atomic int g_cpT_init;
static const float *cp_tables(void) { if (!atomic_load(&g_cpT_init)) { cp_tables_init(g_cpT); atomic_store(&g_cpT_init, 1); } return g_cpT; }
int codes_pool2_box(z3 *codes, const int64_t ro[3], const int64_t rn[3], uint8_t *out, int nthreads) {
    const int64_t *fs = z3_meta_of(codes)->shape; const float *T = cp_tables();
    int64_t fo[3], fn[3];
    for (int d = 0; d < 3; d++) { fo[d] = 2 * ro[d]; const int64_t e = 2 * (ro[d] + rn[d]) < fs[d] ? 2 * (ro[d] + rn[d]) : fs[d]; fn[d] = e - fo[d]; }
    memset(out, 0, (size_t)rn[0] * rn[1] * rn[2]);
    if (fn[0] <= 0 || fn[1] <= 0 || fn[2] <= 0) return 0;
    uint8_t *f = malloc((size_t)fn[0] * fn[1] * fn[2]);
    if (!f || z3_read(codes, fo, fn, f, nthreads)) { free(f); return -1; }
    for (int64_t a = 0; a < rn[0]; a++) for (int64_t b = 0; b < rn[1]; b++) for (int64_t c = 0; c < rn[2]; c++) {
        uint8_t v[8];
        for (int q = 0; q < 8; q++) {
            const int64_t z = 2 * a + (q >> 2 & 1), yy = 2 * b + (q >> 1 & 1), xx = 2 * c + (q & 1);
            v[q] = z >= fn[0] || yy >= fn[1] || xx >= fn[2] ? 0 : f[((size_t)z * fn[1] + yy) * fn[2] + xx];
        }
        out[((size_t)a * rn[1] + b) * rn[2] + c] = cp_pool8(v, T);
    }
    free(f);
    return 0;
}
static int pool2_read(void *ctx, z3 *base, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads) { (void)ctx; return codes_pool2_box(base, o, n, out, nthreads); }
z3 *codes_pool2_open(z3 *codes) { return z3_open_derived_pool2(codes, 0, pool2_read, &g_pool2_tag, nullptr); }

/* the 2x pooling of a stored phase (sampler windows coarser than the phase's level): per 2^3 block the circular mean of the known codes,
   PHASE_UNKNOWN where none is known or their resultant is under half their count (ufsm downsample --mode phase, phase-raster --gs 4's
   phase_pool2: the same float sums and rounding). ign: the "ignore" array's pooling instead, 1 where any child is set (1..254), else 0 */
static int phase_pool2_box_(z3 *ph, const int64_t ro[3], const int64_t rn[3], uint8_t *out, int nthreads, int ign, uint64_t cnt[2]) {
    const int64_t *fs = z3_meta_of(ph)->shape;
    static float cs[PHASE_PERIOD], sn[PHASE_PERIOD]; static _Atomic int init;
    if (!atomic_load(&init)) { for (int k = 0; k < PHASE_PERIOD; k++) { cs[k] = (float)cos(2 * M_PI * k / PHASE_PERIOD); sn[k] = (float)sin(2 * M_PI * k / PHASE_PERIOD); } atomic_store(&init, 1); }
    memset(out, ign ? 0 : PHASE_UNKNOWN, (size_t)rn[0] * rn[1] * rn[2]);
    int64_t fo[3], fn[3];
    for (int d = 1; d < 3; d++) { fo[d] = 2 * ro[d]; const int64_t e = 2 * (ro[d] + rn[d]) < fs[d] ? 2 * (ro[d] + rn[d]) : fs[d]; fn[d] = e - fo[d]; }
    if (fn[1] <= 0 || fn[2] <= 0) return 0;
    /* in z slabs of the fine box (<= ~64 MB: a 896^3 window pooled whole read 1792^3 = 5.7 GB per worker) */
    static _Atomic long slab_b; if (!atomic_load(&slab_b)) { const char *e = getenv("UFSM_PHASE_POOL_SLAB"); atomic_store(&slab_b, e && atol(e) > 0 ? atol(e) : 64L << 20); }   /* (tests: bytes) */
    int64_t sz = (int64_t)((size_t)atomic_load(&slab_b) / ((size_t)2 * fn[1] * fn[2])); if (sz < 1) sz = 1; if (sz > rn[0]) sz = rn[0];
    uint8_t *f = malloc((size_t)2 * sz * fn[1] * fn[2]);
    if (!f) return -1;
    for (int64_t a0 = 0; a0 < rn[0]; a0 += sz) {
        const int64_t na = a0 + sz < rn[0] ? sz : rn[0] - a0;
        fo[0] = 2 * (ro[0] + a0); { const int64_t e = 2 * (ro[0] + a0 + na) < fs[0] ? 2 * (ro[0] + a0 + na) : fs[0]; fn[0] = e - fo[0]; }
        if (fn[0] <= 0) break;
        if (z3_read(ph, fo, fn, f, nthreads)) { free(f); return -1; }
        for (int64_t a = 0; a < na; a++) for (int64_t b = 0; b < rn[1]; b++) for (int64_t c = 0; c < rn[2]; c++) {
            float x = 0, y = 0; int k = 0, any = 0;
            for (int q = 0; q < 8; q++) {
                const int64_t z = 2 * a + (q >> 2 & 1), yy = 2 * b + (q >> 1 & 1), xx = 2 * c + (q & 1);
                if (z >= fn[0] || yy >= fn[1] || xx >= fn[2]) continue;
                const int v = f[((size_t)z * fn[1] + yy) * fn[2] + xx];
                any |= v && v != PHASE_UNKNOWN;
                if (v < PHASE_PERIOD) { x += cs[v]; y += sn[v]; k++; }
            }
            uint8_t o = PHASE_UNKNOWN;
            if (ign) o = (uint8_t)any;
            else if (k && x * x + y * y >= 0.25f * k * k) { double t = atan2(y, x) / (2 * M_PI); if (t < 0) t += 1; o = (uint8_t)((int)lround(t * PHASE_PERIOD) % PHASE_PERIOD); }
            out[((size_t)(a0 + a) * rn[1] + b) * rn[2] + c] = o;
            if (cnt) { cnt[0] += k > 0; cnt[1] += o < PHASE_PERIOD; }
        }
    }
    free(f);
    return 0;
}
int phase_pool2_box(z3 *ph, const int64_t ro[3], const int64_t rn[3], uint8_t *out, int nthreads, int ign) { return phase_pool2_box_(ph, ro, rn, out, nthreads, ign, nullptr); }
typedef struct { int ign; _Atomic uint64_t any, known; } phpool_ctx;   /* (the coarse voxels read with a known child / known after pooling) */
static int phpool_read(void *ctx, z3 *base, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads) {
    phpool_ctx *C = ctx; uint64_t cnt[2] = {0, 0};
    const int rc = phase_pool2_box_(base, o, n, out, nthreads, C->ign, C->ign ? nullptr : cnt);
    atomic_fetch_add(&C->any, cnt[0]); atomic_fetch_add(&C->known, cnt[1]);
    return rc;
}
z3 *phase_pool2_view(z3 *phase, int ign) {
    phpool_ctx *C = calloc(1, sizeof *C); if (!C) return nullptr; C->ign = ign;
    z3 *z = z3_open_derived_pool2(phase, ign ? 0 : PHASE_UNKNOWN, phpool_read, C, free);
    if (!z) { free(C); return nullptr; }
    z3_derived_borrow(z);
    return z;
}
int phase_pool2_view_stats(const z3 *view, uint64_t *any, uint64_t *known) {
    const phpool_ctx *C = z3_derived_ctx(view); if (!C) return -1;
    *any = atomic_load(&C->any); *known = atomic_load(&C->known); return 0;
}

/* the fusion of several onfly (or stored) phase sets (phase-fuse, src/fuse.h fuse_phase: the circular mean where they agree within tol
   turns, else unknown; one set alone kept), per voxel, so a read box needs no halo beyond each set's own */
typedef struct { z3 *set[FUSE_MAX]; int n; float tol; } fuse_ctx;
static thread_local struct { uint8_t *b[FUSE_MAX]; size_t cap; } t_fu;
static int fuse_read(void *vp, z3 *base, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads) {
    fuse_ctx *F = vp; const size_t nv = (size_t)n[0] * n[1] * n[2];
    if (nv > t_fu.cap) { for (int k = 0; k < FUSE_MAX; k++) { free(t_fu.b[k]); t_fu.b[k] = nullptr; } t_fu.cap = 0; }
    const uint8_t *act[FUSE_MAX]; int na = 0;
    for (int k = 0; k < F->n; k++) {
        z3 *z = k ? F->set[k] : base;
        if (z3_box_any(z, o, n) == 0) continue;   /* (no chunk of this set in the box: all unknown, as phase-fuse's absent shards) */
        if (!t_fu.b[na] && !(t_fu.b[na] = malloc(nv))) return -1;
        if (z3_read(z, o, n, t_fu.b[na], nthreads)) return -1;
        act[na] = t_fu.b[na]; na++;
    }
    if (nv > t_fu.cap) t_fu.cap = nv;
    if (!na) { memset(out, PHASE_UNKNOWN, nv); return 0; }
    fuse_phase(act, na, nv, F->tol, out, nullptr, nullptr);
    return 0;
}
z3 *phase_onfly_fuse_open(z3 **sets, int n, float tol) {
    if (n < 1 || n > FUSE_MAX || !(tol >= 0)) { for (int k = 0; k < n; k++) z3_close(sets[k]); return nullptr; }
    fuse_ctx *F = calloc(1, sizeof *F); F->n = n; F->tol = tol; for (int k = 0; k < n; k++) F->set[k] = sets[k];
    z3 *z = z3_open_derived(sets[0], PHASE_UNKNOWN, fuse_read, F, free);
    if (!z) { free(F); for (int k = 0; k < n; k++) z3_close(sets[k]); return nullptr; }
    for (int k = 1; k < n; k++) if (z3_derived_cover(z, sets[k])) { fprintf(stderr, "phase fuse: set %d has another shape (or more than %d sets)\n", k, Z3_MAX_COVER + 1); for (int e = k; e < n; e++) z3_close(sets[e]); F->n = k; z3_close(z); return nullptr; }
    return z;
}

int phase_onfly_decode_gpu(z3 *codes, const int64_t o[3], const int64_t n[3], uint8_t *out) {
    const z3_meta *m = z3_meta_of(codes); int64_t ro[3], rn[3], tn[3];
    for (int d = 0; d < 3; d++) { ro[d] = o[d] < 0 ? 0 : o[d]; rn[d] = (o[d] + n[d] < m->shape[d] ? o[d] + n[d] : m->shape[d]) - ro[d]; if (rn[d] <= 0) return -2; tn[d] = n[d]; }
    if (!band_pair_gpu_codes) return -1;
    const int r = tile_gpu(codes, o, n, ro, rn, 0, tn, 0, out); pk_trim();
    if (r == 2) { memset(out, 0, (size_t)n[0] * n[1] * n[2]); return 0; }
    return r;
}
