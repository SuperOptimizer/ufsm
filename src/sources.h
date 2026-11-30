/* Training sources: a JSON file listing (CT pyramid, teacher targets, scroll axis) tuples.

   {"cache": "/vesuvius/ufsm/cache",
    "sources": [
      {"name": "PHerc0800", "root": "https://dl.ash2txt.org/community-uploads/forrest/volcomp",
       "ct": "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr", "um": 8.64,
       "targets": {"recto": "PHerc0800/representations/labels/...zarr"           (same root)
                   or {"root": "/vesuvius/ufsm/gt/labels/x.zarr", "group": "."}   (own root)},
       "axis": "/vesuvius/ufsm/umbilicus/PHerc0800/umbilicus-full-resolution.json",   (optional)
       "holdout": [z, y, x, nz, ny, nx],                                              (optional, level-0 voxels)
         or [[z, y, x, nz, ny, nx], ...]: several boxes (the first is the validation box; training avoids all)
       "holdout_file": "holdouts.json"   (optional: ufsm wbench boxes {"boxes": [{"ct": KEY, "l0": [6 numbers]}...]}; the entries
         whose ct basename equals this source's ct basename are added to the holdout boxes)
       "holdout_reject": ["HOLD", "139-1", ...]   (optional: holdout_file boxes by name that reject windows even in mask mode: the
         regions whose CT must stay unseen, e.g. a control for the masked boxes)
       "holdout_mode": "mask" | "reject"   (optional: training windows of this source over a held-out box keep their surroundings with
         every label unknown in the box + a guard (mask), or are redrawn (reject); default train --holdout-mode, mask)
       "weight": 1.0},
      {"name": "Paris4-recto", "root": "...", "ct": "PHercParis4/volumes/...zarr", "um": 2.4,
       "targets": {"recto": {"regions": "PHercParis4/representations/predictions/teacher_regions/recto-2.4um",
                             "size": 1024, "origins": [[z, y, x], ...]}},
       "axis": "...", "weight": 2.0}
    ]}

   A pyramid target has levels named by voxel size in um; level l of the CT (2^l x um) is matched to the
   target level with that voxel size. Optional per source: "min_level" / "max_level" (levels drawn), "geometry": 0 (no spatial
   augmentation), and per target "encoding": "binary" | "prob" | "prob254" (p * 254, 255 = unknown). A regions target is a set of single-level arrays at CT level 0,
   each covering [origin, origin + size). Channels: 0 = recto, 1 = sheet (m7 whole-sheet band). */
#pragma once
#include "store.h"
#include "zarr3.h"
#include <stdint.h>

enum { CH_RECTO = 0, CH_SHEET = 1, NCH = 2 };
/* target slots of a source: the NCH batch channels, then the targets that only feed train aux planes (never batch channels): CH_FIB the
   "fibre" tube raster of --fib-normal-lambda when an ink plane is on too; CH_FIBH / CH_FIBV "fibre_h" / "fibre_v", the H / V fibre tube
   masks of the unwrap2 fibre head (--fib-head; prob254, 255 unknown) */
enum { CH_FIB = 2, CH_FIBH = 3, CH_FIBV = 4, NTG = 5 };
/* the heads a source's "heads" key names (sources.c SHNAME) */
enum { SH_PHASE, SH_NORMAL, SH_DENSITY, SH_WIND4, SH_RV, SH_INK, SH_FIBRE, SH_N };
extern const char *const SHNAME[SH_N];
#define MAXLEV 10

typedef struct {
    int n;
    double *z, *y, *x;      /* control points, level-0 voxels, sorted by z */
} axis;

typedef struct {
    char *dir;              /* group key of the regions directory (one array per region) ... */
    char *array;            /* ... or one shared array key holding every region at its origin */
    int size;               /* default region edge, level-0 voxels */
    int n;
    int64_t (*origin)[3];
    int *rsize;             /* per-region edge (origins given as [z,y,x,size]), else size */
} regions;

typedef struct {
    char *name;
    store *s;
    char *ct_key;
    store *lv_s; char *lv_key; z3 *lv[MAXLEV]; int lv_tried[MAXLEV];   /* "latvol": {"root", "ct"}: the same CT as latent cells (latvol.h), train --lat-direct-p's
                                                                          direct windows (source_lat: lazily opened, nullptr when absent / not latvol / another shape) */
    store *ct_ms; char *ct_mkey;   /* "ct_mirror": {"root", "ct"}: the levels the source's own store lacks are read from this one (e.g. the HTTP mirror) */
    double um;              /* level-0 voxel size */
    double weight;
    double ink_weight;   /* "ink_weight" (default 1): train --ink-head, this source's ink loss x the factor (e.g. pseudo labels < human) */
    double surf_weight;  /* "surf_weight" (default 1): train --ink-surf, this source's surface-head loss x the factor (S3 teacher pixels: 0.5) */
    int surf_only;       /* "surf_only" (default 0): 1 = only the surface head trains on this source (teacher maps): no voxel ink / MIL loss, soft labels */
    int min_level;    /* training never draws levels below this (e.g. 1 for a 1.1 um scan whose level 0 is finer than the others) */
    int max_level;    /* ... nor above this (-1: no limit); e.g. a teacher target whose coarser levels are only downsampled copies */
    int geometry;     /* 0: never spatially augmented (zoom / rotation / elastic) */
    int crush_fine;   /* "crush_fine": N: --aug-crush windows pull their CT from N levels finer of the same scan (a 2^N box mean per voxel);
                         -1 (absent): train --aug-crush-fine */
    int trust_band;   /* > 0: background labels are trusted only within this many level-0 voxels of an annotated surface (partial annotations) */
    float head_w[SH_N];   /* "heads": {"phase": 1, "rv": 0, "ink": {"on": 1, "lambda": 0.5}, ...}: per train head a loss multiplier for this source's windows
                             (0 = the head is off here; absent: 1). src/train.c applies it to the head's logit gradient (task unwrap2 head slabs) */
    int head;         /* train --heads: the recto head this source's recto target trains (0: output channel 0; k >= 1: channel 1 + k) */
    int iso;          /* > 0: the scan's void cutoff (papyrus = CT >= iso) for train --iso-void / --iso-lift (0: --iso's value) */
    int pap_level;    /* "papyrus": raw CT >= this is papyrus for train --distill-papyrus (default "iso"; 0: unknown, no gate) */
    z3 *ct[MAXLEV];         /* lazily opened per level */
    int ct_present[MAXLEV]; /* 1 if the level exists in the pyramid */
    int nlev;
    /* per channel: either a pyramid (levels keyed like the CT) or a regions set; each target may live in
       its own store ({"root": ..., "group": ...}), else the source's store is used */
    store *tgt_store[NTG];
    char *tgt_key[NTG];
    z3 *tgt[NTG][MAXLEV];
    z3 *tgt_val[NTG][MAXLEV];   /* an onfly ink target with a holdout_file: the twin without the held-out exclusions, read by the validation sampler only (audit eval#2: the val ink target was unknown inside every held-out box) */
    int tgt_present[NTG][MAXLEV];
    int tgt_binary[NTG];      /* target bytes are 0/background, 255/surface; no ignore class */
    int tgt_min_level[NTG];   /* finest stored CT rung; binary targets can upsample finer requests */
    int tgt_side[NTG];        /* recto only, "encoding": "side": recto / verso side labels (src/band.h RV_*: phase-raster --pair 2), nearest-upsampled;
                                 the sampler turns them into recto-side / verso-side papyrus (channels 0 / 1) with the source's void cutoff */
    int tgt_votes[NTG];       /* "encoding": "side-votes" (tgt_side set too): bytes are src/votes.h vote codes, turned into side codes on
                                 read by tgt_vote_lut ("votes": {"rule": "unanimous" | "majority", "min": 1}); "soft": 1 keeps the codes and
                                 the sampler writes recto-side papyrus r / (r + v) (soft targets: not packable) */
    int tgt_votes_soft[NTG];
    uint8_t tgt_vote_lut[NTG][256];   /* hard: vote code -> RV_*; soft: vote code -> round(254 r / (r + v)), 255 below "min" votes */
    int tgt_erode[NTG], tgt_dilate[NTG];   /* binary targets: "erode" / "dilate" N voxels at the training level (bands of every teacher the same
                                              thickness: e.g. a thick pseudo-label band eroded to the published labels' width) */
    int tgt_prob[NTG];        /* "encoding": "prob": bytes are round(p * 255) (teacher probabilities, no ignore class); read as
                                 round(p * 254) and passed through without erode / dilate / soft / trust band */
    int tgt_prob254[NTG];     /* "encoding": "prob254" (tgt_prob set too): bytes already p * 254 with 255 = unknown (ufsm ink-splat), read as
                                 stored, so unknown stays ignored */
    struct fib_spec { char *afv, *extra, *map, *tr; double rad, guard, ring; int iso, piso, plane; } *tgt_fib[NTG];   /* {"fibre": {afv, extra, map | tr,
                                 radius, guard, ring, iso, plane "H" | "V"}}: the fibre planes computed per read from the polylines on the CT level's
                                 grid (src/fiberraster.c fiber_onfly_open; prob254; the stored fiber-raster output byte for byte, at every level) */
    regions *reg[NTG];
    z3 **reg_z[NTG];        /* lazily opened region arrays */
    z3 *reg_shared[NTG];    /* the shared array when reg[ch]->array is set */
    axis ax;                /* n == 0 when unknown */
    int64_t hold_o[3], hold_n[3];   /* optional held-out box (level-0 voxels); hold_n[0] == 0 when absent (= hold[0]: the validation box) */
    int64_t (*hold)[6]; int nhold;  /* all held-out boxes (z y x nz ny nx, level 0): no training label inside them */
    int hold_checked;       /* the boxes were checked against the CT extent (source_ct, first open) */
    int hold_mapped;        /* the holdout_file's boxes came through an onfly "map" (another scan's): one outside this (partial) scan holds nothing out, noted, not fatal */
    uint8_t *hold_nos;      /* per held-out box: 1 = "score": 0 in the holdout_file (masked from training, never a validation box: e.g. a second scan
                               without a registration, where a cross-scan leak cannot be ruled out) */
    uint8_t *hold_rej;      /* per held-out box (parallel to hold): 1 = rejected even in mask mode ("holdout_reject": the box names) */
    int hold_mode;          /* "holdout_mode": 0 the sampler's (train --holdout-mode), 1 "mask", 2 "reject": this source's training windows
                               that overlap a held-out box */
    int64_t (*box)[6]; int nbox;    /* optional "boxes": level-0 boxes [z, y, x, nz, ny, nx]: training windows inside one (by volume; task restore: of local CT) */
    /* optional band target (task band_affinity, src/band.h): winding_mod14 raster array on the 2x label grid,
       {"band": {"root": ..., "key": "4.8", "radius": 80, "span": 75}} under "targets" */
    z3 *band;
    float band_radius, band_span;   /* native voxels */
    z3 *aux; int aux_level;   /* optional {"aux": {"root", "key", "level"}}: a uint8 input volume on the grid of CT level aux_level (e.g. the
                                 papyrus void fraction pooled from 2.4 um); with sample_cfg.aux it becomes a fifth input channel */
    z3 *phase;   /* optional: the band field's winding phase (band.h PHASE_*) precomputed on the same label grid (ufsm phase-raster),
                    {"band": {..., "phase": {"root": ..., "key": "4.8"}}}: windows read it instead of computing the band field;
                    "level": L (default 1, the label grid) when it is on the grid of CT level L (e.g. "9.6" pooled by ufsm downsample,
                    level 2): samples of level L read it directly, of level L - 1 upsampled 2x */
    int phase_only;                  /* band without "root" + a stored phase with "level": s->band aliases s->phase (never read as codes:
                                        task unwrap2 reads the stored phase only); any phase level, 0 included (pseudo labels on ~9 um scans) */
    void *ink_fly[NTG];              /* an "onfly" ink target (inksplat.h inkfly_open): its handle, for the draw cells */
    float phase_onfly;               /* > 0: s->phase is computed from codes on read (band_onfly.h), this pair radius (codes voxels) */
    int phase_level, phase_direct;   /* the CT level whose grid the stored phase is on (1: the 4.8 um label grid of 2.4 um scans);
                                        phase_direct: "level" given, so samples of that level read it directly */
    int phase_sign;   /* "phase": {..., "phase_sign": -1}: the stored phase (and "winding") rise inward, against the convention (phase
                         rising outward from the axis, fit.h W): windows read p -> (252 - p) mod 252 (unknown stays unknown); the
                         winding mod 4 targets unwrap the negated phase, so they follow. Default +1. (2026-10-19: the 10-16 multi-scroll
                         wind-seed sets with a wrongly voted spiral sense, e.g. Paris 4 June / July, 0500P2) */
    z3 *phase_wt;    /* optional "phase": {..., "weight": {"root", "key"}}: uint8 confidence on the stored phase's grid (0..255 = 0..1): each 8^3
                        block of a window keeps its phase with probability w (a per-block draw), so the phase / winding losses see the label
                        with expected weight w (ufsm surf-labels gate confidence); applied where the ignore mask is (not on crushed / torn windows) */
    int scope_local; /* "scope": "local": the labels are right only locally (our own fits' turn counts drift): the winding mod 4 target
                        (task unwrap2 --wind4) stays unknown for this source; phase, normals and density train as usual. 2 = "w4": short-range only (our
                        gated spirals: consecutive sheets right inside a tile, turn counts not): the winding mod 4 trains (one gauge per tile, as
                        for every source), any long-range / count loss must skip it. "global" (default) */
    z3 *phase_ign;   /* optional "phase": {..., "ignore": {"root", "key"}}: a uint8 array on the stored phase's grid, nonzero = the phase there is not trained on (ufsm phase-conflict) */
    z3 *phase_pl[MAXLEV], *phase_ign_pl[MAXLEV];   /* source_phase_at: the stored phase / ignore pooled to levels coarser than phase_level (lazy views) */
    store *phase_store; double phase_key_um;   /* a stored (not onfly) phase: its store and its key's um; source_phase_at opens a coarser level stored in
                                                  the same group (ufsm downsample --mode phase, key = that level's um) instead of pooling per read */
    uint8_t *focus; int64_t focus_grid[3]; float focus_w;   /* optional "focus": {"map": RAW, "w": K} (ufsm phase-packing --map: per coarse occupancy cell 0 none, else
                                                              1 + 254 x packed share): the position draw takes a cell 1 + K x share times as often */
    uint8_t *hard; int64_t hard_grid[3]; int hard_lev; double hard_um; float hard_frac;   /* optional "hard": {"map": RAW, "frac": F} (ufsm hard-map: per cell of
                                                              2^lev level-0 voxels of a scan of "um" (RAW.json) 0 easy, 1..255 hard weight): that share of the source's position
                                                              draws takes a cell from the hard cells (villa's hard_fraction; hardspot 2026-11-27) */
    int64_t zb_below; float zb_k;   /* optional "zboost": {"below": N, "k": K}: occupancy cells with z index < N (cells of the occupancy grid, see the log line) are drawn K times as often */
    z3 *wcodes[2], *wcoarse[2]; int nwc;   /* optional "wpts": {"sets": [K, ...]} (<= 2) of the phase onfly sets: the mesh codes (1 + k mod 252, k = round(18 q), sparse: 1..254 on the meshes) and the coarse turn byte
                              (meshcodes.h, gpu -2) at the window level, direct (no pooling): train --distill-nce / --distill-far's absolute winding points (sample.c wpt_n). A stored
                              {"root", "key"} u8 array (tests) has no coarse array: k = code - 1 */
    z3 *wind;    /* optional, with a stored phase: the winding mod 14 turns on the same grid (ufsm phase-raster --winding; band.h
                    band_winding), {"band": {..., "phase": {...}, "winding": {"root": ..., "key": ...}}}: the --cond targets / condition */
    /* unlabelled scans (Phase U0, ufsm scanprep): */
    uint8_t *mask; int64_t mask_grid[3]; int mask_lev, mask_min;   /* optional "mask": {"map": RAW, "min": 2} (scanprep PREFIX.mask.raw, grid and "lev" in
                                                                     RAW.json): a source without a label occupancy index draws its windows around
                                                                     cells with code >= min (2: valid window centres, 1: any object cell) */
    int radial_sign;  /* "radial_sign": -1 (2026-11-28, atlas verso sources): train flips the direction input channels 1..3 of its windows (predict
                         --radial-sign -1 at training time; the recto head then learns the verso face these labels mark); 1 default */
    int ct_only;      /* "ct_only": 1: the source is drawn without any target (every channel's w = 0, mask = CT > 0): label-free terms */
    int nzslab; int64_t zslab[8][2];   /* optional "ct_zslabs" (ct_only): [[z0, z1], ...] level-0 z ranges; the scan's draw cells only there (a pod caching
                                          a slab of a scan too large for its disk, podink 11-24; sample.c label_occupancy, so ufsm prefetch follows it) */
    struct srpair *srp;     /* optional "sr_pair": {"role": "train" | "val", "lut": 1, "cache": 0} (src/srpair.h): the source is a real SR pair directory ("root");
                               task restore then reads its boxes instead of the CT (no CT levels are opened) */
    int view, view_level; char *view_map;   /* optional "view": {"map": REG.json (omit: this scan itself), "level": L (default 0)}: the second-scan
                                               view of scan fusion (src/view.h; sample_cfg.view_P), opened by the sampler (view_h) */
    struct sview *view_h;
    int nxs; char *xs_map[4];   /* optional "xscan": [{"map": REG.json}, ...] (<= 4): registered partner scans of this scan (it is each map's coarse
                                   scan) for --aug-xscan: the window's CT swapped for a partner warped onto it, labels kept; opened by the sampler */
    struct sview *xs_h[4];
    float sn_c[MAXLEV], sn_s[MAXLEV]; signed char sn_st[MAXLEV];   /* train --scan-norm: the per-level (center, scale) of scannorm.h, computed on the
                                                                       first window at the level (sn_st 1 done, -1 failed: the window z-score) */
    float norm_c, norm_s;   /* optional "norm": {"center": c, "scale": s} (scanprep stats: median, scale): the CT input is (v - c) / s for this
                               source instead of the window's own z-score (norm_s 0: off, the default) */
    int nemb, emb_level; char *emb_grp[8], *emb_name;   /* optional "emb": {"groups": [DIR, ...] (<= 8), "name": "pca64", "level": L}: unit-vector feature
                               targets (dinovol-embed / emb-pca zarr groups in global cells of this scan; the embedding voxel = a level-L voxel) for
                               train --distill (sample_cfg.emb_ch); where several groups cover a cell the first with a vector wins */
    int ncond; char *cond_dir[16];   /* optional "cond": {"fields": [DIR, ...] (<= 16)}: fit-field sets (predict --fit-zarr: fields.json + zarr planes; another
                               model's, e.g. try9's) on this scan, the conditioning input of train --cond-fields (src/sample_cond.h); the first set holding a cell wins */
    unsigned long long aux_dflt;   /* sample.c aux_read: DEFAULTED printed once per (target channel, level): bit ch * MAXLEV + l (atomic builtins) */
    unsigned long long mil_n[7];   /* sample.c --ink-mil windows of this source: [0] with rays, [1..6] without (level, crushed, torn, delam, curved,
                                      no ray table) (atomic builtins; the DEFAULTED summary) */
} source;

typedef struct {
    int n;
    source *src;
    char *cache;
} sources;

sources *sources_load(const char *json_path);
void sources_set_onfly_cache_mb(size_t mb);   /* the shared memory LRU of every onfly phase array (--onfly-cache-mb); call before sources_load */
void sources_set_strict(int on);   /* unknown / unread sources-json keys: fatal (train --strict-sources 1) instead of a warning; call before sources_load */
void sources_set_cache(const char *dir);   /* overrides the file's "cache"; call before sources_load */
void sources_free(sources *S);

/* Lazily open CT / target arrays. Return nullptr if that level does not exist. */
z3 *source_ct(source *s, int level);
z3 *source_lat(source *s, int level);   /* the "latvol" twin of CT level `level` (nullptr: none) */
z3 *source_tgt(source *s, int ch, int level);          /* pyramid target only */
/* the stored phase on level `level`'s grid: s->phase at phase_level, a lazily made 2^k pooled view of it at coarser levels (ign 1: the
   "ignore" array the same way); nullptr finer or without one */
z3 *source_phase_at(source *s, int level, int ign);
z3 *source_tgt_for_level(source *s, int ch, int level, int *stored_level);
/* Return labels in the trainer's canonical 0/background,254/surface,255/ignore
   encoding. Binary masks are nearest-neighbour upsampled on their global voxel
   centres when shift>0; interior samples clamp to the last stored centre. */
int z3_read_label_grid(z3 *z, int binary, int shift, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads);
void source_set_val_read(int on);   /* this thread reads the validation twins of the onfly ink targets (sample.c sets it per draw) */
int source_read_target(source *s, int ch, int level, const int64_t o[3], const int64_t n[3], uint8_t *out, int nthreads);
z3 *source_region(source *s, int ch, int i);           /* regions target only */
int source_region_shared(const source *s, int ch);      /* 1 if region reads use absolute (array) coordinates */

/* Axis (y, x) at level-0 coordinate z by linear interpolation, clamped at the ends. */
void axis_at(const axis *a, double z, double *y, double *x);
int axis_load(axis *a, const char *path);              /* umbilicus JSON with control_points[{x,y,z}] */

/* Open level `level` of a pyramid group: by voxel size um0 * 2^level when the group has OME multiscales,
   else by the integer level name. cache may be nullptr. */
z3 *pyramid_open_level(store *st, const char *group, int level, double um0, const char *cache);

/* Rung of a voxel size: 0.6 * 2^k um -> k, rounded. */
int rung_of_um(double um);
void sources_open_all(sources *S, int nthreads);   /* eager parallel open of every level / target store */
