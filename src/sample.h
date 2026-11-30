/* Threaded patch sampler: draws (source, level, corner) tuples, decodes CT + teacher cubes, applies the
   48 cube symmetries and intensity jitter, and hands out ready batches from a ring buffer. */
#pragma once
#include "sources.h"
#include "cover.h"
#include "sheet.h"
#include "scan_augment.h"
#include "crush.h"
#include "nn.h"   /* (nn_aux_hdr) */
#include <stdint.h>
#include <stdio.h>

typedef struct {
    int P;                   /* patch edge (y, x; and z unless Pz) */
    int Pz;                  /* > 0: a slab window Pz x P x P (z thinner than y / x: the windings change in y / x); 0 = a P^3 cube.
                                Slabs: pyramid targets at levels >= 1 with a stored phase, z-keeping symmetries (augment 0, 3, 4),
                                no regions, cover, sheet, band, aux, cond, papyrus, dilation, CT / scanner / geometry augmentation */
    int B;                   /* batch size */
    int nworkers;
    int nbuf;                /* ring depth (batches) */
    uint64_t seed;
    double level_p[MAXLEV];  /* relative probability of each CT level (rung offset); 0 = never */
    int nrung; float rung_um[8], rung_w[8];   /* train --um-rungs U:W,..: levels picked by physical voxel size instead of level_p: a window draws rung k with
                                weight W among the rungs its source reaches, and reads the source's level nearest to U um (|log2| <= rung_tol octaves) */
    float rung_tol, rung_shift_p;   /* (0: 0.5); --rung-shift-p: the drawn rung moved to a neighbouring one (both ways alike) with this probability */
    double min_fg;           /* reject a patch whose CT nonzero fraction is below this */
    double empty_keep;       /* probability of keeping a patch whose target is all zero */
    double ink_pos_frac;     /* onfly ink sources with positive-label cells: the share of windows drawn around a positive cell (the rest around any
                                supervised cell), and no empty_keep rejection for them (train --ink-pos-frac; < 0: the old rejection draw) */
    int augment;             /* 0 = none, 1 = all 48 cube symmetries + intensity, 2 = the 24 proper rotations + intensity */
    int holdout;             /* 0 = train: never draw patches touching a source's holdout box; 1 = validation: draw only inside holdout boxes */
    int holdout_reject;      /* training windows that overlap a held-out box (any same-CT source's): 0 = keep the window, every label unknown
                                inside the box grown by holdout_guard level-l voxels ("mask", the default); 1 = drop and redraw ("reject").
                                A source's "holdout_mode" overrides it */
    int isf_hp, isf_step; float isf_pvox;   /* --ink-surf (isf_hp > 0): a surf_only source's rays cut to the patch's (inksurf.c isf_rays_crop; isf_win_build's arguments) */
    int ink_mil, mil_mode, mil_stride, mil_max; float mil_R, mil_r_um;   /* --ink-mil: each window's normal-pooled MIL rays (inksplat.h inkfly_rays of the source's onfly ink target:
                                mode, stride, reach R in window voxels; at most mil_max, evenly subsampled) into batch.mil / nmil, on the source grid (train maps them through the symmetry) */
    int strict_sources;      /* train --strict-sources 1: a weighted source with no eligible level ("excluded: no ... patch fits") stops sampler_start (fatal) */
    int holdout_guard;       /* the mask's margin around each held-out box, in voxels of the window's level (default 16) */
    int dilate;              /* > 0: dilate the surface band of pyramid targets by this many level-0 voxels (curriculum for thin targets) */
    int erode;               /* 0 or 1: native-grid face-neighbour erosion of binary targets before softening */
    float soft;              /* > 0: soft ridge target exp(-(d/soft)^2/2) around the surface (d = chamfer distance in level-0 voxels) */
    int soft_um;             /* 1: soft (and its annealed values) is in um, the same physical width for every source and level */
    int snap_jitter;         /* --snap-jitter 1 (sampbias 11-14): after the snap each axis moves one chunk up with p 0.5 (the floor put the drawn cell at index 3 of 0-5, so the + faces
                                of a labelled region got 3 of 6 window positions against 4 of 6 at the - faces; measured 0.50 vs 0.71 at the z edges) */
    int edge_boost;          /* --edge-boost 1: phase-occupancy cells repeated 1/(labelled share of their window box) times, <= 4: the outer turns / region edges were covered
                                0.58-0.85 (9.6 um) and 0.43-0.69 (19.2 um) of the interior */
    float vox_cap;           /* --vox-cap K: a source's geometry-head loss scaled by min(1, K x its mean known-phase share / the weighted mean share): the loss is a per-window
                                mean, so a source whose windows hold few labels got its voxels up to x8 (0500P2-gt) */
    float hard_frac;         /* --hard-frac F (hardspot 2026-11-27): > 0 overrides every "hard" source's frac (the share of its position draws from its hard cells), < 0 turns
                                them off, 0 keeps the json's */
    float focus_w;           /* --focus-w W: overrides every "focus" source's w (packed-sheet draw weight, off at 0 / without a map) */
    int stick;               /* --stick-src N: a rejected draw is retried from the SAME source up to N times (the rejections took 35-46 % of 1299 / 0139-u2ink draws) */
    int snap;                /* align training windows to the CT chunk grid (3x fewer chunks decoded per window) */
    int edge_spread;         /* train --edge-spread 1 (default 0): an occupancy draw whose centred window would cross the volume face takes a random
                                origin among the windows that hold the drawn voxel, not the clamped one (cells within P / 2 of a face all gave the same
                                window; data audit lower 11-14) */
    int scan_norm;           /* train --scan-norm 1: the CT input (v - center) / scale per scan and level (scannorm.h) instead of each window's
                                own z-score (a source's "norm" wins) */
    int deterministic;       /* 1: batch j holds samples j*B .. j*B+B-1, each drawn with its own rng seeded by (seed, index), and
                                batches come out in order: runs with the same seed see the same data regardless of thread timing */
    int xfmt;                /* also fill batch.x16: 0 = no (x only), 1 = fp16, 2 = bf16 (the trainer uploads x16 straight into the network input) */
    const cover_plan *cover; /* borrowed immutable finite plan; B=1, native resolution */
    uint64_t cover_start;    /* committed tile cursor at resume */
    int ct_augment;         /* conservative reconstructed-CT appearance augmentation */
    float symmetry_p;       /* chance of drawing a symmetry when augment enables geometry */
    float axis_jitter;      /* max auxiliary axis error in native voxels, p=.1, angle capped at 2 degrees */
    float ink_radial_drop; float axis_jitter_p, axis_jitter_deg;   /* its probability and angle cap (0: .1 and 2 degrees): an estimated umbilicus on other scrolls */
    int geometry_augment;  /* all 48 symmetries, including Z flips, with registered continuous warps */
    float rotate_degrees, rotate_p, elastic, elastic_p;
    float zoom_min, zoom_p;  /* zoom-in augmentation: with probability zoom_p the window shows a 1/z of the read cube, z uniform
                                in log over [zoom_min, 1] (zoom_min < 1), so the effective voxel size is level size * z;
                                needs geometry_augment; sources with "geometry": 0 and band-labelled native samples are never zoomed */
    float zoom_max, zoom_out_p; /* zoom-out augmentation: with probability zoom_out_p the window reads the next coarser level and shows
                                its central 1/2 z of it, z uniform in log over [1, zoom_max] (1 < zoom_max <= 2): an effective voxel size of
                                level size * z, from data 2x coarser (a coarser scan); needs geometry_augment, the dense-target tasks only */
    float label_morph, label_morph_p; /* signed soft-band distance offset; centreline preserved */
    scan_aug_cfg scan;       /* scanner-domain CT augmentation on the source grid (src/scan_augment.h); every p 0 = off */
    float affine_p, affine_aniso, affine_shear; /* anisotropic scale (log, per axis) + shear, magnitudes x scan.strength;
                                needs geometry_augment, same sources as the zoom */
    crush_cfg crush;         /* --aug-crush (src/crush.h): crushed windows (gap collapse, squash, bends) pulled from stored-phase sources
                                without target channels (task unwrap2); crush.p 0 = off. Needs augment + geometry_augment; such windows skip
                                the ordinary spatial warp (one resample) and keep unwarped radial channels */
    float xscan_p;           /* --aug-xscan: probability of swapping a window's CT for a registered partner scan of its source (sources
                                "xscan": [{"map": REG.json}]; labels kept, partner gaps CT 0; not crushed / chained / cover / validation windows); 0 = off */
    float tear_p, tear_um;   /* --aug-tear p / --aug-tear-um (largest displacement, um; 0: 480): the crush windows (stored phase, no target
                                channels) cut along a smooth surface across the sheets, one side shifted up to ~1+ turns (src/scrollaug.h),
                                the winding mod 4 unwrapped before the cut (it jumps across it); 0 = off */
    float delam_p, delam_hole; /* --aug-delam p / --aug-delam-hole (per site: a burned-out hole, else a peel; 0.5): the crush windows with
                                1-3 peels (a thin void opened inside a sheet, the winding kept) / holes (papyrus -> ash, labels kept); 0 = off */
    float curv_p;            /* --aug-curv p: crush-type windows re-bent about a moved axis (tighter core / flatter wraps; src/crush.h
                                crush_map_rebend), labels pulled, the radial channels follow the moved axis; 0 = off */
    float incl_p;            /* --aug-inclusions p: mineral grains, bubbles and debris pasted into the CT (src/scrollaug.h sa_incl), labels
                                unchanged; 0 = off */
    float density_p;         /* --aug-sheet-density p: stored-phase windows get a gain / offset per wrap (from the phase) and a slow
                                carbonisation field along the sheets, CT only (src/scrollaug.h sa_density); 0 = off */
    const sheet_dataset *sheet; /* borrowed sparse geometry, native-level B=1 task */
    int band;                /* 1: fill batch.band from each source's band target (task band_affinity, native level, no geometry warp) */
    double min_phase;        /* side 2: reject windows whose known phase covers less than this fraction of the voxels (0: keep all) */
    float phase_near_um;     /* > 0 (stored phase, side 2): the phase target only within this distance (um) of a labelled wrap voxel
                                (target channel 0): the stored phase interpolates between published wraps, and across a missing wrap
                                the interpolated phase is off by up to half a turn */
    int iso;                 /* the void cutoff of sources without "iso" (papyrus = CT >= iso; 0: off for them) */
    int iso_void;            /* 1 (with a cutoff): void (0 < clean CT < cutoff) more than iso_pap voxels from papyrus is background (0) everywhere,
                                beyond the trust band too (it is never a sheet: the haze between sheets); CT 0 stays ignored */
    int iso_pap;             /* the void shell around papyrus left to the trust band (an unlabelled sheet's recto lies there), level voxels */
    int iso_lift;            /* > 0 (with a cutoff): label voxels with no papyrus within this many level voxels are ignored (rows lifted off
                                the sheets into the void); the trust band is then measured from the labels that remain */
    int shell;               /* > 0: background within this many level-0 voxels of a hard label is ignored (labels a voxel or two off the
                                sheet are not answered with "background" right beside them); before the soft ridge and the trust band */
    float dist_sigma;        /* > 0: target channel 1 = 254 exp(-(d / sigma)^2 / 2), d the distance to channel 0's hard labels (level-0 voxels,
                                um with soft_um): a wide distance ridge trained beside the sharp recto (task surface, no channel-1 teacher) */
    int side, side_air;      /* side: 1 fills batch.side (band.h SIDE_*: recto / verso side of the nearest labelled recto) from the same band
                                field, 2 fills it with the winding phase (band.h PHASE_*); voxels with CT <= side_air (and CT 0) are unknown */
    int aux;                 /* 1: a fifth input channel from the source's aux volume (src/sources.h), symmetry applied like the CT;
                                batch.x / x16 then hold 5 channels per sample (with gpu_input: batch.auxc, built on the device) */
    int aux_nc;              /* gpu_input + aux: the coarse box edge (sample_aux_nc of the smallest aux / window level ratio) */
    float aux_drop;          /* gpu_input + aux: the probability a window's aux box is off (all 0: the net must not lean on the coarse model alone) */
    int pmask;               /* 1: fill batch.pm, the papyrus mask (CT > 0, symmetry applied) for heads whose loss covers all papyrus
                                (task unwrap: ink) */
    int cond_outside;        /* --cond-loss outside: batch.wind only where the condition does not reach (the net must count sheets there) */
    const struct papyrus_cfg *pap_head; /* task unwrap --pap-head (nullptr = off): batch.pap = the papyrus / void gap labels (src/papyrus.h
                                papyrus_local) of the clean CT before the scanner augmentation, symmetry applied */
    int cond;                /* 1 (train --cond): inputs 4-6 hold a condition drawn from the source's winding raster (cos, sin of
                                2 pi q' / 14, mask; q' = q + a random gauge k per sample, in a random pattern of the output frame) and
                                batch.wind the gauge-shifted winding for the targets (all unknown when no condition was drawn) */
    int phase_dense;         /* side 2: > 0 keeps a phase voxel whose windings lie more than phase_dense label voxels apart with probability
                                phase_dense / spacing (position hash): denser windings weigh more in the loss */
    const struct papyrus_cfg *papyrus; /* task papyrus (src/papyrus.h; nullptr = off): no target reads; channel 0 = papyrus labels from the
                                patch's clean CT at a random cutoff (before the scanner augmentation); batch.um then holds that cutoff in
                                input units ((t - mean) / sd, times the intensity jitter: the conditioning code) instead of a voxel size */
    int gpu_input;           /* train --gpu-input (needs xfmt and sample_gpu_input_ok): batch.x16 holds the CT channel only and batch.rad
                                each sample's radial record (nn.h nn_input_rad builds the 4 input channels on the device, bit for bit) */
    int w4_runs;             /* train --gpu-aug 3 (default on, UFSM_W4_RUNS=0 off): batch.w4r instead of the w4 / wcomp planes (host RAM: -2 B per voxel
                                per slot); sampler_start drops it (0) unless cubes, side_air 0, no --phase-near-um / --aug-tear / sheet, nn.o linked */
    int w4_dev;              /* train --gpu-aug 3: the winding mod 4 through band_wind4_dev (band_w4dev.h; the same bytes; the CPU path if it declines) */
    int gpu_aug;             /* train --gpu-aug (with gpu_input, cubes, no --ct-aug, side_air 0; sample_gpu_aug_ok): batch.ct8 holds each window's
                                source-grid bytes (after the seam shift) and batch.aug its scan_ct_rec (scanner plan, jitter, normalisation); the
                                device builds the CT channel (nn.h nn_aug_ct); batch.x16 is absent. The labels and masks are the CPU path's, byte
                                for byte (the output's zero set comes from the plan); the sampler still makes write_x's draws */
                             /* 2: also the labels of warped windows on the device (sample_gpu_lwarp_ok): batch.tm, side, w4, wcomp of a window whose
                                radial record is warped hold its SOURCE-grid labels (tm packed, unsymmetrised), nn_label_warp warps them;
                                write_spatial_tm's draws are made as ever; --min-phase counts the source-grid phase there */
    int axis_rec;            /* > 0: batch.axr holds each sample's scroll-axis record (SAMPLE_AXR floats, the layout of unet.h UNET_AXR:
                                the axis centre per window plane along the window dim nearest the axis, through the symmetry and the
                                warp) with div = axis_rec (the half-res factor); for train --attn-axis radial / --attn-pe scroll */
    float chain_p;           /* > 0: window chains (train --attn-mem): a fresh draw starts a chain with this probability; its next chain_len - 1 draws
                                of the same sample slot of the same worker walk from it (each chain_step x P, either along the scroll axis
                                following its centre, or around it at the window's radius, one direction per chain) on the same source, level
                                and symmetry, without warps or zoom; a rejected window ends the chain. batch.chid / chidx / choff (training
                                only: no cover, holdout or deterministic batches) */
    int chain_len;           /* windows per chain (default 8) */
    float chain_step;        /* the step over the window size (default 0.5) */
    int view_P;              /* > 0: scan fusion: per window a view_P^3 crop of the source's "view" (src/view.h: its own scan at the view level, or a
                                registered partner scan) centred on the window, the window's symmetry applied (batch.xv; no spatial warps or
                                zoom then); sources without a view give zero crops (batch.vok 0) */
    int pack_tm;             /* targets and mask as one code byte per voxel (batch.tm: SAMPLE_TM_* bits; t, m nullptr): every target value
                                0 or 255 and the mask 0 / 1 (hard two-class targets, e.g. the side encoding; a soft value aborts). The
                                trainer unpacks on the device (nn_unpack_tm): host batches 3 -> 1 byte per voxel */
    float lat_direct_p;      /* train --lat-direct-p: a training window of a source with a "latvol" twin at its level is a direct window with this
                                probability (0: never, no draw): cell-aligned, no augmentation at all (cfg.augment 0 for it), its CT from the latvol array
                                (the rebuilt bytes: labels, statistics, the fine stem) and its packed cell streams in batch.lvc for the device (the
                                trunk's input from the stored cells, predict's path); its replays are voxel windows of the same bytes */
    int replay;              /* train --replay K (>= 1): each built window is delivered K times, replays 2..K with a new device-side augmentation drawn
                                on the CPU from the same source-grid planes (a new symmetry + warp record, scanner plan without new label-touching ops,
                                intensity jitter): sampler_replay_ok lists the configurations (--gpu-aug 2 batches) */
    int replay_gap;          /* train --replay-gap G: a replay is handed out once G batches left since its window's previous use (FIFO over
                                the released windows; earlier only when no new window is ready, never under --det 1); 0: (slots - workers) K / (K - 1), at least 2, at most the slot count */
    int echo_max;            /* train --echo-max M (adaptive data echoing, 2026-11-14): when the trainer asks for a batch and no new window is ready, the
                                most recently used window again (a new device-side augmentation, as --replay) instead of waiting, each window at most M
                                more times; new windows are always preferred. 0 off; excludes --replay > 1; off under --det 1 (its decisions are timing-dependent) */
    int echo_keep;           /* the released windows held as echo candidates (the trainer: the windows a step takes, 1 under --split z, the GPU count otherwise);
                                a builder short of a free slot takes back the oldest candidate */
    int ink_bits;            /* --rv ink plane as batch.inkb (1 bit per voxel) + ct8 instead of batch.ink (host RAM: 7/8 B per voxel per slot);
                                sampler_start drops it (0) unless --gpu-aug 2 cubes with the rv cutoff and no seam op / packed plane / sheet */
    int plane_bank;          /* train (B 1, no replays / chains / cover): 1 = a slot holds as many label planes as the neediest source fills, the label
                                roles (side, w4, wcomp, ink, aux) of a window whose source leaves them all unknown point at one shared 255 plane
                                (sampler_start sets the plane count, or 0 where it does not apply; identical bytes to the trainer) */
    int slot_skip;           /* batch planes the trainer never reads, not allocated nor filled (host RAM: 1 byte per window voxel per slot each):
                                1 batch.tm (train: g_tm_unused, the unwrap2 head slabs), 2 batch.pm (unwrap2 without --pap-head),
                                4 batch.t / batch.m (the unpacked targets, g_tm_unused without --pack-targets: --split; sample.c sample_tm_unused) */
    int wind4;               /* train --task unwrap2 (side 2, stored phase): batch.w4 / wcomp, the relative winding mod 4 of each window
                                (src/band.h band_wind4: the stored phase unwrapped over the window before the air test, its components
                                kept as separate gauges); warped samples pull it through the warp within one component */
    int wind4_step, wind4_min;   /* band_wind4's maxstep (phase codes; 0: 80 = 0.32 turn) and minsize (voxels; 0: 512) */
    int wind4_tile;          /* band_wind4_tiled's tile edge (at least P / 6: <= 216 tiles, one gauge each); < 0 the whole window */
    int ink_plane;           /* train --task unwrap2 --ink-head 1: batch.ink, the source's "ink" target (targets.ink, prob254: p * 254, 255 unknown)
                                on its own plane, not in the target channels (whose packed form stays hard); unknown where CT 0, where the
                                scanner augmentation ignores labels and on crushed / torn / delaminated / re-bent windows; warped windows
                                pull it trilinearly over known corners (all corners of weight > 1e-7 known, else unknown) */
    int ink_fib;             /* the ink plane is the fibre plane (train --fib-normal-lambda without --ink-head / --rv): the source's "fibre" target,
                                else its "sheet" / "ink" one (the layout before the registry) */
    int aux_n, aux_ch[4];    /* train head registry: aux_n (0..4) more prob254 planes batch.aux[j], read and warped like the ink plane: aux_ch[j] the
                                source target slot (CH_SHEET its "ink", CH_FIB "fibre" (fib_sheet: else the "ink" one), CH_FIBH / CH_FIBV) */
    int fib_sheet;
    int ink_ch;              /* > 0: the ink plane (batch.ink) reads this target slot (train: the plane 0 of a fibre-head-only registry, CH_FIBH) */
    int rv_iso;              /* train --rv 1 (task unwrap2): the ink plane carries papyrus instead of ink: 254 where the clean CT >= the source's
                                "iso" (else this cutoff), 0 below (void), 255 unknown (CT 0, scanner-augmentation ignores); warped like the ink */
    int restore;             /* 2: real SR pairs (sources with "sr_pair", src/srpair.h): batch.t row = [target P^3 (through the pair's intensity map) |
                                the native input crop (P / 4)^3], both under one symmetry and tone LUT. 1, task restore: no target reads; batch.t holds the clean CT window alone (B x P^3, tone LUT and symmetry applied),
                                batch.x / x16 and batch.m are absent (the trainer degrades the window on the device); training windows lie inside a
                                source "boxes" entry when the source lists boxes, validation windows inside its holdout box; level = the source's min_level */
    int cnd_div; float cnd_drop;   /* train --cond-fields: batch.cnd, the sources' "cond" fit fields (sample_cond.h, COND_K planes) on the grid of cnd_div^3
                                window voxels per cell through the window's symmetry and warp; a window keeps none (all 0) with probability cnd_drop (one draw
                                per window, only when cnd_div > 0), on crushed / torn / re-bent windows and outside the sets. 0: off */
    float emb_pap;           /* train --distill-papyrus F: targets only on head cells >= F papyrus (sources "papyrus" / "iso"; sample_emb.h); 0 off */
    int wpt_n;               /* train --distill-nce / --distill-far: batch.wpt, up to wpt_n GT winding points per window (sources "wpts": the mesh codes 1..254 on papyrus), no warps */
    int emb_ch, emb_div;     /* train --distill: batch.emb, the sources' "emb" feature targets (emb_ch channels, sources.h) on the grid of emb_div^3 window
                                voxels per cell (the head's level), pulled at each cell centre through the window's symmetry and warp (trilinear,
                                renormalised); none (0) on crushed / torn / re-bent windows, sources without "emb" and cells outside its groups */
    int thp_off;             /* 1: no transparent huge pages for the worker scratch whatever gpu_aug says (train's validation sampler: it warps nothing,
                                and with gpu_aug 0 each fresh regen pass compacted memory for its huge pages; DESIGN 2026-11-17 trainperf) */
} sample_cfg;
/* the configurations whose every sample takes write_x (no warp, sheet prior, slab appearance plan, aux or condition channels): the
   radial channels then follow from the window's corner, symmetry and axis centres alone */
int sample_gpu_input_ok(const sample_cfg *c);
int sample_gpu_aug_ok(const sample_cfg *c);   /* train --gpu-aug possible with this configuration (needs gpu_input) */
int sample_gpu_lwarp_ok(const sample_cfg *c);   /* train --gpu-aug 2 possible (sample_gpu_aug_ok, packed targets, no sheet / gap / distill / cond / band / aux labels; pmask: from the packed mask bit) */
int sample_mil_map(void *rays, int n, const int perm[3], const int flip[3], const void *spatial, int Pz, int P);   /* cfg.ink_mil: inkray list (source grid) -> output window, in place; returns the kept count */
void sample_warp_ink(const uint8_t *src, uint8_t *dst, int P, const int perm[3], const int flip[3], const void *spatial);   /* cfg.ink_plane: a warped window's ink plane (src: the source grid) */
void sample_phase_cssn(const float **cs, const float **sn);   /* the phase codes' cos / sin (PHASE_PERIOD floats; the warps' tables) */

typedef struct {
    float *x;                /* B x 4 x P^3: z-scored CT, radial z (0), radial y, radial x; nullptr when cfg.xfmt */
    uint16_t *x16;           /* the same in 16 bits when cfg.xfmt (then the only copy), else nullptr */
    uint8_t *t;              /* B x NCH x P^3: target probability * 255 (from the label encoding) */
    uint8_t *m;              /* B x P^3: 1 where CT > 0 and the label is not ignore (loss mask) */
    uint8_t *w;              /* B x NCH: 1 if channel has a teacher in this sample */
    int16_t *src;            /* B: source index */
    int8_t *level;           /* B: CT level */
    float *um;               /* B: effective voxel size of the input (source um * 2^level * zoom) */
    int64_t (*corner)[3];    /* B: level-0 corner */
    sheet_batch **sheet;     /* B sparse records; null for legacy task */
    uint8_t *band;           /* B x P^3 band per voxel (src/band.h: 1/18-turn steps mod 252, 255 unknown) when cfg.band */
    uint8_t *side;           /* B x P^3 side (src/band.h SIDE_*) or winding phase (PHASE_*) per voxel when cfg.side */
    uint8_t *pm;             /* B x P^3 papyrus mask (1 where CT > 0) when cfg.pmask */
    uint8_t *wind;           /* B x P^3 winding mod 14 + gauge (band.h band_winding encoding, 255 unknown) when cfg.cond */
    uint8_t *pap;            /* B x P^3 papyrus labels when cfg.pap_head: 0 void, 1 papyrus, 255 ignored */
    uint8_t *w4, *wcomp;     /* B x P^3 each when cfg.wind4: winding mod 4 (63 codes per turn, 255 unknown) and its component (0..14, 255 none) */
    int use;                 /* sampler_next: 0 a new window, k its k-th replay (--replay) */
    void *w4r;               /* cfg.w4_runs: B band_w4dev.h w4runs (the winding as runs, malloc'd and kept per slot) instead of w4 / wcomp; side then
                                holds every window's phase on the source grid (the device applies the symmetry, nn_label_sym / nn_w4runs_label) */
    uint8_t *ink;            /* B x P^3 when cfg.ink_plane: ink prob254 (0..254, 255 unknown) */
    uint8_t *aux[4];         /* B x P^3 each for j < cfg.aux_n: the extra prob254 planes (ink / fibre), as batch.ink */
    uint8_t *bank[8]; int nbank;   /* cfg.plane_bank: the slot's label planes; side / w4 / wcomp / ink / aux point into them or at the sampler's 255 plane */
    uint8_t *inkb;           /* cfg.ink_bits: B x P^3 / 8, the --rv papyrus plane's known bit per voxel (bit j of byte k: voxel 8 k + j,
                                source grid) instead of batch.ink; the plane is known ? (ct8 >= ink_it ? 254 : 0) : 255, built on the device
                                (nn_ink_bits: the window's symmetry / warp after) */
    int16_t *ink_it;         /* cfg.ink_bits: B, the window's papyrus cutoff (> 255: no papyrus) */
    void *rad;               /* cfg.gpu_input: B radial records of NN_RAD_REC(Pz) bytes (nn.h), x / x16 then one channel per sample */
    uint8_t *auxc;           /* cfg.gpu_input + aux: sample_aux_bytes(B, aux_nc): B nn_aux_hdr, then each window's coarse aux box (nn.h) */
    uint8_t *ct8;            /* cfg.gpu_aug: B x P^3 source-grid CT bytes (sample.h gpu_aug), else nullptr */
    void *aug;               /* cfg.gpu_aug: B scan_ct_rec (scan_augment.h) */
    void *four;              /* cfg.gpu_aug with SA_FOURIER configured: B scan_four (scan_augment.h), else nullptr */
    float *axr;              /* cfg.axis_rec: B records of SAMPLE_AXR(P) floats */
    int64_t *chid;           /* cfg.chain_p: B chain ids (-1: not in a chain) */
    int *chidx;              /* B: the window's index in its chain (0: the start) */
    float *choff;            /* B x 3: the window's offset from the previous one of its chain in the window frame (z, y, x after the
                                symmetry), over the window size P; 0 at a start */
    uint8_t *xv;             /* cfg.view_P: B x view_P^3 view crops (uint8 CT, 0 outside) */
    uint8_t *vok;            /* B: 1 where the window has a view crop */
    uint8_t *tm;             /* cfg.pack_tm: B x P^3 codes (bit 0: target 0 = 255, bit 1: target 1 = 255, bit 2: mask), t / m nullptr */
    int xch;                 /* input channels stored per sample in x / x16 (4, 5 with aux, 7 with cond, 1 with gpu_input) */
    void **mil0; int *nmil0;   /* cfg.ink_mil: the same rays on the source grid (before the symmetry / warp), re-mapped by --replay's re-drawn geometry */
    void **mil; int *nmil;   /* cfg.ink_mil: per window its inkray list (malloc'd, kept with the slot) and count; source-grid window voxels, held-out boxes + guard dropped */
    uint8_t *latd;           /* cfg.lat_direct_p: B, 1 where the window is a direct window (its streams below), else 0 */
    uint8_t *lvc; size_t lvcap;   /* B x lvcap: each direct window's packed latvol streams (latvol_read.h lv_read_box) */
    void *lvr; int lvmax;    /* B x lvmax lv_chunk_ref (nn_latvol.h): the streams' offsets in its lvc part and first cells */
    int *nlvr; size_t *lvn;  /* B: the streams and bytes of each direct window */
    const void **lvz;        /* B: the latvol array (z3 *) of each direct window (its codec: z3_latvol) */
    int8_t *cnd;             /* cfg.cnd_div: B x COND_K x (Pz / cnd_div) x (P / cnd_div)^2 conditioning planes (sample_cond.h) */
    int32_t *wpt;            /* cfg.wpt_n: B x wpt_n x 4 (z, y, x in the window, code 1..254), the first nwpt[i] rows of window i (the symmetry applied; none under a warp) */
    int *nwpt;               /* cfg.wpt_n: B counts */
    int8_t *emb;             /* cfg.emb_ch: B x emb_ch x (Pz / emb_div) x (P / emb_div)^2 feature targets (int8 x 127 unit vectors, channel planes; a cell
                                with all channels 0 has none) */
} batch;
#define SAMPLE_AXR(P) (4 + 2 * (P))   /* = unet.h UNET_AXR(P) */
/* a window chain's next corner on (sample_cfg.chain_p; level-l voxels of a scan of shape `shape`): mode 0 along the axis, 1 around it,
   dir +-1, step_frac x P. 0: on is inside the scan */
void sample_lat_direct_stats(uint64_t *n, uint64_t *over);   /* --lat-direct-p: direct windows built, draws over the stream buffer */
int sample_chain_next(const axis *ax, int l, const int64_t shape[3], int Pz, int P, int mode, int dir, float step_frac, const int64_t o[3], int64_t on[3]);
/* the scroll-axis record (SAMPLE_AXR(max(D, P)) floats, unet.h UNET_AXR) of a window of D x P x P source voxels at corner o (level
   voxels), the axis centres cyz / cxz per source z, seen through the cube symmetry (perm, flip as sample.c sym); unwarped. Exposed for
   tests */
void sample_axis_record(float *r, const int64_t o[3], int D, int P, int hasax, const int perm[3], const int flip[3], const float *cyz,
                        const float *cxz, int div);
/* the same through the warp of sample_write_spatial_test (aug_seed, zoom, affine): cubes */
void sample_axis_record_spatial_test(float *r, const int64_t o[3], int P, int hasax, const int perm[3], const int flip[3], const float *cyz,
                                     const float *cxz, uint64_t aug_seed, float zoom, int affine);

typedef struct sampler sampler;

typedef struct { uint32_t *idx; size_t n; int lev; int64_t shape[3]; uint32_t *pidx; size_t pn; } occ_index;   /* coarse label cells that contain surface
    (pidx / pn: an onfly ink source's cells with positive labels: the stratified draw, cfg ink_pos_frac) */
occ_index source_occupancy(source *s);
/* every source's draw cells on parallel workers (UFSM_OCC_THREADS, default the CPUs <= 8): o[i] = source_occupancy(&S->src[i]); nullptr: run serially */
occ_index *sources_occupancy_all(sources *S);
/* warm the CT chunk cache for the labelled cells of every pyramid source (levels 0..maxlev, a fraction of the cells) */
/* warm the CT chunk cache around every labelled cell: training windows up to P level voxels at the levels a source trains on
   (min_level .. min(maxlev, max_level)), their coarse-probe levels (+3) and every level >= 4 in full; dry: count the chunks only */
int sources_prefetch(sources *S, int maxlev, int nthreads, double fraction, int P, int dry, double min_free_gb);   /* 0 ok, 1 fetch failures, 3 cache disk below min_free_gb (checked per shard) */
/* the stored phase interpolated into a window of a 2^shift finer grid (shift >= 2): ph the grid region read (ln[0] x ln[1] x ln[2] codes,
   first voxel lo, PHASE_UNKNOWN outside the array), o the window corner, D x P x P codes out. sample_phase_interp: separable, polynomial
   atan2 (the sampler's path); _ref: 8 neighbours per voxel, atan2f (codes agree but for +-1 at float ties; tests/test_phase_interp.c) */
void phase_weight_drop(uint8_t *ph, const uint8_t *w, int Pz, int P, uint64_t seed);   /* sources "phase" "weight": 8^3 blocks kept with probability w / 255 */
/* the outward test of a window's phase (Pz x P x P, source grid, the window corner o in level voxels; cyz / cxz: the scroll axis centre per window
   z in the same voxels): every 8th voxel per axis with a known phase and known +z / +y / +x neighbours gives the phase gradient (circular
   differences); where it is radially aligned (|cos| >= 0.7 with the direction from the axis), out[0] counts it rising outward, out[1] inward.
   A label set whose windings are numbered inward (phase, rv, normals, wind4 reversed) shows out[1] > out[0]. Adds to out */
void sample_phase_outward(const uint8_t *ph, int Pz, int P, const int64_t o[3], const float *cyz, const float *cxz, uint64_t out[2]);
void sample_hold_audit(const sampler *sp, const batch *b, int i, uint64_t *vox, uint64_t *known);   /* UFSM_HOLD_AUDIT: window i's known labels inside held-out boxes (a leak) */
int sample_hold_frame_selftest(void);   /* the hold audit's output-frame read vs sym_u8 (tests/test_hold_frame.c); 0 = pass */
void sampler_outward_stats(sampler *sp, int si, uint64_t out[2]);   /* the per-source totals of sample_phase_outward over the drawn windows */
void sample_rung_marginals(sampler *sp, int si, double q[8]);   /* --um-rungs: the rung shares source si's draws get (weights, then --rung-shift-p's move) */
void sample_phase_interp(const uint8_t *ph, const int64_t ln[3], const int64_t lo[3], const int64_t o[3], int D, int P, int shift, uint8_t *side);
void sample_phase_interp_ref(const uint8_t *ph, const int64_t ln[3], const int64_t lo[3], const int64_t o[3], int D, int P, int shift, uint8_t *side);
sampler *sampler_start(sources *S, const sample_cfg *cfg);
/* Block until a batch is ready; the pointer stays valid until sampler_release. */
batch *sampler_next(sampler *sp);
int sampler_failed(const sampler *sp);   /* read failure or exhausted draw retries; stopped samplers never publish partial batches */
void sampler_release(sampler *sp, batch *b);
int sampler_replay_ok(const sample_cfg *c);   /* --replay is possible for this configuration */
/* sampler_next with an echo gate (--echo-max): an echo is handed out only once busy(arg) returns 0 (the trainer: a GPU has run out of
   queued work), until then a new window that becomes ready is still taken; busy nullptr: echo as soon as no new window is ready */
batch *sampler_next_gate(sampler *sp, int (*busy)(void *), void *arg);
void sampler_echo_stats(sampler *sp, uint64_t *fresh, uint64_t *echoed);   /* windows served new / as echoes so far */
/* one hash per batch plane, the planes as the plain (byte-plane) path holds them: ink bits and w4 runs rebuilt on the host; names[q] /
   hs[q] for q < the return value (<= max). UFSM_BATCH_HASH=1 prints them per sampler_next */
int sampler_batch_hash(const sampler *sp, const batch *b, const char **names, uint64_t *hs, int max);
void sample_ink_from_bits(const uint8_t *ct8, const uint8_t *bits, int it, size_t n, uint8_t *out);   /* the --rv plane from ct8 + batch.inkb (source grid) */
void sampler_hostmem(const sampler *sp, FILE *f, size_t pinned);   /* UFSM_HOSTMEM=1: host memory by owner (stderr line "hostmem:"; pinned: nn_host_bytes()) */
void sampler_stop(sampler *sp);
/* Stats: patches rejected / produced since start. */
void sampler_stats(const sampler *sp, uint64_t *produced, uint64_t *rejected);
/* per source and level (SL_*): draws dropped on a holdout overlap (reject mode), on empty targets, on the coarse CT probe, on the CT read's
   min_fg; windows kept with a holdout mask; windows produced */
enum { SL_HOLD, SL_EMPTY, SL_PROBE, SL_FG, SL_MASKED, SL_PROD, SL_OTHER, SL_N };   /* SL_OTHER: no level / no window position (pick_level, patch / box bounds, a shape smaller than the window; level 0's slot when no level) */
void sampler_level_stats(sampler *sp, int si, int l, uint32_t out[SL_N]);
uint64_t sampler_crushed(const sampler *sp);   /* --aug-crush windows drawn so far */
enum { AUGN_XSCAN, AUGN_TEAR, AUGN_DELAM, AUGN_DENSITY, AUGN_CURV, AUGN_INCL, AUGN_HIST, AUGN_N };   /* AUGN_HIST: the scanner op hist (--aug-hist) planned */
uint64_t sampler_aug_count(const sampler *sp, int which);   /* windows that received a scroll augmentation (AUGN_*) so far */
/* draws dropped by reason: [0] the coarse CT probe (min_fg, before the CT read), [1] the CT read's min_fg, [2] empty targets
   (empty_keep), [3] overlapping a holdout box (training; not counted in rejected) */
void sampler_reject_reasons(const sampler *sp, uint64_t why[4]);
void sampler_hard_stats(const sampler *sp, int si, uint64_t out[3]);   /* source si: windows kept from a hard-cell draw, all its kept windows, kept windows on a hard cell
                                                                          (by either draw: the unboosted rate is (out[2] - out[0]) / (out[1] - out[0])) */
void sampler_prof_print(const sampler *sp);   /* env UFSM_SAMPLER_PROF=1: per-stage cpu ms per patch */
/* UFSM_SAMPLER_PROF: windows built and their mean wall ms from the first draw attempt, by source class (0 labelled, 1 ct_only) */
void sampler_class_stats(const sampler *sp, uint64_t n[2], double ms[2]);
void sampler_set_soft(sampler *sp, float sigma);   /* change the soft-target sigma while running (annealing); patches already drawn keep theirs */

sample_cfg sample_cfg_default(void);
float sampler_vox_scale(const sampler *sp, int si);   /* --vox-cap: the source's loss factor (1 without it) */
/* augmentation presets for the dense-target tasks (train --aug): "none" (symmetries + intensity jitter only, the old default) or
   "all" (every scanner-domain op, continuous geometry, zoom in and out, axis jitter; sample.c sample_aug_preset). Sets the fields only
   (explicit flags override them afterwards); 0 on success, -1 for an unknown name. */
int sample_aug_preset(sample_cfg *c, const char *name);
enum { SAMPLE_TM_T0 = 1, SAMPLE_TM_T1 = 2, SAMPLE_TM_M = 4 };
/* the packed code of n voxels from two target channels (each 0 or 255) and a 0 / 1 mask; out may be m (in place). -1 at a value
   that does not fit (a soft target or a mask weight), its index in *bad. Exposed for tests. */
int sample_pack_tm(const uint8_t *t0, const uint8_t *t1, const uint8_t *m, size_t n, uint8_t *out, size_t *bad);

/* Pool a uint8 cube by 2 (mean); out has edge n/2. Exposed for tests. */
void pool2_u8(const uint8_t *in, int n, uint8_t *out);
/* --cond: one sample's condition and gauge-shifted winding (src/sample.c cond_draw) with an rng seeded by seed; X: 7 x P^3 floats,
   inputs 4-6 written. Exposed for tests. */
void sample_cond_draw(uint64_t seed, int P, const uint8_t *w, uint8_t *wout, float *X, int outside);
/* a "radial_sign": -1 source: the window's direction input reversed; rec (--gpu-input): header word 6 bit 2 (the device negates);
   else channels 1..3 of the host window (H 16-bit: the sign bit, X fp32), each 4 x p3. Exposed for tests (tests/test_gpu_input.c). */
void sample_radial_negate(void *rec, float *X, uint16_t *H, size_t p3);
/* --gpu-input: write_x of one D x P x P window twice with the same rng seed (jitter on): H4 the four 16-bit channels (4 x D P^2), H1
   the CT channel alone and rec its radial record (NN_RAD_REC(D) bytes). xfmt 1 fp16, 2 bf16. Exposed for tests (tests/test_gpu_input.c). */
void sample_write_x_test(const uint8_t *ctu, int D, int P, const int64_t o[3], float mean, float isd, int hasax, const float *cyz,
                         const float *cxz, const int perm[3], const int flip[3], int xfmt, uint64_t seed, uint16_t *H4, uint16_t *H1, void *rec);
/* --gpu-input with a continuous warp: write_spatial of one P^3 window (rotation degrees / elastic / zoom / affine from aug_seed as the
   sampler draws them) twice with the same rng seed: H4 the four 16-bit channels, H1 the CT channel alone and rec its radial record
   (NN_RAD_REC(P) bytes, with the warp); also T / M (NCH x P^3 / P^3) from the hard-target warp (nearest code) when hard. Returns the
   warp's active flag. Exposed for tests (tests/test_gpu_input.c). */
int sample_write_spatial_test(const uint8_t *ctu, const uint8_t *tgt, const uint8_t *mask, int P, const int64_t o[3], float mean, float isd,
                              int hasax, const float *cyz, const float *cxz, const int perm[3], const int flip[3], int xfmt, uint64_t seed,
                              uint64_t aug_seed, float zoom, int affine, int hard, uint16_t *H4, uint16_t *H1, void *rec, uint8_t *T, uint8_t *M);

/* gpu_input + aux (2026-11-25, the cascade input): the coarse aux box of a window on the device (nn.h nn_aux_hdr). sample_aux_nc: the box
   edge for windows f = 2^(aux level - window level) times finer than the aux grid; sample_aux_bytes: batch.auxc's size; sample_aux_byte:
   the host reference of the device's per-voxel byte (u: the voxel's source-frame position, u[0] < 0 outside the cube) */
int sample_aux_nc(int P, int f);
size_t sample_aux_bytes(int B, int nc);
int sample_aux_byte(const uint8_t *auxc, int n, const float u[3]);
void sample_aux_place(const int64_t o[3], int f, nn_aux_hdr *h, int64_t oc[3]);   /* a window at corner o (its level), f: the box origin oc and h->o, inv_f */
