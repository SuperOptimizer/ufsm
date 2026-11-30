/* ufsm train: sampler -> pinned batches -> one or more GPUs (data parallel, gradients averaged through the
   host) -> UNet -> BCE+Dice -> AdamW/EMA, with held-out validation batches, CSV log and checkpoints. */
#include "ckring.h"
#include "gns.h"
#include "optcheck.h"
#include "defaulted.h"
#include "gnmode.h"
#include "nn.h"
#include "sysinfo.h"
#include "checkpoint.h"
#include "sample.h"
#include "sample_cond.h"
#include "band_w4dev.h"
#include "dn_pot.h"
#include "store.h"
#include "papyrus.h"
#include "restore.h"
#include "srpair.h"
#include "cover.h"
#include <limits.h>
#include <sys/statvfs.h>
#include <errno.h>
#include <openssl/evp.h>
#include "sources.h"
[[gnu::weak]] int inkfly_cache_budget(size_t);   /* (inksplat.o: the shared ink cache budget, --ink-cache-mb) */
#include "inksplat.h"
#include "gpudec.h"
#include "meshcodes.h"
#include "inkmil.h"
#include "inksurf.h"
#include "hgs.h"
#include "dcache.h"
#include "band_onfly.h"
#include "fiberraster.h"
#include "split.h"
#include "unet.h"
#include "latfit.h"
#include "nn_lp.h"
#include "nn_latvol.h"
#include "latvol.h"
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#include <fcntl.h>
#include "embz.h"
#include "sample_emb.h"
#include "ssl.h"
#include "dino.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
/* the start-up timeline (2026-11-20, devspeed: 10-20 min start-ups nobody could split): until the first step ends every stderr line of
   train.c starts "t+12.3s " (monotonic since cmd_train), and tl_mark() records the phase ends for one "startup:" summary line after the
   first step. Other files' lines stay as they are; UFSM_STARTUP_TIMES=0 turns the prefix off. */
static double g_tl0, g_tl_t[8]; static const char *g_tl_n[8]; static int g_tl_k, g_tl_on, g_tl_bol = 1;   /* mgpu: main (start-up, before the threads) */
static void tl_mark(const char *phase) { if (g_tl_k < 8) { g_tl_n[g_tl_k] = phase; g_tl_t[g_tl_k++] = now(); } }
static int tl_fprintf(FILE *f, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static int tl_fprintf(FILE *f, const char *fmt, ...) {
    va_list a; va_start(a, fmt); int r = 0;
    if (f == stderr && g_tl_on) {   /* (one write per line: the prefix and the text together, so another thread's line does not split it) */
        char b[4096]; int k = g_tl_bol ? snprintf(b, sizeof b, "t+%.1fs ", now() - g_tl0) : 0; const int m = vsnprintf(b + k, sizeof b - (size_t)k, fmt, a);
        if (m >= 0 && (size_t)(k + m) < sizeof b) { r = fputs(b, f) < 0 ? -1 : k + m; g_tl_bol = k + m > 0 && b[k + m - 1] == '\n'; va_end(a); return r; }
        va_end(a); va_start(a, fmt); if (k) fputs((b[k] = 0, b), f);
    }
    r = vfprintf(f, fmt, a); va_end(a);
    const size_t n = strlen(fmt); if (f == stderr) g_tl_bol = n && fmt[n - 1] == '\n';
    return r;
}
static void tl_summary(void) {
    if (!g_tl_on) return;
    g_tl_on = 0; char b[512]; size_t k = (size_t)snprintf(b, sizeof b, "startup: %.1f s to the first step's end:", (g_tl_k ? g_tl_t[g_tl_k - 1] : now()) - g_tl0);
    for (int i = 0; i < g_tl_k && k < sizeof b; i++) k += (size_t)snprintf(b + k, sizeof b - k, " %s %.1f s%s", g_tl_n[i], g_tl_t[i] - (i ? g_tl_t[i - 1] : g_tl0), i + 1 < g_tl_k ? "," : "");
    fprintf(stderr, "%s\n", b);
}
#define fprintf(...) tl_fprintf(__VA_ARGS__)
/* option lookups go through src/optcheck.h: opt_unread() warns about command-line --flags no lookup has asked for (2026-11-12: train
   silently ignored a mistyped "--sampler-only 200", the env UFSM_SAMPLER_ONLY being the real switch, and trained on a GPU for an hour).
   train checks once its setup is done (the options read only later in the loop are few); main() checks again when any command returns */
/* an optimizer label without the adaptive-controller tags "+la" / "+dg" (they carry no optimizer state of their own across a --resume) */
static void opt_label_core(const char *in, char *out, size_t cap) {
    size_t k = 0; for (const char *p = in; *p && k + 1 < cap; ) { if (!strncmp(p, "+la", 3) || !strncmp(p, "+dg", 3)) { p += 3; continue; } out[k++] = *p++; }
    out[k] = 0;
}
static const char *opt(int argc, char **argv, const char *name, const char *dflt) {
    opt_n(name);
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(name))) return argv[i + 1];
    return dflt;
}
static int train_unread_flags(int argc, char **argv) { return opt_unread("train", argc, argv); }
static double optd(int argc, char **argv, const char *name, double dflt) { const char *v = opt(argc, argv, name, nullptr); return v ? opt_atof(name, v) : dflt; }
static const char *g_aug_name = "none";   /* train --aug preset */

static volatile sig_atomic_t g_stop, g_sig;   /* mgpu: process (signal flags: sig_atomic_t, read by the main loop) */
static int g_stop_upd;   /* mgpu: config. --stop-at-update 1 (audit 11-14 train #11 lower): a SIGINT / SIGTERM inside an --accum update ends the run at that
                            update's last window (at most accum - 1 more windows), so the saved checkpoint drops no accumulated window; a second
                            signal stops at once (the old behaviour: the partial sum is lost, the resume's first update has fewer windows) */
static void on_sig(int s) { (void)s; if (g_stop_upd && !g_sig) g_sig = 1; else g_stop = 1; }

/* the head registry's aux plane roles (below) and the label stream planes: phase, winding, component, then the aux planes */
enum { AUX_PAP, AUX_INK, AUX_FIB, AUX_FIBH, AUX_FIBV, AUX_N };
#define NLPL (3 + AUX_N)   /* label stream planes: phase, winding, component, the aux planes */
typedef struct { isf_win *w; const inkray *src; int na, D, H, W, rc, soft; unsigned aug; double ms; } isf_job;   /* --ink-surf: one patch build (mil_take, a helper thread) */
typedef struct {
    int dev;
    unet *u;
    float *xb[2], *gl, *scratch; /* device batch inputs (double-buffered), loss gradient, loss scratch */
    uint8_t *tolc;               /* --tol: per-voxel cube offset of the tolerant maximum (nullptr when off) */
    const float *lg;             /* logits of the last run_batch */
    uint8_t *tb[2], *mb[2], *wb[2], *hwh[2];   /* hwh: --heads, the channel weights in device-row order (pinned) */
    float hl[8]; int hon[8];                    /* --heads: the last batch's loss per head and whether the head had a target */
    float *x; uint8_t *t, *m, *w; /* the buffers of the batch being computed */
    void *radb[2], *rad;         /* --gpu-input: the batch's radial records on the device (nn.h NN_RAD_REC), per buffer / current */
    void *radv[2];               /* g_lsplit: per buffer, the pinned host record of this half (batch_view) */
    int64_t *chh[2]; int *chih[2]; float *choh[2]; int chv[2];   /* --attn-mem: per buffer the batch's chain ids, indices, offsets (host copies) */
    uint8_t *vh[2], *vd; size_t vhn[2], vdn; int vv[2];   /* --view-P: per buffer the batch's view crops (host copies) and whether it has them; the device copy */
    float *axh[2]; int axv[2], axn[2], axs[2];   /* --attn-axis radial / --attn-pe scroll: per buffer the batch's scroll-axis records (host copies, sample.h
                                    SAMPLE_AXR) and whether it has them (restore / slab batches: none) */
    void *ev_up[2], *ev_done[2]; /* upload into buffer i finished; the compute that last used buffer i finished */
    void *ev_lab[2];             /* lab_early: buffer i's label planes built (the head slabs wait for it; the forward only for ev_up) */
    size_t hs_lg_bytes; int lsc_tried, tails;
    nn_aug_keep xk; void *xsl; int xsl_on, xsl_raw; void *xsl_at, *xchk;   /* (xchk: UFSM_LAT_XSLAB=check, the whole channel as uploaded) */   /* g_xslab: the window's kept scanned bytes, the slab's CT planes, on, the batch scratch the input went into */
    int lchunk;                  /* lab_early under --split z: the label warp in chunks through hs_lg (nn_lw_sink), no second plane allocated */
    uint8_t *lsc;                /* lab_early: the second label-warp scratch plane (the first: hs_lg, idle from the gradient pass to the next statistics pass) */
    batch *pending;              /* host batch whose upload into buffer (cur ^ 1) is in flight */
    batch *tail_due;             /* upsplit: the host batch whose tail (targets, mask, weights) goes up after the loss fetch */
    int upsplit;                 /* lean, three level-0 buffers: the next batch's head goes up in the stem's weight gradient (X2 free), its tail
                                    after the step's loss fetch (X3 is the stem's gradient until the step's end) */
    int hsplit;                  /* lean, head slabs: the next batch's derived-target planes (side / winding) go up once the backward's head step
                                    read them (ev_hs), the input and packed targets (inside gout[0]) after the step's loss fetch (upload_tail) */
    uint8_t *ldev[NLPL]; int ldbits[NLPL];   /* g_lstream: the planes the device has room for stay there, packed (ldbits 8 / 4 / 2: nn_lab_pack); no host plane, no slab uploads */
    uint8_t *lbh[NLPL], *lbs[NLPL];      /* g_lstream: the host label planes (phase, w4, component, then the aux planes: 3 batch.ink, 4-5 batch.aux) and their device slab buffers */
    uint8_t *lbs2[NLPL]; void *evl_up[2], *evl_free[2];   /* the second slab set and the events of the upload pipeline (head_slab_pass: slab j + 1 uploads on the aux stream while slab j computes); lbs2[0] nullptr: uploads in the compute stream */
    void *ev_hs;                 /* hsplit: the head slabs' backward pass of the current step finished (stream 0) */
    int lean;                    /* one batch buffer; logit gradient in the model's gradient buffer B */
    int gl_inside;               /* lean: the logit gradient lives in the model's gradient buffers (setup checked the batch overlap) */
    char *bat_lo, *bat_hi;       /* lean: the batch's bytes inside the model's buffers (a logit gradient placed later must avoid them) */
    int gl_inplace;              /* the logit gradient over the fp16 logits (g_gl_inplace) */
    float *topo_acc; double *topo_ds, topo_h[8], topo_loss; unsigned topo_off, topo_win;   /* --topo-lambda: slab logit gradient (2 planes x slab, fp32), sums (statistics pass 0..3, gradient pass 4..7: nn_topo_slab), loss, the window's lattice offset, windows so far */
    float *pg_acc; double pg_h[2], pg_loss;   /* --pgrad-lambda: slab logit gradient (2 planes x slab, fp32), sums w loss / w (hs_ds + 56: + 20..54 hold the normal loss stats), loss */
    float *latg; void *latgl;   /* --lat: the fp32 coarse logit gradient the head slabs accumulate, its 16-bit copy for the backward */
    void *lgc, *latgc; float *fpart;          /* g_lat_hs: a slab's cell logits (hs_z / 4 + 2 planes); the finished planes' 16-bit gradient for unet_head_bwd_z (latg / latgl: rolling, the same planes) */
    void *hs_lg; double *hs_ds; float hs_dice; int hs_z, hs_P, hs_train;   /* head slabs (g_head_slab): fp16 logits of one slab, loss sums, recto dice, planes per slab, window width, a training pass (the backward follows) */
    int64_t cornb[2][3]; int lvlb[2];   /* level-0 corner / level of the batch in each buffer (verso dump) */
    int srcb[2], last;           /* the batch's source in each buffer (-1 unknown); the buffer of the last training step's batch (diagnostics) */
    uint8_t *vsoft, *vanch;      /* --verso-ridge: the soft teacher output of the window; --verso-anchor ridge target */
    uint8_t *vmask, *vw; float *vscratch, vout[3]; double verso_loss;   /* verso loss: own mask (every owned voxel), weight byte, scratch, parts */
    float *teacher;              /* --verso frozen teacher: the starting weights, read by the verso target forward */
    int cur;
    int side;                    /* --split z: 0 = low z half, 1 = high z half of every window; -1 = whole windows */
    const sheet_batch *sheet;
    double sheet_loss, sheet_parts[5];
    float umb[2], um;            /* input voxel size of the batch in each buffer / the current one (scale_cond) */
    float umdb[2], umd;          /* --film 2: the voxel size of the level read (no zoom / affine), per buffer / current */
    float skthr[2];              /* --skip-empty: the buffer's CT threshold in the device CT channel's units (NAN: this window dense) */
    uint8_t *bandb[2], *band;    /* task band_affinity: band per voxel (double-buffered like t / m), current */
    uint8_t *sideb[2], *sdb, *sidet, *sidem, *sidew; float *sscratch, sout[5]; double side_loss;   /* --side: SIDE_* / PHASE_* labels, loss target / mask / weight */
    float *aff_fin, aff_out[48]; double aff_loss;
    uint8_t *pmb[2], *pm, *nt, *nm, *nw; float *iscratch, *nscratch, iout[3], nout[15]; double ink_loss, norm_loss, norm_raw; double *puacc; float *pucoef; void *pulg; size_t pulg_n; double pu_loss, pu_clamp, pu_act;   /* --ink-loss brier-nnpu: the window's sums, coefficients, a logit copy, the fetched loss / clamp / active flag */
    double *dvacc, dv_h[4], dv_loss; void *dvaf;   /* --density-nll: the window's sums (nn_dvar_stats), their host copy, the weighted loss; the mean factors of a slab (--density-nll-mean) */
    float *cnt_acc, *cnt_seg, *cnt_out, cnt_h[21]; unsigned *cnt_nv; uint64_t cnt_step; double count_loss;   /* --count-lambda */   /* task unwrap: papyrus mask (ink loss), normal / density targets, mask, weights; scratch and parts of the ink and normal losses */
    uint8_t *w4b[2], *wcb[2], *w4, *wc; double *w4ds; float *w4fin, w4h[8]; double w4_loss;   /* --task unwrap2: winding mod 4 and its component per voxel (double-buffered), loss sums, scratch, host parts */
    double *fibacc; void *fiblist; unsigned *fibnl; size_t fibcap; double fib_h[2];   /* --fib-normal-lambda: valid voxels / sum t^T N t (device), the slab list, the fetched sums */
    uint8_t *auxb[AUX_N][2], *aux[AUX_N], *inkt, *inkm, *inkw;   /* the aux planes (double-buffered; plane j = role g_aux_role[j]); --ink-head: its slab target / mask, weight byte (loss parts: iscratch / iout / ink_loss) */
    inkray *milr[2], *milh[2]; int miln[2]; float *milacc; double *milloss, mil_loss, mil_raw; float mil_gs, mil_den; int mil_k, mil_n, hgs_on, mil_hs; float *hgsd;   /* --ink-mil: the window's rays per buffer, the samples' accumulator, the loss (device); logged / raw */
    uint8_t *tc; int tc_tried, tc_ok;   /* tc_ok: the cache holds this step's window (set by a training statistics pass, cleared by the gradient pass and by any other statistics pass) */   /* head_slab_pass: the window's derived targets / masks kept from the statistics pass for the gradient pass */
    uint8_t *rvt, *rvm; float *rvscratch, rvout[5]; double rv_loss; float rv_own;   /* rv_own: this GPU's window's rv bce (--mix-every) */
    float *milacc2;              /* g_lsplit --ink-mil: the other half's accumulator */
    uint8_t *fht, *fhm, *fdt, *fdm, *fhw; float *fhs[2], *fds, fhout[2][5], fdout[21]; double fib_loss, fib_raw[2];   /* --fib-head: the slab's H / V targets and masks, direction targets / mask, weight byte; loss scratch; fetched parts; loss at lambda, raw mask / direction bce */
    double *gcS; int gc_on, fs_drop; uint64_t lat_js; unsigned sr_ctr;   /* lat_js: --lat-step-jitter's generator; sr_ctr: the SR counter between the forward and backward phases */   /* fs_drop: this training step runs without the fine stem (--fstem-drop) */   /* --grad-cos: the step's logit-gradient Gram (device, K x K upper triangle), whether this step collects it */   /* --rv: the slab's recto / verso targets and mask; --rv 2 (own channels): its loss scratch and parts */
    uint8_t *wdb[2], *wd, *ct4, *cm4, *cw4; float *cscratch, cout4[9]; double cond_loss;   /* --cond: the gauge-shifted winding per voxel, its 4 targets, mask, weights; scratch and parts */
    unsigned long long *cacc, cacc_h[2];   /* --cond: known / right-turn voxel counts of the 14-turn head (device, last batch on the host) */
    uint8_t *papb[2], *pap, *pt1, *pmk1, *pw1; float *pscr, pout3[3]; double pap_loss;   /* --pap-head: labels (double-buffered), target, mask, weight; scratch, parts */
    void *x2, *glh, *lrt; float *lgf;  /* --half-res: the network's input and logit gradient, the intermediate grid (div 4), the full-resolution fp32 logits */
    uint8_t *ds_t[UNET_MAXLEV], *ds_m[UNET_MAXLEV]; float *ds_gl[UNET_MAXLEV], *ds_scr[UNET_MAXLEV], ds_out[UNET_MAXLEV][2 * 8 + 2]; double ds_loss; int ds_fresh;   /* --deep-sup (fresh: the last batch computed them) */
    int8_t *cndb[2], *cndt;   /* --cond-fields: the conditioning planes (double-buffered unless lean; unet_set_cond_input) */
    int8_t *embb[2], *embt; float *embg; double *embds, embh[2], emb_loss, emb_cells; int emb_fresh;
    int32_t *wpth[2]; int wptn[2]; int *hni, *hnc, *hnx;   /* --distill-nce / -far: the batch's GT winding points per buffer (z, y, x, code), host staging of the picked anchors */
    dn_pot pot; int *fari, *hfa, *hfx, *hfi, *hfc, *hpi, *hpj; float *far_e, *far_nrm, *far_ge, *hfe, *hfge; double far_loss, far_acc[4 + 2 * POT_NB]; uint64_t far_rs;   /* --distill-far: the pair head, its anchors (device / host), pairs, embeddings and gradient */
    int *ncei, *ncec, *ncex, *ncecnt; float *nce_e, *nce_ge, *nce_nrm, *nce_scr, *nce_out; double nce_loss, nce_anch; uint64_t nce_step;   /* --distill-nce: the anchors' cells / codes / voxels, unit embeddings, gradient, norms, SupCon scratch / out (loss, pos cos, neg cos, anchors) */
    uint8_t *sslht; unsigned long long *sslhc, sslhch[32]; double *sslhs, sslhsh[2 * SSLH_MAX], sslh_loss[SSLH_MAX], ssl_heads_loss; size_t sslh_n[SSLH_MAX]; int sslh_on;   /* --ssl-heads: the teacher's
                                         per-cell targets [slot][cell] (255 none), targeted cells per slot, the student's BCE sums per head; per head its loss and targeted entries */
    int8_t *sslt; float *sslg, *ssle, *sslnrm, *sslge, *sslvo, sslvh[2]; double *sslds, *sslmu, sslh[2], ssl_loss, ssl_cells; int *sslidx, ssl_win, ssl_fresh; uint64_t ssl_rs, ssl_seed;
    void *xtb[2], *radtb[2], *radth[2]; float *mapb[2], *maph[2]; scan_ct_rec *ssl2rec[2]; int ssl2b[2]; uint64_t ssl2_rs; double ssl2_cells;
    float *pW, *pWt, *pWm, *pWv, *pgW, *pcen, *ptm, *pout, *pscr, *pe, *pnrm, *pt, *pgs, proto_h[4]; int *pidx, *pidx2, *pnd, pn; long pstep;   /* --ssl-proto: prototypes (student, teacher, Adam m / v, grad), centre, outputs */
      /* --ssl-views 2: per slot the teacher view, its record, the student -> teacher cell map */
      /* --ssl: the teacher's int8 targets, the side head's fp32 gradient, the variance hinge's points (unit rows, norms, row gradient, out[0] loss / out[1] std), loss sums, channel means; whether this window is an unlabelled one, whether its terms ran; the mask generator */   /* --distill: feature targets (double-buffered), head gradient, loss sums (sum 1 - cos, cells) */
    uint8_t *rlow; void *rscr; size_t rscr_b; double *rst, rst_h[RP_NST]; float *rrd; restore_recipe rcp;   /* task restore: degraded input (uint8), degradation scratch,
                                                                                      loss sums (device / last fetched), the recipe of the next forward */
    /* --lat-direct-p: per buffer and window the direct window's packed streams (device), their refs (host), codec, z-score; the slab's cells;
       the codecs' device copies (per state: its device) */
    struct { int on; void *dev; size_t cap, n; lv_chunk_ref *refs; int nref, rcap; const void *lz; float mean, isd; } latd[2][8];
    void *latc; size_t latc_cap; uint64_t latd_n; lv_chunk_ref *latr; int latr_cap; struct { const void *lc; nn_lv *L; } lvk[16]; int nlvk;
    /* (2026-11-14 trainfix) the head slabs' targets' entropy (HE_* below: bce - H = the KL the net can still remove), the phase pair's
       angle error, the KL of each head for the log (-1: no labels), UFSM_HSG_ZERO's fp16 gradient counters */
    double *hs_ent, ent_h[32]; float kl_side, kl_rv, kl_norm, kl_w4, kl_ink, kl_fib[2], ang_side; unsigned long long *hsz; long hsz_pass;
    /* --ink-surf: the surface head (device), each buffer's patch (host: built from its rays at mil_take), this window's loss / unmasked fraction /
       patch AUC for the log (isf_got: the window had labelled patch pixels), the MIL's own ray subset per buffer */
    isf_dev isf; isf_win isfw[2]; isf_job isfj[2]; pthread_t isf_th[2]; int isf_thon[2]; int isf_on, isf_got, isf_tr, isf_cur; double isf_l, isf_frac, isf_auc; inkray *isf_mr[2]; size_t isf_mrc[2]; long isf_nwin; double isf_bms, isf_stp; int isf_teach;
} gpu_state;
/* hs_ent layout (doubles): the phase / side pair, rv pair, normal 7, ink, fibre H, V, fibre direction 7, the phase pair's angle error (sum, count) */
enum { HE_SIDE = 0, HE_RV = 2, HE_NORM = 4, HE_INK = 11, HE_FIBH = 12, HE_FIBV = 13, HE_FDIR = 14, HE_ANG = 21, HE_N = 23 };
static gpu_state *g_G0;   /* the trainer's per-GPU states (an index for per-GPU streams of host randomness) */
#define GIDX(d) ((d) >= g_G0 && (d) < g_G0 + 8 ? (int)((d) - g_G0) : 7)
/* task band_affinity: output channel 0 = recto (dense loss on target channel 0), channels 1..K = affinities for g_aff_off */
static const char *g_lat_fit; static int g_lat_fit_n = 24, g_lat_fit_k;   /* --lat-fit FILE [--lat-fit-n N]: fit the cell transform (latfit.h) on N training windows, write it, exit */
static int g_lat_guide;   /* --lat-guide 1: the guided head (5 coefficient planes for the 2 side-slot channels; nn_lat_guide) */
#define LBASE (g_cout <= 16 ? 16 : (g_cout + 15) / 16 * 16)   /* --lat-guide 3: the interpolated base outputs (the task's, rounded up to 16; 16 up to 16 outputs: the old 144-output head) */
static int g_lat_nsub; static int8_t g_lat_sub[16];   /* mgpu: config. --lat-sub (2026-11-19): the outputs with sub-cell rows, in row order (0: the phase pair only) */
#define LSUBN (g_lat_nsub ? g_lat_nsub : 2)
#define LNC (g_lat_guide == 64 ? LBASE + 64 * LSUBN : g_lat_guide == 8 ? 32 : g_cout + g_lat_guide)
#define LUPC (g_lat_guide == 64 ? g_cout : LNC)
static int g_lat_padup;   /* UFSM_LAT_PAD_UP=1: the head slabs upsample / adjoin the --fib-head pad outputs too (their gradient is zero: no effect but time) */
/* the outputs the head slabs upsample and adjoin: LUPC without the trailing pad outputs [g_pad_ch, g_cout) (no loss, no reader, zero gradient: 9 of 32 for
   scratch2's heads, ~28 % of lat_up4_k / lat_adj_xy_k / lat_adj_z_k, ~1.9 % of the P 768 step; fuse-20261114) */
#define LUPN (g_lat && g_pad_ch >= 0 && LUPC == g_cout && !g_lat_padup ? g_pad_ch : LUPC)
#define LGFC (g_lat_guide == 64 ? LBASE : LNC)   /* the outputs whose gradient is summed in fp32 (the sub-cell outputs' goes straight into the 16-bit copy: -4 B per output and cell) */   /* the interpolated outputs (the sub-cell head's 128 others are read per voxel) */
#define LGUIDE(dir) do { if (g_lat_guide == 8) nn_lat_guide4(xv, D, H, W, z0, nz, d->hs_lg, 24, g_side_ch, 2, dir); else nn_lat_guide(xv, D, H, W, z0, nz, d->hs_lg, g_cout, g_side_ch, dir); } while (0)   /* the latent-grid network's outputs */
static float g_lat_dp;   /* --lat-direct-p (sample.h lat_direct_p): direct windows' trunk input from their stored latvol cells (lat_hook) */
static float g_lat_jit;   /* --lat-step-jitter J: each training window quantised with step x 2^(J u), u uniform in [-1, 1] (a latent store's step in window-normalised units varies with the window's sd) */
static int g_lat_c, g_lat_have; static float g_lat_step, g_lat_bas[29 * 64], g_lat_gain[29];   /* --lat-basis FILE [--lat-c 29 --lat-step 0.25]: the learned cell channels (latfit.h) */
static int g_lcheck;    /* UFSM_LAT_STREAM=check: the device planes as well, every slab compared byte for byte */
static int g_lat_fuse;  /* the streamed head's gradient pass fused per loss group (nn_lat_fuse_grad: upsample + guide + BCE gradient + transposed upsample per
                           coarse cell, no fp16 slab for those channels): the normal / density group always, the side pair of the guided head (lat_guide 5);
                           the winding mod 4 channels and the other heads' side channels keep the slab chain. UFSM_LAT_FUSE=0 off */
static int g_xslab;   /* mgpu: config. UFSM_LAT_XSLAB=1 (--lat streamed head, --gpu-aug, one GPU): the full-resolution CT channel lives in the level-0 gradient
                         buffer from its upload to the forward's input conversion only; the head slabs write their planes again from the kept scanned bytes
                         (nn_aug_rewrite, the same bytes): 1 B per voxel (the kept bytes) instead of a 2-byte channel buffer of its own */
static int g_lat_hs;    /* --lat: the head streamed with the slabs (no whole cell logits, no whole coarse gradient): head_slab_pass runs the network's head on the
                           cell planes a slab reads (unet_head_fwd_z, both passes) and, in the backward's head callback, hands each slab's finished
                           planes of the coarse gradient to unet_head_bwd_z from a rolling buffer. Every head; UFSM_LAT_HEAD_STREAM=0 off */
static size_t g_plan_spare;   /* the memory plan's free device bytes beyond the picked mode's need (the label planes kept on the device: d->ldev) */
static int g_lstream;   /* --lat: the label planes (phase, winding mod 4 + component, papyrus) live in pinned host memory and reach the device one head slab at a time (lab_stream; UFSM_LAT_STREAM=0 off) */
static int g_lat;   /* --lat 4: the network on the 4^3 cells of the window (unet_cfg.half_res 3, pool4), the losses in full-resolution head slabs (nn_lat_*) */
static int g_half, g_hdiv = 1;   /* --half-res: 1 pool, 2 pack, 3 pool4, 4 pack4 (unet_cfg.half_res), g_hdiv its factor; the losses see g_cout
                                    full-resolution channels */
static int g_pkf;   /* --half-res pack, the direct path: the losses read the network's packed logits (nn_loss_pack) and write its packed
                       gradient (in place), the input built from the CT channel on the device (--gpu-input, nn_input_rad_pack) or by
                       nn_lowres_input; no full-resolution logits / gradient; the lean memory modes. UFSM_PACK_DIRECT=0: the old path */
#define TCMAX 8   /* surface-task target / output channels at most (--heads) */
static int g_heads, g_tc = NCH;   /* --heads H (>= 2): recto heads in output channels 0 and 2..H, sheet in 1; g_tc: target channels on the device */
static const sources *g_S;        /* --heads: each sample's source names its head */
static float g_fibdir; static int g_fd_r = 4;   /* --fib-dir L: fibre tube direction head (7 channels after the two masks; nn_fib_dir_targets) */
static int g_aff, g_cout = NCH; static aff_offsets_t g_aff_off; static float g_aff_lambda = 1.f;
/* --verso 1: output channel 1 is the verso face. Its target is the model's own recto channel (eval forward, no gradient) with
   the radial input reversed and the CT unchanged: a recto model marks the other face of the sheet when the direction flips
   (the usrm2 radial-sign trick). Band affinities then start at channel 2. g_verso_on: from --verso-start on. */
/* --side 1 (task band_affinity): one more output channel, the last, classifies every papyrus voxel near labelled rectos as on the
   recto side (outward of the nearest recto) or the verso side of it (src/band.h SIDE_*): BCE over its own mask, times g_side_lambda.
   --side 2: two channels, the winding phase between labelled consecutive rectos (src/band.h PHASE_*) as soft targets
   0.5 + 0.5 cos(2 pi phase) and 0.5 + 0.5 sin(2 pi phase) (BCE: minimised at the target, so an unsure net shrinks towards 0.5). */
static int g_side, g_side_ch, g_side_nc; static float g_side_lambda = 1.f;
/* --task unwrap (B == 1): channel 0 recto (target 0, the label mask), 1 ink (target slot 1 = the source's "ink" prob teacher, BCE over
   all papyrus with dice g_ink_dice, times g_ink_lambda), 2-3 the winding phase (the --side 2 path), 4-9 the sign-free normal n n^T and
   10 the sheet density, both from the phase gradient over +-g_norm_s voxels (nn_unwrap_targets; BCE, times g_norm_lambda) */
static int g_xc = 4;   /* input channels per sample: CT + radial (3), + the aux volume with --aux-input, + 3 with --cond */
/* --cond 1 (task unwrap): conditioned inference (predict --cond-sweep). Inputs 4-6 hold an earlier prediction of the winding mod 14
   turns where one exists: cos and sin of 2 pi q' / 14 and a validity mask, q' = q + k with a random integer gauge k per sample;
   outputs g_cond_ch.. +3 are cos / sin of 2 pi q' / 14 and 2 pi q' / 2 (soft BCE like the phase), so the net carries the gauge it
   is handed across the window. The sampler draws the condition from the sources' "winding" raster (src/sample.c cond patterns) */
static int g_cond, g_cond_ch, g_cond_outside; static float g_cond_lambda = 1.f;
/* --pap-head 1 (task unwrap): one more output channel, papyrus vs void (src/papyrus.h gap labels of the clean CT, no cutoff input; the
   sampler's batch.pap), BCE over voxels inside the scroll (CT > 0) that are not ignored, times g_pap_lambda */
static int g_pap_head, g_pap_ch; static float g_pap_lambda = 1.f; static papyrus_cfg g_paph;
/* --task unwrap2 (B == 1): the spiral fit's heads only: 0-1 the winding phase, 2-7 the normal n n^T, 8 the density (as task unwrap's
   2-10), 9-10 the relative winding mod 4 (cos / sin of 2 pi W / 4, W = the stored phase unwrapped over the window: sample.c band_wind4)
   with the gauge-free loss nn_wind4_* (per component the best of the four integer gauges), times g_w4_lambda. No recto or ink head */
static int g_unwrap2, g_w4_ch = -1; static float g_w4_lambda = 1.f;
/* --ink-head 1 (task unwrap2): one more output channel, the last (g_ink2_ch = 11), the ink logit: soft BCE against the sources' "ink" target
   (prob254, its own sampler plane batch.ink; 255 unknown = masked), times --ink-lambda x the source's "ink_weight". Head slabs only */
static int g_ink2, g_ink2_ch = -1;
/* --single ink (task unwrap2 --ink-head 1, 2026-11-20): a single-target net. The network's head is the ink row alone (unet cout 1); the
   trainer keeps the unwrap2 channel layout as its logical frame (the head slab buffers, g_cout), the head writes and reads only the ink
   channel's planes there, the phase / normal / winding losses, their targets and label planes are skipped (no device side / winding planes:
   -8 B per voxel at lean). A <= 4-output head lets the three level-0 buffers apply under head slabs (unet.l3h) */
static int g_single, g_scout = 1;   /* mgpu: config. g_single 1 --single ink, 2 --single fib; g_scout: the network's outputs then (1 / 9) */
/* --rv 1 (task unwrap2): channels 0-1 (the phase slot) are recto-side papyrus and verso-side papyrus instead of the phase's cos / sin:
   BCE against the stored phase's halves (recto: phase < 1/2 turn, from a recto face k to midway to k + 1; verso: the outer half) on
   papyrus (the sampler's papyrus plane = clean CT >= the source's "iso", else --rv-iso), 0 / 0 on void; papyrus of unknown phase masked.
   The papyrus plane rides the ink plane's buffers (no --ink-head then). The phase still drives the normal / density / winding heads */
static int g_rv; static float g_rv_vw = 1.f;   /* --rv-verso-w: verso-side papyrus loss weight multiplier */
/* --rv 2: the recto / verso pair on two output channels of its own (g_rv_ch, after the ink channel), the phase head trained in slots 0-1 as
   without --rv; its BCE times --rv-lambda (and the source's "heads" "rv" weight). --rv 1 keeps the old layout (checkpoint compatibility) */
static int g_rv_ch = -1; static float g_rv_lambda = 1.f;
static float g_fibn_lambda; static int g_fibn, g_fibn_r = 2, g_fibn_thr = 128, g_fibn_unsup;   /* --fib-normal-lambda: the normal head orthogonal to fibres (the fibre tube plane rides the ink plane) */
/* the head registry's aux planes (2026-11-11): label planes after the phase / winding / component planes (0-2), one per enabled head that
   reads a plane of its own: the papyrus of --rv, the ink of --ink-head, the fibre tubes of --fib-normal-lambda, in that order. Plane 0 is
   the sampler's batch.ink (and the stream's plane 3), planes 1-4 its batch.aux[0..3] (stream planes 4-7). One head on: the single ink
   plane of before, with every buffer, upload and planner term unchanged. The unwrap2 fibre head (--fib-head) adds the H and V tube masks
   (targets "fibre_h" / "fibre_v"), streamed with g_fd_r halo planes each side (the direction targets' second moments) */
static float g_fibh_lambda; static int g_fibh, g_fib_ch = -1, g_pad_ch = -1;   /* g_pad_ch: more than 16 outputs are padded to a multiple of 16 (the 1^3 MX head kernels' passes of 16), outputs [g_pad_ch, g_cout) unsupervised */   /* --fib-head L: the unwrap2 fibre head, channels g_fib_ch: H, V masks, then the direction t t^T (6) and family (V) */
/* --lat-sub: the sub-cell rows of the outputs after the phase pair (list entries 2 ..), one nn_lat_shuffle(_adj)(_c) per run of consecutive
   channels; the phase pair keeps its own call (the old layout's bytes). dir 0 adds the terms to the slab planes hs [C][ns], dir 1 writes the
   planes' gradient into the 16-bit coarse gradient gc. lg / gc hold cell planes [q0, q0 + qd) (qd 0: the whole grid, the non-_c kernels). */
static void lat_sub_extra(int dir, const void *lg, int lh16, int d, int h, int w, int z0, int nz, void *hs, size_t ns, void *gc, int q0, int qd) {
    for (int k = 2; k < g_lat_nsub;) {
        int n = 1; while (k + n < g_lat_nsub && g_lat_sub[k + n] == g_lat_sub[k] + n) n++;
        void *y = (char *)hs + (size_t)g_lat_sub[k] * ns * 2; const int base = LBASE + 64 * k;
        if (!dir) { if (qd) nn_lat_shuffle_c(lg, lh16, d, h, w, base, n, z0, nz, y, q0, qd); else nn_lat_shuffle(lg, lh16, d, h, w, base, n, z0, nz, y); }
        else { if (qd) nn_lat_shuffle_adj_c(y, d, h, w, base, n, z0, nz, gc, q0, qd); else nn_lat_shuffle_adj(y, d, h, w, base, n, z0, nz, gc); }
        k += n;
    }
}
static int g_naux, g_aux_of[AUX_N] = {-1, -1, -1, -1, -1}, g_aux_role[AUX_N];
#define IPLANE (g_naux > 0)
#define AUXH(b, j) ((j) ? (b)->aux[(j) - 1] : (b)->ink)   /* the host plane j of a batch */
static void aux_setup(void) {
    g_naux = 0; for (int r = 0; r < AUX_N; r++) g_aux_of[r] = -1;
    const int on[AUX_N] = {g_rv != 0, g_ink2 != 0, g_fibn != 0, g_fibh != 0, g_fibh != 0};
    for (int r = 0; r < AUX_N; r++) if (on[r]) { g_aux_of[r] = g_naux; g_aux_role[g_naux++] = r; }
}
/* A7 --uw 1 (Kendall et al. 2018): a learned log variance s_h per head (phase, normal + density, winding mod 4, rv, ink; the fibre term is
   not a likelihood and keeps its lambda): the head's gradient weight exp(-s_h), the objective sum_h exp(-s_h) lambda_h L_h + s_h, s_h by Adam
   on the host from each step's logged head losses (--uw-lr, 1e-3), clamped to [-4, 4] (weights 0.018 .. 55), carried in the checkpoint
   header ("uw"). g_hmul: the weights in effect (1 without --uw: the same floats) */
static int g_uw, g_uw_t; static float g_uw_lr = 1e-3f, g_hmul[SH_N] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f}; static double g_uw_s[SH_N], g_uw_m[SH_N], g_uw_v[SH_N];
static const int g_uw_head[SH_N] = {1, 1, 0, 1, 1, 1, 0};   /* the heads with an s_h (density shares the normal's) */
static void uw_apply(void) { for (int h = 0; h < SH_N; h++) g_hmul[h] = g_uw && g_uw_head[h] ? (float)exp(-g_uw_s[h]) : 1.f; if (g_uw) g_hmul[SH_DENSITY] = g_hmul[SH_NORMAL]; }
static void uw_step(const double L[SH_N]) {   /* one Adam step on the s_h with this step's unscaled head losses (uw_mean; <= 0 or non-finite: no target, no step) */
    g_uw_t++;
    for (int h = 0; h < SH_N; h++) {
        if (!g_uw_head[h] || !(L[h] > 0) || !isfinite(L[h])) continue;
        const double gr = 1.0 - exp(-g_uw_s[h]) * L[h];
        g_uw_m[h] = 0.9 * g_uw_m[h] + 0.1 * gr; g_uw_v[h] = 0.999 * g_uw_v[h] + 0.001 * gr * gr;
        const double mh = g_uw_m[h] / (1 - pow(0.9, g_uw_t)), vh = g_uw_v[h] / (1 - pow(0.999, g_uw_t));
        g_uw_s[h] -= g_uw_lr * mh / (sqrt(vh) + 1e-8); g_uw_s[h] = g_uw_s[h] < -4 ? -4 : g_uw_s[h] > 4 ? 4 : g_uw_s[h];
    }
    uw_apply();
}
static void uw_extra(char *dst, size_t n, const char *base) {   /* the checkpoint header's extra with the s_h */
    snprintf(dst, n, "%s", base); if (!g_uw) return;
    size_t k = strlen(dst); if (!k || dst[k - 1] != '}') return; dst[--k] = 0;
    k += (size_t)snprintf(dst + k, n - k, ",\"uw\":{\"t\":%d,\"s\":[", g_uw_t);
    for (int h = 0; h < SH_N && k < n; h++) k += (size_t)snprintf(dst + k, n - k, "%s%.9g", h ? "," : "", g_uw_s[h]);
    if (k < n) snprintf(dst + k, n - k, "]}}");
}
/* A7 --grad-cos N: every N steps the cosines between the heads' gradients at the head input (the trunk's shared output features): with the
   head W (cout x C, 1^3), the dot of tasks a and b summed over the cells is sum_{i in a, j in b} (W W^T)_ij S_ij, S the Gram of the logit
   gradient planes over the cells (nn_gram16 per head slab, inside the one backward of the step) */
static int g_gc;
/* A6 --fstem C (latent grid, --lat-guide 3): the fine voxel stem (nn_fstem_fwd) on the CT channel at stride 2 (19.2 um features at 9.6 um voxels,
   the 38.4 um cells' missing resolution, DESIGN latbeat), its projection added to every head output the slabs hold as voxel logits (all but
   the fused normal / density group); --fstem-drop P: a training window without it (level dropout: the net keeps working without the fine
   level, as for scans with no finer data; validation and predict always use it) */
static int g_fstem, g_fs_n, g_fs_ch[32]; static float g_fs_drop = 0.25f;
static int g_lat_dec;   /* mgpu: config. --lat-dec H: the learned sub-cell decoder (unet_cfg.lat_dec; the streamed head; latgc holds H more rows: its pre rows' gradient) */
static sampler *g_vs_sp;   /* --vox-cap: the training sampler, for sampler_vox_scale */   /* mgpu: config */
static int src_surf_only(int si) { return si >= 0 && g_S && si < g_S->n && g_S->src[si].surf_only; }
static float src_surf_w(int si) { return si >= 0 && g_S && si < g_S->n ? (float)g_S->src[si].surf_weight : 1.f; }
static float src_head_w(int si, int h) { return (si >= 0 && g_S && si < g_S->n ? g_S->src[si].head_w[h] : 1.f) * g_hmul[h] * (g_vs_sp && h != SH_INK && h != SH_FIBRE ? sampler_vox_scale(g_vs_sp, si) : 1.f); }   /* the source's "heads" multiplier x --uw */
/* --init-from: does an unwrap2 donor keep its rv pair / ink row somewhere other than this net's channels (u1 rv 11-12 -> U2 ink 11, rv
   12-13)? Then the head is mapped by name; same places (a donor that only lacks appended heads, e.g. the fibre head) keep the positional
   branches */
static int unwrap2_heads_moved(const char *init_from) {
    char *hd = checkpoint_header_line(init_from); if (!hd) return 0;
    const char *r2 = strstr(hd, "\"rv\":{\"version\":2,\"recto\":"), *uw = strstr(hd, "\"unwrap\":{\"version\":2"), *ik = uw ? strstr(uw, "\"ink\":") : nullptr;
    const int drv = r2 ? atoi(r2 + strlen("\"rv\":{\"version\":2,\"recto\":")) : -1, dink = ik ? atoi(ik + strlen("\"ink\":")) : -1; free(hd);
    return (g_rv == 2 && drv >= 0 && drv != g_rv_ch) || (g_ink2 && dink >= 0 && dink != g_ink2_ch) || (g_ink2 && dink < 0 && drv == g_ink2_ch);
}
static double g_reject_warn = 100;
static double g_outward_warn = 0.9;   /* --outward-warn S: warn when a source's aligned phase-gradient samples rise outward less often than S (0 off) */   /* mgpu: config */
static int g_ink_dev = -1;   /* mgpu: config (the on-the-fly ink chunks' device, -1 none / the CPU: the planner keeps their budget free on a training card) */
static size_t g_mil_reserve;   /* mgpu: config (set by the planner before the GPU threads; the planner's MIL share, checked against ink_mil_peak_bytes at each log line) */
/* --ink-surf L (DESIGN 2026-11-20 "inksurf"): the surface-aligned ink head beside the voxel ink losses: the trunk's level-0 features resampled onto each
   window's mesh patch (the MIL rays, every --isf-step-th label px, --isf-P px square, 2 --isf-k + 1 layers along the normal one voxel apart), a 2-D
   U-Net, BCE on the rays' labels x L; its AdamW at --isf-lr x the schedule; RUN/<ckpt>.isf beside every checkpoint. --isf-aug 1: each window's patch in
   one of the 8 orientations and the normal reversed half the time (unrolled wraps have any orientation / sign: predict --surf) */
static uint64_t g_seed;   /* --seed (mgpu: config) */
static int g_isf, g_isf_P = 256, g_isf_step = 4, g_isf_k = 4, g_isf_aug = 1, g_isf_depth = 4; static const char *g_isf_init; static float g_isf_pvox = 0.f; static float g_isf_lambda, g_isf_lr = 1e-3f, g_isf_wd = 0.f;
static int g_mil, g_mil_mode = 1, g_mil_stride = 2, g_mil_max = 65536; static float g_mil_r_um = 0.f, g_mil_R = 10.f, g_mil_step = 1.f, g_mil_tau = 0.f, g_mil_lambda = 1.f;   /* mgpu: config. --ink-mil L
   (--ink-head): the normal-pooled MIL ink loss on each window's rays (inkmil.h): per supervised label pixel (mode 1: only those without an open face, the
   voxel target's unknowns), BCE of the pooled ink logit along the normal over +-R window voxels at step (tau 0: max; > 0: tau log mean exp), the mean
   over the window's rays x L x the source's ink weight; at most --ink-mil-max rays a window (the device buffers; the backward's sort ~300 B per sample) */
static int g_ink_air;   /* --ink-air S (--ink-head, needs the --rv papyrus plane): unlabelled air voxels on the S-voxel window lattice -> ink 0 targets (nn_ink_air) */
static int g_inkpu; static float g_inkpu_bce; static nn_inkpu_cfg g_pucfg;   /* mgpu: config. --ink-loss brier-nnpu (nn_inkpu.cu, DESIGN 2026-11-28): the PU loss on the ink head's voxels + --ink-pu-bce W x the BCE */
static int g_inkneg_R, g_inkneg_from, g_inkneg_on; static float g_inkneg_thr;   /* mgpu: config (g_inkneg_on: set by the main loop before each step's GPU threads, as g_ptrunc_on). --ink-neg-guard R / --ink-neg-gate T [--ink-neg-from STEP]: unlabelled-is-unknown for the ink negatives (nn_ink_neg), training passes from STEP */
static float g_ink_smooth;   /* --ink-smooth EPS (--ink-head): label smoothing of the ink BCE target, t (1 - eps) + eps / 2 (villa: 0.1) */
static int g_unwrap, g_norm_ch, g_norm_s = 4; static float g_ink_lambda = 1.f, g_ink_dice = 0.f, g_norm_lambda = 1.f, g_dens_lambda = 1.f, g_dens_scale = 32.f;   /* --density-lambda: the density channel's BCE weight (default --normal-lambda) */
static float g_contact_w, g_contact_um = 70.f;   /* mgpu: config. --contact-weight W [--contact-um U] (rvsub 2026-11-19): rv and fibre H / V masks x W where labelled sheets touch (spacing <= U) */
static int g_dens_code; static float g_packed_w, g_packed_um = 120.f, g_dens_um, g_sheet_lo, g_sheet_hi;   /* --density-um U: x = density_scale rho (U / window um) (physical); --sheet-mask LO,HI */   /* --density-code, --packed-weight, --packed-um (task unwrap) */   /* mgpu: config */
/* --density-nll L (task unwrap2, head slabs, 2026-11-27 densvar; src/nn_dvar.cu): one more output channel g_dv_ch, the density's learned
   log-variance s, trained with the beta-NLL (--density-nll-beta, 0.5) of the density residual times L; --density-nll-mean 1: the density
   BCE's gradient also attenuated by e^(-(1 - beta) s) (renormalised per window). predict --fit-dv 1 pools s into the fit fields' "dv"
   plane, count-field --dv-w K weighs the density evidence by it. --density-min-gap-um G: no density supervision (BCE, NLL) on voxels whose
   labelled sheet spacing is under G um (upstream density_min_gap_wv 4 voxels at 9.6 um = 38.4 um), the alternative to --packed-weight */
static int g_dvn, g_dv_ch = -1, g_dv_mean; static float g_dv_lambda, g_dv_beta = 0.5f, g_dgap_um;   /* mgpu: config */
static double g_dv_log[3];   /* the log interval's sums over GPU 0's training steps: NLL, mean s, steps (main thread) */
static inline float dens_scale_win(float um) { return g_dens_um > 0 && um > 0 ? g_dens_scale * g_dens_um / um : g_dens_scale; }   /* the window's density scale: physical with --density-um */
/* --density-min-gap-um: the window's density target code at the gap G (spacing G um = rho um / G turns per voxel); codes >= it are dropped.
   0: off. Code 1 x / (1 + x), code 0 min(1, x) (a gap the code saturates at is refused at start-up) */
static int dgap_thr(float um) {
    if (!(g_dgap_um > 0) || !(um > 0)) return 0;
    const double x = (double)dens_scale_win(um) * um / g_dgap_um, c = g_dens_code ? 255.0 * x / (1.0 + x) : 255.0 * (x < 1 ? x : 1);
    const int t = (int)floor(c) + 1; return t > 255 ? 255 : t;
}
static float g_ptrunc_tau, g_ptrunc_kappa = 0.5f; static int g_ptrunc_from = 5000, g_ptrunc_on;   /* --phase-trunc TAU [--phase-trunc-conf K] [--phase-trunc-from STEP]: the robust phase loss (nn_phase_trunc), on from STEP */
static int g_gl_inplace;   /* the logit gradient over the fp16 logits (set before the memory planner) */
static int g_head_slab;    /* unwrap: head, losses and head backward per z-slab (no whole-window logits or derived targets; set before the planner) */
static int pm_used(void);   /* the papyrus-mask plane (pm) is read: unwrap, not unwrap2 (no ink plane) unless --pap-head */
static int g_tm_unused;    /* unwrap2 head slabs: the packed recto target / mask (tm -> t, m) is never read: not uploaded, not unpacked, no 3 B per voxel (UFSM_TM_KEEP=1 keeps them) */
static int g_hs_z;         /* its planes per slab */
static int g_ds; static float g_ds_w = 0.5f, g_ds_frac = 1.f; static int g_ds_anneal = 1;   /* --deep-sup K: decoder levels 1..K, weight w^j x frac */
static const int8_t *emb_host(batch *b);
static int g_cnd, g_cnd_g[3]; static float g_cnd_drop = 0.5f; static size_t g_cnd_n;   /* mgpu: config.  --cond-fields 1 [--cond-drop 0.5]: unet_cfg.cond_ch = COND_K planes (sample_cond.h) of g_cnd_n bytes a batch */   /* (below: an echo's / replay's distill targets cleared) */
static int g_wpt_cap;   /* sample_cfg.wpt_n: the GT winding points per window (--distill-nce / --distill-far) */
static float g_centre; static int g_dmask_bv1, g_steps_total;   /* --centre-margin F: the losses only >= F P from every window face; --distill-block A,B: the blanked block grows A -> B (x4 log-linear) over the run */
static float g_nce_w, g_nce_tau = 0.1f, g_nce_hw = 3.f, g_nce_hr = 21.f, g_nce_pr = 96.f; static int g_nce_n = 4096;
static float g_far_scale = 16.f, g_far_delta = 0.25f;   /* --far-scale S (turns per potential unit), --far-delta (Huber, in units of S) */
static int g_pot_only;   /* mgpu: config. --pot-w W without --distill: the far-pair potential on a fresh target-free head (2026-11-30, t9rf arm C) */
static float g_far_w, g_far_dmin = 104.f, g_far_dmax = 312.f, g_far_lr = 1e-3f; static int g_far_n = 2048, g_far_pairs = 2048, g_far_h = 128;   /* --distill-far W: the far-pair winding-difference head on the distill head's cells (far_step) */   /* --distill-nce W: SupCon of the distill head's cells over the winding mod 4 labels (nce_loss) */
static int g_distill, g_distill_lev = 3, g_distill_div; static float g_distill_w = 1.f; static float g_distill_pap;   /* --distill-papyrus F: targets only on head cells >= F papyrus */ static size_t g_distill_n;   /* --distill C: a C-channel 1^3 head on decoder level --distill-level
                                                                                                    (cells of g_distill_div^3 window voxels; g_distill_n int8 targets per batch), cosine loss x --distill-weight */
static ssl_heads g_sslh; static float g_sslh_w[SSLH_MAX]; static const char *g_sslh_name[SSLH_MAX];   /* --ssl-heads LIST (--ssl-ink W: "ink:W"): gated mean-teacher
                                         consistency of the output heads on the unlabelled windows' latent cells (ssl.h; DESIGN 2026-11-12) */
static int g_ssl, g_ssl_lev = 1, g_ssl_bv = 16, g_ssl_npts = 65536; static float g_ssl_w = 0.5f, g_ssl_mask = 0.4f, g_ssl_var = 1.f, g_ssl_gamma, g_ssl_jit = 1.f; static size_t g_ssl_S;   /* --ssl D: masked self-distillation on "ct_only" windows (src/ssl.h): a D-channel side head on decoder level --ssl-level, cells of g_ssl_S per window */
static int g_ssl_views = 1; static float g_ssl_vshift = 0.125f, g_ssl_vzoom = 1.25f;   /* mgpu: config. --ssl-views 2 (ssl.h): the teacher view a shift (fraction of P per axis) + zoom of the source cube */
static int g_ssl_proto; static double g_ssl_lnk = 1; static float g_ssl_pts = 0.1f, g_ssl_ptt = 0.04f, g_ssl_pcm = 0.9f, g_ssl_plr = 1e-3f, g_ssl_pema = 0.996f;   /* mgpu: config. --ssl-proto K: DINO prototypes on the side head (ts / tt temperatures, centre momentum, Adam lr, teacher EMA) */
static int ssl_cell(void) { return (g_lat ? 4 : 1) << g_ssl_lev; }   /* --ssl: voxels per side-head cell (--lat: the 4^3-voxel latent grid below level 0) */
static float g_count_lambda; static int g_count_K = 1024, g_count_L = 64; static int g_cnt_ns; static float g_cnt_edges[8];   /* --count-strata */   /* --count-lambda / -segments / -length: the count loss (nn_count_loss) */
static float g_topo_lambda; static int g_topo_len = 16, g_topo_k = 4;   /* mgpu: config. --topo-lambda / --topo-len / --topo-stride: the wrap-count (topology) loss along the label's phase normal (nn_topo_slab; head slabs only, topoloss 2026-11-27) */
static float g_pg_lambda, g_pg_dist[4] = {2.f}; static int g_pg_nd = 1, g_pg_angle, g_pg_mask;   /* --pgrad-lambda / --pgrad-dist (D[,D...], up to 4): the phase wavenumber loss (nn_pgrad_slab; head slabs only) */
/* --task papyrus: papyrus vs void inside the scroll, labels made by the sampler from the clean CT at a random cutoff per patch
   (src/papyrus.h) in target channel 0; --pap-cond 1 conditions the stem bias on that cutoff in input units (batch.um, unet_set_cond) */
static int g_papyrus; static papyrus_cfg g_pap;
static int papyrus_args(int argc, char **argv, int B) {
    papyrus_cfg *c = &g_pap; memset(c, 0, sizeof *c);
    const char *rel = opt(argc, argv, "--pap-rel", nullptr);
    int bad = sscanf(opt(argc, argv, "--pap-cut", "50,128"), "%f,%f", &c->t_lo, &c->t_hi) != 2 ||
              sscanf(opt(argc, argv, "--pap-tau", "0,0"), "%f,%f", &c->tau_lo, &c->tau_hi) != 2 ||
              (rel && sscanf(rel, "%f,%f", &c->rel_lo, &c->rel_hi) != 2);
    c->rel_p = rel ? (float)opt_atof("--pap-rel-p", opt(argc, argv, "--pap-rel-p", "0.5")) : 0.f;
    c->sigma = (float)opt_atof("--pap-sigma", opt(argc, argv, "--pap-sigma", "1")); c->band = (float)opt_atof("--pap-band", opt(argc, argv, "--pap-band", "0"));
    c->local = opt_atoi("--pap-local", opt(argc, argv, "--pap-local", "0"));   /* gap labels (papyrus_local): no cutoff, so no conditioning by default */
    c->local_sigma = (float)opt_atof("--pap-local-sigma", opt(argc, argv, "--pap-local-sigma", "1.5")); c->local_depth = (float)opt_atof("--pap-local-depth", opt(argc, argv, "--pap-local-depth", "30"));
    c->local_margin = (float)opt_atof("--pap-local-margin", opt(argc, argv, "--pap-local-margin", "0.1"));
    c->clean = opt_atoi("--pap-clean", opt(argc, argv, "--pap-clean", "0")); c->cond = opt_atoi("--pap-cond", opt(argc, argv, "--pap-cond", c->local > 0 ? "0" : "1"));   /* 1 stem bias, 2 input zero */
    if (c->local < 0 || (c->local > 0 && (c->cond || rel || c->tau_hi > 0 || !(c->local_sigma >= 0 && c->local_sigma <= PAPYRUS_RMAX / 3.f) ||
                                          !(c->local_depth > 0) || !(c->local_margin >= 0 && c->local_margin < 0.5f)))) {
        fprintf(stderr, "--task papyrus --pap-local R (voxels): gap labels with no cutoff, so no --pap-cond, --pap-rel or --pap-tau; [--pap-local-sigma 0..%.3g] [--pap-local-depth D > 0] [--pap-local-margin 0..0.5)\n", PAPYRUS_RMAX / 3.0);
        return 1;
    }
    bad |= !(c->t_lo >= 0 && c->t_lo <= c->t_hi && c->t_hi <= 255) || !(c->rel_p >= 0 && c->rel_p <= 1) || (rel && !(c->rel_lo > 0 && c->rel_lo <= c->rel_hi)) ||
           !(c->sigma >= 0 && c->sigma <= PAPYRUS_RMAX / 3.f) || !(c->tau_lo >= 0 && c->tau_lo <= c->tau_hi) || (c->tau_hi > 0 && !(c->tau_lo > 0)) ||
           !(c->band >= 0) || c->clean < 0 || c->cond < 0 || c->cond > 2;
    if (bad) { fprintf(stderr, "--task papyrus: --pap-cut LO,HI (0..255) [--pap-rel LO,HI --pap-rel-p P] [--pap-sigma 0..%.3g] [--pap-tau LO,HI (> 0)] [--pap-band B] [--pap-clean N] [--pap-cond 0|1|2]\n", PAPYRUS_RMAX / 3.0); return 1; }
    if (c->cond == 1 && B != 1) { fprintf(stderr, "--task papyrus --pap-cond 1 needs --B 1 (one cutoff per forward)\n"); return 1; }
    if (opt_atoi("--ct-aug", opt(argc, argv, "--ct-aug", "0"))) { fprintf(stderr, "--task papyrus: not with --ct-aug (its input is not the z-scored CT the cutoff code assumes)\n"); return 1; }
    if (c->local > 0) {
        fprintf(stderr, "papyrus: gap labels (no cutoff): void where the CT smoothed by sigma %g is <= %g, or in the lower half of a gap at least %g deep "
                        "(closing - floor of the CT smoothed by sigma %g, radius %d voxels; threshold clamped to [%g, %g]); margin %g, ignore band %g, cleanup < %d voxels\n",
                (double)c->sigma, (double)c->t_lo, (double)c->local_depth, (double)c->local_sigma, c->local, (double)c->t_lo, (double)c->t_hi, (double)c->local_margin, (double)c->band, c->clean);
        return 0;
    }
    fprintf(stderr, "papyrus: cutoff U(%g, %g)", c->t_lo, c->t_hi);
    if (c->rel_p > 0) fprintf(stderr, ", with p %g Otsu x U(%g, %g)", c->rel_p, c->rel_lo, c->rel_hi);
    fprintf(stderr, " of the CT smoothed by sigma %g; %s targets", c->sigma, c->tau_hi > 0 ? "soft" : "hard");
    if (c->tau_hi > 0) fprintf(stderr, " (tau U(%g, %g))", c->tau_lo, c->tau_hi);
    fprintf(stderr, ", ignore band %g, cleanup < %d voxels, %s\n", c->band, c->clean, c->cond == 1 ? "conditioned on the cutoff (stem bias)" :
            c->cond == 2 ? "conditioned on the cutoff (the CT input's zero)" : "marginalised over cutoffs");
    return 0;
}
/* --task restore (src/restore.h): target channel 0 the clean CT (1 channel, no mask: CT > 0), the input degraded from it on the device per
   step (a family drawn from --restore-mix, its parameters from the ranges), residual output input + 64 logit, Charbonnier + edge + MSE */
static int g_restore, g_rsplit = 1; static float g_reps = 0.01f, g_rmse = 0.1f, g_redge = 0.5f; static restore_ranges g_rr;
static int g_rpairs; static restore_pair_w g_rpw;   /* --sr-pairs 1: real pairs (sources with "sr_pair", src/srpair.h) and their loss weights */
static uint64_t g_rseed; static int g_rP; static int g_Pz;   /* (the window edge, for the recipes) */
static int restore_args(int argc, char **argv) {
    restore_ranges_default(&g_rr);
    if (*opt(argc, argv, "--restore-mix", "") && restore_parse_mix(&g_rr, opt(argc, argv, "--restore-mix", ""))) { fprintf(stderr, "--restore-mix identity:P,pyramid:P,scanner:P\n"); return 1; }
    const char *in = opt(argc, argv, "--restore-input", "split");
    if (strcmp(in, "split") && strcmp(in, "plain")) { fprintf(stderr, "--restore-input split|plain\n"); return 1; }
    g_rsplit = !strcmp(in, "split");
    g_reps = (float)opt_atof("--restore-eps", opt(argc, argv, "--restore-eps", "0.01")); g_rmse = (float)opt_atof("--mse-weight", opt(argc, argv, "--mse-weight", "0.1")); g_redge = (float)opt_atof("--edge-weight", opt(argc, argv, "--edge-weight", "0.5"));
    g_rr.pyr_q = (float)opt_atof("--pyramid-q", opt(argc, argv, "--pyramid-q", "2")); g_rr.sc_q = (float)opt_atof("--scanner-q", opt(argc, argv, "--scanner-q", "8"));
#define RANGE(flag, dst) do { const char *v_ = opt(argc, argv, flag, nullptr); if (v_ && sscanf(v_, "%f,%f", &(dst)[0], &(dst)[1]) != 2) { fprintf(stderr, "%s LO,HI\n", flag); return 1; } } while (0)
    RANGE("--scanner-step", g_rr.sc_step); RANGE("--scanner-psf", g_rr.sc_psf); RANGE("--scanner-noise", g_rr.sc_noise);
    RANGE("--scanner-sigvar", g_rr.sc_sigvar); RANGE("--scanner-corr", g_rr.sc_corr); RANGE("--scanner-edge", g_rr.sc_edge);
#undef RANGE
    g_rr.sc_edge_p = (float)opt_atof("--scanner-edge-p", opt(argc, argv, "--scanner-edge-p", "0.3")); g_rr.sc_aniso = (float)opt_atof("--scanner-aniso", opt(argc, argv, "--scanner-aniso", "0.15"));
    g_rr.sc_gain = (float)opt_atof("--scanner-gain", opt(argc, argv, "--scanner-gain", "0.06")); g_rr.sc_gamma = (float)opt_atof("--scanner-gamma", opt(argc, argv, "--scanner-gamma", "0.06")); g_rr.sc_bias = (float)opt_atof("--scanner-bias", opt(argc, argv, "--scanner-bias", "3"));
    g_rpairs = opt_atoi("--sr-pairs", opt(argc, argv, "--sr-pairs", "0")) != 0;
    g_rpw = (restore_pair_w){g_reps, g_rmse, g_redge, (float)opt_atof("--sr-shift-w", opt(argc, argv, "--sr-shift-w", "0.5")), (float)opt_atof("--sr-ds", opt(argc, argv, "--sr-ds", "0.5")), opt_atoi("--sr-shift", opt(argc, argv, "--sr-shift", "1")), (float)opt_atof("--sr-unc", opt(argc, argv, "--sr-unc", "0"))};
    if (g_rpw.unc < 0) { fprintf(stderr, "--sr-unc >= 0\n"); return 1; }
    if (g_rpairs && (!(g_rpw.shift_w >= 0 && g_rpw.shift_w <= 1) || g_rpw.ds < 0 || (g_rpw.shift != 0 && g_rpw.shift != 1))) { fprintf(stderr, "--sr-shift-w 0..1, --sr-ds >= 0, --sr-shift 0|1\n"); return 1; }
    if (g_rpairs) fprintf(stderr, "restore: real pairs: loss (1 - %g) Charbonnier + %g shift-min Charbonnier (shift %d) + %g edge + %g MSE + %g downsample consistency\n", g_rpw.shift_w, g_rpw.shift_w, g_rpw.shift, g_redge, g_rmse, g_rpw.ds);
    if (!(g_reps > 0) || g_rmse < 0 || g_redge < 0 || !(g_rr.sc_step[0] >= 2 && g_rr.sc_step[1] >= g_rr.sc_step[0]) || g_rr.pyr_q < 0 || g_rr.sc_q < 0) { fprintf(stderr, "restore: eps > 0, weights >= 0, --scanner-step >= 2\n"); return 1; }
    fprintf(stderr, "restore: mix identity %.3g pyramid %.3g (4x block mean, q %g) scanner %.3g (step %g-%g, psf %g-%g coarse voxels, noise %g-%g DN, sigvar %g-%g, corr %g-%g, edge %g-%g p %g, q %g); "
                    "input %s (x - 128) / 64, residual out = input + 64 logit; loss Charbonnier (eps %g) + %g edge + %g MSE\n",
            g_rr.mix[0], g_rr.mix[1], g_rr.pyr_q, g_rr.mix[2], g_rr.sc_step[0], g_rr.sc_step[1], g_rr.sc_psf[0], g_rr.sc_psf[1], g_rr.sc_noise[0], g_rr.sc_noise[1],
            g_rr.sc_sigvar[0], g_rr.sc_sigvar[1], g_rr.sc_corr[0], g_rr.sc_corr[1], g_rr.sc_edge[0], g_rr.sc_edge[1], g_rr.sc_edge_p, g_rr.sc_q, g_rsplit ? "split into two MX-fp8-exact channels" : "one channel", g_reps, g_redge, g_rmse);
    return 0;
}
static uint64_t rmix(uint64_t x) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27; x *= 0x94d049bb133111ebull; return x ^ (x >> 31); }
/* the training recipe of this GPU's next forward: family and parameters from (seed, step, GPU) */
static void restore_train_recipe(gpu_state *d, int step, int g) {
    if (!g_restore) return;
    const uint64_t h = rmix(g_rseed ^ rmix((uint64_t)step * 0x9E3779B97F4A7C15ull + (uint64_t)g));
    restore_recipe_draw(&d->rcp, restore_pick_family(&g_rr, (double)(h >> 11) * 0x1.0p-53), rmix(h), g_Pz, g_rP, g_rP, &g_rr);
}
static float g_verso_swap, g_verso_lambda = 1.f;   /* lambda: verso loss weight (its gradient and its share of the reported loss) */ static int g_verso_flip, g_head_only;   /* swap: probability of a step with the direction reversed and recto/verso targets exchanged */
static int g_verso, g_verso_start, g_verso_on, g_verso_self, g_verso_zero, g_verso_ridge, g_verso_anchor;   /* anchor: recto voxels without a trusted label take the teacher's normal-direction output */ static float g_verso_hard;   /* ridge: thin verso targets, the teacher's ridge along the direction at >= this byte */   /* hard: binary verso targets at this teacher probability; zero: fresh verso head row */   /* self: targets from the live weights (collapses: the net learns to ignore the direction) */
static sheet_dataset *g_sheet;
static float g_sheet_ramp;
static int g_sheet_variant=2;
/* --split z: both GPUs work on the same window, each on its z half plus g_h0 halo planes (depth g_Dl); the mask is zeroed on
   the halo planes (from a pinned zero buffer) so each voxel counts once */
static int g_Dl, g_h0; static uint8_t *g_zeros;
/* --split z with --lat 4 (g_lsplit): each GPU runs its half as a window of its own, depth g_Pz = g_Dl = P / 2 + g_h0 voxels (g_h0 = 4 x the
   trunk's 2^(L-1) halo cells): the batch arrives as a view of the sampler's P^3 window at plane split_z0 (batch_view: plane pointers offset,
   the radial record with the global depth and the first plane, nn.h NN_RAD_REC word 7), the head slabs mask the halo voxels (hs_clip: the loss
   counts owned voxels; the gradient pass also takes the halo cell next to the cut, whose upsampled logits read the owned cell beside it, and
   the halo cells' gradient is dropped), the loss sums add across the GPUs in their finalisation (zs_reduce). g_Pw: the sampler's window depth */
static int g_split_top;   /* --split-top (unet_set_split_top) */
static int g_skip_thr = -1, g_skip_margin = 1;   /* --skip-empty 1 (--skip-thr T, --skip-margin M; a resume: the checkpoint's): masked convs, nn.h nn_skip_build16 */
/* --skip-empty: the raw CT threshold T (bytes > T are material) in the device CT channel's units for this window: the source's fixed z-score
   (--scan-norm / sources "norm"), then the intensity jitter (gain, offset, + 4.5 sd of its noise: air stays below); NAN (dense) when the
   z-score is the window's own (computed on the device) or there is no record */
static float skip_thr_of(const batch *b) {
    if (g_skip_thr < 0 || !b->aug) return NAN;
    const scan_ct_rec *r = (const scan_ct_rec *)b->aug;
    if (!r->fixed || !(r->fisd > 0)) return NAN;
    float t = ((float)g_skip_thr + 0.5f - r->fmean) * r->fisd;
    if (r->jitter) t = r->ia * t + r->ib + 4.5f * fabsf(r->isg);
    return t;
}
static int g_lsplit, g_Pw;
static int g_bench_same;   /* UFSM_BENCH_SAME */
static int g_Pz;   /* window depth: --Pz (a Pz x P x P slab), else P; g_lsplit: this GPU's part of the window */
static int split_z0(int side, int P) { return side == 1 ? P / 2 - g_h0 : 0; }   /* the first window plane of a split half */
static int g_valP;   /* --val-P N (!= P): validation windows of N^3 (the same voxels for every run with this N and --val-seed), scored by an
                        inference-only copy of the network on GPU 0 that reads the training weights; 0: windows of the training size */
/* --win-weight 1 (audit 2026-11-14 train #4, default off): each head's gradient of a training window times min(1, nm / ref) -- nm its
   mask weight sum, ref the head's running median nm over earlier labelled windows (nn_loss_stats_fin_w / nn_wind4_fin_w on the
   device per GPU; the MIL head's ray count on the host). Slots below; the log line's "winw" part per GPU 0 */
static int g_win_weight;   /* mgpu: config */
enum { WW_PHASE, WW_INK, WW_INK2, WW_FIBA, WW_FIBB, WW_FIBD, WW_RV, WW_SIDE, WW_NORM, WW_W4, WW_NDEV, WW_MIL = WW_NDEV, WW_N };
static const char *const ww_name[WW_N] = {"phase", "ink", "ink2", "fibA", "fibB", "fibdir", "rv", "side", "normal", "wind4", "mil"};
static double g_mil_ww[8][6];   /* per GPU (dev): the MIL slot as the device's ([0] log2 ref, [1] windows, [2] n, [3] sum w, [4] low, [5] min) */   /* mgpu: per-device */
static float ww_mil(int dev, int nmil) {   /* the MIL head's weight for a window of nmil rays (the device slots' rule) */
    if (!g_win_weight || nmil < 1 || dev < 0 || dev >= 8) return 1.f;
    double *q = g_mil_ww[dev]; const double l = log2((double)nmil);
    double w = q[1] > 0 ? fmin(1.0, exp2(l - q[0])) : 1.0;
    if (q[1] < 16) q[0] = q[1] > 0 ? (q[0] * q[1] + l) / (q[1] + 1) : l; else q[0] += l > q[0] ? 0.05 : l < q[0] ? -0.05 : 0;
    q[1] += 1; const double r = q[1] > 1 ? w : 1.0;
    q[5] = q[2] > 0 ? fmin(q[5], r) : r; q[2] += 1; q[3] += w; if (r < 0.1) q[4] += 1;
    return (float)w;
}
static int g_hs_tcache;   /* --hs-tcache 1 (UFSM_HS_TCACHE=0 / 1 overrides: tests): head_slab_pass keeps the slabs' derived targets for the gradient pass */
static size_t g_tc_reserve;   /* mgpu: config (--hs-tcache: the planner's share, allocated at the first step) */
static size_t g_val_reserve;   /* --val-P: device bytes the planner keeps free for that copy's inference build */
static unet *g_val_u;          /* --val-P: that copy */

static int g_xfmt = 0, g_g16 = 0;   /* input batches uploaded as 16-bit (1 fp16, 2 bf16); loss gradient written as 16-bit */
static size_t xbytes(void) { return g_xfmt ? 2 : 4; }
static const void *bx(const batch *b) { return g_xfmt ? (const void *)b->x16 : (const void *)b->x; }
/* --gpu-input (default when the configuration allows it, sample_gpu_input_ok): batches carry the CT channel only (g_xs 1) and per sample a
   radial record; the network's 4 MX input channels are built on the device (nn_input_rad). g_xs: input channels per sample in the batches */
static int g_w4dev_want, g_w4devs[8], g_w4n;   /* --gpu-aug 3 (band_w4dev.h) on the trainer's GPUs */
static int g_gpu_in, g_xs = 4, g_gpu_want, g_gpu_asked, g_pack, g_gpu_aug, g_gpu_aug_want, g_gpu_aug_asked;   /* g_gpu_aug: --gpu-aug (sample.h gpu_aug: the device builds the CT channel, nn_aug_ct) */
static int g_xs_unused_;   /* g_pack: --pack-targets (batch.tm, nn_unpack_tm on upload) */
static size_t rad_bytes(int B) { return g_gpu_in ? (size_t)B * NN_RAD_REC(g_Pw) : 0; }   /* (g_lsplit: the record of the whole window) */
static int g_aux_nc, g_auxB;   /* mgpu: config. --aux-input with --gpu-input (set once in gpu_input_settle, before the threads): the coarse box edge (sample_cfg.aux_nc); the boxes ride behind the radial records */
static size_t aux_off(int B) { return (rad_bytes(B) + 255) & ~(size_t)255; }
static size_t aux_dev_bytes(int B) { return g_gpu_in && g_aux_nc > 0 ? sample_aux_bytes(B, g_aux_nc) : 0; }
/* the attention stage's scroll axis (unet_set_attn_axis): the sampler writes each window's record (sample_cfg.axis_rec) */
static int g_axr;
static size_t axr_floats(int P) { return (size_t)SAMPLE_AXR(g_Pz > P ? g_Pz : P); }
static size_t axr_bytes(int B, int P) { return g_axr ? (size_t)B * axr_floats(P) * sizeof(float) : 0; }
static void axr_take(gpu_state *d, const batch *b, int i, int B, int P) {
    if (!g_axr) return;
    d->axv[i] = b->axr != nullptr;
    if (!b->axr) return;
    if (!d->axh[i]) { d->axh[i] = malloc((size_t)B * SAMPLE_AXR(4096) * sizeof(float)); if (!d->axh[i]) abort(); }
    memcpy(d->axh[i], b->axr, axr_bytes(B, P));
    d->axn[i] = B; d->axs[i] = (int)axr_floats(P);
}
/* --attn-mem: window memory carried along the sampler's window chains (sample_cfg.chain_p). Per GPU a bank of the latest memory output
   per chain (device rows, a constant: stop-gradient); a chain window whose predecessor's entry is there gets it with its offset, the rest
   (chain starts, other GPUs' predecessors, evicted entries, validation) zero memory with valid 0 */
static int g_mem;
#define MEMBANK 64
typedef struct { int64_t id[MEMBANK]; int idx[MEMBANK]; float *dev[MEMBANK]; int next; float *stage; size_t stage_n; long hits, misses; } mem_bank;
static mem_bank g_mb[8];
static void chain_take(gpu_state *d, const batch *b, int i, int B) {
    if (!g_mem) return;
    d->chv[i] = b->chid != nullptr;
    if (!b->chid) return;
    if (!d->chh[i]) { d->chh[i] = malloc(64 * sizeof(int64_t)); d->chih[i] = malloc(64 * sizeof(int)); d->choh[i] = malloc(64 * 3 * sizeof(float)); if (!d->chh[i] || !d->chih[i] || !d->choh[i] || B > 64) abort(); }
    memcpy(d->chh[i], b->chid, (size_t)B * sizeof(int64_t)); memcpy(d->chih[i], b->chidx, (size_t)B * sizeof(int)); memcpy(d->choh[i], b->choff, (size_t)B * 3 * sizeof(float));
}
static void mem_pre(gpu_state *d, int B, int train) {
    if (!g_mem) return;
    if (!train || !d->chv[d->cur]) { unet_set_attn_mem(d->u, nullptr, nullptr, 0); return; }
    mem_bank *mb = &g_mb[d->dev & 7]; const int M = unet_cfg_of(d->u)->attn_mem, C = unet_cfg_of(d->u)->widths[unet_cfg_of(d->u)->nlev - 1];
    const size_t row = (size_t)M * C;
    if (mb->stage_n < (size_t)B * row) { if (mb->stage) nn_free(mb->stage); mb->stage = nn_malloc((size_t)B * row * 4); mb->stage_n = (size_t)B * row; }
    float feat[64 * 4];
    for (int s = 0; s < B; s++) {
        const int64_t id = d->chh[d->cur][s]; const int idx = d->chih[d->cur][s]; int e = -1;
        if (id >= 0 && idx > 0) for (int k = 0; k < MEMBANK; k++) if (mb->dev[k] && mb->id[k] == id && mb->idx[k] == idx - 1) { e = k; break; }
        if (id >= 0 && idx > 0) { if (e >= 0) mb->hits++; else mb->misses++; }
        if (e >= 0) nn_d2d(mb->stage + s * row, mb->dev[e], row * 4); else nn_zero(mb->stage + s * row, row * 4);
        for (int k = 0; k < 3; k++) feat[4 * s + k] = e >= 0 ? d->choh[d->cur][3 * s + k] : 0.f;
        feat[4 * s + 3] = e >= 0 ? 1.f : 0.f;
    }
    unet_set_attn_mem(d->u, mb->stage, feat, B);
}
static void mem_post(gpu_state *d, int B, int train) {   /* after a training forward: its memory rows into the bank under (chain, index) */
    if (!g_mem || !train || !d->chv[d->cur]) return;
    mem_bank *mb = &g_mb[d->dev & 7]; int M, C; const float *out = unet_attn_mem_out(d->u, &M, &C);
    if (!out) return;
    const size_t row = (size_t)M * C;
    for (int s = 0; s < B; s++) {
        const int64_t id = d->chh[d->cur][s]; if (id < 0) continue;
        int e = -1;
        for (int k = 0; k < MEMBANK; k++) if (mb->dev[k] && mb->id[k] == id) { e = k; break; }
        if (e < 0) { e = mb->next; mb->next = (mb->next + 1) % MEMBANK; }
        if (!mb->dev[e]) mb->dev[e] = nn_malloc(row * 4);
        nn_d2d(mb->dev[e], out + s * row, row * 4); mb->id[e] = id; mb->idx[e] = d->chih[d->cur][s];
    }
}
/* --view-P (scan fusion): the batch's view crops (sample.h batch.xv) copied for buffer i (the batch goes back to the sampler); view_set
   uploads them before the forward (the device copy is read by the forward alone) */
static int g_view;
static void view_take(gpu_state *d, const batch *b, int i, int B, int async) {
    (void)async;
    if (!g_view) return;
    d->vv[i] = b->xv != nullptr;
    if (!b->xv) return;
    const size_t n = (size_t)B * g_view * g_view * g_view;
    if (d->vhn[i] < n) { free(d->vh[i]); d->vh[i] = malloc(n); d->vhn[i] = n; if (!d->vh[i]) abort(); }
    memcpy(d->vh[i], b->xv, n);
}
static void view_set(gpu_state *d, int B) {
    if (!g_view) return;
    if (!d->vv[d->cur]) { unet_set_attn_view(d->u, nullptr, 0); return; }
    const size_t n = (size_t)B * g_view * g_view * g_view;
    if (d->vdn < n) { if (d->vd) nn_free(d->vd); d->vd = nn_malloc(n); d->vdn = n; }
    nn_h2d(d->vd, d->vh[d->cur], n);
    unet_set_attn_view(d->u, d->vd, B);
}
static void axr_set(gpu_state *d, int i) { if (g_axr) unet_set_attn_axis(d->u, d->axv[i] ? d->axh[i] : nullptr, d->axn[i], d->axs[i]); }
/* once the memory mode is set: the GPU-built input needs the 16-bit -> MX input conversion (unet_input_converted: MX activations with
   MX gradients or an input policy) */
/* UFSM_SAMPLER_EMPTY=1 (with UFSM_SAMPLER_ONLY): the empty-space opportunity of a skip-empty conv path (DESIGN 2026-11-13 "empty-space
   skipping"). Per window: each 4^3-voxel cell's CT maximum (the source-grid bytes, before the device augmentation); a cell is empty at
   threshold t when that maximum is <= t (t 0: all zero, the outside of the scan). Tiles of T^3 cells at level l (T 2^l level-0 cells a
   side) are active when any of their cells is not empty, dilated by r tiles (Chebyshev); one line a threshold with the active shares */
/* a host allocation that must succeed: a message and abort instead of a NULL write later (audit mini/alloc) */
static void *ck_host(void *p, size_t n, const char *what) { if (!p && n) { fprintf(stderr, "out of host memory: %zu bytes for %s\n", n, what); abort(); } return p; }
static int et_frac(const uint8_t *t8, int nz, int ny, int nx, int f, int r, double *out) {   /* t8: the 8^3-cell level-0 tiles; f: tiles of f x f x f of them */
    const int mz = (nz + f - 1) / f, my = (ny + f - 1) / f, mx = (nx + f - 1) / f; uint8_t *a = calloc((size_t)mz * my * mx, 1); size_t act = 0; if (!a) { *out = 0; return -1; }
    for (int z = 0; z < nz; z++) for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) if (t8[((size_t)z * ny + y) * nx + x]) a[((size_t)(z / f) * my + y / f) * mx + x / f] = 1;
    for (int z = 0; z < mz; z++) for (int y = 0; y < my; y++) for (int x = 0; x < mx; x++) { int on = 0;
        for (int dz = -r; dz <= r && !on; dz++) for (int dy = -r; dy <= r && !on; dy++) for (int dx = -r; dx <= r && !on; dx++) {
            const int zz = z + dz, yy = y + dy, xx = x + dx; if (zz < 0 || yy < 0 || xx < 0 || zz >= mz || yy >= my || xx >= mx) continue; on = a[((size_t)zz * my + yy) * mx + xx]; }
        act += on; }
    free(a); *out = (double)act / ((double)mz * my * mx); return 0;
}
static void empty_tiles_report(const batch *b, int B, int Pz, int P, const sources *S) {
    const int Dc = Pz / 4, Hc = P / 4; const size_t nc = (size_t)Dc * Hc * Hc, nv = (size_t)Pz * P * P;
    uint8_t *cm = malloc(nc); if (!cm) return;
    static const int thr[4] = {0, 16, 40, 64};
    for (int n = 0; n < B; n++) {
        const uint8_t *ct = b->ct8 + n * nv; memset(cm, 0, nc);
        for (int z = 0; z < Pz; z++) for (int y = 0; y < P; y++) { const uint8_t *row = ct + ((size_t)z * P + y) * P; uint8_t *c = cm + ((size_t)(z / 4) * Hc + y / 4) * Hc;
            for (int x = 0; x < Hc; x++) { uint8_t m = c[x]; for (int k = 0; k < 4; k++) m = row[4 * x + k] > m ? row[4 * x + k] : m; c[x] = m; } }
        const int si = b->src ? b->src[n] : -1, lv = b->level ? b->level[n] : -1;
        const int tz = (Dc + 7) / 8, ty = (Hc + 7) / 8; uint8_t *t8 = malloc((size_t)tz * ty * ty); if (!t8) { free(cm); return; }
        for (int k = 0; k < 4; k++) {
            size_t ne = 0; memset(t8, 0, (size_t)tz * ty * ty);
            for (int z = 0; z < Dc; z++) for (int y = 0; y < Hc; y++) for (int x = 0; x < Hc; x++) { const int e = cm[((size_t)z * Hc + y) * Hc + x] <= thr[k]; ne += e; if (!e) t8[((size_t)(z / 8) * ty + y / 8) * ty + x / 8] = 1; }
            double f[12]; int j = 0;
            for (int r = 0; r <= 2; r++) et_frac(t8, tz, ty, ty, 1, r, &f[j++]);   /* level 0, 8^3-cell tiles */
            for (int l = 1; l <= 3; l++) et_frac(t8, tz, ty, ty, 1 << l, 1, &f[j++]);   /* level l, 8^3 level-l cells, r 1 */
            et_frac(t8, tz, ty, ty, 2, 0, &f[j++]); et_frac(t8, tz, ty, ty, 2, 1, &f[j++]);   /* level 0, 16^3-cell tiles */
            et_frac(t8, tz / 2, ty, ty, 1, 1, &f[j++]); et_frac(t8 + (size_t)(tz / 2) * ty * ty, tz - tz / 2, ty, ty, 1, 1, &f[j++]);   /* --split z: each card's half (r 1) */
            fprintf(stderr, "empty: %-32s lev %d t %2d cells %.3f | T8 L0 r0 %.3f r1 %.3f r2 %.3f L1 %.3f L2 %.3f L3 %.3f | T16 L0 r0 %.3f r1 %.3f | halves %.3f %.3f\n",
                    si >= 0 && si < S->n ? S->src[si].name : "?", lv, thr[k], (double)ne / nc, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9]);
        }
        free(t8);
    }
    free(cm);
}
/* the split's zero planes: pinned, or under UFSM_SAMPLER_ONLY with no GPU plain zeroed memory (that mode returns before any free) */
static int g_zeros_plain;
static uint8_t *zeros_alloc(size_t n) {
    uint8_t *p = nn_host_alloc(n); g_zeros_plain = 0;
    if (!p && getenv("UFSM_SAMPLER_ONLY")) { p = calloc(n, 1); g_zeros_plain = 1; }
    if (!p) { fprintf(stderr, "cannot allocate the %zu B split zero planes\n", n); exit(1); }
    memset(p, 0, n); return p;
}
static void zeros_free(void *p) { if (g_zeros_plain) free(p); else nn_host_free(p); }
static void gpu_input_settle(sample_cfg *sc, int assume_mx, int slot_skip) {   /* (assume_mx: UFSM_SAMPLER_ONLY, no network: as with an MX input; slot_skip: the
                                                                                    training sampler's, set later: with 4 the unpacked targets are unused, which --gpu-aug 2 needs
                                                                                    under --split instead of packed ones) */
    g_gpu_in = g_gpu_want && (assume_mx || unet_input_converted());
    g_xs = g_gpu_in ? 1 : g_xc; sc->gpu_input = g_gpu_in;
    g_aux_nc = g_gpu_in && sc->aux ? sc->aux_nc : 0; g_auxB = sc->B;
    if (sc->aux && sc->aux_drop > 0.f && !g_gpu_in) UFSM_DEFAULTED("--aux-drop %.2f: ignored on the host-built input (the device path only)", sc->aux_drop);
    if (g_aux_nc) fprintf(stderr, "input: the aux channel built on the GPU from %d^3 coarse boxes (%.1f MB per batch)\n", g_aux_nc, sample_aux_bytes(sc->B, g_aux_nc) / 1e6);
    g_gpu_aug = g_gpu_aug_want && g_gpu_in && sample_gpu_aug_ok(sc) ? 1 : 0;
    if (g_gpu_aug && g_gpu_aug_want == 2) { sample_cfg tc = *sc; tc.slot_skip = g_lsplit && (!getenv("UFSM_SPLIT_LWARP") || ufsm_env_on("UFSM_SPLIT_LWARP")) ? slot_skip : slot_skip & ~4; tc.gpu_aug = 2;   /* (unpacked: the latent split only; UFSM_SPLIT_LWARP=0 keeps its host warps) */
        if (sample_gpu_lwarp_ok(&tc)) { g_gpu_aug = 2; if (!sc->pack_tm) fprintf(stderr, "--gpu-aug 2 without packed targets: the unpacked targets are never read (slot_skip 4)\n"); } else fprintf(stderr, "--gpu-aug 2: the labels' warp needs packed targets and no sheet / pmask / gap / distill / cond / band / aux labels; --gpu-aug 1 (here: pack_tm %d sheet %d pap_head %d emb %d cond %d band %d aux %d)\n",
                                                                   sc->pack_tm, sc->sheet != nullptr, sc->pap_head != nullptr, sc->emb_ch, sc->cond, sc->band, sc->aux); }
    sc->gpu_aug = g_gpu_aug;
    if (sc->augment && sc->scan.p[SA_FOURIER] > 0 && !g_gpu_aug) { fprintf(stderr, "--aug-fourier-p: needs the device augmentation (--gpu-aug >= 1 and its conditions; the CPU op is the tests' reference only)\n"); exit(2); }
    sc->w4_dev = g_w4dev_want && g_gpu_aug == 2 && sc->wind4 && g_w4n > 0;
    if (sc->w4_dev) { w4dev_init(g_w4devs, g_w4n); fprintf(stderr, "input: the winding mod 4 labels' runs and codes on the GPU, its union-find on the host (--gpu-aug 3; the same bytes as --gpu-aug 2)\n"); }
    if (g_gpu_aug) fprintf(stderr, "input: the scanner augmentation, z-score, symmetry / warp and jitter of the CT channel on the GPU (--gpu-aug 0: on the CPU)\n");
    if (g_gpu_aug == 2) fprintf(stderr, "input: the warped windows' packed targets, phase and winding mod 4 warped on the GPU (--gpu-aug 1: on the CPU)\n");
    if (g_gpu_aug_asked && g_gpu_aug_want && !g_gpu_aug) UFSM_DEFAULTED("--gpu-aug: CPU augmentation (needs --gpu-input, cubes, no --ct-aug / --aux-input / --cond, --side-air 0, no --overfit / --split)");
    if (g_gpu_in) fprintf(stderr, "input: the CT channel uploaded, the radial channels built on the GPU (--gpu-input 0: host-built)\n");
    else if (g_gpu_asked) UFSM_DEFAULTED("--gpu-input: host-built input (needs the 16-bit -> MX input conversion, whole windows, the 4 plain inputs (not --aux-input / --cond), no warps / sheet prior)");
}
static int g_film;   /* --film K: the network's per-level scale FiLM (unet_cfg.film) with codes log2(um / 4.8) of the window's grid (K 1) and of the level read (K 2) */
static float batch_umd(const batch *b, float um) {   /* the voxel size of the level a batch's first window was read at (validation copies carry no level: its grid's) */
    if (!b->level || !b->src || !g_S || b->src[0] < 0 || b->src[0] >= g_S->n || !(g_S->src[b->src[0]].um > 0)) return um;
    return (float)(g_S->src[b->src[0]].um * ldexp(1.0, b->level[0]));
}
/* --distill under --gpu-aug 2: the sampler maps a window's feature targets through its own symmetry / warp on the host; an --echo-max
   echo or --replay re-draws them on the device, so its host targets no longer match: they are cleared (zero vectors: no target, no loss) */
static const int8_t *emb_host(batch *b) {
    if (b->use > 0) memset(b->emb, 0, g_distill_n);
    return b->emb;
}
/* --cond-fields: the same for the conditioning planes (mapped on the host through the window's symmetry / warp): an echo / replay keeps none */
static const int8_t *cnd_host(batch *b) {
    if (b->use > 0) memset(b->cnd, 0, g_cnd_n);
    return b->cnd;
}
/* --ssl-views 2: an unlabelled window's teacher view into slot i (src/ssl.h): a shift (uniform in +-vshift P per axis) + zoom (log-uniform in
   [1 / vzoom, vzoom]) of the source cube, the CT channel without the scanner augmentation or the intensity jitter; then each student cell's
   teacher coordinate from the two records. On the copy stream when async (the host buffers are per slot: they live until the next fill) */
static void ssl2_upload(gpu_state *d, const batch *b, int i, int P, int async) {
    d->ssl2b[i] = 0;
    if (g_ssl_views != 2 || !b->ct8 || !g_S) return;
    const int si = b->src[0]; if (si < 0 || si >= g_S->n || !g_S->src[si].ct_only) return;
    double sh[3]; for (int k = 0; k < 3; k++) { d->ssl2_rs = rmix(d->ssl2_rs + 0x9E3779B97F4A7C15ull); sh[k] = ((double)(d->ssl2_rs >> 11) * (2.0 / 9007199254740992.0) - 1.0) * g_ssl_vshift * P; }
    d->ssl2_rs = rmix(d->ssl2_rs + 0x9E3779B97F4A7C15ull); const double zu = (double)(d->ssl2_rs >> 11) * (2.0 / 9007199254740992.0) - 1.0, zoom = exp(zu * log((double)g_ssl_vzoom));
    ssl2_teacher_rec(b->rad, d->radth[i], P, sh, zoom);
    memcpy(d->ssl2rec[i], b->aug, offsetof(scan_ct_rec, plan)); d->ssl2rec[i]->scan = 0; d->ssl2rec[i]->jitter = 0;   /* (no scanner plan: nn_aug_ct reads it only with scan) */
    if (async) nn_h2d_copy_stream(d->radtb[i], d->radth[i], NN_RAD_REC(P)); else nn_h2d(d->radtb[i], d->radth[i], NN_RAD_REC(P));
    nn_aug_set_fourier(nullptr); nn_aug_ct(b->ct8, d->ssl2rec[i], d->radtb[i], P, d->xtb[i], async);
    const long nm = ssl2_map(b->rad, d->radth[i], P, ssl_cell(), d->maph[i]); d->ssl2_cells = (double)nm / g_ssl_S;
    if (async) nn_h2d_copy_stream(d->mapb[i], d->maph[i], g_ssl_S * 3 * sizeof(float)); else nn_h2d(d->mapb[i], d->maph[i], g_ssl_S * 3 * sizeof(float));
    d->ssl2b[i] = 1;
}
static void wpt_take(gpu_state *d, int i, batch *b) {   /* the batch's GT winding points into this buffer's host copy (an echo / replay re-draws on the device: none) */
    if (!d->wpth[i]) return;
    const int n = !b->wpt || !b->nwpt || b->use > 0 ? 0 : b->nwpt[0];
    if (n) memcpy(d->wpth[i], b->wpt, (size_t)n * 16);
    d->wptn[i] = n;
}
static void select_buf(gpu_state *d, int i) {
    d->rad = d->radb[i]; if (g_gpu_in) { unet_set_input_rad(d->u, d->rad); unet_set_input_aux(d->u, g_aux_nc > 0 ? (const char *)d->rad + aux_off(g_auxB) : nullptr); }
    axr_set(d, i);
    if (g_cnd) { d->cndt = d->cndb[i]; unet_set_cond_input(d->u, d->cndt, g_cnd_g[0], g_cnd_g[1], g_cnd_g[2]); }
    d->cur = i; d->embt = d->embb[i]; d->x = d->xb[i]; d->t = d->tb[i]; d->m = d->mb[i]; d->w = d->wb[i]; d->band = d->bandb[i]; d->sdb = d->sideb[i]; d->pm = d->pmb[i]; d->wd = d->wdb[i]; d->pap = d->papb[i]; d->w4 = d->w4b[i]; d->wc = d->wcb[i]; for (int j = 0; j < 3; j++) d->aux[j] = d->auxb[j][i]; d->um = d->umb[i]; d->umd = d->umdb[i]; }
/* --heads: the device target row of host row r (n * NCH + c): a sample's recto target trains its source's head (channel 0, or 1 + head),
   the sheet target channel 1; the other heads' rows keep stale bytes under weight 0 */
static int trow(const batch *b, int r) {
    if (!g_heads) return r;
    const int n = r / NCH, c = r % NCH, h = g_S->src[b->src[n]].head;
    return n * g_tc + (c == CH_SHEET ? CH_SHEET : h ? 1 + h : CH_RECTO);
}
static const uint8_t *trow_w(const batch *b, int B, uint8_t *hw) {   /* the channel weights in device-row order (hw: B x g_tc) */
    if (!g_heads) return b->w;
    memset(hw, 0, (size_t)B * g_tc);
    for (int r = 0; r < B * NCH; r++) hw[trow(b, r)] = b->w[r];
    return hw;
}
static size_t host_mem_available(void) { return ufsm_mem_available(); }   /* (src/sysinfo.h: MemAvailable under every cgroup memory.max) */
/* the host arrays of a batch in this run's layout: the addresses of its members and their sizes (validation copies, --val-store) */
enum { VAL_DISK, VAL_RAM, VAL_REGEN, VAL_NF = 20 };
static int val_fields(batch *b, int B, size_t p3, void **f[VAL_NF], size_t sz[VAL_NF]) {
    int n = 0;
#define VF(p_, s_) do { f[n] = (void **)&(p_); sz[n++] = (s_); } while (0)
    if (g_restore) { VF(b->t, (size_t)B * g_tc * p3); VF(b->w, (size_t)B * NCH); VF(b->src, (size_t)B * sizeof *b->src); VF(b->um, (size_t)B * sizeof *b->um); return n; }   /* (the clean CT alone) */
    if (g_xfmt) VF(b->x16, (size_t)B * g_xs * p3 * 2); else VF(b->x, (size_t)B * g_xs * p3 * 4);
    if (g_gpu_in) VF(b->rad, rad_bytes(B));
    if (g_axr) VF(b->axr, (size_t)B * SAMPLE_AXR((int)llround(sqrt((double)p3 / g_Pz)) > g_Pz ? (int)llround(sqrt((double)p3 / g_Pz)) : g_Pz) * sizeof(float));
    if (g_pack) VF(b->tm, (size_t)B * p3); else { VF(b->t, (size_t)B * NCH * p3); VF(b->m, (size_t)B * p3); }
    VF(b->w, (size_t)B * NCH); VF(b->src, (size_t)B * sizeof *b->src); VF(b->um, (size_t)B * sizeof *b->um);
    if (g_aff) VF(b->band, (size_t)B * p3);
    if (g_side) VF(b->side, (size_t)B * p3);
    if (g_unwrap) VF(b->pm, (size_t)B * p3);
    if (g_unwrap2) { VF(b->w4, (size_t)B * p3); VF(b->wcomp, (size_t)B * p3); }   /* (validation batches always hold the byte planes: vc is copied before
                                                                                   sc.w4_runs / sc.ink_bits, and its gpu_aug 0 drops both; the fields
                                                                                   must not depend on the batch: empty destinations are laid out by it) */
    if (IPLANE) VF(b->ink, (size_t)B * p3);
    if (g_cond) VF(b->wind, (size_t)B * p3);
    if (g_pap_head) VF(b->pap, (size_t)B * p3);
    if (g_view) { VF(b->xv, (size_t)B * g_view * g_view * g_view); VF(b->vok, (size_t)B); }   /* (after the fields of runs without views: their hash unchanged) */
    if (g_distill) VF(b->emb, g_distill_n);
    for (int j = 1; j < g_naux; j++) VF(b->aux[j - 1], (size_t)B * p3);   /* (the registry's extra planes: after the fields of single-plane runs) */
    if (g_cnd) VF(b->cnd, g_cnd_n);   /* (last: the other runs' layout unchanged) */
#undef VF
    return n;
}
typedef struct { int fd; size_t bytes; batch buf; } valdisk;   /* --val-store disk: the windows back to back in an unlinked file */
static int pwrite_all(int fd, const void *p, size_t n, size_t off) {
    for (size_t k = 0; k < n;) { const ssize_t w = pwrite(fd, (const char *)p + k, n - k, (off_t)(off + k)); if (w <= 0) { if (!w) errno = ENOSPC; return -1; } k += (size_t)w; }
    return 0;
}
static uint64_t hash_bytes(uint64_t h, const void *p, size_t n) {   /* 64-bit words, multiply-xorshift; the tail bytewise */
    const uint8_t *c = p; size_t k = 0;
    for (; k + 8 <= n; k += 8) { uint64_t w; memcpy(&w, c + k, 8); h = (h ^ w) * 0x100000001B3ull; h ^= h >> 29; }
    for (; k < n; k++) { h = (h ^ c[k]) * 0x100000001B3ull; }
    return h ^ (h >> 31);
}
static int val_read(valdisk *v, int i, int B, size_t p3) {   /* window i into v->buf (its pages then leave the page cache) */
    void **f[VAL_NF]; size_t sz[VAL_NF];
    const int nf = val_fields(&v->buf, B, p3, f, sz);
    size_t wb = 0;
    for (int k = 0; k < nf; k++) wb += sz[k];
    size_t off = (size_t)i * wb;
    for (int k = 0; k < nf; k++) {
        for (size_t d = 0; d < sz[k];) { const ssize_t r = pread(v->fd, (char *)*f[k] + d, sz[k] - d, (off_t)(off + d)); if (r <= 0) return -1; d += (size_t)r; }
        off += sz[k];
    }
    posix_fadvise(v->fd, (off_t)((size_t)i * wb), (off_t)wb, POSIX_FADV_DONTNEED);
    return 0;
}
/* this GPU's z slab of a batch: rows of the [rows][P][P][P] arrays, planes [z0, z0 + g_Dl); mask halo planes from zeros */
static void upload_slab(gpu_state *d, const batch *b, int i, int B, int P, int async) {
    void (*cp)(void *, const void *, size_t) = async ? nn_h2d_copy_stream : nn_h2d;
    const size_t p2 = (size_t)P * P, p3 = p2 * P, l3 = p2 * g_Dl, own = l3 - g_h0 * p2;
    const size_t z0 = d->side ? (size_t)(P / 2 - g_h0) : 0, xb = xbytes();
    for (int r = 0; r < B * g_xs; r++) cp((char *)d->xb[i] + r * l3 * xb, (const char *)bx(b) + (r * p3 + z0 * p2) * xb, l3 * xb);   /* (--gpu-input excludes --split) */
    for (int r = 0; r < B * NCH; r++) cp(d->tb[i] + trow(b, r) * l3, b->t + r * p3 + z0 * p2, l3);
    for (int n = 0; n < B; n++) {
        uint8_t *m = d->mb[i] + n * l3;
        if (d->side) { cp(m, g_zeros, g_h0 * p2); cp(m + g_h0 * p2, b->m + n * p3 + (z0 + g_h0) * p2, own); }
        else { cp(m, b->m + n * p3, own); cp(m + own, g_zeros, g_h0 * p2); }
    }
    cp(d->wb[i], trow_w(b, B, d->hwh[i]), (size_t)B * g_tc);
    if (g_aff) for (int n = 0; n < B; n++) cp(d->bandb[i] + n * l3, b->band + n * p3 + z0 * p2, l3);   /* halo planes too: partners of owned voxels */
    if (g_side) for (int n = 0; n < B; n++) cp(d->sideb[i] + n * l3, b->side + n * p3 + z0 * p2, l3);   /* halo planes: masked at the loss */
    if (pm_used()) for (int n = 0; n < B; n++) {   /* (unwrap2: no ink plane) the papyrus mask, halo planes zeroed like the label mask */
        uint8_t *pm = d->pmb[i] + n * l3;
        if (d->side) { cp(pm, g_zeros, g_h0 * p2); cp(pm + g_h0 * p2, b->pm + n * p3 + (z0 + g_h0) * p2, own); }
        else { cp(pm, b->pm + n * p3, own); cp(pm + own, g_zeros, g_h0 * p2); }
    }
    if (g_cond) for (int n = 0; n < B; n++) cp(d->wdb[i] + n * l3, b->wind + n * p3 + z0 * p2, l3);   /* (--cond excludes --split: whole windows) */
    if (g_unwrap2) for (int n = 0; n < B; n++) { cp(d->w4b[i] + n * l3, b->w4 + n * p3 + z0 * p2, l3); cp(d->wcb[i] + n * l3, b->wcomp + n * p3 + z0 * p2, l3); }   /* halo planes: masked at the loss (the phase mask) */
    if (g_pap_head) for (int n = 0; n < B; n++) cp(d->papb[i] + n * l3, b->pap + n * p3 + z0 * p2, l3);   /* (--pap-head excludes --split) */
}
/* task restore: the clean window (target channel 0) and its weight byte; the input is built on the device */
static void restore_upload(gpu_state *d, const batch *b, int i, int B, int P, int async) {
    void (*cp)(void *, const void *, size_t) = async ? nn_h2d_copy_stream : nn_h2d;
    cp(d->tb[i], b->t, (size_t)B * g_tc * g_Pz * P * P); cp(d->wb[i], b->w, (size_t)B * g_tc);
}
/* synchronous upload (pageable host memory: validation batches) */
/* --gpu-aug 2 with --task unwrap(2): the papyrus mask of a warped window is its warped packed mask bit, written by the targets' warp (lab_upload
   kind 0's db); the batch's pm planes then go with the packed targets */
static int lw_pm(const batch *b) { return g_unwrap && g_pack && g_gpu_aug == 2 && b->ct8; }
/* slot_skip 4 (sample.c sample_tm_unused): the unpacked targets / mask t, m dropped from the slots where the trainer never reads them, g_tm_unused
   without --pack-targets: --split turns the packing off, and the --lat split never uploads them (upload_slab, the non-latent split, does);
   UFSM_TM_SKIP4=0 keeps them (3 B per voxel per slot, 3.2 GB at P 1024) */
/* --plane-bank 1 (default; sample.h plane_bank): a slot's label planes shared by role, the all-unknown roles of a window on one 255 plane;
   B 1 without replays (sampler_start decides) */
static int plane_bank_want(void) { return !getenv("UFSM_PLANE_BANK") || ufsm_env_on("UFSM_PLANE_BANK"); }
static int tm_slot_skip4(int split) { return !g_pack && (!split || g_lsplit) && (!getenv("UFSM_TM_SKIP4") || ufsm_env_on("UFSM_TM_SKIP4")); }
static int pm_used(void) { return g_unwrap && (!g_unwrap2 || g_pap_head); }
/* the task / heads signature (header "heads_sig", 2026-11-20): a resume whose task or heads differ from the checkpoint's is refused, not
   defaulted (a relaunch that lost its HEADS argv restarted a fibre run as the rv task); --resume-heads-change 1 continues on purpose */
static void heads_sig(const char *task, char *sig, size_t n) {
    snprintf(sig, n, "task=%s cout=%d fibdir=%d fibh=%d rv=%d side=%d verso=%d aff=%d pap=%d", task, g_cout, g_fibdir > 0, g_fibh, g_rv, g_side, g_verso, g_aff, g_pap_head);
}
static int heads_check(const char *resume, const char *sig, int allow) {   /* 0 continue, 2 refuse; checkpoints without the key: 0 */
    char *h = checkpoint_header_line(resume); const char *q = h ? strstr(h, "\"heads_sig\":\"") : nullptr; int rc = 0;
    if (q) { q += 13; const char *e = strchr(q, '"'); const size_t L = e ? (size_t)(e - q) : 0;
        if (e && (L != strlen(sig) || strncmp(q, sig, L))) {
            if (!allow) { fprintf(stderr, "resume: the task / heads differ from the checkpoint's:\n  checkpoint: %.*s\n  this run:   %s\n"
                                          "refusing (a relaunch with the wrong argv?); --resume-heads-change 1 continues on purpose\n", (int)L, q, sig); rc = 2; }
            else fprintf(stderr, "DEFAULTED: --resume-heads-change 1: the heads change from \"%.*s\" to \"%s\"\n", (int)L, q, sig); } }
    free(h); return rc;
}
/* one label kind of a batch (nn_label_warp's: 0 packed targets / mask, 1 phase, 2 winding mod 4 + component) into da (db): --gpu-aug 2
   batches (batch.ct8) carry source-grid labels for windows with a warped radial record, warped on the device (rad: the records' device
   copy, uploaded first by ct_upload); the rest are copies */
static int lz_range(int P, int *z0, int *nz) { const int s = split_side(); if (!g_lsplit || s < 0) return 0; *z0 = split_z0(s, P); *nz = g_Pz; return 1; }
static void lab_upload(int kind, const batch *b, uint8_t *da, uint8_t *db, const uint8_t *ha, const uint8_t *hb, const void *rad, int B, int P, int async) {
    void (*cp)(void *, const void *, size_t) = async ? nn_h2d_copy_stream : nn_h2d;
    const size_t p3 = (size_t)g_Pz * P * P;
    int z0, nz;
    if (b->ct8 && lz_range(P, &z0, &nz)) {   /* --split z, --gpu-aug batches (B 1, inside a split_run job): this half's planes [z0, z0 + nz) of the window,
                                               from the source planes [s0, s1) its warp / symmetry reads; the bytes are the whole-window builders' planes */
        const size_t P2 = (size_t)P * P; int32_t h[8]; memcpy(h, b->rad, sizeof h);
        const int warped = h[6] & 1, ident = (h[5] & 0x73f) == (0 | 1 << 2 | 2 << 4); int s0, s1; nn_aug_src_range(b->rad, P, z0, nz, &s0, &s1);
        const float *cs, *sn; sample_phase_cssn(&cs, &sn);
        if (kind == 0) { fprintf(stderr, "split: packed targets (--pack-targets) under --gpu-aug are not split\n"); abort(); }
        if (b->w4r && (kind == 1 || kind == 2)) {
            if (kind == 2) nn_w4runs_label_z(b->side, (const w4runs *)b->w4r, rad, warped, h[5], P, z0, nz, s0, s1, da, db, cs, sn, async);
            else if (warped) nn_label_warp_z(1, b->side, nullptr, rad, P, z0, nz, s0, s1, da, nullptr, cs, sn, async);
            else if (ident) nn_lw_h2d(da, nullptr, b->side + (size_t)z0 * P2, nullptr, (size_t)nz * P2, async);
            else nn_label_sym_z(b->side, h[5], P, z0, nz, s0, s1, da, async);
            return;
        }
        if (kind == 3 && b->inkb && ha == b->ink) { nn_ink_bits_z(b->ct8, b->inkb, b->ink_it[0], rad, warped, h[5], P, z0, nz, s0, s1, da, async); return; }
        if (g_gpu_aug == 2 && warped) { nn_label_warp_z(kind, ha, hb, rad, P, z0, nz, s0, s1, da, db, cs, sn, async); return; }
        nn_lw_h2d(da, db, ha + (size_t)z0 * P2, db ? hb + (size_t)z0 * P2 : nullptr, (size_t)nz * P2, async);
        return;
    }
    if (b->w4r && (kind == 1 || kind == 2)) {   /* --gpu-aug 3 runs slots: the phase on the source grid, the winding rebuilt from it on the device */
        const float *cs, *sn; sample_phase_cssn(&cs, &sn);
        for (int s = 0; s < B; s++) {
            int32_t h[8]; memcpy(h, (const char *)b->rad + (size_t)s * NN_RAD_REC(g_Pw), sizeof h);
            const void *rd = (const char *)rad + (size_t)s * NN_RAD_REC(g_Pw); const uint8_t *sd = b->side + (size_t)s * p3;
            if (kind == 2) nn_w4runs_label(sd, (const w4runs *)b->w4r + s, rd, h[6] & 1, h[5], P, da + (size_t)s * p3, db + (size_t)s * p3, cs, sn, async);
            else if (h[6] & 1) nn_label_warp(1, sd, nullptr, rd, P, da + (size_t)s * p3, nullptr, cs, sn, async);
            else if ((h[5] & 0x73f) == (0 | 1 << 2 | 2 << 4)) cp(da + (size_t)s * p3, sd, p3);   /* (the identity) */
            else nn_label_sym(sd, h[5], P, da + (size_t)s * p3, async);
        }
        return;
    }
    if (kind == 3 && b->inkb && ha == b->ink) {   /* --rv ink bits (the papyrus plane is batch.ink): the plane built on the device from ct8 + the known bits, then its warp / symmetry */
        for (int s = 0; s < B; s++) {
            int32_t h[8]; memcpy(h, (const char *)b->rad + (size_t)s * NN_RAD_REC(g_Pw), sizeof h);
            nn_ink_bits(b->ct8 + (size_t)s * p3, b->inkb + (size_t)s * p3 / 8, b->ink_it[s], (const char *)rad + (size_t)s * NN_RAD_REC(g_Pw), h[6] & 1, h[5], P, da + (size_t)s * p3, async);
        }
        return;
    }
    if (g_gpu_aug != 2 || !b->ct8) { cp(da, ha, (size_t)B * p3); if (db) cp(db, hb, (size_t)B * p3); return; }
    const float *cs, *sn; sample_phase_cssn(&cs, &sn);
    for (int s = 0; s < B; s++) {
        int32_t h[8]; memcpy(h, (const char *)b->rad + (size_t)s * NN_RAD_REC(g_Pw), sizeof h);
        if (h[6] & 1) nn_label_warp(kind, ha + (size_t)s * p3, hb ? hb + (size_t)s * p3 : nullptr, (const char *)rad + (size_t)s * NN_RAD_REC(g_Pw), P,
                                    da + (size_t)s * p3, db ? db + (size_t)s * p3 : nullptr, cs, sn, async);
        else { cp(da + (size_t)s * p3, ha + (size_t)s * p3, p3); if (db) cp(db + (size_t)s * p3, hb + (size_t)s * p3, p3); }
    }
}
/* g_lstream: a batch's label planes through the device (warped there as usual, scratch = the batch's input buffer xb[i], 2 p3 bytes,
   written before its CT channel) into the pinned host planes d->hl; head_slab_pass uploads each slab's planes. Same stream order as
   the device planes they replace. */
static int lab_early(const gpu_state *d) { return d->lsc != nullptr || d->lchunk; }
/* lab_stream's chunk sink (lchunk): label plane k's chunk at byte offset off (of this side's plane) to where LKEEP sends a whole plane */
typedef struct { gpu_state *d; int k[2]; } lsink_ctx;
static void lsink_flush(void *p, int plane, const uint8_t *c, size_t off, size_t n) {
    const lsink_ctx *x = p; gpu_state *d = x->d; const int k = x->k[plane];
    if (k < 0) return;
    if (d->ldev[k]) nn_lab_pack(1, c, d->ldev[k] + off * d->ldbits[k] / 8, n, d->ldbits[k]);   /* (off: a multiple of 8 voxels) */
    else nn_d2h_copy_stream(d->lbh[k] + off, c, n);
}
static void lab_stream(gpu_state *d, const batch *b, int i, const void *rad, int B, int P, int async) {
    const size_t p3 = (size_t)g_Pz * P * P; uint8_t *s = (uint8_t *)d->xb[i], *s2 = s + p3;
    if (lab_early(d) && async) { s = (uint8_t *)d->hs_lg; s2 = d->lsc; }   /* (lab_early: out of the input buffer, so the CT can go first) */
    void (*dh)(void *, const void *, size_t) = async ? nn_d2h_copy_stream : nn_d2h;
    nn_aug_stage_reset();
    /* experiment UFSM_LAB_QBITS=n (4 / 6): the training batches' phase and winding planes at 2^n levels (asynchronous uploads only: validation
       uploads synchronously and keeps its bytes), to measure what a narrower device plane would cost; UFSM_LAB_QPLANES: 1 phase, 2 winding, 3 both */
    static int qb = -1, qp = 3; if (qb < 0) { qb = getenv("UFSM_LAB_QBITS") ? atoi(getenv("UFSM_LAB_QBITS")) : 0; if (getenv("UFSM_LAB_QPLANES")) qp = atoi(getenv("UFSM_LAB_QPLANES")); }
#define LKEEP(k, src) do { if (qb > 0 && qb < 8 && async && (k) < 2 && (qp >> (k) & 1)) nn_lab_quant(1, (src), p3, qb); if (d->ldev[k]) nn_lab_pack(async ? 1 : 0, (src), d->ldev[k], p3, d->ldbits[k]); else dh(d->lbh[k], (src), p3); } while (0)   /* to the device plane (packed), or back to the host */
    /* a plane kept on the device as bytes is built in place (no scratch copy); LDIR: its destination */
#define LDIR(k, src) (d->ldev[k] && d->ldbits[k] == 8 && B == 1 && !(qb > 0 && qb < 8 && async && (k) < 2 && (qp >> (k) & 1)) ? d->ldev[k] : (src))
    if (d->lchunk && async) {   /* (--split z: the planes in chunks of up to 64 planes through hs_lg, each chunk on to the host / the packed device plane) */
        const size_t P2 = (size_t)P * P, np = d->hs_lg_bytes / 2 / P2, cn = (np < 64 ? np : 64) * P2; lsink_ctx x = {d, {-1, -1}};
        nn_lw_sink((uint8_t *)d->hs_lg, (uint8_t *)d->hs_lg + cn, cn, lsink_flush, &x);
        if (g_side) { x.k[0] = 0; x.k[1] = -1; lab_upload(1, b, s, nullptr, b->side, nullptr, rad, B, P, async); }
        if (g_unwrap2) { x.k[0] = 1; x.k[1] = 2; lab_upload(2, b, s, s, b->w4, b->wcomp, rad, B, P, async); }   /* (any non-null second plane: the sink writes cb) */
        for (int j = 0; j < g_naux; j++) { x.k[0] = 3 + j; x.k[1] = -1; lab_upload(3, b, s, nullptr, AUXH(b, j), nullptr, rad, B, P, async); }
        nn_lw_sink(nullptr, nullptr, 0, nullptr, nullptr);
        return;
    }
    if (g_side) { uint8_t *t0 = LDIR(0, s); lab_upload(1, b, t0, nullptr, b->side, nullptr, rad, B, P, async); nn_ptick_fine("    x side build"); if (t0 == s) LKEEP(0, s); nn_ptick_fine("    x side d2h"); }
    if (g_unwrap2) { uint8_t *t1 = LDIR(1, s), *t2 = LDIR(2, s2); lab_upload(2, b, t1, t2, b->w4, b->wcomp, rad, B, P, async); nn_ptick_fine("    x w4 build"); if (t1 == s) LKEEP(1, s); if (t2 == s2) LKEEP(2, s2); nn_ptick_fine("    x w4 d2h (2 planes)"); }
#undef LDIR
    for (int j = 0; j < g_naux; j++) { lab_upload(3, b, s, nullptr, AUXH(b, j), nullptr, rad, B, P, async); nn_ptick_fine("    x ink build"); LKEEP(3 + j, s); nn_ptick_fine("    x ink d2h"); }
#undef LKEEP
}
/* --lat-direct-p: the direct windows of batch b (sample.h batch.latd) into buffer i: their packed streams to the device (async: the copy
   stream; the host part is pageable, staged before the call returns), refs / codec / z-score kept on the host for lat_hook */
static void lat_take(gpu_state *d, const batch *b, int i, int B, int async) {
    for (int s = 0; s < B && s < 8; s++) {
        typeof(d->latd[0][0]) *q = &d->latd[i][s]; q->on = b->latd && b->latd[s];
        if (!q->on) continue;
        if (q->cap < b->lvn[s] + 64) { nn_free(q->dev); q->cap = b->lvn[s] + b->lvn[s] / 4 + 64; q->dev = nn_malloc(q->cap); }
        if (q->rcap < b->nlvr[s]) { free(q->refs); q->rcap = b->nlvr[s] + 16; q->refs = malloc((size_t)q->rcap * sizeof *q->refs); if (!q->refs) abort(); }
        const uint8_t *hs = b->lvc + (size_t)s * b->lvcap;
        if (b->lvn[s]) { if (async) nn_h2d_copy_stream(q->dev, hs, b->lvn[s]); else nn_h2d(q->dev, hs, b->lvn[s]); }
        memcpy(q->refs, (const lv_chunk_ref *)b->lvr + (size_t)s * b->lvmax, (size_t)b->nlvr[s] * sizeof *q->refs);
        q->nref = b->nlvr[s]; q->n = b->lvn[s]; q->lz = b->lvz[s];
        const scan_ct_rec *g = (const scan_ct_rec *)b->aug + s; q->mean = g->fmean; q->isd = g->fisd;   /* (the window z-score the device CT channel uses: aug_norm_k's) */
    }
}
static nn_lv *lat_codec(gpu_state *d, const lv_codec *lc, int C) {   /* the codec's device copy (its basis checked against the network's once) */
    for (int k = 0; k < d->nlvk; k++) if (d->lvk[k].lc == lc) return d->lvk[k].L;
    const float *hb = unet_lat_basis_host(d->u); double err = 0;
    if (lc->C < C) { fprintf(stderr, "--lat-direct-p: a latvol store with %d channels, the network reads %d\n", lc->C, C); abort(); }
    for (int c = 0; c < C; c++) for (int k = 0; k < 64; k++) err = fmax(err, fabs((double)lc->basis[c][k] - hb[c * 64 + k]));
    if (err > 1e-4) { fprintf(stderr, "--lat-direct-p: the latvol store's transform is not the network's (max row difference %.3g): its cells mean another input\n", err); abort(); }
    if (d->nlvk == 16) { fprintf(stderr, "--lat-direct-p: more than 16 latvol arrays\n"); abort(); }
    nn_lv *L = nn_latvol_create(lc->dt, lc->ntab, lc->map, &lc->bi[0][0], lc->C, lc->step_raw);
    d->lvk[d->nlvk].lc = lc; d->lvk[d->nlvk++].L = L; return L;
}
/* unet_set_input_hook: the rows of the direct windows of the current buffer from their stored cells, decoded in z slabs of 32 cells
   (nn_latvol_decode of the streams that meet the slab: their first cells shifted into it) */
static void lat_hook(void *ctx, void *xin, shape5 xs, const void *ct16, const void *rad, const float *gain_d, int C) {
    gpu_state *d = ctx; const int SZ = 32, stride = C + 1;
    static int off = -1; if (off < 0) off = ufsm_env_on("UFSM_LAT_DIRECT_OFF");   /* (tests: the same unaugmented windows with the input from their rebuilt CT) */
    if (off) return;
    for (int s = 0; s < xs.n && s < 8; s++) {
        typeof(d->latd[0][0]) *q = &d->latd[d->cur][s]; if (!q->on) continue;
        const lv_codec *lc = z3_latvol(q->lz); nn_lv *L = lat_codec(d, lc, C);
        const size_t need = (size_t)SZ * xs.h * xs.w * stride;
        if (d->latc_cap < need) { nn_free(d->latc); d->latc = nn_malloc(need); d->latc_cap = need; }
        if (d->latr_cap < q->nref) { free(d->latr); d->latr_cap = q->nref + 16; d->latr = malloc((size_t)d->latr_cap * sizeof *d->latr); if (!d->latr) abort(); }
        for (int z0 = 0; z0 < xs.d; z0 += SZ) {
            const int nz = xs.d - z0 < SZ ? xs.d - z0 : SZ; int nr = 0;
            for (int k = 0; k < q->nref; k++) { lv_chunk_ref r = q->refs[k]; if (r.cz + 32 <= z0 || r.cz >= z0 + nz) continue; r.cz -= z0; d->latr[nr++] = r; }
            if (!nr) nn_zero(d->latc, (size_t)nz * xs.h * xs.w * stride);
            else if (nn_latvol_decode(L, q->dev, d->latr, nr, nz, xs.h, xs.w, stride, d->latc)) { fprintf(stderr, "--lat-direct-p: a corrupt latvol stream\n"); abort(); }
            nn_input_latq(ct16, xs, rad, s, z0, nz, d->latc, stride, gain_d, C, lc->step_raw, q->mean, q->isd, xin);
        }
        d->latd_n++;
    }
}
/* the input channel(s) and radial records of a batch into the device buffers x / rad (async: on the copy stream). --gpu-aug batches
   (batch.ct8): the records first, then each window's CT channel built on the device from its bytes (nn_aug_ct) */
static int g_split_same;   /* --split z on one device (--gpus d,d: tests) */
static void zc_xchg(void *ctx, int peer, const void *send_d, size_t ns, void *recv_d, size_t nr, void *stream) { (void)ctx; (void)peer; split_xchg(send_d, ns, recv_d, nr, stream); }
static void zc_sum(void *ctx, void *d, int n, int type, void *stream) { (void)ctx; split_sum(d, n, type, stream); }
static void ct_upload(const batch *b, void *x, void *rad, int B, int P, int async) {
    const size_t p3 = (size_t)g_Pz * P * P;
    if (b->auxc && rad) { void *ad = (char *)rad + aux_off(B); if (async) nn_h2d_copy_stream(ad, b->auxc, aux_dev_bytes(B)); else nn_h2d(ad, b->auxc, aux_dev_bytes(B)); }   /* (--aux-input boxes) */
    if (b->ct8) {
        if (async) nn_h2d_copy_stream(rad, b->rad, rad_bytes(B)); else nn_h2d(rad, b->rad, rad_bytes(B));
        int z0, nz;
        if (lz_range(P, &z0, &nz)) {   /* --split z: this half's planes; the scanner ops exchange halos / carries / statistics through split.c */
            const int r = split_side();
            const nn_zcomm zc = {nullptr, r, 2, g_split_same ? r : 0, split_z0(1 - r, P), g_Pz, nullptr, zc_xchg, zc_sum};
            nn_aug_set_fourier(b->four); nn_aug_ct_z(b->ct8, (const scan_ct_rec *)b->aug, b->rad, rad, P, z0, nz, x, &zc, async);
            return;
        }
        for (int s = 0; s < B; s++) nn_aug_set_fourier(b->four ? (const scan_four *)b->four + s : nullptr), nn_aug_ct(b->ct8 + (size_t)s * p3, (const scan_ct_rec *)b->aug + s, (const char *)rad + (size_t)s * NN_RAD_REC(g_Pw), P, (char *)x + (size_t)s * p3 * xbytes(), async);
        return;
    }
    if (async) nn_h2d_copy_stream(x, bx(b), (size_t)B * g_xs * p3 * xbytes()); else nn_h2d(x, bx(b), (size_t)B * g_xs * p3 * xbytes());
    if (g_gpu_in) { if (async) nn_h2d_copy_stream(rad, b->rad, rad_bytes(B)); else nn_h2d(rad, b->rad, rad_bytes(B)); }
}
/* g_xslab: the batch scratch the input goes into (lean 2: the head of [head | tail] in gout[0], else gout[0]); ct_upload through it keeps the
   window's scanned bytes for the slabs (nn_aug_keep) and stops on a moved buffer (a rebuild) or a host-built input (no source bytes to keep) */
static void *xsl_scratch(gpu_state *d) { const size_t n = (size_t)g_Pz * d->hs_P * d->hs_P * 2; return unet_lean_nob(d->u) ? unet_batch_scratch(d->u, n, 0) : unet_grad_scratch(d->u, n); }
static void ct_upload_d(gpu_state *d, const batch *b, void *x, void *rad, int B, int P, int async) {
    if (d->xsl_on && (xsl_scratch(d) != d->xsl_at || x != d->xsl_at)) { fprintf(stderr, "UFSM_LAT_XSLAB: the level-0 gradient buffer moved (a network rebuild)\n"); exit(1); }
    d->xsl_raw = !b->ct8;   /* (a host-built input, validation's: no bytes to keep; its slabs read the whole channel, which no backward overwrites) */
    nn_aug_keep_set(d->xsl_on ? &d->xk : nullptr); ct_upload(b, x, rad, B, P, async); nn_aug_keep_set(nullptr);
    if (d->xsl_on && b->ct8 && !strcmp(getenv("UFSM_LAT_XSLAB"), "check")) {   /* (tests: the whole channel as uploaded, for the slabs' comparison) */
        const size_t n = (size_t)g_Pz * P * P * 2; if (!d->xchk) d->xchk = nn_malloc(n); nn_sync(); nn_d2d(d->xchk, x, n); nn_sync(); }
}
/* diagnostic UFSM_DUMP_WIN=PREFIX (with UFSM_SYNC_UPLOAD=1 and --gpu-input 0, cubes): the first UFSM_DUMP_N (8) host windows as
   PREFIX-NN.jpg, rows z-mid / y-mid / x-mid, columns CT channel | phase hue over the CT (a host ink plane instead: the ink target, red =
   ink, blue tint = known no ink) | winding mod 4 hue over the CT (unknown: CT only) */
int jpeg_write_rgb(const char *path, int w, int h, const uint8_t *rgb, int quality);   /* (imgops.h) */
static int g_dump_nd;   /* mgpu: guarded (g_dump_mu: one numbering, the GPUs' threads share the PREFIX-NN names) */
static pthread_mutex_t g_dump_mu = PTHREAD_MUTEX_INITIALIZER;   /* mgpu: guarded */
static void dump_win_(const batch *b, int B, int P);
static void dump_win(const batch *b, int B, int P) { if (!getenv("UFSM_DUMP_WIN")) return; pthread_mutex_lock(&g_dump_mu); dump_win_(b, B, P); pthread_mutex_unlock(&g_dump_mu); }
static void dump_win_(const batch *b, int B, int P) {
    int nd = g_dump_nd;
    const char *pre = getenv("UFSM_DUMP_WIN"); const int N = getenv("UFSM_DUMP_N") ? atoi(getenv("UFSM_DUMP_N")) : 8;
    if (!pre || nd >= N || g_Pz != P || !b->x16 || !g_xfmt) return;
    const size_t p3 = (size_t)P * P * P;
    uint8_t *img = malloc((size_t)9 * P * P * 3); if (!img) return;
    for (int s = 0; s < B && nd < N; s++, nd++) {
        const uint16_t *x = b->x16 + (size_t)s * g_xs * p3;
        for (int row = 0; row < 3 * P; row++) {
            const int a = row % P, pl = row / P;
            for (int c = 0; c < 3; c++) for (int k = 0; k < P; k++) {
                const size_t vi = pl == 0 ? ((size_t)(P / 2) * P + a) * P + k : pl == 1 ? ((size_t)a * P + P / 2) * P + k : ((size_t)a * P + k) * P + P / 2;   /* z-mid (y = a), y-mid (z = a), x-mid (z = a, y = k) */
                float v; if (g_xfmt == 1) { _Float16 h; memcpy(&h, x + vi, 2); v = (float)h; } else { uint32_t u = (uint32_t)x[vi] << 16; memcpy(&v, &u, 4); }
                const int g = (int)(128 + 40 * v), gc = g < 0 ? 0 : g > 255 ? 255 : g;
                uint8_t *o = img + ((size_t)row * 3 * P + (size_t)c * P + k) * 3; o[0] = o[1] = o[2] = (uint8_t)gc;
                const uint8_t *L = c == 1 ? (b->ink ? b->ink : b->side) : c == 2 ? b->w4 : nullptr;
                if (c == 1 && b->ink) {   /* the ink target (prob254, 255 unknown): red with its probability, known no-ink blue-tinted */
                    const int v = b->ink[(size_t)s * p3 + vi];
                    if (v < 255) { o[0] = (uint8_t)(gc / 2 + v / 2); o[1] = (uint8_t)(gc / 2); o[2] = (uint8_t)(gc / 2 + (254 - v) / 4); }
                    continue;
                }
                if (L && L[(size_t)s * p3 + vi] < 252) {
                    const double h = L[(size_t)s * p3 + vi] / 252.0 * (c == 2 ? 4 : 1);   /* (w4: 63 codes a turn: the hue cycles every turn) */
                    const double cr[3] = {.5 + .5 * cos(2 * M_PI * h), .5 + .5 * cos(2 * M_PI * (h - 1. / 3)), .5 + .5 * cos(2 * M_PI * (h - 2. / 3))};
                    for (int d = 0; d < 3; d++) o[d] = (uint8_t)((gc + 255 * cr[d]) / 2);
                }
            }
        }
        char path[1100]; snprintf(path, sizeof path, "%s-%02d.jpg", pre, nd);
        if (jpeg_write_rgb(path, 3 * P, 3 * P, img, 88)) fprintf(stderr, "cannot write %s\n", path);
        else fprintf(stderr, "dumped window %s (source %d, corner %lld %lld %lld)\n", path, b->src ? b->src[s] : -1,
                     b->corner ? (long long)b->corner[s][0] : -1LL, b->corner ? (long long)b->corner[s][1] : -1LL, b->corner ? (long long)b->corner[s][2] : -1LL);
    }
    g_dump_nd = nd; free(img);
}
/* --ink-mil device bytes: the rays (2 buffers), the accumulator, and inkmil's backward (8 corner pairs per sample: keys / values twice, 24 B,
   the radix sort's temp ~ the same, the per-ray loss) */
static size_t mil_bytes(void) { const size_t n = (size_t)g_mil_max * ink_mil_samples(g_mil_R, g_mil_step); return 2 * (size_t)g_mil_max * sizeof(inkray) + n * 4 + n * 8 * 48 + (size_t)g_mil_max * 8 + ((size_t)16 << 20); }
static void *isf_build_th(void *a) {   /* --ink-surf: one window's patch (mil_take) */
    isf_job *J = a; const double t0 = now();
    J->rc = isf_win_build(J->w, J->src, J->na, g_isf_P, g_isf_step, 2 * g_isf_k + 1, 1.f, J->D, J->H, J->W, J->aug, J->soft, g_isf_pvox);
    J->ms = 1e3 * (now() - t0); return nullptr;
}
static void isf_resolve(gpu_state *d) {   /* --ink-surf: the launched head step's loss / AUC and isf_got (waits for its logits; a no-op without one pending) */
    if (!d->isf_on || !d->isf.pend) return;
    const double l = isf_dev_result(&d->isf, &d->isfw[d->isf_cur], &d->isf_auc);
    d->isf_got = l >= 0 && d->isf_tr; d->isf_l = l;
}
static void isf_join(gpu_state *d, int i) {   /* buffer i's patch build done (a no-op without one in flight) */
    if (!d->isf_thon[i]) return;
    pthread_join(d->isf_th[i], nullptr); d->isf_thon[i] = 0;
    if (d->isfj[i].rc) { fprintf(stderr, "ink surf: the patch build failed (host memory)\n"); exit(1); }
}
static void mil_take(gpu_state *d, const batch *b, int i, int copy_stream) {   /* --ink-mil: buffer i's rays (the batch's host list, copied in stream order) */
    if (!g_mil) return;
    const inkray *src = b->mil && b->nmil && b->mil[0] ? (const inkray *)b->mil[0] : nullptr; int n = src ? (b->nmil[0] < g_mil_max ? b->nmil[0] : g_mil_max) : 0;
    const int so = src_surf_only(b->src ? b->src[0] : -1);   /* (a "surf_only" source, S3 teacher maps: soft patch labels, no MIL rays) */
    if (g_isf) {   /* --ink-surf: the patch from every ray; the MIL its own rays (mode 1: the faceless ones), evenly thinned to the cap */
        const int na = src ? b->nmil[0] : 0;
        unsigned aug = 0; if (g_isf_aug) { uint64_t h = (g_seed + 0x9E3779B97F4A7C15ull * (uint64_t)++d->isf_nwin) ^ 0xD1B54A32D192ED03ull; h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32; aug = (unsigned)(h & 15); }
        /* the patch build (isf_win_build: 30-120 ms of host work, the CSR lists' sort) on a helper thread: it overlaps the step this
           prefetch runs beside; isf_join(d, i) waits for it before buffer i's step reads the patch or the next build reuses it (inkperf
           2026-11-21; the same aug bits, drawn here in window order). The synchronous upload path builds in place. */
        isf_join(d, i);
        isf_job *J = &d->isfj[i]; *J = (isf_job){.w = &d->isfw[i], .src = src, .na = na, .D = g_Pz, .H = d->hs_P, .W = d->hs_P, .aug = aug, .soft = so};
        if (copy_stream && !pthread_create(&d->isf_th[i], nullptr, isf_build_th, J)) d->isf_thon[i] = 1; else isf_build_th(J);
        if (!d->isf_thon[i] && J->rc) { fprintf(stderr, "ink surf: the patch build failed (host memory)\n"); exit(1); }
        if (d->isf_mrc[i] < (size_t)na) { free(d->isf_mr[i]); d->isf_mrc[i] = (size_t)na; d->isf_mr[i] = malloc((size_t)na * sizeof(inkray) + 1); if (!d->isf_mr[i]) { fprintf(stderr, "ink surf: out of host memory\n"); exit(1); } }
        inkray *mr = d->isf_mr[i]; int m = 0; for (int k = 0; k < na && !so; k++) if (g_mil_mode == 0 || src[k].pad) mr[m++] = src[k];   /* (per buffer: an async copy may still read the other) */
        if (m > g_mil_max) { for (int k = 0; k < g_mil_max; k++) mr[k] = mr[(size_t)k * m / g_mil_max]; m = g_mil_max; }
        src = mr; n = m;
    }
    if (so) n = 0;
    /* the copy stream (upload_async) waits for the step that last read buffer i (two back). It used to copy at once, before upload_async's
       waits, and lean modes shared one ray buffer: the next window's rays landed under the current step's backward slabs (try6 P 512
       DP 2026-11-14: "a slab's pairs exceeded its plane bound", and with UFSM_MIL_ASYNC=0 a MIL gradient from the wrong rays, silently) */
    if (n && copy_stream) nn_stream_wait(copy_stream, d->ev_done[i]);
    d->miln[i] = n; if (n) nn_h2d_stream(copy_stream, d->milr[i], src, (size_t)n * sizeof(inkray));
    if (n && ufsm_env_on("UFSM_MIL_CHECK")) { free(d->milh[i]); d->milh[i] = malloc((size_t)n * sizeof(inkray)); if (d->milh[i]) memcpy(d->milh[i], src, (size_t)n * sizeof(inkray)); }   /* (the check's host copy) */
}
/* g_lsplit: this GPU's half of a sampler window as a window of its own (depth g_Pz = g_Dl): every per-voxel plane from plane split_z0, the
   radial record with word 7 = that plane (the window depth stays the record's: the radial channels of the global voxel, nn.h NN_RAD_REC).
   B 1 (checked at startup). The record copy is per buffer: the upload of buffer i reads it asynchronously */
static const batch *batch_view(batch *v, const batch *b, gpu_state *d, int i, int P) {
    if (!g_lsplit || d->side < 0) return b;
    *v = *b;
    const size_t o = (size_t)split_z0(d->side, P) * P * P;
#define BV(f) do { if (b->f) v->f = b->f + o; } while (0)
    if (b->x16) v->x16 = b->x16 + o;   /* (the device-built input: one channel per sample) */
    if (b->x) v->x = b->x + o;
    if (!b->ct8) {   /* (--gpu-aug batches: the label planes stay the whole window's, source grid or not; lab_upload builds this half's range) */
        BV(t); BV(m); BV(band); BV(side); BV(pm); BV(wind); BV(pap); BV(w4); BV(wcomp); BV(ink); BV(tm);
        for (int j = 0; j < 4; j++) if (b->aux[j]) v->aux[j] = b->aux[j] + o;
    }
#undef BV
    if (b->rad) {
        if (!d->radv[i]) d->radv[i] = nn_host_alloc(NN_RAD_REC(g_Pw));
        memcpy(d->radv[i], b->rad, NN_RAD_REC(g_Pw)); const int32_t z7 = (int32_t)(o / ((size_t)P * P)); memcpy((char *)d->radv[i] + 28, &z7, 4);
        v->rad = d->radv[i];
    }
    return v;
}
static void upload(gpu_state *d, const batch *b, int B, int P) {
    batch bview_; b = batch_view(&bview_, b, d, d->cur, P);
    dump_win(b, B, P);
    nn_aug_stage_reset();   /* (the label / CT staging buffer holds nothing of this batch yet; the sampler reuses its host planes) */
    if (d->upsplit || d->hsplit || d->lchunk) { nn_event_sync(d->ev_up[d->cur]); nn_event_sync(d->ev_lab[d->cur]); }   /* (an asynchronous head / tail into the same buffer may still be in flight; lab_early: its label warp in hs_lg) */
    d->sheet=b->sheet?b->sheet[0]:nullptr;
    d->um = d->umb[d->cur] = b->um ? b->um[0] : 0.f; d->umd = d->umdb[d->cur] = batch_umd(b, d->um); d->skthr[d->cur] = skip_thr_of(b);
    if (b->corner && b->level) { memcpy(d->cornb[d->cur], b->corner[0], sizeof d->cornb[0]); d->lvlb[d->cur] = b->level[0]; }   /* validation copies carry none */
    d->srcb[d->cur] = b->src ? b->src[0] : -1; mil_take(d, b, d->cur, 0);
    axr_take(d, b, d->cur, B, P); if (g_restore || (d->side >= 0 && !g_split_top)) d->axv[d->cur] = 0; axr_set(d, d->cur); chain_take(d, b, d->cur, B); view_take(d, b, d->cur, B, 0);
    if (g_restore) { restore_upload(d, b, d->cur, B, P, 0); return; }
    if (d->side >= 0 && !g_lsplit) { upload_slab(d, b, d->cur, B, P, 0); return; }
    size_t p3 = (size_t)g_Pz * P * P;
    nn_ptick("loader wait + host");   /* (UFSM_PTICK with UFSM_SYNC_UPLOAD=1: the upload's phases) */
    if (g_lstream) { if (b->ct8) nn_h2d(d->rad, b->rad, rad_bytes(B)); lab_stream(d, b, d->cur, d->rad, B, P, 0); }   /* (before the input: its buffer is the scratch) */
    nn_ptick("label upload + warp + d2h");
    ct_upload_d(d, b, d->x, d->rad, B, P, 0); if (g_lat_dp > 0) lat_take(d, b, d->cur, B, 0); ssl2_upload(d, b, d->cur, P, 0);
    nn_ptick("CT upload + gpu-aug");
    if (g_tm_unused) {}
    else if (g_pack) { lab_upload(0, b, d->m, lw_pm(b) ? d->pm : nullptr, b->tm, b->pm, d->rad, B, P, 0); if (!g_pkf) nn_unpack_tm(d->t, d->m, B, p3, 0); }   /* (--pack-targets excludes --heads; the
                                                                                                       direct pack loss reads the codes) */
    else {
        if (!g_heads) nn_h2d(d->t, b->t, (size_t)B * NCH * p3);
        else for (int r = 0; r < B * NCH; r++) nn_h2d(d->t + (size_t)trow(b, r) * p3, b->t + (size_t)r * p3, p3);
        nn_h2d(d->m, b->m, (size_t)B * p3);
    }
    nn_h2d(d->w, trow_w(b, B, d->hwh[d->cur]), (size_t)B * g_tc);
    if (g_aff) nn_h2d(d->band, b->band, (size_t)B * p3);
    if (g_side && !g_single && (!g_lstream || g_lcheck)) lab_upload(1, b, d->sdb, nullptr, b->side, nullptr, d->rad, B, P, 0);
    if (pm_used() && !lw_pm(b)) nn_h2d(d->pm, b->pm, (size_t)B * p3);   /* (lw_pm: with the packed targets; unwrap2: no ink plane read) */
    if (g_cond) nn_h2d(d->wd, b->wind, (size_t)B * p3);
    if (g_unwrap2 && !g_single && (!g_lstream || g_lcheck)) lab_upload(2, b, d->w4, d->wc, b->w4, b->wcomp, d->rad, B, P, 0);
    if (!g_lstream || g_lcheck) for (int j = 0; j < g_naux; j++) lab_upload(3, b, d->aux[j], nullptr, AUXH(b, j), nullptr, d->rad, B, P, 0);
    if (g_distill) { nn_h2d(d->embt, emb_host(b), g_distill_n); wpt_take(d, d->cur, b); }
    if (g_cnd) nn_h2d(d->cndt, cnd_host(b), g_cnd_n);
    if (g_pap_head) nn_h2d(d->pap, b->pap, (size_t)B * p3);
    if (b->ct8) nn_sync();   /* (--gpu-aug: nn_aug_ct / nn_label_warp copy from the pinned batch asynchronously; the caller may release it now) */
    nn_ptick("other uploads");
}
/* asynchronous upload of a pinned sampler batch into buffer i on the copy stream, after the compute that last used it */
static void upload_async(gpu_state *d, const batch *b, int i, int B, int P) {
    batch bview_; b = batch_view(&bview_, b, d, i, P);
    nn_aug_stage_reset();
    d->sheet=b->sheet?b->sheet[0]:nullptr;
    d->umb[i] = b->um ? b->um[0] : 0.f; d->umdb[i] = batch_umd(b, d->umb[i]); d->skthr[i] = skip_thr_of(b);
    if (b->corner && b->level) { memcpy(d->cornb[i], b->corner[0], sizeof d->cornb[0]); d->lvlb[i] = b->level[0]; }
    d->srcb[i] = b->src ? b->src[0] : -1; mil_take(d, b, i, 1);
    axr_take(d, b, i, B, P); if (g_restore || (d->side >= 0 && !g_split_top)) d->axv[i] = 0; chain_take(d, b, i, B); view_take(d, b, i, B, 1);
    size_t p3 = (size_t)g_Pz * P * P;
    if (d->upsplit) {   /* the head now, after the backward's last read of X2 and the records; the tail with upload_tail */
        nn_stream_wait(1, unet_l0_3buf_head_free(d->u));
        ct_upload_d(d, b, d->xb[i], d->radb[i], B, P, 1); if (g_lat_dp > 0) lat_take(d, b, i, B, 1); ssl2_upload(d, b, i, P, 1);
        d->tail_due = b;
        return;
    }
    if (d->hsplit) {   /* the derived-target planes now (read last by this step's head slabs, ev_hs); input and packed targets with upload_tail */
        nn_stream_wait(1, d->ev_hs);
        if (d->xsl_on && !b->ct8) {   /* (g_xslab: this label stream would write into the level-0 gradient buffer during the backward: stop before it) */
            fprintf(stderr, "UFSM_LAT_XSLAB: a training window without its source bytes (a host-built input): run without UFSM_LAT_XSLAB\n"); exit(1); }
        if (!b->ct8 && g_lstream) lab_stream(d, b, i, nullptr, B, P, 1);   /* (--lat: the input buffer is free once the forward has pooled it) */
        if (!b->ct8 && (!g_lstream || g_lcheck)) {   /* (--gpu-aug batches: the label warps read the radial records, which go with the input in the tail) */
            if (g_side) nn_h2d_copy_stream(d->sideb[i], b->side, (size_t)B * p3);
            if (pm_used() && !lw_pm(b)) nn_h2d_copy_stream(d->pmb[i], b->pm, (size_t)B * p3);   /* (unwrap2: no ink plane read) */
            if (g_unwrap2) { nn_h2d_copy_stream(d->w4b[i], b->w4, (size_t)B * p3); nn_h2d_copy_stream(d->wcb[i], b->wcomp, (size_t)B * p3); }
            for (int j = 0; j < g_naux; j++) nn_h2d_copy_stream(d->auxb[j][i], AUXH(b, j), (size_t)B * p3);
        }
        d->tail_due = b;
        return;
    }
    nn_stream_wait(1, d->ev_done[i]);   /* the step two back: this upload overlaps the current step */
    if (d->lean || g_lstream) nn_stream_wait(1, d->ev_done[i ^ 1]);   /* lean: one buffer (inside the gradient buffers), free after the current step.
                                                                          The label stream: one set of host planes (d->lbh), which the current step's head slabs
                                                                          upload from until its gradient pass ends; written earlier (--mem fast: two device
                                                                          buffers, the upload overlapping the step), the step trained on a mix of its own and
                                                                          the next batch's labels (--det 1 runs differed from step 4, 13 outcomes in 14 runs) */
    if (g_restore) restore_upload(d, b, i, B, P, 1);
    else if (d->side >= 0 && !g_lsplit) upload_slab(d, b, i, B, P, 1);
    else {
        if (!d->lsc_tried && d->side >= 0 && g_lsplit) {   /* lab_early under --split z (perf2 2026-11-14): decided at the first upload; no second plane (the desk
                                                              cards have ~0.1 GB free under the forward): the warp's output in chunks through hs_lg */
            d->lsc_tried = 1;
            const size_t P2 = (size_t)P * P;
            d->lchunk = (!getenv("UFSM_LAB_EARLY") || ufsm_env_on("UFSM_LAB_EARLY")) && g_lstream && b->ct8 && B == 1 && d->hs_lg && d->hs_lg_bytes >= 16 * P2
                        && !getenv("UFSM_LAB_QBITS");
            if (d->side <= 0) fprintf(stderr, "label warp: %s (UFSM_LAB_EARLY=0 off)\n", d->lchunk ? "after the input, under the forward (--split z: in chunks through hs_lg)" : "at the step boundary");
        }
        if (g_lstream) { if (b->ct8) nn_h2d_copy_stream(d->radb[i], b->rad, rad_bytes(B)); if (!lab_early(d)) lab_stream(d, b, i, d->radb[i], B, P, 1); }
        ct_upload_d(d, b, d->xb[i], d->radb[i], B, P, 1); if (g_lat_dp > 0) lat_take(d, b, i, B, 1); ssl2_upload(d, b, i, P, 1);
        if (g_tm_unused) {}
        else if (g_pack) { lab_upload(0, b, d->mb[i], lw_pm(b) ? d->pmb[i] : nullptr, b->tm, b->pm, d->radb[i], B, P, 1); if (!g_pkf) nn_unpack_tm(d->tb[i], d->mb[i], B, p3, 1); }   /* (copy stream) */
        else {
            if (!g_heads) nn_h2d_copy_stream(d->tb[i], b->t, (size_t)B * NCH * p3);
            else for (int r = 0; r < B * NCH; r++) nn_h2d_copy_stream(d->tb[i] + (size_t)trow(b, r) * p3, b->t + (size_t)r * p3, p3);
            nn_h2d_copy_stream(d->mb[i], b->m, (size_t)B * p3);
        }
        nn_h2d_copy_stream(d->wb[i], trow_w(b, B, d->hwh[i]), (size_t)B * g_tc);
        if (g_aff) nn_h2d_copy_stream(d->bandb[i], b->band, (size_t)B * p3);
        if (g_side && !g_single && (!g_lstream || g_lcheck)) lab_upload(1, b, d->sideb[i], nullptr, b->side, nullptr, d->radb[i], B, P, 1);
        if (pm_used() && !lw_pm(b)) nn_h2d_copy_stream(d->pmb[i], b->pm, (size_t)B * p3);   /* (lw_pm: with the packed targets) */
        if (g_cond) nn_h2d_copy_stream(d->wdb[i], b->wind, (size_t)B * p3);
        if (g_unwrap2 && !g_single && (!g_lstream || g_lcheck)) lab_upload(2, b, d->w4b[i], d->wcb[i], b->w4, b->wcomp, d->radb[i], B, P, 1);
        if (!g_lstream || g_lcheck) for (int j = 0; j < g_naux; j++) lab_upload(3, b, d->auxb[j][i], nullptr, AUXH(b, j), nullptr, d->radb[i], B, P, 1);
        if (g_distill) { nn_h2d_copy_stream(d->embb[i], emb_host(b), g_distill_n); wpt_take(d, i, b); }
        if (g_cnd) nn_h2d_copy_stream(d->cndb[i], cnd_host(b), g_cnd_n);
        if (g_pap_head) nn_h2d_copy_stream(d->papb[i], b->pap, (size_t)B * p3);
    }
    nn_event_record(d->ev_up[i], 1);
    if (d->lchunk && g_lstream && !g_restore) lab_stream(d, b, i, d->radb[i], B, P, 1);   /* (lab_early, --split z: after the input; the head slabs wait for ev_lab) */
    nn_event_record(d->ev_lab[i], 1);
}
/* upsplit: the tail of the batch upload_async left (the step's end: the stem's gradient in X3 read; issued with the optimiser, after the
   loss and gradient-norm fetches, whose small copies would otherwise wait behind it where copies run one at a time); ev_up then covers
   head and tail */
static void upload_tail(gpu_state *d, int B, int P) {
    const batch *b = d->tail_due;
    if (!b) return;
    nn_aug_stage_reset();
    const int i = d->cur;   /* (lean: both buffer indices alias) */
    const size_t p3 = (size_t)g_Pz * P * P;
    /* lab_early: decided once, at the second tail: hs_lg holds a label plane, one more plane fits. At the first tail the step's activations
       (build_acts, the first forward) were not allocated yet, so the free memory counted the plan's own room and the plane took it (w24
       2026-11-27, P 768: step 1 out of memory). The first step runs the step-boundary warp */
    if (!d->lsc_tried && d->tails++ >= 1) {
        d->lsc_tried = 1;
        const int want = (!getenv("UFSM_LAB_EARLY") || ufsm_env_on("UFSM_LAB_EARLY")) && d->hsplit && g_lstream && B == 1 && d->hs_lg && d->hs_lg_bytes >= p3;
        const size_t fr = want ? nn_mem_free() : 0, margin = (size_t)768 << 20;
        if (want && fr > p3 + margin) d->lsc = nn_malloc(p3);
        if (d->side <= 0) fprintf(stderr, "%slabel warp: %s (%.0f MB free; UFSM_LAB_EARLY=0 off)\n", want && !d->lsc ? "DEFAULTED: " : "", d->lsc ? "after the input, under the forward (hs_lg + one more plane)" :
                                             want ? "at the step boundary: too little device memory for its second plane" : "at the step boundary", fr / 1e6);
    }
    nn_stream_wait(1, d->ev_done[i]); nn_stream_wait(1, d->ev_done[i ^ 1]);
    if (d->hsplit) {   /* the input (inside gout[0]: the stem's weight gradient read it until the step's end); --gpu-aug batches: then their
                          label planes, warped on the device with the radial records just uploaded (upload_async left them) */
        if (g_lstream && b->ct8) { nn_h2d_copy_stream(d->radb[i], b->rad, rad_bytes(B)); if (!lab_early(d)) lab_stream(d, b, i, d->radb[i], B, P, 1); }
        ct_upload_d(d, b, d->xb[i], d->radb[i], B, P, 1); if (g_lat_dp > 0) lat_take(d, b, i, B, 1); ssl2_upload(d, b, i, P, 1);
        if (b->ct8 && (!g_lstream || g_lcheck)) {
            if (g_side && !g_single) lab_upload(1, b, d->sideb[i], nullptr, b->side, nullptr, d->radb[i], B, P, 1);
            if (pm_used() && !lw_pm(b)) nn_h2d_copy_stream(d->pmb[i], b->pm, (size_t)B * p3);
            if (g_unwrap2 && !g_single) lab_upload(2, b, d->w4b[i], d->wcb[i], b->w4, b->wcomp, d->radb[i], B, P, 1);
            for (int j = 0; j < g_naux; j++) lab_upload(3, b, d->auxb[j][i], nullptr, AUXH(b, j), nullptr, d->radb[i], B, P, 1);
        }
    }
    if (g_tm_unused) {}
    else if (g_pack) { lab_upload(0, b, d->mb[i], lw_pm(b) ? d->pmb[i] : nullptr, b->tm, b->pm, d->radb[i], B, P, 1); nn_unpack_tm(d->tb[i], d->mb[i], B, p3, 1); }
    else {
        if (!g_heads) nn_h2d_copy_stream(d->tb[i], b->t, (size_t)B * NCH * p3);
        else for (int r = 0; r < B * NCH; r++) nn_h2d_copy_stream(d->tb[i] + (size_t)trow(b, r) * p3, b->t + (size_t)r * p3, p3);
        nn_h2d_copy_stream(d->mb[i], b->m, (size_t)B * p3);
    }
    nn_h2d_copy_stream(d->wb[i], trow_w(b, B, d->hwh[i]), (size_t)B * g_tc);
    if (g_distill) { nn_h2d_copy_stream(d->embb[i], emb_host(b), g_distill_n); wpt_take(d, i, b); }
    if (g_cnd) nn_h2d_copy_stream(d->cndb[i], cnd_host(b), g_cnd_n);
    nn_event_record(d->ev_up[i], 1);
    /* lab_early (perf2 2026-11-13): the label warp after the input, into hs_lg + lsc instead of the input buffer, so the next forward starts
       on ev_up while the warp runs on the copy stream; the head slabs wait for ev_lab (P 1024 split: ~350 ms per card a step exposed before) */
    if (d->hsplit && g_lstream && b->ct8 && lab_early(d)) lab_stream(d, b, i, d->radb[i], B, P, 1);
    nn_event_record(d->ev_lab[i], 1);
    d->tail_due = nullptr;
}

/* a non-finite forward: statistics of the input, targets and logits of the batch just computed (device buffer cur^1,
   since select_buf already moved on) and a raw dump <out>/nan_step<N>.bin (x16|x32, t, m, w, logits) */
static void diagnose_nan(gpu_state *d, int B, int P, int step, const char *out) {
    nn_init(d->dev); nn_sync();
    size_t p3 = (size_t)g_Pz * P * P, nx = (size_t)B * g_xs * p3, nl = (size_t)B * g_tc * p3;   /* (--gpu-input: the CT channel) */
    int cb = d->cur ^ 1;
    size_t xbytes_ = nx * xbytes();
    void *hx = malloc(xbytes_); nn_d2h(hx, d->xb[cb], xbytes_);
    if (d->xsl_on) { memset(hx, 0, xbytes_); fprintf(stderr, "nan diagnosis: the input is not kept (UFSM_LAT_XSLAB: its buffer is the level-0 gradient's): shown as 0\n"); }
    uint8_t *ht = malloc((size_t)B * g_tc * p3), *hm = malloc((size_t)B * p3), *hw = malloc((size_t)B * g_tc);
    if (g_tm_unused) { memset(ht, 0, (size_t)B * g_tc * p3); memset(hm, 0, (size_t)B * p3); }   /* (unwrap2: no target / mask on the device) */
    else { nn_d2h(ht, d->tb[cb], (size_t)B * g_tc * p3); nn_d2h(hm, d->mb[cb], (size_t)B * p3); } nn_d2h(hw, d->wb[cb], (size_t)B * g_tc);
    float *hl = malloc(nl * 4);
    if (!d->lg) memset(hl, 0, nl * 4);   /* head slabs: no whole-window logits (reported as 0) */
    else if (unet_logits_h16(d->u)) { _Float16 *h16 = malloc(nl * 2); nn_d2h(h16, d->lg, nl * 2); for (size_t k = 0; k < nl; k++) hl[k] = (float)h16[k]; free(h16); }
    else nn_d2h(hl, d->lg, nl * 4);
    double xmax = 0; size_t xnf = 0;
    for (size_t k = 0; k < nx; k++) {
        float v;
        if (!g_xfmt) v = ((float *)hx)[k];
        else if (g_xfmt == 1) { _Float16 h; memcpy(&h, (uint16_t *)hx + k, 2); v = (float)h; }
        else { uint32_t u = (uint32_t)((uint16_t *)hx)[k] << 16; memcpy(&v, &u, 4); }
        if (!isfinite(v)) xnf++; else if (fabs(v) > xmax) xmax = fabs(v);
    }
    double lmax = 0; size_t lnf = 0, mcount = 0, tpos = 0;
    for (size_t k = 0; k < nl; k++) { if (!isfinite(hl[k])) lnf++; else if (fabs(hl[k]) > lmax) lmax = fabs(hl[k]); }
    for (size_t k = 0; k < (size_t)B * p3; k++) mcount += hm[k] != 0;
    for (size_t k = 0; k < (size_t)B * g_tc * p3; k++) tpos += ht[k] != 0 && ht[k] != 255;
    fprintf(stderr, "step %d: non-finite forward: input non-finite %zu max|x| %.3g; logits non-finite %zu max|logit| %.3g; mask %zu of %zu; target>0 %zu; w", step, xnf, xmax, lnf, lmax, mcount, (size_t)B * p3, tpos);
    for (int i = 0; i < B * g_tc; i++) fprintf(stderr, " %d", hw[i]);
    fprintf(stderr, "\n");
    char fn[1500]; snprintf(fn, sizeof fn, "%s/nan_step%d.bin", out, step);
    FILE *f = fopen(fn, "wb");
    if (f) { int hdr[4] = {B, P, g_xfmt, g_tc}; fwrite(hdr, 4, 4, f); fwrite(hx, 1, xbytes_, f); fwrite(ht, 1, (size_t)B * g_tc * p3, f); fwrite(hm, 1, (size_t)B * p3, f); fwrite(hw, 1, (size_t)B * g_tc, f); fwrite(hl, 4, nl, f); fclose(f); fprintf(stderr, "  batch dumped to %s\n", fn); }
    free(hx); free(ht); free(hm); free(hw); free(hl);
}
typedef struct { uint64_t index; double value; } sheet_coo;
static int coo_cmp(const void *a,const void *b) { uint64_t x=((const sheet_coo *)a)->index,y=((const sheet_coo *)b)->index; return (x>y)-(x<y); }
static void sheet_objective(gpu_state *d,shape5 os,int P,int train) {
    const sheet_batch *b=d->sheet; d->sheet_loss=0; memset(d->sheet_parts,0,sizeof d->sheet_parts);
    if (!g_sheet || !b || !b->np) return;
    float *xyz=ck_host(malloc(3*b->np*sizeof *xyz),3*b->np*sizeof *xyz,"sheet points"); double *v=ck_host(malloc(2*b->np*sizeof *v),2*b->np*sizeof *v,"sheet values"),*grad=ck_host(malloc(2*b->np*sizeof *grad),2*b->np*sizeof *grad,"sheet gradient");
    for (size_t p=0;p<b->np;p++) memcpy(xyz+3*p,b->points[p].xyz,3*sizeof(float));
    int z0=d->side==1?P/2-g_h0:0,lo=d->side==1?P/2:0,hi=d->side==0?P/2:P;
    nn_sheet_gather(d->lg,os,xyz,b->np,z0,lo,hi,v);
    for (size_t p=0;p<b->np;p++) v[2*p+1]+=b->points[p].q0;
    d->sheet_loss=sheet_loss(b,v,grad,d->sheet_parts,g_sheet_ramp,g_sheet_variant);
    if (train) {
        sheet_coo *coo=ck_host(malloc(16*b->np*sizeof *coo),16*b->np*sizeof *coo,"sheet scatter"); size_t count=0,S=(size_t)os.d*P*P;
        for (size_t p=0;p<b->np;p++) {
            int base[3]; double f[3]; for (int a=0;a<3;a++) { base[a]=(int)floor(xyz[3*p+a]); f[a]=xyz[3*p+a]-base[a]; }
            for (int dz=0;dz<2;dz++) for (int dy=0;dy<2;dy++) for (int dx=0;dx<2;dx++) {
                int gz=base[0]+dz,z=gz-z0,y=base[1]+dy,x=base[2]+dx;
                if (gz<lo || gz>=hi || z<0 || z>=os.d || y<0 || y>=P || x<0 || x>=P) continue;
                double w=(dz?f[0]:1-f[0])*(dy?f[1]:1-f[1])*(dx?f[2]:1-f[2]); if (w==0) continue;
                size_t idx=((size_t)z*P+y)*P+x;
                for (int c=0;c<2;c++) if (grad[2*p+c]!=0) coo[count++]=(sheet_coo){idx+c*S,w*grad[2*p+c]};
            }
        }
        qsort(coo,count,sizeof *coo,coo_cmp); uint64_t *idx=ck_host(malloc((count?count:1)*sizeof *idx),(count?count:1)*sizeof *idx,"sheet scatter"); float *dg=ck_host(malloc((count?count:1)*sizeof *dg),(count?count:1)*sizeof *dg,"sheet scatter"); size_t n=0;
        for (size_t i=0;i<count;) { uint64_t k=coo[i].index; double value=0; do { value+=coo[i++].value; } while (i<count && coo[i].index==k); idx[n]=k; dg[n++]=(float)value; }
        nn_sheet_scatter(d->gl,idx,dg,n,g_g16); free(coo); free(idx); free(dg);
    }
    free(xyz); free(v); free(grad);
}
/* forward + loss kernels on the uploaded batch of this GPU; fills gl when train. */
/* the verso teacher labels every sheet: supervise every voxel this GPU owns (split: not the halo planes) */
#define VMASK_INIT() do { if (!d->vmask) { \
        const size_t p2_ = (size_t)xs.h * xs.w, hz_ = d->side >= 0 ? (size_t)g_h0 * p2_ : 0; \
        uint8_t *h_ = malloc(l3); memset(h_, 1, l3); \
        if (d->side == 0) memset(h_ + l3 - hz_, 0, hz_); else if (d->side == 1) memset(h_, 0, hz_); \
        d->vmask = nn_malloc(l3); nn_h2d(d->vmask, h_, l3); free(h_); \
        d->vw = nn_malloc(1); static const uint8_t one_ = 1; nn_h2d(d->vw, &one_, 1); \
        d->vscratch = nn_malloc(nn_loss_scratch((shape5){1, 1, xs.d, xs.h, xs.w}) + 64); } } while (0)
static void verso_target(gpu_state *d, shape5 xs) {
    nn_set_logits_h16(unet_logits_h16(d->u));   /* nn_prob_u8 reads the logits in the network's storage format */
    const size_t l3 = (size_t)xs.d * xs.h * xs.w;   /* B == 1: x is [4][l3], t is [NCH][l3] (this GPU's slab, halo planes included) */
    const int h16 = g_xfmt != 0, check = ufsm_env_on("UFSM_VERSO_CHECK");
    const size_t xb = 4 * l3 * (h16 ? 2 : 4);
    uint8_t *h0 = nullptr;
    if (check) { h0 = malloc(xb + 2 * l3); nn_d2h(h0, d->x, xb); nn_d2h(h0 + xb, d->t, l3); nn_d2h(h0 + xb + l3, d->m, l3); }
    nn_flip_sign((uint8_t *)d->x + l3 * (h16 ? 2 : 4), 3 * l3, h16);   /* radial channels 1..3 */
    if (d->teacher) unet_use_params(d->u, d->teacher);
    const float *lg = unet_forward_x(d->u, d->x, xs, 0, h16);
    if (d->teacher) unet_use_params(d->u, nullptr);
    shape5 os = unet_out_shape(d->u, xs);
    if (os.d != xs.d || os.h != xs.h || os.w != xs.w) { fprintf(stderr, "verso: output grid differs from the input grid\n"); abort(); }
    if (g_verso_ridge) {   /* soft teacher output into the (not yet used) logit-gradient buffer, then its thin ridge into the verso target */
        if (!d->vsoft) d->vsoft = nn_malloc(l3);
        uint8_t *soft = d->vsoft; nn_prob_u8(lg, l3, soft, 0.f);
        nn_ridge_u8(soft, d->x, g_xfmt, xs.d, xs.h, xs.w, g_verso_ridge, d->t + l3);
    } else nn_prob_u8(lg, l3, d->t + l3, g_verso_hard);
    nn_flip_sign((uint8_t *)d->x + l3 * (h16 ? 2 : 4), 3 * l3, h16);
    if (g_verso_anchor) {   /* the same teacher with the direction as is: recto pseudo-labels where the recto target is not trusted */
        if (d->teacher) unet_use_params(d->u, d->teacher);
        const float *la = unet_forward_x(d->u, d->x, xs, 0, h16);
        if (d->teacher) unet_use_params(d->u, nullptr);
        uint8_t *soft = d->vsoft ? d->vsoft : (d->vsoft = nn_malloc(l3)), *dst = d->vsoft;
        if (g_verso_ridge && g_verso_anchor == 1) {   /* 1: thin ridge where unlabelled; 2: soft where unlabelled; 3: soft everywhere (recto distilled) */
            if (!d->vanch) d->vanch = nn_malloc(l3);
            nn_prob_u8(la, l3, soft, 0.f); nn_ridge_u8(soft, d->x, g_xfmt, xs.d, xs.h, xs.w, g_verso_ridge, d->vanch); dst = d->vanch;
        } else nn_prob_u8(la, l3, dst, 0.f);
        VMASK_INIT();
        if (g_verso_anchor == 3) { nn_d2d(d->t, dst, l3); nn_d2d(d->m, d->vmask, l3); static const uint8_t one = 1; nn_h2d(d->w, &one, 1); }
        else nn_fill_unlabelled(d->t, d->m, d->vmask, dst, l3);
    }
    VMASK_INIT();
    if (g_verso_flip) nn_flip_sign((uint8_t *)d->x + l3 * (h16 ? 2 : 4), 3 * l3, h16);   /* swap step: train on the reversed direction */
    if (check && !g_verso_flip) {   /* the eval forward must leave the batch buffers (inside the gradient buffers in lean modes) intact */
        uint8_t *h1 = malloc(xb + 2 * l3); nn_d2h(h1, d->x, xb); nn_d2h(h1 + xb, d->t, l3); nn_d2h(h1 + xb + l3, d->m, l3);
        fprintf(stderr, "verso check (GPU %d): input %s, recto target %s, mask %s\n", d->dev, memcmp(h0, h1, xb) ? "CHANGED" : "intact",
                memcmp(h0 + xb, h1 + xb, l3) ? "CHANGED" : "intact", memcmp(h0 + xb + l3, h1 + xb + l3, l3) ? "CHANGED" : "intact");
        free(h1); free(h0);
        /* the same eval forward without the reversal: how far the verso target is from the recto output on this window */
        uint8_t *vt = malloc(2 * l3); nn_d2h(vt, d->t + l3, l3);
        if (d->teacher) unet_use_params(d->u, d->teacher);
        const float *lr = unet_forward_x(d->u, d->x, xs, 0, h16);
        if (d->teacher) unet_use_params(d->u, nullptr); nn_prob_u8(lr, l3, d->t + l3, 0.f); nn_d2h(vt + l3, d->t + l3, l3);
        double ad = 0, sa = 0, sb = 0; for (size_t k = 0; k < l3; k++) { ad += abs((int)vt[k] - (int)vt[l3 + k]); sa += vt[k]; sb += vt[l3 + k]; }
        fprintf(stderr, "verso check (GPU %d): mean verso target %.1f, recto output %.1f, mean |difference| %.1f (of 255)\n", d->dev, sa / l3, sb / l3, ad / l3);
        const char *dump = getenv("UFSM_VERSO_DUMP");   /* dir: mid-z planes of CT input, verso target, recto output, recto label */
        if (dump) {
            static thread_local int nd;   /* mgpu: debug (per thread; the file name carries the device) */
            char fn[1200]; snprintf(fn, sizeof fn, "%s/verso_%d_%d.raw", dump, d->dev, nd++);
            const size_t pl = (size_t)xs.h * xs.w, zm = (size_t)xs.d / 2;
            uint8_t *lab = malloc(l3); nn_d2h(lab, d->t, l3);
            uint8_t *xh = malloc(xb); nn_d2h(xh, d->x, xb);
            FILE *f = fopen(fn, "wb");
            if (f) { int hdr[3] = {xs.h, xs.w, h16}; fwrite(hdr, 4, 3, f); fwrite(d->cornb[d->cur], 8, 3, f); fwrite(&d->lvlb[d->cur], 4, 1, f); fwrite(xh + zm * pl * (h16 ? 2 : 4), h16 ? 2 : 4, pl, f);
                     fwrite(vt + zm * pl, 1, pl, f); fwrite(vt + l3 + zm * pl, 1, pl, f); fwrite(lab + zm * pl, 1, pl, f);
                     for (int ch = 1; ch < 4; ch++) fwrite(xh + (ch * l3 + zm * pl) * (h16 ? 2 : 4), h16 ? 2 : 4, pl, f); fclose(f); }
            free(lab); free(xh);
        }
        /* train-mode forward (live weights), direction as is vs reversed: does the training forward see the direction? */
        { uint8_t *a = malloc(2 * l3);
          const float *f1 = unet_forward_x(d->u, d->x, xs, 1, h16); nn_prob_u8(f1, l3, d->t + l3, 0.f); nn_d2h(a, d->t + l3, l3);
          nn_flip_sign((uint8_t *)d->x + l3 * (h16 ? 2 : 4), 3 * l3, h16);
          const float *f2 = unet_forward_x(d->u, d->x, xs, 1, h16); nn_prob_u8(f2, l3, d->t + l3, 0.f); nn_d2h(a + l3, d->t + l3, l3);
          nn_flip_sign((uint8_t *)d->x + l3 * (h16 ? 2 : 4), 3 * l3, h16);
          const float *e1 = unet_forward_x(d->u, d->x, xs, 0, h16); nn_prob_u8(e1, l3, d->t + l3, 0.f); uint8_t *e = malloc(l3); nn_d2h(e, d->t + l3, l3);
          double dt = 0, de = 0, dte = 0; for (size_t k = 0; k < l3; k++) { dt += abs((int)a[k] - (int)a[l3 + k]); de += abs((int)vt[k] - (int)vt[l3 + k]); dte += abs((int)a[k] - (int)e[k]); }
          fprintf(stderr, "verso check (GPU %d): |normal - reversed| train-mode %.1f, eval-mode teacher %.1f; |train - eval| normal %.1f\n", d->dev, dt / l3, de / l3, dte / l3);
          free(a); free(e); }
        nn_h2d(d->t + l3, vt, l3); free(vt);
    }
}
/* the label stream's planes: k 0 phase (--side), 1-2 winding / component (unwrap2), 3.. the aux planes; lhalo: the planes a slab streams
   each side of it (the phase: the normal stencil's g_norm_s; the fibre H / V tubes: the direction targets' g_fd_r) */
static int lplane_on(int k) { return k == 0 ? g_side != 0 : k < 3 ? g_unwrap2 != 0 : k - 3 < g_naux; }
static int lhalo(int k) { return k == 0 ? g_norm_s : k >= 3 && k - 3 < g_naux && (g_aux_role[k - 3] == AUX_FIBH || g_aux_role[k - 3] == AUX_FIBV) ? g_fd_r
                                                    : k >= 3 && k - 3 < g_naux && g_aux_role[k - 3] == AUX_FIB ? g_fibn_r + 1 : 0; }   /* (the fibre-normal tangent's stencil: r + 1 planes, so no slab seam drops fibre voxels; hsfix 11-14) */
/* head slabs (unwrap, B 1, no split; channels 0 recto, 1 ink, 2-3 phase, 4-10 normal / density): the 1^3 head, the targets derived
   from the phase (sidet / sidem / nt / nm, slab-sized) and the four losses over z-slabs of g_hs_z planes, so neither the window's
   11 fp16 logit planes (22 B per voxel) nor its derived targets (11 B) exist whole. pass 0 (after the forward): every loss's
   statistics, summed over the slabs and finished into its scratch (fetch_loss reads them as before); pass 1 (the backward's head
   step, head_slab_cb): the head again, each loss's gradient in place over the slab's logits, the head backward of the slab. The
   per-voxel arithmetic is the whole-window path's (fp64 sums in another order; the head backward's SR seed is the backward's) */
/* --fib-head in head_slab_pass: the slab's targets from the H / V planes (fh / fv: window-indexed, +-g_fd_r halo planes), then each loss's
   statistics (pass 0) or gradient in place (pass 1); the direction loss without --pos-weight (soft regression targets, as --fib-dir) */
#define FIBH_TARGETS() do { const uint8_t *fh_ = apl[g_aux_of[AUX_FIBH]], *fv_ = apl[g_aux_of[AUX_FIBV]]; \
        nn_ink_targets(fh_ + vb, ns, d->fht, d->fhm); nn_ink_targets(fv_ + vb, ns, d->fht + ns, d->fhm + ns); \
        nn_fib_head_dir(fh_, fv_, D, H, W, z0, nz, g_fd_r, 0.6f, d->fdt, d->fdm); \
        if (g_contact_w > 1.f) for (int k_ = 0; k_ < 2; k_++) nn_contact_mask_z(sdb, D, H, W, g_norm_s, d->um, g_contact_um, g_contact_w, d->fhm + k_ * ns, z0, z1); \
        hs_clip(d, pass, d->fhm, z0, z1, hw); hs_clip(d, pass, d->fhm + ns, z0, z1, hw); hs_clip(d, pass, d->fdm, z0, z1, hw); } while (0)   /* (g_lsplit: this half's voxels) */
#define FIBH_LOSS(grad) FIBH_LOSS_S(grad, 1.f)
#define FIBH_LOSS_S(grad, mul_) do { const shape5 one_ = {1, 1, nz, H, W}, sev_ = {1, 7, nz, H, W}; \
        for (int k_ = 0; k_ < 2; k_++) { if (grad) nn_loss_grad_only_s(LGC(g_fib_ch + k_), d->fht + k_ * ns, d->fhm + k_ * ns, d->fhw, one_, 0.f, LGC(g_fib_ch + k_), d->fhs[k_], (mul_)); \
                                         else nn_loss_stats_acc_e(LGC(g_fib_ch + k_), d->fht + k_ * ns, d->fhm + k_ * ns, d->fhw, one_, d->hs_ds + 74 + 5 * k_, d->hs_ent + HE_FIBH + k_); } \
        float pw_, rw_; int u7_; nn_loss_cfg_get(&pw_, &rw_, &u7_); nn_set_pos_weight(1.f); \
        if (grad) nn_loss_grad_only_s(LGC(g_fib_ch + 2), d->fdt, d->fdm, d->nw, sev_, 0.f, LGC(g_fib_ch + 2), d->fds, (mul_)); \
        else nn_loss_stats_acc_e(LGC(g_fib_ch + 2), d->fdt, d->fdm, d->nw, sev_, d->hs_ds + 84, d->hs_ent + HE_FDIR); \
        nn_set_pos_weight(pw_); } while (0)
/* g_lsplit: the window planes [a, b) whose voxels this half's head slabs supervise. The statistics pass: the owned voxels, so every voxel counts
   once across the GPUs (the loss sums add in their finalisation). The gradient pass also the halo cell next to the cut (4 voxels): the
   upsampling (the pool4 chain: every voxel of cell c reads cells c - 1 .. c + 1, nn_lat.cu LW) reaches the owned cell beside the cut from
   them, and they read the 2 innermost halo cells (exchanged: unet_split_head_halo k 2), so the owned cells' gradient is complete on this GPU; the gradient they leave on the halo cells is dropped (hs_zero_halo_cells: the other
   GPU computes it for its own cells) */
static void hs_keep(const gpu_state *d, int pass, int *a, int *b) {
    const int bd = pass ? 4 : 0;
    *a = g_lsplit && d->side == 1 ? g_h0 - bd : 0; *b = g_lsplit && d->side == 0 ? g_Pz - g_h0 + bd : g_Pz;
}
static void hs_clip(const gpu_state *d, int pass, uint8_t *m, int z0, int z1, size_t hw) {   /* a slab mask (planes [z0, z1)) zeroed outside hs_keep */
    if (!g_lsplit || d->side < 0 || !m) return;
    int a, b; hs_keep(d, pass, &a, &b);
    if (z0 < a) nn_zero(m, (size_t)((a < z1 ? a : z1) - z0) * hw);
    if (z1 > b) { const int s0 = b > z0 ? b : z0; nn_zero(m + (size_t)(s0 - z0) * hw, (size_t)(z1 - s0) * hw); }
}
static void hs_zero_halo_cells(const gpu_state *d, void *g, int ch, int f0, int f1, size_t pl) {   /* fp16 [ch][f1 - f0][pl] cell planes: the halo cells' to 0 */
    if (!g_lsplit || d->side < 0) return;
    const int hc = g_h0 / 4, a = d->side == 1 ? 0 : g_Pz / 4 - hc, b = d->side == 1 ? hc : g_Pz / 4, lo = a > f0 ? a : f0, hi = b < f1 ? b : f1;
    if (hi <= lo) return;
    for (int c = 0; c < ch; c++) nn_zero((char *)g + ((size_t)c * (f1 - f0) + (lo - f0)) * pl * 2, (size_t)(hi - lo) * pl * 2);
}
/* g_lsplit --ink-mil: the rays stay in the whole window's coordinates (depth g_Pw); each half's slab [z0, z0 + nz) is clipped to hs_keep
   (pass 0: the owned planes, so every sample's corner terms are added on exactly one GPU and the accumulators' sum over the GPUs is the
   one-GPU accumulator; pass 1: + the band cell, as the other losses) and shifted to the whole window's planes. 1: a part remains */
/* (also --ink-air: its S-lattice in the whole window's planes) */
static int mil_zoff(const gpu_state *d) { return g_lsplit && d->side == 1 ? g_Pw / 2 - g_h0 : 0; }
static int mil_clip(const gpu_state *d, int pass, int z0, int nz, size_t hw, int *gz0, int *gnz, size_t *boff) {
    int a = 0, b = g_Pz; hs_keep(d, pass, &a, &b);
    const int lo = z0 > a ? z0 : a, hi = z0 + nz < b ? z0 + nz : b;
    if (hi <= lo) return 0;
    *gz0 = lo + mil_zoff(d); *gnz = hi - lo; *boff = (size_t)(lo - z0) * hw * 2;
    return 1;
}
/* the head-gradient plane scale of this window's gradient pass (nn_set_head_gscale; audit 2026-11-14 kernels.md #1 / #2, net.md #1,
   train.md #1). The loss gradients go to fp16 planes at the gradient scale x lambda / (mask weight sum x active channels): at P 768,
   ~1e-6 a voxel (wind4: 128 / N), fp16 subnormals with a few bits and exact zeros below |residual| ~0.02 - 0.1. A power of two s on
   top, divided out again in the head's backward (weights, bias, gx) and the fine stem's, puts them in the normal range at no cost
   in exactness. s from this window's counts (one small readback after the statistics pass): every producer's per-voxel bound
   (mask weight <= hgs_mw, |residual| <= 1, the positive weight, dice / recall terms; MIL: <= 8 rays a voxel) times s <= 2^9, so a
   coarse plane (the adjoint sums 64 fine voxels a cell) stays <= 2^15 < 65504. s in [1, 2^30]: never below the old scale. Only the
   unwrap2 head-slab gradient pass with 16-bit gradients and its producers bounded here (pgrad / fibre-normal terms, the --ssl heads
   and other tasks keep s 1); UFSM_HGSCALE=0: s 1 (the old bits) */
static int g_hgs_on = -1;   /* mgpu: env */
/* the choice on the device (hgs.h, nn_hgs_choose; 11-14 hgsdev): the window's bound from the fins in place, {s, 1 / s} into d->hgsd on the
   default stream, no nn_sync / readbacks. Returns 1 when the scale is on for this window (d->hgsd then holds it), 0: s 1.
   UFSM_HGS_CHECK=1: the host function on read-back copies of the same scratches, compared bit for bit (a sync per window) */
static int hgs_choose(gpu_state *d, int nmil) {
    if (g_hgs_on < 0) g_hgs_on = !getenv("UFSM_HGSCALE") || ufsm_env_on("UFSM_HGSCALE");
    if (!g_hgs_on || !d->hs_train || !d->hgsd || !nn_get_loss_grad_h16() || !g_unwrap2 || !g_side || (g_lat && !g_lat_hs) || g_pg_lambda > 0 || g_topo_lambda > 0 || g_fibn
        || g_single || g_inkpu || unet_l0_3buf(d->u)) return 0;   /* (--single: no side / normal / winding fins to bound; three level-0 buffers: the head's backward is
                                                     unet's whole GN-recomputing one, which does not divide a plane scale out) */
    const int si = d->srcb[d->cur];
    float pw, rw; int u7; nn_loss_cfg_get(&pw, &rw, &u7);
    const float gs = nn_get_grad_scale();
    const float pw_ = g_packed_w > g_contact_w ? g_packed_w : g_contact_w, mw = 2.f * (pw_ > 1.f ? pw_ : 1.f) * (g_rv_vw > 1.f ? g_rv_vw : 1.f);   /* (--contact-weight: a mask weight too) */   /* hgs_mw: the largest mask weight (packed sheets, verso) x 2 */
    const float lside = g_side_lambda * src_head_w(si, g_rv == 1 ? SH_RV : SH_PHASE), lnorm = g_norm_lambda * src_head_w(si, SH_NORMAL),
                ldens = g_dens_lambda * src_head_w(si, SH_DENSITY), inkw = si >= 0 && g_S && si < g_S->n ? (float)g_S->src[si].ink_weight : 1.f;
    hgs_args a = {.nt = 0, .w4 = d->w4fin, .w4lam = g_w4_lambda * src_head_w(si, SH_WIND4), .milv = 0.f, .gs = gs, .rw = rw, .mw = mw};
#define HT(ptr, C_, lam_, dice_, pw_) (a.t[a.nt++] = (hgs_term){.p = (ptr), .C = (C_), .lam = (lam_), .dice = (dice_), .pw = (pw_)})
    HT(d->sscratch, 2, lside, 0.f, pw);
    if (g_rv == 2) HT(d->rvscratch, 2, g_rv_lambda * src_head_w(si, SH_RV), 0.f, pw);
    HT(d->nscratch, 7, fabsf(lnorm) > fabsf(ldens) ? lnorm : ldens, 0.f, pw);
    if (g_ink2) HT(d->iscratch, 1, g_ink_lambda * inkw * src_head_w(si, SH_INK), g_ink_dice, pw);
    if (g_fibh) { const float fw = g_fibh_lambda * src_head_w(si, SH_FIBRE); HT(d->fhs[0], 1, fw, 0.f, pw); HT(d->fhs[1], 1, fw, 0.f, pw); HT(d->fds, 7, fw, 0.f, 1.f); }
#undef HT
    if (nmil) a.milv = 8.f * fabsf(g_mil_lambda * inkw * src_head_w(si, SH_INK)) * gs / (float)nmil;   /* (the ray's weights sum to <= 1; <= 8 rays a voxel) */
    nn_hgs_choose(&a, d->hgsd);
    static int chk = -1; if (chk < 0) chk = ufsm_env_on("UFSM_HGS_CHECK");   /* mgpu: env */
    if (chk) {   /* the host function on copies of the same scratches */
        hgs_args h = a; float buf[HGS_NT][5 * 7 + 2 * 7 + 2], w4[8], dv[2];
        nn_sync();
        for (int i = 0; i < a.nt; i++) { nn_d2h(buf[i], a.t[i].p, (size_t)(5 * a.t[i].C + 2 * a.t[i].C + 2) * 4); h.t[i].p = buf[i]; }
        nn_d2h(w4, d->w4fin, sizeof w4); h.w4 = w4; nn_d2h(dv, d->hgsd, sizeof dv);
        const int k = hgs_exp(hgs_bound_all(&h)); const float hs = ldexpf(1.f, k), hi = ldexpf(1.f, -k);
        if (memcmp(&hs, &dv[0], 4) || memcmp(&hi, &dv[1], 4)) { fprintf(stderr, "hgs check: device {%a, %a} host {%a, %a} (bound %a)\n", dv[0], dv[1], hs, hi, hgs_bound_all(&h)); exit(1); }
        static int nck; /* mgpu: process (a log cap: a racy count only prints a line more) */ if (nck++ < 3) fprintf(stderr, "hgs check: s 2^%d (device = host)\n", k);
    }
    return 1;
}
/* UFSM_PARITY_DUMP=DIR (diagnostic, fix0332 2026-11-18 train-vs-predict parity audit): the first validation window's full-resolution
   fp16 logits after the head chain (upsample / shuffle / fine stem), g_cout channels as [c][D][H][W] in DIR/train.logits, and its
   source / level / level-0 corner / um / shape in DIR/train.win, for predict on the same box (scripts/parity) */
static void parity_dump_slab(gpu_state *d, int z0, int nz, int D, int H, int W) {
    static int state;   /* 0: not started, 1: the first window running, 2: done (mgpu: debug, UFSM_PARITY_DUMP; GPU 0's thread only) */
    if (d->dev != 0 || state == 2) return;
    if (z0 == 0) { if (state == 1) { state = 2; return; } state = 1; }
    char fn[1200]; const size_t hw = (size_t)H * W, ns = (size_t)nz * hw;
    snprintf(fn, sizeof fn, "%s/train.logits", getenv("UFSM_PARITY_DUMP"));
    FILE *f = fopen(fn, z0 == 0 ? "wb" : "r+b"); if (!f) return;
    uint16_t *h = malloc(ns * 2); if (!h) { fclose(f); return; }
    nn_sync();
    for (int c = 0; c < g_cout; c++) { nn_d2h(h, (const char *)d->hs_lg + (size_t)c * ns * 2, ns * 2); fseeko(f, (off_t)(((size_t)c * D + z0) * hw * 2), SEEK_SET); fwrite(h, 2, ns, f); }
    free(h); fclose(f);
    if (z0 == 0) {
        snprintf(fn, sizeof fn, "%s/train.win", getenv("UFSM_PARITY_DUMP")); FILE *g = fopen(fn, "w");
        if (g) { fprintf(g, "src %d level %d corner %lld %lld %lld um %.6f D %d H %d W %d cout %d\n", d->srcb[d->cur], d->lvlb[d->cur], (long long)d->cornb[d->cur][0],
                         (long long)d->cornb[d->cur][1], (long long)d->cornb[d->cur][2], d->um, D, H, W, g_cout); fclose(g); }
    }
}
static void head_slab_pass(gpu_state *d, int pass) {
    const int D = g_Pz, H = d->hs_P, W = d->hs_P, Z = d->hs_z;
    const size_t hw = (size_t)H * W, l3 = (size_t)D * hw;
    if (!pass && d->ev_lab[d->cur]) nn_stream_wait(0, d->ev_lab[d->cur]);   /* (lab_early: the label warp in hs_lg / lsc, the device-kept planes) */
    nn_set_logits_h16(1);
    nn_set_head_gscale_dev(pass && d->hgs_on ? d->hgsd : nullptr);   /* the gradient pass: the producers' planes at this window's head plane scale (hgs_choose, device {s, 1 / s}), the head's backward divides it out */
    static int lchk = -1; if (lchk < 0) lchk = g_lat && ufsm_env_on("UFSM_LAT_CHECK");
    /* UFSM_PTICK: the slab phases by pass */
    static const char *const ptn[2][5] = {{"p0 label h2d", "p0 upsample", "p0 targets", "p0 loss stats", ""}, {"p1 label h2d", "p1 upsample", "p1 targets", "p1 loss grads", "p1 adjoint"}};
#define PT(w) nn_ptick(ptn[pass][!strcmp(w, "label h2d") ? 0 : !strcmp(w, "upsample") ? 1 : !strcmp(w, "targets") ? 2 : !strcmp(w, "losses") ? 3 : 4])
    /* the gradient pass fused (g_lat_fuse): the slab chain keeps the channel ranges fr (the winding mod 4 pair; without the guided head also the side pair and the other heads' outputs) */
    const int fuse = g_lat_fuse && d->fpart && (!pass || (d->hs_train && nn_get_loss_grad_h16())), fside = fuse && g_lat_guide == 5;
    const int fr[2][2] = {{0, fside ? 0 : g_norm_ch}, {g_norm_ch + 7, fside ? g_cout : LUPN}};
    /* the slab's forward chain in one kernel (nn_fstem_up_fwd: upsample + sub-cell shuffle + fine stem, byte-identical; UFSM_FSUP=0: the three
       kernels) when the stem's outputs are exactly the channels the fused path upsamples (scratch2: 16 of them; 2026-11-14 P 768: see DESIGN) */
    static int fsup = -1;   /* mgpu: env */
    if (fsup < 0) {
        fsup = g_lat_hs && g_fstem && g_lat_guide == 64 && !lchk && LUPN == (g_pad_ch >= 0 ? g_pad_ch : g_cout) && (!getenv("UFSM_FSUP") || ufsm_env_on("UFSM_FSUP"));
        for (int k = 0; fsup && k < g_fs_n; k++) fsup = g_fs_ch[k] == (k < g_norm_ch ? k : k + 7);   /* (the stem's list = [0, norm) + [norm + 7, LUPN)) */
        if (fsup) fsup = g_fs_n == LUPN - 7 && g_side_ch >= 0 && g_side_ch + 1 < g_norm_ch;
    }
    const int fsu = fsup && fuse && !fside; int fsd = 0;
    /* a training step's statistics pass only counts the fused groups' mask weights (all the gradient reads); their loss sums come from the gradient pass, finalised after it (UFSM_LAT_LIGHT0=0: both in the statistics pass) */
    static int light_on = -1; if (light_on < 0) light_on = !getenv("UFSM_LAT_LIGHT0") || ufsm_env_on("UFSM_LAT_LIGHT0");
    static int light_split = -1; if (light_split < 0) light_split = ufsm_env_on("UFSM_LAT_LIGHT_SPLIT");   /* (default off until a split run compared it with the full statistics pass) */
    const int light = g_lat_fuse && d->fpart && d->hs_train && nn_get_loss_grad_h16() && light_on && (!g_lsplit || light_split);   /* (g_lsplit: the gradient pass sees a 4-plane halo
                                                                                                    band more, so its loss sums are clipped to the statistics pass's planes: nn_lat_fuse_sum_zwin; perf2 2026-11-13) */
    if (light && g_lsplit && d->side >= 0) { int a, b; hs_keep(d, 0, &a, &b); nn_lat_fuse_sum_zwin(a, b); } else nn_lat_fuse_sum_zwin(-(1 << 30), 1 << 30);
    static int fine = -1; if (fine < 0) fine = getenv("UFSM_PTICK") && atoi(getenv("UFSM_PTICK")) >= 2;   /* UFSM_PTICK=2: the target / loss kernels one by one (both passes summed) */
#define FT(w) do { if (fine) nn_ptick(w); } while (0)
    const int si = d->srcb[d->cur];   /* the window's source (its "heads" weights) */
    const int MD = g_lsplit && d->side >= 0 ? g_Pw : g_Pz;   /* (--ink-mil: the rays' window depth) */
    const int nmil = g_mil && !(g_lat && d->ssl_win && !getenv("UFSM_SSL_SLABS")) ? d->miln[d->cur] : 0; const inkray *mrays = nmil ? d->milr[d->cur] : nullptr;   /* (--ssl: an unlabelled window runs no slabs, so no MIL rays) */
    /* --hs-tcache 1: the derived targets and masks of every slab (phase 2 + 1, rv 2 + 1, normal / density 7 + 1 bytes a voxel) kept from
       the statistics pass, so the gradient pass does not build them again (P 896: ~90 of 850 ms a step on the pod; U2's recipe at P 1024:
       240 of 2790 ms; the same bytes, so the same gradients). 14 B a voxel = 10 GB at P 896, 15 GB at P 1024, 29 GB at P 1280: opt-in
       only, and the memory planner keeps it out of its budget (hs_tcache_bytes). The ink head's targets are not in it */
    uint8_t *const tsv[6] = {d->sidet, d->sidem, d->rvt, d->rvm, d->nt, d->nm};
    const size_t tcS = (size_t)Z * hw, tcB = tcS * ((size_t)g_side_nc + 1 + (g_rv ? 3 : 0) + 8);
    if (!d->tc_tried && !pass && d->hs_train && g_unwrap2 && g_side == 2 && !g_single) {
        d->tc_tried = 1;
        const size_t need = (size_t)((D + Z - 1) / Z) * tcB;
        nn_sync();
        const size_t fr = nn_mem_free();
        if (g_hs_tcache && g_lsplit) fprintf(stderr, "head slabs (GPU %d): --hs-tcache is off under --split z (the cache would keep the statistics pass's owned-plane masks and drop the gradient pass's 4-plane band)\n", d->dev);
        if (g_hs_tcache && !g_lsplit) d->tc = nn_malloc_try(need);
        if (g_hs_tcache && !g_lsplit) fprintf(stderr, "head slabs (GPU %d): the slabs' derived targets %s (%.2f GB, %.2f GB free before; --hs-tcache 1)\n", d->dev,
                d->tc ? "kept from the statistics pass for the gradient pass" : g_hs_tcache ? "built in both passes: no room for the cache" : "built in both passes", need / 1e9, fr / 1e9);
    }
    /* UFSM_HS_TCACHE_CHECK=1 (tests): the gradient pass builds every slab's targets as without the cache and compares them with the
       cached ones, byte for byte, every plane; stops at the first difference */
    static int tchk_on = -1; if (tchk_on < 0) tchk_on = ufsm_env_on("UFSM_HS_TCACHE_CHECK");
    static size_t tchk_n;
    const int tchk = tchk_on && pass && d->tc != nullptr && d->tc_ok;
    const int tskip = pass && d->tc != nullptr && d->tc_ok && !tchk;   /* (the gradient pass of a step: this window's slabs are in the cache) */
    if (!pass) d->tc_ok = 0;   /* (valid for one step only: a replay of the window has other targets, a validation pass another window) */
    /* UFSM_MIL_CHECK=1: the device MIL path against the host reference (inksplat.c ink_mil_loss_host, central-difference tested in test_ink_mil)
       on this window's own fp16 logits: the pass-0 loss, and the gradient pass 1 adds (after - before bwd_slab, 16-bit) */
    static int mchk = -1; if (mchk < 0) mchk = ufsm_env_on("UFSM_MIL_CHECK");
    static thread_local float *mlg; static thread_local uint8_t *mink; static thread_local double *mref, merr, mmax, mref2, mmaxd, mulp;   /* mgpu: debug (per thread: a window's pass 0 and 1 run on one GPU thread) */
    const int mck = mchk && nmil && d->milh[d->cur];
    if (mck && !pass) { free(mlg); mlg = calloc((size_t)D * hw, sizeof *mlg); free(mink); mink = calloc((size_t)D * hw, 1); }
    if (!pass) d->mil_n = 0;
    isf_win *const isw = d->isf_on ? &d->isfw[d->cur] : nullptr;   /* --ink-surf: this window's patch */
    if (isw && !pass) { isf_join(d, d->cur); d->isf_bms = d->isfj[d->cur].ms; }
    if (isw && !pass) { d->isf_got = 0; if (isf_dev_upload(&d->isf, isw)) { fprintf(stderr, "ink surf: out of GPU memory for the window's lists\n"); exit(1); } }
    /* UFSM_HSG_ZERO=N: every Nth gradient pass of a training step, how many of the supervised voxels' fp16 logit gradients (phase / side
       pair, rv pair, wind4 pair, ink) and of the finished cell gradients are 0 or subnormal (the gradient scale's dead zone, audit
       2026-11-14); one line per GPU */
    static int hsg = -1; if (hsg < 0) hsg = getenv("UFSM_HSG_ZERO") ? atoi(getenv("UFSM_HSG_ZERO")) : 0;   /* mgpu: env */
    const int hz = hsg > 0 && pass && d->hs_train && g_lat_hs && (d->hsz_pass++ % hsg) == 0;
    if (hz) nn_zero(d->hsz, 15 * sizeof(unsigned long long));
    if (!pass && nmil) { nn_zero(d->milacc, (size_t)nmil * d->mil_k * sizeof(float)); nn_zero(d->milloss, sizeof(double)); }
    if (!pass && g_inkpu) nn_zero(d->puacc, 7 * sizeof(double));   /* --ink-loss brier-nnpu: the window's class sums */
    const int dgt = dgap_thr(d->um);   /* --density-min-gap-um: this window's dropped density codes (0: none) */
    if (!pass && g_dvn) nn_zero(d->dvacc, 4 * sizeof(double));
    if (!pass && g_topo_lambda > 0) { nn_zero(d->topo_ds, 8 * sizeof(double)); d->topo_off = d->hs_train ? (d->topo_win++ * 2654435761u) >> 7 : 0u; }   /* (a training window's lattice offset, the same in both passes; validation: 0) */
    if (!pass) { nn_zero(d->hs_ent, HE_N * sizeof(double)); nn_zero(d->hs_ds, 128 * sizeof(double)); if (g_unwrap2) nn_zero(d->w4ds, nn_wind4_sums()); if (g_fibn) nn_zero(d->fibacc, 2 * sizeof(double)); }
    const int ssl_skip = g_lat && d->ssl_win && !getenv("UFSM_SSL_SLABS");   /* --ssl, an unlabelled window: no supervised term, so no slabs (the losses
                                                                               finalise from zero sums; the coarse gradient stays zero; the streamed head's
                                                                               backward gets zero planes). UFSM_SSL_SLABS=1: the slabs as on a labelled window */
    if (ssl_skip && pass && g_lat_hs) {   /* zero head-input planes, or with --ssl-heads the student's soft BCE against the teacher's cells on its heads' channels */
        const size_t pl = (size_t)(H / 4) * (W / 4); const int Dc = D / 4, step = Z / 4 > 0 ? Z / 4 : 1;
        const int hon = g_sslh.nh > 0 && d->sslh_on && d->sslht; ssl_heads hs = g_sslh;   /* (a copy: the GPUs' threads set their own scales) */
        if (hon) {   /* per head: weight x the mean BCE over its targeted entries (a head without targets in this window: scale 0) */
            const float gs = nn_get_loss_grad_h16() ? nn_get_grad_scale() : 1.f;
            for (int h = 0; h < hs.nh; h++) hs.scale[h] = d->sslh_n[h] ? g_sslh_w[h] * gs / (float)d->sslh_n[h] : 0.f;
        }
        size_t zn = 0;   /* (the chunk size the zeroed planes were laid out for: [LNC][n]) */
        for (int f0 = 0; f0 < Dc; f0 += step) { const int f1 = f0 + step < Dc ? f0 + step : Dc; const size_t n = (size_t)(f1 - f0) * pl;
            if (n != zn) { nn_zero(d->latgc, (size_t)LNC * n * 2); zn = n; }
            if (hon) { if (unet_head_fwd_z(d->u, f0, f1, d->lgc)) { fprintf(stderr, "ssl heads: the student's head is not covered per chunk\n"); abort(); }
                       nn_sslh_grad(d->lgc, &hs, n, (size_t)f0 * pl, (size_t)Dc * pl, d->sslht, d->latgc, d->sslhs); }
            if (unet_head_bwd_z(d->u, f0, f1, d->latgc, f0 == 0)) { fprintf(stderr, "ssl: the latent head backward is not covered per slab\n"); abort(); } }
        nn_ptick("trunk backward");
    }
    /* the --rv papyrus plane kept on the device in 2 bits: the rv targets read it packed (nn_rv_targets_p2), no unpack into a slab buffer per
       slab and pass (its only other readers are the checks below and --ink-air's lattice, which needs the unpacked slab; UFSM_RV_P2=0: the unpack path) */
    static int rvp2 = -1; if (rvp2 < 0) rvp2 = (!getenv("UFSM_RV_P2") || ufsm_env_on("UFSM_RV_P2")) && !ufsm_env_on("UFSM_RV_CHECK");
    const int pkk = g_rv && g_aux_of[AUX_PAP] >= 0 ? 3 + g_aux_of[AUX_PAP] : -1, pdir = rvp2 && g_lstream && !g_lcheck && !g_ink_air && pkk >= 0 && d->ldev[pkk] && d->ldbits[pkk] == 2;
    for (int z0 = 0; z0 < D && !ssl_skip; z0 += Z) {
        const int z1 = z0 + Z < D ? z0 + Z : D, nz = z1 - z0;
        /* --split: hand the turn to the other half before every slab but the first (at the top: both passes leave the body early with continue) (a no-op collective; both halves run the same slab count). A pass has no
           other collective, and its ~1300 launches fill the launch queue, so the half holding the turn blocked in it at its own GPU's pace while
           the other half could not enqueue: the two head passes ran one card at a time (P 1024 nsys: 1.1 s idle per card per step, perf2 2026-11-13).
           The shared op state (SR counter) passes with the turn, so the SR draws differ from UFSM_SPLIT_YIELD=0 but stay deterministic. */
        { static int yon = -1; if (yon < 0) yon = !getenv("UFSM_SPLIT_YIELD") || ufsm_env_on("UFSM_SPLIT_YIELD"); if (z0 && yon && split_side() >= 0) split_yield(); }
        const size_t ns = (size_t)nz * hw, vb = (size_t)z0 * hw;
        const void *xv = d->x;   /* the CT channel as this slab's kernels read it (indexed by window voxel) */
        if (d->xsl_on && d->xsl_raw && d->hs_train) { fprintf(stderr, "UFSM_LAT_XSLAB: a training window without its source bytes (a host-built input): run without UFSM_LAT_XSLAB\n"); exit(1); }
        if (d->xsl_on && !d->xsl_raw) { const int za = z0 > 0 ? z0 - 1 : 0, zb = z1 < D ? z1 + 1 : D;   /* (g_xslab: its planes and the stencils' one-plane halo, written again) */
                         nn_aug_rewrite(&d->xk, d->rad, za, zb - za, d->xsl); xv = (const char *)d->xsl - (size_t)za * hw * 2;
                         if (d->xchk) {   /* UFSM_LAT_XSLAB=check: the rewritten planes against the uploaded channel, byte for byte */
                             static thread_local long tot, bad;   /* mgpu: debug (per thread) */
                             const size_t nb = (size_t)(zb - za) * hw * 2; uint8_t *ha = malloc(nb), *hb = malloc(nb); nn_sync();
                             nn_d2h(ha, d->xsl, nb); nn_d2h(hb, (const char *)d->xchk + (size_t)za * hw * 2, nb);
                             for (size_t j = 0; j < nb; j++) bad += ha[j] != hb[j];
                             tot += (long)nb; free(ha); free(hb);
                             if (z1 == D) fprintf(stderr, "lat xslab check: pass %d, %ld of %ld slab bytes differ so far\n", pass, bad, tot); } }
#define LGC(c) ((char *)d->hs_lg + (size_t)(c) * ns * 2)
        const uint8_t *sdb = d->sdb, *w4 = d->w4, *wc = d->wc, *apl[AUX_N]; for (int j = 0; j < AUX_N; j++) apl[j] = d->aux[j];
        uint8_t *tcp[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};   /* this slab's block of the cache: sidet, sidem, rvt, rvm, nt, nm */
        if (d->tc) {
            uint8_t *b = d->tc + (size_t)(z0 / Z) * tcB;
            tcp[0] = b; b += (size_t)g_side_nc * tcS; tcp[1] = b; b += tcS;
            if (g_rv) { tcp[2] = b; b += 2 * tcS; tcp[3] = b; b += tcS; }
            tcp[4] = b; b += 7 * tcS; tcp[5] = b;
        }
#define TC_POINT() do { d->sidet = tcp[0]; d->sidem = tcp[1]; if (g_rv) { d->rvt = tcp[2]; d->rvm = tcp[3]; } d->nt = tcp[4]; d->nm = tcp[5]; } while (0)
        if (d->tc && !tchk) TC_POINT();   /* instead of the one-slab buffers (the check builds into those first) */
        else if (tchk) { d->sidet = tsv[0]; d->sidem = tsv[1]; d->rvt = tsv[2]; d->rvm = tsv[3]; d->nt = tsv[4]; d->nm = tsv[5]; }
        const int sj = z0 / Z, pipe = g_lstream && d->lbs2[0]; uint8_t *const *const lb = pipe && (sj & 1) ? d->lbs2 : d->lbs;
        if (g_lstream) {   /* this slab's label planes from the host (the phase with the gradient stencil's g_norm_s planes each side, the fibre H / V
                              planes with g_fd_r: lhalo); the kernels index window voxels */
            const int za = z0 - g_norm_s > 0 ? z0 - g_norm_s : 0, zb = z1 + g_norm_s < D ? z1 + g_norm_s : D;
#define LZA(k, y0) ((y0) - lhalo(k) > 0 ? (y0) - lhalo(k) : 0)
#define LZB(k, y1) ((y1) + lhalo(k) < D ? (y1) + lhalo(k) : D)
            if (pipe) {   /* the uploads on the aux stream, one slab ahead into the other buffer set: the PCIe copies (4 bytes a voxel per pass; 73 ms of a
                             P768 pass when they sat in the compute stream) run under the previous slab's kernels. A set is rewritten after the kernels
                             of its last slab (evl_free), the slab's kernels wait for their set (evl_up) */
                for (int q = sj ? sj + 1 : 0; q <= sj + 1 && q * Z < D; q++) {
                    const int y0 = q * Z, y1 = y0 + Z < D ? y0 + Z : D, st = q & 1;
                    uint8_t *const *const l2 = st ? d->lbs2 : d->lbs;
                    if (!q) nn_stream_wait(2, d->ev_lab[d->cur]);   /* (the host planes: this batch's label warp wrote them; ev_lab follows ev_up) */
                    nn_stream_wait(2, d->evl_free[st]);
                    /* (a plane kept on the device: its bytes are read in place; a packed one is expanded into the slab buffer) */
#define LSLAB(st_, k, dst, v0, n) do { if (!d->ldev[k]) nn_h2d_stream(st_, (dst), d->lbh[k] + (v0), (n)); else if (d->ldbits[k] != 8) nn_lab_unpack(st_, d->ldev[k], (dst), (v0), (n), d->ldbits[k]); } while (0)
                    for (int k = 0; k < NLPL; k++) if (lplane_on(k) && !(pdir && k == pkk)) LSLAB(2, k, l2[k], (size_t)LZA(k, y0) * hw, (size_t)(LZB(k, y1) - LZA(k, y0)) * hw);
                    nn_event_record(d->evl_up[st], 2);
                }
                nn_stream_wait(0, d->evl_up[sj & 1]);
            } else {
#define LSLAB0(k, dst, v0, n) do { if (!d->ldev[k]) nn_h2d_async((dst), d->lbh[k] + (v0), (n)); else if (d->ldbits[k] != 8) nn_lab_unpack(0, d->ldev[k], (dst), (v0), (n), d->ldbits[k]); } while (0)
                for (int k = 0; k < NLPL; k++) if (lplane_on(k) && !(pdir && k == pkk)) LSLAB0(k, lb[k], (size_t)LZA(k, z0) * hw, (size_t)(LZB(k, z1) - LZA(k, z0)) * hw);
            }
#define LPTR(k, off) (d->ldev[k] && d->ldbits[k] == 8 ? d->ldev[k] : lb[k] - (off))   /* (indexed by window voxel) */
            if (g_side) sdb = LPTR(0, (size_t)za * hw);
            if (g_unwrap2) { w4 = LPTR(1, vb); wc = LPTR(2, vb); }
            for (int j = 0; j < g_naux; j++) apl[j] = LPTR(3 + j, (size_t)LZA(3 + j, z0) * hw);
            if (g_lcheck) {   /* the streamed slab against the device planes */
                const uint8_t *dv[NLPL] = {d->sdb, d->w4, d->wc}, *cv[NLPL] = {sdb, w4, wc};   /* (whole-window planes; what the kernels read: slab buffers, or the device-kept planes) */
                for (int j = 0; j < g_naux; j++) { dv[3 + j] = d->aux[j]; cv[3 + j] = apl[j]; }
                static thread_local long tot, bad;   /* mgpu: debug (per thread: each GPU's own count) */
                nn_sync();
                for (int k = 0; k < NLPL; k++) { if (!lplane_on(k)) continue;   /* (no such plane: the check read a null plane and died without --rv / --ink-head) */
                    const size_t v0 = (size_t)LZA(k, z0) * hw, nb = (size_t)(LZB(k, z1) - LZA(k, z0)) * hw; uint8_t *ha = malloc(nb), *hb = malloc(nb);
                    nn_d2h(ha, cv[k] + v0, nb); nn_d2h(hb, dv[k] + v0, nb); size_t nd = 0;
                    const int cls = d->ldev[k] && d->ldbits[k] == 2;   /* (the papyrus classes: what rv_tg_k reads) */
                    for (size_t j = 0; j < nb; j++) nd += cls ? ha[j] != (hb[j] == 255 ? 255 : hb[j] >= 127 ? 254 : 0) : ha[j] != hb[j];
                    tot += (long)nb; bad += (long)nd; free(ha); free(hb); }
                if (z1 == D) fprintf(stderr, "lat stream check: pass %d, %ld of %ld slab bytes differ so far\n", pass, bad, tot);
                /* diagnostic UFSM_DUMP_DEV=PREFIX (with UFSM_LAT_STREAM=check, whole windows: no --split): the window's mid-z plane AFTER the
                   device warp, as the losses see it: PREFIX-NN.pgm, 4 panels side by side: the device CT channel (128 + 40 v) | phase byte |
                   winding mod 4 byte | papyrus / first aux plane byte (255 = unknown); UFSM_DUMP_N (8) windows (launch2 2026-11-14) */
                static int ndd = 0; const char *dpre = getenv("UFSM_DUMP_DEV"); const int zm = D / 2;
                static int dwhy = 0; if (dpre && !dwhy++) fprintf(stderr, "dump dev: D %d H %d W %d z %d..%d hsplit %d xfmt %d xs %d lat %d\n", D, H, W, z0, z1, d->hsplit, g_xfmt, g_xs, g_lat);   /* mgpu: debug */
                if (dpre && !pass && ndd < (getenv("UFSM_DUMP_N") ? atoi(getenv("UFSM_DUMP_N")) : 8) && z0 <= zm && zm < z1) {   /* (hsplit only times the uploads; the planes are whole) */
                    const size_t pl = (size_t)H * W, xb = xbytes(); uint8_t *hx = malloc(pl); uint8_t *hp[3] = {malloc(pl), malloc(pl), malloc(pl)};
                    /* the device input d->x (--gpu-input: the warped CT channel only, g_xs 1, full resolution), plane zm, min / max scaled */
                    char *cx = malloc(pl * xb); nn_d2h(cx, (const char *)d->x + (size_t)zm * pl * xb, pl * xb); float *cf = malloc(pl * sizeof(float)), lo = 1e30f, hi = -1e30f;
                    for (size_t k = 0; k < pl; k++) { float v; if (!g_xfmt) memcpy(&v, cx + 4 * k, 4); else { uint16_t u16; memcpy(&u16, cx + 2 * k, 2);
                            if (g_xfmt == 1) { _Float16 h; memcpy(&h, &u16, 2); v = (float)h; } else { uint32_t u = (uint32_t)u16 << 16; memcpy(&v, &u, 4); } }
                        cf[k] = v; if (v == v) { lo = v < lo ? v : lo; hi = v > hi ? v : hi; } }
                    for (size_t k = 0; k < pl; k++) { const int g = hi > lo ? (int)(255 * (cf[k] - lo) / (hi - lo)) : 128; hx[k] = (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g); }
                    free(cx); free(cf);
                    const uint8_t *src3[3] = {dv[0], g_unwrap2 ? dv[1] : nullptr, g_naux ? dv[3] : nullptr};
                    for (int k = 0; k < 3; k++) { if (src3[k]) nn_d2h(hp[k], src3[k] + (size_t)zm * pl, pl); else memset(hp[k], 255, pl); }
                    char path[1100]; snprintf(path, sizeof path, "%s-%02d.pgm", dpre, ndd); FILE *f = fopen(path, "wb");
                    if (f) { fprintf(f, "P5\n%d %d\n255\n", 4 * W, H);
                        for (int y = 0; y < H; y++) {
                            fwrite(hx + (size_t)y * W, 1, W, f);
                            for (int k = 0; k < 3; k++) fwrite(hp[k] + (size_t)y * W, 1, W, f);
                        }
                        fclose(f); fprintf(stderr, "dumped device window %d (source %d, mid plane z %d, input range %g..%g) to %s\n", ndd, d->srcb[d->cur], zm, lo, hi, path); }
                    ndd++; free(hx); for (int k = 0; k < 3; k++) free(hp[k]);
                }
            }
#undef LZA
#undef LZB
        }
        PT("label h2d");
        const uint8_t *const pap = g_aux_of[AUX_PAP] >= 0 ? apl[g_aux_of[AUX_PAP]] : nullptr, *const ink = g_aux_of[AUX_INK] >= 0 ? apl[g_aux_of[AUX_INK]] : nullptr,
                      *const fib = g_aux_of[AUX_FIB] >= 0 ? apl[g_aux_of[AUX_FIB]] : nullptr;   /* the registry's planes by role */
        const int q0 = z0 / 4 - 1, qc = Z / 4 + 2, qa = q0 > 0 ? q0 : 0, qb = z1 / 4 + 1 < D / 4 ? z1 / 4 + 1 : D / 4;   /* g_lat_hs: the cell planes [qa, qb) this slab reads / adds to; the rolling buffers start at plane q0 */
        if (g_lat_hs) {
            if (g_lat_dec) unet_set_latdec_range(d->u, z0 / 4, (z1 + 3) / 4);   /* (the decoder on the slab's own cells: the sub-cell rows are read per voxel there only) */
            if (unet_head_fwd_z(d->u, qa, qb, d->lgc)) { fprintf(stderr, "latent head stream: the head is not covered per slab (UFSM_LAT_HEAD_STREAM=0)\n"); abort(); }
            if (!pass && getenv("UFSM_LGC_DUMP")) {   /* diagnostic: the first statistics pass's cell logits per slab, appended: int32 qa, qb (local cells), fp16 [LNC][qb - qa][plane] */
                static thread_local int dn_[3];   /* mgpu: debug (per thread; DP threads share side -1 and its file: use one GPU or --split for this dump) */
                if (dn_[d->side + 1] < 1) { const size_t nb = (size_t)LNC * (qb - qa) * (H / 4) * (W / 4) * 2; void *hb = malloc(nb); nn_sync(); nn_d2h(hb, d->lgc, nb);
                    char fn_[1100]; snprintf(fn_, sizeof fn_, "%s%s", getenv("UFSM_LGC_DUMP"), d->side == 0 ? ".s0" : d->side == 1 ? ".s1" : ""); FILE *f = fopen(fn_, z0 ? "ab" : "wb");
                    if (f) { const int32_t q2[2] = {qa, qb}; fwrite(q2, 4, 2, f); fwrite(hb, 1, nb, f); fclose(f); } free(hb); if (z1 == D) dn_[d->side + 1]++; }
            }
            if (fsu) fsd = !nn_fstem_up_fwd(xv, D, H, W, z0, nz, unet_live_params(d->u) + unet_fstem_off(d->u), d->fs_drop ? 0 : g_fstem, g_fs_n, g_fs_ch, d->hs_lg, ns, d->lgc, qa, qb - qa, g_side_ch, LBASE);
            if (fsd) {}
            else if (fuse) for (int r = 0; r < 2; r++) { if (fr[r][1] > fr[r][0]) nn_lat_up_slab_c((const char *)d->lgc + (size_t)fr[r][0] * (qb - qa) * (H / 4) * (W / 4) * 2, 1, fr[r][1] - fr[r][0], D / 4, H / 4, W / 4, z0, nz, LGC(fr[r][0]), qa, qb - qa); }
            else nn_lat_up_slab_c(d->lgc, 1, LUPN, D / 4, H / 4, W / 4, z0, nz, d->hs_lg, qa, qb - qa);
        } else if (g_lat) nn_lat_up_slab(d->lg, unet_logits_h16(d->u), LUPN, D / 4, H / 4, W / 4, z0, nz, d->hs_lg);   /* --lat: the cell grid's logits on this slab */
        else if (unet_head_fwd_z(d->u, z0, z1, d->hs_lg)) {   /* (--single: the network's one row into the ink channel's planes) */
                   fprintf(stderr, "head slabs: the head is not covered (MX activations; UFSM_HEAD_SLAB=0)\n"); abort(); }
        if (lchk && !pass) {   /* UFSM_LAT_CHECK=1: the separable upsampling against the per-voxel kernel, every slab */
            const size_t nb = (size_t)LUPN * ns * 2; void *d2 = nn_malloc(nb); uint16_t *ha = malloc(nb), *hb = malloc(nb);
            const int was = nn_lat_set_slow(1); nn_lat_up_slab(d->lg, unet_logits_h16(d->u), LUPN, D / 4, H / 4, W / 4, z0, nz, d2); nn_lat_set_slow(was);
            nn_sync(); nn_d2h(ha, d->hs_lg, nb); nn_d2h(hb, d2, nb); nn_free(d2);
            static thread_local double mx, sq, sr; static thread_local size_t nd, nt_, n1;   /* mgpu: debug (per thread) */
            for (size_t k = 0; k < nb / 2; k++) { _Float16 x, y; memcpy(&x, ha + k, 2); memcpy(&y, hb + k, 2); const double e = fabs((double)x - (double)y); nd += ha[k] != hb[k]; n1 += abs((int)(int16_t)ha[k] - (int)(int16_t)hb[k]) > 1; if (e > mx) mx = e; sq += e * e; sr += (double)y * (double)y; }
            nt_ += nb / 2; free(ha); free(hb);
            if (z1 == D) { fprintf(stderr, "lat check: upsampling: %zu of %zu fp16 logits differ (%zu by more than one code), max |difference| %.3g, rms difference / rms %.3g\n", nd, nt_, n1, mx, sqrt(sq / (sr > 0 ? sr : 1))); mx = sq = sr = 0; nd = nt_ = n1 = 0; }
        }
        if (g_lat_hs) FT("  u head fwd + upsample"); else PT("upsample");
        if (fsd) {}
        else if (g_lat_hs && g_lat_guide == 64) nn_lat_shuffle_c(d->lgc, 1, D / 4, H / 4, W / 4, LBASE, 2, z0, nz, (char *)d->hs_lg + (size_t)g_side_ch * ns * 2, qa, qb - qa);
        else if (g_lat && g_lat_guide == 64) nn_lat_shuffle(d->lg, unet_logits_h16(d->u), D / 4, H / 4, W / 4, LBASE, 2, z0, nz, (char *)d->hs_lg + (size_t)g_side_ch * ns * 2);   /* the sub-cell head */
        else if (g_lat && g_lat_guide && !fside) LGUIDE(0);   /* --lat-guide: the side channels' sub-cell terms from the CT */
        if (g_lat_nsub > 2) { if (g_lat_hs) lat_sub_extra(0, d->lgc, 1, D / 4, H / 4, W / 4, z0, nz, d->hs_lg, ns, nullptr, qa, qb - qa);
                              else lat_sub_extra(0, d->lg, unet_logits_h16(d->u), D / 4, H / 4, W / 4, z0, nz, d->hs_lg, ns, nullptr, 0, 0); }
        if (g_lat_hs) { FT("  u guide / shuffle"); PT("upsample"); }
        if (!fsd && g_fstem && !d->fs_drop && nn_fstem_fwd(xv, D, H, W, z0, nz, unet_live_params(d->u) + unet_fstem_off(d->u), g_fstem, g_fs_n, g_fs_ch, d->hs_lg, ns)) { fprintf(stderr, "--fstem: slab shape\n"); abort(); }
        if (g_fstem) FT("  u fine stem fwd");
        if (!pass && !d->hs_train && getenv("UFSM_PARITY_DUMP")) parity_dump_slab(d, z0, nz, D, H, W);   /* (diagnostic: the parity audit's validation logits) */
        const shape5 one = {1, 1, nz, H, W}, two = {1, 2, nz, H, W}, seven = {1, 7, nz, H, W};
        static int tgf_on = -1; if (tgf_on < 0) tgf_on = !getenv("UFSM_SLAB_TG") || ufsm_env_on("UFSM_SLAB_TG");   /* (UFSM_SLAB_TG=0: the five kernels) */   /* mgpu: env */
        const int tgf = !g_single && tgf_on && !tskip && !g_ptrunc_on && !pdir && (!g_rv || pap);   /* the phase-derived targets in one kernel (nn_slab_targets, byte-identical) */
        if (tgf) nn_slab_targets(sdb, g_rv ? pap : nullptr, D, H, W, g_norm_s, dens_scale_win(d->um), g_dens_code, d->um, g_packed_um, g_packed_w, g_rv ? g_rv_vw : 1.f,
                                 d->sidet, d->sidem, g_rv ? d->rvt : nullptr, d->rvm, d->nt, d->nm, z0, z1);
        else if (!tskip && !g_single) nn_phase_targets(sdb + vb, ns, d->sidet, d->sidem);   /* (--single: no phase-derived targets) */
        FT("  t phase targets");
        if (g_rv && !tskip && !tgf) {   /* --rv: the side slot's targets (the phase targets above stay for the winding mod 4 / gradient terms) */
            if (pdir) nn_rv_targets_p2(sdb + vb, d->ldev[pkk], vb, ns, d->rvt, d->rvm); else nn_rv_targets(sdb + vb, pap + vb, ns, d->rvt, d->rvm);
            FT("  t rv targets");
            if (g_packed_w > 1) nn_packed_mask_z(sdb, D, H, W, g_norm_s, d->um, g_packed_um, g_packed_w, d->rvm, z0, z1);   /* packed sheets weigh more */
            FT("  t packed mask (rv)");
            if (g_rv_vw != 1.f) nn_rv_verso_w(d->rvt, d->rvm, ns, g_rv_vw);
        }
        if (g_rv && !tskip && g_contact_w > 1.f) nn_contact_mask_z(sdb, D, H, W, g_norm_s, d->um, g_contact_um, g_contact_w, d->rvm, z0, z1);   /* touching sheets (after the packed weight) */
        uint8_t *const st = g_rv == 1 ? d->rvt : d->sidet, *const sm = g_rv == 1 ? d->rvm : d->sidem;   /* the side slot's targets / mask (--rv 1: recto / verso) */
        if (g_rv && !pass && z0 == 0 && ufsm_env_on("UFSM_RV_CHECK")) {   /* what the rv loss reads on this slab: recto / verso / void / masked counts */
            uint8_t *h = malloc(3 * ns); nn_sync(); nn_d2h(h, d->rvt, 2 * ns); nn_d2h(h + 2 * ns, d->rvm, ns);
            size_t nr = 0, nv = 0, nvo = 0, nm = 0; for (size_t k = 0; k < ns; k++) { if (!h[2 * ns + k]) { nm++; continue; } if (h[k]) nr++; else if (h[ns + k]) nv++; else nvo++; }
            uint8_t *ph = malloc(ns), *pp = malloc(ns); nn_d2h(ph, sdb + vb, ns); nn_d2h(pp, pap + vb, ns);
            size_t pk = 0, pr = 0, pap = 0, pu = 0; for (size_t k = 0; k < ns; k++) { pk += ph[k] < 252; pr += ph[k] < 126; pap += pp[k] != 255 && pp[k] >= 127; pu += pp[k] == 255; }
            fprintf(stderr, "rv check (GPU %d): slab %zu voxels: recto %zu verso %zu void %zu masked %zu (mask weights max %d); phase known %zu (recto half %zu), papyrus %zu, papyrus unknown %zu\n",
                    d->dev, ns, nr, nv, nvo, nm, 0, pk, pr, pap, pu);
            free(h); free(ph); free(pp);
        }
        if (g_ptrunc_on && !tskip) nn_phase_trunc(LGC(g_side_ch), LGC(g_side_ch + 1), d->sidet, d->sidem, ns, g_ptrunc_tau, g_ptrunc_kappa);   /* robust phase loss (both passes: the same mask) */
        if (g_packed_w > 1 && !tskip && !tgf && !g_single) nn_packed_mask_z(sdb, D, H, W, g_norm_s, d->um, g_packed_um, g_packed_w, d->sidem, z0, z1);   /* packed sheets weigh more */
        if (g_sheet_hi > 0 && !tskip && !g_single) nn_sheet_mask_z(sdb, D, H, W, g_norm_s, g_sheet_lo, g_sheet_hi, d->sidem, z0, z1);   /* labelled sheet voxels: weight by the spacing (after the fused targets too) */
        FT("  t packed mask (side)");
        if (!tskip && !tgf && !g_single) nn_unwrap_targets2_z(sdb, D, H, W, g_norm_s, dens_scale_win(d->um), g_dens_code, d->um, g_packed_um, g_packed_w, d->nt, d->nm, z0, z1); FT("  t normal targets");
        if (tchk) {   /* the planes just built in the one-slab buffers against the cache's, then on with the cache as a training step would */
            const size_t nb[6] = {(size_t)g_side_nc * ns, ns, g_rv ? 2 * ns : 0, g_rv ? ns : 0, 7 * ns, ns}; static const char *const nm6[6] = {"phase targets", "phase mask", "rv targets", "rv mask", "normal targets", "normal mask"};
            nn_sync();
            for (int k = 0; k < 6; k++) { if (!nb[k]) continue;
                uint8_t *ha = malloc(nb[k]), *hb = malloc(nb[k]); nn_d2h(ha, tsv[k], nb[k]); nn_d2h(hb, tcp[k], nb[k]);
                if (memcmp(ha, hb, nb[k])) { size_t q = 0; while (ha[q] == hb[q]) q++;
                    fprintf(stderr, "target cache check: slab z %d..%d, %s: the cached plane differs from the rebuilt one at byte %zu of %zu (%d vs %d)\n", z0, z1, nm6[k], q, nb[k], hb[q], ha[q]); abort(); }
                tchk_n += nb[k]; free(ha); free(hb); }
            if (z1 == D) fprintf(stderr, "target cache check: %zu bytes of cached targets and masks equal the rebuilt ones so far\n", tchk_n);
            TC_POINT();
        }
        if (lchk && !pass) {   /* UFSM_LAT_CHECK=1: how dense the supervision is (slabs with every mask zero could skip their kernels: none in the rv recipe) */
            uint8_t *h = malloc(3 * ns); nn_sync(); nn_d2h(h, d->sidem, ns); nn_d2h(h + ns, sm, ns); nn_d2h(h + 2 * ns, d->nm, ns);
            static size_t nsl, nemp, nvox, nsup[3]; size_t c[3] = {0, 0, 0};
            for (int q = 0; q < 3; q++) for (size_t k = 0; k < ns; k++) c[q] += h[q * ns + k] != 0;
            nsl++; nemp += !(c[0] | c[1] | c[2]); nvox += ns; for (int q = 0; q < 3; q++) nsup[q] += c[q];
            if (z1 == D) { fprintf(stderr, "lat check: supervised voxels: phase %.1f%% side %.1f%% normal %.1f%%, %zu of %zu slabs with none\n", 100. * nsup[0] / nvox, 100. * nsup[1] / nvox, 100. * nsup[2] / nvox, nemp, nsl);
                           nsl = nemp = nvox = 0; nsup[0] = nsup[1] = nsup[2] = 0; }
            free(h);
        }
        if (!g_single) { hs_clip(d, pass, d->sidem, z0, z1, hw); if (g_rv) hs_clip(d, pass, d->rvm, z0, z1, hw); hs_clip(d, pass, d->nm, z0, z1, hw); }   /* (g_lsplit: this half's voxels) */
        PT("targets");
        if (!pass) {
            if (isw && isf_dev_take(&d->isf, d->u, isw, z0, z1, hw)) { fprintf(stderr, "ink surf: the slab's features are not covered (unet_head_feat_z; MX activations)\n"); exit(1); }
            if (!g_unwrap2) {
                nn_loss_stats_acc(LGC(0), d->t + vb, d->m + vb, d->w, one, d->hs_ds);
                nn_loss_stats_acc(LGC(1), d->t + l3 + vb, d->pm + vb, d->w + 1, one, d->hs_ds + 5);
            } else if (!g_single) nn_wind4_stats(LGC(g_w4_ch), LGC(g_w4_ch + 1), w4 + vb, wc + vb, d->sidem, ns, d->w4ds);
            FT("  s wind4 stats");
            if (g_ink2) { nn_ink_targets_smooth(ink + vb, ns, d->inkt, d->inkm, g_ink_smooth); if (g_ink_air && pap) nn_ink_air(pap + vb, ns, z0 + mil_zoff(d), H, W, g_ink_air, g_ink_smooth, d->inkt, d->inkm); if (g_inkneg_on && d->hs_train) nn_ink_neg(ink, vb, ns, D, H, W, g_inkneg_R, LGC(g_ink2_ch), g_inkneg_thr, d->inkm, 0); hs_clip(d, pass, d->inkm, z0, z1, hw); if (src_surf_only(si)) nn_zero(d->inkm, ns); nn_loss_stats_acc_e(LGC(g_ink2_ch), d->inkt, d->inkm, d->inkw, one, d->hs_ds + 5, d->hs_ent + HE_INK); if (g_inkpu) nn_inkpu_stats(LGC(g_ink2_ch), ink + vb, d->inkm, ns, g_pucfg.ylo, g_pucfg.yhi, d->puacc); }
            int mz0, mnz; size_t mbo;
            if (nmil && mil_clip(d, 0, z0, nz, hw, &mz0, &mnz, &mbo) && ink_mil_fwd_slab(LGC(g_ink2_ch) + mbo, 0, mz0, mnz, MD, H, W, mrays, nmil, g_mil_R, g_mil_step, d->milacc, nullptr)) { fprintf(stderr, "ink mil: fwd_slab failed\n"); exit(1); }   /* (the logits: fp16) */   /* --ink-head (the recto / ink v1 slots are free) */
            if (mck) { _Float16 *h = malloc(ns * 2); nn_sync(); nn_d2h(h, LGC(g_ink2_ch), ns * 2); for (size_t q = 0; q < ns; q++) mlg[vb + q] = (float)h[q]; free(h); nn_d2h(mink + vb, ink + vb, ns); }   /* (+ the ink target plane the loss reads) */
            if (g_fibh) { FIBH_TARGETS(); FIBH_LOSS(0); }   /* --fib-head: the H / V masks (sums 74, 79), the direction (84) */
            float pw0 = 1.f, rw0 = 0.f; int u70 = -1; if (fuse) nn_loss_cfg_get(&pw0, &rw0, &u70);
            if (g_single) ;   /* (the ink head's statistics above only) */
            else if (fside) { nn_lat_fuse_stats(d->lgc, 1, qa, qb - qa, D / 4, H / 4, W / 4, z0, nz, g_side_ch, 2, 1, g_cout, xv, st, sm, d->sidew, pw0, -1, d->hs_ds + 10, light); nn_ent_acc(st, sm, 2, ns, d->hs_ent + HE_SIDE); }
            else {
                nn_loss_stats_acc_e(LGC(g_side_ch), st, sm, d->sidew, two, d->hs_ds + 10, d->hs_ent + HE_SIDE);
                if (g_side == 2 && g_rv != 1) nn_pair_angerr(LGC(g_side_ch), LGC(g_side_ch + 1), st, sm, ns, d->hs_ent + HE_ANG);   /* the phase pair's angle error (log) */
            }
            if (g_rv == 2) nn_loss_stats_acc_e(LGC(g_rv_ch), d->rvt, d->rvm, d->sidew, two, d->hs_ds + 64, d->hs_ent + HE_RV);   /* --rv 2: recto / verso on its own pair */
            FT("  s side stats");
            if (fuse) { nn_lat_fuse_stats(d->lgc, 1, qa, qb - qa, D / 4, H / 4, W / 4, z0, nz, g_norm_ch, 7, 0, -1, nullptr, d->nt, d->nm, d->nw, pw0, u70, d->hs_ds + 20, light); nn_ent_acc(d->nt, d->nm, 7, ns, d->hs_ent + HE_NORM); }
            else if (!g_single) { nn_set_loss_dgap(6, dgt); nn_loss_stats_acc_e(LGC(g_norm_ch), d->nt, d->nm, d->nw, seven, d->hs_ds + 20, d->hs_ent + HE_NORM); nn_set_loss_dgap(-1, 0); }
            if (g_dvn) nn_dvar_stats(LGC(g_norm_ch + 6), LGC(g_dv_ch), d->nt + 6 * ns, d->nm, ns, dgt, g_dv_beta, d->dvacc);   /* (the density's NLL sums: before nothing overwrites the logits) */
            if (g_fibn) nn_fibn(LGC(g_norm_ch), ns, fib, D, H, W, z0, z1, g_fibn_r, g_fibn_thr, g_fibn_unsup ? d->nm : nullptr, d->fibacc, nullptr, nullptr, 0, 0);   /* (the window's fibre voxels: the gradient's mean) */
            FT("  s normal stats");
            if (g_pg_lambda > 0) nn_pgrad_slab(d->hs_train ? nullptr : LGC(g_side_ch), d->hs_train ? nullptr : LGC(g_side_ch + 1), sdb, d->sidem, D, H, W, z0, z1, g_norm_s, g_pg_dist, g_pg_nd, g_pg_angle, g_pg_mask, d->hs_ds + 56, nullptr);
            if (g_topo_lambda > 0) nn_topo_slab(d->hs_train ? nullptr : LGC(g_side_ch), d->hs_train ? nullptr : LGC(g_side_ch + 1), sdb, d->sidem, D, H, W, z0, z1, g_norm_s, g_topo_len, g_topo_k, d->topo_off, d->topo_ds, nullptr);   /* (training: the ray weights only) */   /* (training: the pair weights only; the loss sum comes from the gradient pass, + 58) */
            PT("losses");
            if (pipe) nn_event_record(d->evl_free[sj & 1], 0);
            continue;
        }
        if (!g_unwrap2) {
            nn_loss_grad_only(LGC(0), d->t + vb, d->m + vb, d->w, one, d->hs_dice, LGC(0), d->scratch);
            nn_loss_grad_only(LGC(1), d->t + l3 + vb, d->pm + vb, d->w + 1, one, g_ink_dice, LGC(1), d->iscratch);
            if (g_ink_lambda != 1.f) nn_loss_grad_scale(LGC(1), ns, g_ink_lambda);
        } else if (!g_single) nn_wind4_grad(LGC(g_w4_ch), LGC(g_w4_ch + 1), w4 + vb, wc + vb, d->sidem, ns, d->w4fin, g_w4_lambda * src_head_w(si, SH_WIND4), LGC(g_w4_ch), LGC(g_w4_ch + 1));
        FT("  g wind4 grad");
        if (g_ink2) {   /* --ink-head: soft BCE over the known ink voxels, times --ink-lambda x the source's "ink_weight" */
            nn_ink_targets_smooth(ink + vb, ns, d->inkt, d->inkm, g_ink_smooth);
            if (g_ink_air && pap) nn_ink_air(pap + vb, ns, z0 + mil_zoff(d), H, W, g_ink_air, g_ink_smooth, d->inkt, d->inkm);   /* --ink-air: + the air lattice as ink 0 */
            if (g_inkneg_on && d->hs_train) nn_ink_neg(ink, vb, ns, D, H, W, g_inkneg_R, LGC(g_ink2_ch), g_inkneg_thr, d->inkm, 1);   /* --ink-neg-guard / --ink-neg-gate (both passes: the same mask; counted here) */
            hs_clip(d, pass, d->inkm, z0, z1, hw);
            if (src_surf_only(si)) nn_zero(d->inkm, ns);   /* (a surf_only source: the teacher pixels train the surface head only; no known ink voxel) */
            const float iw = g_ink_lambda * (si >= 0 && g_S && si < g_S->n ? (float)g_S->src[si].ink_weight : 1.f) * src_head_w(si, SH_INK);
            if (g_inkpu) {   /* --ink-loss brier-nnpu: W x the BCE (+ dice) and the PU gradient, from the logits before the BCE overwrites them */
                if (!nn_get_loss_grad_h16()) { fprintf(stderr, "--ink-loss brier-nnpu: needs the 16-bit loss gradients of the head slabs\n"); exit(1); }
                const int bf = !nn_get_f16(); const float mul = iw * nn_get_grad_scale();
                if (g_inkpu_bce > 0) {
                    if (d->pulg_n < ns * 2) { nn_free(d->pulg); d->pulg = nn_malloc_try(ns * 2); d->pulg_n = d->pulg ? ns * 2 : 0;
                        if (!d->pulg) { fprintf(stderr, "--ink-loss brier-nnpu: no device memory for the slab's logit copy (%zu bytes)\n", ns * 2); exit(1); } }
                    nn_d2d_async(d->pulg, LGC(g_ink2_ch), ns * 2);
                    nn_loss_grad_only_s(LGC(g_ink2_ch), d->inkt, d->inkm, d->inkw, one, g_ink_dice, LGC(g_ink2_ch), d->iscratch, iw * g_inkpu_bce);
                    nn_inkpu_grad(d->pulg, bf, ink + vb, d->inkm, ns, d->pucoef, g_pucfg.ylo, g_pucfg.yhi, mul, 1, LGC(g_ink2_ch));
                } else nn_inkpu_grad(LGC(g_ink2_ch), bf, ink + vb, d->inkm, ns, d->pucoef, g_pucfg.ylo, g_pucfg.yhi, mul, 0, LGC(g_ink2_ch));   /* (in place) */
            } else
            nn_loss_grad_only_s(LGC(g_ink2_ch), d->inkt, d->inkm, d->inkw, one, g_ink_dice, LGC(g_ink2_ch), d->iscratch, iw);   /* (--ink-dice: + w x the soft dice of the window's known voxels; x iw in the kernel) */
            uint16_t *mgb = mck && nn_get_loss_grad_h16() ? malloc(ns * 2) : nullptr; if (mgb) { nn_sync(); nn_d2h(mgb, LGC(g_ink2_ch), ns * 2); }
            int mz0, mnz; size_t mbo;
            if (nmil && nn_get_loss_grad_h16() && mil_clip(d, 1, z0, nz, hw, &mz0, &mnz, &mbo) && ink_mil_bwd_slab(d->milacc, mz0, mnz, MD, H, W, mrays, nmil, g_mil_R, g_mil_step, LGC(g_ink2_ch) + mbo, !nn_get_f16(), nullptr)) { fprintf(stderr, "ink mil: bwd_slab failed (slab z %d + %d, %d rays; the cause above)\n", mz0, mnz, nmil); exit(1); }   /* (adds the MIL gradient: fin scaled it to the storage's gradient scale) */
            if (mgb) {   /* the slab's MIL gradient (after - before, 16-bit) against the host's */
                const int gbf = !nn_get_f16(); uint16_t *ga = malloc(ns * 2); nn_sync(); nn_d2h(ga, LGC(g_ink2_ch), ns * 2);
                if (!z0) merr = mmax = mref2 = mmaxd = mulp = 0;
                for (size_t q = 0; q < ns; q++) {
                    float a, bq; if (gbf) { uint32_t ua = (uint32_t)ga[q] << 16, ub = (uint32_t)mgb[q] << 16; memcpy(&a, &ua, 4); memcpy(&bq, &ub, 4); }
                    else { _Float16 ha, hb; memcpy(&ha, &ga[q], 2); memcpy(&hb, &mgb[q], 2); a = (float)ha; bq = (float)hb; }
                    const double r = mref[vb + q], er = fabs((double)(a - bq) - r), u = ldexp(fabs(a) > fabs(bq) ? fabs(a) : fabs(bq), gbf ? -7 : -10);
                    merr += er * er; mref2 += r * r; if (er > mmaxd) mmaxd = er; if (fabs(r) > mmax) mmax = fabs(r); if (er > mulp + u) mulp = er - u;   /* (mulp: beyond one 16-bit ulp of the larger value) */
                }
                free(ga); free(mgb);
                if (z1 == D) fprintf(stderr, "mil check: gradient rms difference / rms %.3g, max |difference| %.3g of max |gradient| %.3g, beyond one 16-bit ulp %.3g (%d rays)\n",
                                     sqrt(merr / (mref2 > 0 ? mref2 : 1)), mmaxd, mmax, mulp, nmil);
            }
        }
        if (g_fibh) {   /* --fib-head: the three BCE gradients, times lambda x the source's "fibre" head weight */
            const float fw = g_fibh_lambda * src_head_w(si, SH_FIBRE);
            FIBH_TARGETS(); FIBH_LOSS_S(1, fw);   /* (x fw in the gradient kernels: no separate scale pass over the 9 channels) */
        }
        if (g_pad_ch >= 0 && !g_single && LUPN > g_pad_ch) nn_zero(LGC(g_pad_ch), (size_t)(g_cout - g_pad_ch) * ns * 2);   /* (the pad outputs: no gradient; LUPN: not upsampled or adjoined at all) */
        if (g_pg_lambda > 0) nn_pgrad_slab(LGC(g_side_ch), LGC(g_side_ch + 1), sdb, d->sidem, D, H, W, z0, z1, g_norm_s, g_pg_dist, g_pg_nd, g_pg_angle, g_pg_mask, d->hs_ds + 58, d->pg_acc);
        if (g_topo_lambda > 0) nn_topo_slab(LGC(g_side_ch), LGC(g_side_ch + 1), sdb, d->sidem, D, H, W, z0, z1, g_norm_s, g_topo_len, g_topo_k, d->topo_off, d->topo_ds + 4, d->topo_acc);   /* (before the BCE gradient overwrites the logits; the loss sums of the step into + 4) */   /* (before the BCE gradient overwrites the logits; its sums go to + 58: the logged loss of a training step) */
        const float lside = g_side_lambda * src_head_w(si, g_rv == 1 ? SH_RV : SH_PHASE);   /* (x 1: the same floats) */
        if (!fside && !g_single) nn_loss_grad_only_s(LGC(g_side_ch), st, sm, d->sidew, two, 0.f, LGC(g_side_ch), d->sscratch, lside);   /* (x lside in the kernel) */
        FT("  g side grad");
        if (g_rv == 2) {   /* --rv 2: the recto / verso pair's BCE gradient, times --rv-lambda x the source's weight */
            const float lrv = g_rv_lambda * src_head_w(si, SH_RV);
            nn_loss_grad_only_s(LGC(g_rv_ch), d->rvt, d->rvm, d->sidew, two, 0.f, LGC(g_rv_ch), d->rvscratch, lrv);
        }
        if (g_pg_lambda > 0) nn_pgrad_apply(LGC(g_side_ch), LGC(g_side_ch + 1), d->pg_acc, ns, d->hs_ds + 56, g_pg_lambda);
        if (g_topo_lambda > 0) nn_pgrad_apply(LGC(g_side_ch), LGC(g_side_ch + 1), d->topo_acc, ns, d->topo_ds, g_topo_lambda * src_head_w(si, SH_PHASE));   /* (x lambda / the statistics pass's sum w) */
        if (g_fibn) { nn_zero(d->fibnl, sizeof(unsigned)); nn_fibn(LGC(g_norm_ch), ns, fib, D, H, W, z0, z1, g_fibn_r, g_fibn_thr, g_fibn_unsup ? d->nm : nullptr, d->fibacc, d->fiblist, d->fibnl, d->fibcap, 1); }   /* (reads the logits: before the in-place gradient) */
        const float lnorm = g_norm_lambda * src_head_w(si, SH_NORMAL), ldens = g_dens_lambda * src_head_w(si, SH_DENSITY);
        if (g_dvn) nn_dvar_grad(LGC(g_norm_ch + 6), LGC(g_dv_ch), d->nt + 6 * ns, d->nm, ns, dgt, g_dv_beta, g_dv_lambda * src_head_w(si, SH_DENSITY), d->dvacc, g_dv_mean ? d->dvaf : nullptr);   /* (reads the density logits: before their in-place gradient) */
        if (!fuse && !g_single) { nn_set_loss_dgap(6, dgt); nn_loss_grad_only_s(LGC(g_norm_ch), d->nt, d->nm, d->nw, seven, 0.f, LGC(g_norm_ch), d->nscratch, ldens == lnorm ? lnorm : 1.f); nn_set_loss_dgap(-1, 0); }   /* (one weight: x lnorm in the kernel) */
        FT("  g normal grad");
        if (fuse || ldens == lnorm || g_single) ;
        else {   /* --density-lambda: the 6 normal channels at --normal-lambda, the density channel (+ 6) at its own weight */
            if (lnorm != 1.f) nn_loss_grad_scale(LGC(g_norm_ch), 6 * ns, lnorm);
            if (ldens != 1.f) nn_loss_grad_scale(LGC(g_norm_ch + 6), ns, ldens);
        }
        if (g_dvn && g_dv_mean) nn_dvar_scale(LGC(g_norm_ch + 6), d->dvaf, ns);   /* --density-nll-mean 1: the density BCE's gradient x a / mean(a) */
        if (g_fibn) nn_fibn_apply(d->fiblist, d->fibnl, d->fibcap, d->fibacc, g_fibn_lambda * src_head_w(si, SH_FIBRE), LGC(g_norm_ch), ns);   /* + lambda / count x the fibre term */
        if (hz) {   /* (the slab's voxel gradients are complete here: before the adjoints read them) */
            if (!fside && !g_single) for (int c = 0; c < 2; c++) nn_h16_zero_count(LGC(g_side_ch + c), sm, nullptr, nullptr, ns, d->hsz);
            if (g_rv == 2) for (int c = 0; c < 2; c++) nn_h16_zero_count(LGC(g_rv_ch + c), d->rvm, nullptr, nullptr, ns, d->hsz + 3);
            if (g_unwrap2 && !g_single) for (int c = 0; c < 2; c++) nn_h16_zero_count(LGC(g_w4_ch + c), d->sidem, wc + vb, w4 + vb, ns, d->hsz + 6);
            if (g_ink2) nn_h16_zero_count(LGC(g_ink2_ch), d->inkm, nullptr, nullptr, ns, d->hsz + 9);
        }
        PT("losses");
        if (g_lat && g_lat_guide == 8) nn_zero((char *)d->hs_lg + (size_t)g_cout * ns * 2, (size_t)(24 - g_cout) * ns * 2);   /* (the unused outputs: no gradient) */
        if (g_lat_hs) {   /* the slab's gradient into the rolling planes [q0, q0 + qc); the planes no later slab adds to ([q0, z1 / 4 - 1), to the end at the last
                             slab) through the head's backward; the last two carried to the front for the next slab */
            const size_t pl = (size_t)(H / 4) * (W / 4); const int f0 = qa, f1 = z1 == D ? D / 4 : z1 / 4 - 1;
            if (z0 == 0) nn_zero(d->latg, (size_t)LGFC * qc * pl * 4);
            if (g_fstem && !d->fs_drop) {   /* (before the adjoints reuse the planes; g_lsplit: the owned planes only, the weights' sums add across the GPUs) */
                int a = 0, b = D; hs_keep(d, 0, &a, &b); a = a > z0 ? a : z0; b = b < z1 ? b : z1;
                if (b > a) nn_fstem_bwd(xv, D, H, W, a, b - a, unet_live_params(d->u) + unet_fstem_off(d->u), g_fstem, g_fs_n, g_fs_ch, (const char *)d->hs_lg + (size_t)(a - z0) * hw * 2, ns, unet_grad_ptr(d->u) + unet_fstem_off(d->u));
            }
            if (g_fstem) FT("  a fine stem bwd");
            if (g_lat_guide == 64) { nn_lat_shuffle_adj_c((char *)d->hs_lg + (size_t)g_side_ch * ns * 2, D / 4, H / 4, W / 4, LBASE, 2, z0, nz, d->latgl, q0, qc);
                                     if (g_lat_nsub > 2) lat_sub_extra(1, nullptr, 1, D / 4, H / 4, W / 4, z0, nz, d->hs_lg, ns, d->latgl, q0, qc); }
            else if (g_lat_guide && !fside) LGUIDE(1);
            FT("  a guide / shuffle adjoint");   /* the coefficient planes' gradients (the guided heads: every output is interpolated, all through the fp32 sums) */
            if (fuse) {   /* the fused groups straight from the cell logits (before the slab adjoint takes the normal targets as its scratch) */
                float pw, rw; int u7; nn_loss_cfg_get(&pw, &rw, &u7);
                const float ls = lside, ln[7] = {lnorm, lnorm, lnorm, lnorm, lnorm, lnorm, ldens};
                if (fside) nn_lat_fuse_grad(d->lgc, 1, qa, qb - qa, D / 4, H / 4, W / 4, z0, nz, g_side_ch, 2, 1, g_cout, xv, st, sm, d->sidew, d->sscratch, pw, rw, -1, &ls, d->fpart, d->latg, q0, qc, light ? d->hs_ds + 10 : nullptr);
                FT("  f fused side");
                nn_lat_fuse_grad(d->lgc, 1, qa, qb - qa, D / 4, H / 4, W / 4, z0, nz, g_norm_ch, 7, 0, -1, nullptr, d->nt, d->nm, d->nw, d->nscratch, pw, rw, u7, ln, d->fpart, d->latg, q0, qc, light ? d->hs_ds + 20 : nullptr);
                FT("  f fused normal");
                for (int r = 0; r < 2; r++) if (fr[r][1] > fr[r][0]) nn_lat_up_adj_c(LGC(fr[r][0]), fr[r][1] - fr[r][0], D / 4, H / 4, W / 4, z0, nz, d->latg + (size_t)fr[r][0] * qc * pl, d->nt, q0, qc);
            } else nn_lat_up_adj_c(d->hs_lg, LUPN, D / 4, H / 4, W / 4, z0, nz, d->latg, d->nt, q0, qc);
            PT("adjoint");
            if (f1 > f0) {
                nn_lat_grad_fin(d->latg, LGFC, d->latgl, LNC, pl, qc, f0 - q0, f1 - f0, d->latgc);
                hs_zero_halo_cells(d, d->latgc, LNC, f0, f1, pl);   /* (g_lsplit: the other GPU's cells) */
                if (hz) nn_h16_zero_count(d->latgc, nullptr, nullptr, nullptr, (size_t)LNC * (f1 - f0) * pl, d->hsz + 12);
                if (d->gc_on) nn_gram16(d->latgc, 0, LNC, (size_t)(f1 - f0) * pl, (size_t)(f1 - f0) * pl, d->gcS);   /* --grad-cos: the head input's task dots */
                if (getenv("UFSM_LATG_DUMP")) {   /* the finished coarse gradient planes of every slab of the first step, appended (fp16; fused against chain) */
                    static int done_[3], nth = -1; int *const dp_ = &done_[d->side + 1]; int done = *dp_; if (nth < 0) nth = getenv("UFSM_LATG_STEP") ? atoi(getenv("UFSM_LATG_STEP")) - 1 : 0;   /* (UFSM_LATG_STEP=n: the nth gradient pass instead) */
                    if (done == nth) { const size_t nb = (size_t)LNC * (f1 - f0) * pl * 2; void *hb = malloc(nb); nn_sync(); nn_d2h(hb, d->latgc, nb);
                        char fn_[1100]; snprintf(fn_, sizeof fn_, "%s%s", getenv("UFSM_LATG_DUMP"), d->side == 0 ? ".s0" : d->side == 1 ? ".s1" : ""); FILE *f = fopen(fn_, z0 ? "ab" : "wb");   /* (a split half: its own file) */ if (f) { fwrite(hb, 1, nb, f); fclose(f); } free(hb); }
                    if (z1 == D && done <= nth) *dp_ = done + 1;
                }
                if (unet_head_bwd_z(d->u, f0, f1, d->latgc, z0 == 0)) { fprintf(stderr, "latent head stream: the head backward is not covered per slab (UFSM_LAT_HEAD_STREAM=0)\n"); abort(); }
            }
            if (z1 < D) nn_lat_grad_carry(d->latg, LGFC, d->latgl, LNC, pl, qc, Z / 4, 2);
            nn_ptick("p1 head conv backward (slab)");
            if (pipe) nn_event_record(d->evl_free[sj & 1], 0);
            continue;
        }
        if (g_lat && g_lat_guide == 64) { nn_lat_shuffle_adj((char *)d->hs_lg + (size_t)g_side_ch * ns * 2, D / 4, H / 4, W / 4, LBASE, 2, z0, nz, d->latgl);
                                          if (g_lat_nsub > 2) lat_sub_extra(1, nullptr, 1, D / 4, H / 4, W / 4, z0, nz, d->hs_lg, ns, d->latgl, 0, 0); }
        else if (g_lat && g_lat_guide) LGUIDE(1);   /* the coefficient planes' gradients */
        if (g_lat) nn_lat_up_adj(d->hs_lg, LUPN, D / 4, H / 4, W / 4, z0, nz, d->latg, d->nt);   /* (scratch: the normal targets, 7 bytes a voxel, are done for this slab; any channel count: groups of 28) */   /* --lat: the slab's gradient onto the cell grid */
        else { if (d->gc_on) nn_gram16(d->hs_lg, !nn_get_f16(), g_cout, ns, ns, d->gcS);
               if (isw) isf_resolve(d);
               if (isw && d->isf_got && isf_dev_put(&d->isf, d->u, isw, z0, z1, hw)) { fprintf(stderr, "ink surf: out of GPU memory for the feature-gradient rows\n"); exit(1); }
               if (unet_head_bwd_z(d->u, z0, z1, d->hs_lg, z0 == 0)) { fprintf(stderr, "head slabs: the fused head backward is not covered (UFSM_HEAD_SLAB=0%s)\n", isw ? "; --ink-surf: the head's rows + the feature rows" : ""); abort(); }
               if (isw) unet_set_head_feat_grad_z(d->u, nullptr); }
        if (lchk) {   /* UFSM_LAT_CHECK=1: the separable adjoint against the per-voxel gather (the slab's gradient is still in hs_lg) */
            static float *gc2; const size_t nc = (size_t)LNC * (D / 4) * (H / 4) * (W / 4);   /* (every cell channel: the guided heads have more than the task's) */
            if (!gc2) gc2 = nn_malloc(nc * 4);
            if (z0 == 0) nn_zero(gc2, nc * 4);
            const int was = nn_lat_set_slow(1); nn_lat_up_adj(d->hs_lg, LUPN, D / 4, H / 4, W / 4, z0, nz, gc2, nullptr); nn_lat_set_slow(was);
            if (z1 == D) {
                float *ha = malloc(nc * 4), *hb = malloc(nc * 4); nn_sync(); nn_d2h(ha, d->latg, nc * 4); nn_d2h(hb, gc2, nc * 4);
                double mx = 0, mb = 0, sq = 0, sr = 0; for (size_t k = 0; k < nc; k++) { const double e = fabs((double)ha[k] - hb[k]); if (e > mx) mx = e; if (fabs(hb[k]) > mb) mb = fabs(hb[k]); sq += e * e; sr += (double)hb[k] * hb[k]; }
                fprintf(stderr, "lat check: adjoint: max |difference| %.3g of max |gradient| %.3g, rms difference / rms %.3g\n", mx, mb, sqrt(sq / (sr > 0 ? sr : 1)));
                free(ha); free(hb);
            }
        }
        PT("adjoint");
        if (pipe) nn_event_record(d->evl_free[sj & 1], 0);
#undef TC_POINT
#undef LGC
#undef PT
#undef FT
    }
    if (!pass) {
        const shape5 w1 = {1, 1, D, H, W}, w2 = {1, 2, D, H, W}, w7 = {1, 7, D, H, W};
#define WWS(k) (g_win_weight && d->hs_train ? (k) : -1)   /* --win-weight: training windows only (validation neither weighted nor counted) */
        if (!g_unwrap2) {
            nn_loss_stats_fin_w(d->hs_ds, d->w, w1, d->scratch, WWS(WW_PHASE));
            nn_loss_stats_fin_w(d->hs_ds + 5, d->w + 1, w1, d->iscratch, g_ink2 ? -1 : WWS(WW_INK));
        } else if (!g_single) nn_wind4_fin_w(d->w4ds, d->w4fin, WWS(WW_W4));
        if (g_ink2) nn_loss_stats_fin_w(d->hs_ds + 5, d->inkw, w1, d->iscratch, WWS(WW_INK2));
        if (g_fibh) { nn_loss_stats_fin_w(d->hs_ds + 74, d->fhw, w1, d->fhs[0], WWS(WW_FIBA)); nn_loss_stats_fin_w(d->hs_ds + 79, d->fhw, w1, d->fhs[1], WWS(WW_FIBB));
                      nn_loss_stats_fin_w(d->hs_ds + 84, d->nw, w7, d->fds, WWS(WW_FIBD)); }
        if (g_rv == 2) nn_loss_stats_fin_w(d->hs_ds + 64, d->sidew, w2, d->rvscratch, WWS(WW_RV));
        if (!g_single) { nn_loss_stats_fin_w(d->hs_ds + 10, d->sidew, w2, d->sscratch, WWS(WW_SIDE));
                         nn_loss_stats_fin_w(d->hs_ds + 20, d->nw, w7, d->nscratch, WWS(WW_NORM)); }
#undef WWS
        if (g_inkpu) nn_inkpu_fin(d->puacc, &g_pucfg, d->pucoef);   /* --ink-loss brier-nnpu: the window's PU coefficients and loss (device) */
        d->hgs_on = ssl_skip ? 0 : hgs_choose(d, nmil);   /* (after every finalisation it reads, the window weights included: the bound reads the weighted fins; before the MIL fin, which bakes the scale into its accumulator) */
        if (nmil) {   /* the MIL loss: the mean over the window's rays x lambda x the source's ink weight; the gradient in the 16-bit storage's scale (training) */
            const float iw = g_mil_lambda * (si >= 0 && g_S && si < g_S->n ? (float)g_S->src[si].ink_weight : 1.f) * src_head_w(si, SH_INK) / nmil
                             * (d->hs_train ? ww_mil(d->dev, nmil) : 1.f);   /* (--win-weight: the MIL head's window weight) */
            const float gs = d->hs_train && nn_get_loss_grad_h16() ? nn_get_grad_scale() : 1.f;   /* (x the head plane scale s on the device, ink_mil_set_scale_dev: ink_mil_bwd_slab adds into the planes) */
            if (g_lsplit && d->side >= 0) {   /* the two halves' accumulators summed (a + b on both GPUs: the same bits), the loss counted on side 0 */
                const size_t nb = (size_t)nmil * d->mil_k * sizeof(float);
                split_xchg(d->milacc, nb, d->milacc2, nb, nullptr); nn_axpy(d->milacc, 1.f, d->milacc2, (size_t)nmil * d->mil_k);
            }
            const int mhs = d->hs_train && nn_get_loss_grad_h16() && d->hgs_on;
            if (mhs) { ink_mil_set_scale_dev(d->hgsd); nn_d2d_async(d->hgsd + 2, d->hgsd, sizeof(float)); }   /* (the fetch's copy of s: the next window may choose again first) */
            const int mrc = ink_mil_fin(d->milacc, mrays, nmil, MD, H, W, g_mil_R, g_mil_step, g_mil_tau, g_ink_smooth, iw * gs, d->milloss, nullptr);
            if (mhs) ink_mil_set_scale_dev(nullptr);
            if (mrc) { fprintf(stderr, "ink mil: fin failed\n"); exit(1); }
            if (g_lsplit && d->side == 1) nn_zero(d->milloss, sizeof(double));
            d->mil_gs = gs; d->mil_den = iw * gs * nmil; d->mil_n = nmil; d->mil_hs = mhs;   /* (the fetch: / gs the weighted loss, / den the raw mean BCE) */
            if (mck) {   /* the host loss and gradient on the same logits, the same scale */
                free(mref); mref = calloc((size_t)D * hw, sizeof *mref); double ld = 0; nn_sync(); nn_d2h(&ld, d->milloss, sizeof ld);
                float mhsv = 1.f; if (mhs) nn_d2h(&mhsv, d->hgsd, sizeof mhsv);   /* (the device head plane scale in fin's scale) */
                const double lh = ink_mil_loss_host(mlg, mref, D, H, W, d->milh[d->cur], nmil, g_mil_R, g_mil_step, g_mil_tau, g_ink_smooth, iw * gs * mhsv);
                fprintf(stderr, "mil check: loss device %.9g host %.9g (relative %.3g, %d rays)\n", ld, lh, fabs(ld - lh) / (fabs(lh) > 0 ? fabs(lh) : 1), nmil);
                int hit = 0, agree = 0; const inkray *hr = d->milh[d->cur];   /* the rays against the ink target plane (after every symmetry / warp, host or device, and replays) */
                for (int k = 0; k < nmil; k++) { int mx = -1;
                    for (float t = -g_mil_R; t <= g_mil_R + 1e-4f; t += 0.5f) { int v[3]; for (int q = 0; q < 3; q++) v[q] = (int)lrintf(hr[k].p[q] + t * hr[k].n[q]);
                        if (v[0] < 0 || v[1] < 0 || v[2] < 0 || v[0] >= D || v[1] >= H || v[2] >= W) continue;
                        const int q = mink[((size_t)v[0] * H + v[1]) * W + v[2]]; if (q != 255 && q > mx) mx = q; }
                    if (mx >= 0) { hit++; agree += (mx > 127) == (hr[k].y != 0); } }
                fprintf(stderr, "mil check: rays %d, %d meet known ink within the reach, %d of those agree with the ray's label\n", nmil, hit, agree);
            }
        }
        if (isw) {   /* --ink-surf: the patch through the head; training: its gradients and the features' compact gradient (the gradient pass injects it per slab) */
            const float iw = g_isf_lambda * (src_surf_only(si) ? 1.f : si >= 0 && g_S && si < g_S->n ? (float)g_S->src[si].ink_weight : 1.f) * src_surf_w(si) * src_head_w(si, SH_INK);
            d->isf_teach = src_surf_only(si);
            const float gs = d->hs_train && nn_get_loss_grad_h16() ? nn_get_grad_scale() : 1.f;
            const int tr = d->hs_train && nn_get_loss_grad_h16() && iw > 0;
            if (tr) isfhead_zero_grad(d->isf.h);
            isf_resolve(d); d->isf_cur = d->cur; isf_dev_launch(&d->isf, isw, iw, tr, gs, tr && d->hgs_on ? d->hgsd : nullptr);   /* (no wait: isf_resolve reads the loss where isf_got is needed) */
            d->isf_tr = tr; d->isf_got = 0; d->isf_l = d->isf_auc = -1; d->isf_frac = isw->frac; d->isf_stp = isw->step;
        }
        nn_ent_fin(d->hs_ent, HE_N);
    } else if (fuse && light) {   /* the logged losses: the same finalisation with the gradient pass's sums (the mask sums and the active count are unchanged) */
        const shape5 w2 = {1, 2, D, H, W}, w7 = {1, 7, D, H, W};
        if (fside) nn_loss_stats_fin_light(d->hs_ds + 10, d->sidew, w2, d->sscratch, d->hs_ds + 120);   /* (hs_ds + 120 .. 126: the held mask weights; + 84 .. 118
                                                                                                           are the fibre direction's sums, 2026-11-14 audit) */
        nn_loss_stats_fin_light(d->hs_ds + 20, d->nw, w7, d->nscratch, d->hs_ds + 120);
    }
    d->sidet = tsv[0]; d->sidem = tsv[1]; d->rvt = tsv[2]; d->rvm = tsv[3]; d->nt = tsv[4]; d->nm = tsv[5];
    d->tc_ok = !pass && d->tc != nullptr && d->hs_train;
    if (hz) {
        unsigned long long h[15]; nn_sync(); nn_d2h(h, d->hsz, sizeof h);
#define HZP(k) (h[3 * (k)] ? 100.0 * h[3 * (k) + 1] / h[3 * (k)] : 0.0), (h[3 * (k)] ? 100.0 * h[3 * (k) + 2] / h[3 * (k)] : 0.0)
        fprintf(stderr, "hsg zero (GPU %d, gscale %.0f, pass %ld): phase %llu supervised: %.2f%% zero %.2f%% subnormal; rv %llu: %.2f%% %.2f%%; wind4 %llu: %.2f%% %.2f%%; ink %llu: %.2f%% %.2f%%;"
                        " cells %llu nonzero of %llu: %.2f%% of them subnormal\n", d->dev, nn_get_grad_scale(), d->hsz_pass - 1, h[0] / 2, HZP(0), h[3] / 2, HZP(1), h[6] / 2, HZP(2), h[9], HZP(3),
                h[12] - h[13], h[12], h[12] > h[13] ? 100.0 * h[14] / (h[12] - h[13]) : 0.0);
#undef HZP
    }
    nn_set_head_gscale_dev(nullptr);
}
static void head_slab_cb(void *ctx) {
    gpu_state *d = ctx;
    head_slab_pass(d, 1);
    if (d->hsplit) nn_event_record(d->ev_hs, 0);   /* the derived-target planes are free for the next batch (upload_async) */
}
/* tests (env UFSM_TEST_NAN=MODE:STEP[,STEP...]): force a non-finite step on GPU 0 at those steps (where: 0 before the forward, 1 after the
   forward and loss, 2 after the backward). MODE logit: +inf into the first logit-gradient element before the backward (an overflowing loss
   gradient through the whole backward); grad: NaN into the first parameter gradient after it (the skip path alone); input: NaN into the
   first input voxel (a non-finite forward); big: the first 1/8 of the input's CT channel at 60000 (an overflowing forward); zero: every
   parameter gradient 0 after the backward (a window with nothing supervised) */
static void test_nan_inject(gpu_state *d, int step, int where, int P) {
    static int mode = -1; static char steps[256];
    if (mode < 0) {
        const char *e = getenv("UFSM_TEST_NAN"), *names[7] = {"logit:", "grad:", "input:", "big:", "zero:", "zerologit:", "weight:"}; mode = 0;
        for (int k = 0; e && k < 7; k++) if (!strncmp(e, names[k], strlen(names[k]))) { mode = k + 1; snprintf(steps, sizeof steps, ",%s,", e + strlen(names[k])); }
    }
    static const int at[8] = {-1, 1, 2, 0, 0, 2, 1, 0};
    if (!mode || d->dev != 0 || at[mode] != where) return;
    char k[24]; snprintf(k, sizeof k, ",%d,", step);
    if (!strstr(steps, k)) return;
    if (mode == 1) {
        if (!d->gl) return;   /* (head slabs: no whole-window logit gradient) */
        const size_t n = getenv("UFSM_TEST_NAN_N") ? (size_t)atoll(getenv("UFSM_TEST_NAN_N")) : 1;   /* elements (a region: many overflowing blocks) */
        if (g_g16) { uint16_t *h = malloc(2 * n); for (size_t i = 0; i < n; i++) h[i] = g_xfmt == 2 ? 0x7f80 : 0x7c00;   /* (bf16 0x7c00 is still ~5e36) */ nn_h2d(d->gl, h, 2 * n); free(h); }
        else { float *h = malloc(4 * n); for (size_t i = 0; i < n; i++) h[i] = INFINITY; nn_h2d(d->gl, h, 4 * n); free(h); }
    } else if (mode == 2) { const float nan = NAN; nn_h2d(unet_grad_ptr(d->u), &nan, 4); }
    else if (mode == 5) nn_zero(unet_grad_ptr(d->u), unet_nparams(d->u) * 4);
    else if (mode == 6) { if (!d->gl) return; nn_zero(d->gl, (size_t)g_cout * g_Pz * P * P * (g_g16 ? 2 : 4)); }
    else if (mode == 7) { const float nan = NAN; const size_t at_ = getenv("UFSM_TEST_NAN_N") ? (size_t)atoll(getenv("UFSM_TEST_NAN_N")) : unet_nparams(d->u) / 2; nn_h2d((float *)unet_live_params(d->u) + at_, &nan, 4); }
    else {
        const size_t n = mode == 3 && !getenv("UFSM_TEST_NAN_N") ? 1 : mode == 3 ? (size_t)atoll(getenv("UFSM_TEST_NAN_N")) : (size_t)g_Pz * P * P / 8 + 1, eb = xbytes();
        uint8_t *h = malloc(n * eb);
        for (size_t i = 0; i < n; i++) {
            if (eb == 4) { const float v = mode == 3 ? NAN : 60000.f; memcpy(h + 4 * i, &v, 4); }
            else { const uint16_t v = g_xfmt == 2 ? (mode == 3 ? 0x7fc0 : 0x476a) : (mode == 3 ? 0x7e00 : 0x7b53); memcpy(h + 2 * i, &v, 2); }
        }
        nn_h2d(d->x, h, n * eb); free(h);
    }
    static const char *what[8] = {"", "+inf logit gradient", "NaN parameter gradient", "NaN input voxel", "input CT at 60000", "all-zero parameter gradient", "all-zero logit gradient (nothing supervised)", "NaN weight (UFSM_TEST_NAN_N: its index)"};
    fprintf(stderr, "test: step %d: %s injected\n", step, what[mode]);
}
/* the window of the last training step on this GPU (source, level, level-0 corner): which window of a deterministic stream misbehaved */
static void window_note(const gpu_state *d, const sources *S, const char *what) {
    const int b = d->last & 1, si = d->srcb[b];
    fprintf(stderr, "%s on GPU %d: source %d (%s), level %d, level-0 corner %lld,%lld,%lld\n", what, d->dev, si, S && si >= 0 && si < S->n ? S->src[si].name : "?",
            d->lvlb[b], (long long)d->cornb[b][0], (long long)d->cornb[b][1], (long long)d->cornb[b][2]);
}
/* UFSM_SYNC_CHECK=1: synchronise after the forward / losses and after the backward and report a CUDA error there with the window (slow;
   for locating an asynchronous fault, e.g. with CUDA_LAUNCH_BLOCKING=1) */
static const sources *g_Sdiag;
static int sync_check(gpu_state *d, int step, const char *what) {
    static int on = -1; if (on < 0) on = ufsm_env_on("UFSM_SYNC_CHECK");
    if (!on) return 0;
    nn_sync();
    const char *e = nn_check();
    if (!e) return 0;
    fprintf(stderr, "cuda error at step %d after the %s: %s at %s\n", step, what, e, nn_check_site());
    window_note(d, g_Sdiag, "  window");
    return 1;
}
/* UFSM_SYNC_CHECK=1 also counts non-finite values: the logits right after the forward (a window whose voxels are all unsupervised hides
   non-finite logits from the losses) and the parameter gradient after the backward */
static void diag_nonfinite(gpu_state *d, const char *what, const void *p, size_t n, int h16) {
    static int on = -1; if (on < 0) on = ufsm_env_on("UFSM_SYNC_CHECK");
    if (!on || !p) return;
    const unsigned long long c = nn_count_nonfinite(p, n, h16);
    if (!c) return;
    fprintf(stderr, "diagnostics: %llu non-finite %s of %zu\n", c, what, n);
    window_note(d, g_Sdiag, "  window");
}
/* --uw: the GPUs' mean head losses for the s_h step, unscaled (without --*-lambda): the s_h fit exp(-s_h) = 1 / L_h and the lambdas stay
   prior multipliers outside it (the gradient weight lambda_h exp(-s_h)). u1 (2026-11-11) fed the lambda-scaled losses: the fixed point
   became 1 / (lambda L), which undid --wind4-lambda 0.25 (wind4's weight 1.2 -> 4.7 over 1300 steps, total loss rising) */
static void uw_mean(const gpu_state *G, int nl, double L[SH_N]) {
    int cnt[SH_N] = {0}; for (int h = 0; h < SH_N; h++) L[h] = 0;
    for (int g = 0; g < nl; g++) { const gpu_state *q = &G[g];
        const double v[SH_N] = {g_rv == 1 || !(q->side_loss > 0) ? 0 : q->sout[0], q->norm_loss > 0 ? q->norm_raw : 0, 0, q->w4_loss > 0 ? q->w4h[0] : 0,
                                g_rv == 1 ? (q->side_loss > 0 ? q->sout[0] : 0) : q->rv_loss > 0 ? q->rvout[0] : 0, g_ink2 && q->iout[2] > 0 && q->ink_loss > 0 ? q->iout[0] : 0, 0};
        for (int h = 0; h < SH_N; h++) if (v[h] > 0 && isfinite(v[h])) { L[h] += v[h]; cnt[h]++; } }
    for (int h = 0; h < SH_N; h++) L[h] = cnt[h] ? L[h] / cnt[h] : 0;
}
/* tests (UFSM_UW_SELFTEST=1 ufsm train): the s_h fixed point with lambdas != 1 -> exp(-s_h) = 1 / L_h (unscaled) */
static int uw_selftest(void) {
    g_uw = 1; g_unwrap2 = 1; g_rv = 2; g_w4_lambda = 0.25f; g_rv_lambda = 3.f; g_side_lambda = 1.f; g_norm_lambda = 0.5f;
    for (int h = 0; h < SH_N; h++) g_uw_s[h] = g_uw_m[h] = g_uw_v[h] = 0; g_uw_t = 0; g_uw_lr = 1e-2f;
    gpu_state q[2]; memset(q, 0, sizeof q); const double raw[SH_N] = {0.6, 0.5, 0, 0.58, 0.45, 0, 0};
    for (int g = 0; g < 2; g++) { q[g].sout[0] = (float)raw[0]; q[g].side_loss = g_side_lambda * raw[0]; q[g].norm_raw = raw[1]; q[g].norm_loss = g_norm_lambda * raw[1];
                                  q[g].w4h[0] = (float)raw[3]; q[g].w4_loss = g_w4_lambda * raw[3]; q[g].rvout[0] = (float)raw[4]; q[g].rv_loss = g_rv_lambda * raw[4]; }
    for (int i = 0; i < 6000; i++) { double L[SH_N]; uw_mean(q, 2, L); uw_step(L); }
    int bad = 0; static const char *nm[SH_N] = {"phase", "normal", "", "wind4", "rv", "", ""};
    for (int h = 0; h < SH_N; h++) if (raw[h] > 0) { const double w = g_hmul[h], want = 1.0 / raw[h]; const int ok = fabs(w / want - 1) < 0.02; bad += !ok;
        fprintf(stderr, "uw selftest: %s weight exp(-s) %.4f, 1 / L %.4f%s\n", nm[h], w, want, ok ? "" : "  BAD"); }
    fprintf(stderr, "uw selftest: %s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
/* one GPU's training step (the batch is on the device or uploading): the forward + losses, then the backward. The SR counter is per GPU
   (base g << 24; GPU 0 as one GPU always had), carried from the forward to the backward, so every schedule (one host thread per GPU,
   phased, in turn) draws the same numbers */
static int g_sp24_mode = 2, g_sp24_lv;   /* --sparse24-mode / --sparse24-levels (bitmask, 0 = all) */
static int g_sp24_ramp, g_sp24_hard = -1;   /* --sparse24-ramp N (steps over which the pruned weights fade out), --sparse24-hard (default 1 for modes 2 / 3) */
/* every step from --sparse24 STEP: the mode / levels, the ramp factor r = 1 - (step - STEP + 1) / N (>= 0), hard pruning after the ramp;
   the per-level energy the mask keeps reported when the mask first applies fully */
static void sp24_switch(unet *u, int g, int step, int sparse_at, float srste) {
    const int hard = g_sp24_hard >= 0 ? g_sp24_hard : g_sp24_mode >= 2;
    const float r = g_sp24_ramp > 0 ? fmaxf(0.f, 1.f - (float)(step - sparse_at + 1) / g_sp24_ramp) : 0.f;
    const int was = unet_get_sparse24(u), on = was == g_sp24_mode && unet_get_sparse24_levels(u) == g_sp24_lv;
    const float r0 = unet_get_sparse24_ramp(u);
    if (!on) { unet_set_sparse24_levels(u, g_sp24_lv); unet_set_sparse24(u, g_sp24_mode); }
    unet_set_sparse24_ramp(u, g_sp24_mode >= 2 ? r : 0.f, hard);
    if (g) return;
    if (!on) fprintf(stderr, "step %d: 2:4 sparsity on (mode %d, levels %s, ramp %d steps, %s)\n", step, g_sp24_mode, g_sp24_lv ? "masked" : "all", g_sp24_ramp,
                     hard ? "hard: pruned master, masked Muon" : "SR-STE");
    (void)srste;
    if ((!on || r0 > 0.f) && unet_get_sparse24_ramp(u) == 0.f && g_sp24_mode >= 2) {
        double e[2 * UNET_MAXLEV] = {0}; unet_sp24_energy(u, e);
        fprintf(stderr, "step %d: sparse24 mask applied; kept |w|^2 per level:", step);
        for (int l = 0; l < UNET_MAXLEV; l++) if (e[2 * l] > 0) fprintf(stderr, " L%d %.3f", l, e[2 * l + 1] / e[2 * l]);
        fprintf(stderr, "\n");
    }
}
typedef struct { gpu_state *d; int g, step, B, P; float dice_w; int cout; float srste; int sparse_at, rc; nn_tls out; } gstep_arg;   /* out: the op state after the backward */
static void test_nan_inject(gpu_state *d, int step, int where, int P);
static int sync_check(gpu_state *d, int step, const char *what);
static void diag_nonfinite(gpu_state *d, const char *what, const void *p, size_t n, int h16);
static void restore_train_recipe(gpu_state *d, int step, int g);
static void run_batch(gpu_state *d, int B, int P, float dice_w, int train);
static uint64_t g_lat_js0 = 0x7f4a7c159e3779b9ull;   /* g_lat_js0: --lat-step-jitter's first state (train#11: from the seed and the resumed step) */   /* mgpu: config */
static void gstep_fwd(gstep_arg *a) {
    gpu_state *d = a->d; const int g = a->g, step = a->step, B = a->B, P = a->P; const float dice_w = a->dice_w; const uint64_t seed = g_seed;
    const int sparse_at = a->sparse_at; const float srste = a->srste; (void)B;
    nn_init(d->dev);
    nn_sr_set_ctr((unsigned)g << 24);
            nn_stream_wait(0, d->ev_up[d->cur]);           /* compute waits for the upload */
            if (getenv("UFSM_DET_TRACE")) {   /* debugging (--det 1): hashes of what this step starts from: the input channel, the streamed label planes, the parameters */
                nn_event_sync(d->ev_up[d->cur]); nn_event_sync(d->ev_lab[d->cur]); nn_sync();   /* (lab_early: the label planes come after the input) */
                const size_t p3t = (size_t)g_Pz * P * P, nx = (size_t)B * g_xs * p3t * xbytes(); uint8_t *hb = malloc(nx > p3t ? nx : p3t);
                uint64_t hx = 1469598103934665603ull, hl[4] = {0, 0, 0, 0};
                nn_d2h(hb, d->x, nx); for (size_t q = 0; q < nx; q++) hx = (hx ^ hb[q]) * 1099511628211ull;
                if (g_lstream) for (int k = 0; k < 4; k++) if (d->lbh[k]) { uint64_t h = 1469598103934665603ull; for (size_t q = 0; q < p3t; q++) h = (h ^ d->lbh[k][q]) * 1099511628211ull; hl[k] = h; }
                fprintf(stderr, "dettrace step %d: x %016llx labels %016llx %016llx %016llx %016llx params %016llx\n", step, (unsigned long long)hx, (unsigned long long)hl[0], (unsigned long long)hl[1], (unsigned long long)hl[2], (unsigned long long)hl[3], (unsigned long long)unet_param_hash(d->u));
                free(hb);
                const char *dd = getenv("UFSM_DET_DUMP");   /* dir: the parameters and the last step's gradient (before zeroing), fp32, per step */
                if (dd && g == 0) { const size_t np = unet_nparams(d->u); float *h = malloc(np * 4); char fn[1100];
                    unet_params_d2h(d->u, h); snprintf(fn, sizeof fn, "%s/p%d.f32", dd, step); FILE *f = fopen(fn, "wb"); if (f) { fwrite(h, 4, np, f); fclose(f); }
                    nn_d2h(h, unet_grad_ptr(d->u), np * 4); snprintf(fn, sizeof fn, "%s/g%d.f32", dd, step); f = fopen(fn, "wb"); if (f) { fwrite(h, 4, np, f); fclose(f); } free(h); }
            }
            if (sparse_at && step >= sparse_at) sp24_switch(d->u, g, step, sparse_at, srste);
            unet_zero_grad(d->u);
            d->last = d->cur;
            if (g_fstem) { uint64_t h = (uint64_t)step * 0xD1B54A32D192ED03ull + (uint64_t)seed * 31 + (uint64_t)g; h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 29;
                           d->fs_drop = (double)(h >> 11) * 0x1p-53 < g_fs_drop; }   /* (--fstem-drop: per GPU and step; reset after the backward) */
            d->gc_on = g_gc && d->gcS && g == 0 && step % g_gc == 0; if (d->gc_on) nn_zero(d->gcS, (size_t)a->cout * a->cout * sizeof(double));   /* --grad-cos: this step's Gram */
            test_nan_inject(d, step, 0, P);   /* tests: UFSM_TEST_NAN */
            restore_train_recipe(d, step, g), run_batch(d, B, P, dice_w, 1);
            test_nan_inject(d, step, 1, P);
            if (sync_check(d, step, "forward and losses")) { a->rc = 1; return; }
    d->sr_ctr = nn_sr_ctr();
}
static void gstep_bwd(gstep_arg *a) {
    gpu_state *d = a->d; const int step = a->step, P = a->P; (void)P;
    nn_init(d->dev);
    nn_sr_set_ctr(d->sr_ctr);
            unet_backward_x(d->u, g_half && !g_pkf ? d->glh : d->gl, g_g16); nn_ptick("trunk backward");
            test_nan_inject(d, step, 2, P);
            if (sync_check(d, step, "backward")) { a->rc = 1; return; }
            diag_nonfinite(d, "parameter gradients", unet_grad_ptr(d->u), unet_nparams(d->u), 0);
            d->fs_drop = 0;   /* (validation: with the stem) */
            nn_event_record(d->ev_done[d->cur], 0);
            nn_event_sync(d->ev_up[d->cur]); nn_event_sync(d->ev_lab[d->cur]);   /* host buffer of this batch is free again (lab_early: its label warp read it) */
}
/* --echo-max's gate (sampler_next_gate): busy while every GPU still runs the step just launched (the backward's ev_done not reached);
   once one has finished, it waits on the host (its gradient exchange and update are launched after the next batch is taken), so a
   step that would wait for data takes an echo instead */
typedef struct { void *ev[64]; int n; double t_open; } echo_gate;   /* (t_open: when the probe first found a GPU done; the trainer's GPU-idle meter) */
static int echo_busy(void *p) {
    echo_gate *e = p;
    for (int i = 0; i < e->n; i++) if (nn_event_done(e->ev[i])) { if (e->t_open <= 0) e->t_open = now(); return 0; }
    return e->n > 0;
}
/* --gn-ema under data parallel: the replicas' running GroupNorm statistics averaged (host round trip, ~100 KB; DESIGN 2026-11-14 "DP
   safety"). Before --gn-ema-warm the training forward does not read them, and their update is linear, so averaging at the validation /
   checkpoint steps gives the same statistics as averaging every step; from the warm-up on every step (the forwards read them) */
static void gn_ema_average(gpu_state *G, int ng) {
    size_t n = 0; float *p0 = unet_gn_ema_state(G[0].u, &n); if (!p0 || !n) return;
    float *hb = malloc((size_t)ng * n * 4), *h[16]; if (!hb || ng > 16) { free(hb); return; }
    for (int g = 0; g < ng; g++) { size_t m = 0; float *p = unet_gn_ema_state(G[g].u, &m); if (!p || m != n) { free(hb); return; }
                                   h[g] = hb + (size_t)g * n; nn_init(G[g].dev); nn_d2h(h[g], p, n * 4); }
    unet_gn_ema_mean_host(h, ng, n);   /* (tested on the CPU: test_gn_ema_avg) */
    for (int g = 0; g < ng; g++) { size_t m = 0; float *p = unet_gn_ema_state(G[g].u, &m); nn_init(G[g].dev); nn_h2d(p, h[g], n * 4); }
    free(hb);
}
/* --gfilm under --split (UFSM_GFILM_TOKGRAD=1 only): the split levels' dg shares (K device floats) summed over both halves, through the
   f64 split sum (a collective: both sides call it once per backward) */
static void gf_dg_reduce(void *ctx, float *dg, int K) {
    (void)ctx; float *hf = malloc((size_t)K * 4); double *hd = malloc((size_t)K * 8); void *dd = nn_malloc((size_t)K * 8);
    nn_d2h(hf, dg, (size_t)K * 4); for (int i = 0; i < K; i++) hd[i] = hf[i];
    nn_h2d(dd, hd, (size_t)K * 8); split_sum(dd, K, 1, nullptr); nn_sync(); nn_d2h(hd, dd, (size_t)K * 8);
    for (int i = 0; i < K; i++) hf[i] = (float)hd[i];
    nn_h2d(dg, hf, (size_t)K * 4); nn_free(dd); free(hf); free(hd);
}
static double g_echo_idle;   /* --echo-max: seconds a GPU waited for the next batch (from its step's end to the batch's handover), the "idle" share */
/* the replica's stochastic-rounding salt around each of its passes (nn_sr_salt), in every schedule: the per-GPU threads (gstep_job) and the
   main thread's phased / serial launches (UFSM_MGPU_THREADS=0, UFSM_MGPU_PHASED=0). Only the threads set it before, so under --det the
   one-thread schedules drew GPU 1's rounding with salt 0 and their steps differed from the threaded ones from step 1 (test_univ2, sweep
   9aa9ee0a). The main thread's own salt goes back to 0 after each pass (its other draws are the one-GPU ones) */
static void sr_salt_of(const gstep_arg *a) { static int rs = -1; if (rs < 0) rs = getenv("UFSM_SR_REPLICA_SALT") ? ufsm_env_on("UFSM_SR_REPLICA_SALT") : 1;   /* mgpu: env */
                                             nn_sr_salt(rs && a->d->side < 0 ? (unsigned)a->g : 0u); }
static void gstep_fwd_s(gstep_arg *a) { sr_salt_of(a); gstep_fwd(a); nn_sr_salt(0); }
static void gstep_bwd_s(gstep_arg *a) { sr_salt_of(a); gstep_bwd(a); nn_sr_salt(0); }
static void gstep_job(void *p) { gstep_arg *a = p; gstep_fwd_s(a); if (!a->rc) gstep_bwd_s(a); nn_tls_capture(&a->out); }
/* the per-GPU host threads (persistent: thread-local device scratch lives as long as they do), started on first use */
typedef struct { pthread_t th; int dev, started, has; void (*fn)(void *); void *arg; nn_tls tls; } gworker;
static gworker g_gw[8]; static pthread_mutex_t g_gw_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_gw_cv = PTHREAD_COND_INITIALIZER, g_gw_dcv = PTHREAD_COND_INITIALIZER;
static int g_gw_pending;
static void *gworker_main(void *p) {
    gworker *w = p; nn_init(w->dev); nn_err_worker(1);
    pthread_mutex_lock(&g_gw_mu);
    for (;;) {
        while (!w->has) pthread_cond_wait(&g_gw_cv, &g_gw_mu);
        void (*fn)(void *) = w->fn; void *arg = w->arg; const nn_tls t = w->tls;
        pthread_mutex_unlock(&g_gw_mu);
        nn_init(w->dev); nn_tls_install(&t); fn(arg);
        pthread_mutex_lock(&g_gw_mu);
        w->has = 0; g_gw_pending--; pthread_cond_broadcast(&g_gw_dcv);
    }
    return nullptr;
}
static void gpool_post(int g, int dev, void (*fn)(void *), void *arg) {
    gworker *w = &g_gw[g]; nn_tls t; nn_tls_capture(&t);   /* (the main thread's op state: formats, layer ids) */
    pthread_mutex_lock(&g_gw_mu);
    if (!w->started) { w->dev = dev; w->started = 1; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at, (size_t)64 << 20);
                       if (pthread_create(&w->th, &at, gworker_main, w)) { fprintf(stderr, "train: cannot start the host thread of GPU %d\n", dev); abort(); } pthread_attr_destroy(&at); }
    w->fn = fn; w->arg = arg; w->tls = t; w->has = 1; g_gw_pending++;
    pthread_cond_broadcast(&g_gw_cv);
    pthread_mutex_unlock(&g_gw_mu);
}
static void gpool_wait(void) { pthread_mutex_lock(&g_gw_mu); while (g_gw_pending > 0) pthread_cond_wait(&g_gw_dcv, &g_gw_mu); pthread_mutex_unlock(&g_gw_mu); }
static void gc_report(gpu_state *d, int step) {   /* the tasks' cosines at the head input from the step's Gram (d->gcS) and the live head weights */
    const unet_cfg *uc = unet_cfg_of(d->u); const int K = uc->cout, C = uc->widths[0];
    double *S = malloc((size_t)K * K * sizeof *S); float *W = malloc((size_t)K * C * 4); size_t hw, hb; unet_head_offsets(d->u, &hw, &hb);
    nn_sync(); nn_d2h(S, d->gcS, (size_t)K * K * sizeof *S); nn_d2h(W, unet_live_params(d->u) + hw, (size_t)K * C * 4);
    enum { T = 6 }; static const char *tn[T] = {"phase", "normal", "wind4", "rv", "ink", "fib"}; int8_t *ct = malloc((size_t)K);
    for (int c = 0; c < K; c++) {   /* channel -> task (-1 none): the interpolated outputs by their head, the guided / sub-cell outputs the side pair's */
        int t = -1;
        if (c < g_cout) t = c == g_side_ch || c == g_side_ch + 1 ? 0 : c >= g_norm_ch && c < g_norm_ch + 7 ? 1 : g_unwrap2 && (c == g_w4_ch || c == g_w4_ch + 1) ? 2 : g_rv == 2 && (c == g_rv_ch || c == g_rv_ch + 1) ? 3 : g_ink2 && c == g_ink2_ch ? 4 : g_fibh && c >= g_fib_ch && c < g_fib_ch + 9 ? 5 : -1;
        else if (g_lat && g_lat_guide == 64 ? c >= LBASE : g_lat && g_lat_guide && g_lat_guide != 8) t = 0;
        ct[c] = (int8_t)t;
    }
    double dot[T][T] = {{0}};
    for (int i = 0; i < K; i++) for (int j = i; j < K; j++) {
        if (ct[i] < 0 || ct[j] < 0) continue;
        double m = 0; for (int c = 0; c < C; c++) m += (double)W[(size_t)i * C + c] * W[(size_t)j * C + c];
        const double v = m * S[(size_t)i * K + j];
        dot[ct[i]][ct[j]] += v; if (i != j) dot[ct[j]][ct[i]] += v;
    }
    char ln[1024]; size_t n = (size_t)snprintf(ln, sizeof ln, "grad-cos step %d (head input):", step);
    for (int a = 0; a < T; a++) for (int b = a + 1; b < T; b++) if (dot[a][a] > 0 && dot[b][b] > 0 && n < sizeof ln)
        n += (size_t)snprintf(ln + n, sizeof ln - n, " %s/%s %+.3f", g_rv == 1 && !a ? "rv" : tn[a], tn[b], dot[a][b] / sqrt(dot[a][a] * dot[b][b]));
    fprintf(stderr, "%s\n", ln);
    /* the heads' gradient norms at the head input (sqrt of the Gram diagonal, in the loss's gradient scale; lossbal audit 11-14: only cosines were
       logged, so nobody could see which head dominates the trunk; the ink norm includes the MIL gradient, fibre is task 5) */
    n = (size_t)snprintf(ln, sizeof ln, "grad-norm step %d (head input):", step);
    for (int a = 0; a < T; a++) if (dot[a][a] > 0 && n < sizeof ln) n += (size_t)snprintf(ln + n, sizeof ln - n, " %s %.4g", g_rv == 1 && !a ? "rv" : tn[a], sqrt(dot[a][a]));
    fprintf(stderr, "%s\n", ln);
    free(S); free(W); free(ct);
}
/* --ssl: the EMA teacher's forward over the whole window (the step's own quantiser step), its side head into int8 targets at the masked
   cells, then the student's input: the masked blocks of the CT channel zeroed, the latent cells quantised with a jittered step */
/* UFSM_ERF=DELTA (--lat, streamed head): the measured effective receptive field on the first training window. Forward, the cell-grid head
   logits of every cell; DELTA (in input units, the z-scored CT) added to the central 4^3 cells (16^3 voxels); forward again; per cell the
   largest |logit change| over the first 16 head channels, binned by the Chebyshev distance r (cells) to the perturbed block. Prints the shell means,
   the radii holding 50 / 90 / 99% of the summed change and the far-field floor (the outer shells: whole-window GroupNorm coupling,
   not convolution reach), then exits. UFSM_ERF_REPEAT=1 forwards the unperturbed window twice instead (the noise floor: 0 if the forward
   is deterministic); UFSM_ERF_GNFROZEN=1 normalises the perturbed forward with the base forward's GroupNorm statistics (the convolution
   reach alone, no window-statistics coupling) */
static float g_dmask; static int g_dmask_bv = 128;   /* mgpu: config -- --distill-mask / --distill-block (see run_batch) */
static int g_erf_every, g_erf_step, g_erf_done = -1;   /* mgpu: main -- --erf-every N (config), the main loop's step, the last probed step (the probe runs on the first GPU only); --erf-every N (base model v0, 2026-11-29): the probe every N steps on the first GPU, logged, training goes on */
/* UFSM_ERF=1 UFSM_ERF_CTX=1 (lead 11-29: a functional context test beside the gradient ERF): the window's forward with its CT channel as
   sampled, then with the CT zeroed (0 = the window mean of the z-scored channel, as the --ssl / --distill masks) outside a centred cube of side
   r voxels, r = 32, 64, 128, 256, 512 (< the window); at the central 16^3 voxels: the head channels' relative L2 change against the full
   window, and (voxel nets) the cosine of the dec[0] features. A net that uses far context changes its centre output at small r. Exits. */
static void ctx_probe(gpu_state *d, shape5 ls, int P) {
    const int vox = !g_lat_hs && g_head_slab && d->hs_lg, CH = unet_cfg_of(d->u)->cout, C = CH < 16 ? CH : 16, W0 = unet_cfg_of(d->u)->widths[0];
    if ((!vox && (!g_lat_hs || !d->lgc)) || ls.n != 1) { fprintf(stderr, "UFSM_ERF_CTX: --lat with the streamed head or a voxel net with head slabs, --B 1\n"); exit(2); }
    const size_t xb = xbytes(), p3 = (size_t)g_Pz * P * P; uint8_t *xs0 = malloc(p3 * xb), *xz = malloc(p3 * xb);
    const int zc = g_Pz / 2, yc = P / 2, Z0 = vox ? zc - 8 : g_Pz / 8 - 2, NZ = vox ? 16 : 4, HW = vox ? P : P / 4, Y0 = vox ? yc - 8 : P / 8 - 2, NY = vox ? 16 : 4;
    const size_t slab = (size_t)NZ * HW * HW; _Float16 *hb = malloc(slab * CH * 2), *fb = malloc(slab * W0 * 2), *h0 = malloc((size_t)NZ * NY * NY * C * 2), *f0 = malloc((size_t)NZ * NY * NY * W0 * 2);
    if (!xs0 || !xz || !hb || !fb || !h0 || !f0) { fprintf(stderr, "UFSM_ERF_CTX: host memory\n"); exit(2); }
    nn_sync(); nn_d2h(xs0, d->x, p3 * xb);
    const int rs[] = {0, 1 << 30, 32, 64, 128, 256, 512};   /* (1 << 30: the full window again, the noise floor of the training forward) */
    fprintf(stderr, "erf-ctx: %s net, window %d x %d^2, centre %d^3 %s; CT zeroed outside a centred cube of side r\n", vox ? "voxel" : "latent", g_Pz, P, vox ? 16 : 4, vox ? "voxels" : "cells");
    for (int k = 0; k < 7; k++) {
        const int r = rs[k]; if (r >= P && r != 1 << 30) continue;
        if (r && r < P) { memcpy(xz, xs0, p3 * xb); const int a = zc - r / 2, b = yc - r / 2;
                 for (int z = 0; z < g_Pz; z++) for (int y = 0; y < P; y++) for (int x = 0; x < P; x++)
                     if (z < a || z >= a + r || y < b || y >= b + r || x < b || x >= b + r) memset(xz + (((size_t)z * P + y) * P + x) * xb, 0, xb);
                 nn_h2d(d->x, xz, p3 * xb); }
        else nn_h2d(d->x, xs0, p3 * xb);
        unet_forward_x(d->u, d->x, ls, 1, g_xfmt != 0);
        if (!r) {   /* GroupNorm frozen at the full window's statistics for the other passes (as UFSM_ERF_GNFROZEN): zeroing the CT outside the cube
                       must change the centre only through the convolutions / attention, not through the window-wide normalisation */
            float *gns = malloc(unet_gn_nstats(d->u) * sizeof(float));
            if (!gns || unet_gn_stats_get(d->u, gns)) { fprintf(stderr, "UFSM_ERF_CTX: no GroupNorm statistics\n"); exit(2); }
            unet_gn_freeze(d->u, gns); unet_gn_freeze_train(d->u, 1); free(gns);
        }
        void *ob = vox ? d->hs_lg : d->lgc;
        if (unet_head_fwd_z(d->u, Z0, Z0 + NZ, ob)) { fprintf(stderr, "UFSM_ERF_CTX: the head is not covered\n"); exit(2); }
        nn_sync(); nn_d2h(hb, ob, slab * CH * 2);
        if (vox) { if (unet_head_feat_z(d->u, Z0, Z0 + NZ, d->hs_lg)) { fprintf(stderr, "UFSM_ERF_CTX: no dec[0] features\n"); exit(2); } nn_sync(); nn_d2h(fb, d->hs_lg, slab * W0 * 2); }
        double e2 = 0, n2 = 0, cs = 0; long nv = 0;
        for (int z = 0; z < NZ; z++) for (int y = 0; y < NY; y++) for (int x = 0; x < NY; x++) {
            const size_t v = ((size_t)z * HW + Y0 + y) * HW + Y0 + x, o = ((size_t)z * NY + y) * NY + x;
            for (int c = 0; c < C; c++) { const float a = (float)hb[(size_t)c * slab + v];
                if (!r) h0[o * C + c] = (_Float16)a; else { const float b0 = (float)h0[o * C + c]; e2 += (a - b0) * (a - b0); n2 += b0 * b0; } }
            if (vox) { double ab = 0, aa = 0, bb = 0;
                for (int c = 0; c < W0; c++) { const float a = (float)fb[(size_t)c * slab + v];
                    if (!r) f0[o * W0 + c] = (_Float16)a; else { const float b0 = (float)f0[o * W0 + c]; ab += a * b0; aa += a * a; bb += b0 * b0; } }
                if (r && aa > 0 && bb > 0) { cs += ab / sqrt(aa * bb); nv++; } }
        }
        if (r) fprintf(stderr, "erf-ctx r %4d: head relative change %.4f%s", r < P ? r : 0, n2 > 0 ? sqrt(e2 / n2) : 0, vox ? "" : "\n");
        if (r && vox) fprintf(stderr, ", dec[0] feature cosine %.4f\n", nv ? cs / nv : 0);
    }
    exit(0);
}
static void erf_probe(gpu_state *d, shape5 ls, int P, int ret) {
    if (!ret && ufsm_env_on("UFSM_ERF_CTX")) ctx_probe(d, ls, P);   /* (exits) */
    const int vox = !g_lat_hs && g_head_slab && d->hs_lg;   /* a voxel net with head slabs (base model v0, 2026-11-29): cells = 4^3 voxel blocks, each read at
                                                               its voxel (1, 1, 1) (the full per-voxel base would be 16 P^3 x 2 B on the host) */
    if ((!vox && (!g_lat_hs || !d->lgc)) || ls.n != 1) { fprintf(stderr, "UFSM_ERF: --lat with the streamed head or a voxel net with head slabs, --B 1\n"); exit(2); }
    const float delta = ret ? 1.f : (float)atof(getenv("UFSM_ERF")); const int rep = !ret && ufsm_env_on("UFSM_ERF_REPEAT"), gnf = ret || ufsm_env_on("UFSM_ERF_GNFROZEN"); float *gns = nullptr;
    /* ret (--erf-every): delta 1, GroupNorm frozen at the base window's statistics, the centre perturbed; the 16 perturbed input rows are restored */
    const int Dc = g_Pz / 4, Hc = P / 4, st = vox ? g_hs_z : g_hs_z / 4 > 0 ? g_hs_z / 4 : 1, CH = unet_cfg_of(d->u)->cout, C = CH < 16 ? CH : 16; const size_t pl = (size_t)Hc * Hc, nc = (size_t)Dc * pl;
    _Float16 *base = malloc(nc * C * 2), *ch = malloc((size_t)st * (vox ? (size_t)P * P : pl) * CH * 2);   /* (the first 16 head channels: the task outputs, not the guide coefficients) */ float *m = calloc(nc, sizeof(float));
    if (!base || !ch || !m) { fprintf(stderr, "UFSM_ERF: host memory\n"); exit(2); }
    static uint8_t sav[16 * 16 * 16 * 4];   /* mgpu: main -- (ret: the perturbed rows' original bytes; the probe runs on the first GPU only) */
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1 && !rep) {   /* the central 4^3 cells of the CT channel (B 1: [Pz][P][P] in the upload's format) */
            const int cor = ufsm_env_on("UFSM_ERF_CORNER"), z0 = cor ? 0 : 2 * Dc - 8, y0 = cor ? 0 : 2 * Hc - 8; const size_t xb = xbytes(); uint8_t row[16 * 4];   /* (UFSM_ERF_CORNER=1: the (0, 0, 0) block) */
            for (int z = z0; z < z0 + 16; z++) for (int y = y0; y < y0 + 16; y++) {
                const size_t o = (((size_t)z * P + y) * P + y0) * xb; nn_sync(); nn_d2h(row, (char *)d->x + o, 16 * xb);
                if (ret) memcpy(sav + ((size_t)(z - z0) * 16 + (y - y0)) * 16 * xb, row, 16 * xb);
                for (int k = 0; k < 16; k++) {
                    if (g_xfmt == 1) { _Float16 h; memcpy(&h, row + 2 * k, 2); h = (_Float16)((float)h + delta); memcpy(row + 2 * k, &h, 2); }
                    else if (g_xfmt == 2) { uint16_t b; memcpy(&b, row + 2 * k, 2); uint32_t u = (uint32_t)b << 16; float v; memcpy(&v, &u, 4); v += delta; memcpy(&u, &v, 4); b = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); memcpy(row + 2 * k, &b, 2); }
                    else { float v; memcpy(&v, row + 4 * k, 4); v += delta; memcpy(row + 4 * k, &v, 4); }
                }
                nn_h2d((char *)d->x + o, row, 16 * xb);
            }
        }
        if (pass == 1 && gnf) { unet_gn_freeze(d->u, gns); unet_gn_freeze_train(d->u, 1); }   /* the perturbed forward normalised with the base window's statistics */
        unet_forward_x(d->u, d->x, ls, 1, g_xfmt != 0);
        if (pass == 0 && gnf) { gns = malloc(unet_gn_nstats(d->u) * sizeof(float)); if (!gns || unet_gn_stats_get(d->u, gns)) { fprintf(stderr, "UFSM_ERF_GNFROZEN: no GroupNorm statistics\n"); exit(2); } }
        if (vox) for (int z0 = 0; z0 < g_Pz; z0 += st) {   /* voxel planes [z0, z1): the head per slab into hs_lg, the cells' sample voxels */
            const int z1 = z0 + st < g_Pz ? z0 + st : g_Pz; const size_t n = (size_t)(z1 - z0) * P * P;
            if (unet_head_fwd_z(d->u, z0, z1, d->hs_lg)) { fprintf(stderr, "UFSM_ERF: the head is not covered per slab\n"); exit(2); }
            nn_sync(); nn_d2h(ch, d->hs_lg, n * CH * 2);
            for (int z = z0; z < z1; z++) { if ((z & 3) != 1) continue;
                for (int y = 1; y < P; y += 4) for (int x = 1; x < P; x += 4) {
                    const size_t vi = ((size_t)(z - z0) * P + y) * P + x, cell = ((size_t)(z >> 2) * Hc + (y >> 2)) * Hc + (x >> 2);
                    for (int c = 0; c < C; c++) {
                        if (pass == 0) base[(size_t)c * nc + cell] = ch[(size_t)c * n + vi];
                        else { const float a = fabsf((float)ch[(size_t)c * n + vi] - (float)base[(size_t)c * nc + cell]); if (a > m[cell]) m[cell] = a; }
                    }
                }
            }
        }
        if (!vox) for (int f0 = 0; f0 < Dc; f0 += st) { const int f1 = f0 + st < Dc ? f0 + st : Dc; const size_t n = (size_t)(f1 - f0) * pl;
            if (unet_head_fwd_z(d->u, f0, f1, d->lgc)) { fprintf(stderr, "UFSM_ERF: the head is not covered per chunk\n"); exit(2); }
            nn_sync(); nn_d2h(ch, d->lgc, n * CH * 2);
            for (int c = 0; c < C; c++) for (size_t i = 0; i < n; i++) {
                const size_t cell = (size_t)f0 * pl + i;
                if (pass == 0) base[(size_t)c * nc + cell] = ch[(size_t)c * n + i];
                else { const float a = fabsf((float)ch[(size_t)c * n + i] - (float)base[(size_t)c * nc + cell]); if (a > m[cell]) m[cell] = a; }
            }
        }
    }
    const int R = (Dc > Hc ? Dc : Hc) / 2 + 2; double *sh = calloc(R, sizeof(double)), *sx = calloc(R, sizeof(double)), tot = 0; size_t *cn = calloc(R, sizeof(size_t));
    const double cz = Dc / 2 - 0.5, cy = Hc / 2 - 0.5;
    for (int z = 0; z < Dc; z++) for (int y = 0; y < Hc; y++) for (int x = 0; x < Hc; x++) {
        const double dz = fabs(z - cz) - 1.5, dy = fabs(y - cy) - 1.5, dx = fabs(x - cy) - 1.5;
        double r = dz > dy ? dz : dy; r = r > dx ? r : dx; const int ri = r < 0 ? 0 : (int)lround(r);
        const float v = m[((size_t)z * Hc + y) * Hc + x]; sh[ri] += v; cn[ri]++; if (v > sx[ri]) sx[ri] = v; tot += v;
    }
    fprintf(stderr, "erf: delta %g%s%s, %d x %d x %d cells, %d of the head channels; shells (r cells: mean max of max-over-channels |dlogit|)\n", delta, rep ? " (repeat: noise floor)" : "", gnf ? " (GroupNorm frozen at the base window's statistics)" : "", Dc, Hc, Hc, C);
    double acc = 0; int r50 = -1, r90 = -1, r99 = -1, rlast = 0;
    for (int r = 0; r < R; r++) { if (!cn[r]) continue; rlast = r; acc += sh[r];
        if (r50 < 0 && acc >= 0.5 * tot) r50 = r; if (r90 < 0 && acc >= 0.9 * tot) r90 = r; if (r99 < 0 && acc >= 0.99 * tot) r99 = r;
        if (r < 8 || r % 8 == 0 || r == R - 1) fprintf(stderr, "erf: r %3d  %.3e  %.3e  (%zu cells)\n", r, sh[r] / cn[r], sx[r], cn[r]); }
    {   /* whole-window reach (lead 11-29): mean change in 4^3-cell blocks at the centre and the 8 window corners */
        double bm[9] = {0}; const int bc[9][3] = {{Dc / 2 - 2, Hc / 2 - 2, Hc / 2 - 2}, {0, 0, 0}, {0, 0, Hc - 4}, {0, Hc - 4, 0}, {0, Hc - 4, Hc - 4}, {Dc - 4, 0, 0}, {Dc - 4, 0, Hc - 4}, {Dc - 4, Hc - 4, 0}, {Dc - 4, Hc - 4, Hc - 4}};
        for (int k = 0; k < 9; k++) { for (int z = 0; z < 4; z++) for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) bm[k] += m[((size_t)(bc[k][0] + z) * Hc + bc[k][1] + y) * Hc + bc[k][2] + x]; bm[k] /= 64; }
        double cm = 0, cmin = 1e30; for (int k = 1; k < 9; k++) { cm += bm[k] / 8; cmin = fmin(cmin, bm[k]); }
        if (ufsm_env_on("UFSM_ERF_CORNER")) fprintf(stderr, "erf: corner (0,0,0) perturbed: self %.3e, centre %.3e, far corner %.3e -> centre / corner %.3f, far corner / corner %.3f\n", bm[1], bm[0], bm[8], bm[0] / bm[1], bm[8] / bm[1]);
        else fprintf(stderr, "erf: centre perturbed: self %.3e, corners mean %.3e min %.3e -> corner / centre mean %.3f min %.3f\n", bm[0], cm, cmin, cm / bm[0], cmin / bm[0]);
        if (ret) fprintf(stderr, "erf step %d: corner / centre mean %.3f min %.3f (centre self %.3e)\n", g_erf_step, cm / bm[0], cmin / bm[0], bm[0]);
    }
    double fl = 0; size_t fn = 0; for (int r = rlast - rlast / 8; r <= rlast; r++) { fl += sh[r]; fn += cn[r]; }
    double s0 = cn[0] ? sh[0] / cn[0] : 0; int r1 = -1, r01 = -1; for (int r = 0; r <= rlast; r++) if (cn[r]) { const double mu = sh[r] / cn[r]; if (r1 < 0 && mu < 0.01 * s0) r1 = r; if (r01 < 0 && mu < 0.001 * s0) r01 = r; }
    fprintf(stderr, "erf: summary: centre %.3e, mass radii r50 %d r90 %d r99 %d cells, shell mean < 1%% of centre at r %d, < 0.1%% at r %d, far floor (r >= %d) %.3e (%.2e of centre)\n",
            s0, r50, r90, r99, r1, r01, rlast - rlast / 8, fn ? fl / fn : 0, fn && s0 > 0 ? fl / fn / s0 : 0);
    if (!ret) exit(0);
    {   /* ret: the input as it was, GroupNorm live again, host buffers freed; the step's own forward follows */
        const int cor = ufsm_env_on("UFSM_ERF_CORNER"), z0 = cor ? 0 : 2 * Dc - 8, y0 = cor ? 0 : 2 * Hc - 8; const size_t xb = xbytes();
        for (int z = z0; z < z0 + 16; z++) for (int y = y0; y < y0 + 16; y++)
            nn_h2d((char *)d->x + (((size_t)z * P + y) * P + y0) * xb, sav + ((size_t)(z - z0) * 16 + (y - y0)) * 16 * xb, 16 * xb);
        nn_sync(); unet_gn_freeze_train(d->u, 0); unet_gn_freeze(d->u, nullptr);
        free(gns); free(base); free(ch); free(m); free(sh); free(sx); free(cn);
    }
}
static void skip_tiles(gpu_state *d, int B, int P) {   /* --skip-empty: the window's tile masks from its CT channel d->x */
    const float t = d->skthr[d->cur]; const int nl = d->side >= 0 && g_split_top ? g_split_top : unet_cfg_of(d->u)->nlev;
    if (B == 1 && !isnan(t)) nn_skip_build16(d->x, g_Pz, P, P, 4, nl, t, g_skip_margin); else nn_skip_off();
    static int rep = -1; if (rep < 0) rep = ufsm_env_on("UFSM_SKIP_REPORT");
    if (rep && B == 1 && !isnan(t)) fprintf(stderr, "skip: GPU %d window: level-0 active %.3f, level 1 %.3f (threshold %.3f)\n", d->dev, nn_skip_share(0), nn_skip_share(1), t);
}
static void ssl_teacher(gpu_state *d, shape5 ls, int P) {
    const float *jb, *jg; float jst = 0.f; if (g_lat) unet_lat_basis(d->u, &jb, &jg, &jst);   /* (the voxel net: no quantiser step, the mask is the only view change) */
    const float st_student = g_lat ? unet_get_lat_step(d->u) : 0.f;
    d->ssl_rs = rmix(d->ssl_rs + 0x9E3779B97F4A7C15ull); d->ssl_seed = d->ssl_rs;
    if (jst > 0.f) unet_set_lat_step(d->u, jst);
    const int v2 = g_ssl_views == 2;   /* --ssl-views 2: the teacher on its own view (slot buffers from ssl2_upload), its own record; dense (the --skip-empty
                                          tiles are the student view's) */
    if (v2 && !d->ssl2b[d->cur]) { fprintf(stderr, "ssl: --ssl-views 2: no teacher view for this unlabelled window\n"); abort(); }
    if (v2) { unet_set_input_rad(d->u, d->radtb[d->cur]); if (g_skip_thr >= 0 && g_lat) nn_skip_off(); }
    unet_use_ema(d->u, 1);
    unet_forward_x(d->u, v2 ? d->xtb[d->cur] : d->x, ls, 1, g_xfmt != 0); nn_ptick("ssl teacher forward");
    shape5 se; const float *ye = unet_emb_logits(d->u, &se);
    if (!ye || (size_t)se.d * se.h * se.w != g_ssl_S || se.c != g_ssl) { fprintf(stderr, "ssl: no side head outputs of %zu cells after the teacher forward\n", g_ssl_S); abort(); }
    if (v2) nn_ssl2_targets(ye, se.c, se.d, se.h, se.w, ssl_cell(), g_ssl_bv, g_ssl_mask, d->ssl_seed, d->mapb[d->cur], d->sslmu, d->sslt);
    else nn_ssl_targets(ye, se.c, se.d, se.h, se.w, ssl_cell(), g_ssl_bv, g_ssl_mask, d->ssl_seed, d->sslmu, d->sslt);
    d->sslh_on = 0;
    if (g_sslh.nh > 0) {   /* --ssl-heads: the teacher's coarse head on the cell grid, chunk by chunk (its dec[0] output is live), into per-cell targets */
        if (!g_lat_hs || !d->lgc) { fprintf(stderr, "--ssl-heads: the streamed latent head (UFSM_LAT_HEAD_STREAM)\n"); abort(); }
        const int Dc = g_Pz / 4, Hc = P / 4, st = g_hs_z / 4 > 0 ? g_hs_z / 4 : 1; const size_t pl = (size_t)Hc * Hc;
        nn_zero(d->sslhc, (size_t)g_sslh.nslot * sizeof(unsigned long long)); nn_zero(d->sslhs, 2 * SSLH_MAX * sizeof(double));
        for (int f0 = 0; f0 < Dc; f0 += st) { const int f1 = f0 + st < Dc ? f0 + st : Dc;
            if (unet_head_fwd_z(d->u, f0, f1, d->lgc)) { fprintf(stderr, "--ssl-heads: the teacher's head is not covered per chunk\n"); abort(); }
            nn_sslh_targets(d->lgc, &g_sslh, g_rv == 2 ? g_rv_ch : -1, (size_t)(f1 - f0) * pl, (size_t)f0 * pl, Dc, Hc, Hc, 4, g_ssl_bv, g_ssl_mask, d->ssl_seed, d->sslht, d->sslhc); }
        nn_sync(); nn_d2h(d->sslhch, d->sslhc, (size_t)g_sslh.nslot * sizeof(unsigned long long));
        for (int h = 0; h < g_sslh.nh; h++) { size_t k = 0; for (int c = 0; c < g_sslh.h[h].nch; c++) k += (size_t)d->sslhch[g_sslh.h[h].slot0 + c]; d->sslh_n[h] = k; d->sslh_on |= k > 0; }
        nn_ptick("ssl teacher heads");
    }
    unet_use_ema(d->u, 0);
    if (v2) { unet_set_input_rad(d->u, d->rad); if (g_skip_thr >= 0 && g_lat) skip_tiles(d, ls.n, P); }
    if (jst > 0.f) {
        const uint64_t r = rmix(d->ssl_seed ^ 0xA5A5A5A5A5A5A5A5ull); const double u = (double)(r >> 11) * (2.0 / 9007199254740992.0) - 1.0;
        unet_set_lat_step(d->u, g_ssl_jit > 0.f ? jst * exp2f(g_ssl_jit * (float)u) : st_student);
    }
    nn_ssl_mask(d->x, (int)xbytes(), g_Pz, P, g_ssl_bv, g_ssl_mask, d->ssl_seed);
    if (ufsm_env_on("UFSM_SSL_CHECK")) {   /* the targeted share of the cells and the masked share of the CT channel */
        const size_t n = (size_t)g_ssl * g_ssl_S, p3 = (size_t)g_Pz * P * P; int8_t *ht = malloc(n); uint16_t *hx = malloc(p3 * xbytes()); nn_sync(); nn_d2h(ht, d->sslt, n); nn_d2h(hx, d->x, p3 * xbytes());
        size_t nt = 0, nz = 0; for (size_t i = 0; i < g_ssl_S; i++) { int a = 0; for (int c = 0; c < g_ssl; c++) a |= ht[(size_t)c * g_ssl_S + i] != 0; nt += a; }
        for (size_t i = 0; i < p3; i++) { int z = 1; for (size_t b = 0; b < xbytes() / 2; b++) z &= hx[i * (xbytes() / 2) + b] == 0; nz += z; }
        fprintf(stderr, "ssl check (GPU %d): %.1f%% of the cells targeted, %.1f%% of the CT channel zero (mask %g)\n", d->dev, 100.0 * nt / g_ssl_S, 100.0 * nz / p3, g_ssl_mask);
        free(ht); free(hx);
    }
}
/* --ssl-proto (2026-11-26): dn_dino (src/dino.h; tests/test_dino_loss) on the unit rows of the sampled cells that carry a teacher target:
   student = the side head's row, teacher = its int8 target row (centred, unit: nn_ssl_targets / nn_ssl2_targets), K prototypes (student W,
   teacher Wt = EMA of W), teacher centring + sharpening. The rows' gradient (x --ssl-weight) into sslg; the prototypes' Adam step and the
   centre's update per unlabelled window (not per optimiser update: they are tiny and outside the trunk's accumulation) */
static void ssl_proto_step(gpu_state *d, const float *ye, int C, size_t S) {
    const uint64_t r = rmix(d->ssl_seed ^ 0x51ED27A3B04E19C1ull); const int K = g_ssl_proto; const size_t kd = (size_t)K * C;
    nn_ssl_idx(d->pidx, g_ssl_npts, S, (size_t)(r % S), ssl_stride(S, r >> 32));
    const int n = nn_ssl_compact(d->sslt, C, S, d->pidx, g_ssl_npts, d->pidx2, d->pnd); d->pn = n;
    nn_zero(d->pout, 4 * sizeof(float));
    if (n < 2) return;
    dn_gather(ye, 0, S, C, d->pidx2, n, d->pe, d->pnrm);
    nn_ssl_tgather(d->sslt, C, S, d->pidx2, n, d->pt);
    dn_dino(d->pe, d->pt, n, d->pW, d->pWt, d->pcen, K, C, g_ssl_pts, g_ssl_ptt, d->pgs, d->pgW, d->ptm, d->pout, d->pscr);
    dn_scatter_grad(d->pe, d->pgs, d->pnrm, d->pidx2, n, C, S, g_ssl_w, d->sslg);
    d->pstep++;
    dn_adam(d->pW, d->pgW, d->pWm, d->pWv, kd, g_ssl_plr, 0.9f, 0.999f, 1e-8f, 0.f, (int)d->pstep);
    dn_ema(d->pWt, d->pW, kd, d->pstep < 100 ? 0.9f : g_ssl_pema);
    dn_axpby(d->pcen, d->ptm, (size_t)K, g_ssl_pcm, 1.f - g_ssl_pcm);
}
/* the prototypes' sidecar CKPT.sslp: "SSLP0001", int32 K, C, int64 step, float W, Wt, m, v [K C], centre [K] */
static int ssl_proto_save(gpu_state *d, const char *ckpt) {
    if (!g_ssl_proto) return 0;
    char p[1500], t[1510]; snprintf(p, sizeof p, "%s.sslp", ckpt); snprintf(t, sizeof t, "%s.tmp", p);
    const int C = g_ssl, K = g_ssl_proto; const size_t kd = (size_t)K * C; float *h = malloc((4 * kd + K) * 4); if (!h) return -1;
    nn_sync(); nn_d2h(h, d->pW, kd * 4); nn_d2h(h + kd, d->pWt, kd * 4); nn_d2h(h + 2 * kd, d->pWm, kd * 4); nn_d2h(h + 3 * kd, d->pWv, kd * 4); nn_d2h(h + 4 * kd, d->pcen, (size_t)K * 4);
    FILE *f = fopen(t, "wb"); const int32_t hd[2] = {K, C}; const int64_t st = d->pstep;
    const int ok = f && fwrite("SSLP0001", 1, 8, f) == 8 && fwrite(hd, 4, 2, f) == 2 && fwrite(&st, 8, 1, f) == 1 && fwrite(h, 4, 4 * kd + K, f) == 4 * kd + K;
    free(h); if (!f || fclose(f) || !ok || rename(t, p)) { unlink(t); fprintf(stderr, "ssl: cannot save %s\n", p); return -1; }
    return 0;
}
static int ssl_proto_load(gpu_state *d, const char *ckpt) {   /* 1 loaded, 0 no sidecar, -1 bad */
    char p[1500]; snprintf(p, sizeof p, "%s.sslp", ckpt); FILE *f = fopen(p, "rb"); if (!f) return 0;
    const int C = g_ssl, K = g_ssl_proto; const size_t kd = (size_t)K * C; char mg[8]; int32_t hd[2]; int64_t st; float *h = malloc((4 * kd + K) * 4);
    const int ok = h && fread(mg, 1, 8, f) == 8 && !memcmp(mg, "SSLP0001", 8) && fread(hd, 4, 2, f) == 2 && hd[0] == K && hd[1] == C && fread(&st, 8, 1, f) == 1 && fread(h, 4, 4 * kd + K, f) == 4 * kd + K;
    fclose(f);
    if (!ok) { free(h); fprintf(stderr, "ssl: %s is not a %d x %d prototype sidecar\n", p, K, C); return -1; }
    nn_h2d(d->pW, h, kd * 4); nn_h2d(d->pWt, h + kd, kd * 4); nn_h2d(d->pWm, h + 2 * kd, kd * 4); nn_h2d(d->pWv, h + 3 * kd, kd * 4); nn_h2d(d->pcen, h + 4 * kd, (size_t)K * 4);
    d->pstep = st; free(h); return 1;
}
/* the GT winding points of the current buffer (window voxels z, y, x and the mesh code 1..254 = 1 + round(18 q) mod 252) as head-cell anchors: the cell index, the
   code and the voxel, those at least margin voxels from every face, at most cap; returns the count */
static int wpt_build(gpu_state *d, int P, int cs, int margin, int cap, int *idx, int *code, int *xyz, int *ak) {
    const int32_t *w = d->wpth[d->cur]; const int n = d->wptn[d->cur], G = P / cs; int m = 0;
    if (!w) return 0;
    for (int k = 0; k < n && m < cap; k++) {
        const int z = w[4 * k], y = w[4 * k + 1], x = w[4 * k + 2];
        if (margin > 0 && (z < margin || z >= P - margin || y < margin || y >= P - margin || x < margin || x >= P - margin)) continue;
        idx[m] = ((z / cs) * G + y / cs) * G + x / cs; code[m] = 1 + ((w[4 * k + 3] % 252) + 252) % 252; if (ak) ak[m] = w[4 * k + 3]; xyz[3 * m] = z; xyz[3 * m + 1] = y; xyz[3 * m + 2] = x; m++;
    }
    return m;
}
/* --distill-nce W (2026-11-30): a sheet-identity SupCon (dn_supcon_r, the dino-train rule: codes 1 + round(18 q) mod 252, positives the same turn, the adjacent
   turn within --nce-hr voxels weighted --nce-hw, pairs farther than --nce-pr left out) on the distill head's cells at the GT winding points (the sources' "wpts":
   mesh codes on papyrus, absolute winding mod 14), only points >= --centre-margin from the faces. The head's fp32 gradient (embg) takes the term (B == 1). */
static void nce_loss(gpu_state *d, int P) {
    shape5 se; const float *ye = unet_emb_logits(d->u, &se);
    const int cs = P / se.w, C = se.c; const size_t nc = (size_t)se.d * se.h * se.w;
    const int n = wpt_build(d, P, cs, (int)(g_centre * (float)P), g_nce_n, d->hni, d->hnc, d->hnx, nullptr);
    if (n < 2) { dn_supcon_r(d->nce_e, d->ncec, d->ncex, 0, nullptr, nullptr, nullptr, 0, C, g_nce_tau, g_nce_hw, g_nce_hr, g_nce_pr, nullptr, nullptr, 0.f, d->nce_ge, d->nce_out, d->nce_scr); return; }
    nn_h2d(d->ncei, d->hni, (size_t)n * 4); nn_h2d(d->ncec, d->hnc, (size_t)n * 4); nn_h2d(d->ncex, d->hnx, (size_t)n * 12);
    dn_gather(ye, 0, nc, C, d->ncei, n, d->nce_e, d->nce_nrm);
    dn_supcon_r(d->nce_e, d->ncec, d->ncex, n, nullptr, nullptr, nullptr, 0, C, g_nce_tau, g_nce_hw, g_nce_hr, g_nce_pr, nullptr, nullptr, 0.f, d->nce_ge, d->nce_out, d->nce_scr);
    dn_scatter_grad(d->nce_e, d->nce_ge, d->nce_nrm, d->ncei, n, C, nc, g_nce_w, d->embg);
}
/* --distill-far W (2026-11-30): pairs of the GT winding points 1-3 mm apart (--far-dmin / --far-dmax voxels: 104 / 312 at 9.6 um); a host potential MLP u(e) on a cell's
   unit embedding (no position, dn_pot.c) whose difference must equal the pair's signed INTEGER winding difference (k = round(18 q), absolute: the meshes' wrap numbers,
   5-60 turns a pair, no aliasing; in units of --far-scale turns, Huber --far-delta). Solvable only from far context. Points from the whole window (not the --centre-margin
   centre: a partner 1-3 mm away is outside it). The MLP trains on the host (Adam --far-lr), its embedding gradient joins embg. */
static void far_step(gpu_state *d, int P) {
    shape5 se; const float *ye = unet_emb_logits(d->u, &se);
    const int cs = P / se.w, C = se.c; const size_t nc = (size_t)se.d * se.h * se.w;
    memset(d->far_acc, 0, sizeof d->far_acc); d->far_loss = 0;
    const int n = wpt_build(d, P, cs, 0, g_far_n, d->hfi, d->hfc, d->hfx, d->hfa);
    if (n < 2) return;
    nn_h2d(d->fari, d->hfi, (size_t)n * 4);
    dn_gather(ye, 0, nc, C, d->fari, n, d->far_e, d->far_nrm);
    nn_sync(); nn_d2h(d->hfe, d->far_e, (size_t)n * C * 4);
    const int m = pot_pairs(d->hfa, d->hfx, n, g_far_dmin, g_far_dmax, g_far_pairs, &d->far_rs, d->hpi, d->hpj);
    if (m < 8) return;
    memset(d->hfge, 0, (size_t)n * C * 4);
    d->far_loss = pot_loss_grad(&d->pot, d->hfe, d->hfa, d->hfx, g_far_dmin, g_far_dmax, d->hpi, d->hpj, m, g_far_w, g_far_scale, g_far_delta, d->hfge, d->far_acc);
    pot_adam(&d->pot, g_far_lr);
    nn_h2d(d->far_ge, d->hfge, (size_t)n * C * 4);
    dn_scatter_grad(d->far_e, d->far_ge, d->far_nrm, d->fari, n, C, nc, 1.f, d->embg);
}
static int dmask_block(int P) {   /* --distill-block A[,B]: the blanked block edge of this step (multiple of 8, >= 8, <= P): A, or growing to B log-linearly over the run */
    double b = g_dmask_bv;
    if (g_dmask_bv1 > g_dmask_bv && g_steps_total > 1) { const double t = (double)(g_erf_step - 1) / (double)(g_steps_total - 1); b = g_dmask_bv * pow((double)g_dmask_bv1 / g_dmask_bv, t < 0 ? 0 : t > 1 ? 1 : t); }
    int v = ((int)(b + 4)) / 8 * 8; if (v < 8) v = 8; if (v > P / 4 * 4) v = P / 4 * 4; return v;
}
static void run_batch(gpu_state *d, int B, int P, float dice_w, int train) {
    shape5 xs = {B, g_xc, d->side >= 0 ? g_Dl : g_Pz, P, P};
    { const int si = d->srcb[d->cur]; d->ssl_win = g_ssl && train && g_S && si >= 0 && si < g_S->n && g_S->src[si].ct_only; d->ssl_fresh = 0; }
    if (unet_cfg_of(d->u)->film) { const float c[2] = {unet_scale_code(d->um), unet_scale_code(d->umd)}; unet_set_film(d->u, c, unet_cfg_of(d->u)->film); }   /* (B 1) */
    if (unet_cfg_of(d->u)->scale_cond) { if (g_papyrus) unet_set_cond(d->u, d->um); else unet_set_scale(d->u, d->um); }   /* B == 1 (checked at
                                                                                                    startup); papyrus: um is the cutoff code */
    if (g_verso_on) verso_target(d, xs);
    const int q = P / g_hdiv, hm = unet_hr_mode(g_half);
    const shape5 hs = {B, g_cout, q, q, q};   /* --half-res: the network's grid, the full-resolution output channels */
    mem_pre(d, B, train);
    view_set(d, B);
    if (g_lat_c && g_lat_jit > 0.f) {
        const float *jb, *jg; float jst = 0.f; unet_lat_basis(d->u, &jb, &jg, &jst);   /* (the checkpoint's own step on a resume) */
        uint64_t js = d->lat_js ? d->lat_js : g_lat_js0 ^ (uint64_t)(d->side >= 0 ? 0 : GIDX(d)) * 0x9E3779B97F4A7C15ull;   /* (a split window: one draw for both halves) */ js ^= js << 13; js ^= js >> 7; js ^= js << 17; d->lat_js = js;   /* (per GPU: the host threads draw in any order; GPU 0's stream is the old one) */
        unet_set_lat_step(d->u, train && jst > 0.f ? jst * exp2f(g_lat_jit * (float)((js >> 11) * (2.0 / 9007199254740992.0) - 1.0)) : 0.f);
    }
    if (g_lat_fit && train) {   /* the cell transform's fit on this window's device-built CT channel */
        const size_t p3_ = (size_t)g_Pz * P * P; uint16_t *hx = malloc(p3_ * 2); nn_sync(); nn_d2h(hx, d->x, p3_ * 2);
        latfit_acc(hx, g_Pz, P, 5, g_lat_fit_k); free(hx);
        fprintf(stderr, "lat-fit: window %d of %d\n", g_lat_fit_k + 1, g_lat_fit_n);
        if (++g_lat_fit_k >= g_lat_fit_n) exit(latfit_finish(g_lat_fit));
    }
    const float *lg;
    if (g_restore && g_rpairs) {   /* real pairs: the input crop (target row 1) upsampled x4 onto the window, then (x - 128) / 64 */
        const float st4[3] = {4.f, 4.f, 4.f}, ph0[3] = {0.f, 0.f, 0.f}; const size_t p3_ = (size_t)g_Pz * P * P;
        nn_restore_upsample(d->t + p3_, P / 4, P / 4, P / 4, d->rlow, g_Pz, P, P, st4, ph0, nullptr);
        nn_restore_input(d->rlow, d->x, p3_, g_rsplit, g_xfmt == 1);
    } else if (g_restore) {   /* the input from the clean window: the recipe's degradation, then (x - 128) / 64 */
        if (nn_restore_degrade(d->t, d->rlow, g_Pz, P, P, &d->rcp, d->rscr, d->rscr_b, nullptr)) { fprintf(stderr, "restore: the degradation scratch is too small for this recipe\n"); abort(); }
        nn_restore_input(d->rlow, d->x, (size_t)g_Pz * P * P, g_rsplit, g_xfmt == 1);
    }
    if (g_pkf) {   /* --half-res pack, direct: the network's input from the CT channel (--gpu-input) or the host-built window; its packed
                      logits go to the losses as they are (nn_loss_pack) */
        const shape5 ns = {B, unet_cfg_of(d->u)->cin, q, q, q};
        if (!g_gpu_in) nn_lowres_input(d->x, xs, g_hdiv, hm, d->lrt, d->x2, g_xfmt != 0);
        lg = unet_forward_x(d->u, g_gpu_in ? d->x : d->x2, ns, train, g_xfmt != 0);
    } else if (g_half) {   /* the network on blocks of the window: input and logits through nn_lowres_*, fp32 full-resolution logits for the losses */
        nn_lowres_input(d->x, xs, g_hdiv, hm, d->lrt, d->x2, g_xfmt != 0);
        const float *l2 = unet_forward_x(d->u, d->x2, (shape5){B, unet_cfg_of(d->u)->cin, q, q, q}, train, g_xfmt != 0);
        nn_lowres_output(l2, unet_logits_h16(d->u), hs, g_hdiv, hm, (float *)d->lrt, d->lgf);
        lg = d->lgf;
    } else if (g_lat) {   /* --lat: x the full-resolution CT channel */
        nn_ptick("other: before the forward"); const shape5 ls = {B, unet_cfg_of(d->u)->cin, g_Pz / 4, P / 4, P / 4};
        if (train && getenv("UFSM_ERF")) erf_probe(d, ls, P, 0);   /* (exits) */
        if (g_skip_thr >= 0) skip_tiles(d, B, P);   /* --skip-empty: this window's tile masks from its CT channel (each card its half + halo; under --split the levels
                                    below --split-top, the whole-window levels stay dense); kept through the backward (the next build replaces them) */
        if (d->ssl_win) ssl_teacher(d, ls, P);   /* --ssl, an unlabelled window: the teacher's targets, the student's masked input */
        if (train && g_dmask > 0.f && !d->ssl_win) {
            d->ssl_rs = rmix(d->ssl_rs + 0x9E3779B97F4A7C15ull); const int bv = dmask_block(P);
            nn_ssl_mask(d->x, (int)xbytes(), g_Pz, P, bv, g_dmask, d->ssl_rs);
            if (ufsm_env_on("UFSM_BLANK_CHECK")) {   /* (tests) the zeroed share of the CT channel after the mask */
                const size_t p3 = (size_t)B * g_Pz * P * P, eb = xbytes(); uint8_t *h = malloc(p3 * eb); nn_sync(); nn_d2h(h, d->x, p3 * eb);
                size_t nz = 0; for (size_t i = 0; i < p3; i++) { int z = 1; for (size_t k = 0; k < eb; k++) z &= h[i * eb + k] == 0; nz += z; }
                fprintf(stderr, "blank check (GPU %d): block %d, %.1f%% of the CT channel zero (FRAC %g)\n", d->dev, bv, 100.0 * nz / p3, g_dmask); free(h); }
        }
            /* (--blank on the latent net: the CT channel before the cell transform, after skip_tiles, so a blanked block is not an "empty" tile
               the convs skip; the latent cells of a blank are the transform of 0 = the scan-norm mean) */
        int ld = 0; if (g_lat_dp > 0 && train) for (int s = 0; s < B && s < 8; s++) ld |= d->latd[d->cur][s].on;   /* --lat-direct-p: the direct windows' rows from their cells */
        if (ld) unet_set_input_hook(d->u, lat_hook, d);
        if (d->xsl_on) { unet_build(d->u, ls, 1); if (xsl_scratch(d) != d->xsl_at || d->x != d->xsl_at) { fprintf(stderr, "UFSM_LAT_XSLAB: the level-0 gradient buffer moved under the input (a network rebuild)\n"); exit(1); } }
        lg = unet_forward_x(d->u, d->x, ls, train, g_xfmt != 0);
        if (ld) unet_set_input_hook(d->u, nullptr, nullptr);
        nn_ptick("trunk forward");
        if (g_lsplit) unet_split_head_halo(d->u, split_halo_k, 2);   /* (the 2 halo cells next to the cut: the head slabs' band reads them) */
    }   /* --lat: x the full-resolution CT channel */
    else {
        if (train && g_head_slab && (getenv("UFSM_ERF") || (g_erf_every > 0 && d == g_G0 && g_erf_step % g_erf_every == 0 && g_erf_step != g_erf_done)))
            { const shape5 es = {1, xs.c, g_Pz, P, P}; erf_probe(d, es, P, !getenv("UFSM_ERF")); g_erf_done = g_erf_step; }   /* (UFSM_ERF: exits; before ssl_teacher masks the input) */
        if (train && g_dmask > 0.f) { d->ssl_rs = rmix(d->ssl_rs + 0x9E3779B97F4A7C15ull); nn_ssl_mask(d->x, (int)xbytes(), g_Pz, P, dmask_block(P), g_dmask, d->ssl_rs); }
        /* (--distill-mask F --distill-block B, base model v0 2026-11-29: the student's CT with F of its B^3 blocks zeroed, the distill targets the
            unmasked teacher's, so the masked blocks' features come from distant context; voxel net, every training window) */
        if (d->ssl_win) ssl_teacher(d, xs, P);   /* --ssl on the voxel net (2026-11-23): the teacher on the whole window, the student's CT masked; the
                                                    head slabs run as on a labelled window (the unlabelled window's masks are empty: zero loss) */
        lg = unet_forward_x(d->u, d->x, xs, train, g_xfmt != 0);
    }
    d->lg = lg;
    mem_post(d, B, train);
    if (train && !g_half && !g_head_slab && !g_pkf) diag_nonfinite(d, "logits", lg, (size_t)B * g_cout * xs.d * P * P, unet_logits_h16(d->u) ? 1 : 0);   /* (UFSM_SYNC_CHECK) */
    d->ds_fresh = g_ds && train;   /* validation batches have no deep-supervision losses */
    if (g_ds && train) {   /* deep supervision: each supervised decoder level's logits against the targets / mask max- / any-pooled to its grid */
        const int save = nn_get_loss_grad_h16(); nn_set_loss_grad_h16(0);   /* fp32 gradients: unet_backward_x converts them with the gradient scale */
        for (int j = 1; j <= g_ds; j++) {
            shape5 sj; const float *lj = unet_ds_logits(d->u, j, &sj);
            if (!lj) { fprintf(stderr, "deep supervision: no level-%d logits\n", j); abort(); }
            nn_pool_targets(d->t, d->m, B, g_tc, xs.d, P, P, 1 << j, d->ds_t[j], d->ds_m[j]);
            nn_loss_async(lj, d->ds_t[j], d->ds_m[j], d->w, sj, dice_w, d->ds_gl[j], d->ds_scr[j]);
            nn_scale(d->ds_gl[j], powf(g_ds_w, (float)j) * g_ds_frac, shape_numel(sj));
            unet_set_ds_grad(d->u, j, d->ds_gl[j]);
        }
        nn_set_loss_grad_h16(save);
    }
    d->emb_fresh = g_distill && train;
    if (g_distill && train) {   /* --distill: the head's cosine loss against the feature targets; the fp32 gradient joins its decoder level in the backward */
        shape5 se; const float *ye = unet_emb_logits(d->u, &se);
        if (!ye) { fprintf(stderr, "distill: no head outputs after the forward\n"); abort(); }
        if ((size_t)se.n * se.c * se.d * se.h * se.w != g_distill_n) {   /* the head's grid must be the targets' (11-26: --lat 4 ran 1/64 of them) */
            fprintf(stderr, "distill: head %d x %d x %dx%dx%d != %zu targets (%d^3 voxels per cell)\n", se.n, se.c, se.d, se.h, se.w, g_distill_n, g_distill_div); abort(); }
        if (g_centre > 0.f) dn_centre_zero_i8(d->embt, B, g_distill, g_Pz / g_distill_div, P / g_distill_div, ((int)(g_centre * (float)P) + g_distill_div - 1) / g_distill_div);   /* (--centre-margin: the targets only in the central cells) */
        nn_distill_loss(ye, d->embt, se.n, se.c, (size_t)se.d * se.h * se.w, g_distill_w, d->embg, d->embds);
        unet_set_emb_grad(d->u, d->embg);
    }
    if (g_ssl && train) {   /* --ssl: the side head's cosine loss at the masked cells + the variance hinge on unlabelled windows; none elsewhere */
        if (d->ssl_win) {
            shape5 se; const float *ye = unet_emb_logits(d->u, &se); const int C = se.c; const size_t S = g_ssl_S;
            nn_distill_loss(ye, d->sslt, 1, C, S, g_ssl_proto ? 0.f : g_ssl_w, d->sslg, d->sslds);   /* (--ssl-proto: the cosine logged, no gradient) */
            if (g_ssl_proto) ssl_proto_step(d, ye, C, S);
            nn_zero(d->sslvo, 8 * 4);
            if (g_ssl_var > 0.f) {
                const uint64_t r = rmix(d->ssl_seed ^ 0x3C6EF372FE94F82Bull);
                nn_ssl_idx(d->sslidx, g_ssl_npts, S, (size_t)(r % S), ssl_stride(S, r >> 32));
                dn_gather(ye, 0, S, C, d->sslidx, g_ssl_npts, d->ssle, d->sslnrm);
                nn_zero(d->sslge, (size_t)g_ssl_npts * C * 4);
                dn_varreg(d->ssle, g_ssl_npts, C, g_ssl_gamma, g_ssl_var, d->sslge, d->sslvo);
                dn_scatter_grad(d->ssle, d->sslge, d->sslnrm, d->sslidx, g_ssl_npts, C, S, 1.f, d->sslg);
                dn_emb_std(d->ssle, g_ssl_npts, C, d->sslvo + 1);
            }
            unet_set_emb_grad(d->u, d->sslg); d->ssl_fresh = 1;
        } else unet_set_emb_grad(d->u, nullptr);
    }
    if (g_centre > 0.f && train && g_unwrap2) {   /* --centre-margin: the GT planes and the distill targets only in the central region (no supervised voxel lacks context);
                                                     before the head-slab pass, which returns early (11-30: was after it, so try9-style runs ignored it) */
        const int mg = (int)(g_centre * (float)P);
        dn_centre_fill(d->sdb, B, g_Pz, P, mg, 255); dn_centre_fill(d->w4, B, g_Pz, P, mg, 255); dn_centre_fill(d->wc, B, g_Pz, P, mg, 255);
    }
    if (g_head_slab && train && g_distill && g_unwrap2) {   /* (11-30: the head-slab path returns below, before the whole-window losses: the
                                                                 GT-point terms on the distill head's cells here, after its cosine gradient) */
        if (g_nce_w > 0.f) nce_loss(d, P);
        if (g_far_w > 0.f) far_step(d, P);
    }
    if (g_head_slab) {   /* the head per z-slab: the loss statistics now, the gradients in the backward (head_slab_cb) */
        int prof = ufsm_env_on("UFSM_PROF");
        if (prof) nn_prof_begin(6);
        d->gl = nullptr; d->hs_dice = dice_w; d->hs_train = train;
        head_slab_pass(d, 0);
        if (g_lat && train && !g_lat_hs) {   /* --lat: the gradient pass now (the network's head is whole on the cell grid), into the coarse gradient */
            const size_t nc = (size_t)LGFC * (g_Pz / 4) * (P / 4) * (P / 4);
            nn_zero(d->latg, nc * 4);
            head_slab_pass(d, 1);
            if (d->hsplit) nn_event_record(d->ev_hs, 0);   /* (the callback's record: this mode runs the gradient pass here) */
            nn_f32_to_h16(d->latg, nc, d->latgl, 1.f);   /* (the slab gradients carry the gradient scale already) */
            d->gl = d->latgl; nn_ptick("other: gradient pass tail (f32 -> h16)");
        }
        if (prof) nn_prof_end();
        return;
    }
    if (d->gl_inplace && train && !unet_logits_h16(d->u)) {   /* this layout kept fp32 logits (non-lean or narrow nets): a separate gradient */
        d->gl_inplace = 0;
        if (!d->gl) d->gl = nn_malloc((size_t)B * g_cout * xs.d * P * P * (g_g16 ? 2 : 4));
        fprintf(stderr, "logit gradient: fp32 logits in this layout, separate gradient buffer\n");
    }
    if (d->gl_inplace && train && unet_logits_in_gx(d->u)) {   /* the fp16 logits sit at the start of gout[0], which the head's backward-data writes
                                                              (MX-fp4 gradients, lean 2): an in-place gradient would be overwritten as it is read, and
                                                              the head would see gout[0] as plain 16-bit storage. The layout's own scratch (the parked
                                                              skip's buffer with the level-0 A share) or a separate buffer instead */
        d->gl_inplace = 0;
        const size_t gb = (size_t)B * g_cout * xs.d * P * P * (g_g16 ? 2 : 4);
        void *pg = d->lean ? unet_logit_grad_scratch(d->u, gb) : nullptr;
        if (pg && !(d->bat_lo && (char *)pg < d->bat_hi && (char *)pg + gb > d->bat_lo)) { d->gl = pg; d->gl_inside = 1; }
        else if (!d->gl) d->gl = nn_malloc(gb);
        fprintf(stderr, "logit gradient: the logits share the head's input-gradient buffer, gradient %s\n", d->gl_inside ? "in the layout's scratch" : "in a separate buffer");
    }
    if (d->gl_inplace && train) {   /* the losses write each element's gradient over its own logit (read first) */
        if (!g_g16) { fprintf(stderr, "in-place logit gradient: the gradient is not 16-bit (UFSM_GL_SEPARATE=1)\n"); abort(); }
        d->gl = (float *)lg;
    }
    if (d->lean && train && !d->gl_inplace) {   /* the logit gradient lives in the model's gradient buffer B (built by the forward above) */
        const size_t gb = (size_t)B * g_cout * xs.d * P * P * (g_g16 ? 2 : 4);
        void *pg = d->gl_inside ? unet_logit_grad_scratch(d->u, gb) : nullptr;
        if (pg) d->gl = pg;   /* (re)built model: its scratch moved; otherwise the separate buffer allocated at setup */
    }
    shape5 os = g_half ? (shape5){B, g_cout, P, P, P} : unet_out_shape(d->u, xs);
    int prof = ufsm_env_on("UFSM_PROF");
    if (prof) nn_prof_begin(6);
    shape5 ts = os; if (g_aff || g_fibdir > 0) ts.c = NCH;   /* B == 1: the target channels are the leading output channels */
    nn_set_logits_h16((!g_half || g_pkf) && unet_logits_h16(d->u));   /* lean 2: fp16 logits in the gradient buffer */
    if (g_restore && g_rpairs) nn_restore_pair_loss(lg, unet_logits_h16(d->u), d->rlow, d->t, d->t + (size_t)g_Pz * P * P, g_Pz, P, P, &g_rpw, train ? d->gl : nullptr, g_g16, nn_get_f16(),
                                                    nn_get_grad_scale(), d->rst, d->rrd, !train);
    else if (g_restore) nn_restore_loss(lg, unet_logits_h16(d->u), d->rlow, d->t, g_Pz, P, P, g_reps, g_rmse, g_redge, train ? d->gl : nullptr, g_g16, nn_get_f16(), nn_get_grad_scale(), d->rst);
    else if (g_unwrap2) {}   /* no recto / ink heads */
    else if (g_unwrap) {   /* recto on target 0 with the label mask; ink on target 1 over all papyrus, each its own loss */
        const size_t l3 = (size_t)os.d * os.h * os.w, eb = g_g16 ? 2 : 4, le = unet_logits_h16(d->u) ? 2 : 4;
        const shape5 one = {1, 1, os.d, os.h, os.w};
        nn_loss_async_tol(lg, d->t, d->m, d->w, one, dice_w, train ? d->gl : nullptr, d->scratch, d->tolc);
        nn_loss_async_tol((const float *)((const char *)lg + l3 * le), d->t + l3, d->pm, d->w + 1, one, g_ink_dice, train ? (float *)((char *)d->gl + l3 * eb) : nullptr, d->iscratch, nullptr);
        if (train && g_ink_lambda != 1.f) nn_loss_grad_scale((char *)d->gl + l3 * eb, l3, g_ink_lambda);
    } else if (g_pkf) nn_loss_pack(lg, g_pack ? nullptr : d->t, d->m, d->w, ts, dice_w, train ? d->gl : nullptr, d->scratch);   /* (ts: the full-resolution window;
                                                                                                       --pack-targets: the codes in m) */
    else if (!g_verso_on) nn_loss_async_tol(lg, d->t, d->m, d->w, ts, dice_w, train ? d->gl : nullptr, d->scratch, d->tolc);
    else {   /* recto labels (trust-band mask) and verso teacher targets (every owned voxel), each its own loss. A swap step
                (direction reversed) exchanges the output channels they train: reversing the direction exchanges the faces */
        const size_t l3 = (size_t)os.d * os.h * os.w, eb = g_g16 ? 2 : 4, le = unet_logits_h16(d->u) ? 2 : 4;
        const int cr = g_verso_flip ? 1 : 0, cv = 1 - cr;
        const shape5 one = {1, 1, os.d, os.h, os.w};
        nn_loss_async_tol((const float *)((const char *)lg + cr * l3 * le), d->t, d->m, d->w, one, dice_w, train ? (float *)((char *)d->gl + cr * l3 * eb) : nullptr, d->scratch, d->tolc);
        nn_loss_async_tol((const float *)((const char *)lg + cv * l3 * le), d->t + l3, d->vmask, d->vw, one, dice_w, train ? (float *)((char *)d->gl + cv * l3 * eb) : nullptr, d->vscratch, nullptr);
        if (train && g_verso_lambda != 1.f) nn_loss_grad_scale((char *)d->gl + cv * l3 * eb, l3, g_verso_lambda);
    }
    if (g_verso_on && ufsm_env_on("UFSM_VERSO_CHECK")) {   /* what the losses actually read */
        const size_t l3 = (size_t)os.d * os.h * os.w; uint8_t *h = malloc(2 * l3); nn_sync(); nn_d2h(h, d->t, 2 * l3);
        double a = 0, b = 0, ab = 0; for (size_t k = 0; k < l3; k++) { a += h[k]; b += h[l3 + k]; ab += abs((int)h[k] - (int)h[l3 + k]); }
        fprintf(stderr, "verso check (GPU %d) at the loss: mean recto target %.1f, verso target %.1f, |difference| %.1f\n", d->dev, a / l3, b / l3, ab / l3);
        free(h);
    }
    if (g_aff) nn_aff_loss_async(lg, os, 1 + g_verso, d->band, g_aff_off, dice_w, g_aff_lambda, train ? d->gl : nullptr, d->aff_fin);
    if (g_side) {   /* recto / verso side: BCE over known papyrus voxels (B == 1); split: halo planes are the other GPU's */
        const size_t l3 = (size_t)os.d * os.h * os.w, eb = g_g16 ? 2 : 4, le = unet_logits_h16(d->u) ? 2 : 4;
        if (g_ptrunc_on) { fprintf(stderr, "--phase-trunc needs the head-slab loss path (task unwrap / unwrap2, B 1, no --split; UFSM_HEAD_SLAB on)\n"); abort(); }
        if (g_side == 2) nn_phase_targets(d->sdb, l3, d->sidet, d->sidem); else nn_side_targets(d->sdb, l3, d->sidet, d->sidem);
        if (g_side == 2 && g_unwrap && g_packed_w > 1) nn_packed_mask(d->sdb, os.d, os.h, os.w, g_norm_s, d->um, g_packed_um, g_packed_w, d->sidem);   /* packed sheets weigh more */
        if (g_side == 2 && g_unwrap && g_sheet_hi > 0) nn_sheet_mask_z(d->sdb, os.d, os.h, os.w, g_norm_s, g_sheet_lo, g_sheet_hi, d->sidem, 0, os.d);
        if (ufsm_env_on("UFSM_SIDE_CHECK")) {   /* what the side / phase loss reads: known labels and the mask */
            uint8_t *h = malloc(2 * l3); nn_sync(); nn_d2h(h, d->sdb, l3); nn_d2h(h + l3, d->sidem, l3);
            size_t kn = 0, mk = 0; for (size_t k = 0; k < l3; k++) { kn += h[k] != 255; mk += h[l3 + k] != 0; }
            fprintf(stderr, "side check (GPU %d): %zu of %zu voxels known, %zu in the mask\n", d->dev, kn, l3, mk); free(h);
        }
        if (d->side == 0) nn_zero(d->sidem + l3 - (size_t)g_h0 * P * P, (size_t)g_h0 * P * P);
        else if (d->side == 1) nn_zero(d->sidem, (size_t)g_h0 * P * P);
        const shape5 one = {1, g_side_nc, os.d, os.h, os.w};
        nn_loss_async_tol((const float *)((const char *)lg + g_side_ch * l3 * le), d->sidet, d->sidem, d->sidew, one, 0.f,
                          train ? (float *)((char *)d->gl + g_side_ch * l3 * eb) : nullptr, d->sscratch, nullptr);
        if (train && g_side_lambda != 1.f) nn_loss_grad_scale((char *)d->gl + g_side_ch * l3 * eb, g_side_nc * l3, g_side_lambda);
    }
    if (g_fibdir > 0) {   /* --fib-dir: the axis of the H / V label tubes (after the window's augmentation: the targets are in output coordinates) */
        const size_t l3 = (size_t)os.d * os.h * os.w, eb = g_g16 ? 2 : 4, le = unet_logits_h16(d->u) ? 2 : 4;
        nn_fib_dir_targets(d->t, d->m, os.d, os.h, os.w, g_fd_r, 0.6f, d->nt, d->nm);
        if (d->side == 0) nn_zero(d->nm + l3 - (size_t)g_h0 * P * P, (size_t)g_h0 * P * P);
        else if (d->side == 1) nn_zero(d->nm, (size_t)g_h0 * P * P);
        const shape5 seven = {1, 7, os.d, os.h, os.w};
        float pw0, rw0; int u70; nn_loss_cfg_get(&pw0, &rw0, &u70); nn_set_pos_weight(1.f);   /* (soft regression targets: no --pos-weight) */
        nn_loss_async_tol((const float *)((const char *)lg + g_norm_ch * l3 * le), d->nt, d->nm, d->nw, seven, 0.f,
                          train ? (float *)((char *)d->gl + g_norm_ch * l3 * eb) : nullptr, d->nscratch, nullptr);
        nn_set_pos_weight(pw0);
        if (train && g_fibdir != 1.f) nn_loss_grad_scale((char *)d->gl + g_norm_ch * l3 * eb, 7 * l3, g_fibdir);
    }
    if (g_unwrap) {   /* normal n n^T and density from the phase gradient; split: halo planes are the other GPU's */
        const size_t l3 = (size_t)os.d * os.h * os.w, eb = g_g16 ? 2 : 4, le = unet_logits_h16(d->u) ? 2 : 4;
        nn_unwrap_targets2(d->sdb, os.d, os.h, os.w, g_norm_s, dens_scale_win(d->um), g_dens_code, d->um, g_packed_um, g_packed_w, d->nt, d->nm);
        if (d->side == 0) nn_zero(d->nm + l3 - (size_t)g_h0 * P * P, (size_t)g_h0 * P * P);
        else if (d->side == 1) nn_zero(d->nm, (size_t)g_h0 * P * P);
        const shape5 seven = {1, 7, os.d, os.h, os.w};
        nn_loss_async_tol((const float *)((const char *)lg + g_norm_ch * l3 * le), d->nt, d->nm, d->nw, seven, 0.f,
                          train ? (float *)((char *)d->gl + g_norm_ch * l3 * eb) : nullptr, d->nscratch, nullptr);
        if (train && g_dens_lambda == g_norm_lambda) { if (g_norm_lambda != 1.f) nn_loss_grad_scale((char *)d->gl + g_norm_ch * l3 * eb, 7 * l3, g_norm_lambda); }
        else if (train) {   /* --density-lambda: normals (6 channels) and density (channel + 6) weighted apart; the count loss below adds unscaled */
            if (g_norm_lambda != 1.f) nn_loss_grad_scale((char *)d->gl + g_norm_ch * l3 * eb, 6 * l3, g_norm_lambda);
            if (g_dens_lambda != 1.f) nn_loss_grad_scale((char *)d->gl + (g_norm_ch + 6) * l3 * eb, l3, g_dens_lambda);
        }
        if (getenv("UFSM_DUMP_DENS")) {   /* diagnostic: the mid-z plane of sigmoid(density logit) x 255 of the first UFSM_DUMP_N (4) windows
                                               as PREFIX-NN.pgm (+ source / level / corner on stderr), for an A/B against predict --channel */
            static int ndd = 0; const int N = getenv("UFSM_DUMP_N") ? atoi(getenv("UFSM_DUMP_N")) : 4;
            if (ndd < N && os.h == os.w) {
                const int dch_ = getenv("UFSM_DUMP_DENS_CH") ? atoi(getenv("UFSM_DUMP_DENS_CH")) : g_norm_ch + 6;   /* (default: the density channel) */
                const size_t pl = (size_t)os.h * os.w, off = ((size_t)dch_ * l3 + (size_t)(os.d / 2) * pl) * le;
                void *hb = malloc(pl * le); uint8_t *img = malloc(pl);
                if (hb && img) {
                    nn_sync(); nn_d2h(hb, (const char *)lg + off, pl * le);
                    for (size_t k = 0; k < pl; k++) { float v; if (le == 2) { _Float16 h; memcpy(&h, (char *)hb + 2 * k, 2); v = (float)h; } else memcpy(&v, (char *)hb + 4 * k, 4);
                        const float sgm = 1.f / (1.f + expf(-v)); img[k] = (uint8_t)lrintf(255.f * sgm); }
                    char path[1100]; snprintf(path, sizeof path, "%s-c%d-%02d.pgm", getenv("UFSM_DUMP_DENS"), dch_, ndd);
                    FILE *f = fopen(path, "wb"); if (f) { fprintf(f, "P5\n%d %d\n255\n", os.w, os.h); fwrite(img, 1, pl, f); fclose(f); }
                    fprintf(stderr, "dumped channel %d le %d %s (source %d, level %d, um %.3f, corner %lld %lld %lld, window %d^3, plane z %d)\n", dch_, (int)le, path, d->srcb[d->cur], d->lvlb[d->cur], d->um,
                            (long long)d->cornb[d->cur][0], (long long)d->cornb[d->cur][1], (long long)d->cornb[d->cur][2], os.h, os.d / 2);
                    ndd++;
                }
                free(hb); free(img);
            }
        }
        if (g_count_lambda > 0) {   /* turns along sheet-normal segments: the density integral against the true count */
            const size_t dch = (size_t)(g_norm_ch + 6);
            nn_count_strata(g_cnt_ns, g_cnt_edges, d->um);
            nn_count_loss((const char *)lg + dch * l3 * le, d->sdb, os.d, os.h, os.w, g_norm_s, g_count_K, g_count_L, dens_scale_win(d->um),
                          ((uint64_t)d->dev << 48) ^ d->cnt_step++, g_count_lambda, train ? (char *)d->gl + dch * l3 * eb : nullptr, d->cnt_acc, d->cnt_seg, d->cnt_nv, d->cnt_out);
        }
        if (g_unwrap2)   /* the winding mod 4, gauge-free, over the phase mask (its halo planes zeroed above) */
            nn_wind4_loss((const char *)lg + (size_t)g_w4_ch * l3 * le, (const char *)lg + (size_t)(g_w4_ch + 1) * l3 * le, d->w4, d->wc, d->sidem, l3, d->w4ds, d->w4fin, g_w4_lambda,
                          train ? (char *)d->gl + (size_t)g_w4_ch * l3 * eb : nullptr, train ? (char *)d->gl + (size_t)(g_w4_ch + 1) * l3 * eb : nullptr);
        if (g_nce_w > 0.f && train && g_distill && g_unwrap2 && !g_head_slab) nce_loss(d, P);
        if (g_far_w > 0.f && train && g_distill && g_unwrap2 && !g_head_slab) far_step(d, P);
    }
    if (g_cond) {   /* the winding mod 14 / mod 2 heads (unknown winding, and samples drawn without a condition, are masked) */
        const size_t l3 = (size_t)os.d * os.h * os.w, eb = g_g16 ? 2 : 4, le = unet_logits_h16(d->u) ? 2 : 4;
        nn_cond_targets(d->wd, l3, d->ct4, d->cm4);
        const shape5 four = {1, 4, os.d, os.h, os.w};
        nn_loss_async_tol((const float *)((const char *)lg + g_cond_ch * l3 * le), d->ct4, d->cm4, d->cw4, four, 0.f,
                          train ? (float *)((char *)d->gl + g_cond_ch * l3 * eb) : nullptr, d->cscratch, nullptr);
        if (train && g_cond_lambda != 1.f) nn_loss_grad_scale((char *)d->gl + g_cond_ch * l3 * eb, 4 * l3, g_cond_lambda);
        nn_zero(d->cacc, 2 * sizeof(unsigned long long)); nn_cond_acc((const char *)lg + g_cond_ch * l3 * le, le == 2, d->wd, l3, d->cacc);
    }
    if (g_pap_head) {   /* papyrus / void: BCE over the scroll's voxels (CT > 0) that the gap labels do not ignore */
        const size_t l3 = (size_t)os.d * os.h * os.w, eb = g_g16 ? 2 : 4, le = unet_logits_h16(d->u) ? 2 : 4;
        nn_pap_targets(d->pap, d->pm, l3, d->pt1, d->pmk1);
        const shape5 one = {1, 1, os.d, os.h, os.w};
        nn_loss_async_tol((const float *)((const char *)lg + g_pap_ch * l3 * le), d->pt1, d->pmk1, d->pw1, one, 0.f,
                          train ? (float *)((char *)d->gl + g_pap_ch * l3 * eb) : nullptr, d->pscr, nullptr);
        if (train && g_pap_lambda != 1.f) nn_loss_grad_scale((char *)d->gl + g_pap_ch * l3 * eb, l3, g_pap_lambda);
    }
    sheet_objective(d,os,P,train);
    if (g_half && !g_pkf && train) nn_lowres_grad(d->gl, g_g16, hs, g_hdiv, hm, d->lrt, d->glh);   /* the logit gradient on the network's grid */
    if (prof) nn_prof_end();
}
/* task restore: the loss sums of the last forward (rst_h); out[0] the Charbonnier term, out[NCH] the edge term */
static double restore_fetch(gpu_state *d, float *out) {
    nn_d2h(d->rst_h, d->rst, (g_rpairs ? RP_NST : 8) * sizeof(double));
    if (g_rpairs) {   /* real pairs: main + edge + MSE + downsample consistency */
        const double *s = d->rst_h, n = s[0] > 0 ? s[0] : 1, edge = s[5] > 0 ? s[6] / s[5] : 0, ds = s[8] > 0 ? s[7] / s[8] : 0;
        for (int c = 0; c < 2 * NCH + 1; c++) out[c] = 0;
        out[0] = (float)(s[1] / n); out[NCH] = (float)edge; out[2 * NCH] = 1;
        return s[1] / n + 0.5 * g_rmse * s[3] / 4096.0 / n + g_redge * edge + g_rpw.ds * ds + g_rpw.unc * s[15] / n;
    }
    const double *s = d->rst_h, n = s[0] > 0 ? s[0] : 1, edge = s[5] > 0 ? s[6] / s[5] : 0;
    for (int c = 0; c < 2 * NCH + 1; c++) out[c] = 0;
    out[0] = (float)(s[1] / n); out[NCH] = (float)edge; out[2 * NCH] = 1;
    return s[1] / n + 0.5 * g_rmse * s[3] / 4096.0 / n + g_redge * edge;
}
static double psnr_of(double sse, double n) { return n > 0 && sse > 0 ? 10.0 * log10(255.0 * 255.0 * n / sse) : 99.0; }
/* real pairs validation (g_rpv: per source the RP_NST sums of its validation windows): per pair and per role (training pairs' held-out boxes,
   "val" pairs) PSNR of output / input against the target (after the intensity map), SSIM over 8^3 blocks, gradient PSNR; restore_val.csv;
   the criterion (best.ckpt) is minus the mean PSNR gain over every validated pair */
static double *g_rpv;
static void restore_pair_report(const sources *S, const char *out, int step, double *vcrit) {
    char cp_[1400]; snprintf(cp_, sizeof cp_, "%s/restore_val.csv", out);
    FILE *rf = fopen(cp_, "a");
    if (rf) { fseek(rf, 0, SEEK_END); if (!ftell(rf)) fprintf(rf, "step,pair,role,voxels,psnr,input_psnr,gain,ssim,input_ssim,grad_psnr,input_grad_psnr\n"); }
    double gs = 0; int ng = 0, nr[2] = {0, 0}; double rs[2][4] = {{0}};
    for (int i = 0; i < S->n; i++) {
        const double *v = g_rpv + (size_t)i * RP_NST; if (!(v[0] > 0) || !S->src[i].srp) continue;
        const int role = S->src[i].srp->role;
        const double p = psnr_of(v[3], v[0]), pb = psnr_of(v[4], v[0]), ss = v[13] > 0 ? v[11] / v[13] : 0, sb = v[13] > 0 ? v[12] / v[13] : 0,
                     gp = psnr_of(v[9], v[5]), gb = psnr_of(v[10], v[5]);
        fprintf(stderr, "val sr %s (%s): psnr %.3f (input %.3f, gain %+.3f) ssim %.4f (input %.4f) grad psnr %.3f (input %.3f)\n", S->src[i].name, role ? "val" : "test",
                p, pb, p - pb, ss, sb, gp, gb);
        if (rf) fprintf(rf, "%d,%s,%s,%.0f,%.4f,%.4f,%.4f,%.5f,%.5f,%.4f,%.4f\n", step, S->src[i].name, role ? "val" : "test", v[0], p, pb, p - pb, ss, sb, gp, gb);
        gs += p - pb; ng++; nr[role]++; rs[role][0] += p - pb; rs[role][1] += ss - sb; rs[role][2] += gp - gb; rs[role][3] += ss;
    }
    for (int r = 0; r < 2; r++) if (nr[r]) fprintf(stderr, "val sr step %d %s pairs (%d): mean gain psnr %+.4f dB ssim %+.5f (ssim %.4f) grad psnr %+.4f dB\n", step, r ? "val" : "held-out test",
                                                    nr[r], rs[r][0] / nr[r], rs[r][1] / nr[r], rs[r][3] / nr[r], rs[r][2] / nr[r]);
    if (rf) fclose(rf);
    if (ng) *vcrit = -gs / ng;
}
/* fetch the loss parts of the last run_batch on this GPU (synchronous); returns the scalar loss */
/* the KL of a head-slab loss (C channels, its finished scratch): per active channel (mask weight >= 1) its mean bce minus the targets'
   mean entropy (hs_ent, fetched into ent_h), averaged over those channels; NAN without one */
static float hs_kl(const gpu_state *d, const float *scratch, int C, int he) {
    float h[5 * 8 + 2 * 8 + 2]; if (C > 8) return NAN;
    nn_d2h(h, scratch, (size_t)(5 * C + 2 * C + 2) * sizeof(float));
    const float *fin = h + 5 * C; double k = 0; int n = 0;
    for (int c = 0; c < C; c++) if (h[5 * c] >= 1.f) { k += fin[c] - d->ent_h[he + c] / h[5 * c]; n++; }
    return n ? (float)(k / n) : NAN;
}
static void fetch_kl(gpu_state *d) {   /* the heads' KLs and the phase angle error of the last head-slab statistics pass (log) */
    d->kl_side = d->kl_rv = d->kl_norm = d->kl_w4 = d->kl_ink = d->kl_fib[0] = d->kl_fib[1] = d->ang_side = NAN;
    if (!g_head_slab || !d->hs_ent) return;
    nn_d2h(d->ent_h, d->hs_ent, HE_N * sizeof(double));
    if (g_side && d->sscratch) d->kl_side = hs_kl(d, d->sscratch, g_side_nc, HE_SIDE);
    if (g_rv == 2 && d->rvscratch) d->kl_rv = hs_kl(d, d->rvscratch, 2, HE_RV);
    if (g_unwrap && d->nscratch) d->kl_norm = hs_kl(d, d->nscratch, 7, HE_NORM);
    if (g_unwrap2 && d->w4h[2] > 0) d->kl_w4 = d->w4h[0] - d->w4h[6];
    if (g_ink2 && d->iscratch) d->kl_ink = hs_kl(d, d->iscratch, 1, HE_INK);
    if (g_fibh) { const float a = hs_kl(d, d->fhs[0], 1, HE_FIBH), b = hs_kl(d, d->fhs[1], 1, HE_FIBV);
                  d->kl_fib[0] = isnan(a) ? b : isnan(b) ? a : 0.5f * (a + b); d->kl_fib[1] = hs_kl(d, d->fds, 7, HE_FDIR); }
    if (d->ent_h[HE_ANG + 1] > 0) d->ang_side = (float)(d->ent_h[HE_ANG] / d->ent_h[HE_ANG + 1]);
}
static double fetch_loss(gpu_state *d, int B, int P, float dice_w, float *out) {
    if (g_restore) return restore_fetch(d, out);
    shape5 os = g_half ? (shape5){B, g_cout, P, P, P} : unet_out_shape(d->u, (shape5){B, g_xc, d->side >= 0 ? g_Dl : g_Pz, P, P});
    if (g_aff || g_fibdir > 0) os.c = NCH;
    if (!g_verso_on && !g_unwrap) nn_loss_fetch(d->scratch, os, out);
    d->ink_loss = d->norm_loss = d->norm_raw = d->w4_loss = 0; d->mil_loss = 0;
    if (g_fibdir > 0) {   /* the direction head's 7 BCEs: logged unweighted (dir bce), added at lambda */
        nn_loss_fetch(d->nscratch, (shape5){1, 7, 1, 1, 1}, d->nout);
        float nb = 0; for (int c = 0; c < 7; c++) nb += d->nout[c];
        d->norm_raw = nb / 7; d->norm_loss = g_fibdir * nb / 7;
    }
    if (g_unwrap) {   /* recto parts laid out as the NCH-channel fetch does; the ink and normal / density losses */
        for (int c = 0; c < 2 * NCH + 1; c++) out[c] = 0;
        if (!g_unwrap2) {
            float r[3]; nn_loss_fetch(d->scratch, (shape5){1, 1, 1, 1, 1}, r);
            out[0] = r[0]; out[NCH] = r[1]; out[2 * NCH] = r[2];
            nn_loss_fetch(d->iscratch, (shape5){1, 1, 1, 1, 1}, d->iout); d->ink_loss = g_ink_lambda * (d->iout[0] + g_ink_dice * d->iout[1]);
        } else {
            d->iout[0] = d->iout[1] = d->iout[2] = 0; nn_d2h(d->w4h, d->w4fin, 8 * sizeof(float));
            if (g_ink2) { nn_loss_fetch(d->iscratch, (shape5){1, 1, 1, 1, 1}, d->iout); d->ink_loss = g_ink_lambda * (d->iout[0] + g_ink_dice * d->iout[1]); }
            if (g_inkpu) { float c[8]; nn_d2h(c, d->pucoef, sizeof c); d->pu_loss = c[4]; d->pu_clamp = c[5]; d->pu_act = c[7]; }   /* --ink-loss brier-nnpu (logged; not in the step loss) */
            d->mil_loss = d->mil_raw = 0;
            if (d->mil_n) { double s = 0; nn_d2h(&s, d->milloss, sizeof s); float hs = 1.f; if (d->mil_hs) nn_d2h(&hs, d->hgsd + 2, sizeof hs);
                d->mil_loss = s / (d->mil_gs * hs); d->mil_raw = s / (d->mil_den * hs); }   /* --ink-mil */   /* (--ink-head: the logged loss at lambda, not the source weight) */
        }
        nn_loss_fetch(d->nscratch, (shape5){1, 7, 1, 1, 1}, d->nout);
        if (g_fibn) nn_d2h(d->fib_h, d->fibacc, 2 * sizeof(double));   /* --fib-normal-lambda: valid fibre voxels, sum t^T N t (the statistics pass) */
        float nb = 0; for (int c = 0; c < 6; c++) nb += d->nout[c];
        d->norm_raw = (nb + d->nout[6]) / 7; d->norm_loss = (g_norm_lambda * nb + g_dens_lambda * d->nout[6]) / 7;   /* (the logged unweighted mean: norm_raw) */
        if (g_unwrap2) d->w4_loss = g_w4_lambda * d->w4h[0];
    }
    d->dv_loss = 0;
    if (g_dvn) { nn_d2h(d->dv_h, d->dvacc, 4 * sizeof(double)); d->dv_loss = d->dv_h[0] >= 1 ? g_dv_lambda * d->dv_h[1] / d->dv_h[0] : 0; }   /* --density-nll: lambda x the mean NLL */
    d->emb_loss = d->emb_cells = 0; d->nce_loss = d->nce_anch = 0;
    if (g_distill && d->emb_fresh) {   /* --distill: weight x mean 1 - cos over the cells with a target */
        nn_d2h(d->embh, d->embds, 2 * sizeof(double)); d->emb_cells = d->embh[1];
        d->emb_loss = d->embh[1] > 0 ? g_distill_w * d->embh[0] / d->embh[1] : 0;
        if (g_nce_w > 0.f && d->nce_out) { float o[4]; nn_d2h(o, d->nce_out, 16); d->nce_loss = g_nce_w * o[0]; d->nce_anch = o[3]; }
    }
    d->ssl_loss = d->ssl_cells = 0; d->sslvh[0] = d->sslvh[1] = 0; d->ssl_heads_loss = 0; for (int h = 0; h < SSLH_MAX; h++) d->sslh_loss[h] = 0;
    if (g_sslh.nh > 0 && d->ssl_fresh && d->sslh_on) {   /* --ssl-heads: per head weight x its mean BCE */
        nn_d2h(d->sslhsh, d->sslhs, 2 * SSLH_MAX * sizeof(double));
        for (int h = 0; h < g_sslh.nh; h++) { d->sslh_loss[h] = d->sslhsh[2 * h + 1] > 0 ? g_sslh_w[h] * d->sslhsh[2 * h] / d->sslhsh[2 * h + 1] : 0; d->ssl_heads_loss += d->sslh_loss[h]; }
    }
    if (g_ssl && d->ssl_fresh) {   /* --ssl: weight x mean 1 - cos over the targeted cells, the hinge's loss and the points' mean std */
        nn_d2h(d->sslh, d->sslds, 2 * sizeof(double)); nn_d2h(d->sslvh, d->sslvo, 2 * sizeof(float)); d->ssl_cells = d->sslh[1];
        d->ssl_loss = (d->sslh[1] > 0 ? g_ssl_w * d->sslh[0] / d->sslh[1] : 0) + d->sslvh[0];
        if (g_ssl_proto) { nn_d2h(d->proto_h, d->pout, 3 * sizeof(float)); d->ssl_loss = (d->pn > 0 ? g_ssl_w * d->proto_h[0] : 0) + d->sslvh[0]; d->proto_h[3] = (float)d->pn; }
    }
    d->ds_loss = 0;
    if (g_ds && d->ds_fresh) for (int j = 1; j <= g_ds; j++) {   /* weight x mean over the active channels of bce + dice_w dice */
        shape5 sj; unet_ds_logits(d->u, j, &sj); float *o = d->ds_out[j]; nn_loss_fetch(d->ds_scr[j], sj, o);
        double s = 0; int nc = 0;
        for (int c = 0; c < sj.c && c < g_tc; c++) if (o[c] != 0.f || o[sj.c + c] != 0.f) { s += o[c] + dice_w * o[sj.c + c]; nc++; }
        d->ds_loss += powf(g_ds_w, (float)j) * g_ds_frac * (nc ? s / nc : 0);
    }
    d->pg_loss = 0;
    if (g_pg_lambda > 0 && g_head_slab) { nn_d2h(d->pg_h, d->hs_ds + 56, 2 * sizeof(double)); if (d->hs_train) nn_d2h(d->pg_h, d->hs_ds + 58, sizeof(double));   /* (training: the loss sum of the gradient pass) */
        d->pg_loss = d->pg_h[1] > 0 ? g_pg_lambda * d->pg_h[0] / d->pg_h[1] : 0; }
    d->topo_loss = 0;
    if (g_topo_lambda > 0 && g_head_slab) { nn_d2h(d->topo_h, d->topo_ds, 8 * sizeof(double)); if (d->hs_train) { d->topo_h[0] = d->topo_h[4]; d->topo_h[2] = d->topo_h[6]; d->topo_h[3] = d->topo_h[7]; }   /* (training: the gradient pass's sums over the statistics pass's weight) */
        d->topo_loss = d->topo_h[1] > 0 ? g_topo_lambda * d->topo_h[0] / d->topo_h[1] : 0; }
    d->count_loss = 0;
    if (g_count_lambda > 0) { nn_d2h(d->cnt_h, d->cnt_out, 21 * sizeof(float)); d->count_loss = g_count_lambda * d->cnt_h[0]; }
    d->cond_loss = 0;
    if (g_cond) {   /* mean bce over the 4 winding channels, times lambda */
        nn_loss_fetch(d->cscratch, (shape5){1, 4, 1, 1, 1}, d->cout4);
        d->cond_loss = g_cond_lambda * (d->cout4[0] + d->cout4[1] + d->cout4[2] + d->cout4[3]) / 4;
        nn_d2h(d->cacc_h, d->cacc, 2 * sizeof(unsigned long long));
    }
    d->pap_loss = 0;
    if (g_pap_head) {
        nn_loss_fetch(d->pscr, (shape5){1, 1, 1, 1, 1}, d->pout3); d->pap_loss = g_pap_lambda * d->pout3[0];
    }
    d->aff_loss = 0;
    if (g_aff) {   /* mean over the affinity channels of bce + dice_w dice, times lambda */
        nn_aff_loss_fetch(d->aff_fin, g_aff_off.K, d->aff_out);
        for (int k = 0; k < g_aff_off.K; k++) d->aff_loss += d->aff_out[k * 6] + dice_w * d->aff_out[k * 6 + 1];
        d->aff_loss *= g_aff_lambda / g_aff_off.K;
    }
    d->side_loss = 0;
    if (g_side) {   /* sout[0] := mean bce over the side channels */
        nn_loss_fetch(d->sscratch, (shape5){1, g_side_nc, 1, 1, 1}, d->sout);
        if (ufsm_env_on("UFSM_SIDE_CHECK")) fprintf(stderr, "side check (GPU %d): bce %g %g dice %g %g active %g\n", d->dev, d->sout[0], d->sout[1], d->sout[2], d->sout[3], d->sout[4]);
        if (g_side_nc == 2) d->sout[0] = 0.5f * (d->sout[0] + d->sout[1]);
        d->side_loss = g_side_lambda * d->sout[0];
    }
    d->fib_loss = d->fib_raw[0] = d->fib_raw[1] = 0;
    if (g_fibh) {   /* --fib-head: the mean bce of the known H / V voxels, the direction bce (7 channels); added at lambda */
        int nk = 0; for (int k = 0; k < 2; k++) { nn_loss_fetch(d->fhs[k], (shape5){1, 1, 1, 1, 1}, d->fhout[k]); if (d->fhout[k][2] > 0) { d->fib_raw[0] += d->fhout[k][0]; nk++; } }
        /* (H + V as summed: the gradient weights H, V and the direction each at lambda, so the logged loss is the objective; it was the mean of H and V, lossbal audit 11-14 #6) */
        nn_loss_fetch(d->fds, (shape5){1, 7, 1, 1, 1}, d->fdout); float nb = 0; for (int c = 0; c < 7; c++) nb += d->fdout[c]; d->fib_raw[1] = nb / 7;
        d->fib_loss = g_fibh_lambda * (d->fib_raw[0] + d->fib_raw[1]);
    }
    d->rv_loss = 0;
    if (g_rv == 2) { nn_loss_fetch(d->rvscratch, (shape5){1, 2, 1, 1, 1}, d->rvout); d->rvout[0] = 0.5f * (d->rvout[0] + d->rvout[1]); d->rv_own = d->rvout[0]; d->rv_loss = g_rv_lambda * d->rvout[0]; }   /* --rv 2: mean bce of the pair */
    fetch_kl(d);
    d->verso_loss = 0;
    if (g_verso_on) {   /* the recto loss ran as a single-channel call: lay its parts out as the NCH-channel fetch does */
        float r[3]; nn_loss_fetch(d->scratch, (shape5){1, 1, 1, 1, 1}, r);
        for (int c = 0; c < 2 * NCH + 1; c++) out[c] = 0;
        out[0] = r[0]; out[NCH] = r[1]; out[2 * NCH] = r[2];
        nn_loss_fetch(d->vscratch, (shape5){1, 1, 1, 1, 1}, d->vout); d->verso_loss = g_verso_lambda * (d->vout[0] + dice_w * d->vout[1]);
    }
    int cout = g_half ? g_cout : unet_cfg_of(d->u)->cout;
    double loss = 0; int active = 0;
    if (g_aff || g_unwrap || g_fibdir > 0) cout = NCH;
    for (int c = 0; c < cout; c++) if (out[c] > 0 || out[cout + c] > 0) { loss += out[c] + dice_w * out[cout + c]; active++; }
    if (g_heads) {   /* each head's loss for the validation table; the logs see the mean over the active recto heads in the NCH layout */
        float rb = 0, rd = 0; int na = 0;
        for (int c = 0; c < cout; c++) {
            if (c == CH_SHEET) continue;
            const int h = c ? c - 1 : 0;
            d->hon[h] = out[c] > 0 || out[cout + c] > 0; d->hl[h] = out[c] + dice_w * out[cout + c];
            if (d->hon[h]) { rb += out[c]; rd += out[cout + c]; na++; }
        }
        const float sb = out[CH_SHEET], sd = out[cout + CH_SHEET], act = out[2 * cout];
        out[CH_RECTO] = na ? rb / na : 0; out[CH_SHEET] = sb; out[NCH + CH_RECTO] = na ? rd / na : 0; out[NCH + CH_SHEET] = sd; out[2 * NCH] = act;
    }
    return (active ? loss / active : 0)+d->sheet_loss+d->aff_loss+d->verso_loss+d->side_loss+d->ink_loss+d->mil_loss+d->norm_loss+d->cond_loss+d->pap_loss+d->count_loss+d->pg_loss+d->topo_loss+d->ds_loss+d->w4_loss+d->nce_loss+d->far_loss+d->emb_loss+d->ssl_loss+d->ssl_heads_loss+d->rv_loss+d->fib_loss+d->dv_loss;
}

/* --split z: forward, loss and backward of one window on both GPUs (src/split.h) */
typedef struct { gpu_state *G; int B, P, train; float dice_w; } split_arg;
/* --split z: both halves' uploads of one batch in a split_run job (the --gpu-aug builders exchange planes / carries / statistics through
   split.c's collectives, which need both sides' threads): op 0 upload_async into buffer idx[side], 2 upload (synchronous) */
typedef struct { gpu_state *G; int op; const batch *b; int idx[2], B, P; } upj_arg;
static void upload_job(int side, void *a) {
    upj_arg *u = a; gpu_state *d = &u->G[side];
    nn_aug_set_slot(g_split_same ? side : 0);   /* (both sides on one device: their own label staging, as their CT's) */
    if (u->op == 0) upload_async(d, u->b, u->idx[side], u->B, u->P); else upload(d, u->b, u->B, u->P);
}
static void split_upload(split_ctx *c, gpu_state *G, int op, const batch *b, int i0, int i1, int B, int P) {
    upj_arg a = {G, op, b, {i0, i1}, B, P};
    split_run(c, upload_job, &a);
    nn_init(G[0].dev);
}
static void split_job(int side, void *a) {
    split_arg *s = a;
    gpu_state *d = &s->G[side];
    run_batch(d, s->B, s->P, s->dice_w, s->train);
    if (s->train) unet_backward_x(d->u, g_half && !g_pkf ? d->glh : d->gl, g_g16);
}


/* --replica-check N (train#9): data-parallel replicas apply the same averaged gradient but are not bit-identical (Muon's per-matrix norm
   sums with double atomics in block order: ~1 ulp per update, a bounded random walk). Every N steps each GPU's fp32 weights are compared
   with GPU 0's, exactly, in host chunks (2 x 4 B per weight over PCIe every N steps: ~0.1 s per 1000 steps on the 92 M net). Logged: the
   weights that differ, max |w_g - w_0|, |w_g - w_0| / |w_0|; a warning above 1e-6 relative (more than ulp drift). --replica-sync 1: then
   GPU 0's weights and EMA are copied to the others (their optimizer state is elementwise on identical gradients: already equal) */
static void replica_check(gpu_state *G, int ng, size_t np, int step, int sync) {
    const size_t CH = (size_t)4 << 20; float *a = malloc(CH * 4), *b = malloc(CH * 4);
    if (!a || !b) { free(a); free(b); return; }
    for (int g = 1; g < ng; g++) {
        size_t nd = 0; double mx = 0, ssd = 0, ss0 = 0;
        for (size_t o = 0; o < np; o += CH) {
            const size_t k = np - o < CH ? np - o : CH;
            nn_init(G[0].dev); nn_sync(); nn_d2h(a, unet_param_ptr(G[0].u) + o, k * 4);
            nn_init(G[g].dev); nn_sync(); nn_d2h(b, unet_param_ptr(G[g].u) + o, k * 4);
            for (size_t i = 0; i < k; i++) {
                ss0 += (double)a[i] * a[i];
                if (memcmp(&a[i], &b[i], 4)) { nd++; const double d = fabs((double)b[i] - a[i]); ssd += d * d; if (!(d <= mx)) mx = d; }
            }
        }
        const double rel = ss0 > 0 ? sqrt(ssd / ss0) : (nd ? INFINITY : 0);
        if (!nd) fprintf(stderr, "  replica check step %d: GPU %d weights bit-identical to GPU %d\n", step, G[g].dev, G[0].dev);
        else fprintf(stderr, "  %sreplica check step %d: GPU %d vs GPU %d: %zu of %zu weights differ, max |dw| %.3g, |dw| / |w| %.3g%s%s\n", rel > 1e-6 || !isfinite(rel) ? "warning: " : "",
                     step, G[g].dev, G[0].dev, nd, np, mx, rel, rel > 1e-6 || !isfinite(rel) ? " (more than ulp drift)" : " (ulp drift)", sync ? "; re-synced from GPU 0" : "");
        if (sync && nd) {
            nn_peer_copy(unet_param_ptr(G[g].u), G[g].dev, unet_param_ptr(G[0].u), G[0].dev, np * 4);
            nn_peer_copy(unet_ema_ptr(G[g].u), G[g].dev, unet_ema_ptr(G[0].u), G[0].dev, np * 4);
            nn_init(G[g].dev); nn_sync(); nn_wmemo_clear();
        }
    }
    nn_init(G[0].dev); free(a); free(b);
}

/* the checkpoint header's "gns" object (appended last, only with --gns): the EMAs, and with --accum auto the accumulation, the step it took
   effect and the updates before it (train reads them back on resume). Replaces an earlier one in DST */
static void gns_extra(char *dst, size_t n, const gns_ema *e, int acc_auto, int accum, int anchor, long upd) {
    char *o = strstr(dst, ",\"gns\":{"); if (o) { *o = 0; strcat(dst, "}"); }
    size_t k = strlen(dst); if (!k || dst[k - 1] != '}') return; dst[--k] = 0;
    k += (size_t)snprintf(dst + k, n - k, ",\"gns\":{\"g2\":%.9g,\"s\":%.9g,\"w\":%.9g,\"n\":%ld", e->g2, e->s, e->w, e->n);
    if (acc_auto && k < n) k += (size_t)snprintf(dst + k, n - k, ",\"accum\":%d,\"anchor\":%d,\"upd\":%ld", accum, anchor, upd);
    if (k < n) snprintf(dst + k, n - k, "}}");
}

/* the checkpoint header's "trainstate" object (appended last, after "gns"; 2026-11-14 trainfix): the accumulation, the step it took effect
   (anchor) and the optimizer updates before it, so a resume continues the optimizer's step count (AdamW's bias correction, the EMA's
   warm-up) whatever --accum it is given; and the 16-bit gradient scale (--gscale-grow). Replaces an earlier one in DST */
static void trainstate_extra(char *dst, size_t n, int accum, int anchor, long upd, float gscale) {
    char *o = strstr(dst, ",\"trainstate\":{"); if (o) { *o = 0; strcat(dst, "}"); }
    size_t k = strlen(dst); if (!k || dst[k - 1] != '}') return; dst[--k] = 0;
    snprintf(dst + k, n - k, ",\"trainstate\":{\"accum\":%d,\"anchor\":%d,\"upd\":%ld,\"gscale\":%.9g}}", accum, anchor, upd, gscale);
}
/* a CSV log's header gains columns (ADD appended) unless it already holds COL: a resumed run appends rows with more fields than its old
   header named. The file is rewritten through a temporary next to it (log.csv is small) */
static void csv_extend_header(const char *path, const char *full) {   /* FULL: the current header; an older one that is a proper prefix of it is extended */
    FILE *f = fopen(path, "r"); if (!f) return;
    char h[4096]; if (!fgets(h, sizeof h, f) || !strchr(h, '\n')) { fclose(f); return; }
    h[strcspn(h, "\n")] = 0; const size_t n = strlen(h);
    if (n >= strlen(full) || strncmp(full, h, n) || full[n] != ',') { fclose(f); return; }
    char tmp[1600]; snprintf(tmp, sizeof tmp, "%s.hdr", path);
    FILE *o = fopen(tmp, "w"); if (!o) { fclose(f); return; }
    fprintf(o, "%s\n", full);
    char buf[1 << 16]; size_t k; while ((k = fread(buf, 1, sizeof buf, f))) fwrite(buf, 1, k, o);
    fclose(f); if (fclose(o) == 0) rename(tmp, path); else remove(tmp);
}

/* the run-health warnings (2026-11-20, devspeed: T9C's ink head row sat at W rms 4.542e-02 from step 11 to 2991 and nobody saw it for
   hours). (a) frozen parameters: the parameters at step0 + 10 kept on the host; at step0 + 100, + 300 and every log line after, a group
   (unet_param_groups: each Muon matrix, each head output row, the AdamW ranges) with |W - W10| / |W10| < 1e-4 (or still all 0) prints
   "WARNING frozen:", while its learning rate is > 0 and its gradient is not all 0 (a head without labels in the run is quiet by design).
   (b) dead loss terms: a step-line term exactly 0 for 100+ steps while its "(N% of windows)" shows labelled windows (N > 0) prints
   "WARNING dead loss:" (ink-only runs on a multi-head net print "phase bce 0.0000 (0% of windows)": quiet). --strict-health 1 exits 4 at the first warning (smoke arms die instead of running
   for hours). mgpu: main (the step loop's log block) */
static int g_strict_health;
static void health_fail(void) { if (g_strict_health) { fprintf(stderr, "--strict-health 1: stopping (exit 4)\n"); fflush(stderr); exit(4); } }
static void health_params(unet *u, int step, int step0, int logstep, float lr, float mlr) {
    static float *w10; static size_t (*rg)[2]; static char (*nm)[40]; static int ng, last = -1; static size_t np;   /* mgpu: main */
    if (step == step0 + 10 && !w10) {
        np = unet_nparams(u); w10 = malloc(np * 4); rg = malloc(4096 * sizeof *rg); nm = malloc(4096 * sizeof *nm);
        if (!w10 || !rg || !nm) { free(w10); w10 = nullptr; return; }
        unet_params_d2h(u, w10); ng = unet_param_groups(u, rg, nm, 4096); return;
    }
    if (!w10 || !(step == step0 + 100 || step == step0 + 300 || (logstep && step > step0 + 300)) || !(lr > 0)) return;
    float *w = malloc(np * 4), *gr = malloc(np * 4); if (!w || !gr) { free(w); free(gr); return; }
    unet_params_d2h(u, w); nn_d2h(gr, unet_grad_ptr(u), np * 4);   /* (the last update's gradient, still in the buffer) */
    int nf = 0; char b[1024]; size_t k = 0;
    for (int i = 0; i < ng; i++) {
        const int mat = !strncmp(nm[i], "conv", 4); if (mat && !(mlr > 0)) continue;
        double gs = 0; for (size_t j = rg[i][0]; j < rg[i][0] + rg[i][1]; j++) gs += (double)gr[j] * gr[j];
        if (gs == 0) continue;   /* (no gradient: a head row without labels in this run, by design; lead 11-20: only labelled groups that stop moving warn) */
        double s0 = 0, d = 0; for (size_t j = rg[i][0]; j < rg[i][0] + rg[i][1]; j++) { const double a = w10[j], e = (double)w[j] - a; s0 += a * a; d += e * e; }
        if (s0 > 0 ? sqrt(d / s0) < 1e-4 : d == 0) { if (nf++ < 12 && k < sizeof b) k += (size_t)snprintf(b + k, sizeof b - k, "%s%s (rms %.3e)", nf > 1 ? ", " : "", nm[i], sqrt(s0 / (double)rg[i][1])); }
    }
    free(w); free(gr);
    if (nf && (step == step0 + 100 || step == step0 + 300 || nf != last)) {
        fprintf(stderr, "WARNING frozen: %d of %d parameter groups unchanged since step %d (|dW| / |W| < 1e-4) at lr %.2e: %s%s\n", nf, ng, step0 + 10, lr, b, nf > 12 ? ", ..." : "");
        health_fail();
    }
    last = nf;
}
static void health_terms(int step, const char *s) {   /* s: the step line's terms; a number after 1-2 words (outside parentheses) is a term's value */
    static struct { char n[40]; int z0, warned; } T[64]; static int nt;   /* mgpu: main */
    char w1[40] = "", w2[40] = ""; int depth = 0;
    for (const char *p = s; *p;) {
        while (*p == ' ') p++; if (!*p) break;
        const char *e = p; while (*e && *e != ' ') e++; const int L = (int)(e - p);
        for (const char *q = p; q < e; q++) depth += (*q == '(') - (*q == ')');
        char t[64]; snprintf(t, sizeof t, "%.*s", L < 63 ? L : 63, p); p = e;
        if (depth > 0 || strchr(t, ')')) { w1[0] = w2[0] = 0; continue; }
        char *end; const double v = strtod(t, &end);
        if (end != t && !*end && *w2) {
            char nmv[40]; snprintf(nmv, sizeof nmv, "%s%s%s", w1, *w1 ? " " : "", w2);
            int i = 0; while (i < nt && strcmp(T[i].n, nmv)) i++;
            if (i == nt && nt < 64) { snprintf(T[nt].n, 40, "%s", nmv); T[nt].z0 = -1; T[nt].warned = 0; nt++; }
            int lab = 0; { const char *q = p; while (*q == ' ') q++; int pc = 0, nn = 0;   /* its windows: "(N% of windows" with N > 0 (lead 11-20: a head with
                no labels in the run, "(0% of windows)", or a term without that count is never "dead"; only labelled terms stuck at 0) */
                if (*q == '(' && sscanf(q, "(%d%%%n", &pc, &nn) == 1 && nn > 0 && !strncmp(q + nn, " of windows", 11)) lab = pc > 0; }
            if (i < nt) {
                if (v != 0 || !strchr(t, '.') || !lab) T[i].z0 = -1;
                else { if (T[i].z0 < 0) T[i].z0 = step;
                       if (step - T[i].z0 >= 100 && !T[i].warned) { T[i].warned = 1; fprintf(stderr, "WARNING dead loss: \"%s\" has been exactly 0 since step %d (an enabled term with no gradient)\n", nmv, T[i].z0); health_fail(); } }
            }
            w1[0] = w2[0] = 0; continue;
        }
        if (end == t) { snprintf(w1, sizeof w1, "%s", w2); snprintf(w2, sizeof w2, "%s", t); } else w1[0] = w2[0] = 0;
    }
}
int cmd_train(int argc, char **argv) {
    setenv("UFSM_CUDA_SYNC", "block", 0);   /* host waits block (nn_sync_mode; UFSM_CUDA_SYNC=auto: the driver's spin): S2E P256 on card 1,
                                               46.6 Mvox/s either way, the process 275 -> 206 CPU-s over 300 steps (perf 11-25) */
    g_tl0 = now(); { const char *e = getenv("UFSM_STARTUP_TIMES"); g_tl_on = !(e && !strcmp(e, "0")); }
    if (ufsm_env_on("UFSM_UW_SELFTEST")) return uw_selftest();
    g_strict_health = opt_atoi("--strict-health", opt(argc, argv, "--strict-health", "0"));   /* 1: exit 4 at a "WARNING frozen:" / "dead loss:" */
    {   /* --ct-gpu-decode D (DESIGN 2026-11-13): the sampler's volcomp CT decode on GPU D (src/nn_gpudec.cu, byte-identical to the CPU decode;
           test_gpudec), i.e. UFSM_GPU_DECODE=1 UFSM_GPU_DECODE_DEV=D, set before the first z3 decode (the sources' draw-index reads) because the
           decoder reads its env once; -1 (default) keeps the CPU decode. Its statistics print at exit. */
        const int gd = opt_atoi("--ct-gpu-decode", opt(argc, argv, "--ct-gpu-decode", "-1"));
        if (gd >= 0) { char b[16]; snprintf(b, sizeof b, "%d", gd); setenv("UFSM_GPU_DECODE", "1", 1); setenv("UFSM_GPU_DECODE_DEV", b, 1);
                       if (!getenv("UFSM_GPU_DECODE_STATS")) setenv("UFSM_GPU_DECODE_STATS", "1", 1);
                       fprintf(stderr, "train: the CT decode (volcomp substreams) on GPU %d (gpudec, byte-identical to the CPU decode)\n", gd); }
    }
    if (argc < 3) {
        fprintf(stderr, "usage: ufsm train <sources.json> --out DIR [--P 512] [--B 1] [--steps 20000] [--lr 1e-3] [--warmup 500 (steps; one step = one window per GPU) | --warmup-updates N (optimizer updates: N x accum steps)] [--wd 0.01]\n"
                        "       [--dice 0.5] [--ema 0.999] [--ema-per update|window] [--widths 16,32,64,80] [--down-norm 1] [--gpus 0,1] [--workers 12 (new runs with --gpu-aug 2: 3)] [--gpu-aug 0|1|2 (new runs: 2)] [--sampler-slots N] [--seed 0] [--det 1] [--resume CKPT] [--finetune 1] [--fp4 0|1|2 (default 2)] [--mem auto|auto16|default|wide] [--opt adamw|muon|anvil] [--muon-lr 0.02] [--muon-beta 0.95] [--anvil-lr 0.023] [--anvil-wd 2.25] [--sched cos|wsd] [--cooldown 0.2]\n"
                        "       [--rv 1 [--rv-iso 64] [--rv-verso-w 1]]\n"
                        "       [--val-batches 8] [--val-P N (validation windows of N^3 whatever P: the same voxels across window sizes)] [--log-every 20] [--val-every 500 (0: only at the end)] [--ckpt-every 1000 (0: only at the end / a stop)] [--clip 5] [--stop-at-update 1 (a signal inside an --accum update stops at its end)] [--gns-skip-echo 1] [--levels 0.5,0.25,0.15,0.1] [--fp32] [--f16 1] [--gscale 1024] [--gscale-grow 0 (N: x2 after N clean steps)] [--gscale-max 65536] [--prec 1|2|3|4] [--input-prec 0|4|8] [--policy enc0=1,dec0.c1=fp16:fp16:fp8,...] [--qat 2|3] [--wq 8|4] [--sparse24 STEP] [--sparse24-mode 1|2|3] [--sparse24-levels 0,1,...] [--sparse24-ramp N] [--sparse24-hard 0|1] [--srste 2e-4] [--pos-weight 1] [--tol 0..2] [--sr 1]\n"
                        "       [--seconds S] [--warmup-seconds S (default 5%% of time budget)] (time-based schedule and final checkpoint)\n"
                        "       [--schedule-seconds S --schedule-elapsed S]   wall-time LR horizon across finite-cover evaluation pauses\n"
                        "       [--cover PLAN.json] [--cover-extend-from OLD_PLAN.json] [--cover-next-pass 1] [--stop-at STEP] [--ct-aug 0|1] [--symmetry-p 1] [--axis-jitter 0] [--limit-seconds 0]\n"
                        "       [--lr-floor 0 (the schedule ends at this fraction of the peak; modded-nanogpt 0.3)] [--wd-nonconv 0 (decay multiplier for GroupNorm, biases, head under Muon / ANVIL)]\n"
                        "       [--muon-c 1 (Muon-C: conv kernels polarised per Fourier frequency)] [--muon-ns fixed|polar (Newton-Schulz maps: fixed quintic | Polar Express)] [--normuon 1 (NorMuon row normalisation)] [--normuon-beta2 0.95] [--muon-vr G (MARS variance reduction, 0.025)] [--muon-scale kj|spectral|rms (rms: r sqrt(max(Co, K)), Moonlight; Muon then takes AdamW-sized lrs) --muon-rms 0.2] [--opt-rest adamw|sign --sign-lr-mult 1] [--muon-tc 2 (Newton-Schulz on cuBLASLt TF32: 2.1x faster step; 1: hand-written fp16 wmma, slower)] [--muon-qkv-split 1] [--muon-wd-mult 1 (x the decay of the Muon matrices)] [--muon-fro 1 (directions rescaled to the nominal Frobenius norm)] [--muon-stem-adamw 1] [--qk-clip TAU (attention: max logit per head held at TAU via the QK-norm gains)] [--muon-cautious 1] [--muon-cwd 1 (cautious weight decay: Muon matrices decay only where step and weight agree in sign)] [--muon-ademamix A --ademamix-b3 0.999 --ademamix-t T] [--muon-kron 1 (Kronecker Co/Ci/taps preconditioner) --muon-kron-b2 0.99 --muon-kron-eps 1e-3 --muon-kron-every 10] [--hyperball 1 (fixed weight / update norms)] [--hb-lr-mult 0.707 (Hyperball lr / Muon lr)]\n"
                        "       [--trunk-lr-mult 1 (lr x F outside the attention stage; no stage: all but the head)] [--trunk-lr-steps N (x F only until step N)] [--ink-head 0|1 (task unwrap2: + the ink logit, channel 11; sources targets.ink prob254, sources ink_weight) --ink-lambda 1 --ink-bias -2 (warm start: the new row) --ink-smooth 0 (label smoothing eps)] [--attn-dcoarse 0|1 (deformable: + the 2x pooled level)] [--attn-deform-init grid|normal]\n"
                        "       [--recall W (recto: + W (1 - soft recall), gradient only)]\n"
                        "       [--dec-convs 2 (convs per decoder level, one value or a list; 1 = one conv, nnU-Net style)]\n"
                        "       [--deep-sup K (1^3 heads on decoder levels 1..K)] [--ds-weight 0.5 (level j: w^j)] [--ds-anneal 1 (weights -> 0 over the run)]\n"
                        "       [--distill C (1^3 head predicting the sources' \"emb\" feature vectors, cosine loss)] [--distill-level 3] [--distill-weight 1]\n"
                        "       [--iso T (void cutoff of sources without \"iso\")] [--iso-void 0|1] [--iso-pap 2] [--iso-lift 0 (voxels)]   void (CT < cutoff, > iso-pap voxels\n"
                        "                                     from papyrus) is background beyond the trust band; labels with no papyrus within iso-lift voxels ignored\n"
                        "       [--shell R (level-0 voxels: background beside a label ignored)] [--dist-head SIGMA (channel 1 = distance ridge of channel 0)]\n"
                        "       [--geometry-aug 0|1] [--rotate-deg 5] [--rotate-p 0.2] [--elastic 1 (amplitude in voxels, 0..10; capped at 0.09 P / 2 pi: invertible)] [--elastic-p 0.15] [--label-morph 0] [--label-morph-p 0.2]\n"
                        "       [--aug-strength 1 (0..2)] [--aug-p 0 (default p of every scanner op)] [--aug-OP-p P] [--aug-drop-ignore 1] [--aug-affine-p 0] [--aug-aniso 0.1] [--aug-shear 0.06]\n"
                        "       [--aug-crush 0 (p: crushed windows of stored-phase sources, src/crush.h)] [--aug-crush-void 0.15,0.5] [--aug-crush-squash 0.5] [--aug-crush-k 1.5,3]\n"
                        "       [--aug-crush-bend 0.5] [--aug-crush-bend-amp 0.06] [--aug-crush-kink 0.25] [--aug-crush-rot 10] [--aug-crush-fine 0 (CT N levels finer, sources \"crush_fine\")] [--aug-crush-warp 0 (1: crushed windows also take the rotation / elastic / affine / zoom warp)]\n"
                        "       [--aug-xscan 0 (p: the CT from a registered partner scan, sources \"xscan\": [{\"map\": REG.json}])]\n"
                        "       [--aug-tear 0 (p: crush-type windows cut across the sheets, one side shifted up to ~1+ turns, src/scrollaug.h)] [--aug-tear-um 480 (largest shift)]\n"
                        "       [--aug-delam 0 (p: crush-type windows with 1-3 peels (thin voids inside sheets) / burned-out holes, labels keep the winding)] [--aug-delam-hole 0.5 (per site)]\n"
                        "       [--aug-curv 0 (p: crush-type windows re-bent about a moved axis: tighter inner core / flatter outer wraps, labels pulled)]\n"
                        "       [--aug-inclusions 0 (p: bright mineral grains, bubbles in papyrus and debris in the gaps pasted into the CT, labels unchanged)]\n"
                        "       [--aug-sheet-density 0 (p: stored-phase windows re-lit per wrap from the phase + a slow carbonisation field, CT only)]\n"
                        "         scanner ops (source grid, z = scan axis): seam air lowres blur sharpen bias ring cupping slice noise cnoise tone quant dropslice cutout chunk\n"
                        "       [--sheet-band-scale 1]   widen audited soft-band cap and close-gap exclusions together\n"
                        "       [--aux-input 1]   a fifth input channel from the sources' \"aux\" volumes (e.g. the papyrus void fraction)\n"
                        "       [--erode 0|1] [--soft SIGMA] [--soft-unit vox|um]   native binary-core erosion before softening (--levels 1,0,0,0); sigma in level-0 voxels or um\n"
                        "       [--gn-stats stored|legacy]   fresh training uses stored activations; resume preserves the saved contract\n"
                        "       [--schedule-start STEP]   restart the LR schedule at this saved step, preserving optimizer state\n"
                        "       [--half-res none|pool|pack|pool4|pack4]   the network on 2^3 (4^3) blocks of the window: pool = block means in, logits\n"
                        "                                     upsampled; pack = means + the CT's sub-voxel gradients / contrast in, 8 sub-voxel logits out\n"
                        "                                     (pack4: of the 2x-pooled window, logits upsampled 2x after); task surface\n"
                        "       [--task surface_winding --geometry geometry.json] [--sheet-init 1] [--sheet-variant 0|1|2] [--task band_affinity --grow-head 1 --aff-lambda 1] [--init-from CKPT (shape-matching layers)]\n"
                        "       [--task papyrus [--pap-cut 50,128] [--pap-rel 0.6,1.6 --pap-rel-p 0.5] [--pap-sigma 1] [--pap-tau LO,HI] [--pap-band 0] [--pap-clean 0] [--pap-cond 1|2|0]]\n"
                        "                                     papyrus vs void labels from the clean CT at a random cutoff per patch (src/papyrus.h); --pap-cond 1|2:\n"
                        "                                     the net is conditioned on the cutoff (1 stem bias, 2 the CT input's zero; predict --papyrus-cut T)\n"
                        "       [--warm-start 1]   start a new cover from a legacy checkpoint's weights/state\n"
                        "  B is the per-GPU batch; gradients are averaged across GPUs every step (effective batch B x ngpus).\n"
                        "  --split z --gpus 0,1: every window is split along z across the two GPUs instead (batch B; P a multiple of 2^nlev).\n"
                        "  --Pz N: slab windows N x P x P (N <= P, a multiple of 2^(nlev-1)): pyramid targets at levels >= 1 with a stored phase, --zfix 1\n"
                        "  env UFSM_PROF=1 prints per-op GPU time every log interval (categories 'loss' and 'optimizer').\n");
        return 2;
    }
    const char *src = argv[2], *out = opt(argc, argv, "--out", "runs/run");
    int P = opt_atoi("--P", opt(argc, argv, "--P", "512")), B = opt_atoi("--B", opt(argc, argv, "--B", "1")), steps = opt_atoi("--steps", opt(argc, argv, "--steps", "20000"));   /* 512^3 batch 1 per 16 GB GPU is the standard window (user, 2026-10-01) */
    float lr0 = (float)opt_atof("--lr", opt(argc, argv, "--lr", "1e-3")), wd = (float)opt_atof("--wd", opt(argc, argv, "--wd", "0.01")), dice_w = (float)opt_atof("--dice", opt(argc, argv, "--dice", "0.5"));
    float ema = (float)opt_atof("--ema", opt(argc, argv, "--ema", "0.999")), clip = (float)opt_atof("--clip", opt(argc, argv, "--clip", "5"));
    /* --ema-per update|window (fix0332 11-18): --ema is the decay per optimizer update (default: old runs replay unchanged) or per training
       window (ema^windows-per-update each update, ema_update_decay: the horizon 1/(1-ema) windows whatever --accum / --accum auto does) */
    const char *ema_per_s = opt(argc, argv, "--ema-per", "update");
    if (strcmp(ema_per_s, "update") && strcmp(ema_per_s, "window")) { fprintf(stderr, "--ema-per update|window\n"); return 2; }
    const int ema_per_win = !strcmp(ema_per_s, "window");
    int warmup = opt_atoi("--warmup", opt(argc, argv, "--warmup", "500")), warmup_upd = opt_atoi("--warmup-updates", opt(argc, argv, "--warmup-updates", "0")), workers = opt_atoi("--workers", opt(argc, argv, "--workers", "12"));
    const int workers_asked = opt(argc, argv, "--workers", nullptr) != nullptr;
    double seconds = opt_atof("--seconds", opt(argc, argv, "--seconds", "0"));
    double schedule_seconds=atof(opt(argc,argv,"--schedule-seconds","0"));
    double schedule_elapsed=atof(opt(argc,argv,"--schedule-elapsed","0"));
    if (!isfinite(schedule_seconds) || schedule_seconds<0 || !isfinite(schedule_elapsed) || schedule_elapsed<0 ||
        (schedule_seconds && (seconds || schedule_elapsed>=schedule_seconds)) || (!schedule_seconds && schedule_elapsed)) {
        fprintf(stderr,"invalid wall-time schedule horizon/elapsed or conflicting --seconds\n"); return 2;
    }
    double time_horizon=schedule_seconds?schedule_seconds:seconds;
    double limit_seconds = opt_atof("--limit-seconds", opt(argc, argv, "--limit-seconds", "0"));
    if (!isfinite(limit_seconds) || limit_seconds < 0) { fprintf(stderr, "invalid limit-seconds\n"); return 2; }
    int stop_at = opt_atoi("--stop-at", opt(argc, argv, "--stop-at", "0"));
    if (stop_at < 0) { fprintf(stderr, "stop-at must be nonnegative\n"); return 2; }
    double warmup_seconds = opt_atof("--warmup-seconds", opt(argc, argv, "--warmup-seconds", "-1"));
    if (!isfinite(seconds) || seconds < 0 || !isfinite(warmup_seconds) || warmup_seconds < -1) { fprintf(stderr, "invalid time budget\n"); return 2; }
    if (warmup_seconds < 0) warmup_seconds = time_horizon * 0.05;
    if (time_horizon && warmup_seconds >= time_horizon) { fprintf(stderr, "warmup-seconds must be less than time horizon\n"); return 2; }
    int nval = opt_atoi("--val-batches", opt(argc, argv, "--val-batches", "8")), log_every = opt_atoi("--log-every", opt(argc, argv, "--log-every", "20"));
    /* --opt-stats N (default: every log line): every N steps, the next optimizer step's update / weight Frobenius ratios per group (GPU 0;
       "  opt step S: upd/w L0 .. deep .. attn .. head .. adamw .."; 0 = off). One extra read of the weights on those steps. */
    const int opt_stats = opt_atoi("--opt-stats", opt(argc, argv, "--opt-stats", "-1")) < 0 ? log_every : opt_atoi("--opt-stats", opt(argc, argv, "--opt-stats", "-1")); int ost_pending = 0, ost_armed = 0;
    int val_every = opt_atoi("--val-every", opt(argc, argv, "--val-every", "500")), ckpt_every = opt_atoi("--ckpt-every", opt(argc, argv, "--ckpt-every", "1000"));
    if (log_every < 1) { fprintf(stderr, "train: --log-every %d: must be >= 1\n", log_every); return 2; }   /* (step % log_every) */
    if (P < 1 || B < 1) { fprintf(stderr, "train: --P %d --B %d: both must be >= 1\n", P, B); return 2; }   /* (row / P, workers / B) */
    /* the checkpoint ring and snapshots (src/ckring.c, ops audit #10): reflinks of each last.ckpt, the newest --ckpt-ring kept */
    ck_cfg ckc = {opt_atoi("--ckpt-ring", opt(argc, argv, "--ckpt-ring", "4")), opt_atoi("--ckpt-ring-copy", opt(argc, argv, "--ckpt-ring-copy", "0")), opt_atoi("--snap-every", opt(argc, argv, "--snap-every", "0")),
                        opt_atoi("--snap-keep-every", opt(argc, argv, "--snap-keep-every", "5000")), opt_atoi("--snap-keep-last", opt(argc, argv, "--snap-keep-last", "5"))};
    /* --val-live 1: validate the live weights (e.g. resume a last.ckpt for one lr-0 step), 0 the EMA; unset / auto: the EMA unless it lags
       the live weights by |ema - p| / |p| > EMA_REL_MAX (predict --ema auto's rule: score the weights the unroll will run) */
    const char *val_live_s = opt(argc, argv, "--val-live", "auto");
    const char *val_ema_arg = !strcmp(val_live_s, "auto") ? nullptr : atoi(val_live_s) ? "0" : "1";
    int val_live = 0, val_ema_said = 0;
    /* --val-gn-live 0|1 (--gn-ema nets): validate on the running GroupNorm statistics (0) or each window's own (1). Default: the function the net
       trains with at that step, i.e. its own statistics while --gn-ema-warm has not been reached (DEFAULTED line, once): before 11-18 the
       default 0 validated try9 (warm 1e9) on statistics it never trained on, the mismatch that cost its 1667 unroll 0.07-0.11 GT ids */
    const char *val_gn_arg = opt(argc, argv, "--val-gn-live", nullptr); if (val_gn_arg) (void)opt_atoi("--val-gn-live", val_gn_arg);
    int val_gn_said = 0;
    g_valP = opt_atoi("--val-P", opt(argc, argv, "--val-P", "0"));   /* (checked once the window and the task are known) */
    const int l0_recal = opt_atoi("--l0-recal", opt(argc, argv, "--l0-recal", "4"));   /* --l0-norm ema: windows recalibrating the EMA weights' level-0 statistics before each validation */
    uint64_t seed = (uint64_t)opt_atoll("--seed", opt(argc, argv, "--seed", "0")); g_seed = seed;
    const char *resume = opt(argc, argv, "--resume", nullptr);
    /* run defaults (2026-10-29): a NEW run (no --resume) defaults to --gpu-aug 2 and 3 sampler workers (with the labels' warp on the GPU
       the sampler keeps a P512 trainer fed with 2-3 workers; CPU augmentation needed ~10 at ~3.2 GB host each) and records that in
       <out>/run-defaults.txt; a resumed run keeps the old defaults (--gpu-aug 0, 12 workers: its augmentation stream unchanged) unless
       its run directory holds that record. Explicit --gpu-aug / --workers always win. */
    int newdef = !resume;
    if (resume) { char rp[1400]; snprintf(rp, sizeof rp, "%s/run-defaults.txt", out); FILE *rf = fopen(rp, "r"); if (rf) { char ln[128] = {0}; if (fgets(ln, sizeof ln, rf) && strstr(ln, "gpu_aug_default 2")) newdef = 1; fclose(rf); } }
    const char *geometry=opt(argc,argv,"--geometry",nullptr),*task=opt(argc,argv,"--task",geometry?"surface_winding":"surface");
    int sheet_init=atoi(opt(argc,argv,"--sheet-init","0")); char old_geometry[65],old_reference[65];
    int saved_variant=2,saved_sheet_start=0;
    int sheet_ck=resume?sheet_checkpoint(resume,old_geometry,old_reference):0;
    g_aff = !strcmp(task,"band_affinity");
    g_unwrap2 = !strcmp(task,"unwrap2");   /* the spiral fit's heads: phase, normal / density, winding mod 4 (no recto, ink) */
    g_unwrap = !strcmp(task,"unwrap") || g_unwrap2;
    g_restore = !strcmp(task, "restore");
    if (g_restore) {
        if (restore_args(argc, argv)) return 2;
        g_cout = g_rpairs && g_rpw.unc > 0 ? 2 : 1; g_rP = P;   /* (--sr-unc: channel 1 the log scale) */ g_rseed = (uint64_t)opt_atoll("--seed", opt(argc, argv, "--seed", "0")) * 0x2545F4914F6CDD1Dull + 0x7E57;
        const char *bad = B != 1 ? "--B 1" : geometry ? "no geometry" : !strcmp(opt(argc, argv, "--split", "0"), "z") ? "no --split" : strcmp(opt(argc, argv, "--half-res", "none"), "none") ? "no --half-res" :
                          opt_atoi("--overfit", opt(argc, argv, "--overfit", "0")) ? "no --overfit" : *opt(argc, argv, "--cover", "") ? "no --cover" : opt_atoi("--verso", opt(argc, argv, "--verso", "0")) || opt_atoi("--side", opt(argc, argv, "--side", "0")) || opt_atoi("--cond", opt(argc, argv, "--cond", "0")) ||
                          opt_atoi("--pap-head", opt(argc, argv, "--pap-head", "0")) || opt_atoi("--heads", opt(argc, argv, "--heads", "0")) > 1 || *opt(argc, argv, "--deep-sup", "") || opt_atoi("--aux-input", opt(argc, argv, "--aux-input", "0")) ? "no verso / side / cond / pap-head / heads / deep-sup / aux" :
                          !strcmp(opt(argc, argv, "--mem", "auto"), "wide") ? "no --mem wide" : nullptr;
        if (bad) { fprintf(stderr, "--task restore: %s\n", bad); return 2; }
    }
    if (g_unwrap) {   /* recto, ink (task unwrap), then phase (2) and normal / density (7) below */
        if (B != 1 || geometry || atoi(opt(argc,argv,"--overfit","0")) || strcmp(opt(argc,argv,"--mem","auto"),"wide")==0) { fprintf(stderr,"unwrap: B=1, no geometry / overfit / wide\n"); return 2; }
        g_cout = g_unwrap2 ? 0 : 2;
        if (g_unwrap2) {
            g_w4_lambda = (float)atof(opt(argc,argv,"--wind4-lambda","1"));
            g_ink2 = atoi(opt(argc,argv,"--ink-head","0")); g_ink_smooth = (float)atof(opt(argc,argv,"--ink-smooth","0"));
            g_mil_lambda = (float)atof(opt(argc,argv,"--ink-mil","0")); g_mil = g_mil_lambda > 0;
            g_mil_R = (float)atof(opt(argc,argv,"--ink-mil-r","10")); g_mil_r_um = (float)atof(opt(argc,argv,"--ink-mil-r-um","0"));   /* (0: R in window voxels as before; > 0: the reach in um, the K samples spanning it at every rung) */ g_mil_step = (float)atof(opt(argc,argv,"--ink-mil-step","1")); g_mil_tau = (float)atof(opt(argc,argv,"--ink-mil-tau","0"));
            g_isf_lambda = (float)atof(opt(argc,argv,"--ink-surf","0")); g_isf = g_isf_lambda > 0; g_isf_P = atoi(opt(argc,argv,"--isf-P","256")); g_isf_step = atoi(opt(argc,argv,"--isf-step","4"));
            g_isf_k = atoi(opt(argc,argv,"--isf-k","4")); g_isf_lr = (float)atof(opt(argc,argv,"--isf-lr","1e-3")); g_isf_wd = (float)atof(opt(argc,argv,"--isf-wd","0")); g_isf_aug = atoi(opt(argc,argv,"--isf-aug","1"));
            g_isf_depth = atoi(opt(argc,argv,"--isf-depth","4")); g_isf_pvox = (float)atof(opt(argc,argv,"--isf-pvox","0"));   /* (--isf-pvox V: the patch px = V window voxels, the label step per window from its rays; 0: every --isf-step-th label px) */
            g_isf_init = opt(argc,argv,"--isf-init",nullptr);   /* (S3: --isf-depth 5, the head's pools; --isf-init H.isf: the head from H when not resuming, another depth by matching convs) */
            g_mil_mode = atoi(opt(argc,argv,"--ink-mil-mode","1")); g_mil_stride = atoi(opt(argc,argv,"--ink-mil-stride","2")); g_mil_max = atoi(opt(argc,argv,"--ink-mil-max","65536")); if (ink_mil_set_max) ink_mil_set_max(g_mil_max);
            if (!(g_mil_lambda >= 0) || (g_mil && (!ink_mil_fwd_slab || !(g_mil_R > 0) || !(g_mil_step > 0) || !(g_mil_tau >= 0) || ink_mil_samples(g_mil_R, g_mil_step) > 256 || g_mil_mode < 0 || g_mil_mode > 1 || g_mil_stride < 1 || g_mil_max < 1))) {
                fprintf(stderr, "--ink-mil L >= 0 (needs nn_inkmil in the binary), --ink-mil-r R > 0, --ink-mil-step > 0 (2R / step + 1 <= 256 samples), --ink-mil-tau >= 0, --ink-mil-mode 0|1, --ink-mil-stride >= 1, --ink-mil-max >= 1\n"); return 2; }   /* --ink-head 1: the ink logit as output channel 11 (the universal model) */
            if (g_isf && (!g_mil || g_isf_depth < 1 || g_isf_depth > 6 || g_isf_P % (1 << g_isf_depth) || g_isf_P < 16 || g_isf_P % 16 || g_isf_step < 1 || g_isf_step % g_mil_stride || g_isf_k < 0 || g_isf_k > 16 || !(g_isf_lr >= 0))) {
                fprintf(stderr, "--ink-surf L needs --ink-mil (its rays are the patch), --isf-P a multiple of 16, --isf-step a multiple of --ink-mil-stride, --isf-k 0..16, --isf-lr >= 0\n"); return 2; }
            g_fibh_lambda = (float)atof(opt(argc,argv,"--fib-head","0")); g_fibh = g_fibh_lambda > 0; g_fd_r = atoi(opt(argc,argv,"--fib-dir-r","4"));   /* --fib-head L: the H / V fibre masks + direction (9 channels) */
            if (!(g_fibh_lambda >= 0) || g_fd_r < 2 || g_fd_r > 8 || (g_fibh && !strcmp(opt(argc,argv,"--split","0"),"z") && !strstr(opt(argc,argv,"--lat","0"),"4"))) { fprintf(stderr, "--fib-head L >= 0 (--split only with --lat 4), --fib-dir-r 2..8\n"); return 2; }
            g_rv = atoi(opt(argc,argv,"--rv","0"));
            g_rv_vw = (float)atof(opt(argc,argv,"--rv-verso-w","1"));
            if (!(g_rv_vw > 0 && g_rv_vw <= 16)) { fprintf(stderr,"--rv-verso-w: 0 .. 16\n"); return 2; }
            g_rv_lambda = (float)atof(opt(argc,argv,"--rv-lambda","1"));
            if (g_rv < 0 || g_rv > 2 || !(g_rv_lambda >= 0) || (g_rv != 2 && opt(argc,argv,"--rv-lambda",nullptr)) || (g_rv && (atoi(opt(argc,argv,"--rv-iso","60")) < 1 || atoi(opt(argc,argv,"--rv-iso","60")) > 255)) ||
                (g_rv == 1 && (atof(opt(argc,argv,"--phase-trunc","0")) > 0 || atof(opt(argc,argv,"--pgrad-lambda","0")) > 0))) {
                fprintf(stderr,"--rv 1 (recto / verso in the phase slots: no --phase-trunc / --pgrad-lambda) | 2 (own channels beside the phase, --rv-lambda >= 0); --rv-iso 1..255\n"); return 2;
            }
            if (!(g_w4_lambda >= 0) || g_ink2 < 0 || g_ink2 > 1 || (!g_ink2 && (opt(argc,argv,"--ink-lambda",nullptr) || opt(argc,argv,"--ink-dice",nullptr) || opt(argc,argv,"--ink-mil",nullptr))) || atoi(opt(argc,argv,"--cond","0")) ||
                atoi(opt(argc,argv,"--pap-head","0")) || (g_ink2 && !strcmp(opt(argc,argv,"--split","0"),"z") && atoi(opt(argc,argv,"--lat","0")) != 4)) {
                fprintf(stderr,"--task unwrap2: --ink-head 0|1 (--ink-lambda / --ink-dice / --ink-mil only with --ink-head 1; no --split with the ink head but under --lat 4), no --cond or --pap-head; --wind4-lambda >= 0\n"); return 2;
            }
        }
        g_ink_lambda = (float)atof(opt(argc,argv,"--ink-lambda","1")); g_ink_dice = (float)atof(opt(argc,argv,"--ink-dice","0"));
        {   const char *il = opt(argc, argv, "--ink-loss", "bce");
            g_inkpu = !strcmp(il, "brier-nnpu");
            if (!g_inkpu && strcmp(il, "bce")) { fprintf(stderr, "--ink-loss bce | brier-nnpu\n"); return 2; }
            g_pucfg = (nn_inkpu_cfg){.alpha = (float)atof(opt(argc,argv,"--ink-pu-alpha","7")), .rho = (float)atof(opt(argc,argv,"--ink-pu-rho","0.96")),
                .ylo = (float)atof(opt(argc,argv,"--ink-pu-ylo","0.25")), .yhi = (float)atof(opt(argc,argv,"--ink-pu-yhi","0.82")),
                .w_blank = (float)atof(opt(argc,argv,"--ink-pu-wblank","0.1666667")), .min_pos = (float)atof(opt(argc,argv,"--ink-pu-min-pos","30")),
                .min_u = (float)atof(opt(argc,argv,"--ink-pu-min-u","50")), .cap_u = 0.55f, .cap_tot = 0.65f};   /* (ScribblePU's defaults; caps fixed as theirs) */
            g_inkpu_bce = (float)atof(opt(argc,argv,"--ink-pu-bce","0"));
            if (g_inkpu && (!g_unwrap2 || !g_ink2 || strcmp(opt(argc,argv,"--split","0"),"0") || !(g_pucfg.alpha > 0) || !(g_pucfg.rho > 0) || !(g_pucfg.ylo >= 0 && g_pucfg.ylo < g_pucfg.yhi && g_pucfg.yhi <= 1)
                            || !(g_pucfg.w_blank >= 0 && g_pucfg.w_blank < 1) || !(g_inkpu_bce >= 0))) {
                fprintf(stderr, "--ink-loss brier-nnpu: with --task unwrap2 --ink-head 1, no --split; --ink-pu-alpha > 0, --ink-pu-rho > 0, 0 <= --ink-pu-ylo < --ink-pu-yhi <= 1, 0 <= --ink-pu-wblank < 1, --ink-pu-bce >= 0\n"); return 2; }
            if (!g_inkpu && (opt(argc,argv,"--ink-pu-alpha",nullptr) || opt(argc,argv,"--ink-pu-bce",nullptr))) { fprintf(stderr, "--ink-pu-*: only with --ink-loss brier-nnpu\n"); return 2; }
            if (g_inkpu) fprintf(stderr, "ink loss: brier-nnpu (alpha %g rho %g, y_lo %g y_hi %g, w_blank %g; P = labels >= 127, U = the other known voxels, blank = the --ink-air lattice) + %g x BCE\n",
                                 g_pucfg.alpha, g_pucfg.rho, g_pucfg.ylo, g_pucfg.yhi, g_pucfg.w_blank, g_inkpu_bce);
        }
        g_inkneg_R = atoi(opt(argc,argv,"--ink-neg-guard","0")); g_inkneg_thr = (float)atof(opt(argc,argv,"--ink-neg-gate","0")); g_inkneg_from = atoi(opt(argc,argv,"--ink-neg-from","0"));
        if (g_inkneg_R < 0 || g_inkneg_R > 8 || !(g_inkneg_thr >= 0 && g_inkneg_thr < 1) || g_inkneg_from < 0 || ((g_inkneg_R || g_inkneg_thr > 0) && (!g_unwrap2 || !g_ink2))) {
            fprintf(stderr, "--ink-neg-guard R (0..8 voxels), --ink-neg-gate T (0: off, else 0 < T < 1), --ink-neg-from STEP >= 0: with --task unwrap2 --ink-head 1\n"); return 2; }
        if (g_inkneg_R || g_inkneg_thr > 0) fprintf(stderr, "ink negatives: unknown within %d voxels of a labelled positive (guard), where the ink head's p > %g (gate; 0 off), training passes from step %d\n", g_inkneg_R, g_inkneg_thr, g_inkneg_from);
        g_ink_air = atoi(opt(argc,argv,"--ink-air","0"));   /* (DESIGN 2026-11-13: the face-band ink labels never reach air, so the head's level there was free) */
        if (g_ink_air < 0 || (g_ink_air && (!g_unwrap2 || !g_ink2 || !g_rv))) { fprintf(stderr,"--ink-air S: S >= 1 voxels, with --task unwrap2 --ink-head 1 and --rv (the papyrus plane)\n"); return 2; }
        if (g_ink_air) fprintf(stderr, "ink air: unlabelled air voxels (papyrus plane known, < 127) on the %d^3-voxel lattice are ink-0 targets\n", g_ink_air);
        g_norm_lambda = (float)atof(opt(argc,argv,"--normal-lambda","1")); g_dens_lambda = (float)atof(opt(argc,argv,"--density-lambda",opt(argc,argv,"--normal-lambda","1")));
        if (!(g_norm_lambda >= 0) || !(g_dens_lambda >= 0)) { fprintf(stderr,"--normal-lambda / --density-lambda >= 0\n"); return 2; }
        g_norm_s = atoi(opt(argc,argv,"--normal-step","4"));
        if (g_norm_s < 1 || g_norm_s > 16) { fprintf(stderr,"--normal-step 1..16\n"); return 2; }
        /* --fib-normal-lambda L: L x mean t^T N t at fibre voxels (nn_fibn). The sources' "sheet" / "ink" prob254 target is the fibre tube raster
           (scripts/fibers/mklabels.sh), carried on the ink plane through every symmetry / warp; the tangent is read off the warped tube on the device */
        g_fibn_lambda = (float)atof(opt(argc,argv,"--fib-normal-lambda","0")); g_fibn = g_fibn_lambda > 0;
        g_fibn_r = atoi(opt(argc,argv,"--fib-normal-r","2")); g_fibn_thr = atoi(opt(argc,argv,"--fib-normal-thr","128"));
        g_fibn_unsup = atoi(opt(argc,argv,"--fib-normal-unsup","0"));   /* 1: the fibre term only where the normal BCE has no target (its mask 0) */
        if (g_fibn_unsup < 0 || g_fibn_unsup > 1) { fprintf(stderr,"--fib-normal-unsup 0|1\n"); return 2; }
        if (!(g_fibn_lambda >= 0) || g_fibn_r < 1 || g_fibn_r > 4 || g_fibn_thr < 1 || g_fibn_thr > 254 || (g_fibn && !g_unwrap2 && g_ink_lambda != 0.f)) {
            fprintf(stderr,"--fib-normal-lambda >= 0 (--fib-normal-r 1..4, --fib-normal-thr 1..254); task unwrap needs --ink-lambda 0 (its ink channel is the fibre plane there)\n"); return 2;
        }
        {   const char *sg = opt(argc,argv,"--single","none");
            g_single = !strcmp(sg, "ink") ? 1 : !strcmp(sg, "fib") ? 2 : 0; g_scout = g_single == 2 ? 9 : 1;
            const int other = g_rv || g_fibn || atof(opt(argc,argv,"--pgrad-lambda","0")) > 0 || atof(opt(argc,argv,"--phase-trunc","0")) > 0
                || atoi(opt(argc,argv,"--grad-cos","0")) || atoi(opt(argc,argv,"--uw","0")) || strcmp(opt(argc,argv,"--lat","0"), "0") || atoi(opt(argc,argv,"--fstem","0")) || *opt(argc,argv,"--ssl-heads","");   /* (--single ink takes --ssl since 2026-11-23: the voxel side head is its own) */
            if (!g_single && strcmp(sg, "none")) { fprintf(stderr, "--single: ink or fib\n"); return 2; }
            if (g_single == 1 && (!g_unwrap2 || g_ink2 != 1 || g_fibh || other)) {
                fprintf(stderr, "--single ink: task unwrap2 --ink-head 1, no --rv / --fib-head / --fib-normal-lambda / --pgrad-lambda / --phase-trunc / --grad-cos / --uw / --lat / --fstem / --ssl-heads\n"); return 2; }
            if (g_single == 2 && (!g_unwrap2 || !g_fibh || g_ink2 || other || *opt(argc,argv,"--ssl","") || atof(opt(argc,argv,"--contact-weight","0")) > 1)) {   /* (--contact-weight reads the phase plane) */
                fprintf(stderr, "--single fib: task unwrap2 --fib-head L, no --ink-head / --rv / --fib-normal-lambda / --contact-weight / --pgrad-lambda / --phase-trunc / --grad-cos / --uw / --lat / --fstem / --ssl\n"); return 2; }
            if (g_single == 1) fprintf(stderr, "--single ink: a single-target net, the head the ink row only (the phase / normal / winding heads, losses and label planes off)\n");
            if (g_single == 2) fprintf(stderr, "--single fib: a single-target net, the head the fibre head's 9 rows only (H / V masks, the axis dyad, its family; the phase / normal / winding heads, losses and label planes off)\n");
        }
        aux_setup();   /* the aux planes of --rv / --ink-head / --fib-normal-lambda (one plane each, any combination) */
        g_uw = atoi(opt(argc,argv,"--uw","0")); g_uw_lr = (float)atof(opt(argc,argv,"--uw-lr","1e-3")); g_gc = atoi(opt(argc,argv,"--grad-cos","0"));
        if (g_uw < 0 || g_uw > 1 || !(g_uw_lr > 0) || g_gc < 0 || ((g_uw || g_gc) && !g_unwrap2)) { fprintf(stderr,"--uw 0|1 (--uw-lr > 0), --grad-cos N >= 0: task unwrap2\n"); return 2; }
        if (g_uw && resume) {   /* the s_h of the resumed run */
            char *h = checkpoint_header_line(resume); const char *q = h ? strstr(h, "\"uw\":{\"t\":") : nullptr;
            if (q) { g_uw_t = atoi(q + 10); const char *a = strstr(q, "\"s\":["); if (a) { a += 5; for (int k = 0; k < SH_N && a; k++) { g_uw_s[k] = atof(a); a = strchr(a, ','); if (a) a++; } } }
            free(h);
        }
        uw_apply();
        if (g_uw) fprintf(stderr, "uncertainty weights (--uw 1): learned log variances of phase / normal / winding / rv / ink, lr %g%s\n", g_uw_lr, g_uw_t ? " (resumed)" : "");
        g_dens_scale = (float)atof(opt(argc,argv,"--density-scale","32"));   /* density target min(1, scale rho): 32 at 2.4 um, 8 at 9.6 um (the same physical code) */
        if (!(g_dens_scale > 0)) { fprintf(stderr,"--density-scale > 0\n"); return 2; }
        /* --density-code 1: density target x / (1 + x), x = scale rho (never saturates; 0: min(1, x), which clips every spacing under
           scale x voxel size, 77 um at the default codes); --packed-weight W (> 1): the phase and normal / density losses weigh a voxel
           1 at a sheet spacing of --packed-um (120) or more, rising to W at half of it (the nets under-count packed sheets) */
        g_dens_code = atoi(opt(argc,argv,"--density-code","0")); g_packed_w = (float)atof(opt(argc,argv,"--packed-weight","0")); g_packed_um = (float)atof(opt(argc,argv,"--packed-um","120")); g_contact_w = (float)atof(opt(argc,argv,"--contact-weight","0")); g_contact_um = (float)atof(opt(argc,argv,"--contact-um","70"));
        if (g_contact_w < 0 || g_contact_w > 255 || !(g_contact_um > 0)) { fprintf(stderr, "--contact-weight 0..255, --contact-um > 0\n"); return 2; }
        if (g_contact_w > 1) fprintf(stderr, "--contact-weight %g: rv and fibre H / V losses x %g where labelled sheets are <= %g um apart (linear to 1 at %g um; head slabs only)\n", g_contact_w, g_contact_w, g_contact_um, 1.5 * g_contact_um);
        g_dens_um = (float)atof(opt(argc,argv,"--density-um","0"));
        if (g_dens_um < 0) { fprintf(stderr,"--density-um >= 0\n"); return 2; }
        if (sscanf(opt(argc,argv,"--sheet-mask","0,0"), "%f,%f", &g_sheet_lo, &g_sheet_hi) < 1) g_sheet_hi = g_sheet_lo = 0;
        if (g_sheet_hi > 0 && !(g_sheet_hi > g_sheet_lo && g_sheet_lo >= 0)) { fprintf(stderr,"--sheet-mask LO,HI (voxels, 0 <= LO < HI)\n"); return 2; }
        if (g_sheet_hi > 0) fprintf(stderr, "sheet mask: the phase weight of labelled sheet voxels ramps 0 at a local spacing of %g voxels to 1 at %g (--sheet-mask)\n", g_sheet_lo, g_sheet_hi);
        if (g_dens_um > 0) fprintf(stderr, "density: physical code x = %g rho (%g um / window um) (--density-um)\n", g_dens_scale, g_dens_um);
        g_ptrunc_tau = (float)atof(opt(argc,argv,"--phase-trunc","0")); g_ptrunc_kappa = (float)atof(opt(argc,argv,"--phase-trunc-conf","0.5")); g_ptrunc_from = atoi(opt(argc,argv,"--phase-trunc-from","5000"));
        if (!(g_ptrunc_tau >= 0 && g_ptrunc_tau < 0.5f) || !(g_ptrunc_kappa >= 0 && g_ptrunc_kappa <= 1)) { fprintf(stderr,"--phase-trunc 0..0.5 turns, --phase-trunc-conf 0..1\n"); return 2; }
        if (g_ptrunc_tau > 0) fprintf(stderr, "robust phase loss: confident (|phasor| >= %g) predictions more than %g turn off their label drop out of the phase mask from step %d\n", g_ptrunc_kappa, g_ptrunc_tau, g_ptrunc_from);
        if (g_dens_code < 0 || g_dens_code > 1 || g_packed_w < 0 || g_packed_w > 255 || !(g_packed_um > 0)) { fprintf(stderr,"--density-code 0|1, --packed-weight 0..255, --packed-um > 0\n"); return 2; }
        {   /* --density-packed 0: the density plane's loss without the packed weight (mask 0 / 1; the normal planes keep it). The weight pulled
               voxels the net cannot classify (gaps beside packed sheets) toward the dense target: integrated density over-counted gaps */
            const int dp = atoi(opt(argc,argv,"--density-packed","1"));
            if (dp < 0 || dp > 1) { fprintf(stderr,"--density-packed 0|1\n"); return 2; }
            if (!dp) { nn_set_loss_unit_ch7(6); fprintf(stderr, "density loss: packed weight off (mask 0 / 1; normal planes keep --packed-weight %g)\n", g_packed_w); }
        }
        {   /* --density-nll L, --density-nll-beta B, --density-nll-mean 0|1, --density-min-gap-um G (see g_dvn) */
            g_dv_lambda = (float)atof(opt(argc,argv,"--density-nll","0")); g_dvn = g_dv_lambda > 0; g_dv_beta = (float)atof(opt(argc,argv,"--density-nll-beta","0.5"));
            g_dv_mean = atoi(opt(argc,argv,"--density-nll-mean","0")); g_dgap_um = (float)atof(opt(argc,argv,"--density-min-gap-um","0"));
            if (!(g_dv_lambda >= 0) || !(g_dv_beta >= 0 && g_dv_beta <= 1) || g_dv_mean < 0 || g_dv_mean > 1 || !(g_dgap_um >= 0) || (!g_dvn && (opt(argc,argv,"--density-nll-beta",nullptr) || opt(argc,argv,"--density-nll-mean",nullptr)))) {
                fprintf(stderr, "--density-nll L >= 0 (--density-nll-beta 0..1 and --density-nll-mean 0|1 only with it), --density-min-gap-um >= 0\n"); return 2; }
            if ((g_dvn || g_dgap_um > 0) && (!g_unwrap2 || !strcmp(opt(argc,argv,"--split","0"),"z") || opt(argc,argv,"--single",nullptr) || atof(opt(argc,argv,"--count-lambda","0")) > 0)) {
                fprintf(stderr, "--density-nll / --density-min-gap-um: task unwrap2, no --split / --single / --count-lambda (the head-slab loss path)\n"); return 2; }
            if (g_dgap_um > 0) fprintf(stderr, "density: no density supervision across labelled gaps under %g um (--density-min-gap-um; density code %d: x / (1 + x) keeps them apart, min(1, x) only below x = 1)\n", g_dgap_um, g_dens_code);
            if (g_dvn) fprintf(stderr, "density: learned log-variance (--density-nll %g, beta %g, mean %s)\n", g_dv_lambda, g_dv_beta, g_dv_mean ? "attenuated by e^-(1-beta)s" : "BCE unchanged");
        }
        /* --pgrad-lambda L (> 0): the phase wavenumber loss (nn_pgrad_slab): the predicted phase's rotation over --pgrad-dist D voxels (2)
           along the true sheet normal against the label's, angular, weighted by the phase mask (packed sheets x --packed-weight);
           punishes a phase that skips sheets, which the per-voxel BCE lets blur. Head-slab path only (task unwrap2, B 1) */
        g_pg_lambda = (float)atof(opt(argc,argv,"--pgrad-lambda","0")); g_pg_angle = atoi(opt(argc,argv,"--pgrad-angle","0")) > 0; g_pg_mask = atoi(opt(argc,argv,"--pgrad-mask","0")) > 0;   /* --pgrad-mask 1: reliable label pairs only (nn_loss.cu pg_dists) */   /* --pgrad-angle 1: the angular gradient only (pgrad otherwise raises every phasor magnitude where the rotation is right: 10-25 pg1 / s1p median confidence 0.2 -> 0.55, gross errors at conf > 0.6 2-7% -> 21-41%) */
        { const char *pd = opt(argc,argv,"--pgrad-dist","2"); g_pg_nd = 0; int bad = 0;   /* several distances: each voxel pairs with a partner at each */
          while (*pd && g_pg_nd < 4) { char *e; g_pg_dist[g_pg_nd] = strtof(pd, &e); if (e == pd) { bad = 1; break; } bad |= !(g_pg_dist[g_pg_nd] >= 1 && g_pg_dist[g_pg_nd] <= 16); g_pg_nd++; pd = *e == ',' ? e + 1 : e; if (*e && *e != ',') { bad = 1; break; } }
          if (*pd || !g_pg_nd) bad = 1;
          if (!(g_pg_lambda >= 0) || bad) { fprintf(stderr,"--pgrad-lambda >= 0, --pgrad-dist D[,D...] (1..16, up to 4)\n"); return 2; } }
        /* --topo-lambda L (> 0): the wrap-count (topology) loss (nn_topo_slab): from every --topo-stride K-th voxel per axis (4) a ray along
           the label's phase normal, up to --topo-len N unit steps each way (16), the predicted phase's total turns against the label's,
           huber (1 turn), weighted by the phase mask: an extra sheet (or a phase dithering across 0) and a missed one each cost about a
           turn, where the per-voxel BCE pays only the few voxels of the slip. Head-slab path only; off (0): no kernel runs */
        g_topo_lambda = (float)atof(opt(argc,argv,"--topo-lambda","0")); g_topo_len = atoi(opt(argc,argv,"--topo-len","16")); g_topo_k = atoi(opt(argc,argv,"--topo-stride","4"));
        if (!(g_topo_lambda >= 0) || g_topo_len < 2 || g_topo_len > 64 || g_topo_k < 1 || g_topo_k > 32) { fprintf(stderr,"--topo-lambda >= 0, --topo-len 2..64, --topo-stride 1..32\n"); return 2; }
        /* --count-lambda L (> 0): the count loss: per step --count-segments K segments of --count-length voxels along the true sheet
           normal, |log| of the predicted density integral over the true turns (nn_count_loss); needs --density-code 1 */
        {   /* --count-strata E1,..,En (um, ascending, n <= 8): count segments drawn evenly from the n + 1 GT spacing bins (default off) */
            const char *cs = opt(argc,argv,"--count-strata",""); g_cnt_ns = 0;
            for (const char *q = cs; *q && g_cnt_ns < 8; ) { char *e; float v = strtof(q, &e); if (e == q) break; g_cnt_edges[g_cnt_ns++] = v; q = *e == ',' ? e + 1 : e; }
            for (int i = 1; i < g_cnt_ns; i++) if (g_cnt_edges[i] <= g_cnt_edges[i - 1]) { fprintf(stderr,"--count-strata: ascending um edges\n"); return 2; }
        }
        g_count_lambda = (float)atof(opt(argc,argv,"--count-lambda","0")); g_count_K = atoi(opt(argc,argv,"--count-segments","1024")); g_count_L = atoi(opt(argc,argv,"--count-length","64"));
        if (g_count_lambda < 0 || (g_count_lambda > 0 && (g_dens_code != 1 || g_count_K < 1 || g_count_K > 65536 || g_count_L < 4 || g_count_L > 1024 || !strcmp(opt(argc,argv,"--split","0"),"z")))) {
            fprintf(stderr,"--count-lambda: needs --density-code 1, --count-segments 1..65536, --count-length 4..1024, no --split\n"); return 2;
        }
    }
    if (g_aff) {   /* affinities at offsets 1 and 8 along z, y, x (8 = the split halo at four levels) */
        g_aff_off = (aff_offsets_t){6, {0, 1, 2, 0, 1, 2}, {1, 1, 1, 8, 8, 8}};
        g_cout = 1 + g_aff_off.K; g_aff_lambda = (float)atof(opt(argc,argv,"--aff-lambda","1"));
        if (B != 1 || geometry || atoi(opt(argc,argv,"--overfit","0")) || strcmp(opt(argc,argv,"--mem","auto"),"wide")==0) { fprintf(stderr,"band_affinity: B=1, no geometry / overfit / wide\n"); return 2; }
    }
    g_verso = atoi(opt(argc,argv,"--verso","0")); g_verso_start = atoi(opt(argc,argv,"--verso-start","0"));
    { const char *vt = opt(argc,argv,"--verso-teacher","frozen"); if (strcmp(vt,"frozen") && strcmp(vt,"self")) { fprintf(stderr,"--verso-teacher frozen|self\n"); return 2; } g_verso_self = !strcmp(vt,"self"); }
    g_verso_hard = (float)atof(opt(argc,argv,"--verso-hard","0")); g_verso_zero = !strcmp(opt(argc,argv,"--verso-init","copy"),"zero");
    g_verso_ridge = atoi(opt(argc,argv,"--verso-ridge","0")); g_verso_anchor = atoi(opt(argc,argv,"--verso-anchor","0"));
    g_verso_swap = (float)atof(opt(argc,argv,"--verso-swap","0")); g_verso_lambda = (float)atof(opt(argc,argv,"--verso-lambda","1")); g_head_only = atoi(opt(argc,argv,"--train-head-only","0"));
    if (g_verso) fprintf(stderr, "verso: channel 1, teacher %s, targets %s (hard %g, ridge %d), head %s, from step %d\n", g_verso_self ? "live" : "frozen",
                         g_verso_ridge ? "ridge" : g_verso_hard > 0 ? "hard" : "soft", g_verso_hard, g_verso_ridge, g_verso_zero ? "fresh" : "copy of recto", g_verso_start);
    if (g_verso) {
        if (B != 1 || geometry || strcmp(task,"surface_winding")==0 || g_unwrap) { fprintf(stderr,"--verso: B=1, not with the winding or unwrap tasks\n"); return 2; }
        if (g_aff) g_cout = 2 + g_aff_off.K;   /* recto, verso, affinities */
    }
    g_side = atoi(opt(argc,argv,"--side","0")); g_side_lambda = (float)atof(opt(argc,argv,"--side-lambda","1"));
    if (g_unwrap) { if (g_side && g_side != 2) { fprintf(stderr,"unwrap: the phase head is --side 2\n"); return 2; } g_side = 2; }
    if (g_side) {
        if (!g_aff && !g_unwrap) { fprintf(stderr,"--side needs --task band_affinity (side labels come from the band sources)\n"); return 2; }
        if (g_side != 1 && g_side != 2) { fprintf(stderr,"--side 1 (recto / verso side) or 2 (winding phase)\n"); return 2; }
        g_side_nc = g_side == 2 ? 2 : 1; g_side_ch = g_cout; g_cout += g_side_nc;   /* the last output channel(s) */
        fprintf(stderr, "%s: channel%s %d%s, lambda %g, air <= %s\n", g_side == 2 ? "phase" : "side", g_side == 2 ? "s" : "", g_side_ch,
                g_side == 2 ? " (cos), +1 (sin)" : "", g_side_lambda, opt(argc,argv,"--side-air","0"));
    }
    if (g_unwrap) {
        g_norm_ch = g_cout; g_cout += 7;
        if (g_unwrap2) { g_w4_ch = g_cout; g_cout += 2; }
        if (g_ink2) { g_ink2_ch = g_cout; g_cout += 1; fprintf(stderr, "unwrap2 --ink-head: channel %d ink (soft BCE over the sources' \"ink\" prob254 targets, 255 unknown; lambda %g x the source's ink_weight)\n", g_ink2_ch, g_ink_lambda); }
        if (g_rv == 2) { g_rv_ch = g_cout; g_cout += 2; fprintf(stderr, "unwrap2 --rv 2: channels %d-%d recto / verso side papyrus (lambda %g; the phase stays in 0-1)\n", g_rv_ch, g_rv_ch + 1, g_rv_lambda); }
        if (g_fibh) { g_fib_ch = g_cout; g_cout += 9; fprintf(stderr, "unwrap2 --fib-head: channels %d-%d the fibre H / V masks (the sources' \"fibre_h\" / \"fibre_v\" prob254), %d-%d the fibre axis t t^T, %d its family (V), from the tubes' second moments over %d^3 voxels; lambda %g x the source's \"fibre\" head weight\n", g_fib_ch, g_fib_ch + 1, g_fib_ch + 2, g_fib_ch + 7, g_fib_ch + 8, 2 * g_fd_r + 1, g_fibh_lambda); }
        if (g_dvn) { g_dv_ch = g_cout; g_cout += 1; fprintf(stderr, "unwrap2 --density-nll: channel %d the density's log-variance s (beta-NLL x %g%s)\n", g_dv_ch, g_dv_lambda, g_fibh ? "; the fibre head's first pad slot, so a --fib-head checkpoint keeps its 32 outputs" : ""); }
        if (g_fibh && g_cout > 16 && g_cout % 16) { g_pad_ch = g_cout; g_cout = (g_cout + 15) / 16 * 16; fprintf(stderr, "unwrap2: outputs %d-%d pad the head to %d (no loss)\n", g_pad_ch, g_cout - 1, g_cout); }
        g_lat_padup = ufsm_env_on("UFSM_LAT_PAD_UP");
        if (g_single) { g_ink2_ch = 0; g_fib_ch = 0; }   /* (--single: the head slabs hold the target's channels alone, from their channel 0; the frame's other channels have no planes) */
        if (g_naux > 1) fprintf(stderr, "head registry: %d aux label planes:%s%s%s%s\n", g_naux, g_rv ? " papyrus (rv)" : "", g_ink2 ? " ink" : "", g_fibn ? " fibre tubes (the sources' \"fibre\" target)" : "", g_fibh ? " fibre H, fibre V" : "");
        if (g_unwrap2) fprintf(stderr, "unwrap2: channels %d-%d phase, %d-%d normal n n^T, %d density (lambda %g, step %d), %d-%d winding mod 4 (gauge-free, lambda %g)\n",
                               g_side_ch, g_side_ch + 1, g_norm_ch, g_norm_ch + 5, g_norm_ch + 6, g_dens_lambda, g_norm_s, g_w4_ch, g_w4_ch + 1, g_w4_lambda);
        else fprintf(stderr, "unwrap: channels 0 recto, 1 ink (lambda %g, dice %g), %d-%d phase, %d-%d normal n n^T, %d density (lambda %g, step %d)\n",
                     g_ink_lambda, g_ink_dice, g_side_ch, g_side_ch + 1, g_norm_ch, g_norm_ch + 5, g_norm_ch + 6, g_dens_lambda, g_norm_s);
    }
    g_cond = opt_atoi("--cond", opt(argc, argv, "--cond", "0")); g_cond_lambda = (float)opt_atof("--cond-lambda", opt(argc, argv, "--cond-lambda", "1"));
    const char *closs = opt(argc, argv, "--cond-loss", "all");   /* all: the winding heads supervised everywhere known; outside: only where the condition does not reach */
    if (strcmp(closs, "all") && strcmp(closs, "outside")) { fprintf(stderr, "--cond-loss all|outside\n"); return 2; }
    g_cond_outside = !strcmp(closs, "outside");
    if (g_cond) {
        if (!g_unwrap || B != 1) { fprintf(stderr, "--cond: task unwrap, B 1\n"); return 2; }
        g_cond_ch = g_cout; g_cout += 4;
        fprintf(stderr, "cond: inputs 4-6 the winding mod 14 condition (cos, sin, mask), outputs %d-%d cos / sin of 2 pi q / 14 and 2 pi q / 2 (lambda %g)\n",
                g_cond_ch, g_cond_ch + 3, g_cond_lambda);
    }
    g_pap_head = opt_atoi("--pap-head", opt(argc, argv, "--pap-head", "0"));
    if (g_pap_head) {   /* the gap-label settings validated on block B (DESIGN.md "Papyrus gap labels") */
        if (!g_unwrap || !strcmp(opt(argc, argv, "--split", "0"), "z")) { fprintf(stderr, "--pap-head: task unwrap, whole windows (no --split)\n"); return 2; }
        papyrus_cfg *c = &g_paph; memset(c, 0, sizeof *c);
        int bad = sscanf(opt(argc, argv, "--pap-cut", "55,128"), "%f,%f", &c->t_lo, &c->t_hi) != 2;
        c->sigma = (float)opt_atof("--pap-sigma", opt(argc, argv, "--pap-sigma", "1")); c->band = (float)opt_atof("--pap-band", opt(argc, argv, "--pap-band", "5"));
        c->local = opt_atoi("--pap-local", opt(argc, argv, "--pap-local", "8")); c->local_sigma = (float)opt_atof("--pap-local-sigma", opt(argc, argv, "--pap-local-sigma", "1.5"));
        c->local_depth = (float)opt_atof("--pap-local-depth", opt(argc, argv, "--pap-local-depth", "30")); c->local_margin = (float)opt_atof("--pap-local-margin", opt(argc, argv, "--pap-local-margin", "0.1"));
        g_pap_lambda = (float)opt_atof("--pap-lambda", opt(argc, argv, "--pap-lambda", "1"));
        bad |= !(c->t_lo >= 0 && c->t_lo <= c->t_hi && c->t_hi <= 255) || !(c->sigma >= 0 && c->sigma <= PAPYRUS_RMAX / 3.f) || !(c->band >= 0) || c->local < 1 ||
               !(c->local_sigma >= 0 && c->local_sigma <= PAPYRUS_RMAX / 3.f) || !(c->local_depth > 0) || !(c->local_margin >= 0 && c->local_margin < 0.5f);
        if (bad) { fprintf(stderr, "--pap-head 1 [--pap-cut 55,128] [--pap-sigma 1] [--pap-band 5] [--pap-local 8] [--pap-local-sigma 1.5] [--pap-local-depth 30] [--pap-local-margin 0.1] [--pap-lambda 1]\n"); return 2; }
        g_pap_ch = g_cout; g_cout += 1;
        fprintf(stderr, "papyrus head: channel %d, gap labels of the clean CT (void <= %g or in the lower half of a gap >= %g deep, radius %d; band %g, margin %g), lambda %g\n",
                g_pap_ch, (double)c->t_lo, (double)c->local_depth, c->local, (double)c->band, (double)c->local_margin, (double)g_pap_lambda);
    }
    g_papyrus = !strcmp(task, "papyrus");
    if (g_papyrus && (geometry || g_verso || g_side || g_unwrap)) { fprintf(stderr, "--task papyrus: no geometry, verso, side or unwrap\n"); return 2; }
    if (g_papyrus && papyrus_args(argc, argv, B)) return 2;
    if (sheet_ck<0 || (strcmp(task,"surface") && strcmp(task,"surface_winding") && !g_aff && !g_unwrap && !g_papyrus && !g_restore) || (!strcmp(task,"surface_winding") != (geometry!=nullptr)) ||
        (sheet_ck && (!geometry || sheet_init)) || (geometry && resume && !sheet_ck && !sheet_init) || (sheet_init && (!geometry || !resume))) {
        fprintf(stderr,"task mismatch: surface_winding needs --geometry; legacy warm-start needs --sheet-init 1; winding resumes preserve their geometry\n"); return 2;
    }
    if (geometry) {
        g_sheet=sheet_load(geometry); if (!g_sheet) return 2;
        if (sheet_ck && (strcmp(old_geometry,g_sheet->manifest_sha) || strcmp(old_reference,g_sheet->reference_sha))) { fprintf(stderr,"winding geometry/reference changed at resume\n"); return 2; }
        if (B!=1 || strcmp(opt(argc,argv,"--mem","auto"),"wide")==0 || atoi(opt(argc,argv,"--overfit","0")) || getenv("UFSM_SYNC_UPLOAD")) { fprintf(stderr,"winding task requires B=1, no wide/overfit/sync-upload\n"); return 2; }
        if (sheet_ck && sheet_checkpoint_options(resume,&saved_variant,&saved_sheet_start)) return 2;
        const char *variant=opt(argc,argv,"--sheet-variant",nullptr);
        g_sheet_variant=variant?atoi(variant):saved_variant;
        if (g_sheet_variant<0 || g_sheet_variant>2 || (sheet_ck && g_sheet_variant!=saved_variant)) {
            fprintf(stderr,"winding resume must preserve its loss variant\n"); return 2;
        }
        unet_set_input_mx(0); unet_set_input_prec(0); unet_set_grad_mx8(0);
    }
    checkpoint_runtime resumed_runtime; int has_runtime = resume ? checkpoint_runtime_read(resume, &resumed_runtime) : 0;
    if (has_runtime < 0) { fprintf(stderr, "cannot read checkpoint settings: %s\n", resume); return 1; }
    const char *gn_stats = opt(argc, argv, "--gn-stats", resume && (!has_runtime || !resumed_runtime.gn_stored) ? "legacy" : "stored");
    if (strcmp(gn_stats, "stored") && strcmp(gn_stats, "legacy")) { fprintf(stderr, "--gn-stats must be stored or legacy\n"); return 2; }
    nn_set_gn_stored(!strcmp(gn_stats, "stored"));
    int f16 = opt_atoi("--f16", opt(argc, argv, "--f16", "1"));       /* 16-bit storage/operands as fp16 (8x finer than bf16, same speed); 0 = bf16 */
    nn_set_prec(opt_atoi("--prec", opt(argc, argv, "--prec", "1")));   /* 1 bf16, 2 fp8, 3 fp4 fwd + fp8 wgrad (2/3 force bf16 storage) */
    if (has_runtime && resumed_runtime.input_prec) unet_set_input_prec(resumed_runtime.input_prec);
    if (*opt(argc, argv, "--input-prec", "") && unet_set_input_prec(opt_atoi("--input-prec", opt(argc, argv, "--input-prec", "0")))) { fprintf(stderr, "--input-prec must be 0, 4 or 8\n"); return 2; }
    if (g_sheet) { unet_set_input_mx(0); unet_set_input_prec(0); }
    if (g_restore && !*opt(argc, argv, "--input-prec", "")) unet_set_input_prec(8);   /* restore: MX-fp8 stem input (the split input is exact there) */
    if (f16) { nn_set_f16(1); nn_set_grad_scale((float)opt_atof("--gscale", opt(argc, argv, "--gscale", "1024"))); }
    /* --gscale-grow N (2026-11-14 trainfix): the fp16 gradient scale doubles after N steps without a non-finite gradient, up to --gscale-max
       (a non-finite one halves it, as before; the checkpoint keeps it). At P 768 the head slabs' per-voxel logit gradients (1 / the window's
       mask sum x 1024) sat in fp16's subnormal range: the supervised voxels' small residuals got a zero gradient (DESIGN 2026-11-14). 0 (default): fixed;
       the head planes' own power-of-two scale (hgscale-20261114) is the default fix, this is the generic AMP-style option */
    const int gs_grow = opt_atoi("--gscale-grow", opt(argc, argv, "--gscale-grow", "0")); const float gs_max = (float)opt_atof("--gscale-max", opt(argc, argv, "--gscale-max", "65536"));
    if (gs_grow < 0 || !(gs_max >= 1.f)) { fprintf(stderr, "--gscale-grow N >= 0, --gscale-max >= 1\n"); return 2; }
    const char *optname = opt(argc, argv, "--opt", "adamw");   /* adamw | muon (3^3 conv weights: nesterov momentum + Newton-Schulz orthogonalisation; rest AdamW) */
    float muon_lr = (float)opt_atof("--muon-lr", opt(argc, argv, "--muon-lr", "0.02")), muon_beta = (float)opt_atof("--muon-beta", opt(argc, argv, "--muon-beta", "0.95"));
    int use_muon = !strcmp(optname, "muon"), use_anvil = !strcmp(optname, "anvil");
    /* --resume across optimizers (mini ckpt audit #4): the checkpoint's optimizer state belongs to its optimizer (Muon's signed momentum
       in AdamW's v gives sqrt of a negative -> NaN on the first step; Adam's v as Muon's momentum). Refused unless --opt-reset 1, which
       starts this run's optimizer state at zero after the load */
    const int opt_reset = opt_atoi("--opt-reset", opt(argc, argv, "--opt-reset", "0"));
    /* Muon variants: --muon-c 1 (Muon-C, per-frequency polarisation of the conv kernels), --hyperball 1 (fixed weight and update
       norms; eta = --hb-lr-mult x the Muon lr, default 1/sqrt(2): Muon's first relative step; replaces the decay) */
    const int muon_c = opt_atoi("--muon-c", opt(argc, argv, "--muon-c", "0")), hyperball = opt_atoi("--hyperball", opt(argc, argv, "--hyperball", "0"));
    const float hb_mult = (float)opt_atof("--hb-lr-mult", opt(argc, argv, "--hb-lr-mult", "0.70710678"));
    if ((muon_c || hyperball) && !use_muon) { fprintf(stderr, "--muon-c / --hyperball need --opt muon\n"); return 2; }
    if (muon_c < 0 || muon_c > 1 || hyperball < 0 || hyperball > 1 || !(hb_mult > 0.f)) { fprintf(stderr, "--muon-c / --hyperball: 0 or 1; --hb-lr-mult > 0\n"); return 2; }
    /* --muon-ns fixed | polar (Newton-Schulz maps: Keller Jordan's fixed quintic, or the Polar Express schedule), --normuon 1 (NorMuon's
       per-row second-moment normalisation after the orthogonalisation, row EMA --normuon-beta2, default 0.95; Muon's update RMS kept) */
    /* --muon-adaptive 1 = --normuon 1 --muon-lars 1 --muon-dog 1 ("fully adaptive Muon", DESIGN.md 2026-11-14). --muon-lars 1: per-layer lr
       multipliers steering each matrix's update / weight ratio to --muon-lars-target (at the peak lr; 0 = their geometric mean: redistribution
       only), EMA --muon-lars-beta, clamped to [1 / C, C] (--muon-lars-clamp). --muon-dog 1: the DoG global Muon step (first step = --muon-lr,
       cap --muon-dog-max x --muon-lr), the schedule's warmup / cooldown multiplier on top. */
    const int muon_adapt = opt_atoi("--muon-adaptive", opt(argc, argv, "--muon-adaptive", "0"));
    const int muon_lars = muon_adapt ? 1 : opt_atoi("--muon-lars", opt(argc, argv, "--muon-lars", "0")), muon_dog = muon_adapt ? 1 : opt_atoi("--muon-dog", opt(argc, argv, "--muon-dog", "0"));
    const float lars_tgt = (float)opt_atof("--muon-lars-target", opt(argc, argv, "--muon-lars-target", "0")), lars_b = (float)opt_atof("--muon-lars-beta", opt(argc, argv, "--muon-lars-beta", "0.99"));
    const float lars_c = (float)opt_atof("--muon-lars-clamp", opt(argc, argv, "--muon-lars-clamp", "2")), dog_max = (float)opt_atof("--muon-dog-max", opt(argc, argv, "--muon-dog-max", "2"));
    /* admuon2 (2026-11-19, src/admctl.h, DESIGN "Fully adaptive Muon, part 2"): --muon-dog-w 1 = DoWG; --muon-dog-kappa online (default) |
       fixed: DoG's random-walk factor estimated from the direction probe (EMA --muon-kappa-beta) or the old (1 + beta) / (1 - beta);
       --muon-autocool 1 (part of --muon-adaptive): the global Muon lr factor x --muon-autocool-decay (floor --muon-autocool-floor) after
       a block of --muon-autocool-m windows of --muon-autocool-n updates is stationary (centred FDR |z| < --muon-autocool-delta, every
       window's progress fraction r < --muon-autocool-c; src/admctl.h). */
    const int dog_w = opt_atoi("--muon-dog-w", opt(argc, argv, "--muon-dog-w", "0")), autocool = muon_adapt ? 1 : opt_atoi("--muon-autocool", opt(argc, argv, "--muon-autocool", "0"));
    const char *dog_kmode = opt(argc, argv, "--muon-dog-kappa", "online"); const int kap_online = !strcmp(dog_kmode, "online");
    const float kap_b = (float)opt_atof("--muon-kappa-beta", opt(argc, argv, "--muon-kappa-beta", "0.98"));
    const int ac_n = opt_atoi("--muon-autocool-n", opt(argc, argv, "--muon-autocool-n", "100")), ac_m = opt_atoi("--muon-autocool-m", opt(argc, argv, "--muon-autocool-m", "3"));
    const float ac_delta = (float)opt_atof("--muon-autocool-delta", opt(argc, argv, "--muon-autocool-delta", "0.2")), ac_c = (float)opt_atof("--muon-autocool-c", opt(argc, argv, "--muon-autocool-c", "0.2"));
    const float ac_decay = (float)opt_atof("--muon-autocool-decay", opt(argc, argv, "--muon-autocool-decay", "0.5")), ac_floor = (float)opt_atof("--muon-autocool-floor", opt(argc, argv, "--muon-autocool-floor", "0.01"));
    if ((dog_w != 0 && dog_w != 1) || (autocool != 0 && autocool != 1) || (!kap_online && strcmp(dog_kmode, "fixed")) || !(kap_b >= 0.f && kap_b < 1.f) || ac_n < 2 || ac_m < 1
        || !(ac_delta > 0.f) || !(ac_c > 0.f) || !(ac_decay > 0.f && ac_decay < 1.f) || !(ac_floor > 0.f && ac_floor <= 1.f) || (dog_w && !muon_dog)) {
        fprintf(stderr, "--muon-dog-w 0 | 1 (with --muon-dog), --muon-dog-kappa online | fixed, --muon-kappa-beta in [0, 1), --muon-autocool 0 | 1, -n >= 2, -m >= 1, -delta, -c > 0, -decay in (0, 1), -floor in (0, 1]\n"); return 2; }
    if (muon_lars < 0 || muon_lars > 1 || muon_dog < 0 || muon_dog > 1 || !(lars_tgt >= 0.f) || !(lars_b >= 0.f && lars_b < 1.f) || !(lars_c >= 1.f) || !(dog_max > 0.f)) {
        fprintf(stderr, "--muon-lars / --muon-dog 0 | 1, --muon-lars-target >= 0, --muon-lars-beta in [0, 1), --muon-lars-clamp >= 1, --muon-dog-max > 0\n"); return 2; }
    const char *muon_ns = opt(argc, argv, "--muon-ns", "fixed"); const int normuon = muon_adapt ? 1 : opt_atoi("--normuon", opt(argc, argv, "--normuon", "0"));
    const float normuon_b2 = (float)opt_atof("--normuon-beta2", opt(argc, argv, "--normuon-beta2", "0.95"));
    const float muon_vr = (float)opt_atof("--muon-vr", opt(argc, argv, "--muon-vr", "0"));   /* MARS variance reduction gamma (0 = off; MARS uses 0.025) */
    /* --muon-kron 1: Kronecker (Co / Ci / 27 taps) Shampoo preconditioning of the 3^3 conv gradients, then Muon */
    const char *muon_scale_s = opt(argc, argv, "--muon-scale", "kj"), *rest_s = opt(argc, argv, "--opt-rest", "adamw");
    const float rest_mult = (float)opt_atof("--sign-lr-mult", opt(argc, argv, "--sign-lr-mult", "1"));
    if ((strcmp(muon_scale_s, "kj") && strcmp(muon_scale_s, "spectral") && strcmp(muon_scale_s, "rms")) || (strcmp(rest_s, "adamw") && strcmp(rest_s, "sign"))) { fprintf(stderr, "--muon-scale kj | spectral | rms, --opt-rest adamw | sign\n"); return 2; }
    const int muon_spec = !strcmp(muon_scale_s, "spectral") ? 1 : !strcmp(muon_scale_s, "rms") ? 2 : 0, rest_sign = !strcmp(rest_s, "sign");
    const float muon_rms = (float)opt_atof("--muon-rms", opt(argc, argv, "--muon-rms", "0.2"));   /* --muon-scale rms: every matrix's update element RMS (x lr) */
    if (!(muon_rms > 0.f)) { fprintf(stderr, "--muon-rms > 0\n"); return 2; }
    /* audit muon (2026-11-14, targeted/muon.md #5-#7), all default off: --muon-wd-mult F (the Muon matrices' decay x F; the scale-invariant convs shrink toward
       |W|_eq^2 = lr Co / (2 wd) under fixed-size steps and the gradient norm grows as 1/|W|), --muon-fro 1 (every direction rescaled to the nominal
       |O|_F = s sqrt(min(Co, K)): the realised step is 3-5x smaller for low-rank gradients), --muon-stem-adamw 1 (the first conv on AdamW) */
    const float muon_wd_mult = (float)opt_atof("--muon-wd-mult", opt(argc, argv, "--muon-wd-mult", "1")); const int muon_fro = opt_atoi("--muon-fro", opt(argc, argv, "--muon-fro", "0")), muon_stem_adamw = opt_atoi("--muon-stem-adamw", opt(argc, argv, "--muon-stem-adamw", "0"));
    if (!(muon_wd_mult >= 0.f) || muon_fro < 0 || muon_fro > 1 || muon_stem_adamw < 0 || muon_stem_adamw > 1) { fprintf(stderr, "--muon-wd-mult >= 0, --muon-fro 0|1, --muon-stem-adamw 0|1\n"); return 2; }
    if (muon_stem_adamw && hyperball) { fprintf(stderr, "--muon-stem-adamw: not with --hyperball (its per-matrix flags follow the 3^3 conv order)\n"); return 2; }
    if ((muon_wd_mult != 1.f || muon_fro || muon_stem_adamw) && !use_muon) { fprintf(stderr, "--muon-wd-mult / --muon-fro / --muon-stem-adamw need --opt muon\n"); return 2; }
    const int muon_qkv = opt_atoi("--muon-qkv-split", opt(argc, argv, "--muon-qkv-split", "0"));   /* per-head Q / K / V orthogonalisation */
    const float qk_tau = (float)opt_atof("--qk-clip", opt(argc, argv, "--qk-clip", "0"));   /* QK-clip: the max attention logit per head held at tau (0: off; the log's "qk" always) */
    const int muon_tc = opt_atoi("--muon-tc", opt(argc, argv, "--muon-tc", "0"));   /* Newton-Schulz on tensor cores: 1 wmma fp16, 2 cuBLASLt TF32 */
    const int muon_cwd = opt_atoi("--muon-cwd", opt(argc, argv, "--muon-cwd", "0"));   /* cautious weight decay on the Muon matrices (DESIGN.md 2026-11-15) */
    if (muon_cwd < 0 || muon_cwd > 1 || (muon_cwd && !use_muon)) { fprintf(stderr, "--muon-cwd 0 | 1, needs --opt muon\n"); return 2; }
    const int muon_caut = opt_atoi("--muon-cautious", opt(argc, argv, "--muon-cautious", "0"));   /* cautious masking of Muon's direction */
    const float mix_a = (float)opt_atof("--muon-ademamix", opt(argc, argv, "--muon-ademamix", "0")), mix_b3 = (float)opt_atof("--ademamix-b3", opt(argc, argv, "--ademamix-b3", "0.999"));
    const int mix_T = opt_atoi("--ademamix-t", opt(argc, argv, "--ademamix-t", "0"));   /* the alpha ramp (optimizer steps; 0 = the run's) */
    const int muon_kron = opt_atoi("--muon-kron", opt(argc, argv, "--muon-kron", "0")), kron_every = opt_atoi("--muon-kron-every", opt(argc, argv, "--muon-kron-every", "10"));
    const float kron_b2 = (float)opt_atof("--muon-kron-b2", opt(argc, argv, "--muon-kron-b2", "0.99")), kron_eps = (float)opt_atof("--muon-kron-eps", opt(argc, argv, "--muon-kron-eps", "1e-3"));
    const int ns_mode = !strcmp(muon_ns, "polar") ? 1 : !strcmp(muon_ns, "fixed") ? 0 : -1;
    if (ns_mode < 0 || normuon < 0 || normuon > 1 || !(normuon_b2 >= 0.f && normuon_b2 < 1.f)) { fprintf(stderr, "--muon-ns fixed | polar, --normuon 0 | 1, --normuon-beta2 in [0, 1)\n"); return 2; }
    /* --attn-muon-lr F [--attn-muon-lr-out F2] (audit 2026-11-14 train #3; default 1 = off): the attention stage's Muon linears at F x the
       Muon lr, the zero-initialised out-projections wo / w2 at F x F2 (their relative step is large while |W| is small; --opt-stats attn) */
    const float attn_mlr = (float)opt_atof("--attn-muon-lr", opt(argc, argv, "--attn-muon-lr", "1")), attn_mlr_out = (float)opt_atof("--attn-muon-lr-out", opt(argc, argv, "--attn-muon-lr-out", "1"));
    if (!(attn_mlr > 0.f) || !(attn_mlr_out > 0.f)) { fprintf(stderr, "--attn-muon-lr / --attn-muon-lr-out: > 0\n"); return 2; }
    if ((attn_mlr != 1.f || attn_mlr_out != 1.f) && (!use_muon || muon_c || hyperball)) { fprintf(stderr, "--attn-muon-lr: needs --opt muon, not with --muon-c / --hyperball\n"); return 2; }
    if ((muon_lars || muon_dog || autocool) && (!use_muon || muon_c || hyperball)) { fprintf(stderr, "--muon-lars / --muon-dog / --muon-adaptive need --opt muon, not with --muon-c / --hyperball\n"); return 2; }
    if ((ns_mode || normuon || muon_vr != 0.f || muon_kron || muon_caut || mix_a != 0.f) && !use_muon) { fprintf(stderr, "--muon-ns polar / --normuon / --muon-vr / --muon-kron / --muon-cautious / --muon-ademamix need --opt muon\n"); return 2; }
    if (muon_kron < 0 || muon_kron > 1 || kron_every < 1 || !(kron_b2 >= 0.f && kron_b2 < 1.f) || !(kron_eps > 0.f)) { fprintf(stderr, "--muon-kron 0 | 1, --muon-kron-every >= 1, --muon-kron-b2 in [0, 1), --muon-kron-eps > 0\n"); return 2; }
    if (!(muon_vr >= 0.f && muon_vr <= 1.f)) { fprintf(stderr, "--muon-vr: 0 .. 1\n"); return 2; }
    static char optlabel[16];   /* the manifest / checkpoint label (16 bytes, truncated): muon[-c][-hb][+pe][+nm][+vr][+kr][+ca] */
    if (muon_c || hyperball || ns_mode || normuon || muon_vr != 0.f || muon_kron || muon_caut || mix_a != 0.f || muon_lars || muon_dog || muon_fro || muon_spec == 2 || muon_cwd) {
        snprintf(optlabel, sizeof optlabel, "muon%s%s%s%s%s%s%s%s%s%s%s%s%s", muon_c ? "-c" : "", hyperball ? "-hb" : "", ns_mode ? "+pe" : "", normuon ? "+nm" : "", muon_vr != 0.f ? "+vr" : "", muon_kron ? "+kr" : "", muon_caut ? "+ca" : "", mix_a != 0.f ? "+mx" : "",
                 muon_lars ? "+la" : "", muon_dog ? "+dg" : "", muon_fro ? "+fo" : "", muon_spec == 2 ? "+rm" : "", muon_cwd ? "+cw" : ""); optname = optlabel; }
    /* (the cross-optimizer --resume check, after the variant label: before (11-15) it compared the checkpoint's "muon+nm" with the plain
       --opt "muon", so a --normuon run refused its own checkpoint: try7 gave up at step 450, rc 2 x 3) */
    /* (admuon2 11-19: the adaptive controllers' tags (+la lars, +dg DoG) change only the per-matrix lr multipliers; Muon's momentum and
       NorMuon's rows carry over, and the controllers' own state starts fresh (adm_ema / adm_dog absent): a warm start may add or drop them) */
    char oa[32], ob[32]; opt_label_core(resumed_runtime.optimizer, oa, sizeof oa); opt_label_core(optname, ob, sizeof ob);
    if (has_runtime > 0 && strcmp(oa, ob) && !opt_reset) {
        fprintf(stderr, "--resume %s: trained with --opt %s, this run --opt %s: the optimizer states do not carry over; --opt-reset 1 starts them at zero\n", resume, resumed_runtime.optimizer, optname);
        return 2;
    }
    /* --trunk-lr-mult F: every parameter outside the attention stage (the conv trunk, heads, norms; Muon and AdamW) at F x the scheduled
       rates, the stage at the full rates (unet_set_trunk_lr; default 1) */
    const float trunk_lr = (float)opt_atof("--trunk-lr-mult", opt(argc, argv, "--trunk-lr-mult", "1"));
    const int trunk_lr_steps = opt_atoi("--trunk-lr-steps", opt(argc, argv, "--trunk-lr-steps", "0"));   /* > 0: the multiplier only until this step (then x1; a resume past it starts at x1) */
    if (!(trunk_lr >= 0.f) || (trunk_lr != 1.f && use_anvil)) { fprintf(stderr, "--trunk-lr-mult: >= 0, not with --opt anvil\n"); return 2; }
    /* --init-lr-mult F: the parameters --init-from copied (and only those; the ranges ride in the checkpoint, so a resume keeps them) at
       F x the scheduled rates, everything fresh (a latent stem, new heads, ...) at the full rates. --init-lr-steps N: F until step N, then
       a linear ramp to 1 over the next N steps (0 = F for the whole run). (wzlo 2026-11-11: --trunk-lr-mult 0.2 also slowed the fresh
       latent stem; the copied trunk then waited for inputs it understood: p05x 0.586 vs 0.624 from a full-rate run.) */
    const float init_lr = (float)opt_atof("--init-lr-mult", opt(argc, argv, "--init-lr-mult", "1"));
    const int init_lr_steps = opt_atoi("--init-lr-steps", opt(argc, argv, "--init-lr-steps", "0"));
    if (!(init_lr >= 0.f) || init_lr_steps < 0) { fprintf(stderr, "--init-lr-mult >= 0, --init-lr-steps >= 0\n"); return 2; }
    if (init_lr != 1.f && (trunk_lr != 1.f || use_anvil || muon_c || hyperball || muon_vr != 0.f || muon_caut || muon_kron || mix_a != 0.f || muon_lars || muon_dog || muon_fro || attn_mlr != 1.f || attn_mlr_out != 1.f)) { fprintf(stderr, "--init-lr-mult: not with --trunk-lr-mult, --opt anvil, --muon-c, --hyperball or --muon-vr\n"); return 2; }
    float anvil_lr = (float)opt_atof("--anvil-lr", opt(argc, argv, "--anvil-lr", "0.023")), anvil_wd = (float)opt_atof("--anvil-wd", opt(argc, argv, "--anvil-wd", "2.25"));
    const char *sched = opt(argc, argv, "--sched", "cos");   /* cos | wsd (warmup, constant, linear cooldown over the last --cooldown fraction; extendable runs) */
    int schedule_start = opt_atoi("--schedule-start", opt(argc, argv, "--schedule-start", "0"));
    if (sheet_ck) {
        if (*opt(argc,argv,"--schedule-start","") && schedule_start!=saved_sheet_start) {
            fprintf(stderr,"winding resume must preserve its ramp/schedule origin\n"); return 2;
        }
        schedule_start=saved_sheet_start;
    }
    if (schedule_start < 0) { fprintf(stderr, "schedule-start must be nonnegative\n"); return 2; }
    float cooldown = (float)opt_atof("--cooldown", opt(argc, argv, "--cooldown", "0.2"));
    const float lr_floor = (float)opt_atof("--lr-floor", opt(argc, argv, "--lr-floor", "0"));   /* the schedule ends at this fraction of the peak lr (modded-nanogpt: 0.3) */
    if (!(lr_floor >= 0.f && lr_floor < 1.f)) { fprintf(stderr, "--lr-floor: 0 <= F < 1\n"); return 2; }
    int qat = opt_atoi("--qat", opt(argc, argv, "--qat", "0"));
    /* Save the requested policy and the compute paths observed after dispatch, alongside storage modes. */
#define WRITE_MANIFEST(path) do { \
    char mf_[8192]; size_t mn_ = (size_t)nn_prec_manifest(mf_, sizeof mf_); \
    int add_ = snprintf(mf_ + mn_, sizeof mf_ - mn_, " act_mx4 %d act_mx8 %d grad_mx8 %d grad_mx4 %d input_prec %d gn_stored %d f16 %d opt %s\n", unet_act_mx4(), unet_act_mx() && !unet_act_mx4(), unet_grad_mx8(), unet_grad_mx4(), unet_input_prec(), nn_get_gn_stored(), nn_get_f16(), optname); \
    mn_ += add_ > 0 && (size_t)add_ < sizeof mf_ - mn_ ? (size_t)add_ : sizeof mf_ - mn_ - 1; \
    nn_exec_manifest(mf_ + mn_, sizeof mf_ - mn_); \
    FILE *mff_ = fopen(path, "w"); if (mff_) { fputs(mf_, mff_); fputc('\n', mff_); fclose(mff_); } \
} while (0)
    if (qat) { nn_set_prec(qat); nn_set_prec_wgrad(1); }
    if (opt_atoi("--sr", opt(argc, argv, "--sr", "0"))) nn_set_sr(1);                                   /* stochastic rounding of fp8 gradient operands */
    int wq = opt_atoi("--wq", opt(argc, argv, "--wq", "0"));            /* 8 or 4: true fp8 / fp4 weights (stochastic rounding after each update) */
    if (wq && init_lr != 1.f) { fprintf(stderr, "--init-lr-mult: not with --wq\n"); return 2; }
    int sparse_at = opt_atoi("--sparse24", opt(argc, argv, "--sparse24", "0"));   /* step from which the 3^3 conv weights are 2:4 sparse (0 = dense) */
    g_sp24_mode = opt_atoi("--sparse24-mode", opt(argc, argv, "--sparse24-mode", "2"));   /* 1 element-wise 2:4 (dense kernels), 2 pair-wise 4:8 (sparse fp4 forward), 3 transposable (+ backward-data) */
    {   /* --sparse24-levels 0,1,2: the levels whose convs are masked (modes 2 / 3; default all) */
        const char *lv = opt(argc, argv, "--sparse24-levels", "");
        g_sp24_lv = 0;
        for (const char *q = lv; *q;) { char *e; const long l = strtol(q, &e, 10); if (e == q) break; if (l >= 0 && l < 31) g_sp24_lv |= 1 << l; q = *e == ',' ? e + 1 : e; }
    }
    if (g_sp24_mode < 1 || g_sp24_mode > 3) { fprintf(stderr, "--sparse24-mode: 1, 2 or 3\n"); return 2; }
    g_sp24_ramp = opt_atoi("--sparse24-ramp", opt(argc, argv, "--sparse24-ramp", "0"));
    g_sp24_hard = opt_atoi("--sparse24-hard", opt(argc, argv, "--sparse24-hard", "-1"));
    float srste = (float)opt_atof("--srste", opt(argc, argv, "--srste", "2e-4"));
    nn_set_pos_weight((float)opt_atof("--pos-weight", opt(argc, argv, "--pos-weight", "1")));   /* BCE weight of surface voxels */
    int overfit = opt_atoi("--overfit", opt(argc, argv, "--overfit", "0"));   /* diagnostic: train on the first batch forever */
    if (overfit < 0 || overfit > 256) { fprintf(stderr, "--overfit: 0..256 batches (the fixed set is 256 slots)\n"); return 2; }   /* (audit mini/alloc #1: past 256 wrote out of bounds) */
    g_bench_same = ufsm_env_on("UFSM_BENCH_SAME");   /* benchmark: every step on the first batch (step time without the loader or the upload) */
    int noaug = opt_atoi("--noaug", opt(argc, argv, "--noaug", "0"));       /* diagnostic: no augmentation */
    /* --fp4 1: packed fp4 activations, fp4 stride-1 compute, fp8 weight gradients and stochastic rounding.
       --fp4 2: fp4 stride-1 weight gradients as well. Small inputs and stride-2 operations have FP8 / FP32
       fallbacks; a requested 16-bit policy does not promote MX storage. The executed manifest records these.
       Explicit --policy changes the requested precisions; --fp4 0 uses 16-bit storage. */
    int expl = *opt(argc, argv, "--prec", "") || *opt(argc, argv, "--wq", "");
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], opt_n("--fp32"))) expl = 1;
    const int fp8 = opt_atoi("--fp8", opt(argc, argv, "--fp8", "0"));   /* --fp8 1: MX-fp8 activations and fp8 compute everywhere but the fp16 stem (the fp4 A/B) */
    const int fp4 = fp8 ? 0 : opt_atoi("--fp4", opt(argc, argv, "--fp4", expl ? "0" : "2"));   /* --fp4 2 since 2026-10-01 night: passed the stair (last.ckpt 0.299 / 0.284 vs --fp4 1 0.307 / 0.284) and the 40k confirmation (r11c), 1-4% faster */
    { int nl = 1; for (const char *q = opt(argc, argv, "--widths", "16,32,64,80"); *q; q++) nl += *q == ','; nn_set_nlev(nl < UNET_MAXLEV ? nl : UNET_MAXLEV); }   /* layer names of the policy */
    if (fp4) {
        unet_set_act_mx4(1); setenv("UFSM_ACT_MX4", "1", 0); nn_set_sr(1);
        /* a latent net's learned cell channels (--lat-basis: 32 MX inputs, no 16-bit stem): its first conv is an fp4 conv like the rest
           (MX-fp8 inputs, --input-prec 8, go through the fp8 forward kernel into fp4 rows; the weight gradient is the fp4 kernel's) */
        const int latb = *opt(argc, argv, "--lat-basis", "") != 0;
        if (nn_set_prec_policy(fp4 >= 2 ? latb ? "all=fp4:fp4:fp4" : "all=fp4:fp4:fp4,enc0.c1=fp16" : latb ? "all=fp4:fp4:fp8" : "all=fp4:fp4:fp8,enc0.c1=fp16")) return 2;
        if (fp4 >= 2) setenv("UFSM_F4_WGRAD", "1", 0);
    }
    if (ufsm_env_on("UFSM_TEST_SR_OFF")) nn_set_sr(0);   /* tests: round to nearest (the --split z A/B against one GPU: the same arithmetic up to sum orders) */
    if (fp8) { unet_set_act_mx8(1); nn_set_sr(1); if (nn_set_prec_policy("all=fp8:fp8:fp8,enc0.c1=fp16")) return 2; }
    if (*opt(argc, argv, "--policy", "") && nn_set_prec_policy(opt(argc, argv, "--policy", ""))) return 2;
    { char mf[4096]; nn_prec_manifest(mf, sizeof mf); fprintf(stderr, "%s\n", mf); char mp[1400]; snprintf(mp, sizeof mp, "mkdir -p '%s'", out); if (system(mp)) { fprintf(stderr, "train: cannot create %s\n", out); return 2; }   /* (was ignored, and a missing run-defaults.txt changes the resumed defaults silently; audit mini/errpaths 8) */
      if (!resume) { char rp[1400]; snprintf(rp, sizeof rp, "%s/run-defaults.txt", out); FILE *rf = fopen(rp, "w"); int rok = rf && fprintf(rf, "gpu_aug_default 2 workers_default 3\n") >= 0; if (rf) rok &= fclose(rf) == 0;
        if (!rok) { fprintf(stderr, "train: cannot write %s\n", rp); return 2; } } snprintf(mp, sizeof mp, "%s/precision.txt", out); WRITE_MANIFEST(mp); }   /* per-layer: "enc0=1,enc1=2,..." */
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], opt_n("--fp32"))) nn_set_tf32(0);
    int devs[8], ng = 0;
    { char *t = strdup(opt(argc, argv, "--gpus", opt(argc, argv, "--gpu", "0"))); for (char *q = strtok(t, ","); q && ng < 8; q = strtok(nullptr, ",")) devs[ng++] = atoi(q); free(t); }
    {   /* --gpus with a device twice and no --split (which has its own one-device path): logical devices 0..ng-1 on the listed cards
           (src/ufsm_dev.cuh), so data-parallel ranks keep separate per-device state; the 1-GPU pod runs the 2-GPU tests so (ops #8) */
        int dup = 0; for (int a = 0; a < ng; a++) for (int b = a + 1; b < ng; b++) dup |= devs[a] == devs[b];
        if (dup && strcmp(opt(argc, argv, "--split", "none"), "none") && strcmp(opt(argc, argv, "--split", "none"), "0")) dup = 0;
        if (dup) { nn_set_devmap(ng, devs); fprintf(stderr, "--gpus %s: %d logical devices on", opt(argc, argv, "--gpus", ""), ng);
                   for (int k = 0; k < ng; k++) { fprintf(stderr, " %d", devs[k]); devs[k] = k; } fprintf(stderr, " (data parallel on shared cards)\n"); }
    }
    for (int k = 0; k < ng; k++) g_w4devs[k] = devs[k]; g_w4n = ng;
    {   /* every device flag names a visible device (2026-11-20, FR1: --ct-gpu-decode 1 under CUDA_VISIBLE_DEVICES=0 decoded on the CPU and
           the ink on the full card 0 fell to the CPU: 19 % GPU busy, 23 Mvox/s instead of ~75, and nothing said so but one gpudec line). A
           flag given explicitly with an index this process cannot see stops here; under UFSM_SAMPLER_ONLY (no GPU on purpose) it is a
           DEFAULTED line and the CPU path */
        const int nd = nn_device_count(), so = ufsm_env_on("UFSM_SAMPLER_ONLY");
        static const char *const fl[] = {"--ct-gpu-decode", "--ink-gpu", "--fibre-gpu", "--onfly-gpu"};
        for (size_t i = 0; i < sizeof fl / sizeof *fl; i++) {
            const char *v = opt(argc, argv, fl[i], ""); if (!*v) continue;
            for (const char *q = v; q && *q; q = strchr(q, ',') ? strchr(q, ',') + 1 : nullptr) {   /* (--onfly-gpu A,B: both) */
                const int d = atoi(q); if (d < 0 || d < nd) continue;
                if (so) { UFSM_DEFAULTED("%s %d = the CPU (no such CUDA device: %d visible, UFSM_SAMPLER_ONLY)", fl[i], d, nd); continue; }
                fprintf(stderr, "train: %s %d: no such CUDA device (%d visible; CUDA_VISIBLE_DEVICES=%s): the work would fall back to the CPU. "
                        "Device indices count within CUDA_VISIBLE_DEVICES; pass a visible one (or -1 for the CPU on purpose)\n", fl[i], d, nd,
                        getenv("CUDA_VISIBLE_DEVICES") ? getenv("CUDA_VISIBLE_DEVICES") : "(unset)");
                return 2;
            }
        }
        for (int k = 0; k < ng && !so; k++) if (devs[k] < 0 || devs[k] >= nd) { fprintf(stderr, "train: --gpus: no CUDA device %d (%d visible)\n", devs[k], nd); return 2; }
    }
    nn_init(devs[0]);   /* env precision knobs are read here; the storage modes decide the batch formats */
    g_xfmt = nn_get_tf32() && nn_get_act_bf16() && !ufsm_env_on("UFSM_ACT_MX8") ? (nn_get_f16() ? 1 : 2) : 0;
    g_g16 = nn_get_tf32() && nn_get_act_bf16() && nn_get_grad_bf16();
    if (ufsm_env_on("UFSM_X32")) g_xfmt = g_g16 = 0;   /* diagnostic: fp32 batches and logit gradient, converted on the device (the old path) */
    nn_set_loss_grad_h16(g_g16);
    if (g_restore && g_xfmt != 1) { fprintf(stderr, "--task restore: needs 16-bit (fp16) batches: tensor cores, --f16 1, 16-bit activation storage\n"); return 2; }
    if (g_restore) g_tc = g_rpairs ? 2 : 1;   /* the clean CT (real pairs: the target and the input crop) */
    g_heads = opt_atoi("--heads", opt(argc, argv, "--heads", "0"));   /* recto heads, one per teacher: sources name theirs ("head": k); channel 0 is head 0, then sheet, then heads 1.. */
    if (g_heads == 1) g_heads = 0;
    if (g_heads) {
        if (g_heads < 0 || g_heads > TCMAX - 1 || g_aff || g_unwrap || g_verso || g_side || g_cond || g_pap_head || geometry || g_cout != NCH) {
            fprintf(stderr, "--heads 2..%d: task surface (no affinities, unwrap, verso, side, winding, papyrus head)\n", TCMAX - 1); return 2;
        }
        g_cout = g_tc = g_heads + 1;
        fprintf(stderr, "heads: %d recto heads (output channels 0, 2..%d; the sheet channel 1); each sample trains its source's head\n", g_heads, g_heads);
    }
    g_fibdir = (float)opt_atof("--fib-dir", opt(argc, argv, "--fib-dir", "0")); g_fd_r = opt_atoi("--fib-dir-r", opt(argc, argv, "--fib-dir-r", "4"));
    if (g_fibdir > 0) {   /* the H / V fibre mask task (recto = H, sheet = V, prob254) + the tube direction: n n^T of the label tube's axis (6) and its family (V 1, H 0) */
        if (g_cout != NCH || g_aff || g_unwrap || g_verso || g_side || g_cond || g_pap_head || g_heads || geometry || g_restore || B != 1 || g_fd_r < 2 || g_fd_r > 8) {
            fprintf(stderr, "--fib-dir: the plain two-channel mask task, B 1, no affinities / unwrap / verso / side / cond / papyrus head / heads; --fib-dir-r 2..8\n"); return 2; }
        g_norm_ch = g_cout; g_cout += 7;
        fprintf(stderr, "fib-dir: channels %d-%d the fibre axis t t^T, %d its family (V); from the label tubes' second moments over %d^3 voxels, lambda %g\n",
                g_norm_ch, g_norm_ch + 5, g_norm_ch + 6, 2 * g_fd_r + 1, g_fibdir);
    }
    unet_cfg cfg = {4, {16, 32, 64, 80}, 4, g_single ? g_scout : g_cout, 8, 0, 0};   /* (--single: the network's head rows of the target; the trainer's frame stays g_cout) */
    cfg.down_norm = opt_atoi("--down-norm", opt(argc, argv, "--down-norm", "0"));
    {   /* --init-from: the donor's down-sampling GroupNorm. Without it the copied trunk runs un-normalised (copy_gn skips the dn layers):
           wind96 (down_norm 1) warm-started into a down_norm 0 net gave bias-only, spatially constant logits (CAL 11-01). Default: the
           donor's value; an explicit different --down-norm is refused */
        const char *ifp = opt(argc, argv, "--init-from", nullptr); unet_cfg dc; int ds;
        if (ifp && !opt(argc, argv, "--resume", nullptr) && !unet_peek(ifp, &dc, &ds) && dc.down_norm != cfg.down_norm) {
            if (*opt(argc, argv, "--down-norm", "")) { fprintf(stderr, "--init-from %s has down_norm %d, --down-norm %d: the trunk would run without its normalisation\n", ifp, dc.down_norm, cfg.down_norm); return 2; }
            fprintf(stderr, "init-from: down_norm %d from the donor %s\n", dc.down_norm, ifp); cfg.down_norm = dc.down_norm;
        }
    }
    { const char *ln = opt(argc, argv, "--l0-norm", "gn");   /* level-0 normalisation (unet_cfg.l0_norm): gn, none (affine + SiLU), ema (running statistics), ws (none + weight standardisation), slab (GroupNorm per z-slab) */
      cfg.l0_norm = !strcmp(ln, "none") ? 1 : !strcmp(ln, "ema") ? 2 : !strcmp(ln, "ws") ? 3 : !strcmp(ln, "slab") ? 4 : 0;
      if (!cfg.l0_norm && strcmp(ln, "gn")) { fprintf(stderr, "--l0-norm gn|none|ema|ws|slab\n"); return 2; }
      cfg.gfilm = opt_atoi("--gfilm", opt(argc, argv, "--gfilm", "0"));   /* 1: global-context FiLM from the attention stage into every decoder level (unet_cfg.gfilm) */
      cfg.scan_norm = opt_atoi("--scan-norm", opt(argc, argv, "--scan-norm", "0"));   /* 1: per-scan CT normalisation (scannorm.h; the net remembers it for predict) */
      cfg.gn_ema = opt_atoi("--gn-ema", opt(argc, argv, "--gn-ema", "0"));   /* 1: running GroupNorm statistics at every site (unet_cfg.gn_ema; --gn-ema-mom, --gn-ema-warm) */
      if (cfg.gn_ema && cfg.l0_norm) { fprintf(stderr, "--gn-ema 1: with --l0-norm gn only\n"); return 2; }
      cfg.l0_slab = opt_atoi("--l0-slab", opt(argc, argv, "--l0-slab", "64")); }   /* slab: planes per GroupNorm slab */
    cfg.scale_cond = opt_atoi("--scale-cond", opt(argc, argv, "--scale-cond", "0"));   /* voxel-size conditioning of the stem (unet_set_scale per batch) */
    if (g_papyrus) cfg.scale_cond = g_pap.cond == 1;   /* task papyrus: the stem-bias conditioning carries the cutoff instead */
    if (cfg.scale_cond && B != 1) { fprintf(stderr, "--scale-cond needs --B 1 (one voxel size per forward)\n"); return 2; }
    cfg.film = g_film = opt_atoi("--film", opt(argc, argv, "--film", "0"));   /* per-level scale FiLM (unet_cfg.film; the resumed checkpoint decides below) */
    if (g_film < 0 || g_film > 2 || (g_film && B != 1)) { fprintf(stderr, "--film 0|1|2 (codes: the grid's voxel size, + the level's), --B 1\n"); return 2; }
    { const char *dw = opt(argc, argv, "--dec-widths", nullptr);   /* narrower coarse decoder levels (0 = encoder width), e.g. 0,32 */
      if (dw) { char *t = strdup(dw); int l = 0; for (char *q = strtok(t, ","); q && l < UNET_MAXLEV; q = strtok(nullptr, ",")) cfg.dec_widths[l++] = atoi(q); free(t); } }
    { const char *dc = opt(argc, argv, "--dec-convs", nullptr);   /* convs per decoder level: one value for every level, or a list (1 = one conv) */
      if (dc) { char *t = strdup(dc); int l = 0, last = 2; for (char *q = strtok(t, ","); q && l < UNET_MAXLEV; q = strtok(nullptr, ",")) cfg.dec_convs[l++] = last = atoi(q);
                if (l == 1) for (int k = 1; k < UNET_MAXLEV; k++) cfg.dec_convs[k] = last;
                free(t); } }
    { const char *eb = opt(argc, argv, "--enc-blocks", nullptr);   /* extra residual blocks per encoder level (levels >= 1), e.g. 0,0,2,3,3,3 */
      if (eb) { char *t = strdup(eb); int l = 0; for (char *q = strtok(t, ","); q && l < UNET_MAXLEV; q = strtok(nullptr, ",")) cfg.enc_blocks[l++] = atoi(q); free(t); } }
    {   /* the bottleneck transformer stage (unet_cfg.attn_*, src/attn.h) */
        cfg.attn_blocks = opt_atoi("--attn-blocks", opt(argc, argv, "--attn-blocks", "0")); cfg.attn_reg = opt_atoi("--attn-reg", opt(argc, argv, "--attn-reg", "0")); cfg.attn_mlp = opt_atoi("--attn-mlp", opt(argc, argv, "--attn-mlp", "0")); cfg.attn_vres = opt_atoi("--attn-vres", opt(argc, argv, "--attn-vres", "0"));
        const char *pe = opt(argc, argv, "--attn-pe", "peg");
        cfg.attn_pe = !strcmp(pe, "peg") ? 0 : !strcmp(pe, "rope") ? 1 : !strcmp(pe, "none") ? 2 : !strcmp(pe, "scroll") ? 3 : -1;
        if (cfg.attn_pe < 0) { fprintf(stderr, "--attn-pe peg|rope|none|scroll\n"); return 2; }
        const char *ax = opt(argc, argv, "--attn-axis", "full");   /* radial: attention along the rays of the scroll coordinates (unet_cfg.attn_axis) */
        cfg.attn_axis = !strcmp(ax, "full") ? 0 : !strcmp(ax, "radial") ? 1 : -1;
        if (cfg.attn_axis < 0) { fprintf(stderr, "--attn-axis full|radial\n"); return 2; }
        cfg.attn_repeat = opt_atoi("--attn-repeat", opt(argc, argv, "--attn-repeat", "0"));   /* weight-tied repetitions of the blocks */
        cfg.attn_mem = opt_atoi("--attn-mem", opt(argc, argv, "--attn-mem", "0"));   /* window memory tokens (unet_cfg.attn_mem; trained on --chain-p window chains) */
        cfg.view_P = opt_atoi("--view-P", opt(argc, argv, "--view-P", "0")); cfg.view_patch = opt_atoi("--view-patch", opt(argc, argv, "--view-patch", "8"));   /* scan fusion: view crops (sources "view", src/view.h) as view rows */
        if (!cfg.view_P) cfg.view_patch = 0;
        cfg.attn_deform = opt_atoi("--attn-deform", opt(argc, argv, "--attn-deform", "0"));   /* deformable attention: points per head and level (unet_cfg.attn_deform) */
        cfg.attn_dlev = opt_atoi("--attn-dlev", opt(argc, argv, "--attn-dlev", "2"));        /* ... sampled levels: the bottleneck + the next finer ones */
        if (!cfg.attn_deform) cfg.attn_dlev = 0;
        cfg.attn_dco = opt_atoi("--attn-dcoarse", opt(argc, argv, "--attn-dcoarse", "0"));     /* ... 1: also the 2x average-pooled bottleneck values (unet_cfg.attn_dco) */
        const char *di = opt(argc, argv, "--attn-deform-init", "grid");    /* ... offsets: grid (sphere prior) | normal (per-token sheet-normal frame) */
        cfg.attn_dinit = !strcmp(di, "grid") ? 0 : !strcmp(di, "normal") ? 1 : -1;
        if (cfg.attn_dinit < 0 || cfg.attn_dco < 0 || cfg.attn_dco > 1) { fprintf(stderr, "--attn-deform-init grid|normal, --attn-dcoarse 0|1\n"); return 2; }
        if (!cfg.attn_deform && (cfg.attn_dco || cfg.attn_dinit)) { fprintf(stderr, "--attn-dcoarse / --attn-deform-init: need --attn-deform\n"); return 2; }
    }
    cfg.w4_2d = opt_atoi("--w4-2d", opt(argc, argv, "--w4-2d", "0"));   /* consistent fp4 weights (unet_cfg.w4_2d): one scale per 32 x 32 block and tap */
    /* --skip-empty 1 [--skip-thr T (0: only zero CT, the outside of a masked scan) --skip-margin M (1)]: masked convs (DESIGN 2026-11-14);
       the setting goes into the checkpoint (predict masks the same); a resume without the flag keeps the checkpoint's, --skip-empty 0 ends it */
    const int skip_flag = opt_atoi("--skip-empty", opt(argc, argv, "--skip-empty", "-1")), skip_given = skip_flag >= 0;
    if (skip_flag > 0) { cfg.skip_thr = opt_atoi("--skip-thr", opt(argc, argv, "--skip-thr", "0")) + 1; cfg.skip_margin = opt_atoi("--skip-margin", opt(argc, argv, "--skip-margin", "1")); }
    if (skip_flag > 0 && (cfg.skip_thr < 1 || cfg.skip_thr > 256 || cfg.skip_margin < 0 || cfg.skip_margin > 8)) { fprintf(stderr, "--skip-thr 0..255, --skip-margin 0..8\n"); return 2; }
    if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st)) { cfg.w4_2d = pc.w4_2d; cfg.down_norm = pc.down_norm; cfg.l0_norm = pc.l0_norm; cfg.l0_slab = pc.l0_slab; cfg.gn_ema |= pc.gn_ema; cfg.scan_norm |= pc.scan_norm; if (!skip_given) { cfg.skip_thr = pc.skip_thr; cfg.skip_margin = pc.skip_margin; } cfg.gfilm = pc.gfilm; cfg.scale_cond = pc.scale_cond; cfg.film = g_film = pc.film; memcpy(cfg.dec_widths, pc.dec_widths, sizeof cfg.dec_widths); cfg.ds_levels = pc.ds_levels; memcpy(cfg.dec_convs, pc.dec_convs, sizeof cfg.dec_convs); memcpy(cfg.enc_blocks, pc.enc_blocks, sizeof cfg.enc_blocks);
                  cfg.attn_blocks = pc.attn_blocks; cfg.attn_pe = pc.attn_pe; cfg.attn_reg = pc.attn_reg; cfg.attn_mlp = pc.attn_mlp; cfg.attn_vres = pc.attn_vres; cfg.attn_axis = pc.attn_axis; cfg.attn_repeat = pc.attn_repeat; cfg.attn_mem = pc.attn_mem; cfg.view_P = pc.view_P; cfg.view_patch = pc.view_patch;
                  cfg.attn_deform = pc.attn_deform; cfg.attn_dlev = pc.attn_dlev; cfg.attn_dco = pc.attn_dco; cfg.attn_dinit = pc.attn_dinit; } }   /* the checkpoint decides */
    if (cfg.w4_2d) fprintf(stderr, "weights: consistent MX-fp4 (--w4-2d 1): one scale per 32 x 32 block and tap, the same values in the forward and backward-data\n");
    { char *t = strdup(opt(argc, argv, "--widths", "16,32,64,80")); cfg.nlev = 0; for (char *q = strtok(t, ","); q && cfg.nlev < UNET_MAXLEV; q = strtok(nullptr, ",")) cfg.widths[cfg.nlev++] = atoi(q); free(t); }
    if (P % (1 << (cfg.nlev - 1))) { fprintf(stderr, "P must be divisible by %d\n", 1 << (cfg.nlev - 1)); return 2; }
    g_Pz = opt_atoi("--Pz", opt(argc, argv, "--Pz", "0")); if (g_Pz <= 0) g_Pz = P;   /* --Pz: Pz x P x P slab windows (src/sample.h sample_cfg.Pz) */
    g_Pw = g_Pz;
    if (g_Pz != P) {
        if (g_Pz > P || g_Pz % (1 << (cfg.nlev - 1))) { fprintf(stderr, "--Pz: at most P and divisible by %d\n", 1 << (cfg.nlev - 1)); return 2; }
        if (!strcmp(opt(argc, argv, "--split", "0"), "z") || strcmp(opt(argc, argv, "--half-res", "none"), "none") || *opt(argc, argv, "--cover", "")) {
            fprintf(stderr, "--Pz: whole windows at full resolution (no --split, --half-res or --cover)\n"); return 2;
        }
    }
    const int split = !strcmp(opt(argc, argv, "--split", "0"), "z");
    {   /* --deep-sup K: 1^3 heads on decoder levels 1..K, loss weight w^j, annealed linearly to 0 over the run (--ds-anneal 0: constant) */
        const char *ds = opt(argc, argv, "--deep-sup", nullptr);
        g_ds = ds ? atoi(ds) : 0; g_ds_w = (float)opt_atof("--ds-weight", opt(argc, argv, "--ds-weight", "0.5")); g_ds_anneal = opt_atoi("--ds-anneal", opt(argc, argv, "--ds-anneal", "1"));
        if (ds && !resume) cfg.ds_levels = g_ds;
        if (g_ds < 0 || g_ds > cfg.nlev - 2 || (resume && g_ds > cfg.ds_levels)) { fprintf(stderr, "--deep-sup: decoder levels 1..%d (a resumed net: at most its %d heads)\n", cfg.nlev - 2, cfg.ds_levels); return 2; }
        if (g_ds && (g_unwrap || g_aff || g_sheet || g_half || split || g_papyrus || g_verso || g_side || g_cond || g_cout != g_tc)) {
            fprintf(stderr, "--deep-sup: task surface (whole windows, no --half-res / --split / --verso / --side)\n"); return 2;
        }
        if (g_ds) fprintf(stderr, "deep supervision: decoder levels 1..%d, weights %g^j%s\n", g_ds, g_ds_w, g_ds_anneal ? ", annealed to 0 over the run" : "");
    }
    if (split) {   /* --split-top T (default 3 above 4 levels): levels T.. whole on both GPUs (unet_set_split_top), the halo 2^T planes instead of 2^(nlev-1) */
        g_split_top = opt_atoi("--split-top", opt(argc, argv, "--split-top", cfg.nlev > 4 ? "3" : "0"));
        if (g_split_top && (g_split_top < 2 || g_split_top > cfg.nlev - 1)) { fprintf(stderr, "--split-top: 2..%d (0 off)\n", cfg.nlev - 1); return 2; }
        g_h0 = 1 << (g_split_top ? g_split_top : cfg.nlev - 1); g_Dl = P / 2 + g_h0;
        if (ng != 2) { fprintf(stderr, "--split z needs --gpus with two devices\n"); return 2; }
        if (P % (2 * g_h0)) { fprintf(stderr, "--split z: P must be divisible by %d\n", 2 * g_h0); return 2; }
        if (overfit || getenv("UFSM_SYNC_UPLOAD") || !nn_get_tf32()) { fprintf(stderr, "--split z: not with --overfit, UFSM_SYNC_UPLOAD or --fp32\n"); return 2; }
        g_zeros = zeros_alloc((size_t)g_h0 * P * P);
    }
    {   /* --half-res pool|pack: the network runs on 2x2x2 blocks of the window (nn.h nn_half_*); the checkpoint decides on resume */
        const char *hr = opt(argc, argv, "--half-res", "none");
        g_half = !strcmp(hr, "pool") ? 1 : !strcmp(hr, "pack") ? 2 : !strcmp(hr, "pool4") ? 3 : !strcmp(hr, "pack4") ? 4 : 0;
        if (!g_half && strcmp(hr, "none")) { fprintf(stderr, "--half-res none|pool|pack|pool4|pack4\n"); return 2; }
        if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st)) g_half = pc.half_res; }
        g_lat = opt_atoi("--lat", opt(argc, argv, "--lat", "0"));
        g_lat_fit = opt(argc, argv, "--lat-fit", nullptr); g_lat_fit_n = opt_atoi("--lat-fit-n", opt(argc, argv, "--lat-fit-n", "24"));
        if (g_lat_fit && (!g_lat || g_xfmt == 2)) { /* (checked again once the input format is known) */ }
        if (g_lat && g_lat != 4) { fprintf(stderr, "--lat: 4 (the network on 4^3 cells)\n"); return 2; }
        if (g_half == 3 && g_unwrap2) g_lat = 4;   /* (a resumed --lat checkpoint) */
        if (g_lat) {
            if (!g_unwrap2 || overfit || g_verso || g_aff) { fprintf(stderr, "--lat 4: task unwrap2 only (no --overfit, verso, affinities)\n"); return 2; }
            if (split) {   /* the halo in voxels: 4 per trunk cell (g_lsplit above) */
                g_lsplit = 1; g_h0 = 4 << (g_split_top ? g_split_top : cfg.nlev - 1); g_Dl = P / 2 + g_h0;
                if (P % (2 * g_h0) || B != 1) { fprintf(stderr, "--lat 4 --split z: B 1, P divisible by %d\n", 2 * g_h0); return 2; }
                zeros_free(g_zeros); g_zeros = zeros_alloc((size_t)g_h0 * P * P);
            }
            if (!nn_get_f16()) { fprintf(stderr, "--lat 4: fp16 training (--f16 1)\n"); return 2; }
            if (P % (4 << (cfg.nlev - 1)) || (!g_lsplit && g_Pz % (4 << (cfg.nlev - 1)))) { fprintf(stderr, "--lat 4: P must be divisible by %d\n", 4 << (cfg.nlev - 1)); return 2; }
            { const int lg_ = opt_atoi("--lat-guide", opt(argc, argv, "--lat-guide", "0")); g_lat_guide = lg_ == 1 ? 5 : lg_ == 2 ? 8 : lg_ == 3 ? 64 : 0; }   /* 3: the sub-cell head (144 outputs) */   /* 1: the side form (5 planes, 16 outputs), 2: the general form (8 planes, 32 outputs) */
            if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st) && pc.half_res == 3) g_lat_guide = pc.lat_guide; }
            if (g_lat_guide == 5 && !g_rv) { fprintf(stderr, "--lat-guide 1: with --rv (the two side channels; --lat-guide 2 for the phase channels)\n"); return 2; }
            if (g_lat_guide == 8 && g_cout > 24) { fprintf(stderr, "--lat-guide 2: at most 24 task outputs\n"); return 2; }
            {   /* --lat-sub LIST (2026-11-19): more outputs with sub-cell rows after the phase pair (phase always first: its rows keep their place,
                   so a phase-only donor's head copies by position and the new rows start at zero): rv (the recto / verso pair), fib (the fibre
                   head's H / V masks), ink, cN (output N). The interpolated 38 um cell value alone cannot put a touching sheet's recto / verso or its
                   fibre layers on the right voxel (rvsep 11-18: rv flips 0.25, fibre 0.17 per GT turn under 70 um) */
                const char *ls = opt(argc, argv, "--lat-sub", nullptr); g_lat_nsub = 0;
                if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st) && pc.half_res == 3 && pc.lat_nsub) { g_lat_nsub = pc.lat_nsub; memcpy(g_lat_sub, pc.lat_sub, sizeof g_lat_sub); ls = nullptr; } }
                if (ls && g_lat_guide != 64) { fprintf(stderr, "--lat-sub: needs --lat-guide 3 (the sub-cell head)\n"); return 2; }
                if (ls) { int n = 0; g_lat_sub[n++] = (int8_t)g_side_ch; g_lat_sub[n++] = (int8_t)(g_side_ch + 1);
                    char *t = strdup(ls); int bad = 0;
                    for (char *q = strtok(t, ","); q && !bad; q = strtok(nullptr, ",")) {
                        int c0 = -1, nc = 0;
                        if (!strcmp(q, "phase")) continue;
                        else if (!strcmp(q, "rv")) { c0 = g_rv == 2 ? g_rv_ch : -1; nc = 2; }
                        else if (!strcmp(q, "fib")) { c0 = g_fibh ? g_fib_ch : -1; nc = 2; }
                        else if (!strcmp(q, "ink")) { c0 = g_ink2 ? g_ink2_ch : -1; nc = 1; }
                        else if (q[0] == 'c' && q[1] >= '0' && q[1] <= '9') { c0 = atoi(q + 1); nc = 1; if (c0 >= g_cout) c0 = -1; }
                        if (c0 < 0) { fprintf(stderr, "--lat-sub: %s: not an output of this net (rv: --rv 2, fib: --fib-head 1, ink: --ink-head 1, cN: N < %d)\n", q, g_cout); bad = 1; break; }
                        for (int j = 0; j < nc; j++) { int dup = 0; for (int k = 0; k < n; k++) dup |= g_lat_sub[k] == c0 + j; if (dup) continue;
                            if (n == 16) { fprintf(stderr, "--lat-sub: at most 16 outputs\n"); bad = 1; break; } g_lat_sub[n++] = (int8_t)(c0 + j); }
                    }
                    free(t); if (bad) return 2;
                    g_lat_nsub = n > 2 ? n : 0;
                }
                cfg.lat_nsub = g_lat_nsub; memcpy(cfg.lat_sub, g_lat_sub, sizeof cfg.lat_sub);
                if (g_lat_nsub) { fprintf(stderr, "--lat-sub: sub-cell rows for outputs"); for (int k = 0; k < g_lat_nsub; k++) fprintf(stderr, " %d", g_lat_sub[k]); fprintf(stderr, " (head %d outputs)\n", LNC); }
            }
            g_half = 0; cfg.half_res = 3; cfg.cin = 4; cfg.cout = LNC; cfg.lat_guide = g_lat_guide;
            const char *lbp = opt(argc, argv, "--lat-basis", nullptr);
            g_lat_jit = (float)opt_atof("--lat-step-jitter", opt(argc, argv, "--lat-step-jitter", "0"));
            if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st) && pc.half_res == 3 && pc.cin > 4) { g_lat_c = pc.cin - unet_cond_cin(&pc) - 3; cfg.cin = pc.cin - unet_cond_cin(&pc); lbp = nullptr; } }   /* (its transform comes with the checkpoint) */
            if (lbp) {
                lat_basis *lb = malloc(sizeof *lb); if (lat_basis_load(lbp, lb)) { fprintf(stderr, "--lat-basis: cannot read %s (train --lat-fit writes it)\n", lbp); return 2; }
                g_lat_c = opt_atoi("--lat-c", opt(argc, argv, "--lat-c", "29")); g_lat_step = (float)opt_atof("--lat-step", opt(argc, argv, "--lat-step", "0.25"));
                if (g_lat_c != 13 && g_lat_c != 29) { fprintf(stderr, "--lat-c: 13 or 29 (16 or 32 network inputs with the 3 radial channels)\n"); return 2; }
                for (int c = 0; c < g_lat_c; c++) { memcpy(g_lat_bas + c * 64, lb->b[c], 64 * 4); g_lat_gain[c] = c ? 1.f / fmaxf(lb->sigma[c], fmaxf(g_lat_step, 1e-3f)) : 0.125f; }
                free(lb); cfg.cin = g_lat_c + 3; g_lat_have = 1;
                fprintf(stderr, "latent grid: %d learned cell channels from %s (step %g; the cell mean and %d principal axes), 3 radial means\n", g_lat_c, lbp, g_lat_step, g_lat_c - 1);
            }
            {   /* --cond-fields 1 (2026-11-27): another model's fit fields (the sources' "cond" sets, sample_cond.h) as a second 32-channel input block,
                   sampled at 8^3-voxel cells, x2 onto the latent cells on the GPU (nn_cond_mx); --cond-drop P: a window keeps none with probability P (so the
                   net cannot just copy them). The checkpoint decides on resume; init-from a net without them: the new stem columns start at zero */
                g_cnd = opt_atoi("--cond-fields", opt(argc, argv, "--cond-fields", "0")) != 0; g_cnd_drop = (float)opt_atof("--cond-drop", opt(argc, argv, "--cond-drop", "0.5"));
                if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st)) g_cnd = pc.cond_ch > 0; }
                if (g_cnd) {
                    if (g_lsplit || (g_valP && g_valP != P)) { fprintf(stderr, "--cond-fields: not with --split or another --val-P (one conditioning grid)\n"); return 2; }
                    if (g_lat_c + 3 != 32 || P % 8 || g_Pz % 8 || !(g_cnd_drop >= 0.f && g_cnd_drop <= 1.f)) { fprintf(stderr, "--cond-fields: a 32-input latent net (--lat-basis, --lat-c 29), P and Pz multiples of 8, --cond-drop in [0, 1]\n"); return 2; }
                    cfg.cond_ch = COND_K; cfg.cin += unet_cond_cin(&cfg);
                    g_cnd_n = (size_t)B * COND_K * (size_t)(g_Pz / 8) * (P / 8) * (P / 8); g_cnd_g[0] = g_Pz / 8; g_cnd_g[1] = g_cnd_g[2] = P / 8;
                    fprintf(stderr, "cond: %d conditioning planes (sources' \"cond\" fit fields) at 8^3-voxel cells as input block 2 (%d inputs), %.1f MB a batch, window dropout %.2f\n",
                            COND_K, cfg.cin, g_cnd_n / 1e6, g_cnd_drop);
                }
            }
            fprintf(stderr, "latent grid: the network runs on %d^3 cells of 4^3 voxels (%d inputs, %d outputs); losses at full resolution in head slabs\n", P / 4, cfg.cin, cfg.cout);
        }
        g_hdiv = unet_hr_div(g_half);
        if (g_half) {
            const int pk = unet_hr_mode(g_half) == 2;
            if (g_aff || g_unwrap || g_verso || g_side || geometry || split || overfit || 8 * g_cout > 16) { fprintf(stderr, "--half-res: task surface only (no affinities, verso, side, winding, split or overfit)\n"); return 2; }
            if (P % (g_hdiv << (cfg.nlev - 1))) { fprintf(stderr, "--half-res: P must be divisible by %d\n", g_hdiv << (cfg.nlev - 1)); return 2; }
            cfg.half_res = g_half; cfg.cin = pk ? 8 : 4; cfg.cout = pk ? 8 * g_cout : g_cout;
            g_pkf = g_half == 2 && !g_heads && !g_pap_head && !g_papyrus && !g_ds && !opt_atoi("--tol", opt(argc, argv, "--tol", "0"))   /* (no tolerance band in nn_loss_pack) */
                    && !(getenv("UFSM_PACK_DIRECT") && !atoi(getenv("UFSM_PACK_DIRECT")));
            fprintf(stderr, "low resolution (%s): the network runs on %d^3 blocks of %d^3 voxels, %d inputs, %d outputs\n", hr, P / g_hdiv, g_hdiv, cfg.cin, cfg.cout);
        }
    }
    {   /* --distill C: a 1^3 head on decoder level --distill-level (default 3, stride 8) predicts the sources' "emb" feature vectors
           (C channels, e.g. PCA-64 dinovol tokens) under a cosine loss of weight --distill-weight; the targets go through the window's
           symmetry and warp like the labels (src/sample_emb.h); a resumed net keeps its head */
        /* --blank A,B,FRAC (2026-11-30, the try9 receptive-field A/B; any task): FRAC of the window's blocks blanked in the CT channel (0: the
           scan-norm mean), the block edge growing A -> B log-linearly over the run; every loss stays on, so the net must infer the blanked
           voxels from context. The same mask as --distill-mask FRAC --distill-block A,B (rv-dinodist), which stay as aliases. */
        if (opt(argc, argv, "--blank", nullptr)) {
            int a = 0, b = 0; float f = -1.f;
            if (sscanf(opt(argc, argv, "--blank", ""), "%d,%d,%f", &a, &b, &f) != 3 || a < 8 || a % 4 || b < a || b % 4 || !(f > 0.f && f < 1.f)) {
                fprintf(stderr, "--blank A,B,FRAC: block edges A <= B, multiples of 4, A >= 8, 0 < FRAC < 1\n"); return 2; }
            if (opt(argc, argv, "--distill-mask", nullptr) || opt(argc, argv, "--distill-block", nullptr)) { fprintf(stderr, "--blank: not with --distill-mask / --distill-block (the same mask)\n"); return 2; }
            g_dmask = f; g_dmask_bv = a; g_dmask_bv1 = b;
            fprintf(stderr, "blank: %.0f%% of the window's blocks in the CT channel, edge %d -> %d voxels over the run, losses kept\n", 100.0 * f, a, b);
        } else {
        g_dmask = (float)opt_atof("--distill-mask", opt(argc, argv, "--distill-mask", "0")); { const char *bs = opt(argc, argv, "--distill-block", "128"); const char *cm = strchr(bs, ','); g_dmask_bv = atoi(bs); g_dmask_bv1 = cm ? atoi(cm + 1) : 0; if (g_dmask_bv < 8 || g_dmask_bv % 4 || (cm && (g_dmask_bv1 < g_dmask_bv || g_dmask_bv1 % 4))) { fprintf(stderr, "--distill-block A[,B]: multiples of 4, A >= 8, B >= A\n"); return 2; } }
        }
        g_centre = (float)opt_atof("--centre-margin", opt(argc, argv, "--centre-margin", "0")); if (g_centre < 0.f || g_centre >= 0.45f) { fprintf(stderr, "--centre-margin F: 0 .. 0.45 of P\n"); return 2; }
        g_distill = opt_atoi("--distill", opt(argc, argv, "--distill", "0")); g_distill_lev = opt_atoi("--distill-level", opt(argc, argv, "--distill-level", "3"));
        g_distill_w = (float)opt_atof("--distill-weight", opt(argc, argv, "--distill-weight", "1"));
        if (opt(argc, argv, "--pot-w", nullptr)) {   /* --pot-w W (2026-11-30): the absolute-winding far-pair potential (dn_pot, --distill-far's loss) on any
            unwrap2 net, the latent one included: without --distill, a fresh 32-channel head on decoder level --distill-level with no feature targets
            (the cosine at weight 0, no "emb" sources), its cells' gradient from the pair loss alone. The pair options (--far-*) as --distill-far. */
            if (opt(argc, argv, "--distill-far", nullptr)) { fprintf(stderr, "--pot-w: not with --distill-far (the same loss)\n"); return 2; }
            if (!g_distill) { g_distill = 32; g_distill_w = 0.f; g_pot_only = 1; }
        }
        g_nce_w = (float)opt_atof("--distill-nce", opt(argc, argv, "--distill-nce", "0")); g_nce_tau = (float)opt_atof("--nce-tau", opt(argc, argv, "--nce-tau", "0.1"));
        g_nce_hw = (float)opt_atof("--nce-hw", opt(argc, argv, "--nce-hw", "3")); g_nce_hr = (float)opt_atof("--nce-hr", opt(argc, argv, "--nce-hr", "21"));
        g_far_w = (float)opt_atof("--distill-far", opt(argc, argv, "--pot-w", opt(argc, argv, "--distill-far", "0"))); g_far_dmin = (float)opt_atof("--far-dmin", opt(argc, argv, "--far-dmin", "104"));
        g_far_dmax = (float)opt_atof("--far-dmax", opt(argc, argv, "--far-dmax", "312")); g_far_lr = (float)opt_atof("--far-lr", opt(argc, argv, "--far-lr", "0.001"));
        g_far_n = opt_atoi("--far-n", opt(argc, argv, "--far-n", "2048")); g_far_pairs = opt_atoi("--far-pairs", opt(argc, argv, "--far-pairs", "2048")); g_far_h = opt_atoi("--far-h", opt(argc, argv, "--far-h", "128")); g_far_scale = (float)opt_atof("--far-scale", opt(argc, argv, "--far-scale", "16")); g_far_delta = (float)opt_atof("--far-delta", opt(argc, argv, "--far-delta", "0.25"));
        g_nce_pr = (float)opt_atof("--nce-pr", opt(argc, argv, "--nce-pr", "96")); g_nce_n = opt_atoi("--nce-n", opt(argc, argv, "--nce-n", "4096"));
        g_distill_pap = (float)opt_atof("--distill-papyrus", opt(argc, argv, "--distill-papyrus", "0"));
        if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st)) { cfg.emb_lev = pc.emb_lev; cfg.emb_ch = pc.emb_ch; if (pc.emb_lev && g_distill) { g_distill = pc.emb_ch; g_distill_lev = pc.emb_lev; } } }
        if (g_distill) {
            if (g_distill < 0 || g_distill > 512 || g_distill_lev < 1 || g_distill_lev > cfg.nlev - 2 || !(g_distill_w > 0 || g_pot_only)) {
                fprintf(stderr, "--distill C (1..512 channels), --distill-level 1..%d, --distill-weight > 0\n", cfg.nlev - 2); return 2;
            }
            if (split || g_half) { fprintf(stderr, "--distill: whole windows at full resolution (no --split z or --half-res)\n"); return 2; }
            g_distill_div = (g_lat ? 4 : 1) << g_distill_lev;   /* (--lat: the net's level 0 is the 4^3-voxel latent grid, as ssl_cell; 11-26: 1 << lev
                                                                  sized the targets 64x the head under --lat 4, so the loss read their first 1/64: 1.3 % "cells") */
            if (P % g_distill_div || g_Pz % g_distill_div) { fprintf(stderr, "--distill: P and Pz must be divisible by %d\n", g_distill_div); return 2; }
            cfg.emb_lev = g_distill_lev; cfg.emb_ch = g_distill;
            g_distill_n = (size_t)B * g_distill * (size_t)(g_Pz / g_distill_div) * (P / g_distill_div) * (P / g_distill_div);
            fprintf(stderr, "distill: %d channels on decoder level %d (%d^3 voxels per cell%s), cosine weight %g\n", g_distill, g_distill_lev, g_distill_div, g_lat ? ", latent grid" : "", g_distill_w);
        }
    }
    {   /* --ssl D (src/ssl.h, DESIGN 2026-11-12): masked self-distillation on the sources' "ct_only" windows. The EMA teacher's D-channel
           side head (the --distill head: cfg.emb_lev / emb_ch, appended last) on decoder level --ssl-level over the whole window, centred
           and unit-normalised, is the cosine target of the student's at the cells of the --ssl-mask share of --ssl-block^3-voxel blocks
           zeroed in its CT channel; a variance hinge (--ssl-var lambda, std >= --ssl-gamma, default 1 / sqrt(D)) on --ssl-points cells
           against collapse. The student's latent cells are quantised with the transform's step x 2^(--ssl-jit u), the teacher's with the
           step itself. Labelled windows train as before (no side-head gradient); a resumed net keeps its head */
        g_ssl = opt_atoi("--ssl", opt(argc, argv, "--ssl", "0")); g_ssl_lev = opt_atoi("--ssl-level", opt(argc, argv, "--ssl-level", "1"));
        g_ssl_w = (float)opt_atof("--ssl-weight", opt(argc, argv, "--ssl-weight", "0.5")); g_ssl_mask = (float)opt_atof("--ssl-mask", opt(argc, argv, "--ssl-mask", "0.4"));
        g_erf_every = opt_atoi("--erf-every", opt(argc, argv, "--erf-every", "0"));   /* (voxel nets with head slabs: the whole-window ERF every N steps on the first GPU) */
        g_ssl_bv = opt_atoi("--ssl-block", opt(argc, argv, "--ssl-block", "16")); g_ssl_var = (float)opt_atof("--ssl-var", opt(argc, argv, "--ssl-var", "1"));
        g_ssl_npts = opt_atoi("--ssl-points", opt(argc, argv, "--ssl-points", "65536")); g_ssl_jit = (float)opt_atof("--ssl-jit", opt(argc, argv, "--ssl-jit", "1"));
        g_ssl_views = opt_atoi("--ssl-views", opt(argc, argv, "--ssl-views", "1")); g_ssl_vshift = (float)opt_atof("--ssl-view-shift", opt(argc, argv, "--ssl-view-shift", "0.125"));
        g_ssl_vzoom = (float)opt_atof("--ssl-view-zoom", opt(argc, argv, "--ssl-view-zoom", "1.25"));
        g_ssl_proto = opt_atoi("--ssl-proto", opt(argc, argv, "--ssl-proto", "0")); g_ssl_pts = (float)opt_atof("--ssl-proto-ts", opt(argc, argv, "--ssl-proto-ts", "0.1"));
        g_ssl_ptt = (float)opt_atof("--ssl-proto-tt", opt(argc, argv, "--ssl-proto-tt", "0.04")); g_ssl_pcm = (float)opt_atof("--ssl-proto-center", opt(argc, argv, "--ssl-proto-center", "0.9"));
        g_ssl_plr = (float)opt_atof("--ssl-proto-lr", opt(argc, argv, "--ssl-proto-lr", "1e-3")); g_ssl_pema = (float)opt_atof("--ssl-proto-ema", opt(argc, argv, "--ssl-proto-ema", "0.996"));
        if (g_ssl_proto > 1) g_ssl_lnk = log((double)g_ssl_proto);
        if (resume && g_ssl) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st) && pc.emb_lev) { g_ssl = pc.emb_ch; g_ssl_lev = pc.emb_lev; } }
        if (g_ssl) {
            const int cv = ssl_cell();   /* (--lat: level-l cells of 4 << l voxels; the voxel net (2026-11-23): 1 << l) */
            if (g_distill) { fprintf(stderr, "--ssl and --distill share the side head: one of them\n"); return 2; }
            if (B != 1 || split) { fprintf(stderr, "--ssl: B 1, whole windows (no --split)\n"); return 2; }
            if (g_ssl < 2 || g_ssl > 128 || g_ssl_lev < 1 || g_ssl_lev > cfg.nlev - 2 || !(g_ssl_w > 0) || !(g_ssl_mask > 0 && g_ssl_mask < 1) || g_ssl_var < 0 || g_ssl_npts < 2) {
                fprintf(stderr, "--ssl D (2..128), --ssl-level 1..%d, --ssl-weight > 0, --ssl-mask in (0, 1), --ssl-var >= 0, --ssl-points >= 2\n", cfg.nlev - 2); return 2;
            }
            if (g_ssl_views != 1 && g_ssl_views != 2) { fprintf(stderr, "--ssl-views 1 (one view, masked) | 2 (a teacher view shifted / zoomed, the student's own warp)\n"); return 2; }
            if (g_ssl_views == 2 && (!(g_ssl_vshift >= 0 && g_ssl_vshift < 0.5f) || !(g_ssl_vzoom >= 1 && g_ssl_vzoom <= 2) || P != g_Pz)) {
                fprintf(stderr, "--ssl-views 2: --ssl-view-shift in [0, 0.5) of P, --ssl-view-zoom in [1, 2], cube windows\n"); return 2; }
            if (g_ssl_proto && g_ssl != 16 && g_ssl != 32) { fprintf(stderr, "--ssl-proto: --ssl 16 or 32 (dn_dino's widths)\n"); return 2; }
            if (g_ssl_proto && (g_ssl_proto < 2 || g_ssl_proto > 65536 || !(g_ssl_pts > 0) || !(g_ssl_ptt > 0) || !(g_ssl_pcm >= 0 && g_ssl_pcm < 1) || !(g_ssl_plr > 0) || !(g_ssl_pema >= 0 && g_ssl_pema < 1))) {
                fprintf(stderr, "--ssl-proto K (2..65536), --ssl-proto-ts / -tt > 0, --ssl-proto-center / -ema in [0, 1), --ssl-proto-lr > 0\n"); return 2; }
            if (g_ssl_bv < 1 || g_ssl_bv % cv || P % g_ssl_bv || g_Pz % g_ssl_bv) { fprintf(stderr, "--ssl-block %d: a multiple of the level-%d cell (%d voxels) dividing P and Pz\n", g_ssl_bv, g_ssl_lev, cv); return 2; }
            if (cfg.l0_norm == 2) { fprintf(stderr, "--ssl: not with --l0-norm ema (the teacher forward would update the running statistics)\n"); return 2; }
            g_ssl_gamma = (float)opt_atof("--ssl-gamma", opt(argc, argv, "--ssl-gamma", "0")); if (!(g_ssl_gamma > 0)) g_ssl_gamma = 1.f / sqrtf((float)g_ssl);
            cfg.emb_lev = g_ssl_lev; cfg.emb_ch = g_ssl;
            {   /* --ssl-heads LIST (names, each optionally ":W"; default weight --ssl-heads-w 0.25): the heads trained on the unlabelled windows
                   towards the EMA teacher's confident cells (ssl.h). --ssl-ink W is "ink:W" (its --ssl-ink-conf / --ssl-ink-pap kept). Self-training a
                   head reinforces its errors unless it already beats its reference teacher: none is on by default (DESIGN 2026-11-12) */
                const float wd = (float)opt_atof("--ssl-heads-w", opt(argc, argv, "--ssl-heads-w", "0.25")), cb = (float)opt_atof("--ssl-conf", opt(argc, argv, "--ssl-conf", "0.3")),
                            cn = (float)opt_atof("--ssl-norm-conf", opt(argc, argv, "--ssl-norm-conf", "0.8")), cp = (float)opt_atof("--ssl-phase-conf", opt(argc, argv, "--ssl-phase-conf", "0.7"));
                const float wink = (float)opt_atof("--ssl-ink", opt(argc, argv, "--ssl-ink", "0")), cink = (float)opt_atof("--ssl-ink-conf", opt(argc, argv, "--ssl-ink-conf", "0.3"));
                const int pink = opt_atoi("--ssl-ink-pap", opt(argc, argv, "--ssl-ink-pap", "1")), pall = opt_atoi("--ssl-pap", opt(argc, argv, "--ssl-pap", "1"));   /* (--ssl-pap 0: no papyrus gate on dens / fib / normal / phase) */
                if (!(wd > 0) || !(cb >= 0 && cb < 0.5f) || !(cink >= 0 && cink < 0.5f) || !(cn >= 0 && cn <= 1.5f) || !(cp >= 0 && cp <= 1.5f) || wink < 0) {
                    fprintf(stderr, "--ssl-heads-w > 0, --ssl-conf / --ssl-ink-conf in [0, 0.5), --ssl-norm-conf / --ssl-phase-conf in [0, 1.5], --ssl-ink >= 0\n"); return 2; }
                char lst[512]; snprintf(lst, sizeof lst, "%s%s%s", opt(argc, argv, "--ssl-heads", ""), wink > 0 ? "," : "", wink > 0 ? "ink" : "");
                g_sslh.nh = g_sslh.nslot = 0;
                for (char *sv = nullptr, *tk = strtok_r(lst, ",", &sv); tk; tk = strtok_r(nullptr, ",", &sv)) {
                    char *cw = strchr(tk, ':'); float w = wd; if (cw) { *cw = 0; w = (float)atof(cw + 1); }
                    if (!strcmp(tk, "ink") && wink > 0 && !cw) w = wink;
                    ssl_head e = {SSLH_BCE, -1, 1, 0, pall != 0, cb}; const char *nm = nullptr; int have = 0;
                    if (!strcmp(tk, "ink")) { nm = "ink"; have = g_ink2; e.ch0 = g_ink2_ch; e.conf = cink; e.pap = pink && g_rv == 2; }   /* (no rv pair: ungated, as --ssl-ink was) */
                    else if (!strcmp(tk, "rv")) { nm = "rv"; have = g_rv == 2; e.ch0 = g_rv_ch; e.nch = 2; e.pap = 0; }
                    else if (!strcmp(tk, "dens")) { nm = "dens"; have = g_unwrap2; e.ch0 = g_norm_ch + 6; }
                    else if (!strcmp(tk, "fib")) { nm = "fib"; have = g_fibh; e.ch0 = g_fib_ch; e.nch = 2; }
                    else if (!strcmp(tk, "normal")) { nm = "normal"; have = g_unwrap2; e.mode = SSLH_NORM; e.ch0 = g_norm_ch; e.nch = 6; e.conf = cn; }
                    else if (!strcmp(tk, "phase")) { nm = "phase"; have = g_unwrap2 && g_rv != 1; e.mode = SSLH_PHASE; e.ch0 = g_side_ch; e.nch = 2; e.conf = cp; }
                    else { fprintf(stderr, "--ssl-heads: unknown head '%s' (ink, rv, dens, fib, normal, phase; wind4 and the fibre axis are not self-trained)\n", tk); return 2; }
                    if (!have || e.ch0 < 0) { fprintf(stderr, "--ssl-heads %s: the net has no such head (ink: --ink-head 1; rv: --rv 2; fib: --fib-head; dens / normal / phase: --task unwrap2, phase not with --rv 1)\n", nm); return 2; }
                    if (e.pap && g_rv != 2) { fprintf(stderr, "--ssl-heads %s: gated by the teacher's papyrus, the rv pair (--rv 2)\n", nm); return 2; }
                    if (!(w > 0)) { fprintf(stderr, "--ssl-heads %s: weight %g (> 0)\n", nm, w); return 2; }
                    for (int h = 0; h < g_sslh.nh; h++) if (!strcmp(g_sslh_name[h], nm)) { fprintf(stderr, "--ssl-heads: %s twice\n", nm); return 2; }
                    if (g_sslh.nh == SSLH_MAX) { fprintf(stderr, "--ssl-heads: at most %d heads\n", SSLH_MAX); return 2; }
                    e.slot0 = g_sslh.nslot; g_sslh.nslot += e.nch; g_sslh_w[g_sslh.nh] = w; g_sslh_name[g_sslh.nh] = nm; g_sslh.h[g_sslh.nh++] = e;
                    fprintf(stderr, "ssl head %s: channels %d-%d, weight %g, %s >= %g on the unmasked cells%s\n", nm, e.ch0, e.ch0 + e.nch - 1, w,
                            e.mode == SSLH_NORM ? "|N|_F" : e.mode == SSLH_PHASE ? "|(2c - 1, 2s - 1)|" : "|p - 0.5|", e.conf, e.pap ? " of the teacher's papyrus (the rv pair)" : "");
                }
            }
            if (g_sslh.nh > 0 && !g_lat) { fprintf(stderr, "--ssl-heads: the latent net (--lat 4, its streamed cell-grid head)\n"); return 2; }
            g_ssl_S = (size_t)(g_Pz / cv) * (P / cv) * (P / cv);
            if ((size_t)g_ssl_npts > g_ssl_S) g_ssl_npts = (int)g_ssl_S;
            fprintf(stderr, "ssl: %d channels on decoder level %d (%d^3 voxels per cell, %zu cells), mask %g of %d^3 blocks, cosine weight %g, variance hinge %g (std >= %.3f, %d points), student step jitter %g octaves\n",
                    g_ssl, g_ssl_lev, cv, g_ssl_S, g_ssl_mask, g_ssl_bv, g_ssl_w, g_ssl_var, g_ssl_gamma, g_ssl_npts, g_ssl_jit);
            if (g_ssl_proto) fprintf(stderr, "ssl: --ssl-proto %d: DINO prototypes on the unit side-head rows of %d sampled targeted cells (student temperature %g, teacher %g, centre momentum %g, "
                                     "Adam lr %g, teacher prototypes EMA %g); the cosine term is logged only\n", g_ssl_proto, g_ssl_npts, g_ssl_pts, g_ssl_ptt, g_ssl_pcm, g_ssl_plr, g_ssl_pema);
            if (g_ssl_views == 2) fprintf(stderr, "ssl: two views: the teacher sees the source cube shifted by up to %.3f P per axis and zoomed by [1/%g, %g] (clean intensity), the student the "
                                          "sampler's own symmetry / warp / scanner augmentation, masked; targets at the student's masked cells mapped into the teacher's view\n", g_ssl_vshift, g_ssl_vzoom, g_ssl_vzoom);
        }
    }
    {   /* --aux-input 1: a fifth input channel from each source's aux volume (src/sources.h; e.g. the papyrus void fraction pooled
           from 2.4 um, which keeps the packed gaps a 9.6 um CT averages away); the checkpoint's cin decides on resume */
        g_xc = opt_atoi("--aux-input", opt(argc, argv, "--aux-input", "0")) ? 5 : g_cond ? 7 : 4;
        if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st) && !pc.half_res) g_xc = pc.cin == 5 || pc.cin == 7 ? pc.cin : 4;
                      else if (!unet_peek(resume, &pc, &st) && pc.half_res == 3) g_xc = pc.aux_lat ? 5 : 4; }
        if (g_xc == 5 && g_lat) {   /* (2026-11-28, the mini-input A/B) a latent net: the aux plane as the second 32-channel input block (unet_cfg.aux_lat,
                                       nn_auxlat_mx: the plane's 4^3 values per cell on the CT's cell transform), from the --gpu-input aux boxes */
            if (g_lat_c + 3 != 32 || g_cnd || g_lsplit || split) { fprintf(stderr, "--aux-input with --lat 4: a 32-input latent net (--lat-basis, --lat-c 29), not with --cond-fields or --split\n"); return 2; }
            cfg.aux_lat = 1; cfg.cin += unet_cond_cin(&cfg);
            fprintf(stderr, "inputs: latent cells (%d), the sources' \"aux\" plane as input block 2 (%d inputs)\n", g_lat_c + 3, cfg.cin);
        } else if (g_xc == 5) {
            if (g_half || split || g_sheet || g_cond) { fprintf(stderr, "--aux-input: not with --half-res, --split, --cond or winding geometry\n"); return 2; }
            cfg.cin = 5; fprintf(stderr, "inputs: CT, radial (3), aux (sources' \"aux\" volumes)\n");
        }
        if (g_restore) {   /* 2 (split) or 1 input channels; the checkpoint decides on resume */
            g_xc = g_rsplit ? 2 : 1;
            if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st)) { g_xc = pc.cin; g_rsplit = pc.cin == 2; } }
            cfg.cin = g_xc;
        }
        if ((g_xc == 7) != (g_cond != 0)) { fprintf(stderr, "--cond: the checkpoint's inputs (%d) and --cond %d disagree\n", g_xc, g_cond); return 2; }
        if (g_cond) {
            if (g_half || split || g_sheet) { fprintf(stderr, "--cond: not with --half-res, --split or winding geometry\n"); return 2; }
            cfg.cin = 7; fprintf(stderr, "inputs: CT, radial (3), winding condition (cos, sin, mask)\n");
        }
    }
    const int nl = split ? 1 : ng;   /* windows per step (loss averaging, samples / s) */
    if (g_sheet && nl!=1) { fprintf(stderr,"winding currently supports one whole or spatially split window\n"); return 2; }
    char cmd[1400]; snprintf(cmd, sizeof cmd, "mkdir -p '%s'", out); if (system(cmd)) return 1;

    {   /* --ink-cache-mb: the one cache budget of every on-the-fly ink source (inksplat.h; default $UFSM_INK_CACHE_MB or 4096) */
        const char *im = opt(argc, argv, "--ink-cache-mb", "0"); if (atol(im) > 0 && inkfly_cache_budget) inkfly_cache_budget((size_t)atol(im)); }
    { const char *pm = opt(argc, argv, "--onfly-cache-mb", "0"); if (atol(pm) > 0) sources_set_onfly_cache_mb((size_t)atol(pm)); }   /* the onfly phase cells' shared LRU (default 2048) */
    sources_set_strict(opt_atoi("--strict-sources", opt(argc, argv, "--strict-sources", "0")));
    tl_mark("setup"); sources *S = sources_load(src); tl_mark("sources");
    g_Sdiag = S;
    if (!S) return 1;
    g_S = S;
    if (g_ssl) {   /* --ssl: the unlabelled sources; --ssl-share S: their weights rescaled to S of the total */
        double wu = 0, wl = 0; int nu = 0; for (int i = 0; i < S->n; i++) { if (S->src[i].ct_only) { wu += S->src[i].weight; nu++; } else wl += S->src[i].weight; }
        const double share = opt_atof("--ssl-share", opt(argc, argv, "--ssl-share", "-1"));
        if (!nu) fprintf(stderr, "ssl: WARNING no \"ct_only\" source: the term never runs\n");
        else if (share >= 0 && share < 1 && wu > 0 && wl > 0) { const double f = share / (1 - share) * wl / wu; for (int i = 0; i < S->n; i++) if (S->src[i].ct_only) S->src[i].weight *= f; wu *= f; }
        if (nu) fprintf(stderr, "ssl: %d unlabelled sources, %.1f%% of the source weight\n", nu, 100 * wu / (wu + wl));
    }
    /* the device memory the data path reserves before the memory planner reads the free memory (2026-11-13: ~7 GB of a 16 GB card on the
       scratch sources), one line per owner */
#define ONFLY_MEM(what) do { size_t fr_, to_; if (!nn_dev_mem(&fr_, &to_) && to_) fprintf(stderr, "memory: %.2f GB free on the device after %s\n", fr_ / 1e9, what); } while (0)
    ONFLY_MEM("start-up");
    if (ufsm_env_on("UFSM_GPU_DECODE")) { gpudec_enabled(); ONFLY_MEM("the CT decode buffers"); }   /* (--ct-gpu-decode: its device buffers now, before the
        planner reads the free memory; they were allocated at the first decode, after the plan on a full card (2026-11-20: or not at all)) */
    {   /* sources with an on-the-fly phase (band_onfly.h): the pair rule on --onfly-gpu (default the run's first GPU; -1 the CPU), its
           --onfly-slots tile buffers of --onfly-mb each reserved now, before the memory planner reads the free device memory */
        float rmax = 0; for (int i = 0; i < S->n; i++) if (S->src[i].phase_onfly > rmax) rmax = S->src[i].phase_onfly;
        if (rmax > 0) {
            const int og = opt_atoi("--onfly-gpu", opt(argc, argv, "--onfly-gpu", "0")), os = opt_atoi("--onfly-slots", opt(argc, argv, "--onfly-slots", "2")), om = opt_atoi("--onfly-mb", opt(argc, argv, "--onfly-mb", "2048"));
            const char *oc = strchr(opt(argc, argv, "--onfly-gpu", "0"), ','); const int og2 = oc && og >= 0 ? atoi(oc + 1) : -1;   /* --onfly-gpu A,B: os slots on each, alternating */
            if (og2 >= 0) phase_onfly_second_gpu(og2);
            if (phase_onfly_config(og, os, om, 1)) { fprintf(stderr, "train: --onfly-gpu %d: no GPU pair rule (or the reserve failed)\n", og); return 1; }
            if (og2 >= 0) fprintf(stderr, "train: on-the-fly phase on GPUs %d and %d, %d slots of %d MB on each (alternating; tile edge %d voxels at rmax %g)\n", og, og2, os, om, phase_onfly_tile_edge(rmax), rmax);
            else fprintf(stderr, "train: on-the-fly phase on %s %d, %d slots of %d MB (tile edge %d voxels at rmax %g)\n", og >= 0 ? "GPU" : "CPU", og, os, om, phase_onfly_tile_edge(rmax), rmax);
            ONFLY_MEM("the on-the-fly phase slots");
        }
        int nfib = 0; for (int i = 0; i < S->n; i++) for (int c = 0; c < NTG; c++) nfib += S->src[i].tgt_fib[c] != nullptr;
        if (nfib) {   /* "fibre" targets (fiberraster.h): the planes' stamp and combine on --onfly-gpu, buffers for the window's box reserved now */
            const int og = opt_atoi("--fibre-gpu", opt(argc, argv, "--fibre-gpu", opt(argc, argv, "--onfly-gpu", "0"))), e = P + 64;   /* (the run's window: was a second --P read with default 64, 128^3 buffers for 512^3 windows when --P was omitted; mini audit opts 1) */   /* (--fibre-gpu: another card than the phase's, e.g. the split's second) */
            const int fg = fiber_onfly_config(og, e);
            if (fg < 0) { fprintf(stderr, "train: --onfly-gpu %d: no GPU fibre planes (or the reserve failed)\n", og); return 1; }
            if (fg) fprintf(stderr, "train: on-the-fly fibre planes (%d targets) on GPU %d, buffers for %d^3 boxes\n", nfib, og, e);
            else fprintf(stderr, "train: on-the-fly fibre planes (%d targets) on the CPU\n", nfib); ONFLY_MEM("the fibre planes");
        }
        mesh_codes_gpu_config(opt_atoi("--onfly-gpu", opt(argc, argv, "--onfly-gpu", "0")));   /* the mesh codes stamp ("onfly": {"meshes"}) on the same device (-1 the CPU) */
        int nink = 0; for (int i = 0; i < S->n; i++) for (int c = 0; c < NTG; c++) nink += S->src[i].ink_fly[c] != nullptr;
        if (nink) {   /* "onfly" ink targets (inksplat.h inkfly_open): face + splat of a cold chunk on --onfly-gpu (per sampler thread a stream; -1 the CPU) */
            const int og = opt_atoi("--ink-gpu", opt(argc, argv, "--ink-gpu", opt(argc, argv, "--onfly-gpu", "0"))); inkfly_gpu_config(og); g_ink_dev = og;   /* (--ink-gpu: as --fibre-gpu) */
            fprintf(stderr, "train: on-the-fly ink targets (%d) computed on %s %d (cached per 128^3 chunk: memory + %s)\n", nink, og >= 0 ? "GPU" : "CPU", og,
                    dcache_default_dir() ? dcache_default_dir() : "no disk cache"); ONFLY_MEM("the ink targets");
        }
    }
    for (int i = 0; g_restore && i < S->n; i++) if (!S->src[i].srp != !g_rpairs) { fprintf(stderr, "--task restore: %s: \"sr_pair\" sources need --sr-pairs 1 and --sr-pairs 1 needs them all\n", S->src[i].name); return 2; }
    if (g_far_w > 0.f) {   /* --distill-far: needs the unwrap2 winding labels (whole-window loss path), one GPU, 16 / 32 / 64 / 8 channels */
        if (!g_distill || !g_unwrap2 || B != 1 || g_distill > POT_MAXD || g_far_h > POT_MAXH || g_far_n < 16 || g_far_n > 65536 || !(g_far_dmax > g_far_dmin) || g_far_dmin < 1.f) {
            fprintf(stderr, "--distill-far W: needs --distill C (C <= %d) or --pot-w on --task unwrap2 (--B 1), --far-n 16..65536, 1 <= --far-dmin < --far-dmax, --far-h <= %d\n", POT_MAXD, POT_MAXH); return 2; }
        if (ng > 1) { fprintf(stderr, "--distill-far: one GPU (the host pair head is per device)\n"); return 2; }
        fprintf(stderr, "distill-far: weight %g, pairs of <= %d anchors %g-%g voxels apart (<= %d pairs), head %d x %d, lr %g\n", g_far_w, g_far_n, g_far_dmin, g_far_dmax, g_far_pairs, g_distill, g_far_h, g_far_lr);
    }
    if (g_nce_w > 0.f) {   /* --distill-nce: the head's cells over the unwrap2 winding labels (whole-window loss path, B 1, the voxel net) */
        if (!g_distill || !g_unwrap2 || B != 1 || g_lat) { fprintf(stderr, "--distill-nce W: needs --distill 8 / 16 / 32 / 64 on --task unwrap2 (the voxel net, --B 1, whole-window loss)\n"); return 2; }
        if (g_distill != 8 && g_distill != 16 && g_distill != 32 && g_distill != 64) { fprintf(stderr, "--distill-nce: the head has 8, 16, 32 or 64 channels\n"); return 2; }
        if (g_nce_n < 16 || g_nce_n > 65536 || !(g_nce_tau > 0.f)) { fprintf(stderr, "--nce-n 16..65536, --nce-tau > 0\n"); return 2; }
        fprintf(stderr, "distill-nce: SupCon weight %g on the head's cells (<= %d anchors, tau %g, adjacent turns within %g voxels x%g, pairs within %g voxels)\n", g_nce_w, g_nce_n, g_nce_tau, g_nce_hr, g_nce_hw, g_nce_pr);
    }
    g_wpt_cap = (g_far_w > 0.f || g_nce_w > 0.f) ? (g_far_w > 0.f && g_far_n > g_nce_n ? g_far_n : g_nce_n) : 0;
    if (g_wpt_cap) {   /* --distill-nce / --distill-far: which sources carry the GT winding points ("wpts": mesh codes of the phase onfly) */
        int nw = 0; for (int i = 0; i < S->n; i++) nw += S->src[i].nwc > 0;
        if (!nw) { fprintf(stderr, "--distill-nce / --distill-far: no source has \"wpts\" (a phase \"onfly\" source with {\"wpts\": {\"set\": K}}: the mesh codes of its set K)\n"); return 2; }
        fprintf(stderr, "distill: %d of %d sources carry GT winding points (<= %d per window, through the symmetry and the warp; crushed / torn / re-bent windows have none)\n", nw, S->n, g_wpt_cap);
    }
    if (g_distill && !g_pot_only) {   /* --distill: which sources have feature targets, and whether their groups open with the head's channel count */
        int ns = 0, bad = 0;
        for (int i = 0; i < S->n; i++) {
            const source *s = &S->src[i]; int ok = 0;
            for (int k = 0; k < s->nemb; k++) {
                emb e; if (emb_open(&e, s->emb_grp[k], s->emb_name)) { fprintf(stderr, "distill: %s: %s/%s does not open (no targets from it)\n", s->name, s->emb_grp[k], s->emb_name); continue; }
                if (e.a.C != g_distill || e.a.dt != 0) { fprintf(stderr, "distill: %s: %s/%s: %d channels / dtype %d, the head %d int8\n", s->name, s->emb_grp[k], s->emb_name, e.a.C, e.a.dt, g_distill); bad++; }
                else ok++;
                emb_close(&e);
            }
            ns += ok > 0;
            if (s->nemb) fprintf(stderr, "distill: %s: %d of %d \"emb\" groups (%s, level %d)\n", s->name, ok, s->nemb, s->emb_name, s->emb_level);
            if (s->nemb && g_distill_pap > 0) { if (s->pap_level > 0) fprintf(stderr, "distill: %s: targets on cells >= %.0f%% papyrus (CT >= %d)\n", s->name, 100. * g_distill_pap, s->pap_level);
                                                else fprintf(stderr, "distill: WARNING: %s: no \"papyrus\" / \"iso\" level: its targets are not gated\n", s->name); }
        }
        if (bad || !ns) { fprintf(stderr, "distill: %s\n", bad ? "groups with the wrong channel count / type" : "no source has an \"emb\" group that opens"); return 2; }
    }
    for (int i = 0; i < S->n; i++) {   /* --heads: every source's head exists; sources naming heads need --heads */
        const int h = S->src[i].head;
        if (h && (!g_heads || h >= g_heads)) { fprintf(stderr, "sources: %s trains head %d; train --heads %d or more\n", S->src[i].name, h, h + 1); return 2; }
    }
    if (g_heads) {
        for (int h = 0; h < g_heads; h++) {
            fprintf(stderr, "head %d (channel %d):", h, h ? 1 + h : 0); int k = 0;
            for (int i = 0; i < S->n; i++) if (S->src[i].head == h) { fprintf(stderr, " %s", S->src[i].name); k++; }
            fprintf(stderr, "%s\n", k ? "" : " no source (untrained)");
        }
    }
    if (!getenv("UFSM_STORE_NOCACHE")) setenv("UFSM_STORE_NOCACHE", "1", 1);   /* the loader's reads leave no page cache (UFSM_STORE_NOCACHE=0 keeps it): its hit
        rate is ~0 (2026-11-09 production: rchar 176 GB, read_bytes 190 GB in 40 min) while every cached page charged to the run's cgroup at its cap
        meant a direct reclaim in a reading worker (pgscan_direct ~15k pages/s per run) */
    sample_cfg sc = sample_cfg_default();
    sc.P = P; sc.Pz = g_Pz != P ? g_Pz : 0; sc.B = B; sc.nworkers = workers; sc.nbuf = opt_atoi("--sampler-slots", opt(argc, argv, "--sampler-slots", "0")) > 0 ? opt_atoi("--sampler-slots", opt(argc, argv, "--sampler-slots", "0")) : 4 * ng + 2;   /* batches in flight (each worker fills one; pinned memory per slot) */ sc.seed = seed; sc.xfmt = g_xfmt;
    sc.echo_max = opt_atoi("--echo-max", opt(argc, argv, "--echo-max", "0"));   /* --echo-max M: adaptive echoing, a step that would wait for data redraws a recent window (sample.h) */
    sc.snap_jitter = opt_atoi("--snap-jitter", opt(argc, argv, "--snap-jitter", "0")); sc.edge_boost = opt_atoi("--edge-boost", opt(argc, argv, "--edge-boost", "0")); sc.vox_cap = (float)opt_atof("--vox-cap", opt(argc, argv, "--vox-cap", "0"));
    sc.focus_w = (float)opt_atof("--focus-w", opt(argc, argv, "--focus-w", "0")); sc.stick = opt_atoi("--stick-src", opt(argc, argv, "--stick-src", "0"));
    sc.hard_frac = (float)opt_atof("--hard-frac", opt(argc, argv, "--hard-frac", "0"));   /* (hardspot: > 0 overrides the sources' "hard" frac, < 0 off) */
    if (sc.snap_jitter || sc.edge_boost || sc.vox_cap > 0 || sc.focus_w > 0 || sc.stick) fprintf(stderr, "sampler balance: snap-jitter %d, edge-boost %d, vox-cap %g, focus-w %g, stick-src %d\n", sc.snap_jitter, sc.edge_boost, sc.vox_cap, sc.focus_w, sc.stick);
    sc.echo_keep = split ? 1 : ng;   /* (the windows a step takes; sampler_start holds 2 per window as echo candidates only when the slots spare them) */
    const int ngh = split ? 1 : ng;   /* (batches the trainer holds: one per GPU; --split z: one window on both, 2026-11-14) */
    if (workers > sc.nbuf - ngh)   /* a worker fills a slot of its own and the trainer holds about one per GPU: workers beyond the free slots wait, and each
                                     holds its window scratch (5 bytes per voxel; P 640, 2026-11-09: 4 workers 3 slots 46% wait, 8 workers 3 slots 38%, 4 workers 5 slots 0%) */
        fprintf(stderr, "sampler: %d workers but %d slots: at most %d windows are built at once (--sampler-slots %d to use every worker)\n", workers, sc.nbuf, sc.nbuf - ngh > 1 ? sc.nbuf - ngh : 1, workers + 2 * ngh);
    g_axr = unet_cfg_axis(&cfg); sc.axis_rec = g_axr ? g_hdiv * (g_lat ? g_lat : 1) : 0;   /* the scroll axis per window; div = window voxels per network voxel (2026-11-15: under --lat 4 it was 1, so every record (P planes) missed the 4^3-cell grid (P / 4) and the scroll PE fell back to grid-index positions in training (try6 silently, try7 with the warning) while predict used the axis) */
    if (g_axr && split && !g_split_top) { fprintf(stderr, "--attn-axis radial / --attn-pe scroll / --attn-deform-init normal: not with --split z (but --split-top: the attention stage sees the whole window)\n"); return 2; }
    if (g_axr && !cfg.attn_deform) fprintf(stderr, "attention: %s, %s positions around each window's scroll axis\n", cfg.attn_axis ? "radial (along the rays from the axis)" : "full", cfg.attn_pe == 3 ? "scroll RoPE" : "grid");
    if (g_axr && cfg.attn_deform) fprintf(stderr, "attention: deformable offsets in each token's normal / tangent / axis frame around the window's scroll axis\n");
    sc.scan_norm = cfg.scan_norm;   /* --scan-norm (a resume: the checkpoint's) */
    sc.deterministic = opt_atoi("--det", opt(argc, argv, "--det", "0"));   /* same batches for the same seed regardless of thread timing (paired comparisons; off: a slow worker can stall the ring) */
    /* (--det 1 fixes the batches and the seeds, not the last float bit: the bias and weight gradients are summed across blocks with
       atomicAdd (lp_f4wgrad.cuh, lp_f8wgrad.cuh, lp_s2.cu, lp_mx_conv1.cu, lp_mx_gnbwd.cu), so ~300 of 12.6 M parameters differ by one
       unit after the first update. The fp4 weight quantisation hides that until a weight crosses a boundary: runs print the same lines
       for some tens of steps, then split into a few outcomes. UFSM_DET_TRACE=1 shows the per-step hashes. DESIGN.md, 2026-11-10) */
    g_mem = cfg.attn_blocks > 0 && cfg.attn_mem > 0;   /* window memory tokens, trained along window chains */
    g_view = cfg.attn_blocks > 0 ? cfg.view_P : 0; sc.view_P = g_view;   /* scan fusion: the sampler's view crops */
    if (cfg.view_P && (cfg.attn_blocks <= 0 || cfg.attn_axis || split || g_restore || cfg.view_patch <= 0 || cfg.view_P % cfg.view_patch || cfg.view_P & 1)) {
        fprintf(stderr, "--view-P: needs --attn-blocks, full attention, no --split / restore, an even size that --view-patch divides\n"); return 2; }
    if (g_view) { int nv = 0; for (int i = 0; i < S->n; i++) nv += S->src[i].view; fprintf(stderr, "attention: scan fusion: %d^3 view crops, %d^3 patches -> %d view rows per window; %d of %d sources with a view\n", cfg.view_P, cfg.view_patch, (cfg.view_P / cfg.view_patch) * (cfg.view_P / cfg.view_patch) * (cfg.view_P / cfg.view_patch), nv, S->n); }
    sc.chain_p = (float)opt_atof("--chain-p", opt(argc, argv, "--chain-p", "0")); sc.chain_len = opt_atoi("--chain-len", opt(argc, argv, "--chain-len", "8")); sc.chain_step = (float)opt_atof("--chain-step", opt(argc, argv, "--chain-step", "0.5"));
    if (cfg.attn_deform > 0) {
        if (cfg.attn_blocks <= 0 || split) { fprintf(stderr, "--attn-deform: needs --attn-blocks, no --split\n"); return 2; }
        fprintf(stderr, "attention: deformable, %d points per head on each of %d levels%s, %s offsets\n", cfg.attn_deform, cfg.attn_dlev + cfg.attn_dco,
                cfg.attn_dco ? " (incl. the 2x pooled coarse level)" : "", cfg.attn_dinit ? "normal-frame" : "grid");
    }
    if (cfg.attn_mem > 0 && (cfg.attn_blocks <= 0 || cfg.attn_axis)) { fprintf(stderr, "--attn-mem: needs --attn-blocks and full attention\n"); return 2; }
    if (sc.chain_p > 0 && (!g_mem || sc.deterministic || split || sc.chain_len < 2 || !(sc.chain_step > 0))) { fprintf(stderr, "--chain-p: needs --attn-mem, --det 0, no --split, --chain-len >= 2, --chain-step > 0\n"); return 2; }
    if (g_mem) fprintf(stderr, "attention: %d window memory tokens; window chains: %s\n", cfg.attn_mem, sc.chain_p > 0 ? "on" : "off (--chain-p 0: the memory input stays zero)");
    if (noaug) sc.augment = 0;
    if (opt_atoi("--rotonly", opt(argc, argv, "--rotonly", "0"))) sc.augment = 2;   /* proper rotations only (no reflections) */
    if (opt_atoi("--zfix", opt(argc, argv, "--zfix", "0"))) sc.augment = 3;      /* diagnostic: symmetries that keep the z axis */
    if (opt_atoi("--intonly", opt(argc, argv, "--intonly", "0"))) sc.augment = 4;   /* diagnostic: intensity jitter, no symmetry */
    sc.aux = g_xc == 5; sc.cond = g_cond; sc.cond_outside = g_cond_outside; sc.pap_head = g_pap_head ? &g_paph : nullptr;
    if (sc.aux) {   /* the device-built aux channel's coarse box (sample_aux_nc): sized for the finest window / aux grid ratio any source can draw
                       (--aux-fmin F caps it: windows needing a bigger box get aux 0 with a DEFAULTED line) */
        int fmin = 1 << 20;
        for (int k = 0; k < S->n; k++) { const source *s = &S->src[k]; if (!s->aux) continue;
            const int lmax = s->max_level >= 0 && s->max_level < s->aux_level ? s->max_level : s->aux_level, f = 1 << (s->aux_level - lmax); if (f < fmin) fmin = f; }
        const int fo = opt_atoi("--aux-fmin", opt(argc, argv, "--aux-fmin", "0")); if (fo > 0) fmin = fo;
        if (fmin > (1 << 10)) fmin = 1;
        sc.aux_nc = sample_aux_nc(P, fmin);
        sc.aux_drop = (float)opt_atof("--aux-drop", opt(argc, argv, "--aux-drop", "0"));   /* (the device path only) */
        if (!(sc.aux_drop >= 0.f && sc.aux_drop <= 1.f)) { fprintf(stderr, "--aux-drop: 0 .. 1\n"); return 2; }
    }
    sc.band = g_aff; sc.side = g_side; sc.pmask = g_unwrap;   /* unwrap: the phase only (band codes per window, or the stored phase) */ sc.side_air = opt_atoi("--side-air", opt(argc, argv, "--side-air", "0"));
    sc.strict_sources = opt_atoi("--strict-sources", opt(argc, argv, "--strict-sources", "0"));
    sc.edge_spread = opt_atoi("--edge-spread", opt(argc, argv, "--edge-spread", "0"));
    {   /* --empty-keep P (default the sampler's 0.2) / --min-fg F (0.3; restore 0.5): the empty-target and material rejections as flags (data audit
           lower: 80 % of an ink- / fibre-only source's no-positive windows are dropped, the hard negatives ink calibration wants) */
        const char *ek = opt(argc, argv, "--empty-keep", nullptr), *mf = opt(argc, argv, "--min-fg", nullptr);
        if (ek) sc.empty_keep = atof(ek);
        /* --ink-pos-frac F (2026-11-20): onfly ink sources draw a window around a positive-label cell with p F, else around any supervised cell,
           and drop none (was: ~97 % of draws without an ink positive, 4 of 5 of them dropped after the CT read: 78-84 % of all draws wasted;
           default 0.5 (lead: even positive windows are 92-97 % non-ink voxels; positives are the scarce part); 0.15 keeps the old kept mix,
           ~13 % positive windows; < 0: the old empty_keep draw */
        sc.ink_pos_frac = opt_atof("--ink-pos-frac", opt(argc, argv, "--ink-pos-frac", "0.5"));
        if (!(sc.ink_pos_frac <= 1)) { fprintf(stderr, "train: --ink-pos-frac <= 1 (< 0: off)\n"); return 2; }
        if (mf && !g_restore) sc.min_fg = atof(mf);
        if (!(sc.empty_keep >= 0 && sc.empty_keep <= 1) || !(sc.min_fg >= 0 && sc.min_fg <= 1)) { fprintf(stderr, "train: --empty-keep / --min-fg in [0, 1]\n"); return 2; }
    }   /* (data audit lower: edge windows spread instead of clamped; recipe, off by default) */
    g_outward_warn = opt_atof("--outward-warn", opt(argc, argv, "--outward-warn", "0.9"));
    g_reject_warn = opt_atof("--reject-warn", opt(argc, argv, "--reject-warn", "100"));   /* the draws line's per-source drops per new window above which it warns */   /* 1: a weighted source the sampler cannot draw is fatal (launchers: on) */
    sc.ink_mil = g_mil; sc.mil_mode = g_isf ? 2 : g_mil_mode; sc.mil_stride = g_mil_stride; sc.mil_max = g_isf ? 0 : g_mil_max;   /* (--ink-surf: every pixel's ray, the faceless flagged, uncapped: the patch needs the whole grid; mil_take hands the MIL its own subset) */
    sc.mil_R = g_mil_R; sc.mil_r_um = g_mil_r_um;   /* --ink-mil: the windows' rays (batch.mil) */
    if (g_isf && !g_lsplit) { sc.isf_hp = g_isf_P; sc.isf_step = g_isf_step; sc.isf_pvox = g_isf_pvox; }   /* (mil_take's isf_win_build: D g_Pz, H = W = P; a split window's halves are other boxes) */
    sc.ink_plane = IPLANE;   /* --ink-head: the sources' "ink" targets on their own plane (batch.ink); --rv: the papyrus plane there */
    sc.ink_fib = g_aux_of[AUX_FIB] == 0; sc.fib_sheet = g_fibn && !g_ink2;   /* --fib-normal-lambda: the "fibre" target, else (no ink head) the "sheet" / "ink" one */
    sc.aux_n = g_naux > 1 ? g_naux - 1 : 0;
    { static const int slot[AUX_N] = {CH_SHEET, CH_SHEET, CH_FIB, CH_FIBH, CH_FIBV}; for (int j = 1; j < g_naux; j++) sc.aux_ch[j - 1] = slot[g_aux_role[j]];
      if (g_naux && g_aux_role[0] >= AUX_FIBH) sc.ink_ch = slot[g_aux_role[0]]; }   /* (plane 0 = the fibre H plane: fibre head alone) */   /* the registry's extra planes (batch.aux) */
    sc.rv_iso = g_rv ? opt_atoi("--rv-iso", opt(argc, argv, "--rv-iso", "60")) : 0;
    sc.wind4 = g_unwrap2; sc.wind4_step = opt_atoi("--wind4-step", opt(argc, argv, "--wind4-step", "80")); sc.wind4_min = opt_atoi("--wind4-min", opt(argc, argv, "--wind4-min", "512"));   /* unwrap2: band_wind4's join limit (phase codes) and smallest component */
    sc.wpt_n = g_wpt_cap; sc.emb_ch = g_distill; sc.emb_div = g_distill_div; sc.emb_pap = g_distill_pap;   /* --distill: the feature targets per head cell */
    sc.cnd_div = g_cnd ? 8 : 0; sc.cnd_drop = g_cnd_drop;   /* --cond-fields */
    { const int t = opt_atoi("--wind4-tile", opt(argc, argv, "--wind4-tile", "64")); sc.wind4_tile = t > 0 ? t : -1; }   /* unwrap2: one gauge per tile of T voxels (>= P / 6), 0 = per window */
    {   /* --holdout-mode mask (default): a training window over a held-out box keeps its surroundings, every label unknown in the box +
           --holdout-guard voxels of its level (16); reject: redrawn (before 2026-11-11: coarse windows and wbench-dense scrolls almost never drew) */
        const char *hm = opt(argc, argv, "--holdout-mode", "mask");
        if (strcmp(hm, "mask") && strcmp(hm, "reject")) { fprintf(stderr, "train: --holdout-mode is mask or reject\n"); return 1; }
        sc.holdout_reject = !strcmp(hm, "reject"); sc.holdout_guard = opt_atoi("--holdout-guard", opt(argc, argv, "--holdout-guard", "16"));
    }
    sc.min_phase = opt_atof("--min-phase", opt(argc, argv, "--min-phase", g_unwrap2 ? "0.001" : "0"));   /* side 2: windows with less known phase than this fraction are redrawn (unwrap2: 0.1%: band / phase-only sources draw anywhere) */
    if (!(sc.min_phase >= 0 && sc.min_phase < 1) || (sc.min_phase > 0 && g_side != 2)) { fprintf(stderr, "--min-phase: 0 .. 1, with the phase head (task unwrap / unwrap2)\n"); return 2; }
    if (g_unwrap2 && (sc.wind4_step < 1 || sc.wind4_step > 125 || sc.wind4_min < 1)) { fprintf(stderr, "--wind4-step 1..125 (phase codes, 252 per turn), --wind4-min >= 1\n"); return 2; }
    sc.papyrus = g_papyrus ? &g_pap : nullptr;
    sc.restore = g_restore ? 1 + g_rpairs : 0; if (g_restore) sc.min_fg = optd(argc, argv, "--min-fg", 0.5);
    sc.shell = opt_atoi("--shell", opt(argc, argv, "--shell", "0"));   /* background within R level-0 voxels of a label ignored */
    sc.iso = opt_atoi("--iso", opt(argc, argv, "--iso", "0"));          /* void cutoff of sources without "iso" */
    sc.iso_void = opt_atoi("--iso-void", opt(argc, argv, "--iso-void", "0")); sc.iso_pap = opt_atoi("--iso-pap", opt(argc, argv, "--iso-pap", "2")); sc.iso_lift = opt_atoi("--iso-lift", opt(argc, argv, "--iso-lift", "0"));
    if (sc.iso < 0 || sc.iso > 255 || sc.iso_pap < 0 || sc.iso_pap > 84 || sc.iso_lift < 0 || sc.iso_lift > 84) { fprintf(stderr, "--iso 0..255, --iso-pap / --iso-lift 0..84\n"); return 2; }
    if (sc.iso_void || sc.iso_lift) {
        int any = sc.iso > 0; for (int i = 0; i < S->n; i++) any |= S->src[i].iso > 0;
        if (!any) { fprintf(stderr, "--iso-void / --iso-lift: no void cutoff (sources \"iso\" or --iso T)\n"); return 2; }
        fprintf(stderr, "void cutoff: the sources' \"iso\", else %d (papyrus = CT >= the cutoff)\n", sc.iso);
        if (sc.iso_void) fprintf(stderr, "  void rule: 0 < CT < cutoff and > %d voxels from papyrus -> background everywhere (CT 0 stays ignored)\n", sc.iso_pap);
        if (sc.iso_lift) fprintf(stderr, "  lift rule: label voxels with no papyrus within %d voxels -> ignored\n", sc.iso_lift);
    }
    sc.dist_sigma = (float)opt_atof("--dist-head", opt(argc, argv, "--dist-head", "0"));   /* channel 1: a distance ridge of channel 0 (sigma, --soft-unit) */
    if (sc.shell < 0 || sc.shell > 84 || !(sc.dist_sigma >= 0.f)) { fprintf(stderr, "--shell 0..84, --dist-head >= 0\n"); return 2; }
    sc.phase_dense = opt_atoi("--phase-dense", opt(argc, argv, "--phase-dense", "0"));   /* side 2: weigh windings closer than this (label voxels) up */
    if (sc.phase_dense && g_side != 2) { fprintf(stderr, "--phase-dense needs --side 2\n"); return 2; }
    if (sc.phase_dense) fprintf(stderr, "phase: windings wider than %d label voxels supervised at a rate dense / spacing\n", sc.phase_dense);
    /* --phase-near-um X: the stored phase supervised only within X um of a labelled wrap voxel (sample.h phase_near_um): the phase
       raster interpolates between published wraps, wrongly across a missing one (on a Paris4 strip 82% of the phase target is
       interpolated; the network's phase is grossly off in 20% of the cells on labelled wraps, 30% between them) */
    sc.phase_near_um = (float)opt_atof("--phase-near-um", opt(argc, argv, "--phase-near-um", "0"));
    if (sc.phase_near_um < 0 || (sc.phase_near_um > 0 && g_side != 2)) { fprintf(stderr, "--phase-near-um: >= 0, task unwrap (the phase)\n"); return 2; }
    if (sc.phase_near_um > 0) fprintf(stderr, "phase: supervised within %g um of a labelled wrap voxel\n", sc.phase_near_um);
    /* --aug all|none: the augmentation preset (sample.c sample_aug_preset); the flags below override its fields. Default "all" for the
       dense-target tasks on cube windows (every scanner op, continuous geometry, zoom in / out, axis jitter: training for other scrolls,
       scanners and damage), "none" (symmetries + intensity jitter, the recipe before 2026-10-16) for the other tasks and for slabs.
       --aug-p-scale X multiplies every op probability of the preset (an A/B dial); resume an older run with --aug none to keep its data */
    const int dense_task = !g_sheet && !g_papyrus && !g_aff && !g_side && !g_cond && !g_unwrap && g_xc == 4 && g_Pz == P;
    g_aug_name = opt(argc, argv, "--aug", dense_task ? "all" : "none");
    if (sample_aug_preset(&sc, g_aug_name)) { fprintf(stderr, "--aug: all | none\n"); return 2; }
    if (!dense_task && !strcmp(g_aug_name, "all")) { fprintf(stderr, "--aug all: the dense-target tasks on cube windows only\n"); return 2; }
    {
        const float ps = (float)opt_atof("--aug-p-scale", opt(argc, argv, "--aug-p-scale", "1"));
        if (!(ps >= 0 && ps <= 4)) { fprintf(stderr, "--aug-p-scale: 0..4\n"); return 2; }
        for (int i = 0; i < SA_N; i++) sc.scan.p[i] = fminf(1, sc.scan.p[i] * ps);
        sc.rotate_p = fminf(1, sc.rotate_p * ps); sc.elastic_p = fminf(1, sc.elastic_p * ps); sc.zoom_p = fminf(1, sc.zoom_p * ps);
        sc.zoom_out_p = fminf(1, sc.zoom_out_p * ps); sc.affine_p = fminf(1, sc.affine_p * ps); sc.axis_jitter_p = fminf(1, sc.axis_jitter_p * ps);
    }
    sc.ct_augment = (int)optd(argc, argv, "--ct-aug", sc.ct_augment);
    sc.symmetry_p = (float)opt_atof("--symmetry-p", opt(argc, argv, "--symmetry-p", "1"));
    sc.axis_jitter = (float)optd(argc, argv, "--axis-jitter", sc.axis_jitter);
    /* --axis-jitter-p P (default 0.1), --axis-jitter-deg D (default 2): how often the axis moves and the cap on the radial input's
       direction change; an estimated umbilicus on another scroll is off by ~1-3 mm (on block B, 3 mm costs phase confidence .65 -> .58) */
    sc.ink_radial_drop = (float)optd(argc, argv, "--ink-radial-drop", 0);   /* (P: ink-source windows without radial channels) */
    sc.axis_jitter_p = (float)optd(argc, argv, "--axis-jitter-p", sc.axis_jitter_p); sc.axis_jitter_deg = (float)optd(argc, argv, "--axis-jitter-deg", sc.axis_jitter_deg);
    sc.geometry_augment = (int)optd(argc,argv,"--geometry-aug",sc.geometry_augment);
    sc.rotate_degrees=(float)optd(argc,argv,"--rotate-deg",sc.rotate_degrees);
    sc.rotate_p=(float)optd(argc,argv,"--rotate-p",sc.rotate_p);
    sc.elastic=(float)optd(argc,argv,"--elastic",sc.elastic);
    sc.elastic_p=(float)optd(argc,argv,"--elastic-p",sc.elastic_p);
    sc.zoom_min=(float)optd(argc,argv,"--zoom-min",sc.zoom_min);   /* zoom-in down to this scale (needs --geometry-aug 1) */
    sc.zoom_p=(float)optd(argc,argv,"--zoom-p",sc.zoom_p);
    sc.zoom_max=(float)optd(argc,argv,"--zoom-max",sc.zoom_max);   /* zoom-out up to this factor (1..2: the next coarser level, needs --geometry-aug 1) */
    sc.zoom_out_p=(float)optd(argc,argv,"--zoom-out-p",sc.zoom_out_p);
    sc.label_morph=(float)atof(opt(argc,argv,"--label-morph","0"));
    sc.label_morph_p=(float)atof(opt(argc,argv,"--label-morph-p","0.2"));
    sc.scan.strength=(float)optd(argc,argv,"--aug-strength",sc.scan.strength);
    sc.scan.drop_ignore=(int)optd(argc,argv,"--aug-drop-ignore",sc.scan.drop_ignore);
    {
        const char *all=opt(argc,argv,"--aug-p",nullptr);   /* every op at this probability (overrides the preset's) */
        for (int i=0;i<SA_N;i++) { char f[48]; snprintf(f,sizeof f,"--aug-%s-p",scan_aug_names[i]); sc.scan.p[i]=(float)optd(argc,argv,f,all?atof(all):sc.scan.p[i]); }
        for (int i=0;i<SA_N;i++) { char f[48]; snprintf(f,sizeof f,"--aug-%s-s",scan_aug_names[i]); sc.scan.s[i]=(float)atof(opt(argc,argv,f,"0")); }   /* per-op strength (0: --aug-strength) */
        const char *hf=opt(argc,argv,"--aug-hist",nullptr);   /* target histograms for the hist op (ufsm ct-hist) */
        if (hf && scan_aug_load_hist(hf,&sc.scan)) { fprintf(stderr,"--aug-hist: cannot read %s\n",hf); return 2; }
        if (hf && !strcmp(g_aug_name,"all") && !all && !opt(argc,argv,"--aug-hist-p",nullptr)) sc.scan.p[SA_HIST]=.15f;   /* the preset's, when targets are given */
        if (sc.scan.p[SA_HIST]>0 && !sc.scan.nhist) { fprintf(stderr,"--aug-hist-p needs --aug-hist FILE\n"); return 2; }
        for (int i=0;i<SA_N;i++) if (!isfinite(sc.scan.s[i]) || sc.scan.s[i]<0 || sc.scan.s[i]>3) { fprintf(stderr,"--aug-%s-s: 0..3\n",scan_aug_names[i]); return 2; }
        /* --aug-fourier-p P --aug-fourier-cut C (inkaug 11-27, scan_augment.h SA_FOURIER): the 3-D DFT amplitude below C cycles per voxel
           scaled at random, phase and the band above C kept; the device runs it (the CPU op is the test reference: P^3 K double MACs) */
        sc.scan.fourier_cut=(float)opt_atof("--aug-fourier-cut",opt(argc,argv,"--aug-fourier-cut","0.03"));
        if (!(sc.scan.fourier_cut>0 && sc.scan.fourier_cut<.25f)) { fprintf(stderr,"--aug-fourier-cut: cycles per voxel in (0, 0.25)\n"); return 2; }
        if (sc.scan.p[SA_FOURIER]>0) {
            const double cI=sc.scan.fourier_cut*(double)sc.P;
            if (cI<1) { fprintf(stderr,"--aug-fourier-cut %g at P %d: no frequency below the cut (cut P >= 1)\n",sc.scan.fourier_cut,sc.P); return 2; }
            if (cI>SA_FOURIER_KMAX+1) UFSM_DEFAULTED("--aug-fourier-cut %g at P %d: the band capped at %d cycles per window (%.4f cycles per voxel)",sc.scan.fourier_cut,sc.P,SA_FOURIER_KMAX+1,(SA_FOURIER_KMAX+1.0)/sc.P);
            const int K=(int)floor(fmin(cI,SA_FOURIER_KMAX+1.0))<SA_FOURIER_KMAX?(int)floor(fmin(cI,SA_FOURIER_KMAX+1.0)):SA_FOURIER_KMAX;
            nn_aug_fourier_reserve(sc.P,K);
            fprintf(stderr,"aug: fourier p %.3g, the amplitude below %.4f cycles per voxel (%d of %d per axis), phase kept\n",sc.scan.p[SA_FOURIER],sc.scan.fourier_cut,K,sc.P);
        }
    }
    sc.affine_p=(float)optd(argc,argv,"--aug-affine-p",sc.affine_p);
    sc.affine_aniso=(float)optd(argc,argv,"--aug-aniso",sc.affine_aniso);
    sc.affine_shear=(float)optd(argc,argv,"--aug-shear",sc.affine_shear);
    {
        int bad=!isfinite(sc.scan.strength) || sc.scan.strength<0 || sc.scan.strength>2 || sc.scan.drop_ignore<0 || sc.scan.drop_ignore>1 ||
                !isfinite(sc.affine_p) || sc.affine_p<0 || sc.affine_p>1 || !isfinite(sc.affine_aniso) || sc.affine_aniso<0 || sc.affine_aniso>.3f ||
                !isfinite(sc.affine_shear) || sc.affine_shear<0 || sc.affine_shear>.2f || (sc.affine_p>0 && !sc.geometry_augment);
        for (int i=0;i<SA_N;i++) bad|=!isfinite(sc.scan.p[i]) || sc.scan.p[i]<0 || sc.scan.p[i]>1;
        if (bad) { fprintf(stderr,"invalid scanner/affine augmentation bounds (--aug-affine-p needs --geometry-aug 1)\n"); return 2; }
    }
    if (crush_cfg_parse(&sc.crush,argc,argv)) return 2;
    if (sc.crush.p>0) {
        if (!sc.geometry_augment || noaug) { fprintf(stderr,"--aug-crush needs --geometry-aug 1 (and augmentation on)\n"); return 2; }
        crush_cfg_print(&sc.crush);
    }
    sc.xscan_p = (float)opt_atof("--aug-xscan", opt(argc, argv, "--aug-xscan", "0"));
    if (!(sc.xscan_p >= 0 && sc.xscan_p <= 1)) { fprintf(stderr, "--aug-xscan: a probability 0 .. 1\n"); return 2; }
    if (sc.xscan_p > 0 && noaug) { fprintf(stderr, "--aug-xscan needs augmentation on\n"); return 2; }
    sc.tear_p = (float)opt_atof("--aug-tear", opt(argc, argv, "--aug-tear", "0")); sc.tear_um = (float)opt_atof("--aug-tear-um", opt(argc, argv, "--aug-tear-um", "480"));
    if (!(sc.tear_p >= 0 && sc.tear_p <= 1) || !(sc.tear_um > 0)) { fprintf(stderr, "--aug-tear: a probability 0 .. 1, --aug-tear-um > 0\n"); return 2; }
    if (sc.tear_p > 0 && noaug) { fprintf(stderr, "--aug-tear needs augmentation on\n"); return 2; }
    sc.delam_p = (float)opt_atof("--aug-delam", opt(argc, argv, "--aug-delam", "0")); sc.delam_hole = (float)opt_atof("--aug-delam-hole", opt(argc, argv, "--aug-delam-hole", "0.5"));
    if (!(sc.delam_p >= 0 && sc.delam_p <= 1) || !(sc.delam_hole >= 0 && sc.delam_hole <= 1)) { fprintf(stderr, "--aug-delam / --aug-delam-hole: probabilities 0 .. 1\n"); return 2; }
    if (sc.delam_p > 0 && noaug) { fprintf(stderr, "--aug-delam needs augmentation on\n"); return 2; }
    sc.incl_p = (float)opt_atof("--aug-inclusions", opt(argc, argv, "--aug-inclusions", "0"));
    if (!(sc.incl_p >= 0 && sc.incl_p <= 1)) { fprintf(stderr, "--aug-inclusions: a probability 0 .. 1\n"); return 2; }
    if (sc.incl_p > 0 && noaug) { fprintf(stderr, "--aug-inclusions needs augmentation on\n"); return 2; }
    sc.curv_p = (float)opt_atof("--aug-curv", opt(argc, argv, "--aug-curv", "0"));
    if (!(sc.curv_p >= 0 && sc.curv_p <= 1)) { fprintf(stderr, "--aug-curv: a probability 0 .. 1\n"); return 2; }
    if (sc.curv_p > 0 && noaug) { fprintf(stderr, "--aug-curv needs augmentation on\n"); return 2; }
    sc.density_p = (float)opt_atof("--aug-sheet-density", opt(argc, argv, "--aug-sheet-density", "0"));
    if (!(sc.density_p >= 0 && sc.density_p <= 1)) { fprintf(stderr, "--aug-sheet-density: a probability 0 .. 1\n"); return 2; }
    if (sc.density_p > 0 && noaug) { fprintf(stderr, "--aug-sheet-density needs augmentation on\n"); return 2; }
    sc.sheet=g_sheet;
    if (g_sheet) { sc.augment=noaug?0:sc.geometry_augment?1:3; memset(sc.level_p,0,sizeof sc.level_p); sc.level_p[0]=1; }
    if (!isfinite(sc.symmetry_p) || sc.symmetry_p < 0 || sc.symmetry_p > 1 || !isfinite(sc.axis_jitter) || sc.axis_jitter < 0 ||
        !(sc.axis_jitter_p >= 0 && sc.axis_jitter_p <= 1) || !(sc.axis_jitter_deg >= 0 && sc.axis_jitter_deg <= 60)) { fprintf(stderr, "invalid augmentation bounds\n"); return 2; }
    if (sc.geometry_augment<0 || sc.geometry_augment>1 || !isfinite(sc.rotate_degrees) || sc.rotate_degrees<0 || sc.rotate_degrees>15 || !isfinite(sc.elastic) || sc.elastic<0 || sc.elastic>10 ||
        !isfinite(sc.rotate_p) || sc.rotate_p<0 || sc.rotate_p>1 || !isfinite(sc.elastic_p) || sc.elastic_p<0 || sc.elastic_p>1 ||
        !isfinite(sc.zoom_min) || sc.zoom_min<0.25f || sc.zoom_min>1 || !isfinite(sc.zoom_p) || sc.zoom_p<0 || sc.zoom_p>1 ||
        !isfinite(sc.zoom_max) || sc.zoom_max<1 || sc.zoom_max>2 || !isfinite(sc.zoom_out_p) || sc.zoom_out_p<0 || sc.zoom_out_p>1 ||
        !isfinite(sc.label_morph) || sc.label_morph<0 || sc.label_morph>1 || !isfinite(sc.label_morph_p) || sc.label_morph_p<0 || sc.label_morph_p>1) {
        fprintf(stderr,"invalid continuous geometry/morphology augmentation bounds\n"); return 2;
    }
    {   /* --gpu-input 1 (default where possible): the batches carry the CT channel alone plus a radial record per sample, the 4 MX input
           channels are built on the device (nn_input_rad): 6 B per voxel less per sampler slot, upload and device batch, no CPU x16
           radial pass. Needs the 16-bit -> MX input conversion, whole windows, the plain 4 inputs and write_x samples; --gpu-input 0 or
           UFSM_DUMP_BATCH (it shows the 4 channels): the host-built 4 channels as before */
        const int want = opt_atoi("--gpu-input", opt(argc, argv, "--gpu-input", "1"));
        g_gpu_want = want && g_xfmt && unet_act_mx() && (!split || g_lsplit) && (!g_half || g_pkf) && (g_xc == 4 || (g_xc == 5 && sc.aux_nc > 0 && !split && !g_half && (!g_lat || cfg.aux_lat))) && sample_gpu_input_ok(&sc) && !getenv("UFSM_DUMP_BATCH");
        if (g_lat && !g_gpu_want) { fprintf(stderr, "--lat 4: needs the device-built input (--gpu-input 1, MX activations, 16-bit batches)\n"); return 2; }
        g_gpu_asked = opt_atoi("--gpu-input", opt(argc, argv, "--gpu-input", "0"));   /* (an explicit request: say when it cannot apply) */
        g_gpu_aug_asked = opt(argc, argv, "--gpu-aug", nullptr) != nullptr;
        g_gpu_aug_want = opt_atoi("--gpu-aug", opt(argc, argv, "--gpu-aug", newdef ? "2" : "0"));   /* --gpu-aug 1: the CT channel built on the device (nn_aug_ct); 2: also the warped windows' labels (nn_label_warp) */
        if (g_gpu_aug_want < 0 || g_gpu_aug_want > 3) { fprintf(stderr, "--gpu-aug: 0, 1, 2 or 3\n"); return 2; }
        if (g_gpu_aug_want == 3) { g_w4dev_want = 1; g_gpu_aug_want = 2; }   /* 3: 2 and the winding mod 4's per-voxel work on the device (band_wind4_dev: the same label bytes) */
        if (opt_atoi("--overfit", opt(argc, argv, "--overfit", "0")) || (split && !g_lsplit)) g_gpu_aug_want = 0;   /* (--lat --split z: each half builds its planes, lab_upload / ct_upload) */
        /* the MX input conversion it needs depends on the memory mode (MX gradients): settled after the planner (gpu_input_settle) */
    }
    {   /* --pack-targets 1 (default where it applies): hard two-class targets (every source's recto target side-encoded: 0 / 255 in both
           channels) travel as one code byte per voxel (sample.h SAMPLE_TM_*) through the sampler slots, the validation batches and the
           upload, unpacked on the device (nn_unpack_tm): 3 -> 1 B per voxel on the host and over PCIe. Not with --heads (per-source
           target rows), --split, the papyrus task, --dist-head, the sheet prior or --overfit (geometry warps: nearest-code targets);
           --pack-targets 0: target and mask bytes */
        int hard = S->n > 0;
        for (int i = 0; i < S->n; i++) {   /* soft side votes: fractions; a source without target channels (band codes + stored phase only, the
                                              --task unwrap2 sources) has all-zero targets, which pack (warps: the nearest code, also 0) */
            int none = 1; for (int c = 0; c < NCH; c++) none &= (!S->src[i].tgt_key[c] && !S->src[i].reg[c]) || ((g_ink2 || g_fibn) && c == CH_SHEET);   /* (--ink-head: the ink target is a plane of its own) */
            hard &= (S->src[i].tgt_side[CH_RECTO] && !S->src[i].tgt_votes_soft[CH_RECTO]) || none;
        }
        g_pack = opt_atoi("--pack-targets", opt(argc, argv, "--pack-targets", "1")) && hard && !g_heads && !split && !sc.papyrus && sc.dist_sigma <= 0 && !sc.sheet && !overfit && !g_restore;   /* (warped windows take the nearest source voxel's code) */
        sc.pack_tm = g_pack;
        if (g_pack) fprintf(stderr, "targets: packed, one byte per voxel on the host and in the upload (--pack-targets 0: target and mask bytes)\n");
        else if (opt_atoi("--pack-targets", opt(argc, argv, "--pack-targets", "0"))) fprintf(stderr, "--pack-targets: not available here (needs side-encoded targets in every source, no --heads, --split, papyrus task, --dist-head, sheet prior or --overfit)\n");
    }
    cover_plan *plan = nullptr; cover_progress coverage = {0}, prior_cover = {0};
    const char *cover_path = opt(argc, argv, "--cover", nullptr);
    int warm_start=atoi(opt(argc,argv,"--warm-start","0"));
    if (warm_start && (!resume || sheet_ck)) { fprintf(stderr,"--warm-start requires a legacy donor checkpoint\n"); return 2; }
    int has_cover = resume && !sheet_init && !warm_start ? cover_checkpoint_read(resume, &prior_cover) : 0;
    if (has_cover < 0 || (has_cover && !cover_path)) { fprintf(stderr, "finite-cover resume requires its original plan\n"); return 2; }
    int next_pass = opt_atoi("--cover-next-pass", opt(argc, argv, "--cover-next-pass", "0"));
    if (next_pass < 0 || next_pass > 1 || (next_pass && (!has_cover || !cover_path || prior_cover.cursor != prior_cover.count))) {
        fprintf(stderr, "--cover-next-pass requires a completed finite-cover checkpoint and the next plan\n"); return 2;
    }
    if (next_pass) has_cover = 0; /* Keep model, EMA, optimizer and global step; reset only the tile cursor. */
    const char *extend_from = opt(argc, argv, "--cover-extend-from", nullptr);
    if (extend_from && (!has_cover || !cover_path)) { fprintf(stderr, "cover extension requires a matching finite-cover checkpoint\n"); return 2; }
    if (cover_path) {
        if (B != 1 || nl != 1 || overfit || seconds || opt_atoi("--finetune", opt(argc, argv, "--finetune", "0"))) { fprintf(stderr, "cover requires B=1, one window per step, step-based schedule and no overfit/finetune\n"); return 2; }
        plan = cover_load(cover_path, S, P); if (!plan) return 2;
        const char *pinned = opt(argc, argv, "--cover-sha256", plan->sha256);
        if (extend_from) {
            cover_plan *previous = cover_load(extend_from, S, P);
            int valid = cover_validate_extension(previous, plan, &prior_cover);
            cover_free(previous);
            if (valid) { fprintf(stderr, "cover extension must preserve the saved plan as an unchanged prefix\n"); return 2; }
            fprintf(stderr, "extending cover: %llu -> %llu tiles, preserving cursor and schedule origin\n",
                (unsigned long long)prior_cover.count, (unsigned long long)plan->count);
            strcpy(prior_cover.sha256, plan->sha256); prior_cover.count = plan->count;
        }
        if (strcmp(pinned, plan->sha256) || (has_cover && (strcmp(prior_cover.sha256, plan->sha256) || prior_cover.count != plan->count))) { fprintf(stderr, "cover SHA256/count mismatch\n"); return 2; }
        coverage = next_pass ? (cover_progress){0} : prior_cover; strcpy(coverage.sha256, plan->sha256); coverage.count = plan->count;
        sc.cover = plan; sc.cover_start = coverage.cursor; sc.deterministic = 1; sc.snap = 0;
        memset(sc.level_p, 0, sizeof sc.level_p); sc.level_p[0] = 1;
    }
    sc.dilate = opt_atoi("--dilate", opt(argc, argv, "--dilate", "0"));   /* thicken surface targets by D level-0 voxels (curriculum) */
    sc.erode = opt_atoi("--erode", opt(argc, argv, "--erode", "0"));
    nn_set_loss_tol(opt_atoi("--tol", opt(argc, argv, "--tol", "0")));   /* offset-tolerant positives, radius in output voxels (<= 2) */    nn_set_recall((float)opt_atof("--recall", opt(argc, argv, "--recall", "0")));   /* skeleton-recall term on the recto (thin labels: the label is its skeleton) */
    if (sc.erode < 0 || sc.erode > 1 || (sc.erode && (sc.dilate || g_sheet))) {
        fprintf(stderr, "--erode requires 0 or 1, no --dilate and no winding task\n"); return 2;
    }
    sc.soft = (float)opt_atof("--soft", opt(argc, argv, "--soft", "0"));  /* soft ridge target with this sigma (level-0 voxels) */
    { const char *u = opt(argc, argv, "--soft-unit", "vox");   /* um: --soft/--soft-end in um for every source and level */
      if (strcmp(u, "vox") && strcmp(u, "um")) { fprintf(stderr, "--soft-unit must be vox or um\n"); return 2; }
      sc.soft_um = !strcmp(u, "um");
      if (sc.soft_um && g_sheet) { fprintf(stderr, "--soft-unit um is not supported with the winding task\n"); return 2; } }
    double sheet_band_scale=atof(opt(argc,argv,"--sheet-band-scale","1"));
    if (!isfinite(sheet_band_scale) || sheet_band_scale<1 || (!g_sheet && sheet_band_scale!=1) ||
        (g_sheet && sheet_widen_bands(g_sheet,sheet_band_scale))) {
        fprintf(stderr,"invalid sheet band scale or close-gap radius exceeds 32 native voxels\n"); return 2;
    }
    if (g_sheet && (!isfinite(sc.soft) || sc.soft<=0 || sc.soft+sc.label_morph>g_sheet->max_soft_sigma)) {
        fprintf(stderr,"winding soft sigma must be positive; sigma plus morphology expansion must be <= audited spacing cap %g\n",g_sheet->max_soft_sigma); return 2;
    }
    float soft_end = (float)opt_atof("--soft-end", opt(argc, argv, "--soft-end", "-1")); if (soft_end < 0) soft_end = sc.soft;   /* sigma annealed linearly to this value at the last step */
    if (plan && soft_end != sc.soft) { fprintf(stderr, "finite cover requires a fixed soft-target sigma for deterministic resume\n"); return 2; }
    if (soft_end != sc.soft) fprintf(stderr, "soft target sigma annealed %g -> %g; the fixed validation batches keep sigma %g, so the validation loss (and best.ckpt) is not comparable across the run: score last.ckpt\n", sc.soft, soft_end, sc.soft);
    { const char *lv = opt(argc, argv, "--levels", nullptr); if (lv) { char *t = strdup(lv); int l = 0; memset(sc.level_p, 0, sizeof sc.level_p); for (char *q = strtok(t, ","); q && l < MAXLEV; q = strtok(nullptr, ",")) sc.level_p[l++] = atof(q); free(t); } }
    if (g_sheet) { memset(sc.level_p,0,sizeof sc.level_p); sc.level_p[0]=1; if (S->n!=1) { fprintf(stderr,"winding v1 requires one registered source\n"); return 2; } }
    {   /* --um-rungs U[:W],..: the level by physical voxel size (sample.h nrung): each window draws a rung of weight W (1) among those its source
           reaches and reads the level nearest U um (within --rung-tol octaves, 0.5); --rung-shift-p P moves it to a neighbouring rung (scale
           augmentation; the labels at that level, label_res_check). Scans of 2.2..9.4 um then train at the same physical scales */
        const char *ur = opt(argc, argv, "--um-rungs", nullptr);
        if (ur) {
            if (opt(argc, argv, "--levels", nullptr) || g_sheet || plan || g_restore) { fprintf(stderr, "--um-rungs: not with --levels, the winding v1 / cover / restore tasks\n"); return 2; }
            char *t = strdup(ur); sc.nrung = 0;
            for (char *q = strtok(t, ","); q; q = strtok(nullptr, ",")) {
                if (sc.nrung == 8) { fprintf(stderr, "--um-rungs: at most 8 rungs\n"); return 2; }
                char *c = strchr(q, ':'); sc.rung_um[sc.nrung] = (float)atof(q); sc.rung_w[sc.nrung] = c ? (float)atof(c + 1) : 1.f;
                if (!(sc.rung_um[sc.nrung] > 0) || !(sc.rung_w[sc.nrung] >= 0)) { fprintf(stderr, "--um-rungs U[:W],.. (U > 0 um, W >= 0)\n"); return 2; }
                sc.nrung++;
            }
            free(t);
            for (int a = 1; a < sc.nrung; a++) for (int b = a; b > 0 && sc.rung_um[b] < sc.rung_um[b - 1]; b--) {   /* (sorted by um: --rung-shift-p moves to a list neighbour) */
                float x = sc.rung_um[b]; sc.rung_um[b] = sc.rung_um[b - 1]; sc.rung_um[b - 1] = x; x = sc.rung_w[b]; sc.rung_w[b] = sc.rung_w[b - 1]; sc.rung_w[b - 1] = x; }
            unet_set_um_rungs(sc.rung_um, sc.nrung);   /* (the checkpoint header records them: predict checks its level, audit 11-14 infer #10) */
            sc.rung_tol = (float)opt_atof("--rung-tol", opt(argc, argv, "--rung-tol", "0.5")); sc.rung_shift_p = (float)opt_atof("--rung-shift-p", opt(argc, argv, "--rung-shift-p", "0"));
            if (!sc.nrung || !(sc.rung_tol > 0 && sc.rung_tol <= 2) || !(sc.rung_shift_p >= 0 && sc.rung_shift_p <= 1)) { fprintf(stderr, "--um-rungs: >= 1 rung, --rung-tol 0..2 octaves, --rung-shift-p 0..1\n"); return 2; }
            fprintf(stderr, "levels by physical voxel size: rungs");
            for (int k = 0; k < sc.nrung; k++) fprintf(stderr, " %g um (w %g)", sc.rung_um[k], sc.rung_w[k]);
            fprintf(stderr, ", the nearest level within %g octaves, shifted a rung with p %g\n", sc.rung_tol, sc.rung_shift_p);
            for (int i = 0; i < S->n; i++) {   /* which levels each source trains on */
                const source *q = &S->src[i]; if (!(q->weight > 0)) continue;
                fprintf(stderr, "  %s (%g um):", q->name, q->um);
                for (int k = 0; k < sc.nrung; k++) { const double l = q->um > 0 ? log2(sc.rung_um[k] / q->um) : -99; const int li = (int)lround(l);
                    if (q->um > 0 && fabs(l - li) <= sc.rung_tol + 1e-9 && li >= (q->min_level > 0 ? q->min_level : 0) && (q->max_level < 0 || li <= q->max_level)) fprintf(stderr, " %g -> level %d (%g um)", sc.rung_um[k], li, q->um * ldexp(1.0, li)); }
                fprintf(stderr, "\n");
            }
        }
    }

    {   /* UFSM_SAMPLER_ONLY=N: the training sampler of this exact recipe alone (no GPU: plain host slots, CUDA_VISIBLE_DEVICES= is fine), N
           batches taken as fast as they come, then the loader rate, the per-stage profile and the host memory; the planes the head slabs
           skip (slot_skip) as a B 1 unwrap2 run would (UFSM_TM_KEEP=1 keeps them) */
        const char *so = getenv("UFSM_SAMPLER_ONLY");
        if (so && atoi(so) > 0) {
            const int ss = g_unwrap2 && B == 1 && !g_ds && !ufsm_env_on("UFSM_TM_KEEP") ? 1 | (!pm_used() ? 2 : 0) | (tm_slot_skip4(split) ? 4 : 0) : 0;
            setenv("UFSM_SAMPLER_NOPIN", "1", 1); gpu_input_settle(&sc, 1, ss);
            sc.slot_skip = ss;
            sc.plane_bank = plane_bank_want();
            sc.ink_bits = g_rv && (!getenv("UFSM_INK_BITS") || ufsm_env_on("UFSM_INK_BITS"));
            sc.w4_runs = sc.w4_dev && (!getenv("UFSM_W4_RUNS") || ufsm_env_on("UFSM_W4_RUNS"));
            sc.replay = opt_atoi("--replay", opt(argc, argv, "--replay", "1")); sc.replay_gap = opt_atoi("--replay-gap", opt(argc, argv, "--replay-gap", "0"));
            train_unread_flags(argc, argv);   /* (after the last read: --replay / --replay-gap warned falsely before; mini audit opts 4) */
            const int step_ms = getenv("UFSM_SAMPLER_STEP_MS") ? atoi(getenv("UFSM_SAMPLER_STEP_MS")) : 0;   /* (a simulated GPU step per batch: the echo share at that pace) */
            sampler *sq = sampler_start(S, &sc); if (!sq) { fprintf(stderr, "cannot start the sampler\n"); return 1; }
            const int nb = atoi(so); const double t0 = now(); double tf = 0, twait = 0; double so_emb[4] = {0, 0, 0, 0}; double so_cnd[4] = {0, 0, 0, 0};   /* (twait: in sampler_next after the first batch; so_emb: --distill target / CT-block counts) */
            /* per source: windows, and per window the shares of material (CT > 0), known phase and known winding mod 4 (w4 per voxel only
               without --w4 runs: UFSM_W4_RUNS=0) over the window's voxels (source grid) */
            double (*cov)[5] = calloc((size_t)S->n, sizeof *cov); int (*lvc)[MAXLEV] = calloc((size_t)S->n, sizeof *lvc); double (*lvm)[MAXLEV][2] = calloc((size_t)S->n, sizeof *lvm);
            double (*ikc)[4] = calloc((size_t)S->n, sizeof *ikc);   /* per source: windows with the ink plane, its known / ink voxel shares, MIL rays */
            for (int i = 0; i < nb; i++) {
                const double tn = now(); batch *b = sampler_next(sq); if (!b) { fprintf(stderr, "sampler stopped after %d batches\n", i); break; } if (i) twait += now() - tn;
                if (i == 0) tf = now() - t0;
                /* the shares once per window (not on its replays: the same source-grid planes), branch-free per 64k voxels: the loop with
                   a branch per voxel took 1.3 s of every P 1024 batch on the one consuming thread, so the mode reported 0.7 batches/s at
                   most whatever the workers built (2026-11-12, pod; 4.4 of 12 workers waited for a slot). UFSM_SAMPLER_COV=0: none */
                static int cov_on = -1; if (cov_on < 0) cov_on = !getenv("UFSM_SAMPLER_COV") || ufsm_env_on("UFSM_SAMPLER_COV");
                for (int n = 0; n < B && cov && cov_on && !b->use; n++) {
                    const int si = b->src ? b->src[n] : -1; if (si < 0 || si >= S->n) continue;
                    const size_t nv = (size_t)g_Pz * P * P; size_t mat = 0, ph = 0, w4 = 0, phm = 0;
                    const uint8_t *ct = b->ct8 ? b->ct8 + n * nv : nullptr, *sd = b->side ? b->side + n * nv : nullptr, *w = b->w4 ? b->w4 + n * nv : nullptr;
                    for (size_t v0 = 0; v0 < nv; v0 += 65536) { const size_t v1 = v0 + 65536 < nv ? v0 + 65536 : nv; uint32_t cm = 0, cp = 0, cb = 0, cw = 0;
                        if (!ct) cm = (uint32_t)(v1 - v0); else for (size_t v = v0; v < v1; v++) cm += ct[v] > 0;
                        if (sd && ct) for (size_t v = v0; v < v1; v++) { const uint32_t k = sd[v] != PHASE_UNKNOWN; cp += k; cb += k & (ct[v] > 0); }
                        else if (sd) { for (size_t v = v0; v < v1; v++) cp += sd[v] != PHASE_UNKNOWN; cb = cp; }
                        if (w) for (size_t v = v0; v < v1; v++) cw += w[v] != 255;
                        mat += cm; ph += cp; phm += cb; w4 += cw; }
                    if (b->level && b->level[n] >= 0 && b->level[n] < MAXLEV) { lvc[si][(int)b->level[n]]++; lvm[si][(int)b->level[n]][0] += mat; lvm[si][(int)b->level[n]][1] += phm; }
                    {   /* the human ink target (the ink plane, or under --rv its aux plane): known and ink shares; the window's MIL rays */
                        const uint8_t *ip = g_ink2 && g_aux_of[AUX_INK] >= 0 ? AUXH(b, g_aux_of[AUX_INK]) : nullptr;
                        if (ip && !(g_rv && g_aux_of[AUX_INK] == 0)) { ip += n * nv; size_t kn = 0, kp = 0;
                            for (size_t v0 = 0; v0 < nv; v0 += 65536) { const size_t v1 = v0 + 65536 < nv ? v0 + 65536 : nv; uint32_t a = 0, q = 0;
                                for (size_t v = v0; v < v1; v++) { a += ip[v] != 255; q += ip[v] != 255 && ip[v] > 127; } kn += a; kp += q; }
                            ikc[si][0] += 1; ikc[si][1] += (double)kn / nv; ikc[si][2] += (double)kp / nv; ikc[si][3] += b->nmil ? b->nmil[n] : 0; }
                    }
                    cov[si][0] += 1; cov[si][1] += (double)mat / nv; cov[si][2] += (double)ph / nv; cov[si][3] += mat ? (double)phm / mat : 0; cov[si][4] += (double)w4 / nv;
                }
                static uint64_t ha_win, ha_hit, ha_vox, ha_known; static int ha_on = -1; if (ha_on < 0) ha_on = ufsm_env_on("UFSM_HOLD_AUDIT");   /* mgpu: debug (UFSM_HOLD_AUDIT counters) */
                if (ha_on && !b->use) for (int n = 0; n < B; n++) { uint64_t hv, hk; sample_hold_audit(sq, b, n, &hv, &hk); ha_win++; ha_hit += hv > 0; ha_vox += hv; ha_known += hk;
                    if (hk) fprintf(stderr, "hold audit: LEAK source %s level %d corner %lld %lld %lld: %llu known label voxels inside held-out boxes\n", S->src[b->src[n]].name, b->level[n],
                                    (long long)b->corner[n][0], (long long)b->corner[n][1], (long long)b->corner[n][2], (unsigned long long)hk); }
                if (ha_on && ((i + 1) % 50 == 0 || i + 1 == nb)) fprintf(stderr, "hold audit: %llu training windows, %llu overlap held-out boxes (%llu voxels inside), %llu known label voxels inside: %s\n",
                                                    (unsigned long long)ha_win, (unsigned long long)ha_hit, (unsigned long long)ha_vox, (unsigned long long)ha_known, ha_known ? "LEAK" : "ok");
                if (ufsm_env_on("UFSM_SAMPLER_EMPTY") && b->ct8 && !b->use) empty_tiles_report(b, B, g_Pz, P, S);
                if (step_ms > 0) usleep((useconds_t)step_ms * 1000);
                {   /* UFSM_SAMPLER_HASH=1 (A/B identity, with --det 1): per batch an FNV-1a of each window's source, level, corner, CT bytes and ink plane */
                    static int hs = -1; if (hs < 0) hs = ufsm_env_on("UFSM_SAMPLER_HASH");   /* mgpu: env */
                    if (hs && !b->use) { const size_t nv = (size_t)g_Pz * P * P; uint64_t h = 1469598103934665603ull;
                        for (int n = 0; n < B; n++) {
                            const int64_t hd[5] = {b->src[n], b->level ? b->level[n] : -1, b->corner[n][0], b->corner[n][1], b->corner[n][2]};
                            for (size_t k = 0; k < sizeof hd; k++) h = (h ^ ((const uint8_t *)hd)[k]) * 1099511628211ull;
                            if (b->ct8) for (size_t v = 0; v < nv; v++) h = (h ^ b->ct8[n * nv + v]) * 1099511628211ull;
                            const uint8_t *ip = g_ink2 && g_aux_of[AUX_INK] >= 0 ? AUXH(b, g_aux_of[AUX_INK]) : nullptr;
                            if (ip) for (size_t v = 0; v < nv; v++) h = (h ^ ip[n * nv + v]) * 1099511628211ull; }
                        fprintf(stderr, "sampler-only hash: batch %d %016llx\n", i, (unsigned long long)h); }
                }
                if (g_distill && b->emb) {   /* --distill: the head cells with a target vs the div^3 CT blocks holding a nonzero voxel (11-26:
                                                   a pre-launch check that the targets cover what the store can cover) */
                    const int dv = g_distill_div; const size_t G0 = g_Pz / dv, G1 = P / dv, ng = G0 * G1 * G1;
                    for (int n = 0; n < B; n++) {
                        const int8_t *e = b->emb + (size_t)n * g_distill * ng;
                        for (size_t q = 0; q < ng; q++) { int any = 0; for (int c = 0; c < g_distill && !any; c++) any = e[(size_t)c * ng + q] != 0; so_emb[0] += any; }
                        so_emb[1] += ng;
                        if (b->ct8) { const uint8_t *ct = b->ct8 + (size_t)n * g_Pz * P * P;
                            for (size_t z = 0; z < G0; z++) for (size_t y = 0; y < G1; y++) for (size_t x = 0; x < G1; x++) { int any = 0;
                                for (int a = 0; a < dv && !any; a++) for (int bb = 0; bb < dv && !any; bb++) { const uint8_t *r = ct + ((z * dv + a) * P + y * dv + bb) * P + x * dv;
                                    for (int c = 0; c < dv; c++) if (r[c]) { any = 1; break; } }
                                so_emb[2] += any; } so_emb[3] += ng; }
                    }
                }
                if (g_cnd && b->cnd) {   /* --cond-fields: the share of conditioning cells with data, and of windows with any (dropped / outside: none) */
                    const size_t ng = g_cnd_n / ((size_t)B * COND_K);
                    for (int n = 0; n < B; n++) { const int8_t *e = b->cnd + (size_t)n * COND_K * ng; size_t k = 0;
                        for (size_t q = 0; q < ng; q++) { int any = 0; for (int c = 0; c < COND_K && !any; c++) any = e[(size_t)c * ng + q] != 0; k += any; }
                        so_cnd[0] += (double)k; so_cnd[1] += (double)ng; so_cnd[2] += k > 0; so_cnd[3] += 1; }
                }
                sampler_release(sq, b);
                if ((i + 1) % 10 == 0 || i + 1 == nb) { const double dt = now() - t0 - tf; uint64_t fe, ee; sampler_echo_stats(sq, &fe, &ee);
                    fprintf(stderr, "sampler-only: %d batches, %.1f s (first %.1f s), %.1f Mvox/s after the first", i + 1, now() - t0, tf, i > 0 ? (double)i * B * g_Pz * P * P / 1e6 / dt : 0.);
                    if (fe + ee) fprintf(stderr, " (echo %.0f%%: %llu new, %llu echoes)", 100.0 * ee / (fe + ee), (unsigned long long)fe, (unsigned long long)ee);
                    fprintf(stderr, ", waited %.1f s", twait);
                    if (so_emb[1] > 0) fprintf(stderr, ", distill targets on %.1f%% of the head cells (CT-nonzero %d^3 blocks %.1f%%)", 100.0 * so_emb[0] / so_emb[1], g_distill_div,
                                               so_emb[3] > 0 ? 100.0 * so_emb[2] / so_emb[3] : NAN);
                    if (so_cnd[1] > 0) fprintf(stderr, ", conditioning on %.1f%% of the cells, %.0f%% of the windows", 100.0 * so_cnd[0] / so_cnd[1], 100.0 * so_cnd[2] / so_cnd[3]);
                    fprintf(stderr, "\n");
                    sampler_hostmem(sq, stderr, 0); }   /* (the host memory by owner every 10 batches: slow growth shows where) */
            }
            for (int s = 0; cov && s < S->n; s++) if (cov[s][0] > 0) { const double k = cov[s][0];
                fprintf(stderr, "sampler-only: source %-34s windows %5.0f  material %.3f  phase known %.3f (of material %.3f)  w4 known %.3f\n", S->src[s].name, k,
                        cov[s][1] / k, cov[s][2] / k, cov[s][3] / k, cov[s][4] / k);
                if (ikc && ikc[s][0] > 0) fprintf(stderr, "sampler-only: source %-34s ink: %.0f windows, known %.5f ink %.5f of the voxels, %.1f MIL rays a window\n", S->src[s].name,
                                                  ikc[s][0], ikc[s][1] / ikc[s][0], ikc[s][2] / ikc[s][0], ikc[s][3] / ikc[s][0]);
            }
            free(ikc);
            for (int s = 0; cov && s < S->n; s++) for (int l = 0; l < MAXLEV; l++) { uint32_t rs[SL_N]; sampler_level_stats(sq, s, l, rs); int any = lvc[s][l];
                for (int k = 0; k < SL_N; k++) any |= rs[k] != 0;
                char pl[160] = ""; uint64_t pa = 0, pk = 0;   /* (a pooled stored phase at this level: its coherent share) */
                if (S->src[s].phase_pl[l] && !(S->src[s].phase_onfly > 0) && !phase_pool2_view_stats(S->src[s].phase_pl[l], &pa, &pk)) snprintf(pl, sizeof pl, "; pooled phase: %.3f of the coarse voxels with a known child left unknown", pa ? 1 - (double)pk / pa : 0.);
                else if (S->src[s].phase_pl[l] && S->src[s].phase_onfly > 0) snprintf(pl, sizeof pl, "; phase from the codes pooled 2x (on the fly)");
                if (any) fprintf(stderr, "sampler-only:   %-20s level %d (%.3g um): %d windows (%u holdout-masked), phase known of material %.3f; draws dropped: %u holdout overlaps, %u empty targets, %u coarse probe, %u CT min_fg%s\n",
                                 S->src[s].name, l, S->src[s].um * ldexp(1.0, l), lvc[s][l], rs[SL_MASKED], lvm[s][l][0] > 0 ? lvm[s][l][1] / lvm[s][l][0] : 0., rs[SL_HOLD], rs[SL_EMPTY], rs[SL_PROBE], rs[SL_FG], pl); }
            for (int s = 0; s < S->n; s++) { uint64_t oc[2]; sampler_outward_stats(sq, s, oc); if (!(oc[0] + oc[1])) continue;   /* (the label direction check) */
                const double sh = (double)oc[0] / (double)(oc[0] + oc[1]);
                fprintf(stderr, "sampler-only: source %-34s phase outward %.4f of %llu aligned gradient samples%s\n", S->src[s].name, sh, (unsigned long long)(oc[0] + oc[1]),
                        oc[0] + oc[1] >= 2000 && sh < g_outward_warn ? "  WARNING: below --outward-warn, numbered inward?" : ""); }
            free(lvm);
            free(lvc);
            free(cov);
            sampler_hostmem(sq, stderr, 0);
            for (int s = 0; s < S->n; s++) { uint64_t hs[3]; sampler_hard_stats(sq, s, hs); if (S->src[s].hard && hs[1])
                fprintf(stderr, "sampler-only: source %-34s hard draws %llu of %llu windows (%.3f); on hard cells %.3f (the other draws alone %.3f)\n", S->src[s].name,
                        (unsigned long long)hs[0], (unsigned long long)hs[1], (double)hs[0] / (double)hs[1], (double)hs[2] / (double)hs[1], hs[1] > hs[0] ? (double)(hs[2] - hs[0]) / (double)(hs[1] - hs[0]) : NAN); }
            uint64_t prod = 0, rej = 0; sampler_stats(sq, &prod, &rej); fprintf(stderr, "sampler-only: produced %llu rejected %llu\n", (unsigned long long)prod, (unsigned long long)rej); if (sampler_aug_count(sq, AUGN_HIST)) fprintf(stderr, "sampler-only: scanner hist augmentation: %llu windows\n", (unsigned long long)sampler_aug_count(sq, AUGN_HIST));
            { dcache_stats dc; dcache_get_stats(&dc); phase_onfly_stats po; phase_onfly_get_stats(&po);   /* (perf2: how much of the on-the-fly labels the derived cache served) */
              fprintf(stderr, "sampler-only: derived cache %llu cells from memory, %llu from disk (%llu of them from the dense store, %.1f s), %llu computed (%.1f s); onfly phase %llu reads, %llu tiles, %.1f s in the pair rule\n",
                      (unsigned long long)dc.cells_mem, (unsigned long long)(dc.cells_disk + dc.cells_dense), (unsigned long long)dc.cells_dense, dc.s_dense, (unsigned long long)dc.cells_computed, dc.s_compute,
                      (unsigned long long)po.reads, (unsigned long long)po.tiles, po.s_pair); }
            { phase_onfly_stats os; phase_onfly_get_stats(&os);
              if (os.reads) fprintf(stderr, "sampler-only: onfly phase: %llu reads, %llu tiles (%llu GPU-decoded, %llu skipped), %.1f M tile voxels; per read: %.0f ms queued for a tile buffer, %.0f ms in the pair rule (%.0f ms a tile, %.0f Mvox/s of tile), %.0f ms in CPU codes reads\n",
                                    (unsigned long long)os.reads, (unsigned long long)os.tiles, (unsigned long long)os.gpu_tiles, (unsigned long long)os.skipped, os.vox_tile / 1e6, 1e3 * os.s_wait / os.reads, 1e3 * os.s_pair / os.reads,
                                    os.tiles ? 1e3 * os.s_pair / os.tiles : 0., os.s_pair > 0 ? os.vox_tile / 1e6 / os.s_pair : 0., 1e3 * os.s_read / os.reads); }
            { uint64_t gr = 0, cr = 0, gf = 0; double gs = 0, cs = 0; mesh_codes_stats(&gr, &cr, &gf, &gs, &cs);   /* (the meshes' stamp: part of the pair rule's time above, w24) */
              if (gr + cr) fprintf(stderr, "sampler-only: mesh codes: %llu reads on the GPU (%.1f s), %llu on the CPU (%.1f s), %llu device failures\n",
                                   (unsigned long long)gr, gs, (unsigned long long)cr, cs, (unsigned long long)gf); }
            sampler_prof_print(sq);
            store_io_report(stderr); fprintf(stderr, "z3: %llu chunks decoded straight into the window\n", (unsigned long long)z3_sink_chunks());
            { FILE *io = fopen("/proc/self/io", "r"); char ln[128]; while (io && fgets(ln, sizeof ln, io)) if (!strncmp(ln, "rchar", 5) || !strncmp(ln, "read_bytes", 10)) fprintf(stderr, "proc io: %s", ln); if (io) fclose(io); }
            sampler_stop(sq); return 0;
        }
    }
    if (g_lsplit) {   /* from here on the device side sees its half as the window (the sampler's config above keeps P^3 windows) */
        g_Pz = g_Dl;
        if (!g_gpu_want || g_fibn || g_pg_lambda > 0 || g_count_lambda > 0 || g_pap_head || g_distill || g_lat_fit || (g_lat_guide && g_lat_guide != 64)) {
            fprintf(stderr, "--lat 4 --split z: the device-built input (--gpu-input 1), no packed targets under --gpu-aug, no "
                            "--fib-normal-lambda, --pgrad-lambda, --count-lambda, --pap-head, --distill, --lat-fit; --lat-guide 0 or 3\n"); return 2; }
        fprintf(stderr, "split: one %d^3 window on 2 GPUs, each %d planes (%d owned + %d halo voxels = %d trunk cells)\n", P, g_Dl, P / 2, g_h0, g_h0 / 4);
    }
    size_t p3 = (size_t)g_Pz * P * P, p3l = split && !g_lsplit ? (size_t)P * P * g_Dl : p3;   /* per-GPU voxels of a window */
    if (cfg.skip_thr > 0) {   /* --skip-empty (or a checkpoint trained with it) */
        if (!g_lat || B != 1) { fprintf(stderr, "--skip-empty: a latent-grid net (--lat 4), B 1\n"); return 2; }
        if (g_lsplit && (P / 8 - g_h0 / 4) % 8) {   /* side 1's tile grid starts at its local cell 0 = global cell P / 8 - h0 cells: on the window's 8-cell z grid
                                                    only when that is a multiple of 8, else other tiles go inactive next to the seam (split audit #5) */
            fprintf(stderr, "--skip-empty --split z: the second half's first cell (%d) is not on the 8-cell tile grid (P %d, --split-top %d)\n", P / 8 - g_h0 / 4, P, g_split_top); return 2; }
        g_skip_thr = cfg.skip_thr - 1; g_skip_margin = cfg.skip_margin; cfg.skip_nl = g_lsplit && g_split_top ? g_split_top : 0;   /* (as run_batch builds) */
        fprintf(stderr, "skip-empty: masked convs: 8x8x16-cell tiles with no CT byte > %d (within %d tiles a level) left at their bias; exact gradients of that net%s\n",
                g_skip_thr, g_skip_margin, g_lsplit ? " (split: the levels below --split-top)" : "");
    }
    gpu_state G[8]; memset(G, 0, sizeof G); g_G0 = G;   /* (zeroed: fields added later rely on it) */
    int step0 = 0, step_loaded = 0;   /* step_loaded: the checkpoint's step (kept when --finetune restarts step0 at 0: the streams below reseed from it) */
    g_win_weight = opt_atoi("--win-weight", opt(argc, argv, "--win-weight", "0")) != 0;
    g_hs_tcache = getenv("UFSM_HS_TCACHE") ? atoi(getenv("UFSM_HS_TCACHE")) != 0 : opt_atoi("--hs-tcache", opt(argc, argv, "--hs-tcache", "0")) != 0;
    g_fstem = opt_atoi("--fstem", opt(argc, argv, "--fstem", "0")); g_fs_drop = (float)opt_atof("--fstem-drop", opt(argc, argv, "--fstem-drop", "0.25"));
    if (g_fstem) {
        if (g_fstem < 1 || g_fstem > 16 || !(g_fs_drop >= 0 && g_fs_drop < 1) || !g_lat || g_lat_guide != 64 || !g_unwrap2 || B != 1) { fprintf(stderr, "--fstem 1..16 (--fstem-drop 0..1): task unwrap2, --lat 4 --lat-guide 3, --B 1\n"); return 2; }
        g_fs_n = 0; for (int c = 0; c < (g_pad_ch >= 0 ? g_pad_ch : g_cout); c++) if ((c < g_norm_ch || c >= g_norm_ch + 7) && c != g_dv_ch && g_fs_n < 32) g_fs_ch[g_fs_n++] = c;   /* (every voxel-logit output: not the fused normal / density, nor the --fib-head pads (2026-11-13: 25 > 16 with the pads, 16 without)) */
        if (g_fs_n > 16) { fprintf(stderr, "--fstem: %d outputs (16 at most)\n", g_fs_n); return 2; }
        cfg.fstem = g_fstem; cfg.fstem_out = g_fs_n;
        fprintf(stderr, "fine stem: %d silu features of 4^3 voxels at stride 2 into %d head outputs, dropped on %.0f%% of the training windows\n", g_fstem, g_fs_n, 100 * g_fs_drop);
    }
    g_lat_dec = opt_atoi("--lat-dec", opt(argc, argv, "--lat-dec", "0"));
    if (g_lat_dec) {   /* the learned sub-cell decoder (unet_cfg.lat_dec, src/nn_latdec.cu): a nonlinear term on the sub-cell rows from the trunk and the latent cells */
        const int raw = opt_atoi("--lat-dec-raw", opt(argc, argv, "--lat-dec-raw", "0"));
        if ((g_lat_dec != 16 && g_lat_dec != 32 && g_lat_dec != 64) || !g_lat || g_lat_guide != 64 || B != 1 || split) { fprintf(stderr, "--lat-dec 16 / 32 / 64: --lat 4 --lat-guide 3, --B 1, no --split\n"); return 2; }
        cfg.lat_dec = g_lat_dec; cfg.lat_dec_raw = raw != 0; cfg.lat_dec_ng = LSUBN;   /* (every --lat-sub group: the last 64 LSUBN head rows) */
        cfg.lat_dec_wq = opt_atoi("--lat-dec-fp4", opt(argc, argv, "--lat-dec-fp4", "0")) != 0;   /* MX-fp4 decoder weights (straight through; may differ from a resumed checkpoint's: quantisation-aware fine-tune) */
        fprintf(stderr, "sub-cell decoder: %d silu features per cell from the trunk and the %s of the 3^3 neighbour cells into the %d sub-cell rows (W2 0: the linear head at start)\n",
                g_lat_dec, raw ? "64 voxels" : "latent coefficients", 64 * cfg.lat_dec_ng);
        if (cfg.lat_dec_wq) fprintf(stderr, "sub-cell decoder: B and W2 as MX-fp4 (e2m1, a power-of-two scale per 32)\n");
    }
    if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st) && (pc.lat_dec != cfg.lat_dec || pc.lat_dec_raw != cfg.lat_dec_raw)) { fprintf(stderr, "--resume: the checkpoint's sub-cell decoder is %d / raw %d, the flags ask %d / %d (--lat-dec)\n", pc.lat_dec, pc.lat_dec_raw, cfg.lat_dec, cfg.lat_dec_raw); return 2; } }
    if (resume) { unet_cfg pc; int st; if (!unet_peek(resume, &pc, &st) && (pc.fstem != cfg.fstem || pc.fstem_out != cfg.fstem_out)) { fprintf(stderr, "--resume: the checkpoint's fine stem is %d / %d, the flags ask %d / %d (--fstem)\n", pc.fstem, pc.fstem_out, cfg.fstem, cfg.fstem_out); return 2; } }
    for (int g = 0; g < ng; g++) {
        gpu_state *d = &G[g];
        d->dev = devs[g]; d->side = split ? g : -1;
        d->axh[0] = d->axh[1] = nullptr; d->axv[0] = d->axv[1] = d->axn[0] = d->axn[1] = d->axs[0] = d->axs[1] = 0;
        d->chh[0] = d->chh[1] = nullptr; d->chih[0] = d->chih[1] = nullptr; d->choh[0] = d->choh[1] = nullptr; d->chv[0] = d->chv[1] = 0;
        d->vh[0] = d->vh[1] = d->vd = nullptr; d->vhn[0] = d->vhn[1] = d->vdn = 0; d->vv[0] = d->vv[1] = 0;
        if (nn_init(d->dev)) { fprintf(stderr, "cannot select GPU %d\n", d->dev); return 1; }
        d->u = unet_create(&cfg);
        unet_set_l0_ema(d->u, (float)opt_atof("--l0-mom", opt(argc, argv, "--l0-mom", "0.01")), opt_atoi("--l0-warm", opt(argc, argv, "--l0-warm", "100")));   /* --l0-norm ema */
        unet_set_gn_ema(d->u, (float)opt_atof("--gn-ema-mom", opt(argc, argv, "--gn-ema-mom", "0.01")), opt_atoi("--gn-ema-warm", opt(argc, argv, "--gn-ema-warm", "500")));   /* --gn-ema 1 (a resume: the checkpoint's) */
        unet_set_wd_nonconv(d->u, (float)opt_atof("--wd-nonconv", opt(argc, argv, "--wd-nonconv", "0")));   /* Muon / ANVIL: no decay on GroupNorm, biases, head */
        unet_set_muon_ext(d->u, muon_c, hyperball, hb_mult);
        unet_set_muon_variant(d->u, ns_mode, normuon, normuon_b2);
        unet_set_muon_vr(d->u, muon_vr);
        unet_set_muon_cautious(d->u, muon_caut);
        unet_set_muon_adapt(d->u, muon_lars, lars_tgt, lars_b, lars_c, muon_dog ? 1 + dog_w : 0, dog_max, muon_lr);
        unet_set_muon_probe(d->u, opt_atoi("--muon-probe", opt(argc, argv, "--muon-probe", "0")), g == 0);   /* the direction probe (unet.c mprobe; logged on --opt-stats lines) */
        unet_set_muon_adapt2(d->u, muon_dog && kap_online, kap_b, autocool, ac_n, ac_m, ac_delta, ac_c, ac_decay, ac_floor);
        unet_set_attn_muon_lr(d->u, attn_mlr, attn_mlr_out);
        nn_muon_tc(muon_tc);
        unet_set_muon_qkv_split(d->u, muon_qkv); unet_set_muon_wd_mult(d->u, muon_wd_mult); unet_set_muon_fro(d->u, muon_fro); unet_set_muon_stem_adamw(d->u, muon_stem_adamw);
        nn_muon_scale_rms(muon_rms); nn_muon_scale_mode(muon_spec); nn_muon_cwd(muon_cwd); unet_set_rest_sign(d->u, rest_sign, rest_mult);
        unet_set_muon_ademamix(d->u, mix_a, mix_b3, mix_T > 0 ? mix_T : steps / ((int)strtol(opt(argc, argv, "--accum", "1"), nullptr, 10) > 0 ? (int)strtol(opt(argc, argv, "--accum", "1"), nullptr, 10) : 1)   /* (lenient: --accum auto is 1 here, validated below) */);
        unet_set_muon_kron(d->u, muon_kron, kron_b2, kron_eps, kron_every);
        if (trunk_lr != 1.f) unet_set_trunk_lr(d->u, trunk_lr);
        if (init_lr != 1.f) unet_set_init_lr(d->u, init_lr);
        /* fp16 logits in their own buffer (MX activations; the losses read them as unet_logits_h16 says): 11 unwrap heads at P 384
           are 2.5 GB in fp32. Not for half-resolution nets (the losses read the fp32 upsampled copy) or sheet nets; UFSM_LOGITS32=1 */
        unet_set_fp16_logits(d->u, (!g_half || g_pkf) && !g_sheet && !ufsm_env_on("UFSM_LOGITS32"));
        if (g_lat_have) unet_set_lat_basis(d->u, g_lat_bas, g_lat_gain, g_lat_c, g_lat_step);
        if (resume) {
            { char sig[256]; heads_sig(task, sig, sizeof sig);   /* before the load: a shape mismatch there would hide the reason */
              if (heads_check(resume, sig, opt_atoi("--resume-heads-change", opt(argc, argv, "--resume-heads-change", "0")))) return 2; }
            const int grow = opt_atoi("--grow-head", opt(argc, argv, "--grow-head", "0"));   /* band_affinity warm start from a recto checkpoint */
            if (cfg.emb_lev) unet_init(d->u, seed + 1);   /* (a checkpoint without the side head gets this init inserted for it: unet_load copies
                                                              the block from u->p, which unet_create leaves unset -- zeros froze the 11-12 unissl
                                                              run at ssl std 0 with no targets; every loaded parameter is overwritten) */
            step0 = grow ? unet_load_grow(d->u, resume, 1, 1.f) : unet_load(d->u, resume);
            if (step0 < 0) { fprintf(stderr, "cannot load %s\n", resume); return 1; }
            if (opt_reset) { unet_reset_opt(d->u); if (g == 0) fprintf(stderr, "--opt-reset 1: the optimizer state (AdamW m / v, Muon momentum) starts at zero\n"); }
            step_loaded = step0;
            if (opt_atoi("--finetune", opt(argc, argv, "--finetune", "0"))) step0 = 0;   /* loaded weights/state, fresh schedule */
            if (unet_cfg_of(d->u)->gn_ema) {   /* --gn-ema-warm / --gn-ema-mom given: they replace the checkpoint's (unet_load restored those; 2026-11-13
                                                  try2 / try3 blew up when the training forward switched to the running statistics at step 501: a
                                                  warm-up beyond the run keeps it on batch statistics, the running ones still updated for predict) */
                const char *w = opt(argc, argv, "--gn-ema-warm", nullptr), *m = opt(argc, argv, "--gn-ema-mom", nullptr);
                if (w || m) { unet_gn_ema_override(d->u, m ? (float)opt_atof("--gn-ema-mom", m) : -1.f, w ? opt_atoi("--gn-ema-warm", w) : -1);
                              if (g == 0) fprintf(stderr, "gn_ema: the command line's%s%s%s%s replace the checkpoint's (warm-up %d: the training forward %s)\n", w ? " --gn-ema-warm " : "", w ? w : "",
                                                  m ? " --gn-ema-mom " : "", m ? m : "", unet_gn_ema_warm(d->u), step0 >= unet_gn_ema_warm(d->u) ? "on the running statistics" : "on batch statistics"); }
            }
            {   /* --fstem-reset-at S (2026-11-11, the fstem forward fix): resuming from step S, the fine stem starts again neutral (unet_init's stem:
                   its weights had learnt under a forward that covered only part of each row); one-shot by step, so later relaunches keep it */
                const long fr = opt_atol("--fstem-reset-at", opt(argc, argv, "--fstem-reset-at", "-1"));
                if (fr >= 0 && step0 == fr) { if (unet_fstem_reset(d->u, seed + 7)) { fprintf(stderr, "--fstem-reset-at: the net has no fine stem\n"); return 2; }
                    if (g == 0) fprintf(stderr, "--fstem-reset-at %ld: the fine stem re-initialised (W1 He, b1 / projection 0, optimizer state 0)\n", fr); }
            }
            if (sheet_init && unet_start_sheet(d->u)) return 2;
            if (g == 0 && init_lr != 1.f) fprintf(stderr, "--init-lr-mult %g: %zu of %zu parameters inherited (from %s)\n", init_lr, unet_inherited(d->u), unet_nparams(d->u), resume);
        } else {
            unet_init(d->u, seed + 1); /* deterministic: every GPU starts identical */
            if (g_restore) unet_zero_head(d->u);   /* residual net: output == input at step 0 */
            const char *init_from = opt(argc, argv, "--init-from", nullptr);   /* partial warm start from another architecture */
            int widened = 0, subkeep = 0;   /* subkeep: the donor's head rows [0, subkeep) were copied (a lat_guide 64 donor of the same head shape, or a --lat-sub prefix) */
            if (init_from) {
                unet_set_init_shift(opt_atoi("--init-shift", opt(argc, argv, "--init-shift", "0")));   /* a latent-grid net from a voxel donor: --init-shift 2 */
                int rows[512];   /* --verso: recto copied into the verso channel, the donor's other rows (affinities) shifted up */
                if (g_verso) { unet_cfg dc; int ds; if (unet_peek(init_from, &dc, &ds)) { fprintf(stderr, "cannot read %s\n", init_from); return 1; }
                    rows[0] = 0; rows[1] = g_verso_zero ? -1 : 0;
                    for (int co = 2; co < cfg.cout; co++) rows[co] = dc.cout == cfg.cout ? co : co - 1 < dc.cout ? co - 1 : -1;
                    if (dc.cout == cfg.cout && g_aff) { fprintf(stderr, "--verso --init-from: %s already has %d outputs; use --resume\n", init_from, dc.cout); return 1; } }
                const char *hm = opt(argc, argv, "--head-map", nullptr);   /* explicit donor row per output channel (-1 fresh), e.g. 0,2,3,4,5,6,7,-1 */
                int w4map = 0, fib_fresh = 0;   /* unwrap2 from a task unwrap donor (recto, ink, phase 2-3, normal / density 4-10): its rows 2..10 into 0..8, the winding mod 4 fresh */
                if (g_unwrap2 && !hm && !g_verso) {
                    unet_cfg dc; int ds;
                    if (unet_peek(init_from, &dc, &ds)) { fprintf(stderr, "cannot read %s\n", init_from); return 1; }
                    if (g_single == 2) {   /* --single fib: rows 0-8 from the donor's fibre rows (its "fib_dir" channels: an unwrap2 --fib-head, --single fib
                                              or task surface --fib-dir donor), else fresh (zero weights, bias --fib-bias on H / V) */
                        char *hd = checkpoint_header_line(init_from); const char *fb = hd ? strstr(hd, "\"fib_dir\":{\"version\":1,") : nullptr;
                        const char *ch = fb ? strstr(fb, "\"channels\":{") : nullptr, *dy = ch ? strstr(ch, "\"dyad\":[") : nullptr, *fm = ch ? strstr(ch, "\"family_v\":") : nullptr;
                        int ok = ch && dy && fm;
                        if (ok) { const char *h_ = strstr(ch, "\"H\":"), *v_ = strstr(ch, "\"V\":"); ok = h_ && v_; if (ok) { rows[0] = atoi(h_ + 4); rows[1] = atoi(v_ + 4); }
                                  const char *q = dy + 8; for (int k = 0; k < 6 && ok; k++) { rows[2 + k] = atoi(q); q = strchr(q, k < 5 ? ',' : ']'); ok = q != nullptr; if (q) q++; }
                                  rows[8] = atoi(fm + 11); for (int k = 0; k < 9; k++) ok &= rows[k] >= 0 && rows[k] < dc.cout; }
                        free(hd);
                        if (!ok) for (int k = 0; k < 9; k++) rows[k] = -1;
                        w4map = 5; fib_fresh = !ok;
                        if (g == 0) { fprintf(stderr, "init-from: --single fib: head rows 0-8 <- "); if (ok) for (int k = 0; k < 9; k++) fprintf(stderr, "%d%s", rows[k], k < 8 ? "," : " (the donor's fibre rows)\n"); else fprintf(stderr, "fresh (the donor has no fibre rows)\n"); }
                    } else if (g_single) {   /* --single ink: the head's one row from the donor's ink row (an unwrap2 --ink-head or --single donor), else fresh */
                        const int dink = checkpoint_ink_channel(init_from);
                        rows[0] = dink >= 0 && dink < dc.cout ? dink : -1;
                        w4map = rows[0] >= 0 ? 5 : 6;   /* (6: the ink row fresh below: zero weights, the prior bias) */
                        if (g == 0) fprintf(stderr, "init-from: --single ink: head row 0 <- %s\n", rows[0] >= 0 ? "the donor's ink row" : "fresh (the donor has no ink row)");
                    } else if (checkpoint_unwrap_version(init_from) == 1 && dc.cout >= 11) {
                        for (int co = 0; co < cfg.cout; co++) rows[co] = co < 9 ? co + 2 : -1;
                        w4map = 1;
                        if (g == 0) fprintf(stderr, "init-from: task unwrap donor: head rows 2-10 (phase, normal, density) -> 0-8, rows 9-10 (winding mod 4) fresh%s\n", g_ink2 ? ", row 11 (ink) fresh: zero weights, prior bias (the donor's ink row 1 was not trained on)" : "");
                    } else if ((g_ink2 || g_rv == 2) && checkpoint_unwrap_version(init_from) == 2 && dc.cout == 11 && cfg.cout <= 16) {   /* --ink-head / --rv 2 from a plain unwrap2 donor (wind96) */
                        for (int co = 0; co < cfg.cout; co++) rows[co] = co < 11 ? co : -1;
                        w4map = 2;
                        if (g == 0 && g_rv != 2) fprintf(stderr, "init-from: task unwrap2 donor: head rows 0-10 copied, row %d (ink) fresh: zero weights, bias %g\n", g_ink2_ch, opt_atof("--ink-bias", opt(argc, argv, "--ink-bias", "-2")));
                        else if (g == 0) fprintf(stderr, "init-from: task unwrap2 donor: head rows 0-10 copied, rows 11-%d (%s%s) fresh: zero weights, prior bias\n", cfg.cout - 1, g_ink2 ? "ink " : "", "rv");
                    } else if (checkpoint_unwrap_version(init_from) == 2 && dc.cout > 11 && (g_rv == 2 || g_ink2) && unwrap2_heads_moved(init_from)) {
                        /* an unwrap2 donor of the same width whose named heads sit elsewhere: rows by head, not by position. u1 (rv at 11-12, no
                           ink) -> U2 (ink 11, rv 12-13): the positional copy gave U2's rv U1's verso row and an untrained pad row (rv bce 0.57 at
                           step 50 against U1's 0.36), and the ink reset overwrote U1's recto row (2026-11-12). The donor's header names its rv
                           pair ("rv":{"version":2,"recto":R}) and ink ("unwrap":{.."ink":C}); rows 0-10 and the sub-cell rows keep their place */
                        char *hd = checkpoint_header_line(init_from);
                        const char *r2 = hd ? strstr(hd, "\"rv\":{\"version\":2,\"recto\":") : nullptr, *uw = hd ? strstr(hd, "\"unwrap\":{\"version\":2") : nullptr, *ik = uw ? strstr(uw, "\"ink\":") : nullptr;
                        const int drv = r2 ? atoi(r2 + strlen("\"rv\":{\"version\":2,\"recto\":")) : -1, dink = ik ? atoi(ik + strlen("\"ink\":")) : -1; free(hd);
                        for (int co = 0; co < cfg.cout; co++) rows[co] = co < 11 || (co >= LBASE && dc.cout == cfg.cout) ? co : -1;
                        if (g_rv == 2) for (int k = 0; k < 2; k++) rows[g_rv_ch + k] = drv >= 0 ? drv + k : -1;
                        if (g_ink2) rows[g_ink2_ch] = dink;
                        if (g_fibh && g_fib_ch + 9 > dc.cout) { fib_fresh = 1; for (int k = 0; k < 9; k++) rows[g_fib_ch + k] = -1; }   /* (fibre rows the donor lacks: fresh as in the fibre branch) */
                        w4map = dink >= 0 ? 5 : 4;   /* (4: the ink row fresh below: zero weights, the prior bias) */
                        if (g == 0) { fprintf(stderr, "init-from: unwrap2 donor by head: rows 0-10 kept"); if (g_rv == 2) fprintf(stderr, ", rv %d-%d <- donor %d-%d%s", g_rv_ch, g_rv_ch + 1, drv, drv + 1, drv < 0 ? " (none: fresh)" : "");
                                      if (g_ink2) fprintf(stderr, ", ink %d <- %s", g_ink2_ch, dink >= 0 ? "the donor's ink row" : "fresh"); if (fib_fresh) fprintf(stderr, ", fibre %d-%d fresh", g_fib_ch, g_fib_ch + 8); if (LBASE < cfg.cout) fprintf(stderr, ", rows %d-%d by position", LBASE, cfg.cout - 1); fprintf(stderr, "\n"); }
                    } else if (g_fibh && checkpoint_unwrap_version(init_from) == 2 && dc.cout == g_fib_ch) {   /* --fib-head from the same layout without it (u1): rows kept, the fibre rows fresh */
                        for (int co = 0; co < cfg.cout; co++) rows[co] = co < dc.cout ? co : -1;
                        w4map = 3;
                        if (g == 0) fprintf(stderr, "init-from: head rows 0-%d copied, rows %d-%d (fibre head) fresh: zero weights, bias %s (masks) / 0 (direction)\n", dc.cout - 1, g_fib_ch, g_fib_ch + 8, opt(argc, argv, "--fib-bias", "-2"));
                    }
                }
                if (opt_atoi("--init-widen", opt(argc, argv, "--init-widen", "0"))) {   /* a narrower, shallower donor's function in this net (unet_init_widen, DESIGN 2026-11-14) */
                    unet_cfg dc; int ds; if (unet_peek(init_from, &dc, &ds)) { fprintf(stderr, "cannot read %s\n", init_from); return 1; }
                    char *hd = checkpoint_header_line(init_from);
                    const char *r2 = hd ? strstr(hd, "\"rv\":{\"version\":2,\"recto\":") : nullptr, *uw = hd ? strstr(hd, "\"unwrap\":{\"version\":2") : nullptr, *ik = uw ? strstr(uw, "\"ink\":") : nullptr;
                    const int drv = r2 ? atoi(r2 + strlen("\"rv\":{\"version\":2,\"recto\":")) : -1, dink = ik ? atoi(ik + strlen("\"ink\":")) : -1; free(hd);
                    const int dbase = g_lat_guide == 64 && dc.lat_guide == 64 ? unet_lat_sbase(&dc) : g_lat_guide == 64 && dc.cout > 128 ? dc.cout - 128 : dc.cout;   /* the donor's interpolated outputs (its sub-cell rows after them) */
                    for (int co = 0; co < cfg.cout; co++) rows[co] = co < 11 && co < dbase ? co : g_lat_guide == 64 && co >= LBASE && dbase + co - LBASE < dc.cout ? dbase + co - LBASE : -1;
                    if (g_rv == 2) for (int k = 0; k < 2; k++) rows[g_rv_ch + k] = drv >= 0 ? drv + k : -1;
                    if (g_ink2) rows[g_single ? 0 : g_ink2_ch] = dink;   /* (--single: the one row) */
                    if (g_fibh) for (int k = 0; k < 9; k++) rows[g_fib_ch + k] = -1;
                    int frows[16] = {0};   /* the fine stem's outputs: channels 0-1 and 9.. of each net, mapped through the head rows */
                    if (cfg.fstem) { int dl[16], nd = 0; for (int ch = 0; nd < dc.fstem_out && ch < dbase; ch++) if (ch < 2 || ch >= 9) dl[nd++] = ch;
                        for (int k = 0, ch = 0; k < cfg.fstem_out && ch < cfg.cout; ch++) if (ch < 2 || ch >= 9) { frows[k] = -1; for (int q = 0; q < nd; q++) if (rows[ch] == dl[q]) frows[k] = q; k++; } }
                    const int nt = unet_init_widen(d->u, init_from, rows, cfg.fstem ? frows : nullptr);
                    if (nt < 0) { fprintf(stderr, "cannot widen %s into this net\n", init_from); return 1; }
                    if (g_ink2 && dink < 0) unet_head_row_reset(d->u, g_single ? 0 : g_ink2_ch, (float)opt_atof("--ink-bias", opt(argc, argv, "--ink-bias", "-2")));
                    if (g_fibh) for (int k = 0; k < 9; k++) unet_head_row_reset(d->u, g_fib_ch + k, k < 2 ? (float)opt_atof("--fib-bias", opt(argc, argv, "--fib-bias", "-2")) : 0.f);
                    if (g_rv == 2 && drv < 0) for (int k = 0; k < 2; k++) unet_head_row_reset(d->u, g_rv_ch + k, (float)opt_atof("--rv-bias", opt(argc, argv, "--rv-bias", "0")));
                    if (g == 0) { fprintf(stderr, "init-widen: head rows 0-10 kept"); if (g_rv == 2) fprintf(stderr, ", rv %d-%d <- %d-%d", g_rv_ch, g_rv_ch + 1, drv, drv + 1);
                                  if (g_ink2) fprintf(stderr, ", ink %d %s", g_ink2_ch, dink >= 0 ? "<- the donor's" : "fresh"); if (g_fibh) fprintf(stderr, ", fibre %d-%d fresh", g_fib_ch, g_fib_ch + 8);
                                  if (g_lat_guide == 64) fprintf(stderr, ", sub-cell rows %d-%d <- %d-%d", LBASE, cfg.cout - 1, dbase, dc.cout - 1); fprintf(stderr, "\n"); }
                    if (g == 0 && init_lr != 1.f) fprintf(stderr, "--init-lr-mult %g: %zu of %zu parameters inherited\n", init_lr, unet_inherited(d->u), unet_nparams(d->u));
                    widened = 1;
                } else {
                if (hm) { int k = 0; char *t = strdup(hm); for (char *q = strtok(t, ","); q && k < 64; q = strtok(nullptr, ",")) rows[k++] = atoi(q); free(t);
                    if (k != cfg.cout) { fprintf(stderr, "--head-map has %d rows, the network %d outputs\n", k, cfg.cout); return 2; } }
                int grow = 0;   /* --lat-sub from a donor with fewer sub-cell outputs (try9: the phase pair): rows by position up to its cout, the new sub-cell rows zero below */
                if (!hm && !g_verso && !w4map && g_lat_guide == 64 && g_lat_nsub) { unet_cfg gc_; int gs_;
                    if (!unet_peek(init_from, &gc_, &gs_) && gc_.half_res == 3 && gc_.lat_guide == 64 && gc_.cout < cfg.cout && unet_lat_sbase(&gc_) == LBASE) {
                        int pre = 1; for (int k = 0; k < unet_lat_nsub(&gc_); k++) pre &= unet_lat_subch(&gc_, k) == g_lat_sub[k];
                        if (pre) { grow = gc_.cout; for (int co = 0; co < cfg.cout; co++) rows[co] = co < grow ? co : -1;
                            if (g == 0) fprintf(stderr, "init-from: --lat-sub: head rows 0-%d by position, the new sub-cell rows %d-%d start at zero\n", grow - 1, grow, cfg.cout - 1); } } }
                const int nt = g_verso || hm || w4map || grow ? unet_init_from_map(d->u, init_from, rows) : unet_init_from(d->u, init_from);
                if (nt < 0) { fprintf(stderr, "cannot initialise from %s\n", init_from); return 1; }
                if (g_lat_guide == 64) { unet_cfg sc_; int ss_;   /* (2026-11-19: the reset below zeroed a sub-cell donor's copied rows on every plain --init-from: try9 warm starts began on the interpolated head) */
                    subkeep = grow ? grow : !unet_peek(init_from, &sc_, &ss_) && sc_.half_res == 3 && sc_.lat_guide == 64 && sc_.cout == cfg.cout && (!(g_verso || hm || w4map) || rows[LBASE] == LBASE) ? cfg.cout : 0; }
                if (w4map == 3 || fib_fresh) for (int k = 0; k < 9; k++) unet_head_row_reset(d->u, g_fib_ch + k, k < 2 ? (float)opt_atof("--fib-bias", opt(argc, argv, "--fib-bias", "-2")) : 0.f);
                if (w4map && w4map != 3 && w4map != 5 && g_ink2) unet_head_row_reset(d->u, g_single ? 0 : g_ink2_ch, (float)opt_atof("--ink-bias", opt(argc, argv, "--ink-bias", "-2")));   /* (a fresh ink row: zero weights, the prior bias; the donor's function elsewhere) */
                {   /* --rv 2 from a donor without its pair (a plain unwrap2 net, or a latent net whose interpolated rows 11-15 never trained): fresh rv rows, bias --rv-bias */
                    char *hd = checkpoint_header_line(init_from); const int had = hd && strstr(hd, "\"rv\":{\"version\":2"); free(hd);
                    if (g_rv == 2 && !had && !hm) { for (int k = 0; k < 2; k++) unet_head_row_reset(d->u, g_rv_ch + k, (float)opt_atof("--rv-bias", opt(argc, argv, "--rv-bias", "0"))); if (g == 0) fprintf(stderr, "init-from: rv rows %d-%d fresh (zero weights, bias %s)\n", g_rv_ch, g_rv_ch + 1, opt(argc, argv, "--rv-bias", "0")); }
                    if (g_ink2 && !w4map && !hm && g_lat_guide == 64) { hd = checkpoint_header_line(init_from); const int hink = hd && strstr(hd, "\"ink\":"); free(hd);
                        if (!hink) { unet_head_row_reset(d->u, g_ink2_ch, (float)opt_atof("--ink-bias", opt(argc, argv, "--ink-bias", "-2"))); if (g == 0) fprintf(stderr, "init-from: ink row %d fresh\n", g_ink2_ch); } }
                }
                if (g == 0) fprintf(stderr, "initialised %d layer tensors from %s (the rest fresh)\n", nt, init_from);
                if (g == 0 && init_lr != 1.f) fprintf(stderr, "--init-lr-mult %g: %zu of %zu parameters inherited\n", init_lr, unet_inherited(d->u), unet_nparams(d->u));
                }
            }
            if (g_lat_guide == 64 && subkeep > LBASE && g == 0) fprintf(stderr, "sub-cell head: outputs %d-%d from the donor\n", LBASE, subkeep - 1);
            if (g_lat_guide == 64 && !widened && subkeep > LBASE) for (int co = subkeep; co < cfg.cout; co++) unet_head_row_reset(d->u, co, 0.f);   /* (--lat-sub growth: the new rows) */
            if (g_lat_guide == 64 && !widened && !subkeep) {   /* the sub-cell outputs start at zero (--init-widen: the donor's sub-cell rows): the net begins as the interpolated head (random rows gave a 4-voxel lattice wherever the labels do not reach) */
                for (int co = LBASE; co < cfg.cout; co++) unet_head_row_reset(d->u, co, 0.f);
                if (g == 0) fprintf(stderr, "sub-cell head: outputs %d-%d start at zero\n", LBASE, cfg.cout - 1);
            }
            if (g_sheet && unet_start_sheet(d->u)) return 2;
        }
        if (wq) unet_set_wq(d->u, wq);
        d->teacher = nullptr; d->vsoft = d->vanch = nullptr; d->vmask = d->vw = nullptr; d->vscratch = nullptr; d->verso_loss = 0;
        if (g_verso && !g_verso_self) {   /* frozen teacher: --verso-teacher-ckpt CKPT (warm-start mapping as --init-from), else the starting weights */
            const size_t np = unet_nparams(d->u); d->teacher = nn_malloc(np * 4);
            const char *tp = opt(argc, argv, "--verso-teacher-ckpt", nullptr);
            if (tp) {
                unet *tu = unet_create(&cfg); unet_cfg tc; int ts;
                if (unet_peek(tp, &tc, &ts)) { fprintf(stderr, "cannot read %s\n", tp); return 1; }
                int trows[16]; trows[0] = 0; trows[1] = 0;
                for (int co = 2; co < cfg.cout; co++) trows[co] = tc.cout == cfg.cout ? co : co - 1 < tc.cout ? co - 1 : -1;
                if (tc.cout == cfg.cout) for (int co = 0; co < cfg.cout; co++) trows[co] = co;
                if (unet_init_from_map(tu, tp, trows) < 0) { fprintf(stderr, "cannot load the verso teacher %s\n", tp); return 1; }
                nn_d2d(d->teacher, unet_live_params(tu), np * 4); unet_free(tu);
                if (g == 0) fprintf(stderr, "verso: frozen teacher from %s\n", tp);
            } else nn_d2d(d->teacher, unet_live_params(d->u), np * 4);
        }
        if (split) { unet_set_split(d->u, g, g_lsplit ? g_h0 / 4 : g_h0, split_halo);   /* (--lat: the trunk's halo in cells) */ if (!getenv("UFSM_SPLIT_SYNC")) unet_set_split_async(d->u, split_halo_begin, split_halo_end);
                    if (g_split_top) unet_set_split_top(d->u, g_split_top, split_gather);
                    if (cfg.gfilm) unet_set_gfilm_reduce(d->u, gf_dg_reduce, nullptr, 0, 0); }
        const char *e = nn_check(); if (e) { fprintf(stderr, "GPU %d: %s\n", d->dev, e); return 1; }
    }
    int lean = getenv("UFSM_LEAN") ? atoi(getenv("UFSM_LEAN")) : 0;   /* lean: one device batch buffer (no upload overlap), the logit
                                                                     gradient in the model's gradient buffer, logits in A */
    if (resume) fprintf(stderr, "resumed %s at step %d\n", resume, step0);
    g_lat_js0 = 0x7f4a7c159e3779b9ull ^ (seed + 0x9E3779B97F4A7C15ull * (uint64_t)step0);   /* train#11: --lat-step-jitter's generator from the seed and the
                                                                   resumed step, as the sampler's (a restart no longer replays the run's first draws; seed 0 step 0: the old stream) */
    if (!g_lat_js0) g_lat_js0 = 0x7f4a7c159e3779b9ull;
    if (plan) {
        if (!has_cover) coverage.base_step = step0;
        if ((uint64_t)coverage.base_step + coverage.count > INT_MAX || step0 != coverage.base_step + (int)coverage.cursor) { fprintf(stderr, "cover checkpoint step/cursor mismatch\n"); return 2; }
        steps = coverage.base_step + (int)coverage.count; schedule_start = coverage.base_step;
        if (coverage.cursor == coverage.count) { fprintf(stderr, "cover already complete\n"); return 2; }
        fprintf(stderr, "finite cover: %llu/%llu committed tiles, SHA256 %s, final step %d\n", (unsigned long long)coverage.cursor, (unsigned long long)coverage.count, coverage.sha256, steps);
    }
    if (schedule_start > step0) { fprintf(stderr, "schedule-start cannot follow the resumed step\n"); return 2; }
    if (stop_at && (stop_at <= step0 || stop_at > steps)) { fprintf(stderr, "stop-at must follow the resumed step and not exceed the final step\n"); return 2; }
    if (sheet_init && !schedule_start) schedule_start=step0;
    if (schedule_start>=steps || (sheet_ck && schedule_start!=saved_sheet_start)) {
        fprintf(stderr,"invalid or changed winding schedule origin\n"); return 2;
    }
    {   /* --mem auto (default): the cheapest storage mode whose training buffers fit next to what is already allocated on every
           GPU; an explicit UFSM_CHUNK_UP / UFSM_RECOMPUTE / UFSM_GRAD_MX8 or --mem default keeps the env / built-in modes */
        /* the logit gradient in place over the fp16 logits: every loss's gradient pass reads an element's logit (and stats of an earlier
           pass) before writing its gradient there; not with readers of other channels' logits after a loss (count loss, cond accuracy),
           the tolerance band, affinities, half-resolution or sheet nets. -22 B per voxel at 11 outputs. UFSM_GL_SEPARATE=1: own buffer */
        g_gl_inplace = !g_restore && (!g_half || g_pkf) && !g_sheet && !g_aff && !g_cond && g_count_lambda == 0.f && !nn_get_loss_tol() && g_g16 && !ufsm_env_on("UFSM_LOGITS32") && !ufsm_env_on("UFSM_GL_SEPARATE");
        /* head slabs (head_slab_pass): the production unwrap layout (11 outputs, every channel trained by one of its four losses), B 1,
           whole windows, MX activations; -22 B (logits) - 11 B (derived targets) per voxel. UFSM_HEAD_SLAB=0: whole-window head and losses;
           UFSM_HEAD_SLAB_Z: planes per slab (32) */
        g_head_slab = g_gl_inplace && g_unwrap && B == 1 && (!split || g_lsplit) && !g_verso && !g_pap_head && g_side == 2 && g_side_nc == 2
                      && (g_unwrap2 ? g_side_ch == 0 && g_norm_ch == 2 && g_w4_ch == 9 : g_side_ch == 2 && g_norm_ch == 4) && g_cout == 11 + g_ink2 + 2 * (g_rv == 2) + 9 * g_fibh + g_dvn + (g_pad_ch >= 0 ? g_cout - g_pad_ch : 0) && (unet_act_mx() || nn_get_act_bf16()) && (cfg.widths[0] == 32 || (g_unwrap2 && cfg.widths[0] == 16) || g_lat || (g_single && cfg.widths[0] == 8)) && !(getenv("UFSM_HEAD_SLAB") && !atoi(getenv("UFSM_HEAD_SLAB")));   /* (the fused
                                                                                                     slab head backward takes exactly 32 inputs) */
        g_tm_unused = g_unwrap2 && g_head_slab && !g_ds && !ufsm_env_on("UFSM_TM_KEEP");   /* (the unwrap2 head slabs read only the side / winding planes) */
        if (g_erf_every > 0 && !g_head_slab) { fprintf(stderr, "--erf-every: the probe reads the head per slab (task unwrap2, B 1, MX activations, the head-slab path on; not --lat: UFSM_ERF there)\n"); return 2; }
        if (g_single && !g_head_slab) { fprintf(stderr, "--single needs the head-slab loss path (task unwrap2, B 1, no --split / --deep-sup, MX activations, level-0 width 16 or 32; UFSM_HEAD_SLAB on)\n"); return 2; }
        if (g_lat && !g_head_slab) { fprintf(stderr, "--lat needs the head-slab loss path (task unwrap2, B 1, no --split / --deep-sup, MX activations; UFSM_HEAD_SLAB on)\n"); return 2; }   /* (its head runs whole on the cell grid: any level-0 width) */
        if (g_rv && !g_head_slab) { fprintf(stderr, "--rv needs the head-slab loss path (task unwrap2, B 1, no --split / --deep-sup, MX activations, level-0 width 16 or 32; UFSM_HEAD_SLAB on)\n"); return 2; }
        if (g_fibn && !g_head_slab) { fprintf(stderr, "--fib-normal-lambda needs the head-slab loss path (B 1, no --split / --deep-sup, MX activations, level-0 width 16 or 32; UFSM_HEAD_SLAB on)\n"); return 2; }
        if (g_fibh && !g_head_slab) { fprintf(stderr, "--fib-head needs the head-slab loss path (task unwrap2, B 1, no --split / --deep-sup, MX activations; UFSM_HEAD_SLAB on)\n"); return 2; }
        if (g_ink2 && !g_head_slab) { fprintf(stderr, "--ink-head needs the head-slab loss path (task unwrap2, B 1, no --split / --deep-sup, MX activations, level-0 width 16 or 32; UFSM_HEAD_SLAB on)\n"); return 2; }
        g_hs_z = getenv("UFSM_HEAD_SLAB_Z") ? atoi(getenv("UFSM_HEAD_SLAB_Z")) : 32;
        if (g_hs_z < 1) g_hs_z = 1;
        if (g_hs_z > g_Pz) g_hs_z = g_Pz;
        if (g_pg_lambda > 0 && g_head_slab) {   /* pgrad pairs need both ends in one slab (the partner's logits live in another slab's buffer): say how many it costs */
            double dm = 0; for (int k = 0; k < g_pg_nd; k++) dm = g_pg_dist[k] > dm ? g_pg_dist[k] : dm;
            fprintf(stderr, "--pgrad-lambda: pairs crossing a head-slab seam are dropped (<= ~%.1f%% of them at planes per slab %d, dist %.0f; the loss depends on UFSM_HEAD_SLAB_Z)\n", 100. * 0.5 * dm / g_hs_z, g_hs_z, dm);
        }
        g_lat_hs = g_lat && g_head_slab && g_hs_z % 4 == 0 && g_hs_z >= 8 && g_hs_z < g_Pz && !ufsm_env_on("UFSM_LAT_CHECK") && (!getenv("UFSM_LAT_HEAD_STREAM") || ufsm_env_on("UFSM_LAT_HEAD_STREAM"));
        if (g_lsplit && !g_lat_hs) { fprintf(stderr, "--lat 4 --split z: the streamed latent head (UFSM_LAT_HEAD_STREAM on, no UFSM_LAT_CHECK)\n"); return 2; }
        if (ufsm_env_on("UFSM_LAT_XSLAB")) {
            g_xslab = g_lat_hs && g_gpu_aug_want && B == 1 && !split && !g_lsplit && !g_ssl && !(g_dmask > 0.f) &&   /* (--blank: the slab rewrite would put the unblanked CT back under the head's guide) */
                      !(g_lat_dp > 0) && g_lat_guide != 5 && !g_lat_dec && !g_restore && !getenv("UFSM_ERF") && !getenv("UFSM_DUMP_DEV");
            fprintf(stderr, "%slatent grid: UFSM_LAT_XSLAB: %s\n", g_xslab ? "" : "DEFAULTED: ", g_xslab ? "the CT channel in the level-0 gradient buffer until the input conversion, written again per head slab from the kept bytes"
                    : "off (needs the streamed head, --gpu-aug, B 1, one GPU, no --ssl / --lat-direct-p / --lat-guide 5 / --lat-dec / UFSM_ERF / UFSM_DUMP_DEV)");
        }
        g_lat_fuse = g_lat_hs && g_unwrap2 && g_side_ch == 0 && g_norm_ch == 2 && g_w4_ch == 9 && !(g_pg_lambda > 0) && !(g_ptrunc_tau > 0) && !g_fibn && nn_get_loss_grad_h16() && nn_get_f16()   /* (--fib-normal-lambda: the unfused chain; --ink-head fused too since fuse-20261114: the ink channel is outside the group) */
                    
                     && (!getenv("UFSM_LAT_FUSE") || ufsm_env_on("UFSM_LAT_FUSE")) && !g_dvn && !(g_dgap_um > 0);   /* (--density-nll / --density-min-gap-um: the unfused chain, whose density plane they read) */
        if ((g_dvn || g_dgap_um > 0) && !g_head_slab) { fprintf(stderr, "--density-nll / --density-min-gap-um need the head-slab loss path (task unwrap2, B 1, no --verso)\n"); return 2; }
        if ((g_dvn || g_dgap_um > 0) && g_lat_hs && (!getenv("UFSM_LAT_FUSE") || ufsm_env_on("UFSM_LAT_FUSE"))) fprintf(stderr, "density: the latent head's gradient pass unfused (the fused kernel has no variance / gap terms; same arithmetic, slower)\n");
        for (int g = 0; g < ng; g++) unet_set_head_ext(G[g].u, g_head_slab && (!g_lat || g_lat_hs));
        if (g_lat_dec && !g_lat_hs) { fprintf(stderr, "--lat-dec: the latent head stream (not UFSM_LAT_CHECK / UFSM_LAT_HEAD_STREAM=0)\n"); return 2; }
        if (g_fstem && !g_lat_hs) { fprintf(stderr, "--fstem: the latent head stream (head slabs of a multiple of 4 planes; not UFSM_LAT_CHECK / UFSM_LAT_HEAD_STREAM=0)\n"); return 2; }
        if (g_pg_lambda > 0 && !g_head_slab) { fprintf(stderr, "--pgrad-lambda needs the head-slab loss path (task unwrap2, B 1, no --split / --verso)\n"); return 2; }
        if (g_topo_lambda > 0 && (!g_head_slab || !g_unwrap2 || g_side != 2 || g_rv == 1 || g_single || g_lsplit || (g_lat_fuse && g_lat_guide == 5))) {
            fprintf(stderr, "--topo-lambda needs the head-slab loss path with the phase pair (task unwrap2, B 1, not --rv 1 / --single / --split z / the fused guided side head)\n"); return 2; }
        if (g_topo_lambda > 0) fprintf(stderr, "--topo-lambda %g: wrap-count rays from every %d-th voxel per axis, up to %d steps each way along the label's phase normal (rays end at a head-slab seam: %d planes per slab)\n", g_topo_lambda, g_topo_k, g_topo_len, g_hs_z);
        if (g_valP == P && !getenv("UFSM_VALP_FORCE")) g_valP = 0;   /* (UFSM_VALP_FORCE=1: the separate validation network at the training size, a test) */
        if (g_valP) {   /* --val-P: the plain recto-style losses on whole cube windows; validation on GPU 0 */
            if (g_valP < 0 || g_valP > P || g_valP % (1 << (cfg.nlev - 1))) { fprintf(stderr, "--val-P: a positive multiple of %d, at most P (the windows go up through "
                                                                                       "the training batch buffers)\n", 1 << (cfg.nlev - 1)); return 2; }
            if (split || g_Pz != P || g_half || g_aff || g_side || g_unwrap || g_heads || g_ds || g_cond || g_pap_head || g_verso || g_head_slab || g_sheet || g_restore
                || cfg.l0_norm == 2 || nn_get_loss_tol()) {
                fprintf(stderr, "--val-P: whole cube windows and the plain losses only (no --split, --Pz, --half-res, heads, deep supervision, verso, "
                                "side / unwrap / restore / cond / papyrus / band tasks, --tol, --l0-norm ema)\n"); return 2;
            }
            nn_init(G[0].dev);
            g_val_u = unet_create(&cfg);   /* its own buffers (an inference build at N^3); the weights are the training net's (unet_use_params) */
            unet_set_fp16_logits(g_val_u, !ufsm_env_on("UFSM_LOGITS32"));   /* (as the training nets) */
        }
        const char *mm = opt(argc, argv, "--mem", "auto");   /* MX-fp8 gradients passed their stair (3 seeds, mean 0.293 vs 0.294) */
        const int auto16 = g_sheet || !strcmp(mm, "auto16") || !unet_act_mx();   /* sheet reference keeps FP16 stem, hence 16-bit gradients */
        /* MX gradient modes store MX-fp4 activation gradients by default (paired 500-step runs: same step time, -2.9 GB per desk GPU,
           validation loss +0.1..0.8%) where the fp4 kernels apply: widths in 32-channel blocks, an even coarsest level;
           UFSM_GRAD_MX4=0 keeps MX-fp8 */
        {
            /* any P the net takes (a multiple of 2^(nlev-1): P 640 / 704 with 7 levels); the stride-2 weight gradient's gy scales no
               longer need the coarsest width a multiple of 4 */
            int g4ok = P % (1 << (cfg.nlev - 1)) == 0 && g_Pz % (1 << (cfg.nlev - 1)) == 0 && fp4 >= 2 && !*opt(argc, argv, "--policy", "");   /* the fp8 weight gradients of --fp4 1
                                                                                                     (or a --policy) take no MX-fp4 gy */
            /* 16- and 8-channel levels too (paired 2000-step desk check, production recipe: val 0.6506 vs 0.6534 MX-fp8, +3% speed, 5.8 vs 9.7 GB) */
            const int g4n = getenv("UFSM_G4_NARROW") ? ufsm_env_on("UFSM_G4_NARROW") : 1;   /* default on since the paired check (2026-10-15); =0 keeps MX-fp8 there */
            for (int i = 0; i < cfg.nlev; i++) if (cfg.widths[i] % 32 && !(g4n && (cfg.widths[i] == 16 || cfg.widths[i] == 8))) g4ok = 0;
            for (int i = 0; i < cfg.nlev - 1; i++) if (cfg.dec_widths[i] > 0 && cfg.dec_widths[i] % 32 && !(g4n && (cfg.dec_widths[i] == 16 || cfg.dec_widths[i] == 8))) g4ok = 0;
            const int g4 = getenv("UFSM_GRAD_MX4") ? ufsm_env_on("UFSM_GRAD_MX4") : g4ok;
            if (!g4ok && !getenv("UFSM_GRAD_MX4") && fp4 >= 2 && !*opt(argc, argv, "--policy", "")) {   /* (2026-11-20: two ladder nets lost an hour to this silently: ~2x gradient bytes) */
                char bw[256] = ""; size_t nb = 0;
                for (int i = 0; i < cfg.nlev; i++) if (cfg.widths[i] % 32 && !(g4n && (cfg.widths[i] == 16 || cfg.widths[i] == 8))) nb += snprintf(bw + nb, nb < sizeof bw ? sizeof bw - nb : 0, " width[%d]=%d", i, cfg.widths[i]);
                for (int i = 0; i < cfg.nlev - 1; i++) if (cfg.dec_widths[i] > 0 && cfg.dec_widths[i] % 32 && !(g4n && (cfg.dec_widths[i] == 16 || cfg.dec_widths[i] == 8))) nb += snprintf(bw + nb, nb < sizeof bw ? sizeof bw - nb : 0, " dec[%d]=%d", i, cfg.dec_widths[i]);
                if (P % (1 << (cfg.nlev - 1)) || g_Pz % (1 << (cfg.nlev - 1))) nb += snprintf(bw + nb, nb < sizeof bw ? sizeof bw - nb : 0, " P %d not a multiple of %d", P, 1 << (cfg.nlev - 1));
                UFSM_DEFAULTED("activation gradients = MX-fp8, not MX-fp4 (%s; MX-fp4 needs every width and decoder width a multiple of 32 or 8 / 16): about 2x the gradient buffers, and no level-0 A share / three level-0 buffers", bw);
            }
            if (g4 && !g4ok) { fprintf(stderr, "UFSM_GRAD_MX4: MX-fp4 gradients need --fp4 2 (fp4 weight gradients), widths that are multiples of 32 and P divisible by %d\n", 1 << (cfg.nlev - 1)); return 2; }
            unet_set_grad_mx4(g4);
            /* shared encoder a1 (recompute 1) with its host offload by default: ~0.6% step, -22 B per level-0 voxel; UFSM_RC_ENC_A1=0 off */
            unet_set_share_enc_a1(getenv("UFSM_RC_ENC_A1") ? ufsm_env_on("UFSM_RC_ENC_A1") : 1);
        }
        if (!strcmp(mm, "wide")) {
            if (!nn_get_tf32() || !unet_act_mx()) { fprintf(stderr, "--mem wide requires tensor cores and MX activation storage\n"); return 2; }
            unet_set_chunk_up(2); unet_set_recompute(1); unet_set_grad_mx8(1); unet_set_lean(2); unet_set_wide_up_grad(1);
            lean = 2;
            fprintf(stderr, "memory: MX-fp8 gradients, chunked, lean 2, wide finest-level up gradient (explicit mode)\n");
            { char mp[1400]; snprintf(mp, sizeof mp, "%s/precision.txt", out); WRITE_MANIFEST(mp); }
        } else if ((!strcmp(mm, "auto") || !strcmp(mm, "fast") || auto16) && nn_get_tf32() && !getenv("UFSM_CHUNK_UP") && !getenv("UFSM_RECOMPUTE") && !getenv("UFSM_GRAD_MX8")) {
            static const struct { int chunk, rc, gmx, lean, sea; const char *what; int l3; } cand[] = {
                /* by step cost (MX-fp8 gradients passed their 3-seed stair and cost nothing; lean costs ~nothing, the upload is
                   ~3% of a large-window step; recompute 2 ~10%), the 16-bit-gradient modes only for --mem auto16 / 16-bit activations.
                   Model bytes per level-0 voxel / step at 96^3 B2 (--fp4 1): MX-fp8 164 / 26.2 ms, + chunked 148 / 27.2, + recompute 2
                   133 / 29.8; 16-bit default 219 / 26.4, chunked 186 / 27.4, + recompute 2 171 / 29.8. lean 1: one batch buffer, logits
                   in A, logit gradient / targets / mask (/ input) in B; lean 2: no gradient buffer B (each block's incoming gradient
                   buffer serves as B), -17 B */
                {1, 1, 1, 0, 0, "MX gradients"}, {2, 1, 1, 0, 0, "MX gradients, chunked up-part gradient"},
                {2, 1, 1, 1, 0, "MX gradients, chunked, lean"}, {2, 1, 1, 2, 0, "MX gradients, chunked, lean 2"},
                {2, 1, 1, 2, 1, "MX gradients, chunked, lean 2, shared encoder a1"},   /* ~-22 B / level-0 voxel, ~2.5% (encoder conv1 re-run) */
                {2, 1, 1, 2, 1, "MX gradients, chunked, lean 2, shared encoder a1, three level-0 buffers", 1},   /* (unet.l3b: 8- / 16-channel level 0)
                                                                                     -9 B / level-0 voxel at 16 channels, +0.8% step (P512, laptop) */
                {2, 2, 1, 0, 0, "MX gradients, chunked, recompute 2"}, {2, 2, 1, 1, 0, "MX gradients, chunked, recompute 2, lean"},
                {2, 2, 1, 2, 0, "MX gradients, chunked, recompute 2, lean 2"},
                {1, 1, 0, 0, 0, "16-bit gradients"}, {2, 1, 0, 0, 0, "16-bit gradients, chunked up-part gradient (UFSM_CHUNK_UP=2)"},
                {2, 2, 0, 0, 0, "16-bit gradients, chunked, recompute 2"}, {2, 2, 0, 1, 0, "16-bit gradients, chunked, recompute 2, lean"},
                {2, 2, 0, 2, 0, "16-bit gradients, chunked, recompute 2, lean 2"}};
            /* shared encoder a1 in every mode where it applies (recompute 1): with its host offload ~0.6% step for -22 B per
               level-0 voxel (desk slab -1.66 GB per GPU); default on, UFSM_RC_ENC_A1=0 off */
            const int sea_force = getenv("UFSM_RC_ENC_A1") ? ufsm_env_on("UFSM_RC_ENC_A1") : 1;
            const int nc = (int)(sizeof cand / sizeof cand[0]);
            /* the search order: --mem auto takes the smallest recompute-1 mode that fits (lean 2, chunked, shared a1: production
               P 384 12.75 -> 10.47 GB per GPU for ~2% throughput, the serialised batch upload; the user: RAM savings by default unless
               they cost massive speed), then the larger recompute-1 ones, then recompute 2 (~10% step for ~0.3 GB more); --mem fast
               keeps the list order (fastest first) and is PCIe-aware: it first tries every mode with no pinned host offloads (encoder
               a1, input, level-0 skip / A share, down outputs, coarse skips: ~2 x 19 B per level-0 voxel over PCIe each step with the
               production net, the bound from ~800 Mvox/s) and no shared encoder a1 (unless the mode is one), then the modes as --mem auto
               builds them */
            static const int ord_small[] = {5, 4, 3, 2, 1, 0, 8, 7, 6, 9, 10, 11, 12, 13};   /* (16-bit modes: list order, no recompute-1 lean ones) */
            const int l3_off = getenv("UFSM_L0_3BUF") && !ufsm_env_on("UFSM_L0_3BUF");   /* (UFSM_L0_3BUF=0: never the three level-0 buffers) */
            const int fastest = !strcmp(mm, "fast");
            tl_mark("labels + model"); size_t fmin = (size_t)-1;
            for (int g = 0; g < ng; g++) { nn_init(G[g].dev); unet_reserve(G[g].u, use_muon, muon_tc); if (g == 0 && use_muon && opt_stats > 0) unet_opt_stats_reserve(G[g].u); if (g_lat && lp_f8w_mixed_reserve()) fprintf(stderr, "memory: the input conv's chunk copies (96 MB) failed\n");
                                           if (g_fstem && nn_fstem_reserve(g_fstem, g_fs_n)) fprintf(stderr, "memory: the fine stem's partial sums failed\n"); }   /* (5.3 MB at 16 -> 16) */
            /* (the lazily allocated optimizer / attention / kernel workspaces exist now, so the free memory below has them out: 2026-11-14 audit) */
            for (int g = 0; g < ng; g++) { nn_init(G[g].dev); size_t f = nn_mem_free(); if (f < fmin) fmin = f; }
            nn_init(G[0].dev);
            if (getenv("UFSM_MEM_FREE_GB") && atof(getenv("UFSM_MEM_FREE_GB")) > 0) {   /* plan for another card's free memory (UFSM_MEM_DRY sizing for a busy GPU) */
                fmin = (size_t)(atof(getenv("UFSM_MEM_FREE_GB")) * 1e9); fprintf(stderr, "memory: UFSM_MEM_FREE_GB: planning for %.2f GB free\n", fmin / 1e9);
            }
            size_t mg_head = 0;   /* multi-GPU headroom per card (default 0.5 GB): peer contexts, gradient exchange and small late scratch */
            if (ng > 1) { const char *h = getenv("UFSM_MG_HEADROOM_GB"); mg_head = (size_t)((h ? atof(h) : 0.5) * 1e9); fmin = fmin > mg_head ? fmin - mg_head : 0; }
            if (mesh_codes_opened() > 0) {   /* the meshes' device stamp (nn_mcodes.cu into-path: one pool context per onfly slot, its slab keys + the gathered
                                                vertex blocks), allocated lazily by the sampler after the plan: w24 2026-11-27 at P 768 those and the
                                                label warp's early plane took the activations' room and step 1 ran out of memory */
                const char *im = getenv("UFSM_MESHCODES_INTO_MB"); const int ns = opt_atoi("--onfly-slots", opt(argc, argv, "--onfly-slots", "2"));
                const size_t r = (size_t)(ns < 1 ? 1 : ns > 4 ? 4 : ns) * (((size_t)(im && atoi(im) > 0 ? atoi(im) : 512) + 512) << 20);
                fmin = fmin > r ? fmin - r : 0;
                fprintf(stderr, "memory: the meshes' device stamp keeps %.2f GB free (%d onfly slot(s))\n", r / 1e9, ns);
            }
            if (g_mil && ink_mil_bytes) {   /* --ink-mil: the MIL sort buffers at the ray cap, allocated lazily on the first MIL window (2026-11-15 try7 one
                                               card: outside the plan, the first such window's cudaMalloc failed on a full card, exit 1 at step 1) */
                g_mil_reserve = ink_mil_bytes(g_mil_max, g_mil_R, g_mil_step);
                fmin = fmin > g_mil_reserve ? fmin - g_mil_reserve : 0;
                fprintf(stderr, "memory: --ink-mil keeps %.2f GB free for its buffers (%d rays x %d samples)\n", g_mil_reserve / 1e9, g_mil_max, ink_mil_samples(g_mil_R, g_mil_step));
            }
            if (g_isf) {   /* --ink-surf: the surface head, patch and feature slabs, allocated after the plan (S3 2026-11-21: depth 5, patch 384 / 512) */
                const size_t r = isf_reserve_bytes(cfg.widths[0], g_isf_P, 2 * g_isf_k + 1, g_isf_depth, g_Pz, P, P);
                fmin = fmin > r ? fmin - r : 0;
                fprintf(stderr, "memory: --ink-surf keeps %.2f GB free (head depth %d, patch %d, %d layers)\n", r / 1e9, g_isf_depth, g_isf_P, 2 * g_isf_k + 1);
            }
            if (g_val_u) {   /* --val-P: the validation copy's inference build at N^3 stays out of the training budget */
                g_val_reserve = unet_infer_bytes(g_val_u, (shape5){B, g_xc, g_valP, g_valP, g_valP});
                g_val_reserve += g_val_reserve * 2 / 5 + ((size_t)256 << 20);   /* (the dry build counts ~3/4 of what it takes: 1.08 GB at 384^3) */
                fmin = fmin > g_val_reserve ? fmin - g_val_reserve : 0;
                fprintf(stderr, "memory: --val-P %d keeps %.2f GB free for the validation network\n", g_valP, g_val_reserve / 1e9);
            }
            if (g_hs_tcache && g_unwrap2 && g_side == 2 && B == 1) {   /* --hs-tcache: its bytes stay out of the plan's budget (allocated at the first training step) */
                const size_t tcr = ((size_t)g_Pz + 128) * P * P * ((size_t)g_side_nc + 1 + (g_rv ? 3 : 0) + 8);   /* (+ 128 planes: the last slab's rounding at any slab depth in use) */
                fmin = fmin > tcr ? fmin - tcr : 0; g_tc_reserve = tcr;
                fprintf(stderr, "memory: --hs-tcache keeps %.2f GB free for the head slabs' derived targets (%d B a voxel)\n", tcr / 1e9, g_side_nc + 1 + (g_rv ? 3 : 0) + 8);
            }
            if (g_ink_dev >= 0 && inkfly_gpu_budget && inkfly_gpu_set_reserve) {   /* the on-the-fly ink chunks on a training card: their budget stays
                out of the plan (2026-11-20 FR1: planned to the last GB, every chunk went to the CPU, 25 % of the sampler's CPU), with a small reserve beside */
                int same = 0; for (int g = 0; g < ng; g++) same |= nn_dev_phys(G[g].dev) == nn_dev_phys(g_ink_dev);
                if (same) {
                    const size_t ib = inkfly_gpu_budget(), rs = (size_t)256 << 20; fmin = fmin > ib + rs ? fmin - ib - rs : 0; inkfly_gpu_set_reserve(rs);
                    fprintf(stderr, "memory: the on-the-fly ink on training GPU %d keeps %.2f GB free (its UFSM_INKFLY_GPU_MB budget %.2f GB + %.2f GB reserve)\n",
                            g_ink_dev, (ib + rs) / 1e9, ib / 1e9, rs / 1e9);
                }
            }
            const shape5 xs = g_lat ? (shape5){B, cfg.cin, g_Pz / 4, P / 4, P / 4} : g_half ? (shape5){B, cfg.cin, P / g_hdiv, P / g_hdiv, P / g_hdiv} : (shape5){B, cfg.cin, split ? g_Dl : g_Pz, P, P};   /* split: this GPU's slab of the window */
            const size_t p3 = p3l;
            int pick = -1, pick_hoff = 1, minc = -1, min_hoff = 1; size_t need = 0, pick_off = 0, pick_need = 0, min_need = (size_t)-1;
            {   /* the batch tail [targets | mask] the three-level-0-buffer layout holds at X3's end (its dry builds size X3 for it) */
                const size_t a256 = 255;
                unet_set_batch_bytes(G[0].u, 0, (((size_t)B * g_tc * p3 + a256) & ~a256) + (((size_t)B * p3 + a256) & ~a256));
            }
            const int pick0 = getenv("UFSM_MEM_PICK") ? atoi(getenv("UFSM_MEM_PICK")) : 0;   /* A/B of the modes: start the search at this candidate */
            /* the fixed term: the CUDA context's lazy growth (module loading at first launch, cuBLAS / cuBLASLt internals, streams, events,
               allocator granularity) + 0.2 GB for other processes. It was 550 MB with the kernels' workspaces inside it ("measured device
               growth"); those are counted per mode now (unet_ws_plan), the optimizer / attention / input-conv ones are allocated before the
               measure (unet_reserve). UFSM_WS_RESIDUAL_MB overrides */
            const size_t ws_residual = (size_t)(getenv("UFSM_WS_RESIDUAL_MB") ? atoi(getenv("UFSM_WS_RESIDUAL_MB")) : 400) << 20;
            size_t pick_grec = 0;
            _Static_assert(sizeof ord_small / sizeof ord_small[0] == sizeof cand / sizeof cand[0], "every mode in the search order");
            for (int pass = fastest ? 0 : 1; pass < 2 && pick < 0; pass++)   /* pass 0 (--mem fast): no host offloads */
            for (int oi = 0; oi < nc && pick < 0; oi++) {
                const int c = pick0 > 0 && pick0 < nc ? (oi ? nc : pick0) : fastest ? oi : ord_small[oi];   /* UFSM_MEM_PICK: that mode only */
                if (c >= nc) break;
                if (cand[c].gmx == auto16) continue;   /* auto: MX gradient modes; auto16: the 16-bit ones */
                if (g_half && !g_pkf && cand[c].lean) continue;   /* (the batch buffers are full resolution, the network's half) */
                if (cand[c].l3 && (l3_off || !pass)) continue;   /* (the three level-0 buffers rely on their host copies) */
                unet_set_host_offloads(pass);
                unet_set_chunk_up(cand[c].chunk); unet_set_recompute(cand[c].rc); unet_set_grad_mx8(cand[c].gmx); unet_set_lean(cand[c].lean); unet_set_share_enc_a1(cand[c].sea || (pass && sea_force));
                unet_set_l0_3buf(cand[c].l3);
                const size_t tb = unet_train_bytes(G[0].u, xs), nbuf = cand[c].lean ? 1 : 2;
                if (cand[c].l3 && !unet_last_dry_l3b()) continue;   /* (not this net: the mode above) */
                const int gin = g_gpu_want && unet_input_converted();   /* this mode's input layout (gpu_input_settle after the pick) */
                const size_t xsc = gin ? 1 : (size_t)g_xc, radb = gin ? (size_t)B * NN_RAD_REC(g_Pw) + (g_xc == 5 && sc.aux_nc > 0 ? 256 + sample_aux_bytes(B, sc.aux_nc) : 0) : 0;   /* (+ the aux boxes) */
                size_t trainer = nbuf * ((size_t)B * xsc * p3 * xbytes() + (size_t)B * g_tc * p3 + (size_t)B * p3) + (cand[c].lean || g_gl_inplace ? 0 : (size_t)B * g_cout * p3 * (g_g16 ? 2 : 4)) + nbuf * radb;
                /* lean 2 (no buffer B): [input | targets | mask] at the end of gout[0] when they fit beside its level-0 gradient (at least w0
                   channels of the MX gradient type; the lean placement below), otherwise the input keeps a buffer of its own ("input separate":
                   8 B per voxel for the 4 fp16 channels, uncounted before) */
                const size_t xinb = (size_t)B * xsc * p3 * xbytes(), batb = (g_pkf && g_pack ? 0 : (size_t)B * g_tc * p3) + (size_t)B * p3;
                const shape5 g0s = {B, cfg.widths[0], (int)(p3 / ((size_t)P * P)), P, P};
                const size_t g0b = cand[c].gmx ? nn_mx_bytes(g0s, unet_grad_mx4() ? 4 : 8) : (size_t)B * cfg.widths[0] * p3 * 2;
                const int l3 = unet_last_dry_l3b();   /* three level-0 buffers: the tail inside X3 (counted), the input in X2 when it fits */
                const int xin_sep = g_restore || (cand[c].lean >= 2 && cand[c].gmx && (l3 ? xinb > g0b : !(unet_input_converted() && g_xfmt && xinb + batb + 8192 <= g0b)));
                if (cand[c].lean) trainer = (cand[c].gmx ? (xin_sep ? xinb : 0) : xinb) + radb   /* batch buffers inside the gradient buffer B / gout[0] (estimate) */
                                            + (g_cout > NCH && !g_gl_inplace ? (size_t)B * g_cout * p3 * (g_g16 ? 2 : 4) : 0)
                                            + (g_head_slab && !g_tm_unused ? (size_t)B * (NCH + 1) * p3 : 0);   /* head slabs: targets and mask outside the gradient buffers */   /* > 2 outputs (affinities, verso): the logit gradient may not fit beside the logits */
                if (g_pkf) trainer = nbuf * (xinb + batb + radb)   /* --half-res pack: the full-resolution batch beside the network (its buffers are
                                                                        the half grid's); the host-built input's half-grid copy */
                                     + (gin ? 0 : (size_t)B * cfg.cin * (p3 / 8) * xbytes());
                /* the fp4 weight gradient's gy records of a whole level-0 layer (lp_gn_silu_bwd_apply_rec, MX-fp4 gradients): 136 B per
                   channel x 256 voxels (~0.5 B per voxel and channel), outside the dry build. 8 / 16-channel levels only with UFSM_GYREC=2
                   (8.5 B per level-0 voxel at 16 channels for ~0 step time there; 8 channels: -2%) */
                /* --split z: none (nn_gn_silu_bwd: the records would hold the halo planes). Deferred GroupNorm applies (UFSM_GN_DEFER, default; not with split / three level-0 buffers): the records of one ~96 MB
                   pre-pass slab at a time instead of a whole layer's (-17 B per level-0 voxel at 32 channels) */
                const int gdef = (getenv("UFSM_GN_DEFER") ? atoi(getenv("UFSM_GN_DEFER")) : 1) && !split && !cand[c].l3 && cfg.widths[0] % 32 == 0;
                const size_t grec = !split && unet_grad_mx4() && (cfg.widths[0] % 32 == 0 || lp_gyrec_narrow()) && (getenv("UFSM_GYREC") ? atoi(getenv("UFSM_GYREC")) : 1)
                                    ? (gdef ? (size_t)100 << 20 : (size_t)B * cfg.widths[0] * (g_lat ? p3 / 64 : p3) * 136 / 256) : 0;   /* (--lat: level 0 is the 4^3-cell grid; the split's whole layer was counted per voxel: 77 GB at P 1024) */
                /* the window's label planes (2026-11-20): what the allocation below takes, one byte per voxel each, nbuf buffers (lean: one): the phase
                   plane (+ the papyrus mask when pm_used), unwrap2's winding + component planes, the aux planes. Before: 4 + 4 + 2 per aux at any
                   lean, i.e. 2x the lean modes' planes and 2 B per voxel too many for the phase (P 704 single ink, lean: the ink plane 0.35 GB, not 0.70) */
                need = grec + tb + tb / 14 + trainer + (nn_get_loss_tol() ? (size_t)B * p3 : 0) + (g_aff ? (size_t)2 * B * p3 : 0) + (g_fibdir > 0 ? (size_t)8 * B * p3 : 0) + (g_unwrap ? (g_head_slab ? (size_t)(g_single ? 0 : nbuf * (1 + pm_used())) * B * p3 + (size_t)g_hs_z * P * P * (g_single ? 2 * g_scout : 2 * g_cout + 11) + 4096 : (size_t)15 * B * p3) + (g_unwrap2 && !g_single ? (size_t)2 * nbuf * B * p3 : 0) + ((size_t)nbuf * g_naux * B * p3 + (size_t)(3 * (g_rv != 0) + 2 * (g_ink2 || (g_fibn && !g_rv)) + 12 * g_fibh) * g_hs_z * P * P) : 0) + (g_cond ? (size_t)7 * B * p3 : 0) + (g_pap_head ? (size_t)4 * B * p3 : 0) + (g_restore ? (size_t)B * p3 * (cand[c].lean ? 5 : 1) + restore_scratch_bytes(g_Pz, P, P, fminf(g_rr.sc_step[0], 4.f)) + 256 : 0) + ws_residual + (split ? (size_t)4 * B * 32 * P * P * 2 : 0) + (g_gpu_aug_want && (gin || g_lat) ? (g_lsplit ? nn_aug_device_bytes_z(P, g_gpu_aug_want >= 2 && !g_w4dev_want ? 2 * P : P, g_Pz, 16) : nn_aug_device_bytes(P) + (g_gpu_aug_want == 2 ? nn_label_warp_device_bytes(P) : 0)) : 0);   /* split: two slots of halo send / receive planes */   /* kernel workspaces: measured device growth / tracked ~1.07 + 0.3 GB, + 0.2 GB margin for other processes */
                const size_t g0lat = g_lat && cand[c].gmx ? nn_mx_bytes((shape5){B, cfg.widths[0], g_Pz / 4, P / 4, P / 4}, unet_grad_mx4() ? 4 : 8) : 0;
                const size_t xinl = g_xslab && cand[c].lean >= 2 && xinb <= g0lat ? p3 + (size_t)(g_hs_z + 2) * P * P * 2 : xinb;   /* (g_xslab: the kept bytes + the slab's planes) */
                if (g_lat) need += (xin_sep ? 0 : xinl) + (g_tm_unused ? 0 : batb) + (g_lat_hs ? ((size_t)LNC * (LGFC < LNC ? 6 : 4) + (size_t)LGFC * 4) * (size_t)(g_hs_z / 4 + 2) * (P / 4) * (P / 4) + (g_lat_fuse ? nn_lat_fuse_part(7, P / 4, P / 4, g_hs_z) : 0) : ((size_t)LNC * 2 + (size_t)LGFC * 4) * (p3 / 64));   /* --lat: the full-resolution batch beside the cell-grid network, the coarse logit gradient (fp32 + 16-bit) */
                if (g_ssl) need += (size_t)g_ssl * g_ssl_S * 5 + (size_t)g_ssl_npts * (g_ssl * 8 + 8) + 4096 + (size_t)g_sslh.nslot * (g_Pz / 4) * (P / 4) * (P / 4)
                                   + (g_ssl_views == 2 ? 2 * ((size_t)g_Pz * P * P * 2 + g_ssl_S * 12 + 65536) : 0);   /* (+ --ssl-heads: a byte per head channel and cell) */
                  /* --ssl: int8 targets + the side head's fp32 gradient, the hinge's
                                                                                                         points (its fp32 outputs are the network's: in the dry build) */
                /* the kernels' device workspaces (2026-11-14 audit net#4; unet_ws_plan): the lp_buf slots (the wide MX-fp4 stride-2 backward-data's
                   ~96 MB MX-fp8 chunks, the fp4 weight gradient's gy pre-pass slabs, GroupNorm partials, prepared weights), the fp4 weight memo,
                   the tensor-core weight copies, the s2b gy copy. Before: the 3 x 96 MB chunks here, the rest inside the fixed 550 MB below or unplanned */
                need += unet_ws_plan(G[0].u, xs, 0, 0, nullptr);
                /* the label stream (g_lstream, decided below by the same conditions): the side / winding / component / ink planes stay on the host;
                   the device holds two slab sets of them instead of the window's (2 buffers each unless lean) */
                if (g_lat && g_head_slab && B == 1 && (g_xs == 1 || g_gpu_want) && xbytes() == 2 && g_side && !(g_pg_lambda > 0) && !(g_count_lambda > 0) && (!getenv("UFSM_LAT_STREAM") || (ufsm_env_on("UFSM_LAT_STREAM") && strcmp(getenv("UFSM_LAT_STREAM"), "check")))   /* (g_xs settles after the planner: --gpu-input wanted = 1 channel) */
                    && !ufsm_env_on("UFSM_PLAN_LABELS_DEV")) {
                    const size_t dev = (size_t)nbuf * (1 + pm_used()) * B * p3 + (g_unwrap2 ? (size_t)2 * nbuf * B * p3 : 0) + (size_t)nbuf * g_naux * B * p3, slabs = (size_t)2 * (4 * g_hs_z + 2 * g_norm_s) * P * P;
                    if (need > dev) need = need - dev + slabs;
                    need += need / 14;   /* measured device peaks ran 3 - 5% over this count (rv 32-wide: 1.88 GB real / 1.82 at P 512, 6.15 / 5.83 at P 896; fp8 96-wide winding 8.84 / 8.27 at P 768; source not found): the 10 B per voxel dropped above was the margin before */
                }
                if (g_mil) need += mil_bytes();
                if (getenv("UFSM_MEM_REPORT") && atoi(getenv("UFSM_MEM_REPORT")) >= 2) {   /* the task term's parts (GB; the window's full-resolution planes, bytes per voxel) */
                    const size_t v = (size_t)B * p3, aug = g_gpu_aug_want && (gin || g_lat) ? (g_lsplit ? nn_aug_device_bytes_z(P, g_gpu_aug_want >= 2 && !g_w4dev_want ? 2 * P : P, g_Pz, 16) : nn_aug_device_bytes(P) + (g_gpu_aug_want == 2 ? nn_label_warp_device_bytes(P) : 0)) : 0;
                    const size_t uwp = g_unwrap ? (size_t)(g_single ? 0 : nbuf * (1 + pm_used())) * v + (g_unwrap2 && !g_single ? (size_t)2 * nbuf * v : 0) + (size_t)nbuf * g_naux * v : 0;
                    const size_t uws = g_unwrap && g_head_slab ? (size_t)g_hs_z * P * P * (g_single ? 2 * g_scout : 2 * g_cout + 11) + (size_t)(3 * (g_rv != 0) + 2 * (g_ink2 || (g_fibn && !g_rv)) + 12 * g_fibh) * g_hs_z * P * P : 0;   /* (fibh: fht 2, fhm 2, fdt 7, fdm 1) */
                    const size_t latb = g_lat ? (xin_sep ? 0 : xinl) + (g_tm_unused ? 0 : batb) : 0;
                    const size_t lath = g_lat && g_lat_hs ? ((size_t)LNC * (LGFC < LNC ? 6 : 4) + (size_t)LGFC * 4) * (size_t)(g_hs_z / 4 + 2) * (P / 4) * (P / 4) + (g_lat_fuse ? nn_lat_fuse_part(7, P / 4, P / 4, g_hs_z) : 0) : 0;
                    const double listed = (double)uwp + uws + aug + latb + lath + (g_mil ? mil_bytes() : 0), task = (double)need - grec - tb - tb / 14 - trainer - ((size_t)550 << 20);
                    fprintf(stderr, "memory plan parts (mode %d, %.0f Mvox): label planes %.2f GB (%.1f B/vox; uint8 codes: phase / side, w4, comp, ink, %d aux) + head slabs %.2f + gpu-aug staging %.2f (%.1f B/vox, uint8 CT / labels)"
                            " + lat batch %.2f (input %s, targets / mask %s) + lat head slab %.2f; the label stream %s; +1/14 margin; task %.2f GB = these %.2f + other %.2f (the planner's other task terms, unlisted)\n",
                            c, v / 1e6, uwp / 1e9, (double)uwp / v, g_naux, uws / 1e9, aug / 1e9, (double)aug / v, latb / 1e9, xin_sep ? "separate" : g_lat ? (xinl < xinb ? "kept bytes + slab planes (UFSM_LAT_XSLAB)" : "own buffer") : "in gout[0]", g_tm_unused ? "unused" : "on device", lath / 1e9,
                            g_lat && g_head_slab && B == 1 && (g_xs == 1 || g_gpu_want) && xbytes() == 2 && g_side ? "replaces the label planes by 2 slab sets" : "off", task / 1e9, listed / 1e9, (task - listed) / 1e9);
                }
                if (ufsm_env_on("UFSM_MEM_REPORT"))   /* the planner's terms of this mode */
                    fprintf(stderr, "memory plan: mode %d (%s%s): network %.2f + workspace %.2f + gy records %.2f + trainer %.2f + task %.2f (the rest of the need: UFSM_MEM_REPORT=2 splits it) + fixed %.2f = %.2f GB\n", c, cand[c].what,
                            pass ? "" : ", no host offloads", tb / 1e9, tb / 14 / 1e9, grec / 1e9, trainer / 1e9, (need - grec - tb - tb / 14 - trainer - ws_residual) / 1e9, (double)ws_residual / 1e9, need / 1e9);
                if (need < min_need) { min_need = need; minc = c; min_hoff = pass; }   /* (no fit: the smallest mode evaluated) */
                if (need <= fmin) { pick = c; pick_hoff = pass; pick_off = unet_last_offload_bytes(); pick_need = need; pick_grec = grec; }
            }
            if (pick >= 0 && fastest && !pick_hoff && !l3_off && (cfg.widths[0] == 8 || cfg.widths[0] == 16) && unet_act_mx() && unet_grad_mx4())   /* (--mem fast never tries them while a no-offload mode fits) */
                UFSM_DEFAULTED("memory mode = %s without host offloads (--mem fast: the three level-0 buffers need the host offloads and are only tried when nothing else fits; --mem auto takes them first)", cand[pick].what);
            if (pick < 0 && ng > 1) {   /* multi-GPU: no try-anyway (the other cards' buffers eat the slack: P 640 on 2 x 16 GB aborted in gn_dsums, 11-03) */
                fprintf(stderr, "memory: no mode fits %.2f GB free per GPU with the %d-GPU headroom (%.2f GB kept; smallest mode needs %.2f GB): refusing "
                        "(use a smaller --P, fewer GPUs, or UFSM_MG_HEADROOM_GB)\n", fmin / 1e9, ng, mg_head / 1e9, (minc >= 0 ? min_need : need) / 1e9);
                return 2;
            }
            if (pick < 0) {   /* (one GPU: try the smallest anyway, said as DEFAULTED, lead 2026-11-28: atlas P 768 needed 11.49 of 7.99 GB and OOMed in its first step) */
                pick = minc >= 0 ? minc : auto16 ? nc - 1 : 8; pick_hoff = minc >= 0 ? min_hoff : 1;
                UFSM_DEFAULTED("memory mode = %s: no mode fits %.2f GB free (smallest needs %.2f GB); trying it anyway (an out-of-memory stops the run: use a smaller --P)",
                               cand[pick].what, fmin / 1e9, (minc >= 0 ? min_need : need) / 1e9);
            }
            else {   /* the mode, its device bytes per level-0 voxel of the window and its PCIe traffic per step */
                const size_t vox = (size_t)B * p3, upb = (size_t)B * (g_gpu_want && unet_input_converted() ? 1 : (size_t)g_xc) * p3 * xbytes()
                                   + (g_pack ? (size_t)B * p3 : (size_t)B * (g_tc + 1) * p3) + (g_gpu_want ? (size_t)B * NN_RAD_REC(g_Pw) : 0);
                fprintf(stderr, "memory: %s%s, %.2f of %.2f GB free per GPU (%.1f B per voxel); per step %.2f GB batch upload, %.2f GB host offloads "
                        "each way (%.1f B per voxel%s)\n", cand[pick].what, fastest ? (pick_hoff ? " (--mem fast: with host offloads)" : " (--mem fast: no host offloads)") : "",
                        pick_need / 1e9, fmin / 1e9, (double)pick_need / (double)vox, upb / 1e9, pick_off / 1e9, (double)pick_off / (double)vox,
                        fastest || !pick_off ? "" : "; --mem fast skips them where the window fits without");
            }
            g_plan_spare = pick >= 0 && pick_need > 0 && fmin > pick_need ? fmin - pick_need : 0;   /* (no mode fit, "trying" the smallest: no spare. 2026-11-13: pick_need 0 there
                                                                                                    made the whole free memory "spare", the label planes then took 6.7 GB of it and the trainer OOMed) */
            unet_set_host_offloads(pick_hoff);
            unet_set_chunk_up(cand[pick].chunk); unet_set_recompute(cand[pick].rc); unet_set_grad_mx8(cand[pick].gmx); unet_set_lean(cand[pick].lean); unet_set_share_enc_a1(cand[pick].sea || (pick_hoff && sea_force));
            unet_set_l0_3buf(cand[pick].l3);
            {   /* the kernels' workspaces of the picked mode allocated on every GPU now, at their bounds (no growth, no cudaFree in a step; a full
                   card fails here), then sealed: a later growth prints "nn_ws: ... grew after the memory plan" (2026-11-14 audit net#4). The
                   fp4 GroupNorm input copy (a whole layer) gets the largest layer within 3/4 of the plan's spare above 256 MB, the same on
                   every GPU (before: whatever each card's free memory allowed at its first call, so the replicas could take different
                   kernels); the gy records their planned bytes */
                (void)unet_train_bytes(G[0].u, xs);   /* (the picked mode's levels) */
                const size_t pre_budget = g_plan_spare > ((size_t)256 << 20) ? (g_plan_spare - ((size_t)256 << 20)) / 4 * 3 : 0;
                size_t pre = 0;
                for (int g = 0; g < ng; g++) { nn_init(G[g].dev); (void)unet_ws_plan(G[0].u, xs, pre_budget, 1, &pre); nn_ws_seal(1); }
                nn_init(G[0].dev);
                g_plan_spare = g_plan_spare > pre ? g_plan_spare - pre : 0;
                lp_gyrec_set_cap(pick_grec);
                fprintf(stderr, "memory: kernel workspaces %.2f GB in the plan, allocated and sealed on every GPU (+ %.2f GB fp4 GroupNorm input copy from the spare)\n",
                        unet_ws_plan(G[0].u, xs, pre_budget, 0, nullptr) / 1e9 - pre / 1e9, pre / 1e9);
            }
            if (unet_share_enc_a1()) fprintf(stderr, "memory: shared encoder a1, %s (default; UFSM_RC_ENC_A1=0 off)\n", unet_a1_offload() ? "offloaded to pinned host memory between its uses" : "conv1 re-run in the backward");
            if (unet_grad_mx4()) fprintf(stderr, "memory: MX gradients stored as MX-fp4 (default; UFSM_GRAD_MX4=0: MX-fp8)\n");
            lean = cand[pick].lean;
            { char mp[1400]; snprintf(mp, sizeof mp, "%s/precision.txt", out); WRITE_MANIFEST(mp); }   /* the planner's modes */
            if (ufsm_env_on("UFSM_MEM_DRY")) { fprintf(stderr, "memory: UFSM_MEM_DRY, exiting after the planner\n"); return 0; }   /* footprints in seconds (with UFSM_MEM_REPORT=1) */
        }
    }
    if (g_half && !g_pkf && lean) { fprintf(stderr, "--half-res: not with the lean memory modes\n"); return 2; }
    gpu_input_settle(&sc, 0, g_tm_unused ? 1 | (!pm_used() ? 2 : 0) | (tm_slot_skip4(split) ? 4 : 0) : 0);   /* (the memory mode is set: the input layout of the batches) */
    if (g_ssl && g_ssl_views == 2 && (!g_gpu_aug || sc.echo_max > 0 || sc.replay > 1 || g_axr || g_view || g_aux_nc)) {   /* (the views are built from the source bytes on the device
                                    with the host's records: an echo / replay re-draws its warp on the device; the axis / view records are the student's) */
        fprintf(stderr, "--ssl-views 2: --gpu-aug (the device-built CT), --echo-max 0, --replay 1, no --attn-pe scroll / --attn-view / --aux-input\n"); return 2; }
    if (newdef && !workers_asked && g_gpu_aug == 2) { workers = 3; sc.nworkers = workers; fprintf(stderr, "sampler: 3 workers (the new-run default with --gpu-aug 2; --workers N sets it)\n"); }
    for (int g = 0; g < ng; g++) {   /* per-GPU batch buffers. lean: one, shared by both slots, inside the model's gradient buffers when
                                        they are large enough: [targets | mask | input if the forward copies it] in B (lean 1: after the
                                        logit gradient) or in gout[0] (lean 2); the logit gradient in B (lean 1) or after the logits in A */
        gpu_state *d = &G[g];
        nn_init(d->dev);
        char *bs = nullptr;
        const size_t p3 = p3l;   /* this GPU's voxels of a window */
        const size_t a256 = 255, glb = ((size_t)B * g_cout * p3 * (g_g16 ? 2 : 4) + a256) & ~a256, tbb = ((size_t)B * g_tc * p3 + a256) & ~a256,
                     mbb = ((size_t)B * p3 + a256) & ~a256, xbb = ((size_t)B * g_xs * p3 * xbytes() + a256) & ~a256;
        const int xin_b = lean && unet_input_converted() && g_xfmt && !g_restore;   /* (restore: the device-built input in its own buffer) */
        char *tail = nullptr;   /* three level-0 buffers: [targets | mask] apart from the input */
        size_t goff = 0;
        int xin_in = 0;
        d->gl = nullptr; d->gl_inside = 0; d->gl_inplace = g_gl_inplace;
        if (lean && !g_restore && !g_lat) {   /* (--lat: the batch is the full-resolution window, the network the cell grid: own buffers. restore: target, mask, input and logit gradient in their own buffers: the MX chunk transient of a
                                       16-channel level 0 does not fit beside them in the gradient buffer) */
            unet_set_batch_bytes(d->u, xin_b ? xbb : 0, tbb + mbb);
            unet_build(d->u, g_lat ? (shape5){B, cfg.cin, g_Pz / 4, P / 4, P / 4} : g_half ? (shape5){B, cfg.cin, P / g_hdiv, P / g_hdiv, P / g_hdiv} : (shape5){B, cfg.cin, split ? g_Dl : g_Pz, P, P}, 1);
            goff = unet_lean_nob(d->u) ? 0 : glb;
            void *l3t = nullptr;
            if (unet_l0_3buf(d->u) && (bs = unet_batch_scratch2(d->u, xin_b ? xbb : 0, tbb + mbb, &l3t))) {   /* three level-0 buffers: the input in X2,
                                                                                                         [targets | mask] at X3's end */
                xin_in = xin_b; tail = (char *)l3t;
            } else if (unet_lean_nob(d->u)) {   /* lean 2: [input | targets | mask] (the input may lie over the logits, see unet_batch_scratch) */
                if (xin_b && (bs = unet_batch_scratch(d->u, xbb, tbb + mbb))) xin_in = 1;
                else bs = unet_batch_scratch(d->u, 0, tbb + mbb);
            } else if (xin_b && (bs = unet_grad_scratch(d->u, goff + tbb + mbb + xbb))) xin_in = 1;
            else bs = unet_grad_scratch(d->u, goff + tbb + mbb);
            if (d->gl_inplace && !unet_logits_h16(d->u)) {   /* the layout kept fp32 logits (narrow nets: A holds them and a 16-bit gradient) */
                d->gl_inplace = 0;
                if (g == 0) fprintf(stderr, "logit gradient: fp32 logits in this layout, gradient beside them instead of in place\n");
            }
            d->gl = d->gl_inplace ? nullptr : unet_logit_grad_scratch(d->u, glb);
            if (d->gl && bs && (char *)d->gl < bs + goff + tbb + mbb + (xin_in ? xbb : 0) && (char *)d->gl + glb > bs) d->gl = nullptr;   /* never over the batch */
            d->bat_lo = bs; d->bat_hi = bs ? bs + goff + tbb + mbb + (xin_in ? xbb : 0) : nullptr;
            if (tail) d->bat_lo = d->bat_hi = nullptr;   /* (three level-0 buffers: no logit gradient scratch to keep off it) */
            d->gl_inside = d->gl != nullptr;
        }
        for (int i = 0; i < 2; i++) {
            if (i && lean) { d->xb[1] = d->xb[0]; d->tb[1] = d->tb[0]; d->mb[1] = d->mb[0]; d->wb[1] = d->wb[0]; d->radb[1] = d->radb[0]; }
            else if (bs) {
                const size_t toff = goff + (unet_lean_nob(d->u) && xin_in ? xbb : 0), xoff = unet_lean_nob(d->u) ? 0 : goff + tbb + mbb;
                char *tp = tail ? tail : bs + toff;
                d->tb[i] = (uint8_t *)tp; d->mb[i] = (uint8_t *)(tp + tbb);
                d->xb[i] = xin_in ? (void *)(bs + xoff) : nn_malloc((size_t)B * g_xs * p3 * xbytes());
                d->wb[i] = nn_malloc((size_t)B * g_tc);
                d->radb[i] = g_gpu_in ? nn_malloc(aux_dev_bytes(B) ? aux_off(B) + aux_dev_bytes(B) : rad_bytes(B)) : nullptr;
            }
            else { d->xb[i] = nn_malloc((size_t)B * g_xs * p3 * xbytes()); d->tb[i] = nn_malloc(g_pkf && g_pack ? 256 : g_lat && g_tm_unused ? 256 : (size_t)B * g_tc * p3);   /* (the direct pack
                                                                                                       loss reads the packed codes in mb) */ d->mb[i] = nn_malloc(g_lat && g_tm_unused ? 256 : (size_t)B * p3); d->wb[i] = nn_malloc((size_t)B * g_tc); d->radb[i] = g_gpu_in ? nn_malloc(aux_dev_bytes(B) ? aux_off(B) + aux_dev_bytes(B) : rad_bytes(B)) : nullptr; }
            d->hwh[i] = g_heads ? nn_host_alloc((size_t)B * g_tc) : nullptr;
            d->ev_up[i] = nn_event_create(); d->ev_lab[i] = nn_event_create();
        }
        if (g_single && cfg.widths[0] == 8 && !unet_l0_3buf(d->u)) {   /* (the per-slab head backward takes 16 / 32 inputs; under the three level-0 buffers the
                                                                         head's backward is unet's GN-recomputing one, which takes 8) */
            fprintf(stderr, "--single: an 8-wide level 0 needs the three level-0 buffers (this plan: none; dec[1] <= 8, --mem auto)\n"); return 2;
        }
        if (g_head_slab && bs) {   /* head slabs read the targets and mask in the backward (head_slab_cb), after the head's backward has
                                      started writing the gradient buffers: their own buffers (+3 B per voxel), the input stays inside */
            const size_t tb1 = g_tm_unused ? 256 : tbb, mb1 = g_tm_unused ? 256 : mbb;   /* (unwrap2: no recto target / mask is read) */
            d->tb[0] = d->tb[1] = nn_malloc(tb1); d->mb[0] = d->mb[1] = nn_malloc(mb1);
            if (!lean) { d->tb[1] = nn_malloc(tb1); d->mb[1] = nn_malloc(mb1); }
        }
        if (lean && g == 0) fprintf(stderr, "lean %d: batch buffers %s, logit gradient %s\n", lean, !bs ? "separate" : tail ? (xin_in ? "in the three level-0 buffers (input in X2, targets / mask at X3's end)" : "at X3's end (three level-0 buffers), input separate")
                                       : xin_in ? "and input inside the gradient buffers" : "inside the gradient buffers, input separate", tail && d->gl_inplace ? "over the logits" : d->gl ? "inside" : "separate");
        for (int i = 0; i < 2; i++) { d->ev_done[i] = nn_event_create(); nn_event_record(d->ev_done[i], 0); }
        d->pending = nullptr; select_buf(d, 0);
        if (!d->gl && !d->gl_inplace) d->gl = nn_malloc((size_t)B * g_cout * p3 * (g_g16 ? 2 : 4));
        if (g_ssl) {   /* --ssl: targets, the side head's gradient, the hinge's points, sums */
            const size_t n = (size_t)g_ssl * g_ssl_S, np_ = (size_t)g_ssl_npts;
            d->sslt = nn_malloc(n); d->sslg = nn_malloc(n * 4); d->sslds = nn_malloc(2 * sizeof(double)); d->sslmu = nn_malloc((size_t)g_ssl * sizeof(double));
            if (g_sslh.nh > 0) { d->sslht = nn_malloc((size_t)g_sslh.nslot * (g_Pz / 4) * (P / 4) * (P / 4)); d->sslhc = nn_malloc(32 * sizeof(unsigned long long)); d->sslhs = nn_malloc(2 * SSLH_MAX * sizeof(double)); }
            d->sslidx = nn_malloc(np_ * sizeof(int)); d->ssle = nn_malloc(np_ * g_ssl * 4); d->sslge = nn_malloc(np_ * g_ssl * 4); d->sslnrm = nn_malloc(np_ * 4); d->sslvo = nn_malloc(8 * 4);
            d->ssl_rs = 0x5D1C0FFEEull ^ (uint64_t)g * 0x9E3779B97F4A7C15ull ^ (uint64_t)opt_atoll("--seed", opt(argc, argv, "--seed", "0")) * 0xD1B54A32D192ED03ull
                        ^ (uint64_t)step0 * 0x94D049BB133111EBull ^ (step0 > 0 ? 0 : (uint64_t)step_loaded * 0xBF58476D1CE4E5B9ull);   /* (a resume / fine-tune: not the first steps' teacher draws again; rng audit #2) */
            if (g_ssl_proto) {   /* --ssl-proto: prototypes (one GPU: their gradient is not reduced across data-parallel ranks) */
                if (ng > 1) { fprintf(stderr, "--ssl-proto: one GPU (the prototypes are per process, not all-reduced)\n"); return 2; }
                const int K = g_ssl_proto, C = g_ssl; const size_t kd = (size_t)K * C, np2 = (size_t)g_ssl_npts;
                d->pW = nn_malloc(kd * 4); d->pWt = nn_malloc(kd * 4); d->pWm = nn_malloc(kd * 4); d->pWv = nn_malloc(kd * 4); d->pgW = nn_malloc(kd * 4);
                d->pcen = nn_malloc((size_t)K * 4); d->ptm = nn_malloc((size_t)K * 4); d->pout = nn_malloc(16 * 4); d->pscr = nn_malloc(dn_dino_scratch((int)np2, K));
                d->pe = nn_malloc(np2 * C * 4); d->pnrm = nn_malloc(np2 * 4); d->pt = nn_malloc(np2 * C * 4); d->pgs = nn_malloc(np2 * C * 4);
                d->pidx = nn_malloc(np2 * sizeof(int)); d->pidx2 = nn_malloc(np2 * sizeof(int)); d->pnd = nn_malloc(sizeof(int));
                if (!d->pW || !d->pWt || !d->pWm || !d->pWv || !d->pgW || !d->pcen || !d->ptm || !d->pout || !d->pscr || !d->pe || !d->pnrm || !d->pt || !d->pgs || !d->pidx || !d->pidx2 || !d->pnd) {
                    fprintf(stderr, "ssl: out of memory for the prototypes\n"); return 1; }
                float *h = malloc(kd * 4); uint64_t q = d->ssl_rs ^ 0x2545F4914F6CDD1Dull;
                for (size_t k = 0; k < kd; k += 2) { q = rmix(q + 0x9E3779B97F4A7C15ull); const double u1 = ((q >> 11) + 0.5) / 9007199254740992.0; q = rmix(q + 0x9E3779B97F4A7C15ull); const double u2 = ((q >> 11) + 0.5) / 9007199254740992.0;
                    const double rr = sqrt(-2 * log(u1)); h[k] = (float)(rr * cos(6.283185307179586 * u2)); if (k + 1 < kd) h[k + 1] = (float)(rr * sin(6.283185307179586 * u2)); }
                nn_h2d(d->pW, h, kd * 4); nn_h2d(d->pWt, h, kd * 4); free(h);
                nn_zero(d->pWm, kd * 4); nn_zero(d->pWv, kd * 4); nn_zero(d->pcen, (size_t)K * 4); d->pstep = 0;
                const int lr_ = resume ? ssl_proto_load(d, resume) : 0;
                if (lr_ < 0) return 1;
                if (resume && !lr_) UFSM_DEFAULTED("ssl: --ssl-proto: %s has no prototype sidecar (.sslp): fresh prototypes", resume);
                if (g == 0) fprintf(stderr, "ssl: --ssl-proto %d prototypes of %d dims%s\n", K, C, lr_ > 0 ? " from the resumed checkpoint's .sslp" : " (fresh)");
            }
            if (g_ssl_views == 2) {   /* the teacher views: CT channel, record, cell map per slot (lean: one) */
                d->ssl2_rs = d->ssl_rs ^ 0x7F4A7C159E3779B9ull;
                for (int i = 0; i < 2; i++) {
                    if (i && lean) { d->xtb[1] = d->xtb[0]; d->radtb[1] = d->radtb[0]; d->mapb[1] = d->mapb[0]; d->radth[1] = d->radth[0]; d->maph[1] = d->maph[0]; d->ssl2rec[1] = d->ssl2rec[0]; continue; }
                    d->ssl2rec[i] = calloc(1, sizeof(scan_ct_rec));
                    d->xtb[i] = nn_malloc(p3 * xbytes()); d->radtb[i] = nn_malloc(NN_RAD_REC(P)); d->mapb[i] = nn_malloc(g_ssl_S * 3 * sizeof(float));
                    d->radth[i] = malloc(NN_RAD_REC(P)); d->maph[i] = malloc(g_ssl_S * 3 * sizeof(float));
                    if (!d->xtb[i] || !d->radtb[i] || !d->mapb[i] || !d->radth[i] || !d->maph[i] || !d->ssl2rec[i]) { fprintf(stderr, "ssl: --ssl-views 2: out of memory for the teacher views\n"); return 1; }
                }
                if (g == 0) fprintf(stderr, "ssl: --ssl-views 2: %.0f MB of teacher-view buffers per GPU\n", (lean ? 1 : 2) * (p3 * xbytes() + g_ssl_S * 12.0) / 1048576.0);
            }
            if (g == 0) fprintf(stderr, "ssl: %.0f MB of device buffers per GPU\n", (n * 5 + np_ * g_ssl * 8 + np_ * 8 + (double)g_sslh.nslot * (g_Pz / 4) * (P / 4) * (P / 4)) / 1048576.0);
        }
        if (g_cnd) { d->cndb[0] = nn_malloc(g_cnd_n); d->cndb[1] = lean ? d->cndb[0] : nn_malloc(g_cnd_n); d->cndt = d->cndb[d->cur]; unet_set_cond_input(d->u, d->cndt, g_cnd_g[0], g_cnd_g[1], g_cnd_g[2]); }
        if (g_distill) {   /* --distill: int8 targets (double-buffered unless lean), the head's fp32 gradient, the loss sums */
            d->embb[0] = nn_malloc(g_distill_n); d->embb[1] = lean ? d->embb[0] : nn_malloc(g_distill_n); d->embt = d->embb[d->cur];
            d->embg = nn_malloc(g_distill_n * 4); d->embds = nn_malloc(2 * sizeof(double));
            if (g_wpt_cap) for (int q = 0; q < 2; q++) { d->wpth[q] = malloc((size_t)g_wpt_cap * 16); if (!d->wpth[q]) abort(); }
            if (g_far_w > 0.f) { const size_t N = (size_t)g_far_n, C = (size_t)g_distill;
                d->fari = nn_malloc(N * 4); d->far_e = nn_malloc(N * C * 4); d->far_nrm = nn_malloc(N * 4); d->far_ge = nn_malloc(N * C * 4); d->hfi = malloc(N * 4);
                d->hfe = malloc(N * C * 4); d->hfge = malloc(N * C * 4); d->hfc = malloc(N * 4); d->hfa = malloc(N * 4); d->hfx = malloc(N * 12); d->hpi = malloc((size_t)g_far_pairs * 4); d->hpj = malloc((size_t)g_far_pairs * 4);
                if (!d->hfe || !d->hfge || !d->hfc || !d->hfa || !d->hfx || !d->hpi || !d->hpj || pot_init(&d->pot, g_distill, g_far_h, 17 + (uint64_t)d->dev)) { fprintf(stderr, "--distill-far: host buffers\n"); abort(); }
                d->far_rs = 0x5EEDull + (uint64_t)d->dev; }
            if (g_nce_w > 0.f) { const size_t N = (size_t)g_nce_n, C = (size_t)g_distill;
                d->ncei = nn_malloc(N * 4); d->ncec = nn_malloc(N * 4); d->ncex = nn_malloc(N * 12); d->hni = malloc(N * 4); d->hnc = malloc(N * 4); d->hnx = malloc(N * 12); d->nce_e = nn_malloc(N * C * 4); d->nce_ge = nn_malloc(N * C * 4);
                d->nce_nrm = nn_malloc(N * 4); d->nce_scr = nn_malloc((2 * N + 16) * 4); d->nce_out = nn_malloc(16); }
        }
        for (int j = 1; j <= g_ds; j++) {   /* deep supervision: pooled targets / mask, fp32 logit gradient and loss scratch per level */
            const shape5 sj = {B, g_cout, g_Pz >> j, P >> j, P >> j}; const size_t sv = (size_t)sj.d * sj.h * sj.w;
            d->ds_t[j] = nn_malloc((size_t)B * g_tc * sv); d->ds_m[j] = nn_malloc((size_t)B * sv);
            d->ds_gl[j] = nn_malloc(shape_numel(sj) * 4); d->ds_scr[j] = nn_malloc(nn_loss_scratch(sj));
        }
        if (g_pkf) {   /* (the direct pack path: the host-built input's half-grid copy only; logits and gradient on the network's grid) */
            d->x2 = g_gpu_in ? nullptr : nn_malloc((size_t)B * cfg.cin * (p3 / 8) * xbytes());
            d->lgf = nullptr; d->glh = nullptr; d->lrt = nullptr;
        } else if (g_half) {
            const size_t q3 = p3 / ((size_t)g_hdiv * g_hdiv * g_hdiv), t1 = (size_t)B * (p3 / 8) * (4 * xbytes() > 4 * (size_t)g_cout ? 4 * xbytes() : 4 * (size_t)g_cout);
            d->x2 = nn_malloc((size_t)B * cfg.cin * q3 * xbytes()); d->lgf = nn_malloc((size_t)B * g_cout * p3 * 4);
            d->glh = nn_malloc((size_t)B * cfg.cout * q3 * (g_g16 ? 2 : 4)); d->lrt = g_hdiv > 2 ? nn_malloc(t1) : nullptr;
        }
        if (g_aff) {
            d->bandb[0] = nn_malloc((size_t)B * p3); d->bandb[1] = lean ? d->bandb[0] : nn_malloc((size_t)B * p3);
            d->aff_fin = nn_malloc(nn_aff_scratch(g_aff_off.K)); d->band = d->bandb[d->cur];
        }
        g_lstream = g_lat && g_head_slab && B == 1 && g_xs == 1 && xbytes() == 2 && g_side && !(g_pg_lambda > 0) && !(g_count_lambda > 0) && (!getenv("UFSM_LAT_STREAM") || ufsm_env_on("UFSM_LAT_STREAM"));
        g_lcheck = g_lstream && getenv("UFSM_LAT_STREAM") && !strcmp(getenv("UFSM_LAT_STREAM"), "check");
        if (g_lat && !g_lstream && g_gpu_want && g == 0 && !ufsm_env_on("UFSM_PLAN_LABELS_DEV")) fprintf(stderr, "latent grid: no label stream (the memory plan counted the label planes on the host: UFSM_PLAN_LABELS_DEV=1 for the device count)\n");
        const size_t lp3 = g_lstream && !g_lcheck ? 256 : (size_t)B * p3;   /* g_lstream: no device label planes */
        if (g_lstream) {
            {   /* the planes the plan's spare device memory holds stay on the device (no copy back to the host, no slab uploads): the --rv
                   papyrus classes in 2 bits (an --ink-head plane: bytes), then the phase, the winding and its component as bytes (the
                   component is not 4 bits: the tiled winding numbers one component per tile, ids past 14; packed so, 6% of its bytes were
                   wrong in the stream check); 1 GB of the spare is left. UFSM_LAT_LDEV=mask (bit k: plane k = phase, winding, component, papyrus) forces a set, 0 none */
                static const int order[NLPL] = {3, 4, 5, 6, 7, 0, 1, 2}; int used[NLPL], bits[NLPL]; for (int k = 0; k < NLPL; k++) { used[k] = lplane_on(k); bits[k] = 8; }
                if (g_rv) bits[3 + g_aux_of[AUX_PAP]] = 2;   /* (the papyrus plane: 2-bit classes) */
                const char *le = getenv("UFSM_LAT_LDEV"); const int force = le ? atoi(le) : -1;
                size_t spare = g_plan_spare > ((size_t)1 << 30) ? g_plan_spare - ((size_t)1 << 30) : 0, got = 0; char what[96] = "";
                for (int q = 0; q < NLPL; q++) {
                    const int k = order[q]; const size_t nb = (p3 * bits[k] + 7) / 8 + 8;
                    if (!used[k] || (force >= 0 ? !(force >> k & 1) : nb > spare)) continue;
                    if (!(d->ldev[k] = nn_malloc_try(nb))) continue;
                    d->ldbits[k] = bits[k]; if (force < 0) spare -= nb; got += nb;
                    static const char *nm[3] = {"phase", "winding", "component"}, *rn[AUX_N] = {"papyrus", "ink", "fibre", "fibre H", "fibre V"};
                    snprintf(what + strlen(what), sizeof what - strlen(what), " %s (%d bits)", k < 3 ? nm[k] : rn[g_aux_role[k - 3]], bits[k]);
                }
                if (g == 0 && got) fprintf(stderr, "latent grid: label planes kept on the device:%s, %.2f GB (plan spare %.2f GB; UFSM_LAT_LDEV=0 off)\n", what, got / 1e9, g_plan_spare / 1e9);
            }
            const int nlp = 3 + (g_naux > 1 ? g_naux : 1);   /* (planes 0-3 as before the registry, + the extra aux planes) */
            for (int k = 0; k < nlp; k++) { d->lbh[k] = d->ldev[k] ? nullptr : nn_host_alloc(p3); d->lbs[k] = nn_malloc((size_t)(g_hs_z + 2 * lhalo(k)) * P * P); }
            if (!getenv("UFSM_LAT_PIPE") || ufsm_env_on("UFSM_LAT_PIPE")) {   /* the second slab set of the upload pipeline (4 x 32 planes: 0.08 GB at P768); none when the device is full */
                for (int k = 0; k < nlp; k++) if (!(d->lbs2[k] = nn_malloc_try((size_t)(g_hs_z + 2 * lhalo(k)) * P * P))) { for (int j = 0; j < k; j++) nn_free(d->lbs2[j]); d->lbs2[0] = nullptr; break; }
                if (d->lbs2[0]) for (int k = 0; k < 2; k++) { d->evl_up[k] = nn_event_create(); d->evl_free[k] = nn_event_create(); nn_event_record(d->evl_up[k], 0); nn_event_record(d->evl_free[k], 0); }
                else fprintf(stderr, "latent grid: no device memory for the second label slab set, slab uploads in the compute stream\n");
            }
            if (g == 0) fprintf(stderr, "latent grid: label planes in pinned host memory (%.2f GB), uploaded per head slab (-%.2f GB on the device; UFSM_LAT_STREAM=0 off)\n", 4 * p3 / 1e9, 4 * p3 / 1e9);
        }
        if (g_side) {
            const size_t sp3 = g_single ? 256 : lp3;   /* (--single: no phase plane on the device) */
            d->sideb[0] = nn_malloc(sp3); d->sideb[1] = lean ? d->sideb[0] : nn_malloc(sp3); d->sdb = d->sideb[d->cur];
            const size_t tp3 = g_head_slab ? (size_t)g_hs_z * P * P : (size_t)B * p3;   /* derived targets: one head slab, or the window */
            d->sidet = nn_malloc(g_single ? 256 : (size_t)g_side_nc * tp3); d->sidem = nn_malloc(g_single ? 256 : tp3);   /* (--single: no phase targets) */
            d->sidew = nn_malloc(2); static const uint8_t one_w[2] = {1, 1}; nn_h2d(d->sidew, one_w, 2);
            d->sscratch = nn_malloc(nn_loss_scratch((shape5){1, g_side_nc, g_Pz, P, P}) + 64);
        }
        if (g_fibdir > 0) {   /* --fib-dir: the direction targets / mask (whole window, B 1) */
            d->nt = nn_malloc((size_t)7 * p3); d->nm = nn_malloc(p3);
            d->nw = nn_malloc(7); static const uint8_t fd_w[7] = {1, 1, 1, 1, 1, 1, 1}; nn_h2d(d->nw, fd_w, 7);
            d->nscratch = nn_malloc(nn_loss_scratch((shape5){1, 7, g_Pz, P, P}) + 64);
        }
        if (g_unwrap) {
            if (pm_used()) { d->pmb[0] = nn_malloc((size_t)B * p3); d->pmb[1] = lean ? d->pmb[0] : nn_malloc((size_t)B * p3); }   /* (unwrap2: no ink plane) */ d->pm = d->pmb[d->cur];
            const size_t tp3 = g_head_slab ? (size_t)g_hs_z * P * P : (size_t)B * p3;
            d->nt = nn_malloc(g_single ? 256 : (size_t)7 * tp3); d->nm = nn_malloc(g_single ? 256 : tp3);
            if (g_dvn) { d->dvacc = nn_malloc(4 * sizeof(double)); nn_zero(d->dvacc, 4 * sizeof(double)); if (g_dv_mean) d->dvaf = nn_malloc(tp3 * 2); }   /* (tp3: the slab buffers' voxels, as nm) */   /* (--single: no normal / density targets) */
            if (g_head_slab) {
                d->hs_z = g_hs_z; d->hs_P = P;
                d->hs_lg = nn_malloc(d->hs_lg_bytes = (size_t)(g_lat ? LUPC : g_single ? g_scout : g_cout) * tp3 * 2); d->hs_ds = nn_malloc(128 * sizeof(double)); d->hs_ent = nn_malloc(32 * sizeof(double)); nn_zero(d->hs_ent, 32 * sizeof(double)); d->hsz = nn_malloc(64 * sizeof(unsigned long long)); if (g_gc) d->gcS = nn_malloc((size_t)cfg.cout * cfg.cout * sizeof(double));
                if (g_lat_hs) {   /* (the streamed head: hs_z / 4 + 2 cell planes of logits, fp32 sums, sub-cell gradient and the head's 16-bit gradient) */
                    const size_t nq = (size_t)(g_hs_z / 4 + 2) * (P / 4) * (P / 4);
                    d->lgc = nn_malloc(nq * LNC * 2); d->latg = nn_malloc(nq * LGFC * 4); d->latgl = LGFC < LNC ? nn_malloc(nq * LNC * 2) : nullptr; d->latgc = nn_malloc(nq * (LNC + g_lat_dec) * 2);
                    if (g_lat_fuse) { d->fpart = nn_malloc(nn_lat_fuse_part(7, P / 4, P / 4, g_hs_z)); if (g == 0) fprintf(stderr, "latent head stream: the gradient pass fused per cell for the normal / density channels%s (%.0f MB of partials; UFSM_LAT_FUSE=0 off)\n", g_lat_guide == 5 ? " and the guided side pair" : "", nn_lat_fuse_part(7, P / 4, P / 4, g_hs_z) / 1e6); }
                    if (g == 0) fprintf(stderr, "latent head stream: the head per slab on %d cell planes (%.0f MB instead of %.2f GB of cell logits and gradients; UFSM_LAT_HEAD_STREAM=0 off)\n",
                                        g_hs_z / 4 + 2, (double)nq * (LNC * (LGFC < LNC ? 6 : 4) + LGFC * 4) / 1e6, (double)(p3 / 64) * (LNC * 4 + LGFC * 4) / 1e9);
                } else if (g_lat) { const size_t nc = (size_t)LNC * (g_Pz / 4) * (P / 4) * (P / 4); d->latg = nn_malloc(nc / LNC * LGFC * 4); d->latgl = nn_malloc(nc * 2); }
                if (g_pg_lambda > 0) { d->pg_acc = nn_malloc(2 * tp3 * sizeof(float)); nn_zero(d->pg_acc, 2 * tp3 * sizeof(float)); }
                if (g_topo_lambda > 0) { d->topo_acc = nn_malloc(2 * tp3 * sizeof(float)); nn_zero(d->topo_acc, 2 * tp3 * sizeof(float)); d->topo_ds = nn_malloc(8 * sizeof(double)); nn_zero(d->topo_ds, 8 * sizeof(double)); }
                unet_set_head_cb(d->u, head_slab_cb, d);
                if (g == 0) fprintf(stderr, "head slabs: %d planes per slab (%.0f MB of logits and targets instead of %.2f GB)\n", g_hs_z,
                                    (double)tp3 * (2 * g_cout + 11) / 1e6, (double)B * p3 * (2 * g_cout + 11) / 1e9);
            }
            d->nw = nn_malloc(7); static const uint8_t seven_w[7] = {1, 1, 1, 1, 1, 1, 1}; nn_h2d(d->nw, seven_w, 7);
            d->iscratch = nn_malloc(nn_loss_scratch((shape5){1, 1, g_Pz, P, P}) + 64);
            if (g_inkpu) { d->puacc = nn_malloc(7 * sizeof(double)); d->pucoef = nn_malloc(8 * sizeof(float)); }   /* --ink-loss brier-nnpu: the window's sums, coefficients */
            if (g_mil) {   /* --ink-mil: the rays of both buffers, the per-sample accumulator, the loss (the backward's sort buffers: inkmil's own, in mil_bytes) */
                d->mil_k = ink_mil_samples(g_mil_R, g_mil_step);
                d->milr[0] = nn_malloc((size_t)g_mil_max * sizeof(inkray)); d->milr[1] = nn_malloc((size_t)g_mil_max * sizeof(inkray));   /* (two buffers in every mode, lean too: see mil_take) */
                if (ink_mil_set_async && !getenv("UFSM_MIL_ASYNC")) ink_mil_set_async(g_lsplit);   /* the plane-bound path only under --split z (its per-slab syncs
                                    serialised the two cards' turns); one card / data parallel: the per-slab readback (try6 P 768 DP 2026-11-14: 157 Mvox/s vs 130 async) */
                d->milacc = nn_malloc((size_t)g_mil_max * d->mil_k * sizeof(float)); if (g_lsplit) d->milacc2 = nn_malloc((size_t)g_mil_max * d->mil_k * sizeof(float)); d->milloss = nn_malloc(sizeof(double)); d->miln[0] = d->miln[1] = 0;
            }
            if (g_isf) {   /* --ink-surf: the surface head (its parameters from RESUME.isf when resuming, else fresh) */
                if (!g_head_slab || g_lsplit || ng > 1 || g_lat) { fprintf(stderr, "--ink-surf: one GPU, head slabs (unwrap2 --single), no --split / --lat\n"); exit(2); }
                const int C0 = unet_cfg_of(d->u)->widths[0];
                if (isf_dev_init_d(&d->isf, C0, g_isf_P, 2 * g_isf_k + 1, g_isf_depth, g_seed + 17)) { fprintf(stderr, "ink surf: out of GPU memory for the head\n"); exit(1); }
                d->isf_on = 1; int st = 0; char ip[4200];
                if (resume) { snprintf(ip, sizeof ip, "%s.isf", resume);
                    int fdp = 0; if (!access(ip, F_OK) && (isf_peek(ip, nullptr, &fdp, nullptr) || fdp != g_isf_depth)) { fprintf(stderr, "ink surf: %s is a depth-%d head, --isf-depth %d\n", ip, fdp, g_isf_depth); exit(2); }
                    if (!access(ip, F_OK)) { if (isf_load(&d->isf, ip, &st)) { fprintf(stderr, "ink surf: cannot load %s\n", ip); exit(1); } fprintf(stderr, "ink surf: head from %s (step %d)\n", ip, st); }
                    else fprintf(stderr, "DEFAULTED: ink surf: %s has no surface head (%s): a fresh head\n", resume, ip); }
                else if (g_isf_init) { int nm = 0, fdp = 0; if (isf_peek(g_isf_init, nullptr, &fdp, nullptr) || isf_load_x(&d->isf, g_isf_init, &st, &nm)) { fprintf(stderr, "ink surf: cannot load --isf-init %s (its trunk channels x layers must be %d x %d)\n", g_isf_init, C0, 2 * g_isf_k + 1); exit(1); }
                    fprintf(stderr, "ink surf: head from --isf-init %s (depth %d -> %d: %d of %d convs taken%s)\n", g_isf_init, fdp, g_isf_depth, nm, isfhead_nconv(d->isf.h), nm < isfhead_nconv(d->isf.h) ? ", the rest fresh" : ""); }
                if (g_isf_pvox > 0) fprintf(stderr, "ink surf: the patch px = %g window voxels (the label step per window from its rays; predict --surf-pvox %g)\n", g_isf_pvox, g_isf_pvox);
                fprintf(stderr, "ink surf: patch %d px every %d label px (%d layers, %d trunk channels), head depth %d, %.1f MB + %.1f MB patch, lambda %g, lr %g\n", g_isf_P, g_isf_step, 2 * g_isf_k + 1, C0, g_isf_depth,
                        isfhead_bytes(d->isf.h) / 1e6, (double)C0 * (2 * g_isf_k + 1) * g_isf_P * g_isf_P * 4 / 1e6, g_isf_lambda, g_isf_lr);
            }
            d->nscratch = nn_malloc(nn_loss_scratch((shape5){1, 7, g_Pz, P, P}) + 64);
            if (g_unwrap2) {
                const size_t wp3 = g_single ? 256 : lp3;   /* (--single: no winding / component planes on the device) */
                d->w4b[0] = nn_malloc(wp3); d->w4b[1] = lean ? d->w4b[0] : nn_malloc(wp3); d->w4 = d->w4b[d->cur];
                d->wcb[0] = nn_malloc(wp3); d->wcb[1] = lean ? d->wcb[0] : nn_malloc(wp3); d->wc = d->wcb[d->cur];
                d->w4ds = nn_malloc(nn_wind4_sums()); d->w4fin = nn_malloc(nn_wind4_scratch() + 64); d->hgsd = nn_malloc(4 * sizeof(float));
            }
            for (int j = 0; j < g_naux; j++) { d->auxb[j][0] = nn_malloc(lp3); d->auxb[j][1] = lean ? d->auxb[j][0] : nn_malloc(lp3); d->aux[j] = d->auxb[j][d->cur]; }   /* the aux planes (double-buffered like w4) */
            if (g_rv) { d->rvt = nn_malloc(2 * tp3); d->rvm = nn_malloc(tp3); if (g_rv == 2) d->rvscratch = nn_malloc(nn_loss_scratch((shape5){1, 2, g_Pz, P, P}) + 64); }   /* --rv: the slab's 2 target planes and mask */
            if (g_ink2 || (g_fibn && !g_rv)) {   /* --ink-head: the slab's target / mask, weight byte 1 (also allocated for --fib-normal-lambda alone, as before the registry) */
                d->inkt = nn_malloc(tp3); d->inkm = nn_malloc(tp3);
                d->inkw = nn_malloc(1); static const uint8_t one_i = 1; nn_h2d(d->inkw, &one_i, 1);
            }
            if (g_fibh) {   /* --fib-head: the slab's H / V targets and masks, the direction targets and mask, a weight byte, the losses' scratch */
                d->fht = nn_malloc(2 * tp3); d->fhm = nn_malloc(2 * tp3); d->fdt = nn_malloc(7 * tp3); d->fdm = nn_malloc(tp3);
                d->fhw = nn_malloc(1); static const uint8_t one_f = 1; nn_h2d(d->fhw, &one_f, 1);
                for (int k = 0; k < 2; k++) d->fhs[k] = nn_malloc(nn_loss_scratch((shape5){1, 1, g_Pz, P, P}) + 64);
                d->fds = nn_malloc(nn_loss_scratch((shape5){1, 7, g_Pz, P, P}) + 64);
            }
            if (g_fibn) { d->fibcap = nn_fibn_cap(tp3); d->fiblist = nn_malloc(nn_fibn_list_bytes(d->fibcap)); d->fibnl = nn_malloc(64); d->fibacc = nn_malloc(64); nn_zero(d->fibacc, 64); }
            if (g_count_lambda > 0) {
                d->cnt_acc = nn_malloc(p3 * sizeof(float)); nn_zero(d->cnt_acc, p3 * sizeof(float));
                d->cnt_seg = nn_malloc((size_t)4 * g_count_K * sizeof(float)); d->cnt_nv = nn_malloc(sizeof(unsigned)); d->cnt_out = nn_malloc(24 * sizeof(float));
            }
        }
        if (g_cond) {
            d->wdb[0] = nn_malloc((size_t)B * p3); d->wdb[1] = lean ? d->wdb[0] : nn_malloc((size_t)B * p3); d->wd = d->wdb[d->cur];
            d->ct4 = nn_malloc((size_t)4 * B * p3); d->cm4 = nn_malloc((size_t)B * p3);
            d->cw4 = nn_malloc(4); static const uint8_t four_w[4] = {1, 1, 1, 1}; nn_h2d(d->cw4, four_w, 4);
            d->cscratch = nn_malloc(nn_loss_scratch((shape5){1, 4, g_Pz, P, P}) + 64);
            d->cacc = nn_malloc(2 * sizeof(unsigned long long));
        }
        if (g_pap_head) {
            d->papb[0] = nn_malloc((size_t)B * p3); d->papb[1] = lean ? d->papb[0] : nn_malloc((size_t)B * p3); d->pap = d->papb[d->cur];
            d->pt1 = nn_malloc((size_t)B * p3); d->pmk1 = nn_malloc((size_t)B * p3);
            d->pw1 = nn_malloc(1); static const uint8_t one_w1 = 1; nn_h2d(d->pw1, &one_w1, 1);
            d->pscr = nn_malloc(nn_loss_scratch((shape5){1, 1, g_Pz, P, P}) + 64);
        }
        d->scratch = nn_malloc(nn_loss_scratch((shape5){B, g_tc, g_Pz, P, P}) + 64);
        if (g_restore) { d->rlow = nn_malloc(p3); d->rscr_b = restore_scratch_bytes(g_Pz, P, P, fminf(g_rr.sc_step[0], 4.f)); d->rscr = nn_malloc(d->rscr_b); d->rst = nn_malloc(RP_NST * sizeof(double)); d->rrd = g_rpairs ? nn_malloc((size_t)(P / 4) * (P / 4) * (P / 4) * sizeof(float) + 256) : nullptr; }
        d->tolc = nn_get_loss_tol() ? nn_malloc((size_t)B * p3) : nullptr;
        d->lean = lean;
        d->upsplit = lean && tail && !split && !g_restore && d->side < 0 && !g_head_slab && !g_aff && !g_side && !g_unwrap && !g_cond && !g_pap_head
                     && (!getenv("UFSM_UPSPLIT") || ufsm_env_on("UFSM_UPSPLIT")) && unet_l0_3buf_head_free(d->u);   /* (env UFSM_UPSPLIT=0 off) */
        if (d->upsplit && g == 0) fprintf(stderr, "batch upload: the head during the stem's weight gradient, the tail after the loss fetch\n");
        /* lean head slabs (the production unwrap layout): the per-voxel target planes outside the gradient buffers are read only by the
           head slabs, so the next batch's go up during the backward; the input and packed targets in gout[0] after the loss fetch, with
           the optimiser (the whole upload used to sit on the step's end, P512 laptop ~35 ms, and the loss fetch's small copies waited
           behind it: ~20 ms of idle GPU more). UFSM_HSPLIT=0 off */
        d->hsplit = lean && g_head_slab && !d->upsplit && !split && !g_restore && d->side < 0 && !g_aff && !g_cond && !g_pap_head && !g_distill && !g_heads
                    && (!getenv("UFSM_HSPLIT") || ufsm_env_on("UFSM_HSPLIT"));
        if (d->hsplit) { d->ev_hs = nn_event_create(); nn_event_record(d->ev_hs, 0); if (g == 0) fprintf(stderr, "batch upload: target planes during the backward, input and packed targets after the loss fetch\n"); }
        if (g_xslab) {   /* UFSM_LAT_XSLAB: the input's own buffer goes; it lives in the level-0 gradient buffer, dead from the backward's end (the
                            input goes up after it, upload_tail) to the forward's input conversion; the head slabs write their planes again */
            void *xs_ = nullptr;
            if (lean && d->hsplit && d->side < 0 && g_xs == 1 && xbytes() == 2 && g_gpu_aug) {   /* (the own buffer freed before the build: the plan counted it out;
                                                                                                   no device augmentation: every window host-built, nothing to keep) */
                nn_free(d->xb[0]); d->xb[0] = d->xb[1] = nullptr;
                unet_build(d->u, (shape5){B, cfg.cin, g_Pz / 4, P / 4, P / 4}, 1); xs_ = xsl_scratch(d);
                if (!xs_) { d->xb[0] = d->xb[1] = nn_malloc(p3 * 2); d->x = d->xb[d->cur]; }
            }
            if (xs_) {
                d->xb[0] = d->xb[1] = (float *)xs_; d->x = d->xb[d->cur]; d->xsl_at = xs_;
                d->xk = (nn_aug_keep){nn_malloc(p3), nn_malloc(nn_aug_keep_rec_bytes()), (float *)nn_malloc(4 * sizeof(float)), nullptr, P};
                d->xsl = nn_malloc((size_t)(g_hs_z + 2) * P * P * 2); d->xsl_on = 1;
            }
            if (g == 0) fprintf(stderr, "%slatent grid: UFSM_LAT_XSLAB: %s\n", xs_ ? "" : "DEFAULTED: ", xs_ ? "the CT channel in the level-0 gradient buffer, the kept bytes + the slab planes beside it"
                                : "the CT channel keeps its own buffer (needs --gpu-aug in effect, lean 2 with the split upload, and a level-0 gradient buffer of 2 B per voxel)");
        }
        const char *e = nn_check(); if (e) { fprintf(stderr, "GPU %d: %s\n", d->dev, e); return 1; }
    }
    nn_init(G[0].dev);
    size_t np = unet_nparams(G[0].u);
    checkpoint_runtime runtime = {.version = 1, .train_window = P, .prec = nn_get_prec(), .f16 = nn_get_f16(),
        .act_mx4 = unet_act_mx4(), .act_mx8 = unet_act_mx() && !unet_act_mx4(), .grad_mx8 = unet_grad_mx8(), .input_mx = unet_input_converted(), .input_prec = unet_input_prec(), .gn_stored = nn_get_gn_stored()};
    const char *saved_policy = opt(argc, argv, "--policy", "");
    if (!*saved_policy) saved_policy = fp4 >= 2 ? "all=fp4:fp4:fp4,enc0.c1=fp16" : fp4 ? "all=fp4:fp4:fp8,enc0.c1=fp16" : fp8 ? "all=fp8:fp8:fp8,enc0.c1=fp16" : "";
    if (strlen(saved_policy) >= sizeof runtime.policy || strlen(optname) >= sizeof runtime.optimizer) { fprintf(stderr, "checkpoint settings too long\n"); return 2; }
    strcpy(runtime.policy, saved_policy); strcpy(runtime.optimizer, optname);
    if (has_runtime > 0) {   /* precision / storage settings changed on resume (mini ckpt audit #7): allowed, but said */
        char ch[1024] = ""; size_t k = 0;
#define RCH(f) if (resumed_runtime.f != runtime.f) k += (size_t)snprintf(ch + k, sizeof ch - k, " " #f " %d -> %d", resumed_runtime.f, runtime.f)
        RCH(prec); RCH(f16); RCH(act_mx4); RCH(act_mx8); RCH(grad_mx8); RCH(input_prec); RCH(gn_stored);
#undef RCH
        if (strcmp(resumed_runtime.policy, runtime.policy) && k < sizeof ch) k += (size_t)snprintf(ch + k, sizeof ch - k, " policy \"%s\" -> \"%s\"", resumed_runtime.policy, runtime.policy);
        if (k) fprintf(stderr, "resume: the precision settings differ from the checkpoint's:%s\n", ch);
    }
    char checkpoint_extra[8192], runtime_extra[8192];
    if (checkpoint_runtime_json(&runtime, runtime_extra, sizeof runtime_extra)) { fprintf(stderr, "invalid checkpoint settings\n"); return 2; }
    {
        size_t n = strlen(runtime_extra); runtime_extra[n-1] = 0;
        snprintf(runtime_extra+n-1, sizeof runtime_extra-n+1,
            ",\"target\":{\"version\":1,\"erode_native_voxels\":%d,\"erosion_kernel\":\"face6\",\"soft_sigma\":%.9g,\"soft_unit\":\"%s\",\"loss_tolerance_voxels\":%d}}", sc.erode, sc.soft, sc.soft_um ? "um" : "vox", nn_get_loss_tol());
    }
    {   /* the task / heads signature (2026-11-20): a resume whose task or heads differ from the checkpoint's is refused, not defaulted
           (a relaunch that lost its HEADS argv silently restarted a fibre run as the rv task); --resume-heads-change 1 allows it on purpose */
        char sig[256]; heads_sig(task, sig, sizeof sig);   /* (the resume check ran before the weights loaded: heads_check) */
        size_t n = strlen(runtime_extra); runtime_extra[n-1] = 0;
        snprintf(runtime_extra+n-1, sizeof runtime_extra-n+1, ",\"heads_sig\":\"%s\"}", sig);
        fprintf(stderr, "heads: %s\n", sig);
    }
    if (g_fibdir > 0) {   /* the fibre direction head's channels (predict --channel picks one; the tracer reads the dyad) */
        size_t n = strlen(runtime_extra); runtime_extra[n-1] = 0;
        snprintf(runtime_extra+n-1, sizeof runtime_extra-n+1, ",\"fib_dir\":{\"version\":1,\"channels\":{\"H\":0,\"V\":1,\"dyad\":[%d,%d,%d,%d,%d,%d],\"family_v\":%d},\"encoding\":\"zz yy xx 0.5+zy 0.5+zx 0.5+yx\",\"r\":%d,\"lambda\":%.9g}}",
                 g_norm_ch, g_norm_ch + 1, g_norm_ch + 2, g_norm_ch + 3, g_norm_ch + 4, g_norm_ch + 5, g_norm_ch + 6, g_fd_r, g_fibdir);
    }
    if (g_fibh) {   /* --fib-head: the --fib-dir channel map at its offset (fiber-trace / predict --channel read it as before), "head":1 the unwrap2 head */
        size_t n = strlen(runtime_extra); runtime_extra[n-1] = 0;
        snprintf(runtime_extra+n-1, sizeof runtime_extra-n+1, ",\"fib_dir\":{\"version\":1,\"head\":1,\"channels\":{\"H\":%d,\"V\":%d,\"dyad\":[%d,%d,%d,%d,%d,%d],\"family_v\":%d},\"encoding\":\"zz yy xx 0.5+zy 0.5+zx 0.5+yx\",\"r\":%d,\"lambda\":%.9g}}",
                 g_fib_ch, g_fib_ch + 1, g_fib_ch + 2, g_fib_ch + 3, g_fib_ch + 4, g_fib_ch + 5, g_fib_ch + 6, g_fib_ch + 7, g_fib_ch + 8, g_fd_r, g_fibh_lambda);
    }
    if (g_heads) {   /* the recto heads' output channels and their sources (predict --channel picks one) */
        char hj[2048]; size_t k = (size_t)snprintf(hj, sizeof hj, ",\"heads\":{\"version\":1,\"recto_channels\":[");
        for (int h = 0; h < g_heads; h++) k += (size_t)snprintf(hj + k, sizeof hj - k, "%s%d", h ? "," : "", h ? 1 + h : 0);
        k += (size_t)snprintf(hj + k, sizeof hj - k, "],\"sources\":[");
        for (int h = 0; h < g_heads && k < sizeof hj - 64; h++) {
            k += (size_t)snprintf(hj + k, sizeof hj - k, "%s[", h ? "," : ""); int f = 1;
            for (int i = 0; i < S->n && k < sizeof hj - 64; i++) if (S->src[i].head == h) { k += (size_t)snprintf(hj + k, sizeof hj - k, "%s\"%s\"", f ? "" : ",", S->src[i].name); f = 0; }
            k += (size_t)snprintf(hj + k, sizeof hj - k, "]");
        }
        snprintf(hj + k, sizeof hj - k, "]}}");
        size_t n = strlen(runtime_extra); runtime_extra[n-1] = 0;
        snprintf(runtime_extra+n-1, sizeof runtime_extra-n+1, "%s", hj);
    }
    {   /* provenance (eval audit 11-14 #21): the sources file (path + sha256; a copy <out>/sources-<sha12>.json), the rungs, the held-out boxes
           and the binary, so an eval can tell which labels a checkpoint trained on. New keys only (old checkpoints load as before; readers
           ignore unknown "extra" objects) */
        FILE *sf = fopen(src, "rb"); unsigned char hsh[32]; unsigned int nh = 0; char hex[65] = ""; long sl = -1; char *sb = nullptr;
        if (sf) { fseek(sf, 0, SEEK_END); sl = ftell(sf); fseek(sf, 0, SEEK_SET); sb = sl >= 0 ? malloc((size_t)sl + 1) : nullptr;
                  if (sb && fread(sb, 1, (size_t)sl, sf) != (size_t)sl) { free(sb); sb = nullptr; } fclose(sf); }
        if (sb && EVP_Digest(sb, (size_t)sl, hsh, &nh, EVP_sha256(), nullptr) && nh == 32) for (int i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", hsh[i]);
        if (*hex) {   /* the copy: one per distinct sources content (resumes with another SRCJ add theirs) */
            char cp[1600]; snprintf(cp, sizeof cp, "%s/sources-%.12s.json", out, hex);
            FILE *cf = access(cp, F_OK) == 0 ? nullptr : fopen(cp, "wx");
            if (cf) { if (fwrite(sb, 1, (size_t)sl, cf) != (size_t)sl) fprintf(stderr, "warning: cannot write %s\n", cp); fclose(cf); }
        }
        free(sb);
        int nhold = 0; for (int i = 0; i < S->n; i++) nhold += S->src[i].hold_n[0] > 0 ? (S->src[i].nhold > 1 ? S->src[i].nhold : 1) : 0;
        char exe[1024] = ""; { const ssize_t k = readlink("/proc/self/exe", exe, sizeof exe - 1); exe[k > 0 ? k : 0] = 0; }
        char sp[1024], ep[1024], rg[256]; size_t q = 0;   /* (JSON strings: quotes and backslashes dropped, they never occur in our paths) */
        for (const char *c = src; *c && q < sizeof sp - 1; c++) if (*c != '"' && *c != '\\' && (unsigned char)*c >= 32) sp[q++] = *c; sp[q] = 0; q = 0;
        for (const char *c = exe; *c && q < sizeof ep - 1; c++) if (*c != '"' && *c != '\\' && (unsigned char)*c >= 32) ep[q++] = *c; ep[q] = 0; q = 0;
        for (const char *c = opt(argc, argv, "--um-rungs", ""); *c && q < sizeof rg - 1; c++) if (*c != '"' && *c != '\\' && (unsigned char)*c >= 32) rg[q++] = *c; rg[q] = 0;
        size_t n = strlen(runtime_extra);
        if (n + strlen(sp) + strlen(ep) + 256 < sizeof runtime_extra) {
            runtime_extra[n - 1] = 0;
            snprintf(runtime_extra + n - 1, sizeof runtime_extra - n + 1, ",\"provenance\":{\"version\":1,\"sources\":\"%s\",\"sources_sha256\":\"%s\",\"um_rungs\":\"%s\",\"holdout_boxes\":%d,\"binary\":\"%s\"}}",
                     sp, hex, rg, nhold, ep);
        } else fprintf(stderr, "warning: checkpoint provenance not recorded (header room)\n");
        fprintf(stderr, "provenance: sources %s (sha256 %.12s), %d held-out boxes, binary %s\n", src, *hex ? hex : "?", nhold, exe);
    }
    fprintf(stderr, "surface targets: binary-core erosion %d native voxel(s), then soft sigma %g %s; loss offset tolerance %d voxel(s)\n", sc.erode, sc.soft, sc.soft_um ? "um" : "level-0 voxels", nn_get_loss_tol());
    if (g_aff) {
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"task\":\"band_affinity\",\"affinity\":{\"version\":1,\"channel0\":\"recto\",\"offsets_axis_d\":[[0,1],[1,1],[2,1],[0,8],[1,8],[2,8]],\"band\":\"winding_mod14 nearest-recto +- half turn\",\"lambda\":%.9g}}",g_aff_lambda);
    }
    if (g_papyrus) {   /* channel 0 = papyrus (src/papyrus.h); predict reads "cond" (papyrus_checkpoint) */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"task\":\"papyrus\",\"papyrus\":{\"version\":1,\"cond\":%d,\"code\":\"%s\",\"cut\":[%.9g,%.9g],\"rel\":[%.9g,%.9g],\"rel_p\":%.9g,\"sigma\":%.9g,\"tau\":[%.9g,%.9g],\"band\":%.9g,\"clean\":%d}}",
                 g_pap.cond,g_pap.cond==2?"input (ct - cutoff) / window sd":g_pap.cond?"stem bias (cutoff - window mean) / window sd":"none",g_pap.t_lo,g_pap.t_hi,g_pap.rel_lo,g_pap.rel_hi,g_pap.rel_p,g_pap.sigma,g_pap.tau_lo,g_pap.tau_hi,g_pap.band,g_pap.clean);
        if (g_pap.local > 0) {   /* gap labels (papyrus_local): inside the papyrus object */
            n=strlen(runtime_extra); runtime_extra[n-2]=0;
            snprintf(runtime_extra+n-2,sizeof runtime_extra-n+2,",\"labels\":\"gap\",\"local\":%d,\"local_sigma\":%.9g,\"local_depth\":%.9g,\"local_margin\":%.9g}}",
                     g_pap.local,g_pap.local_sigma,g_pap.local_depth,g_pap.local_margin);
        }
    }
    if (g_restore) {   /* predict reads "restore" (residual output, the input layout, the fine voxel size) */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"task\":\"restore\",\"restore\":{\"version\":1,\"input\":\"%s\",\"center\":128,\"scale\":64,\"residual\":true,\"output\":\"input + 64 logit\",\"upsampling\":\"trilinear\","
                 "\"fine_um\":%.9g,%s\"eps\":%.9g,\"mse_weight\":%.9g,\"edge_weight\":%.9g,\"mix\":{\"identity\":%.9g,\"pyramid\":%.9g,\"scanner\":%.9g},\"pyramid\":{\"factor\":4,\"q\":%.9g},"
                 "\"scanner\":{\"step\":[%.9g,%.9g],\"psf\":[%.9g,%.9g],\"aniso\":%.9g,\"noise\":[%.9g,%.9g],\"sigvar\":[%.9g,%.9g],\"corr\":[%.9g,%.9g],\"edge\":[%.9g,%.9g],\"edge_p\":%.9g,\"gain\":%.9g,\"gamma\":%.9g,\"bias\":%.9g,\"q\":%.9g}}}",
                 g_rsplit?"split":"plain",g_rpairs?S->src[0].um/4:S->src[0].um*(double)(1<<(S->src[0].min_level>0?S->src[0].min_level:0)),g_rpairs?"\"sr_scale\":4,\"sr_pairs\":1,":"",g_reps,g_rmse,g_redge,g_rr.mix[0],g_rr.mix[1],g_rr.mix[2],g_rr.pyr_q,
                 g_rr.sc_step[0],g_rr.sc_step[1],g_rr.sc_psf[0],g_rr.sc_psf[1],g_rr.sc_aniso,g_rr.sc_noise[0],g_rr.sc_noise[1],g_rr.sc_sigvar[0],g_rr.sc_sigvar[1],g_rr.sc_corr[0],g_rr.sc_corr[1],
                 g_rr.sc_edge[0],g_rr.sc_edge[1],g_rr.sc_edge_p,g_rr.sc_gain,g_rr.sc_gamma,g_rr.sc_bias,g_rr.sc_q);
    }
    if (g_verso) {   /* channel 1 = verso; band affinities (if any) follow at 2.. */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"verso\":{\"version\":1,\"channel\":1,\"target\":\"%s recto channel with the radial input reversed\",\"start_step\":%d}}",g_verso_self?"live":"frozen starting weights",g_verso_start);
    }
    if (g_side == 1) {   /* the last channel: recto / verso side of the nearest labelled recto (src/band.h) */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"side\":{\"version\":1,\"channel\":%d,\"positive\":\"recto side (outward of the nearest labelled recto)\",\"air\":%d,\"lambda\":%.9g}}",g_side_ch,sc.side_air,g_side_lambda);
    }
    if (g_side == 2) {   /* the last two channels: winding phase between consecutive rectos (src/band.h PHASE_*) */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"phase\":{\"version\":1,\"channel\":%d,\"channels\":[\"0.5+0.5cos(2pi phase)\",\"0.5+0.5sin(2pi phase)\"],\"phase\":\"fraction of the way outward from a recto to the next\",\"air\":%d,\"lambda\":%.9g,\"dense\":%d}}",g_side_ch,sc.side_air,g_side_lambda,sc.phase_dense);
    }
    if (g_unwrap2 && g_single) {   /* --single ink: one output, the ink logit; --single fib: the fibre head's 9 (its "fib_dir" map above) (version 3: predict --fit-fields
                                      refuses it; --channel ink / --heads ink / fib read "ink" / "fib_dir") */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        if (g_single == 2) snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"unwrap\":{\"version\":3,\"single\":\"fib\"}}");
        else snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"unwrap\":{\"version\":3,\"single\":\"ink\",\"ink\":0,\"ink_lambda\":%.9g}}",g_ink_lambda);
    } else if (g_unwrap2) {   /* channel layout of the unwrap2 heads (predict --fit-fields reads "version":2) */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        char dum_s[48] = ""; if (g_dens_um > 0) snprintf(dum_s, sizeof dum_s, ",\"density_um\":%.9g", g_dens_um);
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"unwrap\":{\"version\":2,\"channels\":{\"phase\":[%d,%d],\"normal\":[%d,%d,%d,%d,%d,%d],\"density\":%d,\"wind4\":[%d,%d]},\"normal\":\"n_z^2, n_y^2, n_x^2, 0.5+n_z n_y, 0.5+n_z n_x, 0.5+n_y n_x\",\"density\":\"%s, rho = |grad phase| turns per voxel\",\"wind4\":\"0.5+0.5cos / sin(2pi W/4), W the stored phase unwrapped over the window, gauge-free\",\"density_scale\":%.9g%s,\"density_code\":%d,\"packed_weight\":%.9g,\"packed_um\":%.9g,\"normal_lambda\":%.9g,\"density_lambda\":%.9g,\"normal_step\":%d,\"wind4_lambda\":%.9g,\"wind4_step\":%d,\"wind4_min\":%d,\"wind4_tile\":%d}}",
                 g_side_ch,g_side_ch+1,g_norm_ch,g_norm_ch+1,g_norm_ch+2,g_norm_ch+3,g_norm_ch+4,g_norm_ch+5,g_norm_ch+6,g_w4_ch,g_w4_ch+1,
                 g_dens_code ? "x / (1 + x), x = density_scale rho" : "min(1, density_scale rho)",g_dens_scale,dum_s,g_dens_code,g_packed_w,g_packed_um,g_norm_lambda,g_dens_lambda,g_norm_s,g_w4_lambda,sc.wind4_step,sc.wind4_min,sc.wind4_tile);
        if (g_rv) {   /* --rv 1: channels 0-1 are recto / verso side papyrus, not the phase (predict --fit-fields refuses it); --rv 2: its own pair (version 2) */
            size_t n2=strlen(runtime_extra); runtime_extra[n2-2]=0;
            if (g_rv == 2) snprintf(runtime_extra+n2-2,sizeof runtime_extra-n2+2,",\"rv\":{\"version\":2,\"recto\":%d,\"verso\":%d,\"iso\":%d,\"lambda\":%.9g,\"rule\":\"recto side = phase < 1/2 turn (recto face k .. midway to k+1), verso the outer half; papyrus only, void 0\"}}}",g_rv_ch,g_rv_ch+1,sc.rv_iso,g_rv_lambda);
            else snprintf(runtime_extra+n2-2,sizeof runtime_extra-n2+2,",\"rv\":{\"version\":1,\"recto\":%d,\"verso\":%d,\"iso\":%d,\"rule\":\"recto side = phase < 1/2 turn (recto face k .. midway to k+1), verso the outer half; papyrus only, void 0\"}}}",g_side_ch,g_side_ch+1,sc.rv_iso);
        }
        if (g_ink2) {   /* --ink-head: the ink channel (predict --fit-zarr --channel ink writes it beside the fields) */
            size_t n2=strlen(runtime_extra); runtime_extra[n2-2]=0;
            snprintf(runtime_extra+n2-2,sizeof runtime_extra-n2+2,",\"ink\":%d,\"ink_lambda\":%.9g}}",g_ink2_ch,g_ink_lambda);
        }
    } else if (g_unwrap) {   /* channel layout of the unwrap heads */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        char dum_s[48] = ""; if (g_dens_um > 0) snprintf(dum_s, sizeof dum_s, ",\"density_um\":%.9g", g_dens_um);
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"unwrap\":{\"version\":1,\"channels\":{\"recto\":0,\"ink\":1,\"phase\":[%d,%d],\"normal\":[%d,%d,%d,%d,%d,%d],\"density\":%d},\"normal\":\"n_z^2, n_y^2, n_x^2, 0.5+n_z n_y, 0.5+n_z n_x, 0.5+n_y n_x\",\"density\":\"%s, rho = |grad phase| turns per voxel\",\"density_scale\":%.9g%s,\"density_code\":%d,\"packed_weight\":%.9g,\"packed_um\":%.9g,\"ink_lambda\":%.9g,\"ink_dice\":%.9g,\"normal_lambda\":%.9g,\"density_lambda\":%.9g,\"normal_step\":%d}}",
                 g_side_ch,g_side_ch+1,g_norm_ch,g_norm_ch+1,g_norm_ch+2,g_norm_ch+3,g_norm_ch+4,g_norm_ch+5,g_norm_ch+6,
                 g_dens_code ? "x / (1 + x), x = density_scale rho" : "min(1, density_scale rho)",g_dens_scale,dum_s,g_dens_code,g_packed_w,g_packed_um,g_ink_lambda,g_ink_dice,g_norm_lambda,g_dens_lambda,g_norm_s);
        if (g_cond) {   /* conditioned inference (predict --cond-sweep): inside the unwrap object */
            n=strlen(runtime_extra); runtime_extra[n-2]=0;
            snprintf(runtime_extra+n-2,sizeof runtime_extra-n+2,",\"cond\":{\"version\":1,\"inputs\":[4,5,6],\"input\":\"cos, sin of 2 pi q / 14, mask\",\"channels\":[%d,%d,%d,%d],\"periods\":[14,2],\"lambda\":%.9g,\"loss\":\"%s\"}}}",
                     g_cond_ch,g_cond_ch+1,g_cond_ch+2,g_cond_ch+3,g_cond_lambda,g_cond_outside?"outside":"all");
        }
        if (g_pap_head) {   /* the papyrus / void head: inside the unwrap object */
            n=strlen(runtime_extra); runtime_extra[n-2]=0;
            snprintf(runtime_extra+n-2,sizeof runtime_extra-n+2,",\"papyrus\":{\"version\":1,\"channel\":%d,\"labels\":\"gap\",\"cut\":[%.9g,%.9g],\"sigma\":%.9g,\"band\":%.9g,\"local\":%d,\"local_sigma\":%.9g,\"local_depth\":%.9g,\"local_margin\":%.9g,\"lambda\":%.9g}}}",
                     g_pap_ch,g_paph.t_lo,g_paph.t_hi,g_paph.sigma,g_paph.band,g_paph.local,g_paph.local_sigma,g_paph.local_depth,g_paph.local_margin,g_pap_lambda);
        }
    }
    if (sc.phase_near_um > 0) {   /* the phase supervision radius */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"phase_near_um\":%.9g}",sc.phase_near_um);
    }
    if (g_dvn || g_dgap_um > 0) {   /* --density-nll (predict --fit-dv reads the channel), --density-min-gap-um; written only when on */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        if (g_dvn) snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"density_nll\":{\"channel\":%d,\"lambda\":%.9g,\"beta\":%.9g,\"mean\":%d,\"smin\":-12,\"smax\":6}}",
                            g_dv_ch,g_dv_lambda,g_dv_beta,g_dv_mean);
        else snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,"}");
        if (g_dgap_um > 0) { n=strlen(runtime_extra); runtime_extra[n-1]=0; snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"density_min_gap_um\":%.9g}",g_dgap_um); }
    }
    if (g_topo_lambda > 0) {   /* the wrap-count loss */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"topo_loss\":{\"lambda\":%.9g,\"len\":%d,\"stride\":%d}}",g_topo_lambda,g_topo_len,g_topo_k);
    }
    if (g_count_lambda > 0) {   /* the count loss */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"count_loss\":{\"lambda\":%.9g,\"segments\":%d,\"length\":%d,\"strata\":%d}}",g_count_lambda,g_count_K,g_count_L,g_cnt_ns);
    }
    if (g_Pz != P) {   /* slab windows: the training window's depth (predict --window-z) */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"train_window_z\":%d}",g_Pz);
    }
    if (g_sheet) {
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"task\":\"surface_winding\",\"sheet\":{\"version\":1,\"units\":\"turns\",\"outputs\":[\"surface_logit\",\"winding_residual\"],\"geometry_sha256\":\"%s\",\"reference_sha256\":\"%s\",\"variant\":%d,\"schedule_start\":%d}}",g_sheet->manifest_sha,g_sheet->reference_sha,g_sheet_variant,schedule_start);
    }
    {
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"augmentation\":{\"version\":1,\"mode\":%d,\"ct\":%d,\"symmetry_p\":%.9g,\"axis_jitter\":%.9g,\"axis_jitter_p\":%.9g,\"axis_jitter_deg\":%.9g,\"geometry\":%d,\"rotate_degrees\":%.9g,\"rotate_p\":%.9g,\"elastic_voxels\":%.9g,\"elastic_p\":%.9g,\"label_morph_voxels\":%.9g,\"label_morph_p\":%.9g,\"soft_sigma\":%.9g,\"sheet_band_scale\":%.9g}}",
            sc.augment,sc.ct_augment,sc.symmetry_p,sc.axis_jitter,sc.axis_jitter_p,sc.axis_jitter_deg,sc.geometry_augment,sc.rotate_degrees,sc.rotate_p,sc.elastic,sc.elastic_p,sc.label_morph,sc.label_morph_p,sc.soft,sheet_band_scale);
    }
    if (scan_aug_enabled(&sc.scan) || (sc.affine_p>0 && sc.scan.strength>0)) {   /* recorded only when on: older runs keep their metadata */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        int k=snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"scan_augmentation\":{\"version\":1,\"strength\":%.9g,\"drop_ignore\":%d,\"affine_p\":%.9g,\"aniso\":%.9g,\"shear\":%.9g,\"p\":{",
            sc.scan.strength,sc.scan.drop_ignore,sc.affine_p,sc.affine_aniso,sc.affine_shear);
        for (int i=0;i<SA_N;i++) k+=snprintf(runtime_extra+n-1+k,sizeof runtime_extra-n+1-k,"%s\"%s\":%.9g",i?",":"",scan_aug_names[i],sc.scan.p[i]);
        k+=snprintf(runtime_extra+n-1+k,sizeof runtime_extra-n+1-k,"}");
        { int any=0; for (int i=0;i<SA_N;i++) if (sc.scan.s[i]>0) { k+=snprintf(runtime_extra+n-1+k,sizeof runtime_extra-n+1-k,"%s\"%s\":%.9g",any?",":",\"s\":{",scan_aug_names[i],sc.scan.s[i]); any=1; } if (any) k+=snprintf(runtime_extra+n-1+k,sizeof runtime_extra-n+1-k,"}"); }
        if (sc.scan.nhist) k+=snprintf(runtime_extra+n-1+k,sizeof runtime_extra-n+1-k,",\"hist_targets\":%d",sc.scan.nhist);
        snprintf(runtime_extra+n-1+k,sizeof runtime_extra-n+1-k,"}}");
        fprintf(stderr,"scanner augmentation: strength %.3g, drop-ignore %d, affine p %.3g (aniso %.3g shear %.3g); p",sc.scan.strength,sc.scan.drop_ignore,sc.affine_p,sc.affine_aniso,sc.affine_shear);
        for (int i=0;i<SA_N;i++) if (sc.scan.p[i]>0) fprintf(stderr," %s %.3g%s",scan_aug_names[i],sc.scan.p[i],sc.scan.s[i]>0?"*":"");
        { int any=0; for (int i=0;i<SA_N;i++) if (sc.scan.s[i]>0) { fprintf(stderr,"%s%s %.3g",any?", ":"; strength ",scan_aug_names[i],sc.scan.s[i]); any=1; } }
        fprintf(stderr,"\n");
    }
    if (strcmp(g_aug_name,"none") || sc.zoom_out_p>0) {   /* recorded when not the old default (older runs keep their metadata) */
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"aug\":{\"preset\":\"%s\",\"zoom_min\":%.9g,\"zoom_p\":%.9g,\"zoom_max\":%.9g,\"zoom_out_p\":%.9g}}",
                 g_aug_name,sc.zoom_min,sc.zoom_p,sc.zoom_max,sc.zoom_out_p);
    }
    fprintf(stderr,"augmentation preset %s: zoom in to %.3g p %.3g, out to %.3g p %.3g\n",g_aug_name,sc.zoom_min,sc.zoom_p,sc.zoom_max,sc.zoom_out_p);
    fprintf(stderr,"augmentation: mode %d, CT %d, symmetry p %.3g, axis jitter %.3g voxels (p %.3g, <= %.3g degrees), geometry %d (rotation +/-%.3g degrees p %.3g; elastic <=%.3g voxels p %.3g), soft-band dilation/erosion +/-%.3g voxels p %.3g\n",
        sc.augment,sc.ct_augment,sc.symmetry_p,sc.axis_jitter,sc.axis_jitter_p>0?sc.axis_jitter_p:.1,sc.axis_jitter_deg>0?sc.axis_jitter_deg:2,sc.geometry_augment,sc.rotate_degrees,sc.rotate_p,sc.elastic,sc.elastic_p,sc.label_morph,sc.label_morph_p);
    if (schedule_seconds) {
        size_t n=strlen(runtime_extra); runtime_extra[n-1]=0;
        snprintf(runtime_extra+n-1,sizeof runtime_extra-n+1,",\"time_schedule\":{\"version\":1,\"seconds\":%.9g,\"elapsed_at_launch\":%.9g,\"warmup_seconds\":%.9g,\"cooldown\":%.9g}}",
            schedule_seconds,schedule_elapsed,warmup_seconds,cooldown);
    }
    strcpy(checkpoint_extra, runtime_extra);
    if (plan && cover_checkpoint_extra(runtime_extra, &coverage, checkpoint_extra, sizeof checkpoint_extra)) return 2;
    fprintf(stderr, "model widths"); for (int i = 0; i < cfg.nlev; i++) fprintf(stderr, " %d", cfg.widths[i]);
    if (cfg.l0_norm) fprintf(stderr, " (level-0 norm %s)", cfg.l0_norm == 1 ? "none" : cfg.l0_norm == 2 ? "ema" : cfg.l0_norm == 3 ? "ws" : "slab");
    if (cfg.gn_ema) fprintf(stderr, " (GroupNorm: running statistics, %ld updates so far)", unet_gn_ema_updates(G[0].u));
    if (g_Pz != P) fprintf(stderr, ": %zu params; window %dx%dx%d (slab) B=%d x %d GPU(s) [", np, g_Pz, P, P, B, ng); else fprintf(stderr, ": %zu params; P=%d B=%d x %d GPU(s) [", np, P, B, ng); for (int g = 0; g < ng; g++) fprintf(stderr, "%s%d", g ? "," : "", devs[g]); fprintf(stderr, "] %s%s\n", nn_get_tf32() ? "tensor cores (see precision.txt for compute and storage)" : "fp32", split ? ", each window split along z" : "");
    split_ctx *sctx = split ? split_create(devs[0], devs[1]) : nullptr;
    g_split_same = split && devs[0] == devs[1];
    nn_init(G[0].dev);
    const int ar2 = ng == 2 && ufsm_env_on("UFSM_GRAD_AR2");   /* UFSM_GRAD_AR2=1: nn_grad_allreduce2 (halves, both directions at once, no receive buffer on GPU 0) */
    /* on GPU 0: incoming gradients of the other GPUs, in chunks of GPEER floats (2026-11-13: a whole np copy was 416 MB of GPU 0 outside the
       memory plan at the 104 M scratch2 net; a 64 MB chunk costs one more copy + axpy launch per chunk, ~7 per step) */
    const size_t GPEER = np < ((size_t)16 << 20) ? np : (size_t)16 << 20;
    float *gpeer = ng > 1 && !ar2 ? nn_malloc(GPEER * 4) : nullptr;
    /* --accum K: gradient accumulation, K windows (steps) per optimizer update. Every step is still one window: its forward / backward, loss,
       log and mix lines, the lr schedule (so --warmup and --steps count windows); its gradient is added into gacc and the update (clip,
       Muon / AdamW at optimizer step step / K, EMA) runs on the mean of the accumulated windows at steps that are multiples of K. A
       non-finite window is left out of the mean. --ckpt-every / SNAP should be multiples of K (a checkpoint between updates drops the
       partial sum). = batch K exactly (tests/test_accum.sh: lr 0 / --det) */
    const int acc_auto = !strcmp(opt(argc, argv, "--accum", "1"), "auto");
    /* --accum auto (gns.h accum_ctl): K grows with K_gns x B_noise. The state a resume continues from (checkpoint "gns": the accumulation,
       the step it took effect and the updates before it, the EMAs) */
    int saved_acc = 0, acc_anchor = 0; long upd_base = 0, upd_cnt = 0;   /* upd_cnt: the updates APPLIED since the anchor (a skipped boundary is not one) */
     gns_ema gns_saved = {0}; int gns_have = 0;
    int ts_acc = 0, ts_an = 0; long ts_ub = 0; float ts_gs = 0.f;   /* the checkpoint's "trainstate" (none: 0) */
    if (resume && step0 > 0) {
        char *h = checkpoint_header_line(resume); const char *q = h ? strstr(h, "\"gns\":{") : nullptr;
        const char *ts = h ? strstr(h, "\"trainstate\":{") : nullptr;
        if (ts) { const char *v;
            if ((v = strstr(ts, "\"accum\":"))) ts_acc = atoi(v + 8);
            if ((v = strstr(ts, "\"anchor\":"))) ts_an = atoi(v + 9);
            if ((v = strstr(ts, "\"upd\":"))) ts_ub = atol(v + 6);
            if ((v = strstr(ts, "\"gscale\":"))) ts_gs = (float)atof(v + 9);
        }
        char gq[1024] = ""; if (q) { const char *e = strchr(q, '}'); snprintf(gq, sizeof gq, "%.*s", e ? (int)(e - q + 1) : 1000, q); q = gq; }   /* (the "gns" object only: "trainstate" follows it) */
        if (q) {
            const char *v;
            if ((v = strstr(q, "\"g2\":"))) { gns_saved.g2 = atof(v + 5); gns_have = 1; }
            if ((v = strstr(q, "\"s\":"))) gns_saved.s = atof(v + 4);
            if ((v = strstr(q, "\"w\":"))) gns_saved.w = atof(v + 4);
            if ((v = strstr(q, "\"n\":"))) gns_saved.n = atol(v + 4);
            if ((v = strstr(q, "\"accum\":"))) saved_acc = atoi(v + 8);
            if (saved_acc > 0 && acc_auto) {   /* the updates so far: those before the saved anchor + the saved accumulation's since */
                long ub = 0; int an = 0;
                if ((v = strstr(q, "\"upd\":"))) ub = atol(v + 6);
                if ((v = strstr(q, "\"anchor\":"))) an = atoi(v + 9);
                upd_base = ub + (step0 - an) / saved_acc; acc_anchor = step0;
            }
        }
        free(h);
    }
    char amin_def[16]; snprintf(amin_def, sizeof amin_def, "%d", saved_acc > 0 ? saved_acc : 1);
    const int acc_amin = opt_atoi("--accum-min", opt(argc, argv, "--accum-min", amin_def));
    int accum = acc_auto ? acc_amin : opt_atoi("--accum", opt(argc, argv, "--accum", "1"));
    if (g_isf && (acc_auto || accum != 1)) { fprintf(stderr, "--ink-surf: --accum 1 only (the surface head steps every window)\n"); return 2; }
    const int acc_amax = opt_atoi("--accum-max", opt(argc, argv, "--accum-max", "64"));
    if (acc_auto && saved_acc > accum) accum = saved_acc;   /* (resume: where the controller left it, at least --accum-min) */
    if (accum > acc_amax && acc_auto) accum = acc_amax;
    if (accum < 1 || accum > 64 || acc_amax < 1 || acc_amax > 64) { fprintf(stderr, "--accum K: 1..64 or auto (--accum-min / --accum-max 1..64)\n"); return 2; }
    if (!acc_auto && ts_acc > 0) {   /* a fixed --accum resumed from a checkpoint with "trainstate": the optimizer's step count goes on (audit 2026-11-14: an older
                                        checkpoint resumed at another --accum restarted it at step / accum, e.g. update 287 -> 250 when 4 -> 5) */
        if (ts_acc == accum) { acc_anchor = ts_an; upd_base = ts_ub; }   /* (the same alignment: updates at the same steps as before) */
        else { upd_base = ts_ub + (step0 - ts_an) / ts_acc; acc_anchor = step0;   /* (the partial sum at the checkpoint is dropped, as with auto) */
               fprintf(stderr, "--accum %d (the checkpoint's: %d): the optimizer step continues at update %ld, updates every %d steps from step %d\n", accum, ts_acc, upd_base, accum, step0); }
    }
    upd_cnt = step0 > acc_anchor ? (step0 - acc_anchor) / accum : 0;   /* (after the "trainstate" alignment: the updates since the anchor) */
    if (ts_gs > 0.f && nn_get_f16()) {   /* the checkpoint's 16-bit gradient scale (--gscale-grow), unless --gscale is given */
        int given = 0; for (int i = 1; i < argc; i++) given |= !strcmp(argv[i], opt_n("--gscale"));
        if (!given) { nn_set_grad_scale(ts_gs); fprintf(stderr, "gradient scale %g (the checkpoint's)\n", ts_gs); }
    }
    const accum_cfg acc_cfg = {.k = opt_atof("--gns-k", opt(argc, argv, "--gns-k", "1")), .margin = opt_atof("--accum-margin", opt(argc, argv, "--accum-margin", "1.25")), .wps = nl * B,
                               .warm = opt_atoi("--accum-warm", opt(argc, argv, "--accum-warm", "1000")), .hold = opt_atoi("--accum-hold", opt(argc, argv, "--accum-hold", "200")),
                               .gap = opt_atoi("--accum-gap", opt(argc, argv, "--accum-gap", "500")), .amax = acc_amax};
    if (!(acc_cfg.k > 0) || !(acc_cfg.margin >= 1) || acc_cfg.warm < 0 || acc_cfg.hold < 1 || acc_cfg.gap < 0) { fprintf(stderr, "--gns-k > 0, --accum-margin >= 1, --accum-warm >= 0, --accum-hold >= 1, --accum-gap >= 0\n"); return 2; }
    accum_ctl actl = accum_ctl_make(accum, &acc_cfg);
    /* --replica-check N (default 1000 steps, 0 off; data parallel and --split z: both cards hold the whole net and must stay equal, split audit #6),
       --replica-sync 1: replica_check */
    const int rep_every = ng > 1 ? opt_atoi("--replica-check", opt(argc, argv, "--replica-check", "1000")) : (opt(argc, argv, "--replica-check", nullptr), 0);
    const int rep_sync = opt_atoi("--replica-sync", opt(argc, argv, "--replica-sync", "0"));
    if (rep_every < 0 || rep_sync < 0 || rep_sync > 1) { fprintf(stderr, "--replica-check N >= 0, --replica-sync 0|1\n"); return 2; }
    if (acc_auto) fprintf(stderr, "--accum auto: %d windows per step, accum %d%s (max %d): target K %g x B_noise, up only, after %d updates, %d updates above %g x, a change per %d updates at most, x2 at most; lr unchanged\n",
                          acc_cfg.wps, accum, saved_acc > 0 ? " (resumed)" : "", acc_amax, acc_cfg.k, acc_cfg.warm, acc_cfg.hold, acc_cfg.margin, acc_cfg.gap);
    { const long wpu = (long)accum * acc_cfg.wps; const float de = ema_update_decay(ema, ema_per_win, wpu, 1000);
      fprintf(stderr, "ema: --ema %g per %s: decay %.6f per update (%ld windows per update), horizon %.0f updates = %.0f windows (0.9 for the first 100 updates)\n",
              ema, ema_per_s, de, wpu, 1.0 / (1.0 - de), (double)wpu / (1.0 - de)); }
    float *gacc[64] = {nullptr}; int nacc_win = 0; long nclip_log = 0;   /* (nclip_log: --clip hits since the last log line; logged when > 0) */
    g_stop_upd = opt_atoi("--stop-at-update", opt(argc, argv, "--stop-at-update", "0")) != 0;
    if (accum > 1 || (acc_auto && acc_amax > 1)) { for (int g = 0; g < ng; g++) { nn_init(G[g].dev); gacc[g] = nn_malloc(np * 4); }
        fprintf(stderr, "--accum %d: %d steps per optimizer update = %d windows (%d GPU(s) x B %d each); the schedule, --warmup and --steps count STEPS (%d windows each); updates at steps %% %d == 0\n",
                accum, accum, accum * nl * B, nl, B, nl * B, accum); }
    if (warmup_upd > 0) warmup = warmup_upd * accum;   /* --warmup-updates: the warmup in optimizer updates (at the starting accumulation; --accum auto keeps the steps) */
    if (!time_horizon) fprintf(stderr, "schedule: warmup %d steps = %.1f updates, run %d steps = %.0f updates (%.0f windows) at accum %d x %d window(s) per step\n",
                               warmup, (double)warmup / accum, steps, (double)steps / accum, (double)steps * nl * B, accum, nl * B);
    /* --gns 1: the gradient noise scale B_noise (critical batch size, gns.h) from two squared norms of the raw gradient (before clipping,
       Muon, weight decay) at two batch sizes, both already at hand: with --accum K each step's all-reduced gradient (b = nl B windows; its
       norm is computed anyway) against the update's mean (B = K nl B; ditto): no extra work. Without --accum on several replicas (no
       --split): each replica's own gradient (b = B, the replicas' mean |g|^2; one more norm per GPU per step) against the all-reduced one.
       One GPU without --accum has no pair. Default on whenever there is a pair; --gns-beta: the EMAs' decay per update */
    const int gns_can = accum > 1 || acc_auto || (ng > 1 && !split);   /* (the pairing follows the current accumulation) */
    const int gns_ask = opt_atoi("--gns", opt(argc, argv, "--gns", gns_can ? "1" : "0"));
    const double gns_beta = opt_atof("--gns-beta", opt(argc, argv, "--gns-beta", "0.99"));
    if (!(gns_beta >= 0 && gns_beta < 1)) { fprintf(stderr, "--gns-beta: 0 <= beta < 1\n"); return 2; }
    const int gns_on = gns_ask && gns_can;
    /* --gns-skip-echo 1 (audit 11-14 train #11 lower; default 0): an update holding an --echo-max echo (batch use > 0: the same window again,
       a new augmentation) gives no B_noise pair -- an echo correlates the small-batch gradients and biases B_noise low (gns.h assumes
       independent windows), which --accum auto then reads as a smaller critical batch. Logged: the updates skipped */
    const int gns_skip_echo = opt_atoi("--gns-skip-echo", opt(argc, argv, "--gns-skip-echo", "0")) != 0; long gns_echo_skipped = 0; int upd_echo = 0;
    if (gns_ask && !gns_can) fprintf(stderr, "--gns: no estimate on one GPU without --accum (or --split without --accum): one batch size only\n");
    if (gns_on) fprintf(stderr, "--gns: gradient noise scale from |g|^2 at %d vs %d windows, EMA decay %g per update\n", accum > 1 ? nl * B : B, accum > 1 ? accum * nl * B : nl * B, gns_beta);
    if (acc_auto && !gns_on) { fprintf(stderr, "--accum auto needs --gns 1\n"); return 2; }
    gns_ema gns = gns_make(gns_beta); double gns_small = 0;
    /* --gns-groups 1 (default with --gns and --accum): B_noise per layer group (unet_grad_groups), same pair of batch sizes (targeted/dpgrad #3) */
    enum { GG_MAX = 40 };
    const int gg_on = gns_on && (accum > 1 || acc_auto) && opt_atoi("--gns-groups", opt(argc, argv, "--gns-groups", "1")) && !g_head_only;
    gns_ema ggn[GG_MAX]; double ggs[GG_MAX], gg_small[GG_MAX]; char ggname[GG_MAX][8]; int gg_n = 0;
    for (int k = 0; k < GG_MAX; k++) { ggn[k] = gns_make(gns_beta); gg_small[k] = 0; }
    double acc_gs = 0, acc_gu = 0; int n_gs = 0, n_gu = 0;   /* the log's gn split: the mean of the per-step (nl-window) norms, the mean of the updates' norms */
    if (gns_on && gns_have) { gns.g2 = gns_saved.g2; gns.s = gns_saved.s; gns.w = gns_saved.w; gns.n = gns_saved.n;   /* (resume: the EMAs go on) */
        fprintf(stderr, "--gns: resumed EMAs, B_noise %.0f windows (|G|^2 %.3g, S %.3g)\n", gns_bnoise(&gns), gns_g2(&gns), gns_s(&gns)); }   /* (the small-batch |g|^2 sum since the last update) */

    /* validation set: fixed batches from the held-out boxes (unaugmented), scored on GPU 0 */
    sample_cfg vc = sc; vc.gpu_aug = 0; vc.cover = nullptr; vc.cover_start = 0; vc.ct_augment = 0; vc.axis_jitter = 0; vc.geometry_augment=0; vc.label_morph=0; vc.scan.strength=0; vc.affine_p=0; vc.crush.p=0; vc.xscan_p=0; vc.tear_p=0; vc.delam_p=0; vc.curv_p=0; vc.incl_p=0; vc.density_p=0; { const char *vs = opt(argc, argv, "--val-seed", nullptr); vc.seed = (vs ? (uint64_t)atoll(vs) : seed) + 777; }   /* --val-seed: other training seeds on the same windows */ vc.augment = 0; vc.nworkers = 4; vc.nbuf = 2; vc.holdout = 1; vc.rung_shift_p = 0; vc.thp_off = 1;   /* (no huge pages: the regen workers sat 95 % in THP compaction, try9 11-17) */
    vc.echo_max = 0; vc.replay = 1; vc.replay_gap = 0;   /* (2026-11-14 try6: validation draws each window once; echo / replay need --gpu-aug 2 cube batches,
                                                           which vc.gpu_aug = 0 is not, so --echo-max refused the validation sampler and the run did not start) */
    { int any = 0; for (int i = 0; i < S->n; i++) any |= S->src[i].hold_n[0] > 0 || (S->src[i].srp && S->src[i].srp->nte > 0); if (!any) { vc.holdout = 0;
        /* (eval audit 11-14 #7: a warning let runs report training-set scores as validation.) Refused when validation was asked for
           (--val-batches given, as every launch script does: try7 passes 32); the implicit default only warns, so the test fixtures'
           sources (no holdout_file) still train (sweep 11-14: ~20 GPU tests died on return 2) */
        if (nval > 0 && opt(argc, argv, "--val-batches", nullptr) && !opt_atoi("--val-train-ok", opt(argc, argv, "--val-train-ok", "0"))) {
            fprintf(stderr, "no holdout boxes in the sources: validation would come from the training distribution; add \"holdout_file\" boxes, --val-batches 0, or --val-train-ok 1\n"); return 2; }
        fprintf(stderr, "no holdout boxes in the sources: validation batches come from the training distribution (--val-train-ok 1)\n"); } }
    /* the validation windows are the first nval batches of a deterministic sampler (each window from its own seeded rng: the same
       windows in every run with this seed), drawn once here. --val-store disk (default): kept in an unlinked file in the run directory
       (3 B per voxel each with --gpu-input and packed targets; its space returns when the trainer exits) and read back at every pass
       through one host batch; ram: copies in host RAM (the former layout); regen: drawn again at every pass (no copies; the pass waits
       for 3 sampler workers). The sheet prior's per-window records keep ram. */
    vc.deterministic = 1; vc.nworkers = 3; vc.nbuf = 3;
    /* --val-P N: N^3 windows (vc.P), whatever the training window; the batch layout helpers see the validation size while they run */
    const int vP = g_valP ? g_valP : P, Pz_tr = g_Pz;
    const size_t p3v = g_valP ? (size_t)vP * vP * vP : p3;
    if (g_valP) { vc.P = vP; vc.Pz = 0; g_Pz = vP; }
    uint64_t vhash = 0x9E3779B97F4A7C15ull;   /* the validation windows' bytes (the same windows across runs: the same hash) */
    const char *vmode_s = opt(argc, argv, "--val-store", "disk");
    int vmode = !strcmp(vmode_s, "ram") ? VAL_RAM : !strcmp(vmode_s, "regen") ? VAL_REGEN : !strcmp(vmode_s, "disk") ? VAL_DISK : -1;
    if (vmode < 0) { fprintf(stderr, "--val-store: disk, ram or regen\n"); return 2; }
    if (vmode == VAL_DISK && sc.sheet) vmode = VAL_RAM;
    batch *val = calloc((size_t)nval, sizeof *val);
    valdisk vdk = {.fd = -1};
    if (nval > 0 && vmode != VAL_REGEN) {
        if (vmode == VAL_DISK) {
            char vp[1400]; snprintf(vp, sizeof vp, "%s/.val-windows", out);
            vdk.fd = open(vp, O_RDWR | O_CREAT | O_TRUNC, 0600);
            if (vdk.fd < 0 || unlink(vp)) { fprintf(stderr, "cannot create %s (--val-store ram or regen avoid it)\n", vp); return 1; }
        }
        sampler *vs = sampler_start(S, &vc);   /* --val-batches 0: no validation (e.g. windows wider than the holdout) */
        if (!vs) { fprintf(stderr, "cannot construct validation sampler\n"); return 1; }
        int to_regen = 0;
        for (int i = 0; i < nval; i++) {
            batch *b = sampler_next(vs);
            if (!b) { nval = i; break; }
            void **fb[VAL_NF], **fv[VAL_NF]; size_t sz[VAL_NF];
            const int nf = val_fields(b, B, p3v, fb, sz); val_fields(&val[i], B, p3v, fv, sz);
            for (int k = 0; k < nf; k++) if (!*fb[k]) { fprintf(stderr, "validation batch: field %d of %d not filled by the sampler\n", k, nf); return 1; }
            if (i == 0) {   /* the store's size: nval x the batch's fields (2026-11-15 try7, P 768: 32 x 5.0 GB = 159 GB filled /vesuvius, then the
                               run died; the dirty pages also counted against the train slice's memory). Disk: refuse below the free space +
                               20 GB, falling back to regen (the same windows drawn again at each pass); RAM: refuse above half the host memory */
                size_t per = 0; for (int k = 0; k < nf; k++) per += sz[k];
                const double tot = (double)per * nval; struct statvfs fs; double fr = vmode == VAL_DISK && !statvfs(out, &fs) ? (double)fs.f_bavail * fs.f_frsize : -1;
                if (vmode == VAL_DISK && getenv("UFSM_VAL_DISK_FREE_GB")) fr = atof(getenv("UFSM_VAL_DISK_FREE_GB")) * 1e9;   /* (tests: a full disk) */
                fprintf(stderr, "validation windows: %d x %.2f GB = %.1f GB (--val-store %s)\n", nval, per / 1e9, tot / 1e9, vmode_s);
                if (vmode == VAL_DISK && fr >= 0 && tot + 20e9 > fr) {
                    fprintf(stderr, "validation windows: %.1f GB would leave less than 20 GB of the %.1f GB free on %s: --val-store regen instead "
                                    "(the same windows drawn again at each pass; --val-batches fewer or --val-P smaller to store them)\n", tot / 1e9, fr / 1e9, out);
                    to_regen = 1; sampler_release(vs, b); break;
                }
                if (vmode == VAL_RAM && tot > 0.5 * (double)sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE)) {
                    fprintf(stderr, "validation windows: %.1f GB in RAM is more than half the host memory: use --val-store regen or fewer --val-batches\n", tot / 1e9); return 1; }
            }
            for (int k = 0; k < nf; k++) vhash = hash_bytes(vhash, *fb[k], sz[k]);
            for (int k = 0; k < nf; k++)
                if (vmode == VAL_RAM) { *fv[k] = ck_host(malloc(sz[k]), sz[k], "validation batch"); memcpy(*fv[k], *fb[k], sz[k]); }
                else if (pwrite_all(vdk.fd, *fb[k], sz[k], vdk.bytes)) {
                    fprintf(stderr, "cannot write the validation windows (%s/.val-windows, unlinked, at %.1f GB): %s\n", out, vdk.bytes / 1e9, strerror(errno)); return 1; }
                else vdk.bytes += sz[k];
            if (vmode == VAL_DISK) { fdatasync(vdk.fd); posix_fadvise(vdk.fd, 0, 0, POSIX_FADV_DONTNEED); }   /* (written pages out of the page cache per batch: not charged to the slice) */
            if (vmode == VAL_RAM) { val[i].sheet=calloc((size_t)B,sizeof *val[i].sheet); val[i].sheet[0]=sheet_clone(b->sheet?b->sheet[0]:nullptr); }
            sampler_release(vs, b);
        }
        int validation_failed = sampler_failed(vs);
        sampler_stop(vs);
        if (validation_failed) { fprintf(stderr, "validation sampler failed\n"); return 1; }
        if (to_regen) { close(vdk.fd); vdk.fd = -1; vdk.bytes = 0; vmode = VAL_REGEN; vmode_s = "regen"; }
        if (vmode == VAL_REGEN) fprintf(stderr, "%d validation batches, drawn again at every validation pass (--val-store regen)\n", nval);
        else if (vmode == VAL_DISK) {   /* one host batch to read them back into; the written pages leave the page cache */
            void **fv[VAL_NF]; size_t sz[VAL_NF];
            const int nf = val_fields(&vdk.buf, B, p3v, fv, sz);
            for (int k = 0; k < nf; k++) if (!(*fv[k] = malloc(sz[k]))) { fprintf(stderr, "out of host memory (validation batch)\n"); return 1; }
            fdatasync(vdk.fd); posix_fadvise(vdk.fd, 0, 0, POSIX_FADV_DONTNEED);
        }
        if (vmode != VAL_REGEN) fprintf(stderr, "%d validation batches of %d^3, %s (--val-store %s), windows hash %016llx\n", nval, vP, vmode == VAL_RAM ? "held in host RAM" : "in an unlinked file in the run directory, read back at each pass", vmode_s, (unsigned long long)vhash);
    } else if (nval > 0) fprintf(stderr, "%d validation batches, drawn again at every validation pass (--val-store regen)\n", nval);
    else fprintf(stderr, "0 validation batches\n");
    g_Pz = Pz_tr;

    if (!sc.cover && (step0 > 0 || step_loaded > 0)) {   /* resumed: a fresh sample stream (the per-sample seeds count from batch 0 at every sampler start, so a
                                       resume under --det replayed the windows and augmentations of steps 1, 2, ...); validation keeps its seed.
                                       --finetune (step0 0): from the loaded checkpoint's step and a marker, else it replayed the base run's stream (rng audit #1) */
        sc.seed = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(step0 > 0 ? step0 : step_loaded) ^ (step0 > 0 ? 0 : 0xF17E7E57F17E7E57ull);
        fprintf(stderr, "%s at step %d: training sample stream reseeded\n", step0 > 0 ? "resumed" : "fine-tune from a checkpoint", step0 > 0 ? step0 : step_loaded);
    }
    if (!opt_atoi("--sampler-slots", opt(argc, argv, "--sampler-slots", "0"))) {   /* the default slot count against the host memory available now */
        const size_t p3s = (size_t)g_Pz * P * P, slotb = (size_t)B * p3s * ((size_t)g_xs * xbytes() + (g_pack ? 1 : NCH + 1) + (g_aff != 0) + (g_side != 0)
                           + (g_unwrap != 0) + 2 * (g_unwrap2 != 0) + g_naux + (g_cond != 0) + (g_pap_head != 0)) + rad_bytes(B), win = slotb + 4 * p3s;   /* + a worker's scratch */
        const size_t avail = host_mem_available(), budget = avail / 10 * 7;
        int cap = win ? (int)(budget / win) : sc.nbuf;
        if (cap < 3) cap = 3;   /* (one uploading, two drawing) */
        if (avail && cap < sc.nbuf) {
            fprintf(stderr, "sampler: %d slots (not %d): %.2f GB per window in flight (slot + worker scratch), %.1f GB host memory available; --sampler-slots sets it\n",
                    cap, sc.nbuf, win / 1e9, avail / 1e9);
            sc.nbuf = cap;
        }
        /* a worker fills a whole slot, so with fewer free slots than workers the rest park on the slot condition variable (the desk's
           unwrap2 run: 28 workers, 2 GPUs, B 1 -> 10 slots, the trainer holding some, ~6-10 drawing): by default every worker a slot
           plus 2 per GPU with the trainer and 2 ready, as far as the memory left beside the workers' own scratch (~16 P^3 bytes each:
           draw()'s ttmp / big and pooled window buffers) allows. --det 1 hands batches out in order, so a slow window holds every
           finished one behind it in its slot (head-of-line): with draw times varying 2x (warped or not, scanner ops) a slot per
           worker kept ~60% of them drawing (a queue simulation reproduces the desk's 15 of 28); 1.5 slots per worker ~90% */
        const int want = ((sc.deterministic ? 3 * workers / 2 : workers) + B - 1) / B + 2 * ng + 2;
        if (avail && want > sc.nbuf && sc.nbuf == 4 * ng + 2) {
            const long long room = (long long)budget - (long long)workers * 16 * (long long)p3s - (long long)sc.nbuf * (long long)win;
            long long extra = room > 0 && slotb ? room / (long long)slotb : 0;
            if (extra > want - sc.nbuf) extra = want - sc.nbuf;
            sc.nbuf += (int)extra;
            fprintf(stderr, "sampler: %d slots for %d workers (B %d)%s\n", sc.nbuf, workers, B,
                    sc.nbuf < want ? ": host memory caps them, workers beyond the free slots wait (--sampler-slots sets it)" : "");
        }
    }
    if (sc.deterministic && sc.nbuf < (3 * workers / 2 + B - 1) / B + 2 * ng + 2)
        fprintf(stderr, "sampler: %d slots for %d workers under --det 1: batches leave in order, so finished windows wait in their slots behind "
                "slower ones and workers without a free slot idle; ~1.5 slots per worker + %d keep them drawing (fewer workers and more slots "
                "beat more workers: each idle worker holds ~16 P^3 bytes of scratch, a slot %.2f GB)\n", sc.nbuf, workers, 2 * ng + 2,
                (double)B * g_Pz * P * P * ((size_t)g_xs * xbytes() + (g_pack ? 1 : NCH + 1) + (g_side != 0) + 2 * (g_unwrap2 != 0) + g_naux) / 1e9);
    sc.slot_skip = g_tm_unused ? 1 | (!pm_used() ? 2 : 0) | (tm_slot_skip4(split) ? 4 : 0) : 0;   /* (after the validation config's copy: its stored batches keep every plane) */
    sc.plane_bank = plane_bank_want();   /* (after the validation config's copy too) */
    sc.w4_runs = sc.w4_dev && (!getenv("UFSM_W4_RUNS") || ufsm_env_on("UFSM_W4_RUNS"));   /* --gpu-aug 3: the winding as runs, no w4 / wcomp slot planes (sampler_start may drop it) */
    sc.ink_bits = g_rv && (!getenv("UFSM_INK_BITS") || ufsm_env_on("UFSM_INK_BITS"));   /* --rv: the papyrus plane as 1 known bit per voxel + ct8, built on the device (lab_upload); sampler_start may drop it */
    sc.replay_gap = opt_atoi("--replay-gap", opt(argc, argv, "--replay-gap", "0"));   /* (0: the slot count) */
    sc.replay = opt_atoi("--replay", opt(argc, argv, "--replay", "1"));   /* --replay K: each window trained K times, replays with a new device-side augmentation (sample.h) */
    g_lat_dp = (float)opt_atof("--lat-direct-p", opt(argc, argv, "--lat-direct-p", "0"));   /* --lat-direct-p F: direct windows from the sources' "latvol" twins (sample.h; default 0: none) */
    if (g_lat_dp > 0) {
        if (!g_lat || !g_lat_c || !sc.gpu_aug || B > 8) { fprintf(stderr, "--lat-direct-p: a --lat 4 network with a cell transform (--lat-basis or its checkpoint), --gpu-aug, B <= 8\n"); return 2; }
        if (g_lsplit || g_ssl) { fprintf(stderr, "--lat-direct-p: not with --split z (the hook writes whole-window rows; untested on a half) or --ssl (it would overwrite the student's masked input)\n"); return 2; }
        int nlv = 0; for (int i = 0; i < S->n; i++) nlv += S->src[i].lv_s != nullptr;
        fprintf(stderr, "train: --lat-direct-p %g: %d of %d sources have a \"latvol\" twin; their direct windows take the trunk's input from the stored cells (no step jitter)\n", g_lat_dp, nlv, S->n);
        sc.lat_direct_p = g_lat_dp;
    }
    tl_mark("plan + workspaces"); sampler *sp = sampler_start(S, &sc); g_vs_sp = sp; tl_mark("sampler start");
    if (!sp) return 1;
    char logp[1400]; snprintf(logp, sizeof logp, "%s/log.csv", out);
    if (step0) csv_extend_header(logp, "step,lr,loss,bce,dice,active,gnorm,val_loss,val_bce,val_dice,samples_per_s,wait_s,gns,gns_g2,gns_s,gate_s");   /* (a resumed run's older log.csv: the header gains the new columns) */
    FILE *log = fopen(logp, step0 ? "a" : "w");
    FILE *sheet_log=nullptr;
    if (g_sheet) {
        snprintf(logp,sizeof logp,"%s/geometry.csv",out); sheet_log=fopen(logp,step0&&!sheet_init?"a":"w");
        if (sheet_log) { fseek(sheet_log,0,SEEK_END); if (!ftell(sheet_log)) fputs("step,coordinate,continuity,ordering,path,gap,weighted,ramp\n",sheet_log); }
    }
    if (log) {
        fseek(log, 0, SEEK_END);
        if (ftell(log) == 0) fprintf(log, "step,lr,loss,bce,dice,active,gnorm,val_loss,val_bce,val_dice,samples_per_s,wait_s,gns,gns_g2,gns_s,gate_s\n");
    }
    signal(SIGINT, on_sig); signal(SIGTERM, on_sig);
    int prof = ufsm_env_on("UFSM_PROF");
    /* the on-the-fly ink's budget from what the plan left, not the fixed 1024 MiB (2026-11-20 FR1), sized once the FIRST STEP has ended
       (2026-11-28, atlas P 768 on card 0: sized here, before the loop, it took the free memory less 0.6 GB = 4.46 GB while the trainer's
       first step still had to allocate a 0.96 GB gradient buffer; the sampler's ink chunks took the room and that cudaMalloc failed with
       0.63 of 16.62 GB free). Until then the ink keeps the fixed budget the planner held free; after the first step: held + free - keep,
       keep = 256 MB + the shares of the lazy buffers that may come later (MIL, --val-P, --hs-tcache) when the ink shares a training card.
       A budget below the planned one prints DEFAULTED (UFSM_TEST_INKFLY_KEEP_MB: extra keep, tests) */
    size_t ink_keep = 0, ink_planned = 0;
    if (g_ink_dev >= 0 && inkfly_gpu_budget_from_free && inkfly_gpu_budget) {
        int same = 0; for (int g = 0; g < ng; g++) same |= nn_dev_phys(G[g].dev) == nn_dev_phys(g_ink_dev);
        const char *tk = getenv("UFSM_TEST_INKFLY_KEEP_MB");
        ink_keep = ((size_t)256 << 20) + (same ? g_mil_reserve + g_val_reserve + g_tc_reserve : 0) + (tk && atol(tk) > 0 ? (size_t)atol(tk) << 20 : 0);
        ink_planned = inkfly_gpu_budget();
        fprintf(stderr, "memory: the on-the-fly ink's GPU budget stays at the planned %.2f GB on GPU %d until the first step's buffers exist\n", ink_planned / 1e9, g_ink_dev);
    }
    double t0 = now(), tlog = t0, wait = 0, gate = 0, acc_active = 0, acc_loss = 0, acc_bce = 0, acc_dice = 0, acc_g = 0; int nacc = 0;
    if (seconds) fprintf(stderr, "training budget %.1fs, time-based warmup %.1fs\n", seconds, warmup_seconds);
    if (schedule_seconds) fprintf(stderr,"wall-time LR horizon %.1fs, elapsed %.1fs, warmup %.1fs; finite cover/ramp origin preserved\n",schedule_seconds,schedule_elapsed,warmup_seconds);
    int committed_step = step0, training_failed = 0;
    double best_val = 1e30, vcrit = 0; int nskip = 0, nskip_seen = 0; double nskl = 0;   /* nskl: skipped steps in the log interval (their losses stay out of the logged means) */
    double acc_rn = 0, acc_re = 0, acc_rb = 0;   /* restore: training voxels, error^2, input error^2 since the last log line */
    float parts[8][2 * TCMAX + 1];
    double acc_fib = 0, acc_fibv = 0, acc_fibn = 0;   /* --fib-normal-lambda: mean t^T N t over the windows with fibre voxels, their mean count */
    const int mix_every = opt_atoi("--mix-every", opt(argc, argv, "--mix-every", "0")); double *mixn = nullptr, *mixrv = nullptr, *mixrvn = nullptr, *mixh = nullptr;   /* mixh: per source phase / wind4 / normal bce sums + counts (4 x 2) */
    double acc_ssl = 0, acc_sslv = 0, acc_ssls = 0, acc_sslc = 0, acc_ssln = 0, acc_sslm = 0, acc_pr[4] = {0};   /* (acc_sslm: --ssl-views 2, the mapped share of the cells) */
    double acc_sslh[SSLH_MAX] = {0}, acc_sslhg[SSLH_MAX] = {0};   /* (+ --ssl-heads: per head loss, targeted share of its channels' cells) */   /* --ssl: cosine part, hinge, std, targeted cells, unlabelled windows (all GPUs) */
    double acc_far = 0, acc_farp = 0, acc_farok = 0, acc_farb[6] = {0}, acc_farsk = 0; double acc_nce = 0, acc_ncea = 0, acc_emb = 0, acc_embc = 0, acc_ds = 0, acc_vbce = 0, acc_vdice = 0, acc_side = 0, acc_ink = 0, acc_norm = 0, acc_cond = 0, acc_ck = 0, acc_cr = 0, acc_pap = 0, acc_cnt = 0, acc_cnr = 0, acc_cbin[18] = {0}, acc_w4 = 0, acc_w4w = 0, acc_w4a = 0, acc_pg = 0, acc_rv = 0, acc_topo = 0, acc_tope = 0, acc_topd = 0, acc_topn = 0;   /* (acc_pg: --pgrad-lambda loss; acc_cnt / acc_cnr: --count-lambda loss, Tp / Tg) verso channel, side channel; --cond (loss, known / right counts); --pap-head */
    double acc_siden = 0, acc_normn = 0, acc_w4n = 0;   /* windows that carry side / phase, normal, wind4 labels (their loss > 0): the logged means are over them, as ink / fib */
    double acc_fh[2] = {0}, acc_fhn = 0;   /* --fib-head: mask / direction bce sums, windows with known fibre labels */
    double acc_kl[8] = {0}, acc_kln[8] = {0};   /* head slabs: the KL (bce - the targets' entropy) of phase / side, rv, normal, wind4, ink, fibre, fibre direction; [7] the phase angle error */
    double *viks = nullptr; double acc_pu = 0, acc_pun = 0, acc_puc = 0; double acc_inkn = 0, vik[2] = {0}, acc_mil = 0, acc_miln = 0, acc_milr = 0, acc_isf = 0, acc_isfn = 0, acc_isfa = 0, acc_isfan = 0, acc_isff = 0, acc_isfw = 0, acc_isfb = 0, acc_isft = 0, acc_isftn = 0, acc_isfs = 0;   /* --ink-mil: raw mean BCE sum / windows with rays / rays */   /* --ink-head: training windows with known ink in the log interval; validation ink bce sum / windows */
    train_unread_flags(argc, argv);
    g_steps_total = steps;
    for (int step = step0 + 1; step <= steps && !g_stop; step++) {
        g_erf_step = step;
        if (step == step0 + 2 && g_tl_on) { tl_mark("first step"); tl_summary(); }   /* (the first batch's wait + the first step: the kernels' JIT) */
        if (step == step0 + 2 && ink_keep) {   /* (the ink's budget once the first step's buffers exist: see ink_keep above) */
            const size_t b = inkfly_gpu_budget_from_free(ink_keep);
            if (b) fprintf(stderr, "memory: the on-the-fly ink's GPU budget %.2f GB on GPU %d after the first step (its free memory less %.2f GB kept)\n", b / 1e9, g_ink_dev, ink_keep / 1e9);
            if (b && b < ink_planned)
                UFSM_DEFAULTED("inkfly budget = %.2f GB on GPU %d, below the planned %.2f GB: the trainer's first step left too little free (%.2f GB kept); chunks past it run on the CPU",
                               b / 1e9, g_ink_dev, ink_planned / 1e9, ink_keep / 1e9);
        }
        {   /* UFSM_CUPROF=A,B: cudaProfilerStart before step A, Stop after step B (nsys --capture-range=cudaProfilerApi: a steady-state window of a P 1024 run) */
            static int pa = -2, pb; if (pa == -2) { const char *e = getenv("UFSM_CUPROF"); pa = -1; if (e && sscanf(e, "%d,%d", &pa, &pb) != 2) pa = -1; }
            extern int cudaProfilerStart(void), cudaProfilerStop(void), cudaDeviceSynchronize(void);
            if (pa > 0 && step == pa) { cudaDeviceSynchronize(); cudaProfilerStart(); fprintf(stderr, "UFSM_CUPROF: capture from step %d\n", step); }
            if (pa > 0 && step == pb + 1) { cudaDeviceSynchronize(); cudaProfilerStop(); fprintf(stderr, "UFSM_CUPROF: capture stopped before step %d\n", step); }
        }
        if (trunk_lr != 1.f && trunk_lr_steps > 0 && step == (step0 + 1 > trunk_lr_steps + 1 ? step0 + 1 : trunk_lr_steps + 1)) {   /* --trunk-lr-steps: the trunk back to the full rates */
            for (int g = 0; g < ng; g++) unet_set_trunk_lr(G[g].u, 1.f);
            fprintf(stderr, "step %d: trunk learning rate x1 (--trunk-lr-steps %d)\n", step, trunk_lr_steps);
        }
        if (init_lr != 1.f && init_lr_steps > 0 && step > init_lr_steps) {   /* --init-lr-steps: F until N, then a linear ramp to 1 by 2N */
            const float f = step >= 2 * init_lr_steps ? 1.f : init_lr + (1.f - init_lr) * (float)(step - init_lr_steps) / (float)init_lr_steps;
            for (int g = 0; g < ng; g++) unet_set_init_lr(G[g].u, f);
            if (step == init_lr_steps + 1 || step == 2 * init_lr_steps) fprintf(stderr, "step %d: inherited parameters at lr x %.3g (--init-lr-steps %d)\n", step, f, init_lr_steps);
        }
        g_verso_on = g_verso && step >= g_verso_start;
        g_ptrunc_on = g_ptrunc_tau > 0 && step >= g_ptrunc_from;   /* (off again for the validation passes below) */
        g_inkneg_on = (g_inkneg_R > 0 || g_inkneg_thr > 0) && step >= g_inkneg_from;
        { uint64_t h = (uint64_t)step * 0x9E3779B97F4A7C15ull + (uint64_t)seed; h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 29;
          g_verso_flip = g_verso_on && g_verso_swap > 0 && (double)(h >> 11) * 0x1p-53 < g_verso_swap; }   /* same on every GPU */
        g_sheet_ramp=fminf(1.f,(float)(step-schedule_start)/500.f);
        nn_set_sr_step((unsigned)step + (step0 > 0 ? 0u : (unsigned)step_loaded * 0x9E3779B1u));   /* (--finetune: not the base run's SR seeds of steps 1, 2, ...) */
        double loss = 0, active = 0; int want_next[64] = {0}; int step_echo = 0;   /* (step_echo: a window of this step is an --echo-max echo) */   /* (per GPU: fetch its next batch after all launches) */
        /* forward + backward on every GPU; kernel launches are asynchronous so the GPUs overlap */
        if (split) {   /* one window on both GPUs: upload both slabs of a batch, then one job with the halo exchanges */
            if (!G[0].pending) {
                double tw = now(); batch *b = sampler_next(sp); wait += now() - tw;
                if (!b) { fprintf(stderr, "sampler stopped\n"); g_stop = 1; break; }
                split_upload(sctx, G, 0, b, G[0].cur, G[1].cur, B, P);
                for (int g = 0; g < 2; g++) { nn_init(G[g].dev); axr_set(&G[g], G[g].cur); }   /* (as the one-GPU path: this batch's scroll axis records; the
                                                                                               first step ran the scroll RoPE without them, 2026-11-13) */
                G[0].pending = b;
            }
            for (int g = 0; g < 2; g++) {
                gpu_state *d = &G[g];
                nn_init(d->dev);
                nn_stream_wait(0, d->ev_up[d->cur]);
                if (sparse_at && step >= sparse_at) sp24_switch(d->u, g, step, sparse_at, srste);
                unet_zero_grad(d->u);
                if (g_fstem) { uint64_t h = (uint64_t)step * 0xD1B54A32D192ED03ull + (uint64_t)seed * 31; h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 29;
                               d->fs_drop = (double)(h >> 11) * 0x1p-53 < g_fs_drop; }   /* (--fstem-drop: one draw for the window, both halves) */
            }
            split_arg sa = {G, B, P, 1, dice_w};
            if (G[0].pending && G[0].pending->use > 0) step_echo = 1;
            split_run(sctx, split_job, &sa);
            for (int g = 0; g < 2; g++) { nn_init(G[g].dev); nn_event_record(G[g].ev_done[G[g].cur], 0); nn_event_sync(G[g].ev_up[G[g].cur]); nn_event_sync(G[g].ev_lab[G[g].cur]); G[g].fs_drop = 0; }   /* (lab_early: the label warp read the host batch) */
            sampler_release(sp, G[0].pending);
            G[0].pending = nullptr;
            if (step < steps && !g_stop) {
                echo_gate eg = {{G[0].ev_done[G[0].cur], G[1].ev_done[G[1].cur]}, 2, 0};
                eg.t_open = 0; double tw = now(); batch *nb = sampler_next_gate(sp, echo_busy, &eg); { const double tn = now(), idl = eg.t_open > 0 ? tn - eg.t_open : 0; wait += idl; gate += tn - tw - idl; g_echo_idle += idl; }   /* (logs: wait = the GPU idle for data; gate = the probe while the GPU still ran) */
                if (!nb) { fprintf(stderr, "sampler stopped before final step\n"); training_failed = 1; break; }
                split_upload(sctx, G, 0, nb, G[0].cur ^ 1, G[1].cur ^ 1, B, P);
                for (int g = 0; g < 2; g++) { nn_init(G[g].dev); select_buf(&G[g], G[g].cur ^ 1); }
                G[0].pending = nb;
            }
        } else {
        /* the step on every GPU. One host thread per GPU (default with several; UFSM_MGPU_THREADS=0: one thread, every GPU's forward
           launched before any backward, UFSM_MGPU_PHASED=0 as well: forward + backward per GPU in turn). A P 896 latent step queues more
           kernels than the driver's launch queue holds: one launching thread blocked in GPU 0's launches while GPU 1 idled (u1: each GPU
           ~75 % busy, idle out of phase; phased 0.54 -> 0.62 samples/s). The batches are taken and released here, in GPU order (--det) */
        int norm[64] = {0};
        for (int g = 0; g < ng; g++) {
            gpu_state *d = &G[g];
            nn_init(d->dev);
            want_next[g] = 0;
            if (overfit > 1) {                              /* diagnostic: cycle through the first N batches (host copies, synchronous upload) */
                static batch *fixed[256]; static int nfixed = 0;
                int k = (step - step0 - 1) % overfit;
                if (k >= nfixed) {
                    double tw = now(); batch *b = sampler_next(sp); wait += now() - tw;
                    if (!b) { fprintf(stderr, "sampler stopped\n"); g_stop = 1; break; }
                    batch *cp = calloc(1, sizeof *cp); size_t p3b = (size_t)g_Pz * P * P;
                    if (g_xfmt) { cp->x16 = malloc((size_t)B * g_xs * p3b * 2); memcpy(cp->x16, b->x16, (size_t)B * g_xs * p3b * 2); }
                    else { cp->x = malloc((size_t)B * g_xs * p3b * 4); memcpy(cp->x, b->x, (size_t)B * g_xs * p3b * 4); }
                    if (g_gpu_in) { cp->rad = malloc(rad_bytes(B)); memcpy(cp->rad, b->rad, rad_bytes(B)); }
                    if (g_axr) { cp->axr = malloc(axr_bytes(B, P)); memcpy(cp->axr, b->axr, axr_bytes(B, P)); }
                    if (g_view) { const size_t nv_ = (size_t)B * g_view * g_view * g_view; cp->xv = malloc(nv_); memcpy(cp->xv, b->xv, nv_); }
                    cp->t = malloc((size_t)B * NCH * p3b); memcpy(cp->t, b->t, (size_t)B * NCH * p3b);
                    cp->m = malloc((size_t)B * p3b); memcpy(cp->m, b->m, (size_t)B * p3b);
                    cp->w = malloc((size_t)B * NCH); memcpy(cp->w, b->w, (size_t)B * NCH);
                    cp->src = malloc((size_t)B * sizeof *b->src); memcpy(cp->src, b->src, (size_t)B * sizeof *b->src);
                    cp->um = malloc((size_t)B * sizeof(float)); memcpy(cp->um, b->um, (size_t)B * sizeof(float));
                    sampler_release(sp, b); fixed[nfixed++] = cp;
                }
                upload(d, fixed[k], B, P);
                unet_zero_grad(d->u); restore_train_recipe(d, step, g), run_batch(d, B, P, dice_w, 1); unet_backward_x(d->u, g_half && !g_pkf ? d->glh : d->gl, g_g16);
                continue;
            }
            if (ufsm_env_on("UFSM_SYNC_UPLOAD")) {               /* diagnostic: plain synchronous upload, single buffer */
                double tw = now(); batch *b = sampler_next(sp); wait += now() - tw;
                if (!b) { fprintf(stderr, "sampler stopped\n"); g_stop = 1; break; }
                upload(d, b, B, P); sampler_release(sp, b);
                if (getenv("UFSM_DUMP_BATCH") && step == step0 + 5) {   /* diagnostic: what the GPU sees (mid slice of patch 0: CT | target | mask) */
                    size_t p3 = (size_t)g_Pz * P * P; const size_t zm = (size_t)(g_Pz / 2); float *hx = malloc(4 * p3 * 4); uint8_t *ht = malloc(g_tc * p3), *hm = malloc(p3);
                    if (!g_xfmt) nn_d2h(hx, d->x, 4 * p3 * 4);
                    else { uint16_t *h16 = malloc(4 * p3 * 2); nn_d2h(h16, d->x, 4 * p3 * 2);
                        for (size_t k = 0; k < 4 * p3; k++) { if (g_xfmt == 1) { _Float16 h; memcpy(&h, &h16[k], 2); hx[k] = (float)h; } else { uint32_t u = (uint32_t)h16[k] << 16; memcpy(&hx[k], &u, 4); } }
                        free(h16); }
                    nn_d2h(ht, d->t, g_tc * p3); nn_d2h(hm, d->m, p3);
                    FILE *f = fopen(getenv("UFSM_DUMP_BATCH"), "wb"); fprintf(f, "P5\n%d %d\n255\n", 3 * P, P);
                    for (int y = 0; y < P; y++) {
                        for (int x = 0; x < P; x++) { float v = hx[(zm * P + y) * P + x]; int g = (int)(128 + 40 * v); fputc(g < 0 ? 0 : g > 255 ? 255 : g, f); }
                        for (int x = 0; x < P; x++) fputc(ht[(zm * P + y) * P + x], f);
                        for (int x = 0; x < P; x++) fputc(hm[(zm * P + y) * P + x] ? 255 : 0, f);
                    }
                    fclose(f); free(hx); free(ht); free(hm); fprintf(stderr, "dumped batch to %s\n", getenv("UFSM_DUMP_BATCH"));
                }
                unet_zero_grad(d->u); restore_train_recipe(d, step, g), run_batch(d, B, P, dice_w, 1); unet_backward_x(d->u, g_half && !g_pkf ? d->glh : d->gl, g_g16);
                continue;
            }
            /* the batch for this step was uploaded during the previous step (first step: upload now) */
            if (!d->pending) {
                double tw = now();
                batch *b = sampler_next(sp);
                wait += now() - tw;
                if (!b) { fprintf(stderr, "sampler stopped\n"); g_stop = 1; break; }
                upload_async(d, b, d->cur, B, P);
                axr_set(d, d->cur);
                upload_tail(d, B, P);                          /* (upsplit: its tail too) */
                d->pending = b;
            }
            norm[g] = 1;
        }
        if (!g_stop) {
            if (!overfit) for (int g = 0; g < ng; g++) if (norm[g] && G[g].pending && G[g].pending->use > 0) step_echo = 1;
            static int thr = -1, phz = -1;
            if (thr < 0) { thr = !getenv("UFSM_MGPU_THREADS") || ufsm_env_on("UFSM_MGPU_THREADS"); phz = !getenv("UFSM_MGPU_PHASED") || ufsm_env_on("UFSM_MGPU_PHASED"); }
            gstep_arg ga[64];
            for (int g = 0; g < ng; g++) ga[g] = (gstep_arg){&G[g], g, step, B, P, dice_w, cfg.cout, srste, sparse_at, 0};
            if (ng > 1 && thr) {
                for (int g = 0; g < ng; g++) if (norm[g]) { gpool_post(g, G[g].dev, gstep_job, &ga[g]); }
                gpool_wait();
                for (int g = ng - 1; g >= 0; g--) if (norm[g]) { nn_tls_install(&ga[g].out); break; }   /* (the main thread goes on from the last GPU's op state, as one thread does: the uploads' replay draws, the optimizer) */
            }
            else if (ng > 1 && phz) { for (int g = 0; g < ng; g++) if (norm[g]) gstep_fwd_s(&ga[g]); for (int g = 0; g < ng; g++) if (norm[g] && !ga[g].rc) gstep_bwd_s(&ga[g]); }
            else for (int g = 0; g < ng; g++) if (norm[g]) { gstep_fwd_s(&ga[g]); if (!ga[g].rc) gstep_bwd_s(&ga[g]); }
            for (int g = 0; g < ng; g++) if (ga[g].rc) return 1;
            for (int g = 0; g < ng; g++) {
                if (!norm[g]) continue;
                gpu_state *d = &G[g]; nn_init(d->dev);
                if (overfit || g_bench_same) continue;           /* keep computing on the same device buffer (UFSM_BENCH_SAME: GPU step time without the loader) */
                sampler_release(sp, d->pending);
                /* prefetch the next batch into the other buffer while this step computes; several GPUs: after every GPU's step is
                   launched (waiting here for GPU 0's next batch held GPU 1's launch back whenever the sampler was behind) */
                d->pending = nullptr;
                want_next[g] = step < steps && !g_stop;
            }
        }
        }
        echo_gate eg = {{0}, 0, 0}; for (int g = 0; g < ng && g < 64; g++) if (want_next[g]) eg.ev[eg.n++] = G[g].ev_done[G[g].cur];   /* (before select_buf flips cur) */
        for (int g = 0; g < ng && !g_stop && !training_failed; g++) {
            if (!want_next[g]) continue;
            gpu_state *d = &G[g]; nn_init(d->dev);
            eg.t_open = 0; double tw = now(); batch *nb = sampler_next_gate(sp, echo_busy, &eg); { const double tn = now(), idl = eg.t_open > 0 ? tn - eg.t_open : 0; wait += idl; gate += tn - tw - idl; g_echo_idle += idl; }   /* (logs: wait = the GPU idle for data; gate = the probe while the GPU still ran) */
            if (!nb) { fprintf(stderr, "sampler stopped before final step\n"); training_failed = 1; break; }
            int nxt = d->cur ^ 1; upload_async(d, nb, nxt, B, P); d->pending = nb; select_buf(d, nxt);
        }
        if (g_stop || training_failed) break;
        if (gns_on && (ng > 1 && !split && accum == 1)) { gns_small = 0; for (int g = 0; g < ng; g++) { nn_init(G[g].dev); const double n = unet_grad_norm(G[g].u); gns_small += n * n / ng; } }   /* --gns: each replica's own */
        /* average gradients across GPUs: sum on GPU 0 (peer copies), scale, broadcast */
        if (ar2) {   /* the same bytes as the path below: each half summed as y + x on one card, then copied to the other */
            float *gg[2] = {unet_grad_ptr(G[0].u), unet_grad_ptr(G[1].u)}; const int dv[2] = {G[0].dev, G[1].dev};
            if (nn_grad_allreduce2(gg, dv, np)) { fprintf(stderr, "UFSM_GRAD_AR2: no staging buffers\n"); training_failed = 1; break; }
            if (!split) for (int g = 0; g < 2; g++) { nn_init(G[g].dev); nn_scale(unet_grad_ptr(G[g].u), 0.5f, np); }
        } else if (ng > 1) {   /* (split.c dp_grad_avg: chunked peer copy + axpy on GPU 0, scale, broadcast; tests/test_grad_ar checks it against the host mean) */
            float *gg[8]; int dv[8]; for (int g = 0; g < ng; g++) { gg[g] = unet_grad_ptr(G[g].u); dv[g] = G[g].dev; }
            dp_grad_avg(gg, dv, ng, np, gpeer, GPEER, !split);   /* split: no 1 / ng (the halves' gradients add up to the window's) */
        }
        for (int g = 0; g < nl; g++) { nn_init(G[g].dev); loss += fetch_loss(&G[g], B, P, dice_w, parts[g]); active += parts[g][2 * NCH]; }   /* split: both sides hold the window's loss */
        if (getenv("UFSM_GRAD_DUMP") && step == 1) {   /* tests: the first step's summed parameter gradient (fp32) and loss to a file, then exit (split vs one GPU A/B) */
            nn_init(G[0].dev); float *hg = malloc(np * 4); nn_sync(); unet_grad_d2h(G[0].u, hg); FILE *f = fopen(getenv("UFSM_GRAD_DUMP"), "wb");
            if (f) { fwrite(&loss, sizeof loss, 1, f); fwrite(hg, 4, np, f); fclose(f); } free(hg);
            fprintf(stderr, "UFSM_GRAD_DUMP: step 1 loss %.9g, %zu gradients to %s (gfilm block from %zu)\n", loss, np, getenv("UFSM_GRAD_DUMP"), cfg.gfilm ? unet_gfilm_off(G[0].u) : np); exit(0);
        }
        if (G[0].gc_on) { nn_init(G[0].dev); gc_report(&G[0], step); G[0].gc_on = 0; }
        if (g_uw) { double L[SH_N]; uw_mean(G, nl, L); uw_step(L); }   /* the s_h step: the GPUs' mean unscaled head losses */
        if (sheet_log) { fprintf(sheet_log,"%d",step); for (int k=0;k<5;k++) fprintf(sheet_log,",%.8g",G[0].sheet_parts[k]); fprintf(sheet_log,",%.8g,%.8g\n",G[0].sheet_loss,g_sheet_ramp); fflush(sheet_log); }
        int fwd_nan = 0;   /* non-finite loss parts: the forward itself produced non-finite logits (not a gradient-scale overflow) */
        if (g_sheet && !isfinite(G[0].sheet_loss)) fwd_nan=1;
        for (int g = 0; g < nl; g++) for (int c = 0; c < 2 * NCH; c++) if (!isfinite(parts[g][c])) fwd_nan = 1;
        for (int g = 0; g < nl; g++)   /* the heads' own losses (task unwrap / unwrap2 have no recto parts in parts[]) */
            if (!isfinite(G[g].side_loss) || !isfinite(G[g].norm_loss) || !isfinite(G[g].ink_loss) || !isfinite(G[g].w4_loss) || !isfinite(G[g].count_loss)) fwd_nan = 1;
        if (fwd_nan && !overfit && !split && !g_restore) diagnose_nan(&G[0], B, P, step, out);
        float lr;
        if (time_horizon) {
            double elapsed = fmin(schedule_elapsed + now() - t0, time_horizon);
            if (elapsed < warmup_seconds) lr = lr0 * (float)(elapsed / warmup_seconds);
            else if (!strcmp(sched, "wsd")) {
                double cd0 = time_horizon * (1.0 - cooldown);
                lr = elapsed < cd0 ? lr0 : lr0 * (lr_floor + (1.f - lr_floor) * (float)((time_horizon - elapsed) / (time_horizon - cd0)));
            } else lr = lr0 * (lr_floor + (1.f - lr_floor) * 0.5f * (1.f + cosf(3.14159265f * (float)((elapsed - warmup_seconds) / (time_horizon - warmup_seconds)))));
        }
        else {
            int ss = step - schedule_start, total = steps - schedule_start;
            if (ss <= warmup) lr = lr0 * (float)ss / warmup;
            else if (!strcmp(sched, "wsd")) { int cd0 = (int)(total * (1.f - cooldown)); lr = ss < cd0 ? lr0 : lr0 * (lr_floor + (1.f - lr_floor) * (float)(total - ss) / (float)(total - cd0 > 0 ? total - cd0 : 1)); }
            else lr = lr0 * (lr_floor + (1.f - lr_floor) * 0.5f * (1.f + cosf(3.14159265f * (float)(ss - warmup) / (float)(total - warmup))));
        }
        if (g_ds && g_ds_anneal) {   /* deep supervision weights: linearly to 0 over the run (the time horizon when there is one) */
            const double pr = time_horizon ? fmin(1.0, (schedule_elapsed + now() - t0) / time_horizon)
                                           : (double)(step - schedule_start) / (double)(steps - schedule_start > 0 ? steps - schedule_start : 1);
            g_ds_frac = (float)fmax(0.0, 1.0 - pr);
        }
        if (soft_end != sc.soft) sampler_set_soft(sp, sc.soft + (soft_end - sc.soft) * (step < steps ? (float)step / (float)steps : 1.f));
        if (ng > 1 && cfg.gn_ema) {   /* --gn-ema, data parallel: every window's statistics were pooled into each replica's own running set; the replicas
            now agree on their mean (finite sets only), so the saved set sees all windows and the constants match across cards (targeted/gnorm.md #3) */
            const size_t cn = unet_gn_ema_count(G[0].u); float *av = malloc(cn * 4 * 2), *th = av + cn; int *cnt = calloc(cn, sizeof *cnt); double *sum = calloc(cn, sizeof *sum);
            for (int q = 0; q < ng; q++) { nn_init(G[q].dev); unet_gn_ema_get(G[q].u, th); for (size_t i = 0; i < cn; i++) if (isfinite(th[i])) { sum[i] += th[i]; cnt[i]++; } }
            for (size_t i = 0; i < cn; i++) av[i] = cnt[i] ? (float)(sum[i] / cnt[i]) : NAN;
            for (int q = 0; q < ng; q++) { nn_init(G[q].dev); unet_gn_ema_put(G[q].u, av); }
            free(av); free(cnt); free(sum);
        }
        double gn = 0; int upd_now = 0;   /* (upd_now: this step's optimizer update number, 0 when no update) */
        for (int g = 0; g < ng; g++) {
            gpu_state *d = &G[g];
            nn_init(d->dev);
            if (prof) nn_prof_begin(7);
            nn_ptick("other: loss fetch, gradient average");
            if (g == 0) gn = unet_grad_norm(d->u);          /* identical on every GPU after averaging */
            if (plan && (!isfinite(gn) || fwd_nan)) {
                fprintf(stderr, "cover tile %llu has non-finite forward/gradients; aborting without advancing its cursor\n", (unsigned long long)coverage.cursor);
                training_failed = 1; break;
            }
            if (!isfinite(gn) || fwd_nan) {                   /* skip the step; a 16-bit gradient overflow also halves the gradient scale */
                if (g == 0) {
                    if (fwd_nan) fprintf(stderr, "step %d: non-finite forward, skipping (grad scale kept at %g)\n", step, nn_get_grad_scale());
                    else { float sc = nn_get_grad_scale(); nn_set_grad_scale(sc > 1.f ? sc * 0.5f : 1.f); fprintf(stderr, "step %d: non-finite gradient norm, skipping; grad scale -> %g\n", step, nn_get_grad_scale()); }
                    for (int q = 0; q < nl; q++) window_note(&G[q], S, "  window");
                    nskip++;
                }
                continue;
            }
            if (g == 0 && gns_on && (ng > 1 && !split && accum == 1)) { if (gns_skip_echo && step_echo) gns_echo_skipped++; else gns_add(&gns, B, gns_small, nl * B, gn * gn); }
            if (accum > 1) {   /* --accum: this window's gradient into the sum; the update only at multiples of K, on the mean */
                if (g == 0) { nacc_win++; gns_small += gn * gn; upd_echo |= step_echo; acc_gs += gn; n_gs++;
                    if (gg_on) { const int n = unet_grad_groups(d->u, ggs, ggname, GG_MAX); gg_n = n; for (int k = 0; k < n; k++) gg_small[k] += ggs[k]; } }
                const int first = nacc_win == 1;
                static const char *adump = (const char *)1; if (adump == (const char *)1) adump = getenv("UFSM_ACCUM_DUMP");   /* tests: each window's gradient and each update's */
#define ADUMP(kind, src) do { if (adump && g == 0) { char fn_[1024]; snprintf(fn_, sizeof fn_, "%s/%c%d.f32", adump, kind, step); float *h_ = malloc(np * 4); nn_d2h(h_, src, np * 4); \
                              FILE *f_ = fopen(fn_, "wb"); if (f_) { fwrite(h_, 4, np, f_); fclose(f_); } free(h_); } } while (0)
                ADUMP('w', unet_grad_ptr(d->u));
                if (first) nn_d2d_async(gacc[g], unet_grad_ptr(d->u), np * 4); else nn_axpy(gacc[g], 1.f, unet_grad_ptr(d->u), np);
                if ((step - acc_anchor) % accum) continue;
                const int nwin_upd = nacc_win;
                nn_d2d_async(unet_grad_ptr(d->u), gacc[g], np * 4); nn_scale(unet_grad_ptr(d->u), 1.f / nacc_win, np);
                if (g == ng - 1) nacc_win = 0;
                if (g == 0) gn = unet_grad_norm(d->u);   /* (the update's gradient norm: the mean's) */
                if (g == 0) { acc_gu += gn; n_gu++; }
                const int gskip = gns_skip_echo && upd_echo; if (g == 0) { if (gskip && gns_on) gns_echo_skipped++; upd_echo = 0; }
                if (g == 0 && gns_on) { if (!gskip) gns_add(&gns, nl * B, gns_small / nwin_upd, (double)nwin_upd * nl * B, gn * gn); gns_small = 0; }
                if (g == 0 && gg_on) { const int n = unet_grad_groups(d->u, ggs, ggname, GG_MAX);
                    for (int k = 0; k < n && k < gg_n && !gskip; k++) { gns_add(&ggn[k], nl * B, gg_small[k] / nwin_upd, (double)nwin_upd * nl * B, ggs[k]); } for (int k = 0; k < GG_MAX; k++) gg_small[k] = 0; }
                ADUMP('u', unet_grad_ptr(d->u));
#undef ADUMP
            }
            if (g_head_only) unet_grad_head_only(d->u, g_head_only - 1);   /* --train-head-only N: head + last N-1 decoder blocks (frozen rest: --wd 0) */
            {   /* UFSM_GRAD_LAYERS=N: every Nth update, GPU 0's per-layer gradient norms (the update's mean gradient, before the clip) and the
                   attention linears' weight norms: where a rising gn comes from (audit 2026-11-14) */
                static int gl_every = -1; if (gl_every < 0) gl_every = getenv("UFSM_GRAD_LAYERS") ? atoi(getenv("UFSM_GRAD_LAYERS")) : 0;   /* mgpu: env */
                const long upn = upd_base + (step - acc_anchor + accum - 1) / accum;
                if (g == 0 && gl_every > 0 && upn % gl_every == 0) { char tg[64]; snprintf(tg, sizeof tg, "step %d update %ld gn %.3f", step, upn, gn); unet_debug_grads(d->u, tg); }
            }
            if (clip > 0 && gn > clip) { unet_clip_grad(d->u, clip); if (g == 0) nclip_log++; }
            if (unet_get_sparse24_hard(d->u)) unet_sp24_grad_mask(d->u);   /* hard 2:4: the pruned weights' gradient 0 (Muon's momentum stays masked) */
            else unet_srste24(d->u, srste);                  /* no-op unless sparse */
            const float lrr = lr0 > 0.f ? lr / lr0 : 0.f;   /* (lr0 0: 0 / 0 was NaN -> NaN weights after step 1; CAL 11-01) */
            const int ostep = (int)(upd_base + upd_cnt + 1);   /* (the optimizer's own step count: Adam's bias
                                                                    correction; --accum auto: the updates before the last change + since) */
            if (g == 0) upd_now = ostep;
            if (g == 0 && ost_pending && use_muon) { unet_opt_stats_arm(d->u); ost_pending = 0; ost_armed = 1; }
            if (use_anvil) unet_anvil(d->u, anvil_lr * lrr, anvil_wd, ostep, steps / accum, lr, 0.9f, 0.999f, 1e-8f, wd);
            else if (use_muon) unet_muon(d->u, muon_lr * lrr, muon_beta, lr, 0.9f, 0.999f, 1e-8f, wd, ostep);   /* Muon lr follows the same schedule shape */
            else unet_adamw(d->u, lr, 0.9f, 0.999f, 1e-8f, wd, ostep);
            isf_resolve(d);
            if (d->isf_on && d->isf_got) isfhead_adamw(d->isf.h, g_isf_lr * lrr, g_isf_wd, ostep);   /* --ink-surf: the head at its own rate x the schedule */
            if (cfg.attn_blocks > 0) {   /* QK-clip on the step's logit maxima: replicas first agree on the max over all GPUs (identical clips) */
                if (ng > 1 && qk_tau > 0.f && g == 0) {
                    float mh[UNET_MAXTB * 64], th[UNET_MAXTB * 64];   /* (H = C / 48 <= 64) */
                     int n = unet_qk_get(d->u, mh);
                    for (int q = 1; q < ng && n; q++) { nn_init(G[q].dev); unet_qk_get(G[q].u, th); for (int i = 0; i < n; i++) mh[i] = fmaxf(mh[i], th[i]); }
                    for (int q = 1; q < ng && n; q++) { nn_init(G[q].dev); unet_qk_put(G[q].u, mh); }
                    nn_init(d->dev); if (n) unet_qk_put(d->u, mh);
                }
                unet_qk_clip(d->u, qk_tau);
            }
            unet_sp24_project(d->u);                         /* hard 2:4: the update's pruned part dropped (no-op unless after the ramp) */
            unet_ema(d->u, ema_update_decay(ema, ema_per_win, (long)accum * acc_cfg.wps, ostep));   /* (--ema-per window: ema^windows per update) */
            unet_wquant(d->u, (unsigned)step);              /* no-op unless --wq */
            if (prof) nn_prof_end();
            nn_ptick("optimizer");
        }
        if (rep_every > 0 && step % rep_every == 0 && !g_stop && !training_failed) replica_check(G, ng, np, step, rep_sync);
        if (upd_now) upd_cnt++;   /* (targeted/dpgrad #4: the optimizer step count follows the updates applied, not the step position; a skipped boundary no longer runs it ahead) */
        if (acc_auto && upd_now) {   /* --accum auto: the controller after each update; a change takes effect from the next step */
            const int na = accum_ctl_update(&actl, &acc_cfg, gns_bnoise(&gns));
            if (na != accum) {
                fprintf(stderr, "step %d: --accum auto: accum %d -> %d (%d -> %d windows per update; B_noise %.0f, K %g; update %d)\n", step, accum, na, accum * acc_cfg.wps, na * acc_cfg.wps, gns_bnoise(&gns), acc_cfg.k, upd_now);
                { const long wpu = (long)na * acc_cfg.wps; const float de = ema_update_decay(ema, ema_per_win, wpu, 1000);
                  fprintf(stderr, "step %d: ema: --ema %g per %s: decay %.6f per update (%ld windows per update), horizon %.0f updates = %.0f windows\n",
                          step, ema, ema_per_s, de, wpu, 1.0 / (1.0 - de), (double)wpu / (1.0 - de)); }
                upd_base = upd_now; upd_cnt = 0; acc_anchor = step; accum = na; gns_small = 0; for (int k = 0; k < GG_MAX; k++) gg_small[k] = 0; if (ng > 1) nn_init(G[0].dev);
            }
        }
        for (int g = 0; g < ng; g++) if (G[g].tail_due) { nn_init(G[g].dev); upload_tail(&G[g], B, P); }   /* (upsplit: after the loss / gradient-norm
                                                                                                           fetches' small copies, during the optimiser) */
        if (training_failed) break;
        if (ost_armed) { char ob[1024]; ost_armed = 0; nn_init(G[0].dev); if (unet_opt_stats_str(G[0].u, ob, sizeof ob)) fprintf(stderr, "  opt step %d:%s\n", step, ob); }
        if (opt_stats > 0 && step % opt_stats == 0) ost_pending = 1;   /* (the next update: with --accum, the next multiple of K) */
        committed_step = step;
        if (f16 && gs_grow > 0) {   /* --gscale-grow: x2 after gs_grow clean steps (a skipped step restarts the count) */
            static int gs_clean = 0, gs_nskip = 0;   /* mgpu: main */
            if (nskip != gs_nskip) { gs_nskip = nskip; gs_clean = 0; }
            else if (++gs_clean >= gs_grow && nn_get_grad_scale() * 2.f <= gs_max) { nn_set_grad_scale(nn_get_grad_scale() * 2.f); gs_clean = 0; fprintf(stderr, "step %d: grad scale -> %g (%d clean steps)\n", step, nn_get_grad_scale(), gs_grow); }
        }
        if (plan) { coverage.cursor = (uint64_t)(step - coverage.base_step); if (cover_checkpoint_extra(runtime_extra, &coverage, checkpoint_extra, sizeof checkpoint_extra)) return 2; }
        const char *e = nn_check();
        if (e) { fprintf(stderr, "cuda error at step %d: %s at %s (no checkpoint written)\n", step, e, nn_check_site()); for (int q = 0; q < nl; q++) window_note(&G[q], S, "  window"); return 1; }
        { static int fault = -2; if (fault == -2) fault = getenv("UFSM_TEST_CUDA_FAULT") ? atoi(getenv("UFSM_TEST_CUDA_FAULT")) : -1;   /* tests: a failed copy
                                                                                   (a null host source) after step N's check, as a validation pass's upload can fail */
          if (fault == step) nn_h2d(G[0].x, nullptr, 16); }
        if ((seconds && now() - t0 >= seconds) || (schedule_seconds && schedule_elapsed+now()-t0>=schedule_seconds) ||
            (limit_seconds && now() - t0 >= limit_seconds) || (stop_at && step >= stop_at)) g_stop = 1;
        if (g_sig && !g_stop && (accum <= 1 || (step - acc_anchor) % accum == 0)) {   /* --stop-at-update: the signal's stop at this update boundary */
            fprintf(stderr, "step %d: signal: stopping at the update boundary (--stop-at-update)\n", step); g_stop = 1; }
        else if (g_sig == 1 && !g_stop) { g_sig = 2; fprintf(stderr, "step %d: signal: finishing the update (%d more window steps; a second signal stops now)\n", step, accum - (step - acc_anchor) % accum); }
        if (ng > 1 && G[0].side < 0 && cfg.gn_ema && unet_gn_ema_average_due(unet_gn_ema_updates(G[0].u), unet_gn_ema_warm(G[0].u), step, val_every, ckpt_every, steps, g_stop)) {
            gn_ema_average(G, ng); nn_init(G[0].dev);
        }
        const int step_ok = nskip == nskip_seen; nskip_seen = nskip; nacc++; if (!step_ok) nskl += 1;   /* a skipped (non-finite) step: no loss / label means (try3 step 504: its nan entered rv / normal / ink) */
        if (step_ok) { acc_loss += loss / nl; acc_g += gn; acc_active += active / nl;   /* (loss, bce, dice, active: the mean over the step's nl windows, all GPUs) */
        for (int g = 0; g < nl; g++) { acc_bce += parts[g][0] / nl; acc_dice += parts[g][g_aff || g_unwrap || g_heads || g_fibdir > 0 ? NCH : g_half ? g_cout : cfg.cout] / nl; }
        if (g_verso_on) { acc_vbce += G[0].vout[0]; acc_vdice += G[0].vout[1]; }
        if (g_side && G[0].side_loss > 0) { acc_side += G[0].sout[0]; acc_siden += 1; }
        if (g_rv == 2) acc_rv += G[0].rvout[0]; }
        if (mix_every > 0) {   /* --mix-every N: the realised windows per source x level and (--rv 2) each source's rv bce, every N steps */
            if (!mixn) { mixn = calloc((size_t)S->n * MAXLEV, sizeof *mixn); mixrv = calloc((size_t)S->n, sizeof *mixrv); mixrvn = calloc((size_t)S->n, sizeof *mixrvn); mixh = calloc((size_t)S->n * 6, sizeof *mixh); }
            for (int g = 0; g < ng; g++) { const int bf = G[g].last & 1, si = G[g].srcb[bf], lv = G[g].lvlb[bf];
                if (si < 0 || si >= S->n || lv < 0 || lv >= MAXLEV) continue;
                mixn[(size_t)si * MAXLEV + lv]++; if (g_rv == 2) { mixrv[si] += G[g].rv_own; mixrvn[si]++; }
                if (g_unwrap2) {   /* the per-source head losses (as uw_mean reads them: a head with no known voxel in the window has loss 0, not counted) */
                    const double hv[3] = {g_rv == 1 || !(G[g].side_loss > 0) ? 0 : G[g].sout[0], G[g].w4_loss > 0 ? G[g].w4h[0] : 0, G[g].norm_loss > 0 ? G[g].norm_raw : 0};
                    for (int h = 0; h < 3; h++) if (hv[h] > 0 && isfinite(hv[h])) { mixh[(size_t)si * 6 + 2 * h] += hv[h]; mixh[(size_t)si * 6 + 2 * h + 1] += 1; } } }
            if (step % mix_every == 0) {
                double tot = 0; for (int k = 0; k < S->n * MAXLEV; k++) tot += mixn[k];
                char ln[8192]; int o = snprintf(ln, sizeof ln, "mix steps %d-%d (%.0f windows):", step - mix_every + 1, step, tot);
                double rung[3] = {0, 0, 0};
                for (int si = 0; si < S->n; si++) for (int lv = 0; lv < MAXLEV; lv++) { const double c = mixn[(size_t)si * MAXLEV + lv]; if (!c) continue;
                    const double um = S->src[si].um * ldexp(1.0, lv); rung[um < 6.8 ? 0 : um < 13.6 ? 1 : 2] += c;
                    o += snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, " %s@%.3g %.1f%%", S->src[si].name, um, 100 * c / tot); }
                fprintf(stderr, "%s; rungs <6.8 / 6.8-13.6 / >13.6 um: %.1f / %.1f / %.1f%%\n", ln, 100 * rung[0] / tot, 100 * rung[1] / tot, 100 * rung[2] / tot);
                {   /* the sampler's own counts since the last line: new windows (no replays) and dropped draws per source, against its weight */
                    static uint32_t (*prev)[SL_N]; if (!prev) prev = ck_host(calloc((size_t)S->n, sizeof *prev), (size_t)S->n * sizeof *prev, "draw counts");
                    uint32_t (*cur)[SL_N] = ck_host(calloc((size_t)S->n, sizeof *cur), (size_t)S->n * sizeof *cur, "draw counts"); double newt = 0, wt = 0;
                    for (int si = 0; si < S->n; si++) { for (int lv = 0; lv < MAXLEV; lv++) { uint32_t r[SL_N]; sampler_level_stats(sp, si, lv, r); for (int k = 0; k < SL_N; k++) cur[si][k] += r[k]; }
                        newt += cur[si][SL_PROD] - prev[si][SL_PROD]; wt += S->src[si].weight; }
                    o = snprintf(ln, sizeof ln, "draws steps %d-%d (%.0f new windows): new %% / weight %% (dropped hold/empty/probe/fg/other):", step - mix_every + 1, step, newt);
                    for (int si = 0; si < S->n; si++) { uint32_t dd[SL_N]; for (int k = 0; k < SL_N; k++) dd[k] = cur[si][k] - prev[si][k];
                        o += snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, " %s %.1f/%.1f (%u/%u/%u/%u/%u)", S->src[si].name, newt > 0 ? 100 * dd[SL_PROD] / newt : 0, wt > 0 ? 100 * S->src[si].weight / wt : 0,
                                      dd[SL_HOLD], dd[SL_EMPTY], dd[SL_PROBE], dd[SL_FG], dd[SL_OTHER]); }
                    fprintf(stderr, "%s\n", ln);
                    /* a source dropping far more draws than it delivers (a missing coarse CT level, a draw index that misses the labels):
                       its share can look normal while its workers spend 300x the reads (diskclean 2026-11-12); --reject-warn R (100; 0 off) */
                    for (int si = 0; si < S->n && g_reject_warn > 0; si++) { const uint32_t pr = cur[si][SL_PROD] - prev[si][SL_PROD];
                        const uint32_t dr = cur[si][SL_HOLD] - prev[si][SL_HOLD] + cur[si][SL_EMPTY] - prev[si][SL_EMPTY] + cur[si][SL_PROBE] - prev[si][SL_PROBE] + cur[si][SL_FG] - prev[si][SL_FG] + cur[si][SL_OTHER] - prev[si][SL_OTHER];
                        if (dr > g_reject_warn * (pr > 0 ? pr : 1)) fprintf(stderr, "WARNING draws: %s dropped %u draws for %u new windows (%.3g per window, > --reject-warn %g; hold/empty/probe/fg/other %u/%u/%u/%u/%u)\n",
                            S->src[si].name, dr, pr, (double)dr / (pr > 0 ? pr : 1), g_reject_warn, cur[si][SL_HOLD] - prev[si][SL_HOLD], cur[si][SL_EMPTY] - prev[si][SL_EMPTY],
                            cur[si][SL_PROBE] - prev[si][SL_PROBE], cur[si][SL_FG] - prev[si][SL_FG], cur[si][SL_OTHER] - prev[si][SL_OTHER]); }
                    memcpy(prev, cur, (size_t)S->n * sizeof *cur); free(cur);
                }
                if (g_lat_dp > 0) { uint64_t dn, dov, used = 0; sample_lat_direct_stats(&dn, &dov); for (int g = 0; g < ng; g++) used += G[g].latd_n;
                    fprintf(stderr, "lat-direct: %llu direct windows built, %llu trained from their cells (replays are voxel windows), %llu over the stream buffer (plain unaugmented)\n",
                            (unsigned long long)dn, (unsigned long long)used, (unsigned long long)dov); }
                if (g_rv == 2) { o = snprintf(ln, sizeof ln, "rv bce by source steps %d-%d:", step - mix_every + 1, step);
                    for (int si = 0; si < S->n; si++) if (mixrvn[si] > 0) o += snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, " %s %.4f (%.0f)", S->src[si].name, mixrv[si] / mixrvn[si], mixrvn[si]);
                    fprintf(stderr, "%s\n", ln); }
                if (g_unwrap2) {   /* phase / wind4 / normal bce per source (audit 2026-11-14: only rv was broken out, so a source at chance could not be
                                      pinned on its phase or its rv), then the sampler's outward share of the phase gradient per source (sample.c
                                      phase_outward_count: a label set numbered inward reverses phase, rv, normals and wind4 silently) */
                    o = snprintf(ln, sizeof ln, "head bce by source steps %d-%d (phase / wind4 / normal, windows):", step - mix_every + 1, step);
                    for (int si = 0; si < S->n; si++) { const double *q = mixh + (size_t)si * 6; if (q[1] + q[3] + q[5] <= 0) continue;
                        o += snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, " %s", S->src[si].name);
                        for (int h = 0; h < 3; h++) o += q[2 * h + 1] > 0 ? snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, "%s%.4f", h ? "/" : " ", q[2 * h] / q[2 * h + 1])
                                                                          : snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, "%s-", h ? "/" : " ");
                        o += snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, " (%.0f)", q[1] > q[3] ? q[1] : q[3]); }
                    fprintf(stderr, "%s\n", ln);
                    memset(mixh, 0, (size_t)S->n * 6 * sizeof *mixh);
                    static uint64_t (*oprev)[2]; if (!oprev) oprev = calloc((size_t)S->n, sizeof *oprev);   /* mgpu: main */
                    o = snprintf(ln, sizeof ln, "phase outward by source steps %d-%d (share of radially aligned gradient samples rising outward, samples):", step - mix_every + 1, step);
                    int any = 0;
                    for (int si = 0; si < S->n; si++) { uint64_t c2[2]; sampler_outward_stats(sp, si, c2); const uint64_t po = c2[0] - oprev[si][0], pi = c2[1] - oprev[si][1];
                        oprev[si][0] = c2[0]; oprev[si][1] = c2[1]; if (!(po + pi)) continue; any = 1;
                        const double sh = (double)po / (double)(po + pi);
                        o += snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, " %s %.3f (%llu)", S->src[si].name, sh, (unsigned long long)(po + pi));
                        if (po + pi >= 2000 && sh < g_outward_warn)
                            fprintf(stderr, "WARNING outward: %s: only %.3f of %llu aligned phase-gradient samples rise outward (< %.2f): its label set may be numbered inward "
                                            "(phase, rv, normals and wind4 reversed); check its codes / phase with phase-check, \"phase_sign\": -1 flips it\n",
                                    S->src[si].name, sh, (unsigned long long)(po + pi), g_outward_warn); }
                    if (any) fprintf(stderr, "%s\n", ln);
                }
                memset(mixn, 0, (size_t)S->n * MAXLEV * sizeof *mixn); memset(mixrv, 0, (size_t)S->n * sizeof *mixrv); memset(mixrvn, 0, (size_t)S->n * sizeof *mixrvn);
            }
        }
        if (step_ok) {
        if (g_unwrap) { acc_ink += G[0].iout[0]; if (G[0].norm_raw > 0) { acc_norm += G[0].norm_raw; acc_normn += 1; } }   /* (labels present: the unweighted loss, also under --norm-lambda 0) */
        if (g_mil && G[0].mil_n) { acc_mil += G[0].mil_raw; acc_miln += 1; acc_milr += G[0].mil_n; }
        if (g_inkpu && G[0].pu_act > 0) { acc_pu += G[0].pu_loss; acc_pun += 1; acc_puc += G[0].pu_clamp; }
        isf_resolve(&G[0]);
        if (G[0].isf_on) { acc_isfw += 1; acc_isff += G[0].isf_frac; acc_isfb += G[0].isf_bms; acc_isfs += G[0].isf_stp; if (G[0].isf_l >= 0 && G[0].isf_teach) { acc_isft += G[0].isf_l; acc_isftn += 1; }   /* (S3: the teacher windows' BCE apart from the human ones') */
            else { if (G[0].isf_l >= 0) { acc_isf += G[0].isf_l; acc_isfn += 1; } if (G[0].isf_auc >= 0) { acc_isfa += G[0].isf_auc; acc_isfan += 1; } } G[0].isf_l = G[0].isf_auc = -1; G[0].isf_frac = 0; }
        if (g_fibh && (G[0].fhout[0][2] > 0 || G[0].fhout[1][2] > 0)) { acc_fh[0] += G[0].fib_raw[0]; acc_fh[1] += G[0].fib_raw[1]; acc_fhn += 1; }
        if (g_fibdir > 0) acc_norm += G[0].norm_raw;
        if (g_fibn && G[0].fib_h[0] > 0) { acc_fib += G[0].fib_h[1] / G[0].fib_h[0]; acc_fibv += G[0].fib_h[0]; acc_fibn += 1; }
        if (g_ink2 && G[0].iout[2] > 0) acc_inkn += 1;
        if (g_unwrap2 && G[0].w4_loss > 0) { acc_w4 += G[0].w4h[0]; acc_w4w += G[0].w4h[5]; acc_w4a += G[0].w4h[1]; acc_w4n += 1; } acc_pg += G[0].pg_loss;
        if (g_topo_lambda > 0 && G[0].topo_h[1] > 0) { acc_topo += G[0].topo_h[0] / G[0].topo_h[1]; acc_tope += G[0].topo_h[2] / G[0].topo_h[1]; acc_topd += G[0].topo_h[3] / G[0].topo_h[1]; acc_topn += 1; }
        { const float kv[8] = {G[0].kl_side, G[0].kl_rv, G[0].kl_norm, G[0].kl_w4, G[0].kl_ink, G[0].kl_fib[0], G[0].kl_fib[1], G[0].ang_side};
          for (int k = 0; k < 8; k++) if (isfinite(kv[k])) { acc_kl[k] += kv[k]; acc_kln[k] += 1; } }
        if (g_ds) acc_ds += G[0].ds_loss;
        if (g_distill) { acc_emb += G[0].emb_loss; acc_embc += G[0].emb_cells; acc_nce += G[0].nce_loss; acc_ncea += G[0].nce_anch;
            acc_far += G[0].far_loss; acc_farp += G[0].far_acc[0]; acc_farok += G[0].far_acc[1]; for (int b = 0; b < 6; b++) acc_farb[b] = acc_farb[b] + G[0].far_acc[2 + b]; acc_farsk += G[0].far_acc[8]; }
        if (g_ssl) for (int g = 0; g < ng; g++) if (G[g].ssl_fresh) { acc_ssl += G[g].ssl_loss - G[g].sslvh[0]; acc_sslv += G[g].sslvh[0]; acc_ssls += G[g].sslvh[1]; acc_sslc += G[g].ssl_cells; acc_ssln += 1; acc_sslm += G[g].ssl2_cells; for (int k = 0; k < 4; k++) acc_pr[k] += G[g].proto_h[k];
            for (int h = 0; h < g_sslh.nh; h++) { acc_sslh[h] += G[g].sslh_loss[h]; acc_sslhg[h] += (double)G[g].sslh_n[h] / ((double)g_sslh.h[h].nch * (g_Pz / 4) * (P / 4) * (P / 4)); } }
        if (g_cond) { acc_cond += G[0].cond_loss / (g_cond_lambda ? g_cond_lambda : 1.f); acc_ck += (double)G[0].cacc_h[0]; acc_cr += (double)G[0].cacc_h[1]; }
        if (g_pap_head) acc_pap += G[0].pout3[0];
        if (g_restore) { acc_rn += G[0].rst_h[0]; acc_re += G[0].rst_h[3]; acc_rb += G[0].rst_h[4]; }
        if (g_dvn && G[0].dv_h[0] >= 1) { g_dv_log[0] += G[0].dv_h[1] / G[0].dv_h[0]; g_dv_log[1] += G[0].dv_h[3] / G[0].dv_h[0]; g_dv_log[2] += 1; }   /* --density-nll: the mean NLL and s */
        if (g_count_lambda > 0) { acc_cnt += G[0].cnt_h[0]; acc_cnr += G[0].cnt_h[2]; for (int b = 0; b < 18; b++) acc_cbin[b] += G[0].cnt_h[3 + b]; }
        }
        {   const int lg = step % log_every == 0;   /* the frozen-parameter check (health_params) on the step's updated weights */
            if (step == step0 + 10 || step == step0 + 100 || step == step0 + 300 || (lg && step > step0 + 300)) {
                nn_init(G[0].dev); health_params(G[0].u, step, step0, lg, lr, use_muon ? muon_lr * (lr0 > 0.f ? lr / lr0 : 0.f) : lr); } }
        if (step % log_every == 0 || step == steps || g_stop) {
            double dt = now() - tlog; const double nok = nacc - nskl > 0 ? nacc - nskl : 1;   /* (the means: over the steps not skipped) */
            double vl = -1, vb = 0, vd = 0, vh[TCMAX] = {0}; int vhn[TCMAX] = {0}; double vw4[6] = {0}, vw4n[3] = {0};   /* unwrap2: wind4 bce, worst-gauge bce, right turns, voxels, phase, normal; vw4n: windows with wind4 / phase / normal labels */
            static double *vsrc; if (!vsrc) vsrc = calloc((size_t)S->n * 8, sizeof *vsrc);   /* per source: phase, wind4, rv, ink bce sums + their window counts */   /* mgpu: main */
            int vwn = 0; double *vw4w = nullptr, *vphw = nullptr; int *vw4s = nullptr;   /* unwrap2: per window with winding labels its wind4 / phase bce and source (the bootstrap CI, audit eval#9) */
            char vstr[128] = ",,";
            double rv_n[RF_N] = {0}, rv_e[RF_N] = {0}, rv_b[RF_N] = {0}, rv_l = 0;   /* restore validation: per family voxels, error^2, input error^2 */
            if (g_rpairs) { free(g_rpv); g_rpv = calloc((size_t)S->n * RP_NST, sizeof *g_rpv); }
            if ((val_every > 0 && step % val_every == 0) || step == steps || g_stop) {   /* --val-every 0: only at the end */
                g_ptrunc_on = 0;   /* (validation: the plain phase loss) */
                g_inkneg_on = 0;   /* (validation: every labelled negative) */
                const int nv = split ? 2 : 1;   /* split: validation windows are split too */
                int val_gn_live; {
                    int dfl = 0; const long gn_n = unet_gn_ema_updates(G[0].u), gn_w = unet_gn_ema_warm(G[0].u);
                    val_gn_live = gn_live_choice_n(val_gn_arg, unet_cfg_of(G[0].u)->gn_ema, 0, gn_n, gn_w, &dfl);
                    if (dfl && !val_gn_said) { val_gn_said = 1; UFSM_DEFAULTED("train --val-gn-live = 1 (step %d: GroupNorm running statistics of %ld updates, --gn-ema-warm %ld "
                                                                               "not reached: the net trains on each window's own; --val-gn-live 0 forces the running ones)", step, gn_n, gn_w); }
                }
                {
                    nn_init(G[0].dev); const double rel = val_ema_arg ? -1 : unet_ema_rel(G[0].u); int dfl = 0;
                    val_live = !ema_choice(val_ema_arg, rel, &dfl);
                    if (rel >= 0) fprintf(stderr, "val: step %d: |ema - p| / |p| = %.4f: the %s weights\n", step, rel, val_live ? "live" : "EMA");
                    if (dfl && !val_ema_said) { val_ema_said = 1; UFSM_DEFAULTED("train --val-live = 1 (step %d: the EMA weights lag the live ones, |ema - p| / |p| = %.3f > %.2f; "
                                                                                 "--val-live 0 forces the EMA)", step, rel, EMA_REL_MAX); }
                }
                for (int g = 0; g < nv; g++) { nn_init(G[g].dev); unet_use_ema(G[g].u, !val_live); if (val_gn_live) unet_gn_ema_live(G[g].u, 1); }   /* (--val-live 1: the live weights) */
                {   /* validation on the buffer not holding the prefetched batch (its upload has completed: ev_up synced above) */
                    int keep = G[0].cur;
                    for (int g = 0; g < nv; g++) { if (G[g].lean) { nn_init(G[g].dev); nn_event_sync(G[g].ev_up[keep]); nn_event_sync(G[g].ev_lab[keep]); } select_buf(&G[g], keep ^ 1); }   /* lean: one buffer, the prefetch must have landed */
                    g_verso_flip = 0;   /* validation: the direction as is */
                    if (cfg.l0_norm == 2 && !val_live && l0_recal > 0 && unet_l0_updates(G[0].u) > 0) {   /* ema: the EMA weights' level-0 statistics from
                                                         l0_recal training windows (own deterministic sampler: the training sequence unchanged) */
                        sample_cfg rc = vc; rc.holdout = 0; rc.seed = seed + 999; rc.nworkers = 2;
                        sampler *rq = sampler_start(S, &rc);
                        if (!rq) { fprintf(stderr, "cannot construct the recalibration sampler\n"); return 1; }
                        for (int g = 0; g < nv; g++) { nn_init(G[g].dev); unet_l0_recal(G[g].u, 1); }
                        for (int i = 0; i < l0_recal; i++) {
                            batch *rb = sampler_next(rq);
                            if (!rb) break;
                            if (split) split_upload(sctx, G, 2, rb, 0, 0, B, P); else for (int g = 0; g < nv; g++) { nn_init(G[g].dev); upload(&G[g], rb, B, P); }
                            if (split) { split_arg sa = {G, B, P, 0, dice_w}; split_run(sctx, split_job, &sa); nn_init(G[0].dev); }
                            else run_batch(&G[0], B, P, dice_w, 0);
                            sampler_release(rq, rb);
                        }
                        sampler_stop(rq);
                        for (int g = 0; g < nv; g++) { nn_init(G[g].dev); unet_l0_recal(G[g].u, 0); }
                        nn_init(G[0].dev);
                    }
                    sampler *vq = nval > 0 && vmode == VAL_REGEN ? sampler_start(S, &vc) : nullptr;   /* --val-store regen: the same windows drawn again */
                    if (nval > 0 && vmode == VAL_REGEN && !vq) { fprintf(stderr, "cannot construct validation sampler\n"); return 1; }
                    /* --val-P: the validation copy of the network (its own N^3 inference build, the training net's current weights) on GPU 0's
                       batch buffers (larger than N^3 needs; the lean layouts' prefetched batch goes up again below, as for the plain pass) */
                    gpu_state Gv;
                    if (g_val_u) {
                        nn_init(G[0].dev);
                        nn_event_sync(G[0].ev_up[0]); nn_event_sync(G[0].ev_up[1]); nn_sync();   /* (no upload into the shared buffers in flight) */
                        Gv = G[0]; Gv.u = g_val_u; Gv.lean = 0; Gv.upsplit = 0; Gv.hsplit = 0; Gv.gl_inplace = 0; Gv.gl_inside = 0; Gv.side = -1; Gv.pending = nullptr; Gv.tail_due = nullptr;
                        unet_use_params(g_val_u, unet_fwd_params(G[0].u));
                        select_buf(&Gv, Gv.cur);   /* (the radial records of its forward) */
                        g_Pz = vP;
                    }
                    int got = 0;
                    for (int i = 0; i < nval; i++) {
                        float vp[2 * TCMAX + 1];
                        batch *vbt = vq ? sampler_next(vq) : vmode == VAL_DISK ? (val_read(&vdk, i, B, p3v) ? nullptr : &vdk.buf) : &val[i];
                        if (!vbt) { if (vmode == VAL_DISK) { fprintf(stderr, "cannot read the validation windows\n"); return 1; } break; }
                        double l;
                        if (g_val_u) {   /* --val-P: the validation copy on GPU 0 (plain cube windows and losses only) */
                            static int reported;
                            const size_t f0 = reported ? 0 : nn_mem_free();
                            upload(&Gv, vbt, B, vP); run_batch(&Gv, B, vP, dice_w, 0); l = fetch_loss(&Gv, B, vP, dice_w, vp);
                            if (!reported++) fprintf(stderr, "memory: the --val-P validation network's build took %.2f GB (%.2f reserved)\n",
                                                     f0 > nn_mem_free() ? (f0 - nn_mem_free()) / 1e9 : 0.0, g_val_reserve / 1e9);
                        } else {
                            if (split) split_upload(sctx, G, 2, vbt, 0, 0, B, P); else for (int g = 0; g < nv; g++) { nn_init(G[g].dev); upload(&G[g], vbt, B, P); }
                            if (split) { split_arg sa = {G, B, P, 0, dice_w}; split_run(sctx, split_job, &sa); nn_init(G[0].dev); }
                            else if (g_restore && g_rpairs) {   /* real pairs: per source sums */
                                run_batch(&G[0], B, P, dice_w, 0); rv_l = restore_fetch(&G[0], vp);
                                const int si_ = vbt->src ? vbt->src[0] : 0;
                                if (si_ >= 0 && si_ < S->n) for (int k = 0; k < RP_NST; k++) g_rpv[(size_t)si_ * RP_NST + k] += G[0].rst_h[k];
                            } else if (g_restore) {   /* every family on the same window, with fixed recipes */
                                double ls = 0;
                                for (int f = 0; f < RF_N; f++) {
                                    restore_recipe_draw(&G[0].rcp, f, rmix(0xA11CE5ull + vc.seed * 1315423911ull + (uint64_t)i * 64 + (uint64_t)f), g_Pz, P, P, &g_rr);
                                    run_batch(&G[0], B, P, dice_w, 0); ls += restore_fetch(&G[0], vp);
                                    rv_n[f] += G[0].rst_h[0]; rv_e[f] += G[0].rst_h[3]; rv_b[f] += G[0].rst_h[4];
                                }
                                rv_l = ls / RF_N;
                            } else run_batch(&G[0], B, P, dice_w, 0);
                            l = g_restore ? rv_l : fetch_loss(&G[0], B, P, dice_w, vp);
                        }
                        vl = (vl < 0 ? 0 : vl) + l; vb += vp[0];
                        {   /* (--val-P: the losses are in Gv) */
                        const gpu_state *q = g_val_u ? &Gv : &G[0];   /* (before 11-14 the --val-P pass read G[0]'s stale parts) */
                        if (g_unwrap2) {   /* averaged over the windows that hold the label (eval audit 11-14 #7: a window without winding labels counted as 0) */
                            if (q->w4_loss > 0) { vw4[0] += q->w4h[0]; vw4[1] += q->w4h[5]; vw4n[0] += 1; } vw4[2] += q->w4h[1] * q->w4h[2]; vw4[3] += q->w4h[2];
                            if (q->side_loss > 0) { vw4[4] += q->side_loss / (g_side_lambda ? g_side_lambda : 1.f); vw4n[1] += 1; }
                            if (q->norm_loss > 0) { vw4[5] += q->norm_raw; vw4n[2] += 1; } }
                        if (g_unwrap2 && q->w4h[2] > 0) {   /* (a window with winding labels: its values for the bootstrap interval) */
                            if (!vw4w) { vw4w = calloc((size_t)nval, sizeof *vw4w); vphw = calloc((size_t)nval, sizeof *vphw); vw4s = calloc((size_t)nval, sizeof *vw4s); }
                            if (vw4w && vphw && vw4s && vwn < nval) { vw4w[vwn] = q->w4h[0]; vphw[vwn] = q->side_loss / (g_side_lambda ? g_side_lambda : 1.f); vw4s[vwn] = vbt->src ? vbt->src[0] : -1; }
                            vwn++;
                        }
                        if (g_ink2 && q->iout[2] > 0) { vik[0] += q->iout[0]; vik[1] += 1;
                            const int si_k = vbt->src ? vbt->src[0] : -1;   /* per source (= per scroll) ink val: 1667's memorisation shows as its val bce rising while the train bce falls */
                            if (si_k >= 0 && si_k < S->n) { if (!viks) viks = calloc((size_t)S->n * 2, sizeof *viks); if (viks) { viks[2 * si_k] += q->iout[0]; viks[2 * si_k + 1] += 1; } } }
                        const int vsi = vbt->src ? vbt->src[0] : -1;   /* per source (the holdout boxes of each scroll) */
                        if (vsi >= 0 && vsi < S->n) { double *u = vsrc + (size_t)vsi * 8;
                            const double hv[4] = {g_unwrap2 && q->side_loss > 0 ? q->side_loss / (g_side_lambda ? g_side_lambda : 1.f) : -1, g_unwrap2 && q->w4_loss > 0 ? q->w4h[0] : -1,
                                                  g_rv == 2 && q->rv_loss > 0 ? q->rvout[0] : -1, g_ink2 && q->iout[2] > 0 ? q->iout[0] : -1};
                            for (int h = 0; h < 4; h++) if (hv[h] >= 0 && isfinite(hv[h])) { u[2 * h] += hv[h]; u[2 * h + 1] += 1; } }
                        }
                        vd += vp[g_aff || g_unwrap || g_heads || g_fibdir > 0 ? NCH : g_half ? g_cout : cfg.cout];
                        if (g_heads) for (int h = 0; h < g_heads; h++) if (G[0].hon[h]) { vh[h] += G[0].hl[h]; vhn[h]++; }
                        if (vq) sampler_release(vq, vbt);
                        got++;
                    }
                    if (g_val_u) { g_Pz = Pz_tr; unet_use_params(g_val_u, nullptr); }
                    if (vq) {
                        const int vfail = sampler_failed(vq);
                        sampler_stop(vq);
                        if (vfail) { fprintf(stderr, "validation sampler failed\n"); return 1; }
                        if (got < nval) { fprintf(stderr, "validation: %d of %d batches drawn\n", got, nval); nval = got; }
                    }
                    for (int g = 0; g < nv; g++) {
                        select_buf(&G[g], keep);
                        batch *pb = split ? G[0].pending : G[g].pending;
                        if (G[g].lean && pb && !split) { nn_init(G[g].dev); upload(&G[g], pb, B, P); }   /* one buffer: the prefetched batch was overwritten */
                        G[g].sheet=pb && pb->sheet?pb->sheet[0]:nullptr;
                    }
                    if (split && G[0].lean && G[0].pending) split_upload(sctx, G, 2, G[0].pending, 0, 0, B, P);   /* (split: both halves in one job) */
                }
                for (int g = 0; g < nv; g++) { nn_init(G[g].dev); unet_use_ema(G[g].u, 0); unet_gn_ema_live(G[g].u, 0); }
                nn_init(G[0].dev);
                if (nval) { vl /= nval; vb /= nval; vd /= nval; }
                if (g_unwrap2 && nval) fprintf(stderr, "val unwrap2: phase bce %.5f normal bce %.5f wind4 bce %.5f (worst gauge %.5f) turn acc %.4f over %.0f voxels, %d of %d windows with winding labels\n",
                                               vw4n[1] > 0 ? vw4[4] / vw4n[1] : 0.0, vw4n[2] > 0 ? vw4[5] / vw4n[2] : 0.0, vw4n[0] > 0 ? vw4[0] / vw4n[0] : 0.0, vw4n[0] > 0 ? vw4[1] / vw4n[0] : 0.0,
                                               vw4[3] > 0 ? vw4[2] / vw4[3] : 0.0, vw4[3], vwn, nval);
                if (nval) {   /* per source and per scroll (the name before its first '-'): the held-out boxes' losses, "-" where no window had the label */
                    char ln[8192]; int o = snprintf(ln, sizeof ln, "val by source (phase / wind4 / rv / ink bce, windows):");
                    for (int si = 0; si < S->n; si++) { const double *u = vsrc + (size_t)si * 8; if (u[1] + u[3] + u[5] + u[7] <= 0) continue;
                        o += snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, " %s", S->src[si].name); double nw = 0;
                        for (int h = 0; h < 4; h++) { o += u[2 * h + 1] > 0 ? snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, "%s%.4f", h ? "/" : " ", u[2 * h] / u[2 * h + 1])
                                                                            : snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, "%s-", h ? "/" : " "); if (u[2 * h + 1] > nw) nw = u[2 * h + 1]; }
                        o += snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, " (%.0f)", nw); }
                    fprintf(stderr, "%s\n", ln);
                    o = snprintf(ln, sizeof ln, "val by scroll (phase / wind4 / rv / ink bce):");
                    for (int si = 0; si < S->n; si++) {   /* (each scroll once: at its first source) */
                        char sc_[64]; snprintf(sc_, sizeof sc_, "%s", S->src[si].name); char *dash = strchr(sc_, '-'); if (dash) *dash = 0;
                        int first = 1; for (int sj = 0; sj < si && first; sj++) { char t[64]; snprintf(t, sizeof t, "%s", S->src[sj].name); char *d2 = strchr(t, '-'); if (d2) *d2 = 0; first = strcmp(t, sc_) != 0; }
                        if (!first) continue;
                        double a[8] = {0};
                        for (int sj = si; sj < S->n; sj++) { char t[64]; snprintf(t, sizeof t, "%s", S->src[sj].name); char *d2 = strchr(t, '-'); if (d2) *d2 = 0; if (strcmp(t, sc_)) continue;
                            for (int k = 0; k < 8; k++) a[k] += vsrc[(size_t)sj * 8 + k]; }
                        if (a[1] + a[3] + a[5] + a[7] <= 0) continue;
                        o += snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, " %s", sc_);
                        for (int h = 0; h < 4; h++) o += a[2 * h + 1] > 0 ? snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, "%s%.4f", h ? "/" : " ", a[2 * h] / a[2 * h + 1])
                                                                           : snprintf(ln + (o < (int)sizeof ln ? o : (int)sizeof ln - 1), o < (int)sizeof ln ? sizeof ln - (size_t)o : 0, "%s-", h ? "/" : " "); }
                    fprintf(stderr, "%s\n", ln);
                    memset(vsrc, 0, (size_t)S->n * 8 * sizeof *vsrc);
                }
                if (g_unwrap2 && nval) {   /* the window bootstrap (audit eval#9) */
                    const int nk = vwn < nval ? vwn : nval;
                    if (vw4w && vphw && vw4s && nk >= 2) {   /* a 95 % bootstrap interval over windows (fixed generator: the same draws every pass), then per source */
                        double bw[1000], bp[1000]; uint64_t h = 0x9E3779B97F4A7C15ull;
                        for (int r = 0; r < 1000; r++) { double sw = 0, sp_ = 0; for (int k = 0; k < nk; k++) { h ^= h << 13; h ^= h >> 7; h ^= h << 17; const int j = (int)(h % (uint64_t)nk); sw += vw4w[j]; sp_ += vphw[j]; } bw[r] = sw / nk; bp[r] = sp_ / nk; }
                        for (int a_ = 1; a_ < 1000; a_++) for (int b_ = a_; b_ > 0 && bw[b_ - 1] > bw[b_]; b_--) { const double t_ = bw[b_]; bw[b_] = bw[b_ - 1]; bw[b_ - 1] = t_; }
                        for (int a_ = 1; a_ < 1000; a_++) for (int b_ = a_; b_ > 0 && bp[b_ - 1] > bp[b_]; b_--) { const double t_ = bp[b_]; bp[b_] = bp[b_ - 1]; bp[b_ - 1] = t_; }
                        char ln_[4096]; int o_ = snprintf(ln_, sizeof ln_, "val ci: 95%% bootstrap over %d windows with winding labels: wind4 [%.5f, %.5f] phase [%.5f, %.5f]; per source (windows: wind4 / phase):", nk, bw[25], bw[974], bp[25], bp[974]);
                        for (int si_ = -1; si_ < S->n && o_ < (int)sizeof ln_ - 64; si_++) { double a0 = 0, a1 = 0; int c_ = 0; for (int k = 0; k < nk; k++) if (vw4s[k] == si_) { a0 += vw4w[k]; a1 += vphw[k]; c_++; }
                            if (c_) o_ += snprintf(ln_ + o_, sizeof ln_ - o_, " %s (%d: %.4f / %.4f)", si_ >= 0 ? S->src[si_].name : "?", c_, a0 / c_, a1 / c_); }
                        fprintf(stderr, "%s\n", ln_);
                    }
                
                }
                free(vw4w); free(vphw); free(vw4s);
                if (g_ink2 && nval) fprintf(stderr, "val ink: bce %.5f over %.0f of %d windows with known ink\n", vik[1] > 0 ? vik[0] / vik[1] : 0.0, vik[1], nval);
                if (g_ink2 && nval && viks) for (int k = 0; k < S->n; k++) if (viks[2 * k + 1] > 0) fprintf(stderr, "val ink %s: bce %.5f over %.0f windows\n", S->src[k].name, viks[2 * k] / viks[2 * k + 1], viks[2 * k + 1]);
                if (viks) memset(viks, 0, (size_t)S->n * 2 * sizeof *viks);
                vik[0] = vik[1] = 0;
                vcrit = vl;
                if (g_restore && g_rpairs && nval) restore_pair_report(S, out, step, &vcrit);
                else if (g_restore && nval) {   /* PSNR of output and input against the clean window per family; best.ckpt on the mean gain of the degraded families */
                    double gs = 0; int ng_ = 0; char rl[600]; size_t k = 0; rl[0] = 0;
                    char cp_[1400]; snprintf(cp_, sizeof cp_, "%s/restore_val.csv", out);
                    FILE *rf = fopen(cp_, "a");
                    if (rf) { fseek(rf, 0, SEEK_END); if (!ftell(rf)) { fprintf(rf, "step"); for (int f = 0; f < RF_N; f++) fprintf(rf, ",%s_psnr,%s_input_psnr,%s_gain", restore_family_names[f], restore_family_names[f], restore_family_names[f]); fprintf(rf, ",mean_gain\n"); } fprintf(rf, "%d", step); }
                    for (int f = 0; f < RF_N; f++) {
                        const double p = psnr_of(rv_e[f], rv_n[f]), pb = psnr_of(rv_b[f], rv_n[f]);
                        if (f != RF_IDENTITY && g_rr.mix[f] > 0) { gs += p - pb; ng_++; }
                        k += (size_t)snprintf(rl + k, sizeof rl - k, " %s %.3f dB (input %.3f, gain %+.3f)", restore_family_names[f], p, pb, p - pb);
                        if (rf) fprintf(rf, ",%.4f,%.4f,%.4f", p, pb, p - pb);
                    }
                    if (ng_) gs /= ng_;
                    vcrit = -gs;
                    if (rf) { fprintf(rf, ",%.4f\n", gs); fclose(rf); }
                    fprintf(stderr, "val restore step %d:%s; mean gain %+.4f dB\n", step, rl, gs);
                }
                snprintf(vstr, sizeof vstr, "%.5f,%.5f,%.5f", vl, vb, vd);
                if (g_heads) {   /* validation loss per head over the windows of its own sources */
                    fprintf(stderr, "val heads:");
                    for (int h = 0; h < g_heads; h++) fprintf(stderr, " %d %.5f (%d)", h, vhn[h] ? vh[h] / vhn[h] : 0.0, vhn[h]);
                    fprintf(stderr, "\n");
                }
                if (nval && vcrit < best_val) { best_val = vcrit; char bp[1400]; snprintf(bp, sizeof bp, "%s/best.ckpt", out); if ((g_uw ? (uw_extra(checkpoint_extra, sizeof checkpoint_extra, runtime_extra), 0) : 0) || ((gns_on ? gns_extra(checkpoint_extra, sizeof checkpoint_extra, &gns, acc_auto, accum, acc_anchor, upd_base) : (void)0), trainstate_extra(checkpoint_extra, sizeof checkpoint_extra, accum, acc_anchor, upd_base, nn_get_grad_scale()), 0) || unet_save(G[0].u, bp, step, checkpoint_extra)) { fprintf(stderr, "cannot save %s\n", bp); return 1; }
                                                  if (G[0].isf_on) { char ip[1500]; snprintf(ip, sizeof ip, "%s.isf", bp); if (isf_save(&G[0].isf, ip, step)) { fprintf(stderr, "cannot save %s\n", ip); return 1; } } if (ssl_proto_save(&G[0], bp)) return 1; }
            }
            char affs[2048] = "";
            if (g_verso) snprintf(affs, 64, " verso bce %.4f dice %.4f", acc_vbce / nok, acc_vdice / nok);
            if (g_side) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " %s bce %.4f (%.0f%% of windows)", g_rv == 1 ? "rv" : g_side == 2 ? "phase" : "side", acc_siden > 0 ? acc_side / acc_siden : 0.0, 100.0 * acc_siden / nok); }
            if (g_rv == 2) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " rv bce %.4f", acc_rv / nok); }
            if (g_uw) { size_t na = strlen(affs); na += (size_t)snprintf(affs + na, sizeof affs - na, " uw phase %.3g normal %.3g wind4 %.3g", g_hmul[SH_PHASE], g_hmul[SH_NORMAL], g_hmul[SH_WIND4]);
                        if (g_rv && na < sizeof affs) na += (size_t)snprintf(affs + na, sizeof affs - na, " rv %.3g", g_hmul[SH_RV]);
                        if (g_ink2 && na < sizeof affs) snprintf(affs + na, sizeof affs - na, " ink %.3g", g_hmul[SH_INK]); }
            if (g_unwrap2) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " normal bce %.4f (%.0f%% of windows) wind4 bce %.4f (worst gauge %.4f) acc %.3f (%.0f%% of windows)", acc_normn > 0 ? acc_norm / acc_normn : 0.0, 100.0 * acc_normn / nok,
                                                acc_w4n > 0 ? acc_w4 / acc_w4n : 0.0, acc_w4n > 0 ? acc_w4w / acc_w4n : 0.0, acc_w4n > 0 ? acc_w4a / acc_w4n : 0.0, 100.0 * acc_w4n / nok); if (g_pg_lambda > 0) { na = strlen(affs); snprintf(affs + na, sizeof affs - na, " pgrad %.4f", acc_pg / nok); } }
            if (g_topo_lambda > 0) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " topo %.4f (count errors %.4f, dT %+.4f turn, %.0f%% of windows)", acc_topn > 0 ? acc_topo / acc_topn : 0.0,
                                                                     acc_topn > 0 ? acc_tope / acc_topn : 0.0, acc_topn > 0 ? acc_topd / acc_topn : 0.0, 100.0 * acc_topn / nok); acc_topo = acc_tope = acc_topd = acc_topn = 0; }
            if (g_fibn) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " fibn %.4f (%.0f%% of windows, %.0f vox)", acc_fibn > 0 ? acc_fib / acc_fibn : 0.0, 100.0 * acc_fibn / nok, acc_fibn > 0 ? acc_fibv / acc_fibn : 0.0); }
            if (g_ink2) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " ink bce %.4f (%.0f%% of windows)", acc_inkn > 0 ? acc_ink / acc_inkn : 0.0, 100.0 * acc_inkn / nok); }
            if (g_inkpu) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " ink pu %.4f (%.0f%% of windows active, %.0f%% clamped)", acc_pun > 0 ? acc_pu / acc_pun : 0.0, 100.0 * acc_pun / nok, acc_pun > 0 ? 100.0 * acc_puc / acc_pun : 0.0); acc_pu = acc_pun = acc_puc = 0; }
            if (g_mil) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " ink mil %.4f (%.0f%% of windows, %.0f rays)", acc_miln > 0 ? acc_mil / acc_miln : 0.0, 100.0 * acc_miln / nok, acc_miln > 0 ? acc_milr / acc_miln : 0.0); acc_mil = acc_miln = acc_milr = 0; }
            if (g_isf) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " ink surf %.4f auc %.3f (%.0f%% of windows, patch %.0f%% unmasked, build %.0f ms)", acc_isfn > 0 ? acc_isf / acc_isfn : 0.0,
                                                          acc_isfan > 0 ? acc_isfa / acc_isfan : 0.0, acc_isfw > 0 ? 100.0 * acc_isfn / acc_isfw : 0.0, acc_isfw > 0 ? 100.0 * acc_isff / acc_isfw : 0.0,
                                                          acc_isfw > 0 ? acc_isfb / acc_isfw : 0.0);
                         if (g_isf_pvox > 0 && acc_isfw > 0) { size_t nb = strlen(affs); snprintf(affs + nb, sizeof affs - nb, " step %.1f", acc_isfs / acc_isfw); }
                         if (acc_isftn > 0) { size_t nb = strlen(affs); snprintf(affs + nb, sizeof affs - nb, " teach %.4f (%.0f%% of windows)", acc_isft / acc_isftn, acc_isfw > 0 ? 100.0 * acc_isftn / acc_isfw : 0.0); }
                         acc_isf = acc_isfn = acc_isfa = acc_isfan = acc_isff = acc_isfw = acc_isfb = acc_isft = acc_isftn = acc_isfs = 0; }
            if (g_fibh) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " fib bce %.4f dir %.4f (%.0f%% of windows)", acc_fhn > 0 ? acc_fh[0] / acc_fhn : 0.0, acc_fhn > 0 ? acc_fh[1] / acc_fhn : 0.0, 100.0 * acc_fhn / nok); }
            {   /* the KLs beside the bces (audit 2026-11-14: a soft-target bce carries its targets' entropy, ~0.39 for a cos / sin pair, ~0.47
                   for n n^T), over the same windows; the phase pair's mean angle error */
                static const char *const kn[7] = {"phase", "rv", "normal", "wind4", "ink", "fib", "dir"}; char kb[400]; size_t kk = 0;
                for (int k = 0; k < 7; k++) if (acc_kln[k] > 0 && kk < sizeof kb) kk += (size_t)snprintf(kb + kk, sizeof kb - kk, "%s%s %.4f", kk ? " " : "", k == 0 && g_rv == 1 ? "rv" : k == 0 && g_side != 2 ? "side" : kn[k], acc_kl[k] / acc_kln[k]);
                if (acc_kln[7] > 0 && kk < sizeof kb) kk += (size_t)snprintf(kb + kk, sizeof kb - kk, "; phase error %.1f deg", acc_kl[7] / acc_kln[7]);
                if (kk) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " (kl %s)", kb); }
                for (int k = 0; k < 8; k++) acc_kl[k] = acc_kln[k] = 0;
            }
            if (g_inkneg_R > 0 || g_inkneg_thr > 0) { unsigned long long ic[3]; nn_ink_neg_counts(ic); size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " inkneg guard %.4f gate %.4f", ic[0] ? (double)ic[1] / ic[0] : 0.0, ic[0] ? (double)ic[2] / ic[0] : 0.0); }
            if (g_ptrunc_tau > 0) { unsigned long long pc[2]; nn_phase_trunc_counts(pc); size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " trunc %.4f", pc[0] ? (double)pc[1] / pc[0] : 0.0); }
            else if (g_unwrap && !g_unwrap2) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " ink bce %.4f normal bce %.4f", acc_ink / nok, acc_norm / nok); }
            if (g_fibdir > 0) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " dir bce %.4f", acc_norm / nok); }
            if (g_ds) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " ds %.4f", acc_ds / nok); }
            if (g_ssl) { size_t na = strlen(affs); if (acc_ssln > 0) snprintf(affs + na, sizeof affs - na, " ssl %.4f var %.4f std %.3f (%.0f windows, %.1f%% cells)", acc_ssl / acc_ssln, acc_sslv / acc_ssln, acc_ssls / acc_ssln, acc_ssln, 100. * acc_sslc / acc_ssln / g_ssl_S);
                if (acc_ssln > 0 && g_ssl_proto) {   /* (proto: its CE, the teacher's batch-mean and per-cell assignment entropies over ln K, the cosine logged) */
                    const double lk = g_ssl_lnk, hm = acc_pr[1] / acc_ssln, hp = acc_pr[2] / acc_ssln; na = strlen(affs);
                    snprintf(affs + na, sizeof affs - na, " proto %.4f H %.3f/%.3f of ln K (%.0f pts)", acc_pr[0] / acc_ssln, hm / lk, hp / lk, acc_pr[3] / acc_ssln);
                    if (acc_pr[3] > 0 && (hm < 0.25 * lk || hp > 0.95 * lk))
                        fprintf(stderr, "ALERT: ssl collapse: prototype assignment entropy batch-mean %.3f / per-cell %.3f of ln K at step %d (%s)\n", hm / lk, hp / lk, step, hm < 0.25 * lk ? "few prototypes" : "uniform teacher"); }
                if (acc_ssln > 0 && g_ssl_views == 2) { na = strlen(affs); snprintf(affs + na, sizeof affs - na, " views: %.1f%% cells mapped", 100. * acc_sslm / acc_ssln); }
                if (acc_ssln > 0 && g_ssl_var > 0.f && acc_ssls / acc_ssln < 0.3 * g_ssl_gamma)   /* (the unit rows' per-dimension std far under the hinge's gamma: the embedding collapses) */
                    fprintf(stderr, "ALERT: ssl collapse: the student's per-dimension std %.4f < 0.3 x gamma %.3f at step %d\n", acc_ssls / acc_ssln, g_ssl_gamma, step); }   /* (nothing on lines without an unlabelled window: the labelled-only layout logs as before) */
            if (acc_ssln > 0) for (int h = 0; h < g_sslh.nh; h++) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " ssl-%s %.4f (%.1f%% gated)", g_sslh_name[h], acc_sslh[h] / acc_ssln, 100. * acc_sslhg[h] / acc_ssln); }
            if (g_distill) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " distill %.4f (%.1f%% cells)", acc_emb / nok, 100. * acc_embc / nok / ((double)g_distill_n / g_distill));
                if (g_far_w > 0.f) { na = strlen(affs); snprintf(affs + na, sizeof affs - na, " far %.4f (acc %.3f, 1/2/3 mm %.2f %.2f %.2f, %.0f pairs, mean |dk| %.1f turns)", acc_far / nok, acc_farp > 0 ? acc_farok / acc_farp : 0.,
                    acc_farb[1] > 0 ? acc_farb[0] / acc_farb[1] : 0., acc_farb[3] > 0 ? acc_farb[2] / acc_farb[3] : 0., acc_farb[5] > 0 ? acc_farb[4] / acc_farb[5] : 0., acc_farp / nok, acc_farp > 0 ? acc_farsk / acc_farp : 0.); }
                if (g_nce_w > 0.f) { na = strlen(affs); snprintf(affs + na, sizeof affs - na, " nce %.4f (%.0f anchors)", acc_nce / nok, acc_ncea / nok); }
                if (g_distill_pap > 0) { static size_t pc0, pk0; const size_t pc = atomic_load(&g_emb_pap_cleared), pk = atomic_load(&g_emb_pap_kept); na = strlen(affs);
                    if (pc + pk > pc0 + pk0) snprintf(affs + na, sizeof affs - na, " (papyrus gate kept %.1f%% of the targeted)", 100. * (double)(pk - pk0) / (double)(pc + pk - pc0 - pk0)); pc0 = pc; pk0 = pk; } }
            if (g_cond) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " cond bce %.4f acc %.3f", acc_cond / nok, acc_ck > 0 ? acc_cr / acc_ck : -1.0); }
            if (g_pap_head) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " papyrus bce %.4f", acc_pap / nok); }
            if (g_restore) { size_t na = strlen(affs); const double p = psnr_of(acc_re, acc_rn), pb = psnr_of(acc_rb, acc_rn);
                             snprintf(affs + na, sizeof affs - na, " psnr %.2f input %.2f gain %+.3f (%.0f Mvox/s)", p, pb, p - pb, (double)nacc * g_Pz * P * P / 1e6 / dt); acc_rn = acc_re = acc_rb = 0; }
            if (g_dvn) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " dvnll %.4f (s %.2f)", g_dv_log[2] > 0 ? g_dv_log[0] / g_dv_log[2] : 0., g_dv_log[2] > 0 ? g_dv_log[1] / g_dv_log[2] : 0.); g_dv_log[0] = g_dv_log[1] = g_dv_log[2] = 0; }
            if (g_count_lambda > 0) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " count %.4f (turns pred/true %.3f)", acc_cnt / nok, acc_cnr / nok);
                if (g_cnt_ns) { na = strlen(affs); snprintf(affs + na, sizeof affs - na, " bins"); for (int b = 0; b <= g_cnt_ns; b++) { na = strlen(affs); snprintf(affs + na, sizeof affs - na, " %.3f", acc_cbin[2 * b + 1] > 0 ? acc_cbin[2 * b] / acc_cbin[2 * b + 1] : 0.); } }
                memset(acc_cbin, 0, sizeof acc_cbin); }
            if (g_aff) { const float *a = G[0].aff_out; size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " aff %.4f (d1 bce %.3f dice %.3f | d8 bce %.3f dice %.3f)", G[0].aff_loss,
                                    (a[0] + a[6] + a[12]) / 3, (a[1] + a[7] + a[13]) / 3, (a[18] + a[24] + a[30]) / 3, (a[19] + a[25] + a[31]) / 3); }
            if (cfg.attn_blocks > 0) {   /* the largest attention logit since the last line (QK-clip's quantity; held at --qk-clip when set) */
                if (ng > 1) nn_init(G[0].dev);
                const float q = unet_qk_lmax(G[0].u); if (q >= 0.f) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " qk %.1f", q); }
            }
            if (sp) {   /* --echo-max: the share of the batches since the last line that were echoes (fresh counts only in echo mode) */
                static uint64_t f0, e0; uint64_t f1, e1; sampler_echo_stats(sp, &f1, &e1);
                if (f1 + e1 > f0 + e0) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " echo %.0f%% (GPU idle for data %.0f%%; fresh %.2f samp/s)", 100.0 * (double)(e1 - e0) / (double)(f1 + e1 - f0 - e0), 100.0 * g_echo_idle / dt, (double)(f1 - f0) / dt); }   /* (fresh: new windows only; samp/s counts every window trained) */
                g_echo_idle = 0;   /* (the trainer's "wait" also counts the probe's time while the GPUs still run the step: idle is what they lost) */
                f0 = f1; e0 = e1;
            }
            if (g_win_weight) {   /* --win-weight on GPU 0: per head with labelled windows since the last line, the mean weight, the windows below 0.1 ref / all, ref */
                if (ng > 1) nn_init(G[0].dev);
                float wv[5 * WW_NDEV]; nn_win_weight_take(wv, WW_NDEV);
                size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " winw");
                for (int k = 0; k < WW_N; k++) {
                    double *mq = g_mil_ww[G[0].dev & 7];
                    const float n = k < WW_NDEV ? wv[5 * k] : (float)mq[2], mw = k < WW_NDEV ? wv[5 * k + 1] : (float)(mq[2] > 0 ? mq[3] / mq[2] : 0), lo = k < WW_NDEV ? wv[5 * k + 2] : (float)mq[4],
                                ref = k < WW_NDEV ? wv[5 * k + 4] : (float)exp2(mq[0]);
                    if (k == WW_MIL) mq[2] = mq[3] = mq[4] = mq[5] = 0;
                    if (n < 1.f) continue;
                    na = strlen(affs); snprintf(affs + na, sizeof affs - na, " %s %.2f (%.0f/%.0f low, ref %.3g)", ww_name[k], mw, lo, n, ref);
                }
            }
            if (accum > 1) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " (update %ld: %d windows each)", upd_base + (step - acc_anchor) / accum, accum); }   /* --accum: steps are windows */
            if (nclip_log) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " clip %ld x (gn > %g)", nclip_log, clip); }   /* (audit 11-14 train #11: --clip hits, visible) */
            nclip_log = 0;
            if (n_gs) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " gn_step %.2f", acc_gs / n_gs); }   /* (gn above: per-step norms and the updates' ten-window ones mixed) */
            if (n_gu) { size_t na = strlen(affs); snprintf(affs + na, sizeof affs - na, " gn_upd %.2f", acc_gu / n_gu); }
            acc_gs = acc_gu = 0; n_gs = n_gu = 0;
            char gcsv[96] = ",,";   /* --gns: B_noise in windows, EMA |G|^2 and S (empty before the first pair) */
            if (gns_on && gns.n) {
                const double bn = gns_bnoise(&gns); size_t na = strlen(affs);
                if (isfinite(bn)) snprintf(affs + na, sizeof affs - na, " gns %.0f W (EMA; |G|^2 %.3g, S %.3g)", bn, gns_g2(&gns), gns_s(&gns));
                else snprintf(affs + na, sizeof affs - na, " gns - (EMA; |G|^2 %.3g <= 0, S %.3g)", gns_g2(&gns), gns_s(&gns));
                if (gns_echo_skipped) { na = strlen(affs); snprintf(affs + na, sizeof affs - na, " (gns: %ld echoed updates skipped)", gns_echo_skipped); }
                char bs[32] = ""; if (isfinite(bn)) snprintf(bs, sizeof bs, "%.6g", bn);
                snprintf(gcsv, sizeof gcsv, "%s,%.6g,%.6g", bs, gns_g2(&gns), gns_s(&gns));
            }
            if (gg_on && gns_on && gg_n > 0 && ggn[0].n) {   /* per layer group B_noise (windows): the groups Muon normalises one by one, not the head-dominated whole */
                char gb[640] = ""; size_t gl = 0; double bs[GG_MAX]; int nb = 0;
                for (int k = 0; k < gg_n && gl + 24 < sizeof gb; k++) { const double b = gns_bnoise(&ggn[k]); gl += (size_t)snprintf(gb + gl, sizeof gb - gl, " %s %s%.0f", ggname[k], isfinite(b) ? "" : "<", isfinite(b) ? b : 0.0);
                    if (isfinite(b) && strcmp(ggname[k], "head") && strcmp(ggname[k], "rest")) bs[nb++] = b; }
                for (int i = 1; i < nb; i++) for (int j = i; j > 0 && bs[j] < bs[j - 1]; j--) { const double t = bs[j]; bs[j] = bs[j - 1]; bs[j - 1] = t; }
                fprintf(stderr, "  gns groups (B_noise in windows; '<0' = |G|^2 not resolved yet): median over the conv / attention groups %.0f, max %.0f |%s\n", nb ? bs[nb / 2] : -1.0, nb ? bs[nb - 1] : -1.0, gb);
            }
            if (B > 1) for (char *w = strstr(affs, " of windows"); w; w = strstr(w, " of windows")) memcpy(w, " of batches", 11);   /* (B > 1: the label shares count GPU 0's batches with a label, not windows) */
            char gs[48] = ""; if (sc.echo_max > 0) snprintf(gs, sizeof gs, ", gate %.0f%%", 100 * gate / dt);   /* --echo-max: the echo probe's time while the GPUs still ran (not starvation) */
            /* samp/s and Mvox/s: every window trained (echoes, skipped steps), input voxels including the halo: work rates (the fresh rate: the echo affix) */
            { static int mw;   /* mgpu: debug (warn-once; a racy double print is harmless) */
              const size_t pk = g_mil_reserve && ink_mil_peak_bytes ? ink_mil_peak_bytes() : 0;
              if (pk > g_mil_reserve && !mw++) fprintf(stderr, "ink mil: WARNING its buffers reached %.2f GB, the memory plan kept %.2f GB\n", pk / 1e9, g_mil_reserve / 1e9); }
            fprintf(stderr, "step %6d lr %.2e loss %.4f bce %.4f dice %.4f%s gn %.2f %.2f samp/s %.1f Mvox/s (wait %.0f%%%s)%s%s\n", step, lr, acc_loss / nok, acc_bce / nok, acc_dice / nok, affs, acc_g / nok,
                    (double)nacc * B * nl / dt, (double)nacc * B * nl * g_Pz * P * P / 1e6 / dt, 100 * wait / dt, gs, vl >= 0 ? " val " : "", vl >= 0 ? vstr : "");
            health_terms(step, affs);   /* (dead loss terms: the per-term part; the top-level bce / dice are their aggregate) */
            {   /* the GPU CT decoder since the last log line (lead 11-25: R11P's busy cool-off was counted only at exit): requests, the GPU share, the
                   CPU ones by reason (near-empty by design, cool-off after a round trip over the busy limit, other), busy round trips (run total too) */
                static gpudec_counts d0; gpudec_counts d1; gpudec_counts_get(&d1);
                const uint64_t n = d1.calls - d0.calls;
                if (n) { const double f = 100.0 / (double)n; const uint64_t sm = d1.small - d0.small, co = d1.cool - d0.cool, gp = d1.gpu - d0.gpu;
                    fprintf(stderr, "  gpudec: %llu requests, %.1f%% on the GPU; CPU: %.1f%% near-empty, %.1f%% cool-off, %.1f%% other; %llu busy round trips (> %.0f ms; %llu in the run)\n",
                            (unsigned long long)n, gp * f, sm * f, co * f, fmax(0.0, (double)n - (double)gp - (double)sm - (double)co) * f, (unsigned long long)(d1.busy_trips - d0.busy_trips), d1.max_s * 1e3,
                            (unsigned long long)d1.busy_trips); }
                d0 = d1;
            }
            {   /* the on-the-fly phase since the last log line: reads, tiles (on the GPU), the pair rule's seconds per read (summed over threads) */
                static phase_onfly_stats o0; phase_onfly_stats o1; phase_onfly_get_stats(&o1);
                if (o1.reads > o0.reads) fprintf(stderr, "  onfly phase: %llu reads, %llu tiles (%llu GPU-decoded), %.0f ms per read in the pair rule, %.0f ms in CPU codes reads\n",
                                                 (unsigned long long)(o1.reads - o0.reads), (unsigned long long)(o1.tiles - o0.tiles), (unsigned long long)(o1.gpu_tiles - o0.gpu_tiles),
                                                 1e3 * (o1.s_pair - o0.s_pair) / (double)(o1.reads - o0.reads), 1e3 * (o1.s_read - o0.s_read) / (double)(o1.reads - o0.reads));
                o0 = o1; }
            {   /* device memory growth after step 2: all buffers should be allocated by then (2026-11-13: a per-step thread-local leak in split_run's
                   threads took 0.3 GB / step / GPU at P 1024 until the ink MIL backward's cudaMalloc failed, ~20 steps in). Each GPU's free memory
                   at a log line against the reference: a drop of more than 64 MB is reported (any allocator, cudaMalloc included) */
                static size_t lowfree[16]; static int nwarn;
                if (step >= 2 && nwarn < 20) for (int g = 0; g < ng && g < 16; g++) {
                    nn_init(G[g].dev); const size_t f = nn_mem_free();
                    if (!lowfree[g]) lowfree[g] = f;   /* (the reference moves only on a report: a slow leak adds up to one) */
                    else if (f + ((size_t)64 << 20) < lowfree[g]) { fprintf(stderr, "  warning: GPU %d device memory free fell %.0f MB since an earlier log line (now %.0f MB free): an allocation after the first steps\n", G[g].dev, (lowfree[g] - f) / 1e6, f / 1e6); nwarn++; lowfree[g] = f; }
                }
                if (ng > 1) nn_init(G[0].dev);
            }
            {   /* the derived-array caches (dcache.h: the onfly phase of meshes and, since 2026-11-13, of stored codes; the onfly ink) since the last line */
                static dcache_stats d0; dcache_stats d1; dcache_get_stats(&d1);
                const unsigned long long cm = d1.cells_mem - d0.cells_mem, cd = d1.cells_disk - d0.cells_disk, cc = d1.cells_computed - d0.cells_computed, cs = d1.cells_dense - d0.cells_dense;
                const unsigned long long ce = d1.cells_evicted - d0.cells_evicted, cr = d1.cells_recomputed - d0.cells_recomputed;
                if (cm + cd + cc + cs) fprintf(stderr, "  derived cache: %llu cells from memory, %llu from disk, %llu from the dense store, %llu computed (%.1f s)%s", cm, cd, cs, cc, d1.s_compute - d0.s_compute, ce + cr || d1.cells_evicted ? "" : "\n");
                if ((cm + cd + cc + cs) && (ce + cr || d1.cells_evicted)) fprintf(stderr, ", %llu of them recomputes of evicted cells; %llu cells (%.1f GB) evicted since the last line\n", cr, ce, (d1.bytes_evicted - d0.bytes_evicted) / 1e9);
                d0 = d1; }
            { static int memlog = -1; if (memlog < 0) memlog = ufsm_env_on("UFSM_SYNC_CHECK");   /* device memory free per GPU at each log line (a leak) */
              if (memlog) { fprintf(stderr, "  device memory free:"); for (int g = 0; g < ng; g++) { nn_init(G[g].dev); fprintf(stderr, " GPU %d %.1f MB", G[g].dev, nn_mem_free() / 1e6); } fprintf(stderr, "\n"); nn_init(G[0].dev); } }
            { static int hm = -1, hmn = 0; if (hm < 0) hm = ufsm_env_on("UFSM_HOSTMEM");   /* host memory by owner at each log line (sampler_hostmem) */
              if (hm) { sampler_hostmem(sp, stderr, nn_host_bytes()); if (hmn++ == 1) nn_host_report(stderr); } }
            if (log) { fprintf(log, "%d,%.3e,%.5f,%.5f,%.5f,%.0f,%.4f,%s,%.3f,%.3f,%s,%.3f\n", step, lr, acc_loss / nok, acc_bce / nok, acc_dice / nok, acc_active / nok, acc_g / nok, vstr, (double)nacc * B * nl / dt, wait, gcsv, gate); fflush(log); }
            if (prof) { fprintf(stderr, "per-op GPU ms over the last %d steps (all GPUs):\n", log_every); unet_prof_report(); }
            nn_ptick_report(log_every);
            acc_fh[0] = acc_fh[1] = acc_fhn = 0; acc_inkn = 0; acc_fib = acc_fibv = acc_fibn = 0; acc_emb = acc_embc = acc_nce = acc_ncea = 0; acc_far = acc_farp = acc_farok = acc_farsk = 0; memset(acc_farb, 0, sizeof acc_farb); acc_ssl = acc_sslv = acc_ssls = acc_sslc = acc_ssln = acc_sslm = 0; for (int k = 0; k < 4; k++) acc_pr[k] = 0; for (int h = 0; h < SSLH_MAX; h++) acc_sslh[h] = acc_sslhg[h] = 0; acc_ds = 0; acc_loss = acc_bce = acc_dice = acc_g = acc_vbce = acc_vdice = acc_side = acc_ink = acc_norm = acc_cond = acc_ck = acc_cr = acc_pap = acc_cnt = acc_cnr = acc_w4 = acc_w4w = acc_w4a = acc_pg = acc_rv = 0; acc_siden = acc_normn = acc_w4n = 0; nacc = 0; nskl = 0; tlog = now(); wait = 0; gate = 0; acc_active = 0;
        }
        if ((ckpt_every > 0 && step % ckpt_every == 0) || step == steps || g_stop) {   /* --ckpt-every 0: only at the end / a stop (was a division by 0: SIGFPE after step 1, 11-28) */
            nn_init(G[0].dev);
            char cp[1400]; snprintf(cp, sizeof cp, "%s/last.ckpt", out);
            if (g_uw) uw_extra(checkpoint_extra, sizeof checkpoint_extra, runtime_extra);
            if (gns_on) gns_extra(checkpoint_extra, sizeof checkpoint_extra, &gns, acc_auto, accum, acc_anchor, upd_base);
            trainstate_extra(checkpoint_extra, sizeof checkpoint_extra, accum, acc_anchor, upd_base, nn_get_grad_scale());
            if (unet_save(G[0].u, cp, step, checkpoint_extra)) { fprintf(stderr, "cannot save %s\n", cp); return 1; }
            if (G[0].isf_on) { char ip[1500]; snprintf(ip, sizeof ip, "%s.isf", cp); if (isf_save(&G[0].isf, ip, step)) { fprintf(stderr, "cannot save %s\n", ip); return 1; } } if (ssl_proto_save(&G[0], cp)) return 1;   /* (ck_after_save clones it with the checkpoint) */
            ck_after_save(&ckc, out, step);
        }
        if (step == step0 + 1 || step == steps || g_stop) {
            char mp[1400], em[4096]; snprintf(mp, sizeof mp, "%s/precision.txt", out); WRITE_MANIFEST(mp);
            if (step == step0 + 1) { nn_exec_manifest(em, sizeof em); fprintf(stderr, "%s\n", em); }
        }
    }
    /* Signals can arrive between log/checkpoint boundaries; save only completed optimizer updates. */
    nn_init(G[0].dev);
    { char cp[1400]; snprintf(cp, sizeof cp, "%s/last.ckpt", out); if (g_uw) uw_extra(checkpoint_extra, sizeof checkpoint_extra, runtime_extra);
      if (gns_on) gns_extra(checkpoint_extra, sizeof checkpoint_extra, &gns, acc_auto, accum, acc_anchor, upd_base); trainstate_extra(checkpoint_extra, sizeof checkpoint_extra, accum, acc_anchor, upd_base, nn_get_grad_scale()); if (unet_save(G[0].u, cp, committed_step, checkpoint_extra)) return 1;
      if (G[0].isf_on) { char ip[1500]; snprintf(ip, sizeof ip, "%s.isf", cp); if (isf_save(&G[0].isf, ip, committed_step)) return 1; } if (ssl_proto_save(&G[0], cp)) return 1;
      if (ckpt_every <= 0 || committed_step % ckpt_every) ck_after_save(&ckc, out, committed_step); }
    if (plan) fprintf(stderr, "cover progress %llu/%llu committed tiles\n", (unsigned long long)coverage.cursor, (unsigned long long)coverage.count);
    uint64_t prod, rej; sampler_stats(sp, &prod, &rej);
    uint64_t why[4]; sampler_reject_reasons(sp, why);
    fprintf(stderr, "done in %.0fs; sampler produced %llu, rejected %llu (coarse probe %llu, after the CT read %llu, empty targets %llu; holdout overlaps %llu)\n",
            now() - t0, (unsigned long long)prod, (unsigned long long)rej, (unsigned long long)why[0], (unsigned long long)why[1], (unsigned long long)why[2], (unsigned long long)why[3]);
    for (int s = 0; s < S->n; s++) { uint64_t hs[3]; sampler_hard_stats(sp, s, hs); if (S->src[s].hard && hs[1])
        fprintf(stderr, "hard draws: %s %llu of %llu windows (%.3f); on hard cells %.3f (the other draws alone %.3f)\n", S->src[s].name, (unsigned long long)hs[0], (unsigned long long)hs[1],
                (double)hs[0] / (double)hs[1], (double)hs[2] / (double)hs[1], hs[1] > hs[0] ? (double)(hs[2] - hs[0]) / (double)(hs[1] - hs[0]) : NAN); }
    if (sc.crush.p > 0) fprintf(stderr, "crush augmentation: %llu crushed windows\n", (unsigned long long)sampler_crushed(sp));
    {   static const char *an[AUGN_N] = {"xscan", "tear", "delam", "sheet-density", "curv", "inclusions", "scanner hist"};
        for (int k = 0; k < AUGN_N; k++) if (sampler_aug_count(sp, k)) fprintf(stderr, "%s augmentation: %llu windows\n", an[k], (unsigned long long)sampler_aug_count(sp, k)); }
    if (g_mem) { long h = 0, mi = 0; for (int k = 0; k < 8; k++) { h += g_mb[k].hits; mi += g_mb[k].misses; }
                 fprintf(stderr, "window memory: %ld chain windows with their predecessor's memory, %ld without (evicted / out of order)\n", h, mi); }
    sampler_prof_print(sp);   /* UFSM_SAMPLER_PROF=1: per-stage cpu ms per patch */
    int sampling_failed = sampler_failed(sp);
    sampler_stop(sp);
    if (log) fclose(log);
    if (sheet_log) fclose(sheet_log);
    cover_free(plan);
    sheet_free(g_sheet); g_sheet=nullptr;
    return sampling_failed || training_failed ? 1 : 0;
}
