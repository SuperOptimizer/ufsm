/* Tiny 3-D U-Net on top of nn.h: `nlev` levels with widths w[i]; per level two 3^3 convs each followed
   by GroupNorm(G) + SiLU; stride-2 3^3 conv down; trilinear 2x up + channel concat; 1^3 head.
   Parameters, gradients, Adam moments and the EMA copy live in flat device arrays. */
#pragma once
#include <math.h>
#include "nn.h"
#include <stdint.h>

#define UNET_MAXLEV 8
#define UNET_MAXCONV 1024   /* 3^3 convs (encoder, down, decoder, residual blocks) + the attention stage's linear layers */
#define UNET_MAXTB 16      /* cfg.attn_blocks */
#define UNET_MAXTA 64      /* cfg.attn_blocks x cfg.attn_repeat (block applications) */
/* unet_set_attn_axis records: per sample UNET_AXR(np) floats: ad (the window dim of the scroll axis: 0 z, 1 y, 2 x), valid (0: no axis),
   np (window planes along ad), div (window voxels per network input voxel: the half-res factor), then per window plane along ad the
   axis centre (u, v) on the other two window dims in order, in window voxels (voxel centres at integers; may lie outside the window) */
#define UNET_AXR(np) (4 + 2 * (np))

typedef struct {
    int nlev;
    int widths[UNET_MAXLEV];
    int cin, cout;
    int G;                 /* GroupNorm groups (min(G, C) is used) */
    int down_norm;         /* 1: GroupNorm + SiLU after each stride-2 down conv (params appended after the head; 0 keeps the old layout) */
    int scale_cond;        /* 1: voxel-size conditioning: the stem conv bias is b + c * v, c = unet_scale_code(input voxel size), v a learned
                              per-channel vector (appended last, zero-initialised: a donor without it is unchanged) */
    int dec_widths[UNET_MAXLEV];   /* decoder output channels per level (0 = widths[i]); <= widths[i] (multiples of 32 for MX storage), level 0 = widths[0]:
                                      a narrower coarse decoder upsamples fewer channels into the level below (dec[i].c1 reads
                                      dec_widths[i+1] + widths[i]) */
    int enc_blocks[UNET_MAXLEV];   /* extra pre-activation residual blocks after encoder level i (levels >= 1; 0 = none): x_k = x_{k-1} +
                                      conv2(silu(gn(conv1(silu(gn(x_{k-1})))))), widths[i] -> widths[i]; the last one's output is the level's
                                      skip and down-conv input. Parameters appended last; a fresh block starts as the identity (zero conv2) */
    int dec_convs[UNET_MAXLEV];   /* convs per decoder level (0 or 2: two; 1: one, nnU-Net / ResEnc style): a one-conv level's output is
                                     silu(gn1(conv1([up | skip]))), written straight into its a2 buffer (n2 = n1); no a0_share / slab aliasing */
    int ds_levels;         /* deep supervision: a 1^3 head (cout outputs) on each decoder level 1..ds_levels (params appended last); a training
                              forward computes their fp32 logits (unet_ds_logits), the trainer's loss gradients come back through
                              unet_set_ds_grad and join each level's gradient before its decoder backward */
    int lat_guide;         /* latent-grid nets (half_res 3): 5 = the guided head (nn_lat_guide): cout = the task's outputs + 5 coefficient planes; 8 = the general form
                              (nn_lat_guide4): cout 32, the last 8 are 4 coefficients for each of the 2 guided channels; 64 = the sub-cell head
                              (nn_lat_shuffle): cout 144, outputs 16 + 64 j + sub are channel j's (the phase / side pair) value at each of the cell's 64 voxels */
    int lat_nsub;          /* lat_guide 64 (--lat-sub, 2026-11-19): the outputs with sub-cell rows, lat_sub[0 .. lat_nsub), in row order: channel lat_sub[k]'s
                              64 rows at sbase + 64 k, sbase = cout - 64 nsub; 0 = the phase pair only ({0, 1}: the old 144 / 160-output layout, no header key) */
    int8_t lat_sub[16];
    int half_res;          /* the caller runs the network on 2x2x2 blocks of its window (nn_half_*): 1 pool (cin 4, the block means; logits
                              upsampled trilinearly), 2 pack (cin 8: the block means, the CT's sub-voxel gradients and contrast;
                              cout 8 per output, one per sub-voxel); 3 pool4, 4 pack4: the network on 4^3 blocks (a 2x pool / trilinear 2x
                              around pool / pack). The network itself does not use it; train / predict apply the transforms (nn_lowres_*) */
    int w4_2d;             /* consistent fp4 weights (train --w4-2d 1): the stride-1 3^3 conv weights (not the fp8 stem, not the stride-2
                              downs) round to MX-fp4 with one scale per 32 x 32 (output x input channel) block and tap before every forward
                              (nn_fakeq_w4_2d into the forward copy), so the forward's per-input-channel blocks and backward-data's per-
                              output-channel blocks re-quantise them exactly: both passes see the same weights (the NVFP4 report's 2D
                              weight scaling, arXiv 2509.25149); the weight gradient goes to the fp32 master weights unchanged */
    int l0_norm;           /* the level-0 normalisation (enc[0] and dec[0]: their four GroupNorms, the head's input one included; down
                              norms stay GroupNorm): 0 GroupNorm, 1 none (gamma, beta + SiLU: statistics mean 0, rstd 1), 2 ema
                              (BatchNorm-style running statistics per group, constants in forward and backward once unet_set_l0_ema's
                              warm-up on live statistics is over; saved in checkpoints), 3 ws (none + scaled weight standardisation of
                              the four level-0 3^3 convs, per output channel over its fan-in, from the master weights every forward;
                              the convs reading SiLU outputs with the NF-net gain 1 / std(silu(z))), 4 slab (GroupNorm statistics per
                              z-slab of l0_slab planes: no whole-window reduction). Tensor-core and fp32 paths (slab: MX or fp32 storage) */
    int l0_slab;           /* l0_norm 4: planes per slab (0: 64; the level-0 depth a multiple of it) */
    int gfilm;             /* 1: global-context FiLM: g = the attention stage's output averaged over the window's tokens (one cfg.widths[L-1]-
                              vector per forward); every decoder block's output GroupNorm affine becomes gamma (1 + A_l g), beta + B_l g (after
                              cfg.film's, composed), A_l / B_l zero-initialised, the gradient into the tokens too: the whole window's context at
                              every decoder level, not only through the deep levels' up-path. Needs attn_blocks, B 1. Params last (header key
                              "gfilm" only when on) */
    int scan_norm;         /* 1: trained on the per-scan CT normalisation (train --scan-norm, scannorm.h): predict computes the same for its
                              scan and level unless --norm is given (header key "scan_norm" only when on; no parameters) */
    int gn_ema;            /* 1: every GroupNorm (all levels, down norms, the attention stage's) normalises with running statistics
                              (BatchNorm-style, per group: unet_set_gn_ema's momentum toward each training forward's window statistics,
                              live statistics during its warm-up), constants in forward and backward, the same in inference: a cell's
                              output no longer depends on the rest of the window (the seams, the 58% far-field coupling of 2026-11-13).
                              Needs l0_norm 0. Saved with the statistics (header keys "gn_ema", "ge_*" only when on) */
    int attn_blocks;       /* transformer blocks on the bottleneck level's output (src/attn.h; 0 = none, the default): its raw output x (the
                              conv / residual-block a2) becomes x + PE(x) -> attn_blocks pre-LN blocks (MHSA with QK-norm, heads of 48, SwiGLU,
                              fp32 residual, zero-initialised out projections: a fresh stage is the identity) -> the stage's a2, whose
                              GroupNorm (the bottleneck's n2 parameters, statistics of the new a2) feeds the decoder. Width % 48 == 0.
                              Parameters appended last (older layouts unchanged); the linear weights train with Muon */
    int attn_pe;           /* 0 PEG (zero-initialised depthwise 3^3 conv on the token grid before the first block), 1 axial 3D RoPE, 2 none,
                              3 scroll RoPE (rotary on each token's (r, arc, z) around the scroll axis, unet_set_attn_axis; 16 head dims each) */
    int attn_reg;          /* register tokens per sample (learned, prepended; outputs dropped) */
    int attn_mlp;          /* SwiGLU hidden width (0: 8/3 width rounded up to 32) */
    int attn_vres;         /* value residual (ResFormer): blocks 2..N mix their V with block 1's by a learned per-head lerp (init 0.5) */
    int attn_axis;         /* 0 full attention over the bottleneck grid, 1 radial: each block's attention runs along the rays of the scroll
                              coordinates (src/attn.h at_rays: per axis-normal plane, rays from the axis; the axis from unet_set_attn_axis;
                              no registers). No parameters of its own (a full-attention donor's blocks load) */
    int attn_repeat;       /* weight-tied repetition (0 / 1: once): the attn_blocks blocks run attn_repeat times in sequence, the same
                              parameters each time (attn_blocks x attn_repeat <= UNET_MAXTA) */
    int attn_mem;          /* window memory tokens (full attention only; 0 off): attn_mem register-like rows after the attn_reg registers, each
                              learned + gate (x) the previous window's memory output (unet_set_attn_mem: a constant, i.e. stop-gradient as in
                              Transformer-XL) + W_off (dz, dy, dx, valid) (the offset from that window, over the window size); gate and W_off
                              zero-initialised. unet_attn_mem_out: this forward's memory rows after the last block (the next window's input) */
    int view_P, view_patch;   /* scan fusion (full attention; 0 off): a second scan's view_P^3 crop centred on the window (unet_set_attn_view,
                              src/view.h) as (view_P / view_patch)^3 extra register-like rows after the memory rows: each a learned row (its
                              position) + a linear embedding of its view_patch^3 patch (v / 255) + bias; the grid tokens attend to them in
                              every block (joint attention). A fresh stage stays the identity */
    int attn_deform, attn_dlev;   /* deformable attention (0 off; src/nn_attn_dfm.cu): attn_deform points per head and level, sampled on attn_dlev
                              levels (0: 2; at most 3): the bottleneck grid and the next finer encoder outputs. Per token a linear layer predicts
                              each head's offsets (zero weights, bias = a small sphere grid prior) and logits (softmax over levels x points); the
                              heads' values (a value projection per level; the finer levels' inputs LayerNorm'd, no gradient to them) are
                              trilinearly sampled there and summed. No registers / memory / view / radial / RoPE positions; the out projection
                              starts at zero (identity) */
    int attn_dco;          /* deformable attention: 1 = also sample a coarse level (the bottleneck values 2x average-pooled; at_dims.dCo) */
    int attn_dinit;        /* deformable attention offsets: 0 grid axes + sphere prior, 1 per-token normal / tangent / axis frame (the scroll-radial
                              direction from unet_set_attn_axis records; the grid axes without them) + points spread along the normal (at_dims.dInit) */
    int emb_lev, emb_ch;   /* feature distillation (train --distill): a 1^3 head of emb_ch outputs on decoder level emb_lev (1..nlev-2; 0 = none;
                              params appended last, after everything else); a training forward computes its fp32 outputs (unet_emb_logits),
                              the trainer's loss gradient comes back through unet_set_emb_grad and joins the level's gradient before its
                              decoder backward. The main head's outputs do not depend on it (a donor's function is unchanged) */
    int film;              /* K > 0 (<= 4): per-level scale FiLM: every encoder / decoder block's output GroupNorm affine is gamma (1 + sum_k c_k A_k),
                              beta + sum_k c_k D_k, with c the window's K codes (unet_set_film: e.g. log2(um / 4.8) of the grid and of the data) and A / D
                              learned per channel (params appended last, zero-initialised: the net computes its donor's function until they move;
                              header key "film" only when on). B 1 (one code vector per forward) */
    int skip_thr, skip_margin, skip_nl;   /* --skip-empty (nn.h nn_skip_build, DESIGN 2026-11-14): trained with masked convs, CT threshold + 1 (0: off) and the
                              margin in tiles, the masked levels (0: all; --split: the levels below --split-top); predict masks the same unless told otherwise
                                         (header key "skip_empty" only when on; no parameters) */
    int fstem, fstem_out;  /* C > 0 (<= 16): the fine voxel stem of a latent-grid net (nn_fstem_fwd: 4^3 taps at stride 2 of the CT channel, C silu
                              features, a projection to fstem_out (<= 16) head outputs added on the logits by the trainer's head slabs). Params
                              appended last (W1 He-initialised, b1 and the projection zero: the donor's function), header key "fstem" only when on */
    int lat_dec, lat_dec_raw, lat_dec_ng, lat_dec_wq;   /* lat_dec_wq: B and W2 used as MX-fp4 (nn_latdec_wq; header key's 4th value, written when 1) */
      /* H (16 / 32 / 64) > 0: the learned sub-cell decoder of a lat_guide 64 net (src/nn_latdec.cu): per cell
                              h = silu(A f + a + B * L over the 3^3 neighbour cells), the last 64 lat_dec_ng head rows (the sub-cell rows) += W2 h.
                              L: the latent input's lat_c coefficients (cin - 3) as input_latc_k quantises them, or (lat_dec_raw) the cell's 64 voxels.
                              Params appended last (A [H][widths[0]], a [H], B [Cl][27][H], W2 [64 ng][H]; W2 0: the donor's function); header key
                              "lat_dec" only when on. The head slabs (unet_head_fwd_z / _bwd_z) run it; the backward's gy16 needs room for H more rows */
    int cond_ch;           /* K > 0 (train --cond-fields, 2026-11-27): a latent-grid net (half_res 3 with the cell transform) reads K conditioning channels
                              (another model's fit fields, nn_cond_mx) as a second 32-channel MX input block: cin = C + 3 + 32. The stem's new input columns
                              start at zero (init-from's copy_conv_in), so the donor's function is unchanged. Header key "cond_ch" only when on */
    int aux_lat;           /* 1 (train --aux-input 1 with --lat 4, 2026-11-28, the mini-input A/B): a latent-grid net with the cell transform reads the
                              sources' aux plane as the second 32-channel MX input block (nn_auxlat_mx / _h16: the plane's 64 values per cell on the CT's
                              transform rows): cin = C + 3 + 32, not with cond_ch. New stem columns start at zero (init-from). Header key "aux_lat" only when on */
} unet_cfg;
static inline int unet_cond_cin(const unet_cfg *c) { return c->cond_ch > 0 || c->aux_lat ? 32 : 0; }   /* the input channels of the second block (conditioning or aux) */
/* the sub-cell head's layout (lat_guide 64): the channels with sub-cell rows, their first row (sbase + 64 k), -1 for a channel without */
static inline int unet_lat_nsub(const unet_cfg *c) { return c->lat_guide != 64 ? 0 : c->lat_nsub ? c->lat_nsub : 2; }
static inline int unet_lat_subch(const unet_cfg *c, int k) { return c->lat_nsub ? c->lat_sub[k] : k; }
static inline int unet_lat_sbase(const unet_cfg *c) { return c->cout - 64 * unet_lat_nsub(c); }
static inline int unet_lat_subrow(const unet_cfg *c, int ch) {
    const int n = unet_lat_nsub(c);
    for (int k = 0; k < n; k++) if (unet_lat_subch(c, k) == ch) return unet_lat_sbase(c) + 64 * k;
    return -1;
}
/* the attention stage reads the scroll axis records (unet_set_attn_axis): radial attention, scroll RoPE or normal-frame deformable offsets */
static inline int unet_cfg_axis(const unet_cfg *c) { return c->attn_blocks > 0 && (c->attn_axis == 1 || c->attn_pe == 3 || (c->attn_deform && c->attn_dinit == 1)); }
static inline int unet_hr_div(int hr) { return hr >= 3 ? 4 : hr ? 2 : 1; }      /* the window voxels per network voxel along each axis */
static inline int unet_hr_mode(int hr) { return hr == 2 || hr == 4 ? 2 : 1; }   /* the last stage: 1 pool, 2 pack (nn_half_*) */

typedef struct unet unet;

unet *unet_create(const unet_cfg *cfg);
/* scale code of an input voxel size (um): log2(um / 4.8), so 2.4 um -> -1, 9.6 um -> +1 */
static inline float unet_scale_code(double um) { return um > 0 ? (float)log2(um / 4.8) : 0.f; }
/* input voxel size of the following forward passes (scale_cond nets; one value per forward, i.e. per batch) */
void unet_set_scale(unet *u, double um);
/* the conditioning code c itself (scale_cond nets used for another scalar, e.g. task papyrus: the cutoff in input units) */
void unet_set_cond(unet *u, float c);
/* cfg.film nets: the K codes of the following forward passes (and their backward) */
void unet_set_film(unet *u, const float *codes, int k);
size_t unet_fstem_off(const unet *u);
size_t unet_latdec_off(const unet *u);   /* cfg.lat_dec: its parameter block (A, a, B, W2) */
void unet_set_latdec_range(unet *u, int a, int b);   /* cfg.lat_dec: the next unet_head_fwd_z decodes only cell planes [a, b) of its range (the trainer's head slab: its own planes, not the
                                                       halo planes the upsampling reads; their sub-cell rows are never read there) */
void unet_set_latdec_ct(unet *u, const void *x16, int D, int H, int W);   /* cfg.lat_dec: the fp16 CT window (4x the cell grid) the decoder reads from now on (predict: its forward takes cell inputs); default: the training forward's input */
int unet_fstem_reset(unet *u, uint64_t seed);   /* the fine stem as unet_init leaves it (W1 He from seed, b1 and the projection W2 0: neutral), its optimizer state and EMA zeroed / reset; 0 ok */   /* cfg.fstem: the stem's parameters (W1, b1, W2) in the flat parameters */
void unet_free(unet *u);
void unet_reset_statics(void);   /* predict --boxes: forget the module's cached device buffers (nn_pool_box_end reclaims them) */
const unet_cfg *unet_cfg_of(const unet *u);
size_t unet_nparams(const unet *u);
size_t unet_gfilm_off(const unet *u);
/* cfg.gfilm under --split: fn(ctx, dg, K) sums the device vector dg (K floats) across the cards, in the attention stage's backward before
   the tokens read it (UFSM_GFILM_TOKGRAD=1 only; without the hook that path aborts under split). dg there holds the split levels' share
   (each card's half); the whole levels (>= unet_set_split_top's top) are added once after the sum, and side 1 zeroes their A / B
   gradients by itself (split audit 2026-11-14 #1: before, nothing installed this hook and the whole levels' A / B counted twice).
   top / dedup: unused (kept for the callers) */
void unet_set_gfilm_reduce(unet *u, void (*fn)(void *ctx, float *dg, int K), void *ctx, int top, int dedup);
void unet_head_offsets(const unet *u, size_t *w, size_t *b);   /* the 1^3 head's weights (cout x its input channels) and biases (cout) in the flat parameters */
const float *unet_live_params(const unet *u);   /* device weights the optimiser trains (p) */
const float *unet_active_params(const unet *u);   /* the weights the forward reads: EMA after unet_use_ema(u, 1), else p (predict's fine stem, audit 11-14 infer #1) */
void unet_set_load_infer(int on);   /* 1: unet_load reads weights + EMA only (no moments, no Muon state): inference processes */
void unet_infer_release(unet *u, int keep_p);   /* free the training state (gradients, moments, Muon; p too when the EMA is in use and !keep_p) */
void unet_gn_ema_live(unet *u, int on);   /* cfg.gn_ema: 1 = inference forwards normalise with the window's own statistics (the training-mode function) */
void unet_set_um_rungs(const float *um, int n);   /* train --um-rungs: written to the header as "um_rungs" */
const float *unet_ema_params(const unet *u);    /* the EMA weights (a shared-weights net reads them through unet_use_params: the teacher) */
void unet_use_params(unet *u, const float *w);  /* forward with these device weights (unet_nparams floats); nullptr restores */
void unet_grad_head_only(unet *u, int blocks);   /* zero all gradients but the output head's (and the last decoder blocks') */
void unet_init(unet *u, uint64_t seed);                 /* Kaiming-normal convs, GN gamma 1 / beta 0, head bias -2 */
void unet_zero_head(unet *u);   /* zero the output head (live / EMA weights, Adam moments): a fresh residual net outputs its input */
void unet_head_row_reset(unet *u, int co, float bias);   /* head output row co: zero weights and the given bias (live / EMA; moments 0), e.g. a new head on a warm-started trunk */
void unet_head_bias_zero(unet *u);   /* the head bias to 0 (live, EMA, moments): embedding heads */

/* Forward for one input shape (activation buffers are (re)allocated when the shape changes).
   train = 1 keeps everything needed for backward. Logits: [n][cout][d][h][w] on the device. */
const float *unet_forward(unet *u, const float *x, shape5 xs, int train);
/* x_h16: x is already the 16-bit storage type (fp16 with nn_set_f16, else bf16; not MX) and is read in place (no copy) */
const float *unet_forward_x(unet *u, const void *x, shape5 xs, int train, int x_h16);
shape5 unet_out_shape(const unet *u, shape5 xs);
/* Backward from d loss / d logits (device). Gradients ACCUMULATE into the flat grad array. */
void unet_backward(unet *u, const float *glogits);
void unet_debug_stats(const unet *u);
int unet_grad_groups(unet *u, double *ss, char (*names)[8], int nmax);   /* per layer group squared gradient norms (e<i> / d<i> blocks, t<k> attention, head, rest); returns the count */
void unet_debug_grads(const unet *u, const char *tag);   /* stderr: per-block conv / attention / head gradient norms */
void unet_debug_acts(const unet *u);    /* stderr: per-block stored activations, non-finite counts and extremes per sample */   /* stderr: per-block GroupNorm statistics of the last forward and largest |weight| */
/* g_h16: glogits already holds the 16-bit storage type scaled by the gradient scale (nn_set_loss_grad_h16) */
void unet_backward_x(unet *u, const void *glogits, int g_h16);
void unet_zero_grad(unet *u);
/* Flat gradient exchange for data-parallel training (host buffer of unet_nparams floats). */
float *unet_grad_ptr(unet *u);                        /* device pointer of the flat gradient */
float *unet_param_ptr(unet *u);                       /* device pointers of the flat fp32 weights and their EMA */
float *unet_ema_ptr(unet *u);
void unet_grad_d2h(unet *u, float *host);
void unet_grad_h2d(unet *u, const float *host);
double unet_grad_norm(unet *u);
uint64_t unet_param_hash(unet *u);
void unet_clip_grad(unet *u, double max_norm);          /* scales grads if their norm exceeds max_norm */
void unet_muon(unet *u, float lr_muon, float beta, float lr_adam, float b1, float b2, float eps, float wd, int step);   /* Muon on the 3^3 conv weights, AdamW elsewhere */
/* Muon variants for unet_muon: muonc = Muon-C (per-frequency polarisation of the conv kernels), hyperball = fixed weight and
   update norms (eta = hb_mult x the Muon lr, replaces the decay); both 0 = Muon. The radii go into checkpoints (hb_R). */
void unet_set_muon_ext(unet *u, int muonc, int hyperball, float hb_mult);
/* --muon-ns polar (ns_mode 1: Polar Express Newton-Schulz maps) and --normuon 1 (per-row second-moment normalisation, EMA b2); 0 = Muon */
void unet_set_muon_variant(unet *u, int ns_mode, int normuon, float b2);
/* --muon-vr G: MARS variance-reduced momentum input g + G beta / (1 - beta) (g - g_prev), clipped to unit norm per matrix (0 = Muon) */
void unet_set_muon_vr(unet *u, float gamma);
/* --opt-stats N: arm makes the next unet_muon collect each matrix's update / weight Frobenius ratio (and the AdamW parameters'); str
   formats them per group (L0 convs, deeper convs, attention linears, the 1^3 heads, the other AdamW parameters); 0: nothing collected */
/* adaptive Muon (train --muon-lars / --muon-dog; DESIGN.md 2026-11-14): (b) per-layer lr multipliers steering each matrix's update / weight
   ratio to tgt at the peak lr (0: their geometric mean), EMA beta, clamp C; (c) the DoG global step, capped at dog_max x lr_peak */
/* --attn-muon-lr F / --attn-muon-lr-out F2 (audit train #3): the attention linears at F x the Muon lr, the zero-initialised out-projections
   (wo, w2) at F x F2; 0 / 1 = off. Plain batched Muon and the ext path; not with --init-lr-mult */
void unet_set_attn_muon_lr(unet *u, float all, float out);
void unet_set_muon_adapt(unet *u, int lars, float tgt, float beta, float clamp, int dog, float dog_max, float lr_peak);
void unet_set_muon_probe(unet *u, int stride, int log);
void unet_set_muon_adapt2(unet *u, int kap, float kb, int cool, int n, int m, float delta, float c, float decay, float floor);   /* train --muon-probe S: log the Muon directions' lag autocorrelation / kappa / progress (every S-th element; 0 off) */
void unet_opt_stats_arm(unet *u);
int unet_opt_stats_str(unet *u, char *buf, size_t cap);
/* train's frozen-parameter check: the groups (offset, count into the unet_nparams floats) with a name each: every Muon matrix, every head
   output row, the AdamW ranges between; the count (<= cap) */
int unet_param_groups(unet *u, size_t (*rg)[2], char (*nm)[40], int cap);
void unet_set_muon_cautious(unet *u, int on);
void unet_set_muon_wd_mult(unet *u, float mult);   /* --muon-wd-mult (default 1): multiplier of the weight decay on the Muon matrices only */
void unet_set_muon_fro(unet *u, int on);           /* --muon-fro 1: every matrix's polarised direction rescaled to the nominal Frobenius norm */
void unet_set_muon_stem_adamw(unet *u, int on);    /* --muon-stem-adamw 1: the first conv on AdamW (set before the first step; same flag on a resume) */
void unet_set_muon_qkv_split(unet *u, int on);
/* QK-clip (attention nets): unet_qk_clip after each optimizer step scales the QK-norm gains of every head whose max logit in the step's
   training forwards exceeded tau (tau 0: record only); unet_qk_lmax: the largest logit since its last call (-1: none recorded) */
void unet_qk_clip(unet *u, float tau);
float unet_qk_lmax(unet *u);
/* multi-GPU: the per-head maxima (tbn x H floats) to / from the host, so every replica clips by the max over all GPUs; get returns the count */
int unet_qk_get(const unet *u, float *h);
void unet_qk_put(unet *u, const float *h);
void unet_set_rest_sign(unet *u, int on, float mult);   /* --opt-rest sign: biases / norms / head on sign momentum (Scion ell-inf) instead of AdamW */   /* --muon-qkv-split 1: the attention q / k / v projections orthogonalised per head (before the first step) */
/* --muon-ademamix A: AdEMAMix slow EMA (b3) added to Muon's Nesterov momentum, alpha ramped 0 -> A over T optimizer steps */
void unet_set_muon_ademamix(unet *u, float alpha, float b3, int T);   /* --muon-cautious 1: sign-agreement mask on Muon's direction, norm kept */
/* --muon-kron 1: Kronecker-factored (Co, Ci, 27 taps) Shampoo preconditioning of the 3^3 conv gradients before Muon (src/nn_kron.cu):
   factor EMA b2, damping eps x |L|_F, roots refreshed round robin every `every` steps (factors not checkpointed: a resume rebuilds them) */
void unet_set_muon_kron(unet *u, int on, float b2, float eps, int every);
/* learning-rate multiplier of every parameter outside the attention stage (the conv trunk: Muon matrices and AdamW parameters alike;
   default 1); the attention stage keeps the scheduled rates. unet_muon / unet_adamw */
void unet_set_trunk_lr(unet *u, float mult);
void unet_set_init_lr(unet *u, float mult);   /* train --init-lr-mult: lr x mult for the parameters unet_init_from* copied (kept in checkpoints) */
size_t unet_inherited(const unet *u);          /* how many parameters are marked inherited */
const size_t *unet_inherited_ranges(const unet *u, int *n);   /* the inherited ranges as (offset, count) pairs, sorted, merged */
void unet_params_d2h(const unet *u, float *host);             /* the live parameters (unet_nparams floats) to the host */
void unet_anvil(unet *u, float lr, float wd, int step, int steps, float lr_adam, float b1, float b2, float eps, float wd_adam);   /* ANVIL II on the 3^3 conv weights, AdamW elsewhere */
void unet_adamw(unet *u, float lr, float b1, float b2, float eps, float wd, int step);
void unet_ema(unet *u, float decay);
/* Use the EMA weights (1) or the live weights (0) for forward. */
void unet_use_ema(unet *u, int on);
/* unet_ema_rel: |ema - p| / |p| (0 without separate EMA weights). With the EMA stepped once per optimizer update (decay 0.999, --accum 10:
   a ~10 000-step horizon) a run of ~1000 updates keeps EMA weights far behind the live ones: pab-A 10690 0.117 (the EMA sits behind its
   warm start, GT ids 0.798 vs live 0.841), u1 13000 0.049 (fix0332 11-18, DESIGN "Train vs predict parity") */
double unet_ema_rel(const unet *u);
const float *unet_fwd_params(const unet *u);   /* the device weights the forward uses now (EMA or live; train --val-P's copy reads them) */
/* Frozen GroupNorm statistics for inference: unet_gn_nstats floats per sample (means and reciprocal standard deviations of every
   GroupNorm in a fixed order); unet_gn_stats_get copies sample 0 of the last forward (tensor-core path); unet_gn_freeze(h) makes
   every later inference forward use h instead of the window's statistics (nullptr: back to the window's). */
size_t unet_gn_nstats(unet *u);
int unet_gn_stats_get(unet *u, float *h);
void unet_gn_freeze(unet *u, const float *h);
void unet_gn_freeze_train(unet *u, int on);   /* diagnostics (train UFSM_ERF_GNFROZEN): training forwards use the frozen statistics too; no backward may follow */
void unet_gn_accumulate(unet *u);           /* add the last forward's statistics (sample 0) to a running pool */
long unet_gn_pooled(unet *u, float *h);     /* pooled statistics (unet_gn_nstats floats) of the accumulated forwards; returns their count */
/* cfg.l0_norm 2 (ema): the running statistics move by mom toward each training forward's (the first one replaces them); the first
   warm forwards normalise with their own statistics (GroupNorm), later ones with the running statistics from before the forward.
   Defaults 0.01, 100; unet_l0_updates: training forwards so far (saved in checkpoints with the statistics) */
void unet_set_l0_ema(unet *u, float mom, int warm);
/* cfg.gn_ema: the running statistics (gn_sites order, [mean g | var g] per (mean, rstd) site pair; live weights and EMA weights) move by
   mom toward each training forward's batch statistics (the first replaces them; forwards with the EMA weights do not update); the first
   warm training forwards normalise with their own statistics, later ones and every inference forward (once there are statistics) with
   the running ones. Defaults 0.01, 500. unet_gn_ema_updates: training forwards so far (saved with the statistics) */
size_t unet_gn_ema_count(unet *u); void unet_gn_ema_get(unet *u, float *h); void unet_gn_ema_put(unet *u, const float *h);   /* 3 x ns: run | rune | last window's */
double unet_gn_ema_stale(unet *u); void unet_gn_ema_use_run(unet *u, int on);   /* worst per-site var ratio rune / run (max(r, 1 / r)); EMA weights with the live set */
unsigned unet_gn_ema_skips(const unet *u);   /* gn_ema: training forwards whose non-finite batch statistics were not pooled */
void unet_gn_ema_override(unet *u, float mom, int warm);   /* after unet_load: mom / warm >= 0 replace the checkpoint's (train --gn-ema-mom / -warm on a resume) */
int unet_gn_ema_warm(const unet *u);
int unet_gn_ema_const(const unet *u);   /* the last forward normalised with the running statistics */
void unet_set_gn_ema(unet *u, float mom, int warm);
long unet_gn_ema_updates(const unet *u);
/* data parallel: each replica pools only its own windows' statistics; the trainer averages these 2 ge_ns device floats over the replicas
   (exact: the running statistics are linear in the batch statistics, so the mean of the replicas' EMAs is the EMA of the mean) */
float *unet_gn_ema_state(unet *u, size_t *n);
/* --gn-ema under data parallel (train.c gn_ema_average): the replicas' host copies h[0..ng) of n floats averaged in place (double sums, so
   every copy gets the same floats whatever the replica order); and whether a DP step averages: every step once the warm-up is reached (the
   training forwards read the statistics), before it only at validation / checkpoint / last / stopping steps (the update is linear) */
void unet_gn_ema_mean_host(float *const *h, int ng, size_t n);
int unet_gn_ema_average_due(long updates, int warm, int step, int val_every, int ckpt_every, int steps, int stop);
void unet_opt_stats_reserve(unet *u);   /* --opt-stats: its device sums and AdamW snapshot now (before a memory plan) */
void unet_reserve(unet *u, int muon, int muon_tc);   /* the optimizer's / attention's lazily allocated device buffers now (before a memory plan) */
size_t unet_ws_plan(unet *u, shape5 xs, size_t pre_budget, int reserve, size_t *pre_out);   /* the kernels' device workspaces for the last (dry) build's levels: bytes; reserve: allocate them on the current device now (2026-11-14 audit net#4) */
void unet_set_l0_slab_kern(int on);   /* --l0-norm slab on the kernel path (readers apply per-slab statistics; 1) or D's prototype (0); -1: env UFSM_L0_SLAB_KERN */
void unet_set_l0_stream(int on);      /* the level-0 slab stream (stage S3: level-0 ops per slab in a skewed schedule; 1); -1: env UFSM_L0_STREAM */
/* stage S4: the stream runs the head per slab (no whole-window logits; with the rings dec[0].a2 and gout[0] are rings too): fwd(ctx, z0,
   z1, lg16) after each slab's logits in a forward (fp16 [cout][(z1 - z0) h w], the loss statistics), bwd(ctx, z0, z1, lg16) in the
   backward's dec[0] step: the slab's logits again, the callback writes the fp16 logit gradient (with the gradient scale) over them.
   Nonzero returns abort. nullptr: the whole head (the default) */
void unet_set_l0_head(unet *u, int (*fwd)(void *, int, int, const void *), int (*bwd)(void *, int, int, void *), void *ctx);
void unet_set_l0_ring(int on);        /* stage S4: the stream's level-0 tensors in VMM slab rings (with stream 2; a training build input); -1: env UFSM_L0_RING */
void unet_l0_stream_dump(int on);     /* test hook: keep device copies of gout[1] after dec[0]'s backward (0), d/d downo[0] (1), the skip gradient (2) */
const void *unet_l0_stream_dumped(int k, size_t *bytes);
/* ema: recalibrate the running statistics of the weights in use (the EMA weights' after unet_use_ema(u, 1)) -- every forward from
   unet_l0_recal(u, 1) to unet_l0_recal(u, 0) normalises with its window's statistics, their cumulative mean replaces that set (the
   standard BatchNorm recalibration of averaged weights; the update count and the other set unchanged) */
void unet_l0_recal(unet *u, int on);
long unet_l0_updates(const unet *u);
/* 2:4 structured sparsity of the 3^3 conv weights (groups of 4 input channels keep 2): the forward reads a masked copy
   of the weights (unet_apply_sparse24 runs inside unet_forward); unet_srste24 adds the SR-STE term lambda * w to the
   gradient of the pruned weights so they keep decaying but can be revisited. The flag is saved in checkpoints. */
/* mode (nn_mask24m): 1 element-wise 2:4 (dense kernels), 2 pair-wise 4:8 (the sparse fp4 forward, src/lp_sp24conv.cu), 3 transposable
   2 x 2 blocks (sparse forward and backward-data); modes 2 / 3 mask the stride-1 convs of the levels in unet_set_sparse24_levels (0 = all) */
void unet_set_sparse24(unet *u, int mode);
void unet_set_sparse24_levels(unet *u, int mask);
int unet_get_sparse24(const unet *u);
int unet_get_sparse24_levels(const unet *u);
/* the switch to modes 2 / 3 mid-run: r > 0 ramps the pruned weights (forward copy x r, dense kernels), r 0 the mask; hard: after the ramp the master
   is pruned (unet_sp24_project after every optimizer step, its Muon momentum too) and the pruned gradient zeroed before it (unet_sp24_grad_mask).
   Checkpoints keep sparse24_hard / sparse24_r. unet_sp24_energy: per level {sum w^2, kept w^2} of the master (2 x UNET_MAXLEV doubles). */
void unet_set_sparse24_ramp(unet *u, float r, int hard);
float unet_get_sparse24_ramp(const unet *u);
int unet_get_sparse24_hard(const unet *u);
void unet_sp24_grad_mask(unet *u);
void unet_sp24_project(unet *u);
void unet_sp24_energy(unet *u, double *e2);
void unet_apply_sparse24(unet *u);
void unet_srste24(unet *u, float lambda);
/* true fp8 / fp4 weights: the 3^3 conv weights live in packed e4m3 / e2m1 storage with MX block scales; AdamW and the EMA update
   the packed values directly (stochastic rounding) and the fp32 arrays only hold dequantized shadows for the kernels. The head,
   biases and GroupNorm parameters stay fp32. Checkpoints store the shadows (exact grid values) plus the flag. */
void unet_set_wq(unet *u, int bits);
int unet_get_wq(const unet *u);
void unet_wquant(unet *u, unsigned seed);

/* Checkpoint: "UFSM" magic, JSON header line, then float32 params, ema, adam m, adam v;
   optional Muon momentum follows when the header's muon_mom flag is set. */
int unet_save(const unet *u, const char *path, int step, const char *extra_json);
/* Loads weights and saved optimizer state from the same cfg; returns the saved step or -1.
   Old checkpoints remain readable and start Muon with zero momentum. */
int unet_load(unet *u, const char *path);
int unet_load_grow(unet *u, const char *path, int keep, float new_bias);   /* warm start into a wider head (src/unet.c) */
int unet_init_from(unet *u, const char *path);   /* partial warm start: shape-matching layers of another net (src/unet.c) */
void unet_set_init_shift(int s);   /* the next unet_init_from*: u's level i from the donor's level i + s */
int unet_init_from_map(unet *u, const char *path, const int *head_rows);   /* the same with an explicit head row map (src/unet.c) */
int unet_init_widen(unet *u, const char *path, const int *head_rows, const int *fstem_rows);   /* --init-widen: a wider / deeper net computing a narrower donor's function (src/unet.c) */
/* Retain surface response, zero the new scalar input and winding output,
   including EMA/Adam/Muon state for those parameters. */
int unet_start_sheet(unet *u);
/* Read only the cfg from a checkpoint (to construct the net before loading). */
int unet_peek(const char *path, unet_cfg *cfg, int *step);
size_t unet_activation_bytes(const unet *u);
void unet_prof_report(void);   /* with UFSM_PROF=1: print and reset per-op timings */
/* per-conv kernel timing: slot = 2 * layer + conv (layer ids of nn_set_layer for L levels: enc0..enc(L-1) = 0..L-1,
   down0..down(L-2) = L..2L-2, dec(L-2)..dec0 = 2L-1..3L-3, head = 3L-2; L = 4: enc0..3 = 0..3, down0..2 = 4..6, dec2..0 = 7..9,
   head = 10; conv 0 = c1 or the single conv, 1 = c2) */
#define UNET_NSLOT (2 * (3 * UNET_MAXLEV - 1))
void unet_prof_layers_on(int on);          /* same as env UFSM_PROF=layers */
void unet_prof_layers(double out[][3]);    /* [UNET_NSLOT][fwd, bwd_data, bwd_w] ms since the last call (resets) */
void unet_prof_cats(double out[8]);       /* per-category ms (conv_fwd, conv_bwd_data, conv_bwd_w, gn, elementwise, up/concat, ...) of the last unet_prof_layers call */
/* MX-fp8 activation storage (also env UFSM_ACT_MX8=1): every stored activation is channel-blocked e4m3 + ue8m0 scales and
   the convolutions that read them run in fp8; activation gradients keep their storage. Takes effect at the next build. */
void unet_set_act_mx8(int on);
void unet_set_act_mx4(int on);   /* packed fp4 activation storage (env UFSM_ACT_MX4=1); takes precedence over mx8 */
void unet_set_input_mx(int on);  /* quantize the stem input to the activation MX format; mandatory with MX gradients */
int unet_set_input_prec(int bits);  /* 0: automatic; 4/8: MX stem input independent of the rest of the graph; invalid returns -1 */
int unet_input_prec(void);          /* effective stem input MX bits, or 0 for ordinary input storage */
int unet_act_mx4(void);          /* effective FP4 activation storage */
int unet_grad_mx8(void);   /* effective MX-fp8 gradient storage (env or set by train --mem auto) */
void unet_set_grad_mx8(int on);   /* MX-fp8 activation gradients as well (env UFSM_GRAD_MX8=1; requires the MX activations) */
/* recompute mode (env UFSM_RECOMPUTE=1): no stored block outputs silu(gn(a2)) and no stored upsampled decoder inputs; the
   consumers apply GN + SiLU while staging and the upsample is rebuilt into a transient buffer */
void unet_set_recompute(int on);
void unet_set_lean(int on);
void *unet_grad_scratch(unet *u, size_t bytes);
void *unet_batch_scratch(unet *u, size_t head, size_t tail);   /* lean 2: the batch as [head (input) | tail (targets, masks)] */
/* three level-0 buffers (env UFSM_L0_3BUF=1 / unet_set_l0_3buf, -1 the env; training builds of the MX-fp4 production chain with an 8- or
   16-channel level 0): the batch's head in level-0 buffer X2, its tail at the end of X3 (*tailp), nullptr if not this layout / too large;
   unet_set_batch_bytes before the build sizes X3 for the tail; the logit gradient goes over the fp16 logits (unet_logit_grad_scratch
   gives none). unet_l0_3buf: this build uses them; unet_last_dry_l3b: the last unet_train_bytes did */
void unet_set_l0_3buf(int on);
void unet_set_l0_3buf_split(int on);     /* dec[0]'s conv1 weight gradient in an up and a skip part around the skip's copy (UFSM_L0_3BUF_SPLIT, default 0) */
void unet_set_l0_3buf_reorder(int on);   /* enc[0]'s conv2 backward-data before its weight gradient (UFSM_L0_3BUF_REORDER, default 1) */
void unet_set_l3_sched(int on);          /* the host copies in the order they are due, the coarse encoders' conv1 re-run (UFSM_L3_SCHED, default 1;
                                            takes effect at the next build) */
void unet_set_l3_skip_d2d(int on);      /* (l3_sched) the skip left in X2 copied into X3 on the device for down0's weight gradient (UFSM_L3_SKIP_D2D,
                                            default 1; -1 the env / default) */
void *unet_batch_scratch2(unet *u, size_t head, size_t tail, void **tailp);
void unet_set_batch_bytes(unet *u, size_t head, size_t tail);
int unet_l0_3buf(const unet *u);
int unet_l0_3buf_ct(const unet *u);   /* the last training forward (GPU-built input) keeps the CT, not the input, for enc[0]'s backward */
/* an event the backward records on the compute stream once the batch head (unet_batch_scratch2) and the radial records are read for the
   last time (before the stem's weight gradient): the next batch's head may go up from there; nullptr without the three buffers. Never
   recorded before the first backward (a wait on it then returns at once) */
void *unet_l0_3buf_head_free(unet *u);
int unet_last_dry_l3b(void);
/* --mem fast: all training host offloads off (0) or at their defaults (1); the pinned host bytes of the last build (dry or real), each
   copied device -> host and back once per step */
void unet_set_host_offloads(int on);
size_t unet_last_offload_bytes(void);
void *unet_logit_grad_scratch(unet *u, size_t bytes);   /* lean: home of the 16-bit logit gradient (A after the logits under lean 2, else B) */
int unet_lean_nob(const unet *u);   /* lean 2 build: no gradient buffer B (gout[0] is the batch scratch) */
void unet_build(unet *u, shape5 xs, int train);   /* build the buffers for xs now (the first forward would) */
void unet_set_head_feat(unet *u, int on);   /* inference: the logits followed by dec[0]'s output channels (silu(gn) as the head reads it; cout + widths[0] channels) */
/* wtrunk training: after a forward, a 1^3 conv (nc rows of w [nc][widths[0]], b) over dec[0]'s output as the head reads it, fp16 planes
   [n][nc][S]; the next backward adds g16 (16-bit storage-type planes [n][widths[0]][S] of d loss / d that output, times unet_bwd_gscale())
   into the head input's gradient (nullptr: none; kept until replaced); unet_reset_opt zeroes the optimiser state (fine-tuning start) */
int unet_head_ext_fwd(unet *u, const float *w, const float *b, int nc, void *y16);
void unet_set_l0_feat_grad(unet *u, const void *g16);
float unet_bwd_gscale(void);
void unet_reset_opt(unet *u);
void unet_set_head_channels(unet *u, int c0, int nc);   /* inference: only logit channels [c0, c0 + nc) (nc 0: all) */
void *unet_input_scratch(unet *u, size_t bytes);
void *unet_input_scratch2(unet *u, size_t bytes);   /* inference: enc[0].a2's buffer, free until the forward's input conversion (predict: the uint8 CT) */
void unet_set_infer_alias(int on);
void unet_set_infer_slab(int planes);   /* inference: level-0 convs in place in z-slabs of this many planes (UFSM_INFER_SLAB; 0 off) */   /* inference aliasing of the network input and the logits into level-0 buffers (UFSM_INFER_ALIAS, default 1) */   /* inference build: scratch for the 16-bit network input (or nullptr) */
void unet_set_slab_ovl(int on);   /* inference: overlap the in-place slab plane copies with the next slab's conv (UFSM_SLAB_OVL; default: level 0 >= 32 channels; byte-identical) */
void unet_set_slab_direct(int on);   /* inference: direct slab outputs (UFSM_SLAB_DIRECT, default on): a second level-0 / level-1 buffer, no slab temps or plane copies; byte-identical */
void unet_set_infer_offload(int on);   /* inference with level-1 slabs: the coarse levels in the tail of the level-0 buffer, which waits on the host (UFSM_INFER_OFFLOAD, default 1) */
void unet_set_ct_input(unet *u, int on);   /* inference input is the uint8 CT window (unet_forward_ct); with slabs the stem builds its input per slab */
int unet_ct_stem(const unet *u);             /* built so: unet_forward_ct applies */
const float *unet_forward_ct(unet *u, const uint8_t *ct, float mean, float isd, const float *dyo, const float *dxo, int axis, shape5 xs, int h16);   /* predict: CT window + axis rows (nn_pred_input's arguments) */
int unet_input_converted(void);
int unet_act_mx(void);   /* 1: MX activation storage (MX-fp8 gradients need it) */   /* 1: the forward copies the 16-bit input into MX storage first (it may then live in scratch) */   /* lean training build: B as scratch for the 16-bit logit gradient (else nullptr) */       /* training: the fp32 logits share the gradient buffer A (env UFSM_LEAN=1; set by train --mem auto for the large-window modes) */
void unet_set_chunk_up(int on);   /* chunked up-part gradient: 0 off, 1 (default) 16-bit storage only, 2 also under MX storage */
void unet_set_wide_up_grad(int on);   /* optional larger level-0 MX8 up-gradient scratch under lean 2; default off, env UFSM_WIDE_UP_GRAD */
int unet_wide_up_grad(void);
void unet_set_share_enc_a1(int on);   /* training, recompute 1: encoder blocks above the bottom keep no a1 (backward re-runs conv1 into the same-level decoder's a1) */
int unet_share_enc_a1(void);
int unet_logits_in_gx(const unet *u);   /* the logits share the head's input-gradient buffer (no in-place logit gradient) */
/* train --gpu-input: the next forwards' 16-bit x is the CT channel alone ([n][S]) and rec (device, n records of NN_RAD_REC(D) bytes, nn.h)
   holds each sample's radial record: the 4 MX input channels are built on the device (nn_input_rad). nullptr: x has all 4 channels */
void unet_set_input_rad(unet *u, const void *rec);
void unet_set_input_aux(unet *u, const void *aux);   /* --aux-input with --gpu-input: the fifth channel from these boxes (nn.h nn_input_rad_aux) */
/* cfg.cond_ch: the device int8 conditioning planes [n][cond_ch][gd][gh][gw] (2^3 latent cells per coarse cell) the next forwards read
   (nn_cond_mx after the cell channels; nullptr: the block is 0, e.g. a dropped window). Predict's 16-bit inputs carry them themselves (nn_cond_h16) */
void unet_set_cond_input(unet *u, const void *cd, int gd, int gh, int gw);
/* latent-grid nets (half_res 3) with the learned cell transform (latfit.h): bas [C][64], gain [C], the quantiser step (0: none); cfg.cin = C + 3.
   Saved in the checkpoint header and set again by unet_load. unet_lat_basis: C (0: plain cell means) and the device copies. */
void unet_set_lat_basis(unet *u, const float *bas, const float *gain, int C, float step);
/* train --lat-direct-p: called by the next forwards right after the latent-grid input (nn_input_latc) is built in xin (the MX input, xs its
   shape), with the CT channel, the radial records and the device gain of the cell transform: rewrites the rows of direct windows */
typedef void (*unet_input_hook)(void *ctx, void *xin, shape5 xs, const void *ct16, const void *rad, const float *gain_d, int C);
const float *unet_lat_basis_host(const unet *u);   /* the cell transform rows [C][64] on the host (nullptr: none) */
void unet_set_input_hook(unet *u, unet_input_hook fn, void *ctx);   /* fn nullptr: none */
void unet_set_lat_step(unet *u, float step);   /* the next forwards' quantiser step (train --lat-step-jitter); 0: the transform's */
float unet_get_lat_step(const unet *u);   /* the step unet_set_lat_step set (0: the transform's own) */
int unet_lat_basis(const unet *u, const float **bas, const float **gain, float *step);
int unet_logits_h16(const unet *u);   /* the logits unet_forward returns are fp16 (lean 2 training: the logit gradient fits after them) */
/* head slabs (training): the forward skips the 1^3 head and allocates no whole-window logits; the caller runs it per z-slab
   (unet_head_fwd_z after the forward), and the backward calls cb(ctx) at the head's step, which runs unet_head_fwd_z, the loss
   gradient and unet_head_bwd_z per slab (first: the first slab). Takes effect at the next build; MX activations and 16-bit gradients
   (the fused head backward); -1 from the slab calls: not covered */
void unet_set_head_ext(unet *u, int on);
int unet_head_ext_on(const unet *u);   /* head slabs set (the built network or the next build) */
/* inference without whole-window logits (predict's fit-field chunks; u1 at W 1152: 13.8 GB of fp32 logits): the forward skips the 1^3 head and
   unet_head_fwd_z32 runs it on level-0 planes [z0, z1) into fp32 planes [head rows][(z1 - z0) h w] (or rows ly voxels apart), bit-identical to those planes of the
   whole-window logits. Takes effect at the next build; unet_head_infer_z_on: the built network has it (fp32 recompute heads only) */
void unet_set_head_infer_z(unet *u, int on);
int unet_head_infer_z_on(const unet *u);
int unet_head_fwd_z32(unet *u, int z0, int z1, float *y, size_t ly);   /* ly: y's plane stride in voxels (0: (z1 - z0) h w) */
/* the attention stage's output tokens (cfg.attn_blocks > 0) after a forward: fp32 rows [nseq][S][C], S = attn_reg registers + the bottleneck
   grid (z y x); nullptr without the stage. unet_set_token_grad: an extra d loss / d tokens (same layout, the backward's scaled domain:
   multiply by nn_get_grad_scale() for 16-bit gradient storage) added at the stage output in the next backward (nullptr: none) */
const float *unet_tokens(const unet *u, int *nseq, int *S, int *C, int *nreg);
const float *unet_stage_out(unet *u, int k, shape5 *s);   /* level k's stored stage output silu(gn(a2)) after a training forward (nullptr if not kept) */
void unet_set_token_grad(unet *u, const float *g);
void unet_set_attn_keep(int on);   /* the attention stage keeps each block's training forward for its backward (no recompute; before the build) */
/* the scroll axis of every sample of the following forwards (cfg.attn_axis 1 / attn_pe 3): n records of stride floats (UNET_AXR, host),
   copied; kept until replaced. Without any (or a count / size mismatch) the stage uses no axis: the rays are grid rows */
void unet_set_attn_axis(unet *u, const float *rec, int n, int stride);
/* window memory (cfg.attn_mem): the next forwards' memory input. mem: device [n][attn_mem][C] (the previous windows' unet_attn_mem_out,
   copied into the network at the forward, so it may change after it), feat: host [n][4] (dz, dy, dx over the window size, valid); either
   nullptr: zero (a chain start). Kept until replaced */
void unet_set_attn_mem(unet *u, const float *mem, const float *feat, int n);
/* the memory rows of the last forward after the stage, device [n][attn_mem][C] (nullptr without memory or a forward); *M, *C */
const float *unet_attn_mem_out(const unet *u, int *M, int *C);
/* scan fusion (cfg.view_P): the next forwards' view crops, device uint8 [n][view_P^3] (the window's symmetry applied; read at the forward and
   the backward, so kept unchanged until then); nullptr or n <= 0: zero crops. Kept until replaced */
void unet_set_attn_view(unet *u, const uint8_t *view, int n);
/* the attention stage's ray plan of the last forward (radial): rays per sample, slots per ray, covered grid tokens / all (tests, logs) */
int unet_attn_rays(const unet *u, int *Q, int *Nr, double *coverage);
void unet_set_wd_nonconv(unet *u, float mul);
const float *unet_ds_logits(const unet *u, int j, shape5 *s);   /* deep supervision: fp32 logits of decoder level j (1..ds_levels) after a training forward */
void unet_set_ds_grad(unet *u, int j, const float *gl);         /* their fp32 logit gradient for the next backward (nullptr: none) */
const float *unet_emb_logits(const unet *u, shape5 *s);          /* cfg.emb_lev: the distillation head's fp32 outputs [n][emb_ch][d][h][w] after a training forward */
void unet_set_emb_grad(unet *u, const float *gl);                /* their fp32 gradient for the next backward (nullptr: none) */   /* weight decay multiplier for GroupNorm / biases / head under Muon and ANVIL (default 0) */
void unet_blend_ema(unet *u, float a);          /* EMA weights := a x live + (1 - a) x EMA (inference: the tail-average blend) */
void unet_set_head_cb(unet *u, void (*cb)(void *), void *ctx);
int unet_head_fwd_z(unet *u, int z0, int z1, void *y16);
int unet_head_bwd_z(unet *u, int z0, int z1, const void *gy16, int first);
/* train --ink-surf: dec[0]'s output (as the head reads it) on planes [z0, z1) as fp16 [widths[0]][(z1 - z0) h w]; and the next unet_head_bwd_z
   calls' extra d loss / d those features (the same layout, the backward's scaled domain incl. the head plane scale; nullptr: none) */
int unet_head_feat_z(unet *u, int z0, int z1, void *y16);
void unet_set_head_feat_grad_z(unet *u, const void *g16);
/* the spatial split: the head input's k innermost halo planes (dec[0]'s output) from the other GPU, so the head logits of the halo cells next to
   the cut are the window's (a collective; train --lat 4 --split z: the head slabs upsample owned voxels next to the cut from it). No-op unsplit */
typedef void (*unet_halo_k_fn)(const void *p, shape5 s, int esz, int h, int k);
void unet_split_head_halo(unet *u, unet_halo_k_fn fn, int k);   /* the k innermost planes (split_halo_k) */
void unet_set_fp16_logits(unet *u, int on);   /* MX activations: fp16 logits where they get their own buffer (half the head output; the readers
                                                 follow unet_logits_h16 / nn_set_logits_h16). Not for half-resolution or sheet nets */
void unet_set_grad_mx4(int on);   /* MX-fp4 activation gradients (with the MX gradient mode; opt-in, env UFSM_GRAD_MX4) */
int unet_grad_mx4(void);
void unet_set_a1_offload(int on);   /* shared encoder a1: pinned host copies instead of the conv1 re-run (default on; UFSM_A1_OFFLOAD) */
int unet_a1_offload(void);
void unet_set_a0_share(int on);   /* lean 2, MX-fp4: each decoder level's A in its dec[i].a2's buffer, the skip on the host meanwhile (default on; UFSM_A0_SHARE) */
void unet_set_coarse_grad_share(int on);   /* lean 2, level-0 A share: the coarse levels' gout in dec[0]'s buffers (default on; UFSM_COARSE_GRAD_SHARE) */
void unet_set_down_offload(int on);   /* with the coarse gradient share: the down-conv outputs in dec[0].a2's buffer, host copy in between (default on; UFSM_DOWN_OFFLOAD) */
void unet_set_skip_offload(int on);   /* with the down-conv output offload: the coarse skips in dec[0].a2's buffer, host copy in between (default on; UFSM_SKIP_OFFLOAD) */
void unet_set_xin_offload(int on);   /* training: the input in dec[0].a2's buffer, pinned host copy in between (default on; UFSM_XIN_OFFLOAD) */
void unet_set_up_wg_chunk(int on);   /* decoder conv1 weight gradient in 32-channel up slices (-1 default: with MX-fp4 gradients) */
size_t unet_train_bytes(unet *u, shape5 xs);   /* training activation + gradient bytes at xs for the current modes (dry build) */
size_t unet_infer_bytes(unet *u, shape5 xs);   /* the same for the inference forward (buffers allocated at build time) */
size_t unet_grad_bytes(const unet *u);   /* the activation-gradient part of unet_activation_bytes */
/* spatial split of one window along z across two GPUs (src/split.h): side 0 holds the low z planes, side 1 the high ones, each
   plus h0 = 2^(nlev-1) halo planes at level 0 on the side facing the other (the input it is given has that depth). fn exchanges
   a tensor's innermost halo plane with the other GPU (split_halo). Loss masks must be 0 on the halo planes. side -1 / fn null:
   off. Parameter gradients are this half's share: sum them across the two GPUs. */
typedef void (*unet_halo_fn)(const void *p, shape5 s, int esz, int h);
void unet_set_split(unet *u, int side, int h0, unet_halo_fn fn);
/* the whole-window deep levels (before the first forward): levels 0 .. top - 1 run split, down[top - 1]'s output is gathered (fn: both
   sides' owned planes into the whole-window layout, split_gather) and levels top .. nlev - 1 (with the attention stage) and their decoders
   run on the whole window on both GPUs; dec[top]'s output is sliced back to this half for dec[top - 1]. Needs h0 = 2^top (halo 2 planes at
   level top - 1, 1 at top), recompute mode, the tensor-core path. The deep levels' parameter gradients are kept on side 0 only (zero
   on side 1), so the two halves' gradients still add up to the window's. top 0: off */
typedef void (*unet_gather_fn)(const void *p, shape5 s, int esz, int h, int D);
void unet_set_split_top(unet *u, int top, unet_gather_fn fn);
/* optional: the exchange in two parts (split_halo_begin / split_halo_end) so a weight gradient overlaps it */
void unet_set_split_async(unet *u, unet_halo_fn begin, unet_halo_fn end);
