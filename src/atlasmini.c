/* ufsm atlas-mini: the atlas-mini-h recto surface model (github.com/Qualzz/atlas-mini-h @ df3666d7, weights huggingface.co/Qualzz20/
   atlas-mini-h rev 2d915385; CC BY-NC 4.0 = research use only) in C / CUDA, for its band probability as a training input
   (train --aux-input) and for scoring. The model: the scrollprize DINOvol backbone g256_compassrope_qknorm_step_781000 (src/dinovol_net.c)
   with its last 4 blocks and final norm fine-tuned (the released safetensors overlay them on the base), and a ~2M-parameter 3-D U-Net
   decoder over the patch tokens (/8, 480 ch), the backbone's conv-stem skips (/4 128, /2 64, /1 32) and the standardised CT:
     tokens: reduce(480 -> 120) = conv1 + GN8 + SiLU; bottom Block(120)
     up2 ConvTranspose3d(120 -> 88, 2, s2) ++ reduce(skip /4 128 -> 88) -> Block(176 -> 88);  likewise 88 -> 56 (skip /2) and 56 -> 32 (skip /1, + CT)
     refine Block(32); band conv1(32 -> 1) = logit; normal conv3 + GN8 + SiLU + conv1(32 -> 3), L2-normalised (x, y, z, sign-free)
     Block(i, o) = SiLU(GN8(conv3(SiLU(GN8(conv3(x))))) + skip(x)), skip = conv1 when i != o
   Input: standardise() = (x - mean) / max(std, 1) per window (std unbiased). Activations fp16 (xnet, fp32 accumulation; the backbone as
   dinovol-embed). Trained on 128^3 windows: run_pred.py's tiling, 128^3 windows at stride 96 with the linear ramp min(1, d / 32) per axis,
   sum(p w) / sum(w), uint8 round(255 p). Windows with no nonzero CT voxel (outside a masked scan) are not run: they count as p = 0.

   ufsm atlas-mini ROOT KEY OUTARR --hf DIR --box z,y,x,nz,ny,nx [--margin 32] [--cache D] [--gpu 0]
       predicts the box's 128-aligned cover from the CT read with a margin (clamped to the array) and writes the cover's whole 128^3
       shards of OUTARR (uint8 volcomp q 0, the CT array's shape; other shards untouched), so boxes of one scroll fill one sparse array.
       A missing OUTARR/../zarr.json is copied from the CT group (local roots): the layout train --aux-input reads ("aux": {root, key, level}).
   ufsm atlas-mini --hf DIR --raw-in IN.u8 --shape Z,Y,X --raw-out OUT.u8|OUT.npy [--strip 32]   a raw crop (run_pred.py / run_mini.py parity)
   ufsm atlas-mini --hf DIR --raw-in TILE.u8 --tile-out DIR    one 128^3 window: band.f32 logits [T^3], normal.f32 [3][T^3] (tests)
   DIR holds base_backbone.safetensors (the base backbone without the "backbone." prefix, or --base PT: the g256 checkpoint) and
   atlas-mini-h.safetensors. */
#include "dinovol.h"
#include "nn.h"
#include "nn_lp.h"
#include "optcheck.h"
#include "sysinfo.h"
#include "wload.h"
#include "xnet.h"
#include "store.h"
#include "zarr3.h"
#include "z3w.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static const char *opt(int argc, char **argv, const char *name, const char *dflt) {
    for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(name))) return argv[i + 1];
    return dflt;
}
static double am_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

enum { AM_W = 128, AM_S = 96, AM_RAMP = 32, AM_G = 8 };
typedef struct { xconv c; float *g, *b; } cgn;                 /* conv (no bias) + GroupNorm(8) affine */
typedef struct { cgn first, second; xconv skip; int has_skip; } ablock;
typedef struct {
    dv_net *bb;
    cgn tok, sk2, sk1, sk0, nrm0;
    ablock bottom, b2, b1, b0, refine;
    xconv up2, up1, up0, nrm1;
    float *band_w; float band_b;
    int lp;                                                    /* UFSM_AM_LP: 4 / 8 the full-resolution tail on MX-fp4 / MX-fp8 storage, 0 xnet fp16 */
    float *lw0f, *lw0s, *lw0k, *lwr1, *lwr2, *lzero, *fuw, *fub, *fkw; int fusein;
    struct { float *w1, *w2, *wk, *g1, *b1, *z; int cg; } mb[2]; int mid;   /* UFSM_AM_MID bit k: decoder block (1, 2)[k] on MX, GN groups padded cg -> cg + 1: first [Cp][2 Cp][27], second [Cp][Cp][27], skip [Cp][2 Cp], GN1 affine (Cp) */   /* fuw/fub/fkw: up0 [8][56][32] + bias, skip0 [32][32] (fused tail input) */
    /* its fp32 weights: block0 first [32][96][27] (u 0..31, s 32..63, CT 64), second, skip [32][96], refine */
} am_net;

static const wl_tensor *need(const wl_dict *d, const char *name) {
    const wl_tensor *t = wl_get(d, name);
    if (!t) fprintf(stderr, "atlas-mini: tensor %s missing\n", name);
    return t;
}
/* a conv [co][ci][k][k][k] with its input channels padded to cip (zero weights) and outputs to cop (zero rows; bias 0) */
static int conv_pad(const wl_dict *d, xconv *c, const char *name, const char *bname, int cip, int cop) {
    const wl_tensor *w = need(d, name); if (!w || w->ndim != 5) return -1;
    const int co = (int)w->shape[0], ci = (int)w->shape[1], k = (int)w->shape[2], kk = k * k * k;
    if (cip < ci) cip = ci; if (cop < co) cop = co;
    float *wp = calloc((size_t)cop * cip * kk, 4), *bp = calloc((size_t)cop, 4);
    for (int o = 0; o < co; o++) for (int i = 0; i < ci; i++) memcpy(wp + ((size_t)o * cip + i) * kk, w->data + ((size_t)o * ci + i) * kk, (size_t)kk * 4);
    if (bname) { const wl_tensor *b = need(d, bname); if (!b) { free(wp); free(bp); return -1; } memcpy(bp, b->data, (size_t)co * 4); }
    const int rc = xconv_init(c, wp, cop, cip, k, k, k, 1, 1, 1, k / 2, k / 2, k / 2, nullptr, bname ? bp : nullptr);
    free(wp); free(bp); return rc;
}
static int gn_of(const wl_dict *d, cgn *c, const char *pfx) {
    char w[256], b[256]; snprintf(w, sizeof w, "%s.weight", pfx); snprintf(b, sizeof b, "%s.bias", pfx);
    const wl_tensor *tw = need(d, w), *tb = need(d, b); if (!tw || !tb) return -1;
    c->g = xdev_floats(tw->data, tw->numel); c->b = xdev_floats(tb->data, tb->numel); return 0;
}
static int cgn_of(const wl_dict *d, cgn *c, const char *conv, const char *norm, int cip) {
    return conv_pad(d, &c->c, conv, nullptr, cip, 0) || gn_of(d, c, norm) ? -1 : 0;
}
static int block_of(const wl_dict *d, ablock *B, const char *pfx, int cip) {
    char a[256], b[256];
    snprintf(a, sizeof a, "decoder.%s.first.weight", pfx); snprintf(b, sizeof b, "decoder.%s.norm_first", pfx);
    if (cgn_of(d, &B->first, a, b, cip)) return -1;
    snprintf(a, sizeof a, "decoder.%s.second.weight", pfx); snprintf(b, sizeof b, "decoder.%s.norm_second", pfx);
    if (cgn_of(d, &B->second, a, b, 0)) return -1;
    snprintf(a, sizeof a, "decoder.%s.skip.weight", pfx);
    B->has_skip = wl_get(d, a) != nullptr;
    return B->has_skip ? conv_pad(d, &B->skip, a, nullptr, cip, 0) : 0;
}
static int tconv_of(const wl_dict *d, xconv *c, const char *pfx) {
    char a[256], b[256]; snprintf(a, sizeof a, "decoder.%s.weight", pfx); snprintf(b, sizeof b, "decoder.%s.bias", pfx);
    const wl_tensor *w = need(d, a), *bb = need(d, b);
    if (!w || !bb || w->ndim != 5 || w->shape[2] != 2) return -1;
    return xtconv3_init(c, w->data, (int)w->shape[0], (int)w->shape[1], bb->data);
}

static void am_free(am_net *n) {
    if (!n) return;
    if (n->bb) dv_free(n->bb);
    cgn *cs[] = {&n->tok, &n->sk2, &n->sk1, &n->sk0, &n->nrm0};
    for (size_t i = 0; i < sizeof cs / sizeof *cs; i++) { xconv_free(&cs[i]->c); xfree_dev(cs[i]->g); xfree_dev(cs[i]->b); }
    ablock *bs[] = {&n->bottom, &n->b2, &n->b1, &n->b0, &n->refine};
    for (size_t i = 0; i < sizeof bs / sizeof *bs; i++) {
        cgn *q[] = {&bs[i]->first, &bs[i]->second};
        for (int j = 0; j < 2; j++) { xconv_free(&q[j]->c); xfree_dev(q[j]->g); xfree_dev(q[j]->b); }
        if (bs[i]->has_skip) xconv_free(&bs[i]->skip);
    }
    xconv_free(&n->up2); xconv_free(&n->up1); xconv_free(&n->up0); xconv_free(&n->nrm1); xfree_dev(n->band_w);
    float *lw[] = {n->lw0f, n->lw0s, n->lw0k, n->lwr1, n->lwr2, n->lzero, n->fuw, n->fub, n->fkw, n->mb[0].w1, n->mb[0].w2, n->mb[0].wk, n->mb[0].g1, n->mb[0].b1, n->mb[0].z, n->mb[1].w1, n->mb[1].w2, n->mb[1].wk, n->mb[1].g1, n->mb[1].b1, n->mb[1].z}; for (int i = 0; i < 21; i++) if (lw[i]) xfree_dev(lw[i]);
    free(n);
}

static am_net *am_load(const char *hf, const char *base_pt) {
    char p[1200]; wl_dict *d = wl_new(), *o;
    if (base_pt) {   /* the g256 training checkpoint: its teacher backbone (as dinovol_net's dv_load) */
        o = wl_load(base_pt, "teacher"); if (!o) o = wl_load(base_pt, "method.state.teacher");
        if (!o) { fprintf(stderr, "atlas-mini: %s: %s\n", base_pt, wl_error()); wl_free(d); return nullptr; }
        wl_overlay(d, o, ""); wl_free(o);
    } else {
        snprintf(p, sizeof p, "%s/base_backbone.safetensors", hf);
        if (!(o = wl_load(p, nullptr))) { fprintf(stderr, "atlas-mini: %s: %s\n", p, wl_error()); wl_free(d); return nullptr; }
        wl_overlay(d, o, wl_get(o, "cls_token") ? "backbone." : ""); wl_free(o);
    }
    snprintf(p, sizeof p, "%s/atlas-mini-h.safetensors", hf);
    if (!(o = wl_load(p, nullptr))) { fprintf(stderr, "atlas-mini: %s: %s\n", p, wl_error()); wl_free(d); return nullptr; }
    int nbb = 0; for (int i = 0; i < wl_count(o); i++) nbb += !strncmp(wl_at(o, i)->name, "backbone.", 9);
    const int rep = wl_overlay(d, o, ""); wl_free(o);
    if (rep != nbb) { fprintf(stderr, "atlas-mini: %d of the %d released backbone tensors replace a base tensor\n", rep, nbb); wl_free(d); return nullptr; }
    am_net *n = calloc(1, sizeof *n); int rc = 0;
    { const char *e = getenv("UFSM_AM_ATTN8"); dv_set_attn8(e ? atoi(e) : 0); }
    { const char *e = getenv("UFSM_AM_LTTUNE"); dv_gemm_tune(e ? atoi(e) : 0); }   /* UFSM_AM_LTTUNE=1: the fastest of cuBLASLt's top 16 per GEMM (C10: no gain, 14.6 vs 14.6 Mvox/s) */
    n->bb = dv_load_dict(d, p);
    if (!n->bb || dv_embed_dim(n->bb) != 480 || dv_patch(n->bb) != 8) { fprintf(stderr, "atlas-mini: backbone not the 480-wide patch-8 g256\n"); rc = -1; }
    rc = rc || cgn_of(d, &n->tok, "decoder.tokens.0.weight", "decoder.tokens.1", 0) || block_of(d, &n->bottom, "bottom", 0)
       || cgn_of(d, &n->sk2, "decoder.skip2.0.weight", "decoder.skip2.1", 0) || tconv_of(d, &n->up2, "up2") || block_of(d, &n->b2, "block2", 0)
       || cgn_of(d, &n->sk1, "decoder.skip1.0.weight", "decoder.skip1.1", 0) || tconv_of(d, &n->up1, "up1") || block_of(d, &n->b1, "block1", 0)
       || cgn_of(d, &n->sk0, "decoder.skip0.0.weight", "decoder.skip0.1", 0) || tconv_of(d, &n->up0, "up0")
       || block_of(d, &n->b0, "block0", 72)   /* 32 up + 32 skip + the CT (65) padded to 72 channels: the CT rides in an 8-channel unfold */
       || block_of(d, &n->refine, "refine", 0)
       || cgn_of(d, &n->nrm0, "decoder.normal.0.weight", "decoder.normal.1", 0) || conv_pad(d, &n->nrm1, "decoder.normal.3.weight", "decoder.normal.3.bias", 0, 8);
    if (!rc) {
        const wl_tensor *bw = need(d, "decoder.band.weight"), *bb = need(d, "decoder.band.bias");
        if (!bw || !bb || bw->numel != 32) rc = -1; else { n->band_w = xdev_floats(bw->data, 32); n->band_b = bb->data[0]; }
    }
    { const char *e = getenv("UFSM_AM_LP"); n->lp = e ? atoi(e) : 4; }   /* default MX-fp4 (7 GT boxes: F2 within -0.0013..+0.0017 of the fp16 port); 0 = xnet fp16 */
    { const char *e = getenv("UFSM_AM_GEMM8"); const int g8 = e ? atoi(e) : n->lp != 0; dv_set_gemm8(g8);   /* (the MX default: fp16 with UFSM_AM_LP=0) */
      if (g8) fprintf(stderr, "atlas-mini: ViT linears on cuBLASLt MXFP8 (UFSM_AM_GEMM8)\n"); }
    if (!rc && n->lp) {
        if (n->lp != 4 && n->lp != 8) { fprintf(stderr, "atlas-mini: UFSM_AM_LP 4 or 8\n"); rc = -1; }
        const wl_tensor *f = need(d, "decoder.block0.first.weight"), *k = need(d, "decoder.block0.skip.weight"), *s2 = need(d, "decoder.block0.second.weight"),
                        *r1 = need(d, "decoder.refine.first.weight"), *r2 = need(d, "decoder.refine.second.weight");
        if (!f || !k || !s2 || !r1 || !r2 || f->shape[1] != 65 || f->shape[0] != 32) rc = -1;
        else {
            float *wf = calloc((size_t)32 * 96 * 27, 4), *wk = calloc((size_t)32 * 96, 4), z[32] = {0};
            for (int o = 0; o < 32; o++) for (int i = 0; i < 65; i++) { memcpy(wf + ((size_t)o * 96 + i) * 27, f->data + ((size_t)o * 65 + i) * 27, 27 * 4); wk[o * 96 + i] = k->data[o * 65 + i]; }
            n->lw0f = xdev_floats(wf, (size_t)32 * 96 * 27); n->lw0k = xdev_floats(wk, 32 * 96); free(wf); free(wk);
            n->lw0s = xdev_floats(s2->data, s2->numel); n->lwr1 = xdev_floats(r1->data, r1->numel); n->lwr2 = xdev_floats(r2->data, r2->numel); n->lzero = xdev_floats(z, 32);
            nn_set_prec(n->lp == 4 ? 3 : 2);
            { const char *e = getenv("UFSM_AM_FUSEIN"); n->fusein = e ? atoi(e) : 1; }
            const wl_tensor *uw = need(d, "decoder.up0.weight"), *ub = need(d, "decoder.up0.bias"), *kw = need(d, "decoder.skip0.0.weight");
            if (n->fusein && uw && ub && kw && uw->shape[0] == 56 && uw->shape[1] == 32 && kw->numel == 1024) {
                float *t = malloc((size_t)8 * 56 * 32 * 4);   /* ConvTranspose3d [ci][co][kd][kh][kw] -> [octant kd kh kw][ci][co] */
                for (int ci = 0; ci < 56; ci++) for (int co = 0; co < 32; co++) for (int q = 0; q < 8; q++) t[((size_t)q * 56 + ci) * 32 + co] = uw->data[((size_t)ci * 32 + co) * 8 + q];
                n->fuw = xdev_floats(t, (size_t)8 * 56 * 32); n->fub = xdev_floats(ub->data, 32); n->fkw = xdev_floats(kw->data, 1024); free(t);
                fprintf(stderr, "atlas-mini: up0 + skip0 fused into the MX tail input (UFSM_AM_FUSEIN)\n");
            } else n->fusein = 0;
            { const char *e = getenv("UFSM_AM_MID"); n->mid = e ? atoi(e) : 3; }   /* bit 0 block1, bit 1 block2 (both gated 11-28) */
            for (int k = 0; k < 2; k++) {
                if (!(n->mid >> k & 1)) continue;
                char q[5][96]; const char *bn = k ? "block2" : "block1";
                snprintf(q[0], 96, "decoder.%s.first.weight", bn); snprintf(q[1], 96, "decoder.%s.second.weight", bn); snprintf(q[2], 96, "decoder.%s.skip.weight", bn);
                snprintf(q[3], 96, "decoder.%s.norm_first.weight", bn); snprintf(q[4], 96, "decoder.%s.norm_first.bias", bn);
                const wl_tensor *m1 = need(d, q[0]), *m2 = need(d, q[1]), *mk = need(d, q[2]), *g1 = need(d, q[3]), *b1 = need(d, q[4]);
                const int Cr = m1 ? (int)m1->shape[0] : 0, cg = Cr / 8, Cp = 8 * (cg + 1);
                if (!m1 || !m2 || !mk || !g1 || !b1 || Cr % 8 || m1->shape[1] != 2 * Cr || Cp % 32) { n->mid &= ~(1 << k); continue; }
#define PG(c) ((c) / cg * (cg + 1) + (c) % cg)
                float *w1 = calloc((size_t)Cp * 2 * Cp * 27, 4), *w2 = calloc((size_t)Cp * Cp * 27, 4), *wk = calloc((size_t)Cp * 2 * Cp, 4), *gg = calloc(Cp, 4), *gb = calloc(Cp, 4), *z = calloc(Cp, 4);
                for (int o = 0; o < Cr; o++) {
                    for (int i = 0; i < 2 * Cr; i++) { const int pi = i < Cr ? PG(i) : Cp + PG(i - Cr);
                        memcpy(w1 + ((size_t)PG(o) * 2 * Cp + pi) * 27, m1->data + ((size_t)o * 2 * Cr + i) * 27, 27 * 4); wk[(size_t)PG(o) * 2 * Cp + pi] = mk->data[(size_t)o * 2 * Cr + i]; }
                    for (int i = 0; i < Cr; i++) memcpy(w2 + ((size_t)PG(o) * Cp + PG(i)) * 27, m2->data + ((size_t)o * Cr + i) * 27, 27 * 4);
                    gg[PG(o)] = g1->data[o]; gb[PG(o)] = b1->data[o];
                }
#undef PG
                n->mb[k].w1 = xdev_floats(w1, (size_t)Cp * 2 * Cp * 27); n->mb[k].w2 = xdev_floats(w2, (size_t)Cp * Cp * 27); n->mb[k].wk = xdev_floats(wk, (size_t)Cp * 2 * Cp);
                n->mb[k].g1 = xdev_floats(gg, Cp); n->mb[k].b1 = xdev_floats(gb, Cp); n->mb[k].z = xdev_floats(z, Cp); n->mb[k].cg = cg;
                free(w1); free(w2); free(wk); free(gg); free(gb); free(z);
                fprintf(stderr, "atlas-mini: decoder %s on MX-fp%d, %d -> %d channels (UFSM_AM_MID)\n", bn, n->lp, Cr, Cp);
            }
            const char *se = getenv("UFSM_AM_STEM"); const int sb = se ? atoi(se) : n->lp;   /* the conv stem's full-res blocks: the same format unless set */
            dv_set_mx(sb); { const char *m = getenv("UFSM_AM_STEMS"); dv_set_mx_stages(m ? atoi(m) : 7); } { const char *m = getenv("UFSM_AM_STEMS8"); dv_set_mx8_stages(m ? atoi(m) : 4); }   /* (all three stages, the /4 one on MX-fp8: fp4 there put C2 at +0.0050) */
            if (sb) fprintf(stderr, "atlas-mini: conv-stem blocks on MX-fp%d (UFSM_AM_STEM, stages mask UFSM_AM_STEMS)\n", sb);
            fprintf(stderr, "atlas-mini: full-resolution decoder tail on MX-fp%d storage (UFSM_AM_LP)\n", n->lp);
        }
    }
    wl_free(d);
    if (rc || xnet_check("atlas-mini load")) { am_free(n); return nullptr; }
    return n;
}

/* conv -> GroupNorm(8) (+ res) -> SiLU, fresh output */
static xt cgn_fwd(const cgn *c, xt x, const xt *res) {
    xt y = xconv_fwd(&c->c, x, nullptr, XA_NONE);
    xgn(y, AM_G, c->g, c->b, 1e-5f, res, XA_SILU, y);
    return y;
}
static xt block_fwd(const ablock *B, xt x) {
    xt y = cgn_fwd(&B->first, x, nullptr);
    xt s = B->has_skip ? xconv_fwd(&B->skip, x, nullptr, XA_NONE) : x;
    xt z = cgn_fwd(&B->second, y, &s);
    xt_free(&y); if (B->has_skip) xt_free(&s);
    return z;
}
static xt skip_xt(const dv_net *bb, int k) {
    int e, c; const void *p = dv_skip(bb, k, &e, &c);
    return (xt){.p = (void *)p, .n = 1, .d = e, .h = e, .w = e, .c = c};
}
void am_in_mx(int bits, const void *u, const void *s, const void *ct, size_t S, void *y);   /* src/nn_atlasmini.cu */
void am_out_mx(int bits, const void *yq, size_t S, const float *g, const float *b, const float *m, const float *rs, const float *res, void *aq, float *af);
void am_out_head(int bits, const void *yq, size_t S, const float *g, const float *b, const float *m, const float *rs, const float *res, const float *w, float hb, float *o);
void am_gn_res_silu(const float *y, size_t S, int C, int G, const float *g, const float *b, const float *m, const float *r, const float *res, float *out);
void am_head(const float *a, size_t S, int C, const float *w, float b, float *o);
void am_zero(void *p, size_t bytes);
/* block0 + refine + band head at full resolution on the MX conv kernels (the trainer's level-0 fp4 / fp8 kernels, GN statistics in their
   epilogue, GN + SiLU of the input in their staging). u: up0 output, s: reduce(skip /1), ct: the standardised CT (fp16 NDHWC xnet) */
static int g_prof = -1; static double g_pt[16];   /* mgpu: debug. UFSM_AM_PROF=1: synchronised stage times (backbone, decoder /8../2, tail) */
static void prof_mark(int k) { static double t;   /* mgpu: debug */
    if (g_prof <= 0) return; xnet_sync(); nn_sync(); const double u = am_now(); if (k >= 0) g_pt[k] += u - t; t = u; }
void am_inpad(int bits, const void *u, const void *s, size_t S, int cg, void *y);
void am_gnfix(float *m, float *r, float eps, int cg);
void am_outpad(int bits, const void *yq, size_t S, int cg, const float *g, const float *b, const float *m, const float *rs, const float *res, void *o);
/* decoder block (block1, block2)[k] on the MX conv kernels: u = up output, s = skip output (fp16 8 cg ch) -> the block output (fp16 8 cg ch) */
static xt am_mid_lp(am_net *n, int k, const ablock *B, xt u, xt s) {
    const int T = u.d, bits = n->lp, cg = n->mb[k].cg, Cp = 8 * (cg + 1); const size_t S = (size_t)T * T * T;
    const shape5 x2c = {1, 2 * Cp, T, T, T}, x1c = {1, Cp, T, T, T};
    const size_t b2 = bits == 4 ? lp_mx4_bytes(1, 2 * Cp, S) : lp_mx8_bytes(1, 2 * Cp, S), b1 = bits == 4 ? lp_mx4_bytes(1, Cp, S) : lp_mx8_bytes(1, Cp, S);
    void *xm = xmalloc_dev(b2), *y1 = xmalloc_dev(b1), *y2 = xmalloc_dev(b1); float *skf = xmalloc_dev(S * Cp * 4), *st = xmalloc_dev(32 * 4);
    xt o = xt_new(1, T, T, T, 8 * cg);
    am_inpad(bits, u.p, s.p, S, cg, xm);
    xnet_sync();
    nn_set_storage(xm, b2, bits); nn_set_storage(y1, b1, bits); nn_set_storage(y2, b1, bits);
    float *m1 = st, *r1 = st + 8, *m2 = st + 16, *r2 = st + 24; int rc = 0; const int lid = 26 + 3 * k;
    nn_set_layer(lid); rc |= nn_conv3d_fwd_x((float *)xm, nullptr, nullptr, nullptr, 0, 0, x2c, n->mb[k].w1, n->mb[k].z, Cp, 3, 1, (float *)y1, AM_G, 1e-5f, m1, r1);
    nn_set_layer(lid + 2); rc |= nn_conv3d_fwd_x((float *)xm, nullptr, nullptr, nullptr, 0, 0, x2c, n->mb[k].wk, n->mb[k].z, Cp, 1, 1, skf, 0, 0.f, nullptr, nullptr);
    nn_sync(); am_gnfix(m1, r1, 1e-5f, cg); xnet_sync();
    nn_gn_t g1 = {n->mb[k].g1, n->mb[k].b1, m1, r1, AM_G};
    nn_set_layer(lid + 1); rc |= nn_conv3d_fwd_x((float *)y1, &g1, nullptr, nullptr, 0, 0, x1c, n->mb[k].w2, n->mb[k].z, Cp, 3, 1, (float *)y2, AM_G, 1e-5f, m2, r2);
    nn_sync(); am_gnfix(m2, r2, 1e-5f, cg);
    am_outpad(bits, y2, S, cg, B->second.g, B->second.b, m2, r2, skf, o.p);
    xnet_sync();
    nn_storage_forget(xm); nn_storage_forget(y1); nn_storage_forget(y2);
    xfree_dev(xm); xfree_dev(y1); xfree_dev(y2); xfree_dev(skf); xfree_dev(st);
    if (rc) { fprintf(stderr, "atlas-mini: an MX conv (decoder block) was not available\n"); abort(); }
    return o;
}
void am_in_mx2(int bits, const void *x2, const void *k0, const void *ct, int T, const float *uw, const float *ub, const float *kw, const float *gg, const float *gb, void *scratch, void *y);
/* u, s: the up0 / skip0 outputs, or (n->fusein) the /2 decoder output and the stem skip /1 (up0 + skip0 then fused into the input kernel) */
static int am_tail_lp(am_net *n, xt u, xt s, xt ct, float *band_dev) {
    const int T = ct.d, bits = n->lp, sdt = n->lp; const size_t S = (size_t)T * T * T;   /* nn storage codes: 4 MX-fp4, 8 MX-fp8 */
    const shape5 x96 = {1, 96, T, T, T}, x32 = {1, 32, T, T, T};
    float *skf = xmalloc_dev(S * 32 * 4), *a0 = xmalloc_dev(S * 32 * 4), *st = xmalloc_dev(4 * 16 * 4);   /* (st: 16 doubles + 16 floats for am_in_mx2) */
    const size_t b96 = bits == 4 ? lp_mx4_bytes(1, 96, S) : lp_mx8_bytes(1, 96, S), b32 = bits == 4 ? lp_mx4_bytes(1, 32, S) : lp_mx8_bytes(1, 32, S);
    void *xm = xmalloc_dev(b96), *y1 = xmalloc_dev(b32), *y2 = xmalloc_dev(b32);
    prof_mark(-1);
    if (n->fusein) am_in_mx2(bits, u.p, s.p, ct.p, T, n->fuw, n->fub, n->fkw, n->sk0.g, n->sk0.b, st, xm);   /* (st: scratch for the GN sums, rewritten below) */
    else am_in_mx(bits, u.p, s.p, ct.p, S, xm);
    xnet_sync();
    nn_set_storage(xm, b96, sdt); nn_set_storage(y1, b32, sdt); nn_set_storage(y2, b32, sdt);
    prof_mark(3);
    float *m1 = st, *r1 = st + 8, *m2 = st + 16, *r2 = st + 24; int rc = 0;
    const ablock *B = &n->b0, *R = &n->refine;
    nn_set_layer(0);   /* distinct layer ids: the fp4 kernels' prepared-weight memo keys */
    rc |= nn_conv3d_fwd_x((float *)xm, nullptr, nullptr, nullptr, 0, 0, x96, n->lw0f, n->lzero, 32, 3, 1, (float *)y1, AM_G, 1e-5f, m1, r1);
    nn_gn_t g1 = {B->first.g, B->first.b, m1, r1, AM_G};
    nn_set_layer(1);
    rc |= nn_conv3d_fwd_x((float *)y1, &g1, nullptr, nullptr, 0, 0, x32, n->lw0s, n->lzero, 32, 3, 1, (float *)y2, AM_G, 1e-5f, m2, r2);
    nn_set_layer(2);
    rc |= nn_conv3d_fwd_x((float *)xm, nullptr, nullptr, nullptr, 0, 0, x96, n->lw0k, n->lzero, 32, 1, 1, skf, 0, 0.f, nullptr, nullptr);
    nn_sync();
    prof_mark(4);
    nn_set_storage(xm, b32, sdt);   /* (xm reused: block0's output, 32 of its 96 channels) */
    am_out_mx(bits, y2, S, B->second.g, B->second.b, m2, r2, skf, xm, a0);   /* block0 out: MX rows + fp32 planes (the refine residual) */
    xnet_sync();
    prof_mark(5);
    nn_set_layer(3);
    rc |= nn_conv3d_fwd_x((float *)xm, nullptr, nullptr, nullptr, 0, 0, x32, n->lwr1, n->lzero, 32, 3, 1, (float *)y1, AM_G, 1e-5f, m1, r1);
    nn_gn_t g2 = {R->first.g, R->first.b, m1, r1, AM_G};
    nn_set_layer(4);
    rc |= nn_conv3d_fwd_x((float *)y1, &g2, nullptr, nullptr, 0, 0, x32, n->lwr2, n->lzero, 32, 3, 1, (float *)y2, AM_G, 1e-5f, m2, r2);
    nn_sync();
    prof_mark(6);
    am_out_head(bits, y2, S, R->second.g, R->second.b, m2, r2, a0, n->band_w, n->band_b, band_dev);
    prof_mark(7);
    nn_storage_forget(xm); nn_storage_forget(y1); nn_storage_forget(y2);
    xfree_dev(skf); xfree_dev(a0); xfree_dev(st); xfree_dev(xm); xfree_dev(y1); xfree_dev(y2);
    if (rc) { fprintf(stderr, "atlas-mini: an MX conv was not available\n"); return -1; }
    return xnet_check("atlas-mini MX tail");
}
/* one window: u8 [T][T][T] on the device -> band logits [T^3] fp32 (device) and, with nrm_dev, the unit normals [3][T^3] fp32 (device) */
static int am_forward(am_net *n, const uint8_t *u8_dev, int T, float mean, float sd, float *band_dev, float *nrm_dev) {
    if (g_prof < 0) g_prof = getenv("UFSM_AM_PROF") ? atoi(getenv("UFSM_AM_PROF")) : 0;
    prof_mark(-1);
    if (dv_forward_norm(n->bb, u8_dev, T, -1e30f, 1e30f, mean, sd)) return -1;
    prof_mark(0);
    const int e = T / 8;
    xt tok = {.p = (void *)dv_tokens(n->bb), .n = 1, .d = e, .h = e, .w = e, .c = 480};
    xt a = cgn_fwd(&n->tok, tok, nullptr), x = block_fwd(&n->bottom, a); xt_free(&a);
    if (g_prof > 1) prof_mark(8);
    const ablock *bl[3] = {&n->b2, &n->b1, &n->b0}; const xconv *up[3] = {&n->up2, &n->up1, &n->up0}; const cgn *sk[3] = {&n->sk2, &n->sk1, &n->sk0};
    for (int l = 0; l < 3; l++) {
        if (l == 2 && n->fusein && n->lp && !nrm_dev && !getenv("UFSM_AM_NOTAIL") && x.c == 56 && x.d * 2 == T && T % 128 == 0 && skip_xt(n->bb, 0).c == 32) {   /* up0 + skip0 inside the MX tail's input kernel */
            prof_mark(g_prof > 1 ? 11 : 1);
            const float lo = -1e30f, hi = 1e30f, sa = 1.f / sd, sb = -mean / sd;
            xt ct = xinput_u8(u8_dev, 1, T, T, T, &lo, &hi, &sa, &sb);
            const int r = am_tail_lp(n, x, skip_xt(n->bb, 0), ct, band_dev); xt_free(&ct); xt_free(&x);
            prof_mark(2); return r;
        }
        xt u = xconv_fwd(up[l], x, nullptr, XA_NONE); xt_free(&x);
        xt s = cgn_fwd(sk[l], skip_xt(n->bb, 2 - l), nullptr);
        if (l == 2) prof_mark(g_prof > 1 ? 11 : 1);
        if (l == 2 && n->lp && !nrm_dev && !getenv("UFSM_AM_NOTAIL")) {   /* the MX tail (the normal head stays on the xnet path) */
            const float lo = -1e30f, hi = 1e30f, sa = 1.f / sd, sb = -mean / sd;
            xt ct = xinput_u8(u8_dev, 1, T, T, T, &lo, &hi, &sa, &sb);
            const int r = am_tail_lp(n, u, s, ct, band_dev); xt_free(&ct); xt_free(&u); xt_free(&s);
            prof_mark(2); return r;
        }
        if (l < 2 && (n->mid >> (1 - l) & 1) && !nrm_dev && u.c == 8 * n->mb[1 - l].cg && s.c == u.c) {   /* (l 0: block2 = mb[1], l 1: block1 = mb[0]) */
            x = am_mid_lp(n, 1 - l, bl[l], u, s); xt_free(&u); xt_free(&s); if (g_prof > 1) prof_mark(9 + l); continue; }
        xt c = xconcat(u, s); xt_free(&u); xt_free(&s);
        if (l == 2) {   /* ++ the standardised CT (channel 0 of an 8-channel unfold; the padded weights of channels 65..71 are zero) */
            const float lo = -1e30f, hi = 1e30f, sa = 1.f / sd, sb = -mean / sd;
            xt ct = xinput_u8(u8_dev, 1, T, T, T, &lo, &hi, &sa, &sb), ct8 = xunfold(ct, 1, 0); xt_free(&ct);
            xt c2 = xconcat(c, ct8); xt_free(&c); xt_free(&ct8); c = c2;
        }
        x = block_fwd(bl[l], c); xt_free(&c);
        if (g_prof > 1 && l < 2) prof_mark(9 + l);
    }
    xt r = block_fwd(&n->refine, x); xt_free(&x);
    xhead(r, n->band_w, n->band_b, band_dev);
    prof_mark(2);
    if (nrm_dev) {
        xt h = cgn_fwd(&n->nrm0, r, nullptr), v = xconv_fwd(&n->nrm1, h, nullptr, XA_NONE); xt_free(&h);
        const size_t nv = (size_t)T * T * T; uint16_t *hb = malloc(nv * 16); float *f = malloc(nv * 12);
        xd2h(hb, v.p, nv * 16); xt_free(&v);
        for (size_t i = 0; i < nv; i++) {
            float q[3]; for (int k = 0; k < 3; k++) { const uint16_t b = hb[i * 8 + k]; const int s = b >> 15, ex = (b >> 10) & 31, m = b & 1023;
                q[k] = (s ? -1.f : 1.f) * (ex ? ldexpf(1.f + m / 1024.f, ex - 15) : ldexpf(m / 1024.f, -14)); }
            const float nn = fmaxf(sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]), 1e-6f);
            for (int k = 0; k < 3; k++) f[k * nv + i] = q[k] / nn;
        }
        xh2d(nrm_dev, f, nv * 12); free(hb); free(f);
    }
    xt_free(&r);
    return xnet_check("atlas-mini forward");
}

/* standardise(): mean and unbiased std (clamped to >= 1) of a window */
static void win_stats(const uint8_t *u, size_t nv, float *mean, float *sd, int *any) {
    uint64_t h[256] = {0}; for (size_t i = 0; i < nv; i++) h[u[i]]++;
    double s = 0, q = 0; for (int v = 0; v < 256; v++) { s += (double)v * h[v]; q += (double)v * v * h[v]; }
    const double m = s / nv, var = (q - nv * m * m) / (nv - 1);
    *mean = (float)m; *sd = (float)fmax(sqrt(fmax(var, 0)), 1.0); *any = h[0] != nv;
}

static int nstarts(int n, int *st) {   /* run_pred.py starts(): 0, 96, ..., and n - 128 last */
    int k = 0; for (int s = 0; s + AM_W <= n; s += AM_S) st[k++] = s;
    if (st[k - 1] != n - AM_W) st[k++] = n - AM_W;
    return k;
}
static float rampw(int i) { const float d = fminf(i + 0.5f, AM_W - i - 0.5f); return fminf(1.f, d / AM_RAMP); }

/* the whole tiling over a host u8 volume [Z][Y][X] (each side >= 128); emits each finished plane z (uint8 probability, Y X) through
   put(ctx, z, plane) in increasing z. Accumulates in a ring of 256 planes (a window spans 128, consecutive starts differ by <= 96). */
typedef int (*am_put)(void *ctx, int z, const uint8_t *plane);
void am_gather(const uint8_t *vol, int Y, int X, int z0, int y0, int x0, uint8_t *tile);   /* src/nn_atlasmini.cu */
void am_blend(float *acc, int ring, int Y, int X, int z0, int y0, int x0, const float *band);
void am_finish(float *plane, float wz, const float *wy, const float *wx, int Y, int X, uint8_t *out);
void am_zero(void *p, size_t bytes);
void am_d2d(void *dst, const void *src, size_t bytes);
/* standardise() of the window at (z0, y0, x0) of the host volume, from its histogram */
static void win_stats_at(const uint8_t *vol, int Y, int X, int z0, int y0, int x0, float *mean, float *sd, int *any) {
    uint64_t h[256] = {0};
    for (int z = 0; z < AM_W; z++) for (int y = 0; y < AM_W; y++) { const uint8_t *r = vol + ((size_t)(z0 + z) * Y + y0 + y) * X + x0; for (int x = 0; x < AM_W; x++) h[r[x]]++; }
    const double nv = (double)AM_W * AM_W * AM_W; double s = 0, q = 0; for (int v = 0; v < 256; v++) { s += (double)v * h[v]; q += (double)v * v * h[v]; }
    const double m = s / nv, var = (q - nv * m * m) / (nv - 1);
    *mean = (float)m; *sd = (float)fmax(sqrt(fmax(var, 0)), 1.0); *any = h[0] != (uint64_t)nv;
}
static int am_volume(am_net *n, const uint8_t *vol, int Z, int Y, int X, am_put put, void *ctx, int *nrun, int *nskip) {
    int sz[256], sy[256], sx[256]; if (Z < AM_W || Y < AM_W || X < AM_W || Z > 96 * 250 || Y > 96 * 250 || X > 96 * 250) { fprintf(stderr, "atlas-mini: volume %dx%dx%d (each side 128..24000)\n", Z, Y, X); return -1; }
    const int nz = nstarts(Z, sz), ny = nstarts(Y, sy), nx = nstarts(X, sx);
    float *wy = calloc((size_t)Y, 4), *wx = calloc((size_t)X, 4), *wz = calloc((size_t)Z, 4);   /* sum of ramp weights per axis: the 3-D sum is their product */
    for (int i = 0; i < nz; i++) for (int k = 0; k < AM_W; k++) wz[sz[i] + k] += rampw(k);
    for (int i = 0; i < ny; i++) for (int k = 0; k < AM_W; k++) wy[sy[i] + k] += rampw(k);
    for (int i = 0; i < nx; i++) for (int k = 0; k < AM_W; k++) wx[sx[i] + k] += rampw(k);
    /* device: the CT region (a sliding window of RING z planes from zbase), the accumulator ring, a window, its logits, one output plane */
    enum { RING = 256 }; const size_t P = (size_t)Y * X, nv = (size_t)AM_W * AM_W * AM_W;
    uint8_t *vd = xmalloc_dev(RING * P), *ud = xmalloc_dev(nv), *od = xmalloc_dev(P), *plane = malloc(P);
    float *acc = xmalloc_dev(RING * P * 4), *bd = xmalloc_dev(nv * 4), *wyd = xdev_floats(wy, (size_t)Y), *wxd = xdev_floats(wx, (size_t)X);
    am_zero(acc, RING * P * 4);
    int rc = plane ? 0 : -1, zdone = 0, zup = 0, zbase = 0;
    for (int iz = 0; iz < nz && !rc; iz++) {
        if (sz[iz] + AM_W - zbase > RING) {   /* slide: planes [sz, zup) to the front (shift > 128 >= their count: no overlap) */
            am_d2d(vd, vd + (size_t)(sz[iz] - zbase) * P, (size_t)(zup - sz[iz]) * P); zbase = sz[iz]; }
        for (; zup < sz[iz] + AM_W; zup++) xh2d(vd + (size_t)(zup - zbase) * P, vol + (size_t)zup * P, P);
        for (int iy = 0; iy < ny && !rc; iy++) for (int ix = 0; ix < nx && !rc; ix++) {
            const int z0 = sz[iz], y0 = sy[iy], x0 = sx[ix];
            float mean, sd; int any; win_stats_at(vol, Y, X, z0, y0, x0, &mean, &sd, &any);
            if (!any) { (*nskip)++; continue; }   /* p = 0: adds nothing to the weighted sum */
            am_gather(vd + (size_t)(z0 - zbase) * P, Y, X, 0, y0, x0, ud);
            if ((rc = am_forward(n, ud, AM_W, mean, sd, bd, nullptr))) break;
            am_blend(acc, RING, Y, X, z0, y0, x0, bd); (*nrun)++;
        }
        const int zfin = iz + 1 < nz ? sz[iz + 1] : Z;   /* planes below the next start are final */
        for (; zdone < zfin && !rc; zdone++) {
            am_finish(acc + (size_t)(zdone % RING) * P, wz[zdone], wyd, wxd, Y, X, od);
            xd2h(plane, od, P);
            rc = put(ctx, zdone, plane);
        }
    }
    if (!rc) rc = xnet_check("atlas-mini blend");
    free(wz); free(wy); free(wx); free(plane); xfree_dev(vd); xfree_dev(ud); xfree_dev(od); xfree_dev(acc); xfree_dev(bd); xfree_dev(wyd); xfree_dev(wxd);
    return rc;
}

typedef struct { FILE *f; int strip, Z, Y, X; } raw_ctx;
static int raw_put(void *v, int z, const uint8_t *plane) {
    raw_ctx *c = v; if (z < c->strip || z >= c->Z - c->strip) return 0;
    for (int y = c->strip; y < c->Y - c->strip; y++)
        if (fwrite(plane + (size_t)y * c->X + c->strip, 1, (size_t)(c->X - 2 * c->strip), c->f) != (size_t)(c->X - 2 * c->strip)) return -1;
    return 0;
}

/* zarr mode: planes of the read region; the cover [c0, c1) is written as whole 128^3 shards one z row of shards at a time */
typedef struct { z3w *w; int64_t r0[3], rn[3], c0[3], c1[3]; uint8_t *rows; int nth; int64_t shards; } zctx;
static int z_put(void *v, int z, const uint8_t *plane) {
    zctx *c = v; const int64_t gz = c->r0[0] + z;
    if (gz < c->c0[0] || gz >= c->c1[0]) return 0;
    const int64_t cy = c->c1[1] - c->c0[1], cx = c->c1[2] - c->c0[2], k = (gz - c->c0[0]) % 128;
    for (int64_t y = 0; y < cy; y++) memcpy(c->rows + ((size_t)k * cy + y) * cx, plane + (size_t)(c->c0[1] - c->r0[1] + y) * c->rn[2] + (c->c0[2] - c->r0[2]), (size_t)cx);
    if (k != 127 && gz != c->c1[0] - 1) return 0;
    const int64_t kz = k + 1; uint8_t *buf = malloc(128 * 128 * 128); int rc = 0;
    for (int64_t sy = 0; sy * 128 < cy && !rc; sy++) for (int64_t sx = 0; sx * 128 < cx && !rc; sx++) {   /* (the array's last shards: partial) */
        const int64_t ny = cy - sy * 128 < 128 ? cy - sy * 128 : 128, nx = cx - sx * 128 < 128 ? cx - sx * 128 : 128;
        memset(buf, 0, 128 * 128 * 128);
        for (int64_t zz = 0; zz < kz; zz++) for (int64_t y = 0; y < ny; y++) memcpy(buf + (zz * 128 + y) * 128, c->rows + ((size_t)zz * cy + sy * 128 + y) * cx + sx * 128, (size_t)nx);
        rc = z3w_write_shard(c->w, (gz - k) / 128, c->c0[1] / 128 + sy, c->c0[2] / 128 + sx, buf, c->nth); c->shards++;
    }
    free(buf);
    if (rc) fprintf(stderr, "atlas-mini: %s\n", z3w_error());
    return rc;
}

static int copy_file(const char *a, const char *b) {
    FILE *f = fopen(a, "rb"); if (!f) return -1; FILE *g = fopen(b, "wb"); if (!g) { fclose(f); return -1; }
    char buf[65536]; size_t k; int rc = 0; while ((k = fread(buf, 1, sizeof buf, f)) > 0) if (fwrite(buf, 1, k, g) != k) rc = -1;
    fclose(f); if (fclose(g)) rc = -1; return rc;
}

int cmd_atlas_mini(int argc, char **argv) {
    const char *hf = opt(argc, argv, "--hf", nullptr), *raw = opt(argc, argv, "--raw-in", nullptr);
    if (!hf || (!raw && (argc < 5 || argv[2][0] == '-'))) {
        fprintf(stderr, "usage: ufsm atlas-mini ROOT KEY OUTARR --hf DIR --box z,y,x,nz,ny,nx [--margin 32] [--cache D] [--gpu 0] [--threads 8]\n"
                        "       ufsm atlas-mini --hf DIR --raw-in IN.u8 --shape Z,Y,X --raw-out OUT.u8 [--strip 32]\n"
                        "       ufsm atlas-mini --hf DIR --raw-in TILE.u8 --tile-out DIR        (one 128^3 window: band.f32, normal.f32)\n"
                        "  atlas-mini-h (CC BY-NC 4.0, research use) band probability, uint8; DIR: base_backbone.safetensors + atlas-mini-h.safetensors\n"
                        "  [--base PT]: the base backbone from the g256 checkpoint instead\n");
        return 2;
    }
    if (xnet_init(opt_atoi("--gpu", opt(argc, argv, "--gpu", "0")))) return 1;
    if ((!getenv("UFSM_AM_LP") || atoi(getenv("UFSM_AM_LP"))) && nn_init(opt_atoi("--gpu", opt(argc, argv, "--gpu", "0")))) return 1;
    double t0 = am_now();
    am_net *n = am_load(hf, opt(argc, argv, "--base", nullptr)); if (!n) return 1;
    fprintf(stderr, "atlas-mini: model loaded in %.1f s\n", am_now() - t0);
    int rc = 0, nrun = 0, nskip = 0; const int nth = ufsm_threads(opt_atoi("--threads", opt(argc, argv, "--threads", "0")), 8);
    if (raw && opt(argc, argv, "--tile-out", nullptr)) {
        const char *od = opt(argc, argv, "--tile-out", nullptr); const size_t nv = (size_t)AM_W * AM_W * AM_W;
        uint8_t *u = malloc(nv); FILE *f = fopen(raw, "rb");
        if (!f || fread(u, 1, nv, f) != nv) { fprintf(stderr, "atlas-mini: %s: need %zu bytes\n", raw, nv); return 1; }
        fclose(f); mkdir(od, 0755);
        float mean, sd; int any; win_stats(u, nv, &mean, &sd, &any);
        uint8_t *ud = xmalloc_dev(nv); float *bd = xmalloc_dev(nv * 4), *nd = xmalloc_dev(nv * 12), *h = malloc(nv * 12); xh2d(ud, u, nv);
        if (n->lp) am_zero(nd, nv * 12);   /* UFSM_AM_LP: the band on the MX tail, no normals */
        if (!(rc = am_forward(n, ud, AM_W, mean, sd, bd, n->lp ? nullptr : nd))) {
            char p[1200];
            xd2h(h, bd, nv * 4); snprintf(p, sizeof p, "%s/band.f32", od); f = fopen(p, "wb"); rc |= !f || fwrite(h, 4, nv, f) != nv; if (f) fclose(f);
            xd2h(h, nd, nv * 12); snprintf(p, sizeof p, "%s/normal.f32", od); f = fopen(p, "wb"); rc |= !f || fwrite(h, 4, 3 * nv, f) != 3 * nv; if (f) fclose(f);
        }
        fprintf(stderr, "atlas-mini: tile mean %.3f std %.3f\n", mean, sd);
        am_free(n); return rc ? 1 : 0;
    }
    if (raw) {
        int Z, Y, X; const char *sh = opt(argc, argv, "--shape", nullptr), *out = opt(argc, argv, "--raw-out", nullptr);
        if (!sh || !out || sscanf(sh, "%d,%d,%d", &Z, &Y, &X) != 3) { fprintf(stderr, "atlas-mini: --raw-in needs --shape Z,Y,X and --raw-out\n"); return 2; }
        const size_t nb = (size_t)Z * Y * X; uint8_t *v = malloc(nb); FILE *f = fopen(raw, "rb");
        if (!v || !f || fread(v, 1, nb, f) != nb) { fprintf(stderr, "atlas-mini: %s: need %zu bytes\n", raw, nb); return 1; }
        fclose(f);
        raw_ctx c = {.f = fopen(out, "wb"), .strip = opt_atoi("--strip", opt(argc, argv, "--strip", "0")), .Z = Z, .Y = Y, .X = X};
        if (!c.f || 2 * c.strip >= Z || 2 * c.strip >= Y || 2 * c.strip >= X) { fprintf(stderr, "atlas-mini: cannot write %s (or --strip too large)\n", out); return 1; }
        const size_t ol = strlen(out);
        if (ol > 4 && !strcmp(out + ol - 4, ".npy")) {   /* a .npy (uint8, C order) for atlas-rvscore --prob */
            char h[256]; int k = snprintf(h, sizeof h, "{'descr': '|u1', 'fortran_order': False, 'shape': (%d, %d, %d), }", Z - 2 * c.strip, Y - 2 * c.strip, X - 2 * c.strip);
            while ((10 + k + 1) % 64) h[k++] = ' ';
            h[k++] = '\n'; const uint16_t hl = (uint16_t)k;
            fwrite("\x93NUMPY\x01\x00", 1, 8, c.f); fwrite(&hl, 2, 1, c.f); fwrite(h, 1, (size_t)k, c.f);
        }
        t0 = am_now(); rc = am_volume(n, v, Z, Y, X, raw_put, &c, &nrun, &nskip);
        if (fclose(c.f)) rc = -1;
        const double dt = am_now() - t0;
        fprintf(stderr, "atlas-mini: %dx%dx%d, %d windows run, %d empty, %.1f s, %.2f Mvox/s\n", Z, Y, X, nrun, nskip, dt, nb / dt / 1e6);
        if (g_prof > 1) fprintf(stderr, "atlas-mini: decoder ms per window: tokens + bottom %.1f, /4 level %.1f, /2 level %.1f, up0 + skip0 %.1f\n", 1e3 * g_pt[8] / nrun, 1e3 * g_pt[9] / nrun, 1e3 * g_pt[10] / nrun, 1e3 * g_pt[11] / nrun);
        if (g_prof > 0) dv_prof_report(nrun);
        if (g_prof > 0) fprintf(stderr, "atlas-mini: per window ms: backbone %.1f, decoder /8../2 %.1f, full-res tail %.1f (MX: in %.1f, block0 convs %.1f, block0 out %.1f, refine convs %.1f, out + head %.1f)\n", 1e3 * g_pt[0] / nrun, 1e3 * g_pt[1] / nrun, 1e3 * g_pt[2] / nrun, 1e3 * g_pt[3] / nrun, 1e3 * g_pt[4] / nrun, 1e3 * g_pt[5] / nrun, 1e3 * g_pt[6] / nrun, 1e3 * g_pt[7] / nrun);
        free(v); am_free(n); return rc ? 1 : 0;
    }
    const char *root = argv[2], *key = argv[3], *oarr = argv[4], *box = opt(argc, argv, "--box", nullptr);
    long long b[6]; const int M = opt_atoi("--margin", opt(argc, argv, "--margin", "32"));
    if (!box || sscanf(box, "%lld,%lld,%lld,%lld,%lld,%lld", b, b + 1, b + 2, b + 3, b + 4, b + 5) != 6 || b[3] < 1 || b[4] < 1 || b[5] < 1 || M < 0) {
        fprintf(stderr, "atlas-mini: need --box z,y,x,nz,ny,nx\n"); return 2; }
    store *st = store_open(root); z3 *ct = st ? z3_open(st, key, opt(argc, argv, "--cache", nullptr)) : nullptr;
    if (!ct) { fprintf(stderr, "atlas-mini: cannot open %s %s: %s\n", root, key, z3_error()); return 1; }
    const int64_t *S = z3_meta_of(ct)->shape;
    zctx c = {.nth = nth};
    for (int a = 0; a < 3; a++) {
        if (b[a] < 0 || b[a] + b[a + 3] > S[a]) { fprintf(stderr, "atlas-mini: box outside the array (%lld %lld %lld)\n", (long long)S[0], (long long)S[1], (long long)S[2]); return 2; }
        c.c0[a] = b[a] / 128 * 128; c.c1[a] = (b[a] + b[a + 3] + 127) / 128 * 128; if (c.c1[a] > S[a]) c.c1[a] = S[a];
        c.r0[a] = c.c0[a] - M > 0 ? c.c0[a] - M : 0; int64_t r1 = c.c1[a] + M < S[a] ? c.c1[a] + M : S[a];
        if (r1 - c.r0[a] < AM_W) { if (S[a] < AM_W) { fprintf(stderr, "atlas-mini: array side %lld < 128\n", (long long)S[a]); return 2; }
            r1 = c.r0[a] + AM_W; if (r1 > S[a]) { r1 = S[a]; c.r0[a] = r1 - AM_W; } }
        c.rn[a] = r1 - c.r0[a];
    }
    const size_t nb = (size_t)c.rn[0] * c.rn[1] * c.rn[2]; uint8_t *v = malloc(nb);
    t0 = am_now();
    if (!v || z3_read(ct, c.r0, c.rn, v, nth)) { fprintf(stderr, "atlas-mini: CT read: %s\n", z3_error()); return 1; }
    fprintf(stderr, "atlas-mini: CT %lldx%lldx%lld at %lld,%lld,%lld read in %.1f s\n", (long long)c.rn[0], (long long)c.rn[1], (long long)c.rn[2],
            (long long)c.r0[0], (long long)c.r0[1], (long long)c.r0[2], am_now() - t0);
    c.w = z3w_create(oarr, S, 128, 0.f, 0, "{\"ufsm\":{\"model\":\"atlas-mini-h 2d915385\",\"values\":\"band probability x 255\"}}");
    if (!c.w) { fprintf(stderr, "atlas-mini: %s\n", z3w_error()); return 1; }
    {   /* the group's zarr.json (its scales) beside OUTARR, from the CT group, when missing (after z3w_create made the directories) */
        char g[1200], gj[1300], src[2600]; snprintf(g, sizeof g, "%s", oarr); char *sl = strrchr(g, '/');
        if (sl) { *sl = 0; snprintf(gj, sizeof gj, "%s/zarr.json", g); struct stat sb;
            char kg[1200]; snprintf(kg, sizeof kg, "%s", key); char *ks = strrchr(kg, '/');
            if (stat(gj, &sb) && ks && store_is_local(st)) { *ks = 0; snprintf(src, sizeof src, "%s/%s/zarr.json", store_root(st), kg);
                if (copy_file(src, gj)) fprintf(stderr, "atlas-mini: no group zarr.json copied from %s\n", src); } }
    }
    c.rows = malloc((size_t)128 * (c.c1[1] - c.c0[1]) * (c.c1[2] - c.c0[2]));
    t0 = am_now();
    rc = am_volume(n, v, (int)c.rn[0], (int)c.rn[1], (int)c.rn[2], z_put, &c, &nrun, &nskip);
    if (z3w_close(c.w)) rc = -1;
    const double dt = am_now() - t0, cv = (double)(c.c1[0] - c.c0[0]) * (c.c1[1] - c.c0[1]) * (c.c1[2] - c.c0[2]);
    fprintf(stderr, "atlas-mini: cover %lld,%lld,%lld +%lldx%lldx%lld: %d windows run, %d empty, %lld shards, %.1f s, %.2f Mvox/s (cover)\n",
            (long long)c.c0[0], (long long)c.c0[1], (long long)c.c0[2], (long long)(c.c1[0] - c.c0[0]), (long long)(c.c1[1] - c.c0[1]),
            (long long)(c.c1[2] - c.c0[2]), nrun, nskip, (long long)c.shards, dt, cv / dt / 1e6);
    free(v); free(c.rows); z3_close(ct); am_free(n);
    return rc ? 1 : 0;
}
