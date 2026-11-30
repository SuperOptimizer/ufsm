/* dinovol network (src/dinovol.h): weights from the torch zip checkpoint (teacher branch), the tile forward and the dense head. */
#include "dinovol.h"
#include "wload.h"
#include "xnet.h"
#include "nn.h"
#include "nn_lp.h"
#include "attn.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DV_E = 480, DV_H = 10, DV_HD = 48, DV_PRE = 5, DV_MAXBLK = 32, DV_MAXST = 8, DV_PATCH = 8, DV_HCHUNK = 131072 };

typedef struct { xconv c; float *w, *b; } cln;   /* conv + channel LayerNorm (eps 1e-5) */
typedef struct { cln c1, c2, sk; int has_sk, stride, stage; float *w1f, *w2f; } bblock;   /* w1f / w2f: fp32 conv weights for the MX path (dv_set_mx; w1f only of stride-1 C -> C blocks) */
typedef struct { float *ln1w, *ln1b, *ln2w, *ln2b, *mix, *qn, *kn; xconv qkv, proj, fc1, fc2; } vblock;   /* qn / kn: QK-norm weights [48] or nullptr */

struct dv_net {
    cln stem; bblock bb[DV_MAXST * 4]; int nbb, stage_end[DV_MAXST], nstage, stage_ch[DV_MAXST]; xconv fproj;
    void *prefix;                              /* fp16 [5][480]: cls, 4 registers */
    void *clsn;                                /* fp16 [480]: the last forward's normed CLS token (x_norm_clstoken) */
    vblock vb[DV_MAXBLK]; int depth; float *nw, *nb;
    int F;                                     /* SwiGLU hidden (3456) */
    int E, H;                                  /* embedding width (480; 288 for dinovol_ps8_9.6um), heads of 48 */
    /* dense head */
    xconv ref1;   /* the grouped 3^3 refine as a dense conv with block-diagonal weights (zeros add exactly 0) */
    xconv fpn_in, lat, ref2, mlp0, mlp2, shortcut, proj; float *refw, *refb, *fnw, *fnb, *skw[3], *skb[3], *tw, *tb; int fpn, hid, nd, ni;
    /* tile state */
    int T; xt tok, sk[3], fpng; void *X;
    struct dv_ft *ft;                          /* fine-tuning (dv_ft_init / dv_ft_load), nullptr: inference only */
};
/* the trainable last K blocks: at_block parameters (fp32, flat), workspace and the kept forward of the last training tile */
typedef struct dv_ft {
    int K, train; at_dims d; at_bp bp[DV_MAXBLK]; size_t np; float *P, *G;
    void *ws; long wsT; at_ws w;                 /* one workspace (the backward recomputes each block's internals) */
    float *xs[DV_MAXBLK + 1]; long xsN;          /* block inputs xs[0..K-1], the last block's output xs[K] */
    float *tok32, *lm, *lr, *gy, *dgs; long N;   /* fp32 final-LN rows, their mean / rstd, the backward's running gradient, frozen-LN scratch */
} dv_ft;
static void ft_free(dv_ft *F);

static const wl_tensor *need(const wl_dict *d, const char *name) {
    const wl_tensor *t = wl_get(d, name);
    if (!t) fprintf(stderr, "dinovol: tensor %s missing\n", name);
    return t;
}
static float *devf(const wl_dict *d, const char *name) { const wl_tensor *t = need(d, name); return t ? xdev_floats(t->data, t->numel) : nullptr; }
static int conv_of(const wl_dict *d, xconv *c, const char *wname, const char *bname, int stride, int pad, const float *scale, const float *bias_override) {
    const wl_tensor *w = need(d, wname); if (!w) return -1;
    const int co = (int)w->shape[0], ci = (int)w->shape[1], k = w->ndim == 5 ? (int)w->shape[2] : 1;
    const float *bias = bias_override;
    if (!bias && bname) { const wl_tensor *b = need(d, bname); if (!b) return -1; bias = b->data; }
    return xconv_init(c, w->data, co, ci, k, k, k, stride, stride, stride, pad, pad, pad, scale, bias);
}
/* a linear layer with its rows scaled (layer scale gamma folded into the fp16 weights) and the given bias */
static int conv_scaled(const wl_dict *d, xconv *c, const char *wname, const float *gamma, const float *bias) {
    const wl_tensor *w = need(d, wname); if (!w) return -1;
    const int co = (int)w->shape[0], ci = (int)w->shape[1]; float *ws = malloc((size_t)co * ci * 4);
    for (int o = 0; o < co; o++) for (int i = 0; i < ci; i++) ws[(size_t)o * ci + i] = gamma[o] * w->data[(size_t)o * ci + i];
    const int rc = xconv_init(c, ws, co, ci, 1, 1, 1, 1, 1, 1, 0, 0, 0, nullptr, bias); free(ws); return rc;
}
static int cln_of(const wl_dict *d, cln *c, const char *pfx, int stride, int k, int has_bias) {
    char wn[256], bn[256], nw[256], nb[256];
    snprintf(wn, sizeof wn, "%s.conv.weight", pfx); snprintf(bn, sizeof bn, "%s.conv.bias", pfx);
    snprintf(nw, sizeof nw, "%s.norm.weight", pfx); snprintf(nb, sizeof nb, "%s.norm.bias", pfx);
    if (conv_of(d, &c->c, wn, has_bias ? bn : nullptr, stride, k / 2, nullptr, nullptr)) return -1;
    c->w = devf(d, nw); c->b = devf(d, nb);
    return c->w && c->b ? 0 : -1;
}

dv_net *dv_load(const char *ckpt) {
    wl_dict *d = wl_load(ckpt, "teacher");   /* slim teacher files; the dinovol-refactor training checkpoints (g256_compassrope_qknorm) keep it deeper */
    if (!d) d = wl_load(ckpt, "method.state.teacher");
    if (!d) { fprintf(stderr, "dinovol: %s: %s\n", ckpt, wl_error()); return nullptr; }
    dv_net *n = dv_load_dict(d, ckpt);
    wl_free(d);
    return n;
}
dv_net *dv_load_dict(const wl_dict *d, const char *ckpt) {
    dv_net *n = calloc(1, sizeof *n); int rc = 0;
    const int head = wl_get(d, "dense_head.fpn_in.weight") != nullptr;   /* the PointDenseHead is optional (HercuViT carries none) */
    {   const wl_tensor *c = wl_get(d, "backbone.cls_token"), *m = wl_get(d, "backbone.blocks.0.rope_embed.mix_frequencies");
        if (!m) m = wl_get(d, "backbone.blocks.0.rope_embed.radii");   /* Compass RoPE: radii [H][24] */
        if (!c || !m || c->numel % 48 || m->shape[0] * 48 != c->numel || c->numel > 1024) { fprintf(stderr, "dinovol: %s: unsupported width (cls %lld, heads %lld; need heads of 48)\n", ckpt, c ? (long long)c->numel : -1LL, m ? (long long)m->shape[0] : -1LL); free(n); return nullptr; }
        n->E = (int)c->numel; n->H = (int)m->shape[0]; }
    rc |= cln_of(d, &n->stem, "backbone.down_projection.stem.convs.0", 1, 3, 1);
    for (int s = 0; s < DV_MAXST; s++) {
        char p[256]; snprintf(p, sizeof p, "backbone.down_projection.stages.%d.blocks.0.conv1.conv.weight", s);
        if (!wl_get(d, p)) break;
        for (int b = 0;; b++) {
            snprintf(p, sizeof p, "backbone.down_projection.stages.%d.blocks.%d.conv1.conv.weight", s, b);
            const wl_tensor *w = wl_get(d, p); if (!w) break;
            bblock *B = &n->bb[n->nbb++];
            snprintf(p, sizeof p, "backbone.down_projection.stages.%d.blocks.%d.skip.1.conv.weight", s, b);
            B->has_sk = wl_get(d, p) != nullptr;
            B->stride = s > 0 && b == 0 ? 2 : 1;
            char q[256];
            snprintf(q, sizeof q, "backbone.down_projection.stages.%d.blocks.%d.conv1", s, b); rc |= cln_of(d, &B->c1, q, B->stride, 3, 0);
            snprintf(q, sizeof q, "backbone.down_projection.stages.%d.blocks.%d.conv2", s, b); rc |= cln_of(d, &B->c2, q, 1, 3, 0);
            if (B->has_sk) { snprintf(q, sizeof q, "backbone.down_projection.stages.%d.blocks.%d.skip.1", s, b); rc |= cln_of(d, &B->sk, q, 1, 1, 0); }
            B->stage = s;
            if (w->shape[0] == 32 || w->shape[0] == 64 || w->shape[0] == 128) {   /* fp32 weights for the MX path (dv_set_mx): conv2 always, conv1 of stride-1 C -> C blocks */
                if (B->stride == 1 && !B->has_sk && w->shape[0] == w->shape[1]) { snprintf(q, sizeof q, "backbone.down_projection.stages.%d.blocks.%d.conv1.conv.weight", s, b); B->w1f = devf(d, q); }
                snprintf(q, sizeof q, "backbone.down_projection.stages.%d.blocks.%d.conv2.conv.weight", s, b); B->w2f = devf(d, q);
            }
            n->stage_ch[s] = (int)w->shape[0];
        }
        n->stage_end[s] = n->nbb; n->nstage = s + 1;
    }
    rc |= conv_of(d, &n->fproj, "backbone.down_projection.final_proj.weight", "backbone.down_projection.final_proj.bias", 1, 0, nullptr, nullptr);
    {   /* prefix tokens: cls then the registers (Eva._pos_embed) */
        const wl_tensor *c = need(d, "backbone.cls_token"), *r = need(d, "backbone.reg_token");
        if (!c || !r || r->numel != (DV_PRE - 1) * n->E) rc = -1;
        else {
            float tmp[DV_PRE * n->E]; memcpy(tmp, c->data, n->E * 4); memcpy(tmp + n->E, r->data, (DV_PRE - 1) * n->E * 4);
            xt t = xt_new(1, 1, 1, DV_PRE, n->E); n->prefix = t.p;
            /* float -> fp16 on the host via the input path: upload floats, convert with a 1x1 identity-free route: use a host conversion */
            uint16_t h[DV_PRE * n->E];
            for (int i = 0; i < DV_PRE * n->E; i++) {   /* round to nearest even fp16 */
                const float f = tmp[i]; uint32_t x; memcpy(&x, &f, 4);
                const uint32_t sign = (x >> 16) & 0x8000u; int e = (int)((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffffu;
                if (e <= 0) { if (e < -10) h[i] = (uint16_t)sign; else { m |= 0x800000u; const int sh = 14 - e; uint32_t v = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1); if (rem > half || (rem == half && (v & 1))) v++; h[i] = (uint16_t)(sign | v); } }
                else if (e >= 31) h[i] = (uint16_t)(sign | 0x7c00u);
                else { uint32_t v = ((uint32_t)e << 10) | (m >> 13); const uint32_t rem = m & 0x1fffu; if (rem > 0x1000u || (rem == 0x1000u && (v & 1))) v++; h[i] = (uint16_t)(sign | v); }
            }
            xh2d(n->prefix, h, sizeof h);
        }
    }
    for (int b = 0; b < DV_MAXBLK; b++) {
        char p[256]; snprintf(p, sizeof p, "backbone.blocks.%d.attn.qkv.weight", b);
        if (!wl_get(d, p)) break;
        vblock *V = &n->vb[b]; n->depth = b + 1;
#define BN(s) (snprintf(p, sizeof p, "backbone.blocks.%d." s, b), p)
        V->ln1w = devf(d, BN("norm1.weight")); V->ln1b = devf(d, BN("norm1.bias"));
        V->ln2w = devf(d, BN("norm2.weight")); V->ln2b = devf(d, BN("norm2.bias"));
        const wl_tensor *mixt = wl_get(d, BN("rope_embed.mix_frequencies"));
        if (mixt) {
            V->mix = devf(d, BN("rope_embed.mix_frequencies"));
            if (mixt->shape[0] != n->H || mixt->shape[1] != DV_HD / 2 || mixt->shape[2] != 3) { fprintf(stderr, "dinovol: unexpected RoPE shape\n"); rc = -1; }
        } else {   /* Compass RoPE (villa dinovol-refactor rope.py): the same phases as mixed RoPE with frequencies (C + S) (r dir(azimuth, polar)), C / S the
                      orthonormal DFT cos / sin of the 24 pairs (the real Hartley transform); converted once to mix_frequencies [H][24][3] */
            const wl_tensor *ra = wl_get(d, BN("rope_embed.radii")), *an = wl_get(d, BN("rope_embed.angles"));
            if (!ra || !an || ra->shape[0] != n->H || ra->shape[1] != DV_HD / 2 || an->ndim != 3 || an->shape[2] != 2) { fprintf(stderr, "dinovol: block %d: no mixed or Compass RoPE\n", b); rc = -1; break; }
            enum { NP = DV_HD / 2 }; float mx[n->H * NP * 3]; const double pi = 3.14159265358979323846;
            for (int hh = 0; hh < n->H; hh++) {
                double base[NP][3];
                for (int q = 0; q < NP; q++) { const double r = ra->data[hh * NP + q], az = an->data[(hh * NP + q) * 2], po = an->data[(hh * NP + q) * 2 + 1];
                    base[q][0] = r * sin(po) * cos(az); base[q][1] = r * sin(po) * sin(az); base[q][2] = r * cos(po); }
                for (int pp = 0; pp < NP; pp++) for (int k = 0; k < 3; k++) { double acc = 0;
                    for (int q = 0; q < NP; q++) { const double ph = 2 * pi / NP * pp * q; acc += (cos(ph) + sin(ph)) / sqrt((double)NP) * base[q][k]; }
                    mx[(hh * NP + pp) * 3 + k] = (float)acc; }
            }
            V->mix = xdev_floats(mx, (size_t)n->H * NP * 3);
        }
        V->qn = wl_get(d, BN("attn.q_norm.weight")) ? devf(d, BN("attn.q_norm.weight")) : nullptr;   /* QK-norm: RMSNorm per head, eps 1e-6, before RoPE */
        V->kn = V->qn ? devf(d, BN("attn.k_norm.weight")) : nullptr;
        if (V->qn && !V->kn) rc = -1;
        rc |= !V->ln1w || !V->ln1b || !V->ln2w || !V->ln2b || !V->mix;
        rc |= conv_of(d, &V->qkv, BN("attn.qkv.weight"), nullptr, 1, 0, nullptr, nullptr);
        /* x + gamma (W o + b): epilogue scale gamma, bias gamma b */
        const wl_tensor *g1 = need(d, BN("gamma_1")), *pb = need(d, BN("attn.proj.bias")), *g2 = need(d, BN("gamma_2")), *f2b = need(d, BN("mlp.fc2.bias"));
        if (!g1 || !pb || !g2 || !f2b) { rc = -1; break; }
        float sb[n->E];
        for (int i = 0; i < n->E; i++) sb[i] = g1->data[i] * pb->data[i];
        rc |= conv_scaled(d, &V->proj, BN("attn.proj.weight"), g1->data, sb);   /* gamma folded into the weights: no epilogue scale (dv_gemm) */
        {   /* fc1 rows interleaved (x1_j, x2_j) for the fused SwiGLU epilogue (XA_GLU) */
            char wq[256]; snprintf(wq, sizeof wq, "backbone.blocks.%d.mlp.fc1.weight", b);
            const wl_tensor *w1 = need(d, wq), *b1 = need(d, BN("mlp.fc1.bias"));
            if (!w1 || !b1) { rc = -1; break; }
            const int F2 = (int)w1->shape[0], Fh = F2 / 2, K1 = (int)w1->shape[1];
            float *wi = malloc((size_t)F2 * K1 * 4), *bi = malloc((size_t)F2 * 4);
            for (int jj = 0; jj < Fh; jj++) {
                memcpy(wi + (size_t)(2 * jj) * K1, w1->data + (size_t)jj * K1, (size_t)K1 * 4); memcpy(wi + (size_t)(2 * jj + 1) * K1, w1->data + (size_t)(Fh + jj) * K1, (size_t)K1 * 4);
                bi[2 * jj] = b1->data[jj]; bi[2 * jj + 1] = b1->data[Fh + jj];
            }
            rc |= xconv_init(&V->fc1, wi, F2, K1, 1, 1, 1, 1, 1, 1, 0, 0, 0, nullptr, bi);
            free(wi); free(bi);
        }
        for (int i = 0; i < n->E; i++) sb[i] = g2->data[i] * f2b->data[i];
        rc |= conv_scaled(d, &V->fc2, BN("mlp.fc2.weight"), g2->data, sb);
        const wl_tensor *f1 = wl_get(d, BN("mlp.fc1.weight")); if (f1) n->F = (int)f1->shape[0] / 2;
#undef BN
    }
    n->nw = devf(d, "backbone.norm.weight"); n->nb = devf(d, "backbone.norm.bias");
    if (head) {   /* dense head */
        rc |= conv_of(d, &n->fpn_in, "dense_head.fpn_in.weight", "dense_head.fpn_in.bias", 1, 0, nullptr, nullptr);
        rc |= conv_of(d, &n->lat, "dense_head.fpn_laterals.0.weight", "dense_head.fpn_laterals.0.bias", 1, 0, nullptr, nullptr);
        rc |= conv_of(d, &n->ref2, "dense_head.fpn_refines.0.2.weight", "dense_head.fpn_refines.0.2.bias", 1, 0, nullptr, nullptr);
        n->refw = devf(d, "dense_head.fpn_refines.0.0.weight"); n->refb = devf(d, "dense_head.fpn_refines.0.0.bias");
        {
            const wl_tensor *gw = need(d, "dense_head.fpn_refines.0.0.weight"), *gb = need(d, "dense_head.fpn_refines.0.0.bias");
            if (!gw || !gb) rc = -1;
            else {
                const int C = (int)gw->shape[0], gi = (int)gw->shape[1]; float *w = calloc((size_t)C * C * 27, 4);
                for (int o = 0; o < C; o++) for (int i = 0; i < gi; i++) memcpy(w + ((size_t)o * C + o / gi * gi + i) * 27, gw->data + ((size_t)o * gi + i) * 27, 27 * 4);
                rc |= xconv_init(&n->ref1, w, C, C, 3, 3, 3, 1, 1, 1, 1, 1, 1, nullptr, gb->data); free(w);
            }
        }
        n->fnw = devf(d, "dense_head.fpn_norm.weight"); n->fnb = devf(d, "dense_head.fpn_norm.bias");
        for (int k = 0; k < 3; k++) { char p[128]; snprintf(p, sizeof p, "dense_head.skip_norms.%d.weight", k); n->skw[k] = devf(d, p); snprintf(p, sizeof p, "dense_head.skip_norms.%d.bias", k); n->skb[k] = devf(d, p); }
        rc |= conv_of(d, &n->mlp0, "dense_head.mlp.0.weight", "dense_head.mlp.0.bias", 1, 0, nullptr, nullptr);
        rc |= conv_of(d, &n->mlp2, "dense_head.mlp.2.weight", "dense_head.mlp.2.bias", 1, 0, nullptr, nullptr);
        rc |= conv_of(d, &n->shortcut, "dense_head.token_shortcut.weight", "dense_head.token_shortcut.bias", 1, 0, nullptr, nullptr);
        n->tw = devf(d, "dense_head.trunk_norm.weight"); n->tb = devf(d, "dense_head.trunk_norm.bias");
        {   /* obj_proj and ink_proj as one GEMM (64 + 32 outputs) */
            const wl_tensor *ow = need(d, "dense_head.obj_proj.weight"), *ob = need(d, "dense_head.obj_proj.bias"), *iw = need(d, "dense_head.ink_proj.weight"), *ib = need(d, "dense_head.ink_proj.bias");
            if (!ow || !ob || !iw || !ib) rc = -1;
            else {
                n->nd = (int)ow->shape[0]; n->ni = (int)iw->shape[0]; n->hid = (int)ow->shape[1];
                const int co = n->nd + n->ni; float *w = malloc((size_t)co * n->hid * 4), *bb = malloc((size_t)co * 4);
                memcpy(w, ow->data, (size_t)n->nd * n->hid * 4); memcpy(w + (size_t)n->nd * n->hid, iw->data, (size_t)n->ni * n->hid * 4);
                memcpy(bb, ob->data, n->nd * 4); memcpy(bb + n->nd, ib->data, n->ni * 4);
                rc |= xconv_init(&n->proj, w, co, n->hid, 1, 1, 1, 1, 1, 1, 0, 0, 0, nullptr, bb);
                free(w); free(bb);
            }
        }
    }
    { const wl_tensor *f = wl_get(d, "dense_head.fpn_in.weight"); n->fpn = f ? (int)f->shape[0] : 0; }
    rc |= !n->nw || !n->nb;
    if (head) rc |= !n->refw || !n->refb || !n->fnw || !n->fnb || !n->tw || !n->tb || !n->skw[0] || !n->skw[1] || !n->skw[2];
    if (n->nstage != 4 || n->stage_ch[n->nstage - 1] <= 0 || n->depth < 1 || n->fpn % 8) { fprintf(stderr, "dinovol: unexpected architecture (%d stages, %d blocks)\n", n->nstage, n->depth); rc = -1; }
    if (rc || xnet_check("dinovol load")) { fprintf(stderr, "dinovol: cannot load %s\n", ckpt); dv_free(n); return nullptr; }
    return n;
}
static void cln_free(cln *c) { xconv_free(&c->c); xfree_dev(c->w); xfree_dev(c->b); }
void dv_free(dv_net *n) {
    if (!n) return;
    cln_free(&n->stem);
    for (int i = 0; i < n->nbb; i++) { cln_free(&n->bb[i].c1); cln_free(&n->bb[i].c2); if (n->bb[i].has_sk) cln_free(&n->bb[i].sk); xfree_dev(n->bb[i].w1f); xfree_dev(n->bb[i].w2f); }
    xconv_free(&n->fproj); xfree_dev(n->prefix);
    for (int b = 0; b < n->depth; b++) { vblock *V = &n->vb[b]; xfree_dev(V->ln1w); xfree_dev(V->ln1b); xfree_dev(V->ln2w); xfree_dev(V->ln2b); xfree_dev(V->mix); if (V->qn) { xfree_dev(V->qn); xfree_dev(V->kn); }
        xconv_free(&V->qkv); xconv_free(&V->proj); xconv_free(&V->fc1); xconv_free(&V->fc2); }
    xfree_dev(n->nw); xfree_dev(n->nb);
    xconv_free(&n->ref1);
    xconv_free(&n->fpn_in); xconv_free(&n->lat); xconv_free(&n->ref2); xconv_free(&n->mlp0); xconv_free(&n->mlp2); xconv_free(&n->shortcut); xconv_free(&n->proj);
    xfree_dev(n->refw); xfree_dev(n->refb); xfree_dev(n->fnw); xfree_dev(n->fnb); xfree_dev(n->tw); xfree_dev(n->tb);
    for (int k = 0; k < 3; k++) { xfree_dev(n->skw[k]); xfree_dev(n->skb[k]); }
    xt_free(&n->tok); for (int k = 0; k < 3; k++) xt_free(&n->sk[k]); xt_free(&n->fpng); xfree_dev(n->X);
    ft_free(n->ft);
    free(n);
}
int dv_embed_dim(const dv_net *n) { return n->E; }
int dv_dense_dims(const dv_net *n, int *nd, int *ni) { *nd = n->nd; *ni = n->ni; return n->nd + n->ni; }
int dv_patch(const dv_net *n) { (void)n; return DV_PATCH; }
int dv_train_tile(const dv_net *n) { return n->vb[0].qn ? 256 : 192; }   /* (g256_compassrope_qknorm: global crops 256; 8um_ps192: 192; the 9.6 um model's 128 is not told apart) */
const void *dv_tokens(const dv_net *n) { return n->tok.p; }
const void *dv_cls(const dv_net *n) { return n->clsn; }
const void *dv_skip(const dv_net *n, int k, int *edge, int *ch) { *edge = n->sk[k].d; *ch = n->sk[k].c; return n->sk[k].p; }
const void *dv_fpn(const dv_net *n, int *edge, int *ch) { *edge = n->fpng.d; *ch = n->fpng.c; return n->fpng.p; }

/* conv + channel LayerNorm (in place) (+ res) (ReLU) */
static xt cln_fwd(const cln *c, xt x, const xt *res, int relu) {
    static int fuse = -1; if (fuse < 0) fuse = !getenv("UFSM_DV_LNFUSE") || atoi(getenv("UFSM_DV_LNFUSE"));
    if (fuse && (c->c.co == 32 || c->c.co == 64)) return xconv_fwd_ln(&c->c, x, res, relu ? XA_RELU : XA_NONE, c->w, c->b, 1e-5f);   /* LN in the conv epilogue */
    xt y = xconv_fwd(&c->c, x, nullptr, XA_NONE);
    dv_layernorm(y.p, c->w, c->b, 1e-5f, res ? res->p : nullptr, relu, y.p, (long long)y.n * y.d * y.h * y.w, y.c);
    return y;
}
/* dv_set_mx(4 | 8, stage mask): the stem blocks of the masked stages on the MX-fp4 / MX-fp8 conv kernels (src/nn_atlasmini.cu helpers;
   atlas-mini). Stride-1 blocks wholly; a stride-2 block's strided conv1 and pooled skip stay fp16, its conv2 goes MX */
static int g_dv_mx, g_dv_mxm = 1;   /* mgpu: config. set once at model load (atlas-mini) */
void dv_set_mx(int bits) { g_dv_mx = bits; }
void dv_set_mx_stages(int mask) { g_dv_mxm = mask; }
static int g_dv_mx8m;   /* mgpu: config. the stages on MX-fp8 instead (dv_set_mx8_stages), set once at model load */
void dv_set_mx8_stages(int mask) { g_dv_mx8m = mask; }
void am_h16_to_mx(int bits, const void *x, size_t S, int C, void *y);
void am_ln_mx(int bits, const void *yq, size_t S, int C, const float *w, const float *b, float eps, const void *res, int relu, void *oq, void *o16);
static xt bblock_fwd_mx(const bblock *B, xt x, int lid) {
    const int bits = (g_dv_mx8m >> B->stage & 1) ? 8 : g_dv_mx, C = B->c2.c.co;
    if (bits == 8 && g_dv_mx == 4) { nn_set_layer_prec(lid, 2); nn_set_layer_prec(lid + 1, 2); }
    xt r = x, h = {0}, pooled = {0};
    if (B->has_sk) {   /* (fp16: the pooled 1x1 skip and the strided conv1, as bblock_fwd) */
        xt src = x;
        if (B->stride == 2) { pooled = xt_new(1, x.d / 2, x.h / 2, x.w / 2, x.c); dv_avgpool2(x.p, pooled.p, x.d, x.h, x.w, x.c); src = pooled; }
        r = cln_fwd(&B->sk, src, nullptr, 0);
        xt_free(&pooled);
        h = cln_fwd(&B->c1, x, nullptr, 1);
    }
    const xt o = B->has_sk ? h : x;   /* the block's output grid */
    const size_t S = (size_t)o.d * o.h * o.w; const shape5 xs = {1, C, o.d, o.h, o.w};
    const size_t nb = bits == 4 ? lp_mx4_bytes(1, C, S) : lp_mx8_bytes(1, C, S);
    void *xq = xmalloc_dev(nb), *yq = xmalloc_dev(nb); float *z = xmalloc_dev(C * 4), *gs = xmalloc_dev(16 * 4); xt y = xt_new(1, o.d, o.h, o.w, C);
    am_h16_to_mx(bits, o.p, S, C, xq); xnet_sync();   /* before any nn-stream touch of xnet-cache memory: a block freed by an in-flight xnet kernel
                                                      is handed out at once (11-28: nn_zero(z) raced one, windows nondeterministic) */
    nn_zero(z, C * 4);
    nn_set_storage(xq, nb, bits); nn_set_storage(yq, nb, bits);
    int rc = 0;
    if (!B->has_sk) {
        nn_set_layer(lid); rc |= nn_conv3d_fwd_x((float *)xq, nullptr, nullptr, nullptr, 0, 0, xs, B->w1f, z, C, 3, 1, (float *)yq, 8, 1e-5f, gs, gs + 8); nn_sync();
        am_ln_mx(bits, yq, S, C, B->c1.w, B->c1.b, 1e-5f, nullptr, 1, xq, nullptr); xnet_sync();
    }
    nn_set_layer(lid + 1); rc |= nn_conv3d_fwd_x((float *)xq, nullptr, nullptr, nullptr, 0, 0, xs, B->w2f, z, C, 3, 1, (float *)yq, 8, 1e-5f, gs, gs + 8); nn_sync();
    am_ln_mx(bits, yq, S, C, B->c2.w, B->c2.b, 1e-5f, r.p, 1, nullptr, y.p);
    nn_storage_forget(xq); nn_storage_forget(yq); xfree_dev(xq); xfree_dev(yq); xfree_dev(z); xfree_dev(gs);
    if (B->has_sk) { xt_free(&h); xt_free(&r); }
    if (rc) { fprintf(stderr, "dinovol: MX conv unavailable\n"); abort(); }
    return y;
}
static xt bblock_fwd(const bblock *B, xt x, int bi) {
    if (g_dv_mx && (g_dv_mxm >> B->stage & 1) && B->w2f && (B->w1f || B->has_sk) && x.n == 1) return bblock_fwd_mx(B, x, 8 + 2 * bi);   /* (layer ids 8..: past atlas-mini's tail 0..4) */
    xt r = x, pooled = {0};
    if (B->has_sk) {
        xt src = x;
        if (B->stride == 2) { pooled = xt_new(1, x.d / 2, x.h / 2, x.w / 2, x.c); dv_avgpool2(x.p, pooled.p, x.d, x.h, x.w, x.c); src = pooled; }
        r = cln_fwd(&B->sk, src, nullptr, 0);
        xt_free(&pooled);
    }
    xt h = cln_fwd(&B->c1, x, nullptr, 1);
    xt y = cln_fwd(&B->c2, h, &r, 1);
    xt_free(&h);
    if (B->has_sk) xt_free(&r);
    return y;
}

/* ---- fine-tuning: the last K blocks on at_block (fp32), see src/dinovol.h ---- */
static void ft_free(dv_ft *F) {
    if (!F) return;
    nn_free(F->P); nn_free(F->G); nn_free(F->ws);
    for (int k = 0; k <= F->K; k++) nn_free(F->xs[k]);
    nn_free(F->tok32); nn_free(F->lm); nn_free(F->lr); nn_free(F->gy); nn_free(F->dgs);
    free(F);
}
static dv_ft *ft_new(const dv_net *n, int K) {
    dv_ft *F = calloc(1, sizeof *F); F->K = K;
    F->d = (at_dims){.C = n->E, .H = n->H, .F = n->F, .rope = 3, .nreg = DV_PRE};
    size_t off = 0; for (int k = 0; k < K; k++) off = at_block_layout(&F->d, &F->bp[k], off);
    F->np = off; F->P = nn_malloc(off * 4); F->G = nn_malloc(off * 4); nn_zero(F->G, off * 4);
    return F;
}
/* buffers for N tokens */
static void ft_size(dv_ft *F, long N, int E) {
    if (F->wsT < N) { nn_free(F->ws); F->ws = nn_malloc(at_ws_bytes(&F->d, N)); at_ws_carve(&F->w, &F->d, N, F->ws); F->wsT = N; }
    if (F->xsN < N) {
        for (int k = 0; k <= F->K; k++) { nn_free(F->xs[k]); F->xs[k] = nn_malloc((size_t)N * E * 4); }
        nn_free(F->tok32); nn_free(F->lm); nn_free(F->lr); nn_free(F->gy); nn_free(F->dgs);
        F->tok32 = nn_malloc((size_t)N * E * 4); F->gy = nn_malloc((size_t)N * E * 4); F->lm = nn_malloc((size_t)N * 4); F->lr = nn_malloc((size_t)N * 4);
        F->dgs = nn_malloc((size_t)2 * E * 4); F->xsN = N;
    }
    F->N = N;
}
static at_geom ft_geom(long N, int g) { return (at_geom){.nseq = 1, .S = (int)N, .D = g, .Hh = g, .W = g}; }
/* X [N][E] fp32 (the xnet stream's residual stream after the frozen blocks) -> the same after the K trainable blocks. at_block runs on the
   legacy default stream: the xnet stream is drained before and the device after */
static int ft_forward(dv_net *n, float *X, long N, int g) {
    dv_ft *F = n->ft; const int E = n->E, K = F->K;
    ft_size(F, N, E); xnet_sync();
    nn_d2d(F->xs[0], X, (size_t)N * E * 4);
    at_geom G = ft_geom(N, g);
    for (int k = 0; k < K; k++) {
        G.rmix = n->vb[n->depth - K + k].mix; F->w.kept = 0;
        if (at_block_fwd(&F->d, F->P, &F->bp[k], F->xs[k], F->xs[k + 1], &G, &F->w)) { fprintf(stderr, "dinovol: fine-tune block %d forward failed\n", k); return -1; }
    }
    if (F->train) at_ln_fwd(F->xs[K], n->nw, n->nb, F->tok32, F->lm, F->lr, N, E);
    nn_d2d(X, F->xs[K], (size_t)N * E * 4);
    nn_sync();
    return 0;
}
int dv_ft_blocks(const dv_net *n) { return n->ft ? n->ft->K : 0; }
float *dv_ft_params(dv_net *n, size_t *np) { *np = n->ft ? n->ft->np : 0; return n->ft ? n->ft->P : nullptr; }
float *dv_ft_grads(dv_net *n) { return n->ft ? n->ft->G : nullptr; }
void dv_ft_train(dv_net *n, int on) { if (n->ft) n->ft->train = on; }
const float *dv_ft_tokens32(const dv_net *n, int *N) { *N = n->ft ? (int)n->ft->N : 0; return n->ft && n->ft->train ? n->ft->tok32 : nullptr; }
int dv_ft_backward(dv_net *n, const float *dtok) {
    dv_ft *F = n->ft; if (!F || !F->train || !F->K) return -1;
    const int E = n->E, K = F->K, g = n->T / DV_PATCH; const long N = F->N;
    nn_zero(F->dgs, (size_t)2 * E * 4);
    at_ln_bwd(F->xs[K], n->nw, F->lm, F->lr, dtok, F->gy, F->dgs, F->dgs + E, N, E, 0);   /* (the final LN frozen: its gain / bias gradients dropped) */
    at_geom G = ft_geom(N, g);
    for (int k = K - 1; k >= 0; k--) {
        G.rmix = n->vb[n->depth - K + k].mix; F->w.kept = 0;
        if (at_block_bwd(&F->d, F->P, F->G, &F->bp[k], F->xs[k], F->gy, &G, &F->w)) { fprintf(stderr, "dinovol: fine-tune block %d backward failed\n", k); return -1; }
    }
    nn_sync();
    return 0;
}
/* the checkpoint's block b as at_block parameters (host): q / k gains per head copied from the shared 48, layer scales folded into the
   output projections, no qkv bias (zero) */
static int ft_fill(const wl_dict *d, int b, const dv_ft *F, int k, float *Ph, int E, int Fh) {
    const at_bp *bp = &F->bp[k]; char p[256];
#define T_(s) (snprintf(p, sizeof p, "backbone.blocks.%d." s, b), need(d, p))
    const wl_tensor *l1w = T_("norm1.weight"), *l1b = T_("norm1.bias"), *l2w = T_("norm2.weight"), *l2b = T_("norm2.bias"), *qkv = T_("attn.qkv.weight"),
                    *qn = T_("attn.q_norm.weight"), *kn = T_("attn.k_norm.weight"), *pw = T_("attn.proj.weight"), *pb = T_("attn.proj.bias"),
                    *g1 = T_("gamma_1"), *g2 = T_("gamma_2"), *w1 = T_("mlp.fc1.weight"), *b1 = T_("mlp.fc1.bias"), *w2 = T_("mlp.fc2.weight"), *b2 = T_("mlp.fc2.bias");
#undef T_
    if (!l1w || !l1b || !l2w || !l2b || !qkv || !qn || !kn || !pw || !pb || !g1 || !g2 || !w1 || !b1 || !w2 || !b2) return -1;
    if (qn->numel != DV_HD || w1->shape[0] != 2 * Fh || w2->shape[1] != Fh) { fprintf(stderr, "dinovol: block %d: unexpected fine-tune shapes\n", b); return -1; }
    memcpy(Ph + bp->ln1g, l1w->data, E * 4); memcpy(Ph + bp->ln1b, l1b->data, E * 4); memcpy(Ph + bp->ln2g, l2w->data, E * 4); memcpy(Ph + bp->ln2b, l2b->data, E * 4);
    memcpy(Ph + bp->wqkv, qkv->data, (size_t)3 * E * E * 4); memset(Ph + bp->bqkv, 0, (size_t)3 * E * 4);
    for (int c = 0; c < E; c++) { Ph[bp->qg + c] = qn->data[c % DV_HD]; Ph[bp->kg + c] = kn->data[c % DV_HD]; }
    for (int o = 0; o < E; o++) { for (int i = 0; i < E; i++) Ph[bp->wo + (size_t)o * E + i] = g1->data[o] * pw->data[(size_t)o * E + i]; Ph[bp->bo + o] = g1->data[o] * pb->data[o]; }
    memcpy(Ph + bp->w1, w1->data, (size_t)2 * Fh * E * 4); memcpy(Ph + bp->b1, b1->data, (size_t)2 * Fh * 4);
    for (int o = 0; o < E; o++) { for (int i = 0; i < Fh; i++) Ph[bp->w2 + (size_t)o * Fh + i] = g2->data[o] * w2->data[(size_t)o * Fh + i]; Ph[bp->b2 + o] = g2->data[o] * b2->data[o]; }
    return 0;
}
int dv_ft_init(dv_net *n, const char *ckpt, int K) {
    ft_free(n->ft); n->ft = nullptr;
    if (K <= 0) return 0;
    if (K > n->depth) { fprintf(stderr, "dinovol: --K %d > %d blocks\n", K, n->depth); return -1; }
    if (!n->vb[0].qn) { fprintf(stderr, "dinovol: fine-tuning needs QK-norm blocks (at_block always normalises q / k)\n"); return -1; }
    wl_dict *d = wl_load(ckpt, "teacher"); if (!d) d = wl_load(ckpt, "method.state.teacher");
    if (!d) { fprintf(stderr, "dinovol: %s: %s\n", ckpt, wl_error()); return -1; }
    dv_ft *F = ft_new(n, K); float *Ph = calloc(F->np, 4); int rc = 0;
    for (int k = 0; k < K && !rc; k++) rc = ft_fill(d, n->depth - K + k, F, k, Ph, n->E, n->F);
    wl_free(d);
    if (!rc) nn_h2d(F->P, Ph, F->np * 4);
    free(Ph);
    if (rc) { ft_free(F); return -1; }
    n->ft = F; return 0;
}
typedef struct { char magic[8]; int32_t K, depth, E, H, F, hd; int64_t np; } ft_head;
int dv_ft_save(const dv_net *n, const char *path, const float *head, int hd) {
    const dv_ft *F = n->ft; const size_t np = F ? F->np : 0;
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb"); if (!f) { fprintf(stderr, "dinovol: cannot write %s\n", tmp); return -1; }
    ft_head H = {{'D', 'V', 'F', 'T', '0', '0', '0', '1'}, F ? F->K : 0, n->depth, n->E, n->H, n->F, head ? hd : 0, (int64_t)np};
    float *Ph = np ? malloc(np * 4) : nullptr; if (np) nn_d2h(Ph, F->P, np * 4);
    int rc = fwrite(&H, sizeof H, 1, f) != 1 || (np && fwrite(Ph, 4, np, f) != np) || (head && hd > 0 && fwrite(head, 4, (size_t)hd * (n->E + 1), f) != (size_t)hd * (n->E + 1));
    free(Ph); rc |= fclose(f) != 0;
    if (rc || rename(tmp, path)) { fprintf(stderr, "dinovol: cannot write %s\n", path); return -1; }
    return 0;
}
int dv_ft_load(dv_net *n, const char *path, float **head, int *hd) {
    FILE *f = fopen(path, "rb"); ft_head H;
    if (!f || fread(&H, sizeof H, 1, f) != 1 || memcmp(H.magic, "DVFT0001", 8)) { fprintf(stderr, "dinovol: %s: not a fine-tune file\n", path); if (f) fclose(f); return -1; }
    if (H.depth != n->depth || H.E != n->E || H.H != n->H || H.F != n->F || H.K < 0 || H.K > n->depth) { fprintf(stderr, "dinovol: %s: made for another net (%d blocks, E %d)\n", path, H.depth, H.E); fclose(f); return -1; }
    ft_free(n->ft); n->ft = nullptr; int rc = 0;
    if (H.K) {
        dv_ft *F = ft_new(n, H.K);
        if ((int64_t)F->np != H.np) { fprintf(stderr, "dinovol: %s: %lld parameters, expected %zu\n", path, (long long)H.np, F->np); ft_free(F); fclose(f); return -1; }
        float *Ph = malloc(F->np * 4); rc = fread(Ph, 4, F->np, f) != F->np;
        if (!rc) nn_h2d(F->P, Ph, F->np * 4);
        free(Ph); if (rc) ft_free(F); else n->ft = F;
    }
    if (head) *head = nullptr;
    if (hd) *hd = H.hd;
    if (!rc && H.hd > 0 && head) { const size_t m = (size_t)H.hd * (n->E + 1); *head = malloc(m * 4); rc = fread(*head, 4, m, f) != m; }
    fclose(f);
    if (rc) fprintf(stderr, "dinovol: %s: truncated\n", path);
    return rc ? -1 : 0;
}

int dv_forward(dv_net *n, const uint8_t *u8_dev, int T, float center, float scale, float hi) { return dv_forward_norm(n, u8_dev, T, -1e30f, hi, center, scale); }
int dv_forward_norm(dv_net *n, const uint8_t *u8_dev, int T, float lo, float hi, float center, float scale) {
    if (T % (DV_PATCH * 2) || T < 32) { fprintf(stderr, "dinovol: tile %d must be a multiple of 16\n", T); return -1; }
    xt_free(&n->tok); for (int k = 0; k < 3; k++) xt_free(&n->sk[k]); xt_free(&n->fpng);
    n->T = T;
    const float a = 1.f / scale, b = -center / scale;
    dv_prof(DVP_OTHER);
    xt in = xinput_u8(u8_dev, 1, T, T, T, &lo, &hi, &a, &b);
    xt x = cln_fwd(&n->stem, in, nullptr, 1); xt_free(&in);
    int bi = 0, owned = 1;   /* owned: x is not one of the kept skips */
    for (int s = 0; s < n->nstage; s++) {
        for (; bi < n->stage_end[s]; bi++) { xt y = bblock_fwd(&n->bb[bi], x, bi); if (owned) xt_free(&x); x = y; owned = 1; }
        if (s < 3) { n->sk[s] = x; owned = 0; }   /* the stage output is both a skip and the next input */
    }
    xt tk = xconv_fwd(&n->fproj, x, nullptr, XA_NONE); xt_free(&x);
    dv_prof(DVP_CNN);
    const int g = T / DV_PATCH; const long long Np = (long long)g * g * g, N = Np + DV_PRE;
    /* token sequence X [N][480] (fp32 residual stream, as under autocast): prefix then patches */
    float *X = xmalloc_dev((size_t)N * n->E * 4);
    dv_half_to_float(X, n->prefix, (long long)DV_PRE * n->E);
    dv_half_to_float(X + (size_t)DV_PRE * n->E, tk.p, Np * n->E);
    xt_free(&tk);
    xt h = xt_new(1, 1, 1, (int)N, n->E), o = xt_new(1, 1, 1, (int)N, n->E);
    dv_prof(DVP_TOK);
    const int bft = n->ft && n->ft->K ? n->depth - n->ft->K : n->depth;   /* blocks from bft on: the fp32 trainable ones */
    for (int b = 0; b < bft; b++) {
        const vblock *V = &n->vb[b];
        dv_layernorm32(X, V->ln1w, V->ln1b, 1e-5f, h.p, N, n->E);
        dv_prof(DVP_LN);
        const int lt = dv_gemm_on();
        xt qkv = lt ? xt_new(1, 1, 1, (int)N, 3 * n->E) : xconv_fwd(&V->qkv, h, nullptr, XA_NONE);
        if (lt && dv_gemm(h.p, (int)N, n->E, V->qkv.w, V->qkv.Kp, 3 * n->E, nullptr, qkv.p, 0, 0)) return -1;
        dv_prof(DVP_QKV);
        if (V->qn) dv_qknorm(qkv.p, V->qn, V->kn, 1e-6f, (int)N, n->H);
        dv_rope(qkv.p, V->mix, (int)N, DV_PRE, g, n->H);
        dv_prof(DVP_ROPE);
        dv_attention48(qkv.p, o.p, (int)N, n->H);
        dv_prof(DVP_ATTN);
        xt_free(&qkv);
        if (lt > 1) { if (dv_gemm(o.p, (int)N, n->E, V->proj.w, V->proj.Kp, n->E, V->proj.bias, X, 1, 1)) return -1; }   /* X += W o + b */
        else { xt u = xconv_fwd(&V->proj, o, nullptr, XA_NONE); dv_add_half(X, u.p, N * n->E); xt_free(&u); }
        dv_prof(DVP_PROJ);
        dv_layernorm32(X, V->ln2w, V->ln2b, 1e-5f, h.p, N, n->E);
        dv_prof(DVP_LN);
        xt G;
        if (lt > 1) { xt A = xt_new(1, 1, 1, (int)N, 2 * n->F); if (dv_gemm(h.p, (int)N, n->E, V->fc1.w, V->fc1.Kp, 2 * n->F, V->fc1.bias, A.p, 0, 0)) return -1;
                  if (!dv_gemm_glu(A.p, (int)N, n->F, V->fc2.w, V->fc2.Kp, n->E, V->fc2.bias, X, 1, 1)) { xt_free(&A); dv_prof(DVP_FC2); continue; }   /* MXFP8: GLU in fc2's quantiser */
                  G = xt_new(1, 1, 1, (int)N, n->F); dv_glu_il(A.p, G.p, N * n->F); xt_free(&A); }
        else G = xconv_fwd(&V->fc1, h, nullptr, XA_GLU);   /* [N][F]: silu(x1) x2 fused */
        dv_prof(DVP_FC1);
        if (lt) { if (dv_gemm(G.p, (int)N, n->F, V->fc2.w, V->fc2.Kp, n->E, V->fc2.bias, X, 1, 1)) return -1; xt_free(&G); }
        else { xt u = xconv_fwd(&V->fc2, G, nullptr, XA_NONE); xt_free(&G); dv_add_half(X, u.p, N * n->E); xt_free(&u); }
        dv_prof(DVP_FC2);
    }
    if (bft < n->depth && ft_forward(n, X, N, g)) return -1;
    dv_layernorm32(X, n->nw, n->nb, 1e-5f, h.p, N, n->E);
    n->tok = xt_new(1, g, g, g, n->E);
    {
        extern void dv_copy_dev(void *dst, const void *src, size_t bytes);
        dv_copy_dev(n->tok.p, (const char *)h.p + (size_t)DV_PRE * n->E * 2, (size_t)Np * n->E * 2);
        if (!n->clsn) n->clsn = xmalloc_dev((size_t)n->E * 2);
        dv_copy_dev(n->clsn, h.p, (size_t)n->E * 2);   /* (row 0: the cls token after the final LayerNorm) */
    }
    xt_free(&h); xt_free(&o); xfree_dev(X);
    dv_prof(DVP_FINAL);
    if (!n->fpn) return xnet_check("dinovol forward");   /* no dense head */
    /* FPN grid at the 128-channel skip's resolution */
    xt f = xconv_fwd(&n->fpn_in, n->tok, nullptr, XA_NONE);
    const xt s2 = n->sk[2];
    xt up = xresize(f, s2.d, s2.h, s2.w); xt_free(&f);
    xt f2 = xconv_fwd(&n->lat, s2, &up, XA_NONE); xt_free(&up);
    xt r = xconv_fwd(&n->ref1, f2, nullptr, XA_GELU);
    n->fpng = xconv_fwd(&n->ref2, r, &f2, XA_NONE); xt_free(&r); xt_free(&f2);
    dv_prof(DVP_FPN);
    return xnet_check("dinovol forward");
}

int dv_net_points(dv_net *n, const float *coords_dev, const float *wgt_dev, const int *rows_dev, int P, float *acc_dev) {
    if (!n->fpn) { fprintf(stderr, "dinovol: this checkpoint has no dense head\n"); return -1; }
    const int C = n->nd + n->ni, Ft = n->E + n->sk[0].c + n->sk[1].c + n->sk[2].c + n->fpn;
    for (int p0 = 0; p0 < P; p0 += DV_HCHUNK) {
        const int np = P - p0 < DV_HCHUNK ? P - p0 : DV_HCHUNK;
        xt tok = xt_new(1, 1, 1, np, n->E), feat = xt_new(1, 1, 1, np, Ft);
        dv_gather_grid G[5] = {{n->tok.p, n->tok.d, n->E, nullptr, nullptr},
                               {n->sk[0].p, n->sk[0].d, n->sk[0].c, n->skw[0], n->skb[0]}, {n->sk[1].p, n->sk[1].d, n->sk[1].c, n->skw[1], n->skb[1]},
                               {n->sk[2].p, n->sk[2].d, n->sk[2].c, n->skw[2], n->skb[2]}, {n->fpng.p, n->fpng.d, n->fpng.c, n->fnw, n->fnb}};
        dv_prof(DVP_OTHER);
        dv_gather(G, 5, n->T, 1e-5f, coords_dev + (size_t)p0 * 3, np, tok.p, feat.p, Ft);
        dv_prof(DVP_HGATHER);
        xt pr;
        if (dv_gemm_on() > 1) {   /* (UFSM_DV_CUBLAS=2; measured no faster than the fused xnet epilogues) cuBLASLt GEMMs with bias epilogues; GELU, the shortcut add and the trunk LayerNorm in one row pass */
            xt S = xt_new(1, 1, 1, np, n->hid), h1 = xt_new(1, 1, 1, np, n->hid), h2 = xt_new(1, 1, 1, np, n->hid);
            if (dv_gemm(tok.p, np, n->E, n->shortcut.w, n->shortcut.Kp, n->hid, n->shortcut.bias, S.p, 0, 0) ||
                dv_gemm(feat.p, np, Ft, n->mlp0.w, n->mlp0.Kp, n->hid, n->mlp0.bias, h1.p, 0, 0)) return -1;
            xt_free(&tok); xt_free(&feat);
            dv_gelu(h1.p, (long long)np * n->hid);
            if (dv_gemm(h1.p, np, n->hid, n->mlp2.w, n->mlp2.Kp, n->hid, n->mlp2.bias, h2.p, 0, 0)) return -1;
            dv_gelu_add_ln(h2.p, S.p, n->tw, n->tb, 1e-5f, h1.p, np, n->hid);
            xt_free(&S); xt_free(&h2);
            pr = xt_new(1, 1, 1, np, C);
            if (dv_gemm(h1.p, np, n->hid, n->proj.w, n->proj.Kp, C, n->proj.bias, pr.p, 0, 0)) return -1;
            xt_free(&h1);
        } else {
            xt S = xconv_fwd(&n->shortcut, tok, nullptr, XA_NONE); xt_free(&tok);
            xt h1 = xconv_fwd(&n->mlp0, feat, nullptr, XA_GELU); xt_free(&feat);
            xt h2 = xconv_fwd(&n->mlp2, h1, &S, XA_GELU | XA_POSTRES); xt_free(&h1); xt_free(&S);
            dv_layernorm(h2.p, n->tw, n->tb, 1e-5f, nullptr, 0, h2.p, np, n->hid);
            pr = xconv_fwd(&n->proj, h2, nullptr, XA_NONE); xt_free(&h2);
        }
        dv_prof(DVP_HGEMM);
        dv_head_out(pr.p, wgt_dev ? wgt_dev + p0 : nullptr, rows_dev ? rows_dev + p0 : nullptr, np, wgt_dev ? acc_dev : acc_dev + (size_t)p0 * C, n->nd, n->ni);
        xt_free(&pr);
        dv_prof(DVP_HOUT);
    }
    return xnet_check("dinovol points");
}
