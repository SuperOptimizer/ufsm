/* train --gpu-input: the network input built on the device from the CT channel and the radial records (nn_input_rad) must equal, byte
   for byte, the host path: sample.c write_x's four 16-bit channels converted by nn_h16_to_mx. Every cube symmetry (48), slabs
   (z-keeping symmetries), windows with and without an axis (incl. axis centres on voxel centres: a zero radial vector), large
   corners, fp16 / bf16 batches, MX-fp8 / MX-fp4 inputs, two samples per batch with different records.
   Also the scroll-axis record (sample_axis_record, the attention stage's unet_set_attn_axis input): the in-plane direction from its
   axis centre to every window voxel equals write_x's radial channels (fp16), for every symmetry, cubes and slabs.
   Also --aux-input's fifth channel from coarse boxes (aux_check: nn_input_rad_aux against sample_aux_byte), and its latent-net block
   (auxlat_check: nn_auxlat_mx against predict's nn_auxlat_h16). */
#include "nn.h"
#include "sample.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rn(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static float ru(void) { return (float)((rn() >> 11) * (1.0 / 9007199254740992.0)); }
#include <math.h>
#include "fm_tol.h"
/* MX bytes of a device input against a host-built reference: bit-identical under UFSM_STRICT_MATH; under fast math the host's radial /
   latent float math rounds differently from the device's (__f*_rn) at quantiser ties, so <= 1e-3 of the bytes may differ (one level,
   or a block scale one step) (tests/fm_tol.h) */
#define MX_DIFF(what, a, b, n) fm_cmp_u8c(what, (const uint8_t *)(a), (const uint8_t *)(b), n, 0, 0, 1e-3, 1e-3)
/* the latent input under fast math: the host reference's 64-term sum starts from +0 and -fno-signed-zeros folds 0 + x to x, so a cell
   whose 64 inputs are all -0 (a symmetry's negated channel over zeros) sums to -0 where the device gets +0: e4m3 0x80 vs 0x00, e2m1
   nibble 0x8 vs 0x0 (desk fm round 11-15: 1000 of 9000 bytes, worst 128, in exactly the sym 6-8 cases). Both are zero; the
   comparison maps -0 codes to +0 on both sides (every byte for fp8, every nibble for fp4: a scale byte touched alike on both sides),
   then MX_DIFF. Bit for bit under UFSM_STRICT_MATH. */
static int mx_diff_pm0(const char *what, uint8_t *a, uint8_t *b, size_t n, int bits) {
    if (!FM_STRICT)
        for (size_t i = 0; i < n; i++) {
            if (bits == 8) { if (a[i] == 0x80) a[i] = 0; if (b[i] == 0x80) b[i] = 0; }
            else { if ((a[i] & 15) == 8) a[i] &= 0xf0; if ((a[i] >> 4) == 8) a[i] &= 0x0f; if ((b[i] & 15) == 8) b[i] &= 0xf0; if ((b[i] >> 4) == 8) b[i] &= 0x0f; }
        }
    return MX_DIFF(what, a, b, n);
}
static float h2f(uint16_t v) { const int e = (v >> 10) & 31, m = v & 1023; const float f = e == 0 ? ldexpf((float)m, -24) : ldexpf((float)(m | 1024), e - 25); return (v >> 15) ? -f : f; }
/* the record's radial direction against the window's radial channels t4[1..3] (fp16): max abs difference over voxels 2+ voxels off the axis */
static float axis_rec_err(const uint16_t *t4, int D, int P, const int64_t o[3], const float *cyz, const float *cxz, const int perm[3], const int flip[3]) {
    float r[4 + 2 * 64]; sample_axis_record(r, o, D, P, 1, perm, flip, cyz, cxz, 1);
    const int ad = (int)r[0], du = ad == 0 ? 1 : 0, dv = ad == 2 ? 1 : 2, ext[3] = {D, P, P}; const size_t S = (size_t)D * P * P; float e = 0;
    if (r[1] != 1.f || (int)r[2] != ext[ad]) return 1e9f;
    for (int z = 0; z < D; z++) for (int y = 0; y < P; y++) for (int x = 0; x < P; x++) {
        const int w[3] = {z, y, x}; const float a = (float)w[du] - r[4 + 2 * w[ad]], b = (float)w[dv] - r[5 + 2 * w[ad]], n = sqrtf(a * a + b * b);
        if (n < 2.f) continue;
        const size_t k = ((size_t)z * P + y) * P + x; const float c[3] = {h2f(t4[S + k]), h2f(t4[2 * S + k]), h2f(t4[3 * S + k])};
        float d = fabsf(c[ad]); d = fmaxf(d, fabsf(c[du] - a / n)); d = fmaxf(d, fabsf(c[dv] - b / n)); e = fmaxf(e, d);
    }
    return e;
}

/* train --lat 4: the reference for nn_input_lat: the 4^3 cell means of the host chain's 16-bit channels (fp32 sum in sub-voxel order
   z, y, x major to minor, times 1/64), rounded to the 16-bit type (xfmt 1 fp16, 2 bf16), then nn_h16_to_mx; compared byte for byte */
static uint16_t f2h16(float f, int xfmt) {
    if (xfmt == 1) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
    uint32_t u; memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
static float h16f(uint16_t v, int xfmt) { if (xfmt == 1) return h2f(v); uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static int lat_check(const uint16_t *h4, const void *d_h1, const void *d_rec, int N, int D, int P, int xfmt, int bits) {
    const int d = D / 4, p = P / 4; const size_t S = (size_t)D * P * P, cv = (size_t)d * p * p;
    uint16_t *ref = malloc((size_t)N * 4 * cv * 2);
    for (int n = 0; n < N; n++) for (int c = 0; c < 4; c++) for (size_t v = 0; v < cv; v++) {
        const int z = (int)(v / ((size_t)p * p)), y = (int)(v / p % p), x = (int)(v % p);
        float acc = 0.f;
        for (int k = 0; k < 64; k++) acc += h16f(h4[((size_t)n * 4 + c) * S + ((size_t)(4 * z + (k >> 4)) * P + 4 * y + (k >> 2 & 3)) * P + 4 * x + (k & 3)], xfmt);
        ref[((size_t)n * 4 + c) * cv + v] = f2h16(acc * (1.f / 64.f), xfmt);
    }
    const shape5 cs = {N, 4, d, p, p}; const size_t mb = nn_mx_bytes(cs, bits);
    void *d_ref = nn_malloc((size_t)N * 4 * cv * 2), *d_a = nn_malloc(mb), *d_b = nn_malloc(mb);
    nn_set_storage(d_a, mb, bits); nn_set_storage(d_b, mb, bits);
    nn_h2d(d_ref, ref, (size_t)N * 4 * cv * 2); nn_h16_to_mx(d_ref, cs, d_a); nn_input_lat(d_h1, cs, d_rec, d_b);
    uint8_t *a = malloc(mb), *b = malloc(mb); nn_d2h(a, d_a, mb); nn_d2h(b, d_b, mb);
    const int bad = mx_diff_pm0("latent input", a, b, mb, bits) != 0;
    free(ref); free(a); free(b); nn_free(d_ref); nn_free(d_a); nn_free(d_b);
    return bad;
}

/* the learned cell channels (latfit.h): the trainer's kernel (nn_input_latc: CT channel + records -> MX) against predict's (nn_lat_input_x
   on the 4-channel fp16 window, then nn_h16_to_mx), byte for byte; predict's against a host reference (fp32 sums in another contraction:
   a coefficient on a rounding tie may land one quantiser level away) */
static int latc_check(const uint16_t *h4, const void *d_h1, const void *d_rec, int D, int P, int bits, int C, float step) {
    const int d = D / 4, p = P / 4; const size_t S = (size_t)D * P * P, cv = (size_t)d * p * p;
    static float bas[29 * 64], gain[29]; static uint64_t rs = 0x1234567887654321ull;
    for (int c = 0; c < C; c++) { gain[c] = c ? 0.5f + 0.25f * (c % 9) : 0.125f; for (int k = 0; k < 64; k++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; bas[c * 64 + k] = c ? (float)((rs >> 40) * (1.0 / 16777216.0) - 0.5) * 0.3f : 0.125f; } }
    float *d_bas = nn_malloc(sizeof bas), *d_gain = nn_malloc(sizeof gain); nn_h2d(d_bas, bas, sizeof bas); nn_h2d(d_gain, gain, sizeof gain);
    const shape5 cs = {1, C + 3, d, p, p}; const size_t mb = nn_mx_bytes(cs, bits), nb = (size_t)(C + 3) * cv * 2;
    void *d_h4 = nn_malloc(4 * S * 2), *d_x = nn_malloc(nb), *d_a = nn_malloc(mb), *d_b = nn_malloc(mb);
    nn_set_storage(d_a, mb, bits); nn_set_storage(d_b, mb, bits);
    nn_h2d(d_h4, h4, 4 * S * 2); nn_lat_input_x(d_h4, d, p, p, d_bas, d_gain, C, step, d_x); nn_h16_to_mx(d_x, cs, d_a);
    nn_input_latc(d_h1, cs, d_rec, d_bas, d_gain, C, step, d_b);
    uint8_t *a = malloc(mb), *b = malloc(mb); nn_d2h(a, d_a, mb); nn_d2h(b, d_b, mb);
    int bad = memcmp(a, b, mb) != 0;
    uint16_t *xh = malloc(nb); nn_d2h(xh, d_x, nb); size_t off = 0, far = 0;
    for (int c = 0; c < C + 3; c++) for (size_t v = 0; v < cv; v++) {
        const int z = (int)(v / ((size_t)p * p)), y = (int)(v / p % p), x = (int)(v % p);
        float sv = 0.f;
        for (int k = 0; k < 64; k++) { const size_t j = ((size_t)(4 * z + (k >> 4)) * P + 4 * y + (k >> 2 & 3)) * P + 4 * x + (k & 3); sv += (c < C ? bas[c * 64 + k] : 1.f / 64.f) * h2f(h4[(size_t)(c < C ? 0 : 1 + c - C) * S + j]); }
        if (c < C) { if (step > 0.f) { const float lim = c ? 127.f : 32767.f; sv = fminf(lim, fmaxf(-lim, rintf(sv / step))) * step; } sv *= gain[c]; }
        const float e = fabsf(h2f(xh[(size_t)c * cv + v]) - sv), tol = 2e-3f * (1.f + fabsf(sv));
        if (e > tol) { off++; if (!(c < C && step > 0.f && e <= step * gain[c] + tol)) far++; }
    }
    if (far || off > (size_t)(C + 3) * cv / 200) bad |= 2;
    free(a); free(b); free(xh); nn_free(d_bas); nn_free(d_gain); nn_free(d_h4); nn_free(d_x); nn_free(d_a); nn_free(d_b);
    return bad;
}

/* train / predict --cond-fields (2026-11-27, unet_cfg.cond_ch): a 64-channel latent input, block 0 the C = 29 cell channels, block 1 the 11
   conditioning planes (int8 on cells of 2^3 latent cells, x2 trilinear): the trainer's chain (nn_input_latc into the 64-channel MX tensor, then
   nn_cond_mx) against predict's (nn_lat_input_x + nn_cond_h16 into a 16-bit window, nn_h16_to_mx), byte for byte; the 16-bit conditioning values
   against a host trilinear reference; nn_cond_mx without planes (a dropped window) = zero planes */
static int cond_check(const uint16_t *h4, const void *d_h1, const void *d_rec, int D, int P, int bits) {
    const int C = 29, K = 11, d = D / 4, p = P / 4, gd = (d + 1) / 2, gp = (p + 1) / 2; const size_t S = (size_t)D * P * P, cv = (size_t)d * p * p, gc = (size_t)gd * gp * gp;
    static float bas[29 * 64], gain[29]; static uint64_t rs = 0x9876543210fedcbaull;
    for (int c = 0; c < C; c++) { gain[c] = c ? 0.5f + 0.25f * (c % 9) : 0.125f; for (int k = 0; k < 64; k++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; bas[c * 64 + k] = c ? (float)((rs >> 40) * (1.0 / 16777216.0) - 0.5) * 0.3f : 0.125f; } }
    int8_t *cd = malloc((size_t)K * gc); for (size_t q = 0; q < (size_t)K * gc; q++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; cd[q] = (int8_t)((int)(rs >> 56) % 128 - 64 + (int)(rs >> 40 & 63)); }
    float *d_bas = nn_malloc(sizeof bas), *d_gain = nn_malloc(sizeof gain); nn_h2d(d_bas, bas, sizeof bas); nn_h2d(d_gain, gain, sizeof gain);
    const shape5 cs = {1, 64, d, p, p}; const size_t mb = nn_mx_bytes(cs, bits), nb = (size_t)64 * cv * 2;
    void *d_h4 = nn_malloc(4 * S * 2), *d_x = nn_malloc(nb), *d_a = nn_malloc(mb), *d_b = nn_malloc(mb), *d_c = nn_malloc(mb), *d_cd = nn_malloc((size_t)K * gc), *d_z = nn_malloc(nb);
    nn_set_storage(d_a, mb, bits); nn_set_storage(d_b, mb, bits); nn_set_storage(d_c, mb, bits);
    nn_h2d(d_cd, cd, (size_t)K * gc); nn_h2d(d_h4, h4, 4 * S * 2);
    nn_lat_input_x(d_h4, d, p, p, d_bas, d_gain, C, 0.25f, d_x); nn_cond_h16(d_x, cs, d_cd, K, gd, gp, gp); nn_h16_to_mx(d_x, cs, d_a);
    nn_input_latc(d_h1, cs, d_rec, d_bas, d_gain, C, 0.25f, d_b); nn_cond_mx(d_b, cs, d_cd, K, gd, gp, gp);
    uint8_t *a = malloc(mb), *b = malloc(mb); nn_d2h(a, d_a, mb); nn_d2h(b, d_b, mb);
    int bad = memcmp(a, b, mb) != 0;
    uint16_t *xh = malloc(nb); nn_d2h(xh, d_x, nb); size_t off = 0;
    for (int k = 0; k < 32; k++) for (size_t v = 0; v < cv; v++) {
        const int z = (int)(v / ((size_t)p * p)), y = (int)(v / p % p), x = (int)(v % p); const int ii[3] = {z, y, x}, gn[3] = {gd, gp, gp};
        float ref = 0.f;
        if (k < K) {
            int i0[3]; float fr[3];
            for (int a3 = 0; a3 < 3; a3++) { const float c3 = (ii[a3] + 0.5f) * 0.5f - 0.5f; i0[a3] = (int)floorf(c3); fr[a3] = c3 - i0[a3]; }
            for (int t = 0; t < 8; t++) {
                int q3[3] = {i0[0] + (t >> 2), i0[1] + ((t >> 1) & 1), i0[2] + (t & 1)};
                for (int a3 = 0; a3 < 3; a3++) q3[a3] = q3[a3] < 0 ? 0 : q3[a3] >= gn[a3] ? gn[a3] - 1 : q3[a3];
                const float w = ((t >> 2) ? fr[0] : 1 - fr[0]) * (((t >> 1) & 1) ? fr[1] : 1 - fr[1]) * ((t & 1) ? fr[2] : 1 - fr[2]);
                ref += w * cd[(size_t)k * gc + ((size_t)q3[0] * gp + q3[1]) * gp + q3[2]];
            }
            ref /= 127.f;
        }
        if (fabsf(h2f(xh[(size_t)(32 + k) * cv + v]) - ref) > 1e-3f * (1.f + fabsf(ref))) off++;
    }
    if (off) bad |= 2;
    /* a dropped window: no planes = zero planes */
    nn_zero(d_cd, (size_t)K * gc); nn_input_latc(d_h1, cs, d_rec, d_bas, d_gain, C, 0.25f, d_c); nn_cond_mx(d_c, cs, nullptr, K, 0, 0, 0); nn_cond_mx(d_b, cs, d_cd, K, gd, gp, gp);
    nn_d2h(a, d_c, mb); nn_d2h(b, d_b, mb); if (memcmp(a, b, mb)) bad |= 4;
    free(a); free(b); free(xh); free(cd); nn_free(d_bas); nn_free(d_gain); nn_free(d_h4); nn_free(d_x); nn_free(d_a); nn_free(d_b); nn_free(d_c); nn_free(d_cd); nn_free(d_z);
    return bad;
}

/* train / predict --aux-input on a latent net (2026-11-28, unet_cfg.aux_lat): block 1 of a 64-channel latent input from the aux plane. The
   trainer's chain (nn_input_latc + nn_auxlat_mx from an f 1 box at an integer offset, read at the symmetry's source-frame positions) against
   predict's (nn_lat_input_x + nn_auxlat_h16 from the window's bytes, nn_h16_to_mx), byte for byte; the 16-bit block-1 values against a host
   projection (fp32, another contraction: 2e-3 relative); a box with on 0 equals predict on a zero window (byte 0 = value -1 in both) */
static int auxlat_check(const uint16_t *h4, const void *d_h1, const void *d_rec, int pm[3], int fp[3], int D, int P, int bits, int on) {
    const int C = 29, d = D / 4, p = P / 4, nc = sample_aux_nc(P, 1); const size_t S = (size_t)D * P * P, cv = (size_t)d * p * p;
    static float bas[29 * 64], gain[29]; static uint64_t rs = 0x5a5a1234deadbeefull;
    for (int c = 0; c < C; c++) { gain[c] = c ? 0.5f + 0.25f * (c % 9) : 0.125f; for (int k = 0; k < 64; k++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; bas[c * 64 + k] = c ? (float)((rs >> 40) * (1.0 / 16777216.0) - 0.5) * 0.3f : 0.125f; } }
    const size_t ab = sample_aux_bytes(1, nc); uint8_t *auxc = calloc(ab, 1), *a8 = malloc(S);
    nn_aux_hdr h; memset(&h, 0, sizeof h); h.nc = nc; h.on = on; h.inv_f = 1.f; h.off = 32;
    for (int k = 0; k < 3; k++) h.o[k] = 1.f;
    memcpy(auxc, &h, sizeof h);
    for (size_t k = 0; k < (size_t)nc * nc * nc; k++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; auxc[32 + k] = (uint8_t)(rs >> 56); }
    const int nd[3] = {D, P, P};
    for (int iz = 0; iz < D; iz++) for (int iy = 0; iy < P; iy++) for (int ix = 0; ix < P; ix++) {
        const int io[3] = {iz, iy, ix}; int sv[3]; for (int q = 0; q < 3; q++) sv[pm[q]] = fp[q] ? nd[q] - 1 - io[q] : io[q];
        const float u[3] = {(float)sv[0], (float)sv[1], (float)sv[2]};
        a8[((size_t)iz * P + iy) * P + ix] = (uint8_t)sample_aux_byte(auxc, 0, u);
    }
    float *d_bas = nn_malloc(sizeof bas), *d_gain = nn_malloc(sizeof gain); nn_h2d(d_bas, bas, sizeof bas); nn_h2d(d_gain, gain, sizeof gain);
    const shape5 cs = {1, 64, d, p, p}; const size_t mb = nn_mx_bytes(cs, bits), nb = (size_t)64 * cv * 2;
    void *d_h4 = nn_malloc(4 * S * 2), *d_x = nn_malloc(nb), *d_a = nn_malloc(mb), *d_b = nn_malloc(mb), *d_aux = nn_malloc(ab), *d_a8 = nn_malloc(S);
    nn_set_storage(d_a, mb, bits); nn_set_storage(d_b, mb, bits);
    nn_h2d(d_h4, h4, 4 * S * 2); nn_h2d(d_aux, auxc, ab); nn_h2d(d_a8, a8, S);
    nn_lat_input_x(d_h4, d, p, p, d_bas, d_gain, C, 0.25f, d_x); nn_auxlat_h16(d_x, cs, d_a8, d_bas, d_gain, C); nn_h16_to_mx(d_x, cs, d_a);
    nn_input_latc(d_h1, cs, d_rec, d_bas, d_gain, C, 0.25f, d_b); nn_auxlat_mx(d_h1, cs, d_rec, d_aux, d_bas, d_gain, C, d_b);
    uint8_t *a = malloc(mb), *b = malloc(mb); nn_d2h(a, d_a, mb); nn_d2h(b, d_b, mb);
    int bad = memcmp(a, b, mb) != 0;
    if (bad) { size_t k = 0; while (k < mb && a[k] == b[k]) k++; fprintf(stderr, "aux block: first byte %zu of %zu (%02x vs %02x)\n", k, mb, a[k], b[k]); }
    uint16_t *xh = malloc(nb); nn_d2h(xh, d_x, nb); size_t off = 0, nz = 0;
    for (int c = 0; c < 32; c++) for (size_t v = 0; v < cv; v++) {
        const int z = (int)(v / ((size_t)p * p)), y = (int)(v / p % p), x = (int)(v % p);
        float sv = 0.f;
        if (c < C) { for (int k = 0; k < 64; k++) sv += bas[c * 64 + k] * (a8[((size_t)(4 * z + (k >> 4)) * P + 4 * y + (k >> 2 & 3)) * P + 4 * x + (k & 3)] / 127.5f - 1.f); sv *= gain[c]; }
        const float g = h2f(xh[(size_t)(32 + c) * cv + v]);
        if (fabsf(g - sv) > 2e-3f * (1.f + fabsf(sv))) off++;
        nz += g != 0.f;
    }
    if (off || !nz) bad |= 2;
    free(a); free(b); free(xh); free(auxc); free(a8); nn_free(d_bas); nn_free(d_gain); nn_free(d_h4); nn_free(d_x); nn_free(d_a); nn_free(d_b); nn_free(d_aux); nn_free(d_a8);
    return bad;
}

/* --aux-input with --gpu-input (2026-11-25, nn_input_rad_aux): the fifth channel from per-sample coarse boxes (random f 1 / 2 / 4, box
   position, bytes; sample 0 with on = 0 every other call) against the host chain: write_x's 4 channels + sample_aux_byte at each voxel's
   source-frame position (the symmetry), byte / 127.5 - 1 in fp16, through nn_h16_to_mx */
static int aux_check(const uint16_t *h4, const void *d_h1, const void *d_rec, int pm[][3], int fp[][3], int N, int D, int P, int bits, int on0) {
    const size_t S = (size_t)D * P * P; const int f = 1 << (int)(rn() % 3), nc = sample_aux_nc(P, f);
    const size_t ab = sample_aux_bytes(N, nc), stride = (ab - (size_t)N * 32) / (size_t)N;
    uint8_t *auxc = calloc(ab, 1); uint16_t *h5 = malloc((size_t)N * 5 * S * 2);
    for (int n = 0; n < N; n++) {
        nn_aux_hdr h; memset(&h, 0, sizeof h); h.nc = nc; h.on = n ? 1 : on0; h.inv_f = 1.f / (float)f; h.off = (int)((size_t)N * 32 + (size_t)n * stride);
        for (int d = 0; d < 3; d++) h.o[d] = 1.f + .999f * ru();
        memcpy(auxc + (size_t)n * 32, &h, sizeof h);
        for (size_t k = 0; k < (size_t)nc * nc * nc; k++) auxc[h.off + k] = (uint8_t)(rn() & 255);
        for (int c = 0; c < 4; c++) memcpy(h5 + ((size_t)n * 5 + c) * S, h4 + ((size_t)n * 4 + c) * S, S * 2);
        const int nd[3] = {D, P, P};
        for (int iz = 0; iz < D; iz++) for (int iy = 0; iy < P; iy++) for (int ix = 0; ix < P; ix++) {
            const int io[3] = {iz, iy, ix}; int sv[3]; for (int d = 0; d < 3; d++) sv[pm[n][d]] = fp[n][d] ? nd[d] - 1 - io[d] : io[d];
            const float u[3] = {(float)sv[0], (float)sv[1], (float)sv[2]};
            const _Float16 hv = (_Float16)(sample_aux_byte(auxc, n, u) / 127.5f - 1.f);
            memcpy(h5 + ((size_t)n * 5 + 4) * S + ((size_t)iz * P + iy) * P + ix, &hv, 2);
        }
    }
    const shape5 x5 = {N, 5, D, P, P}; const size_t mxb = nn_mx_bytes(x5, bits);
    void *d_h5 = nn_malloc((size_t)N * 5 * S * 2), *d_aux = nn_malloc(ab), *d_a = nn_malloc(mxb), *d_b = nn_malloc(mxb);
    nn_set_storage(d_a, mxb, bits); nn_set_storage(d_b, mxb, bits);
    nn_h2d(d_h5, h5, (size_t)N * 5 * S * 2); nn_h2d(d_aux, auxc, ab);
    nn_h16_to_mx(d_h5, x5, d_a); nn_input_rad_aux(d_h1, x5, d_rec, d_aux, d_b);
    uint8_t *a = malloc(mxb), *b = malloc(mxb); nn_d2h(a, d_a, mxb); nn_d2h(b, d_b, mxb);
    const int bad = MX_DIFF("aux input", a, b, mxb) != 0;
    if (bad) { size_t k = 0; while (k < mxb && a[k] == b[k]) k++; fprintf(stderr, "aux input: f %d nc %d on0 %d: first byte %zu of %zu (%02x vs %02x)\n", f, nc, on0, k, mxb, a[k], b[k]); }
    free(a); free(b); free(auxc); free(h5); nn_free(d_h5); nn_free(d_aux); nn_free(d_a); nn_free(d_b);
    return bad;
}

int main(void) {
    int negs = 0;   /* samples with the direction reversed (sample_radial_negate: host channels vs the record bit) */
    nn_init(0); nn_set_tf32(1); nn_set_act_bf16(1);
    int fails = 0, cases = 0, arcases = 0;
    static const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (int xfmt = 1; xfmt <= 2; xfmt++) {
        nn_set_f16(xfmt == 1);
        for (int bits = 8; bits >= 4; bits -= 4)
            for (int shape = 0; shape < 3; shape++) {
                const int D = shape == 1 ? 16 : 40, P = 40, N = shape == 2 ? 2 : 1;   /* 0: cube, 1: slab, 2: two cube samples */
                const size_t S = (size_t)D * P * P, rec = NN_RAD_REC(D);
                const shape5 xs = {N, 4, D, P, P};
                const size_t mxb = nn_mx_bytes(xs, bits);
                uint8_t *ct = malloc(S);
                uint16_t *h4 = malloc((size_t)N * 4 * S * 2), *h1 = malloc((size_t)N * S * 2), *t4 = malloc(4 * S * 2);
                uint8_t *recs = malloc((size_t)N * rec), *ya = malloc(mxb), *yb = malloc(mxb);
                void *d_h4 = nn_malloc((size_t)N * 4 * S * 2), *d_h1 = nn_malloc((size_t)N * S * 2), *d_rec = nn_malloc((size_t)N * rec), *d_ya = nn_malloc(mxb), *d_yb = nn_malloc(mxb);
                nn_set_storage(d_ya, mxb, bits); nn_set_storage(d_yb, mxb, bits);
                for (int sym = 0; sym < 48; sym++) {
                    const int pi = sym % 6, fl = sym / 6;
                    if (shape == 1 && perms[pi][0] != 0) continue;   /* slabs: z-keeping symmetries */
                    for (int ax = 0; ax < 2; ax++) {
                        int pmn[2][3], fpn[2][3];   /* (the samples' symmetries: aux_check) */
                        for (int n = 0; n < N; n++) {
                            int perm[3], flip[3];
                            const int pj = n ? (pi + 3) % 6 : pi, fj = n ? (fl ^ 5) : fl;   /* the second sample: another symmetry */
                            for (int d = 0; d < 3; d++) { perm[d] = perms[shape == 1 ? pi : pj][d]; flip[d] = ((shape == 1 ? fl : fj) >> d) & 1; }
                            for (int d = 0; d < 3; d++) { pmn[n][d] = perm[d]; fpn[n][d] = flip[d]; }
                            const int64_t o[3] = {(int64_t)(rn() % 4000), (int64_t)(rn() % 30000), (int64_t)(rn() % 30000)};
                            float cyz[64], cxz[64];
                            for (int z = 0; z < D; z++) {
                                if (z % 7 == 3) { cyz[z] = (float)(o[1] + (int64_t)(rn() % P)); cxz[z] = (float)(o[2] + (int64_t)(rn() % P)); }   /* on a voxel: radial 0 */
                                else { cyz[z] = (float)o[1] + 200.f * (ru() - 0.5f) + 0.37f; cxz[z] = (float)o[2] + 200.f * (ru() - 0.5f) - 0.11f; }
                            }
                            for (size_t k = 0; k < S; k++) ct[k] = (uint8_t)(rn() & 255);
                            sample_write_x_test(ct, D, P, o, 87.5f, 1.f / 31.f, ax, cyz, cxz, perm, flip, xfmt, 1234 + (uint64_t)sym * 17 + (uint64_t)n,
                                                t4, h1 + (size_t)n * S, recs + (size_t)n * rec);
                            for (int c = 0; c < 4; c++) memcpy(h4 + ((size_t)n * 4 + c) * S, t4 + (size_t)c * S, S * 2);
                            if ((sym + n + ax) & 1) { sample_radial_negate(nullptr, nullptr, h4 + (size_t)n * 4 * S, S); sample_radial_negate(recs + (size_t)n * rec, nullptr, nullptr, S); negs++; }   /* "radial_sign": -1 */
                            if (xfmt == 1 && bits == 8 && ax) {   /* the scroll-axis record */
                                const float e = axis_rec_err(t4, D, P, o, cyz, cxz, perm, flip); arcases++;
                                if (!(e < 2e-3f)) { if (fails < 5) fprintf(stderr, "FAIL: axis record vs radial channels %.3g (shape %d sym %d)\n", e, shape, sym); fails++; }
                            }
                            if (memcmp(h1 + (size_t)n * S, t4, S * 2)) { if (fails < 5) fprintf(stderr, "FAIL: the CT channel differs (xfmt %d sym %d ax %d)\n", xfmt, sym, ax); fails++; }
                        }
                        nn_h2d(d_h4, h4, (size_t)N * 4 * S * 2); nn_h2d(d_h1, h1, (size_t)N * S * 2); nn_h2d(d_rec, recs, (size_t)N * rec);
                        nn_h16_to_mx(d_h4, xs, d_ya);
                        nn_input_rad(d_h1, xs, d_rec, d_yb);
                        nn_d2h(ya, d_ya, mxb); nn_d2h(yb, d_yb, mxb);
                        cases++;
                        if (MX_DIFF("device input", ya, yb, mxb)) {
                            size_t k = 0; while (k < mxb && ya[k] == yb[k]) k++;
                            if (fails < 5) fprintf(stderr, "FAIL: device input differs (xfmt %d MX-fp%d shape %d sym %d axis %d): first byte %zu of %zu (%02x vs %02x)\n",
                                                   xfmt, bits, shape, sym, ax, k, mxb, ya[k], yb[k]);
                            fails++;
                        }
                        if (xfmt == 1 && shape != 1 && (sym % 3) == 0) {   /* --aux-input: the fifth channel (cubes) */
                            cases++;
                            if (aux_check(h4, d_h1, d_rec, pmn, fpn, N, D, P, bits, (sym / 3 + ax) & 1)) { if (fails < 5) fprintf(stderr, "FAIL: aux input differs (MX-fp%d shape %d sym %d axis %d)\n", bits, shape, sym, ax); fails++; }
                        }
                        if (xfmt == 1 && N == 1 && (sym % 7) == 0) for (int lc = 13; lc <= 29; lc += 16) {
                            const int e = latc_check(h4, d_h1, d_rec, D, P, bits, lc, lc == 13 ? 0.f : 0.25f); cases++;
                            if (e) { if (fails < 5) fprintf(stderr, "FAIL: learned cell channels (C %d MX-fp%d shape %d sym %d axis %d): %s%s\n", lc, bits, shape, sym, ax, e & 1 ? "trainer / predict kernels differ " : "", e & 2 ? "host reference differs" : ""); fails++; }
                        }
                        if (xfmt == 1 && N == 1 && shape == 0 && (sym % 7) == 0) {   /* (cubes: the aux boxes are cubes) */
                            const int e = auxlat_check(h4, d_h1, d_rec, pmn[0], fpn[0], D, P, bits, (sym / 7 + ax) % 3 != 2); cases++;
                            if (e) { if (fails < 5) fprintf(stderr, "FAIL: aux block (MX-fp%d sym %d axis %d):%s%s\n", bits, sym, ax, e & 1 ? " trainer / predict chains differ" : "", e & 2 ? " host reference differs" : ""); fails++; }
                        }
                        if (xfmt == 1 && N == 1 && (sym % 7) == 0) {
                            const int e = cond_check(h4, d_h1, d_rec, D, P, bits); cases++;
                            if (e) { if (fails < 5) fprintf(stderr, "FAIL: conditioning block (MX-fp%d shape %d sym %d axis %d):%s%s%s\n", bits, shape, sym, ax, e & 1 ? " trainer / predict chains differ" : "", e & 2 ? " host reference differs" : "", e & 4 ? " no planes != zero planes" : ""); fails++; }
                        }
                        if (lat_check(h4, d_h1, d_rec, N, D, P, xfmt, bits)) { if (fails < 5) fprintf(stderr, "FAIL: latent input (nn_input_lat) differs (xfmt %d MX-fp%d shape %d sym %d axis %d)\n", xfmt, bits, shape, sym, ax); fails++; }
                        cases++;
                        {   /* --half-res pack: the 8 input channels on the 2x2x2 blocks (nn_input_rad_pack) against the host chain
                               write_x -> nn_half_input(mode 2) -> nn_h16_to_mx */
                            const shape5 hs = {N, 8, D / 2, P / 2, P / 2};
                            const size_t hb = nn_mx_bytes(hs, bits), h8 = (size_t)N * 8 * shape_spatial(hs) * 2;
                            void *d_h8 = nn_malloc(h8), *d_pa = nn_malloc(hb), *d_pb = nn_malloc(hb);
                            nn_set_storage(d_pa, hb, bits); nn_set_storage(d_pb, hb, bits);
                            nn_half_input(d_h4, xs, 2, d_h8, 1);
                            nn_h16_to_mx(d_h8, hs, d_pa);
                            nn_input_rad_pack(d_h1, hs, d_rec, d_pb);
                            uint8_t *pa = malloc(hb), *pb = malloc(hb);
                            nn_d2h(pa, d_pa, hb); nn_d2h(pb, d_pb, hb);
                            cases++;
                            if (MX_DIFF("packed device input", pa, pb, hb)) {
                                size_t k = 0; while (k < hb && pa[k] == pb[k]) k++;
                                if (fails < 5) fprintf(stderr, "FAIL: packed device input differs (xfmt %d MX-fp%d shape %d sym %d axis %d): first byte %zu of %zu (%02x vs %02x)\n",
                                                       xfmt, bits, shape, sym, ax, k, hb, pa[k], pb[k]);
                                fails++;
                            }
                            free(pa); free(pb); nn_free(d_h8); nn_free(d_pa); nn_free(d_pb);
                        }
                    }
                }
                const char *e = nn_check(); if (e) { fprintf(stderr, "FAIL: CUDA error %s\n", e); fails++; }
                nn_free(d_h4); nn_free(d_h1); nn_free(d_rec); nn_free(d_ya); nn_free(d_yb);
                free(ct); free(h4); free(h1); free(t4); free(recs); free(ya); free(yb);
            }
    }
    /* warped windows (write_spatial: rotation + elastic, zoom in / out, affine): the transported radial vector built on the device from
       the warp in the record, and the CT-only writer's channel 0 / targets / mask equal to the 4-channel writer's; two samples per batch,
       the second unwarped (zoom 1, no rotation would still draw an elastic field: zoom 0 = the plain write_x record of a warped writer is
       not needed, the flag is per sample) */
    int wcases = 0;
    for (int xfmt = 1; xfmt <= 2; xfmt++) {
        nn_set_f16(xfmt == 1);
        for (int bits = 8; bits >= 4; bits -= 4) {
            const int P = 40, N = 2; const size_t S = (size_t)P * P * P, rec = NN_RAD_REC(P);
            const shape5 xs = {N, 4, P, P, P};
            const size_t mxb = nn_mx_bytes(xs, bits);
            uint8_t *ct = malloc(S), *tg = malloc(NCH * S), *mk = malloc(S), *T = malloc(NCH * S), *M = malloc(S);
            uint16_t *h4 = malloc((size_t)N * 4 * S * 2), *h1 = malloc((size_t)N * S * 2), *t4 = malloc(4 * S * 2);
            uint8_t *recs = malloc((size_t)N * rec), *ya = malloc(mxb), *yb = malloc(mxb);
            void *d_h4 = nn_malloc((size_t)N * 4 * S * 2), *d_h1 = nn_malloc((size_t)N * S * 2), *d_rec = nn_malloc((size_t)N * rec), *d_ya = nn_malloc(mxb), *d_yb = nn_malloc(mxb);
            nn_set_storage(d_ya, mxb, bits); nn_set_storage(d_yb, mxb, bits);
            for (int sym = 0; sym < 48; sym += 3) for (int ax = 0; ax < 2; ax++) for (int mode = 0; mode < 4; mode++) {
                const float zoom = mode == 1 ? .8f : mode == 2 ? .6f : 1.f; const int affine = mode == 3;
                for (int n = 0; n < N; n++) {
                    int perm[3], flip[3];
                    const int pi = (sym + 2 * n) % 6, fl = (sym / 6) ^ (n ? 3 : 0);
                    for (int d = 0; d < 3; d++) { perm[d] = perms[pi][d]; flip[d] = (fl >> d) & 1; }
                    const int64_t o[3] = {(int64_t)(rn() % 4000), (int64_t)(rn() % 30000), (int64_t)(rn() % 30000)};
                    float cyz[64], cxz[64];
                    for (int z = 0; z < P; z++) { cyz[z] = (float)o[1] + 150.f * (ru() - 0.5f) + 0.37f; cxz[z] = (float)o[2] + 150.f * (ru() - 0.5f) - 0.11f; }
                    for (size_t k = 0; k < S; k++) { ct[k] = (uint8_t)(rn() & 255); tg[k] = rn() & 1 ? 255 : 0; tg[S + k] = tg[k] ? 0 : 255; mk[k] = (rn() & 7) != 0; }
                    if (n == 1) {   /* an unwarped sample beside the warped one */
                        sample_write_x_test(ct, P, P, o, 87.5f, 1.f / 31.f, ax, cyz, cxz, perm, flip, xfmt, 99 + (uint64_t)sym, t4, h1 + S, recs + rec);
                    } else {
                        const int act = sample_write_spatial_test(ct, tg, mk, P, o, 87.5f, 1.f / 31.f, ax, cyz, cxz, perm, flip, xfmt, 4321 + (uint64_t)sym,
                                                                  77 + (uint64_t)(sym * 4 + mode), zoom, affine, 1, t4, h1, recs, T, M);
                        if (act != 1) { if (fails < 5) fprintf(stderr, "FAIL: warped writer: CT-only targets / mask differ or the warp is inactive (%d)\n", act); fails++; }
                    }
                    for (int c = 0; c < 4; c++) memcpy(h4 + ((size_t)n * 4 + c) * S, t4 + (size_t)c * S, S * 2);
                    if ((sym / 3 + n + mode) & 1) { sample_radial_negate(nullptr, nullptr, h4 + (size_t)n * 4 * S, S); sample_radial_negate(recs + (size_t)n * rec, nullptr, nullptr, S); negs++; }   /* "radial_sign": -1, warped */
                    if (memcmp(h1 + (size_t)n * S, t4, S * 2)) { if (fails < 5) fprintf(stderr, "FAIL: warped CT channel differs (sym %d mode %d)\n", sym, mode); fails++; }
                }
                nn_h2d(d_h4, h4, (size_t)N * 4 * S * 2); nn_h2d(d_h1, h1, (size_t)N * S * 2); nn_h2d(d_rec, recs, (size_t)N * rec);
                nn_h16_to_mx(d_h4, xs, d_ya);
                nn_input_rad(d_h1, xs, d_rec, d_yb);
                nn_d2h(ya, d_ya, mxb); nn_d2h(yb, d_yb, mxb);
                if (lat_check(h4, d_h1, d_rec, N, P, P, xfmt, bits)) { if (fails < 5) fprintf(stderr, "FAIL: warped latent input (nn_input_lat) differs (xfmt %d MX-fp%d sym %d axis %d mode %d)\n", xfmt, bits, sym, ax, mode); fails++; }
                wcases++;
                wcases++;
                if (MX_DIFF("device input", ya, yb, mxb)) {
                    size_t k = 0; while (k < mxb && ya[k] == yb[k]) k++;
                    if (fails < 5) fprintf(stderr, "FAIL: warped device input differs (xfmt %d MX-fp%d sym %d axis %d mode %d): first byte %zu of %zu (%02x vs %02x)\n",
                                           xfmt, bits, sym, ax, mode, k, mxb, ya[k], yb[k]);
                    fails++;
                }
            }
            const char *e = nn_check(); if (e) { fprintf(stderr, "FAIL: CUDA error %s\n", e); fails++; }
            nn_free(d_h4); nn_free(d_h1); nn_free(d_rec); nn_free(d_ya); nn_free(d_yb);
            free(ct); free(tg); free(mk); free(T); free(M); free(h4); free(h1); free(t4); free(recs); free(ya); free(yb);
        }
    }
    cases += wcases;
    if (fails) { printf("test_gpu_input: %d of %d cases FAIL\n", fails, cases); return 1; }
    {   /* warped windows (rotation + elastic, zoom, affine): a smooth axis (slope 0.3 voxel / z) 60-120 voxels off the window; the record's
           in-plane direction against the transported radial channels: angle (the elastic field and the axis tilt bend it a little) */
        const int P = 40; const size_t S = (size_t)P * P * P;
        uint8_t *ct = malloc(S), *tg = malloc(NCH * S), *mk = malloc(S), *T = malloc(NCH * S), *M = malloc(S), *rec = malloc(NN_RAD_REC(P));
        uint16_t *t4 = malloc(4 * S * 2), *h1 = malloc(S * 2); float worst = 0; nn_set_f16(1);
        for (int sym = 0; sym < 48; sym += 5) for (int mode = 0; mode < 4; mode++) {
            int perm[3], flip[3]; for (int d = 0; d < 3; d++) { perm[d] = perms[sym % 6][d]; flip[d] = (sym / 6 >> d) & 1; }
            const int64_t o[3] = {(int64_t)(rn() % 4000), (int64_t)(rn() % 30000), (int64_t)(rn() % 30000)};
            const float ang = 6.2831853f * ru(), rad = 60.f + 60.f * ru(); float cyz[64], cxz[64];
            for (int z = 0; z < P; z++) { cyz[z] = (float)o[1] + 20.f + rad * sinf(ang) + 0.3f * z; cxz[z] = (float)o[2] + 20.f + rad * cosf(ang) - 0.2f * z; }
            for (size_t k = 0; k < S; k++) { ct[k] = (uint8_t)(rn() & 255); tg[k] = 0; tg[S + k] = 255; mk[k] = 1; }
            const float zoom = mode == 1 ? .8f : mode == 2 ? .6f : 1.f; const int affine = mode == 3; const uint64_t as = 500 + (uint64_t)(sym * 4 + mode);
            sample_write_spatial_test(ct, tg, mk, P, o, 87.5f, 1.f / 31.f, 1, cyz, cxz, perm, flip, 1, 7, as, zoom, affine, 1, t4, h1, rec, T, M);
            float r[4 + 2 * 64]; sample_axis_record_spatial_test(r, o, P, 1, perm, flip, cyz, cxz, as, zoom, affine);
            const int ad = (int)r[0], du = ad == 0 ? 1 : 0, dv = ad == 2 ? 1 : 2; float e = 0; arcases++;
            for (int z = 0; z < P; z += 3) for (int y = 0; y < P; y += 3) for (int x = 0; x < P; x += 3) {
                const int w[3] = {z, y, x}; const float a = (float)w[du] - r[4 + 2 * w[ad]], b = (float)w[dv] - r[5 + 2 * w[ad]];
                const size_t k = ((size_t)z * P + y) * P + x; const float cu = h2f(t4[(1 + du) * S + k]), cv = h2f(t4[(1 + dv) * S + k]);
                if (cu * cu + cv * cv < 0.25f) continue;   /* (outside the source cube: zero) */
                const float d = fabsf(atan2f(a * cv - b * cu, a * cu + b * cv)); e = fmaxf(e, d);
            }
            worst = fmaxf(worst, e);
            if (!(e < 0.2f)) { if (fails < 5) fprintf(stderr, "FAIL: warped axis record vs radial channels: %.3f rad (sym %d mode %d)\n", e, sym, mode); fails++; }
        }
        printf("test_gpu_input: warped axis records: worst in-plane angle %.3f rad\n", worst);
        free(ct); free(tg); free(mk); free(T); free(M); free(rec); free(t4); free(h1);
    }
    if (!negs) { printf("test_gpu_input: FAIL: no reversed-direction samples\n"); return 1; }
    printf("test_gpu_input: %d scroll-axis records match the radial channels; %d samples with the direction reversed (radial_sign -1)\n", arcases, negs);
    printf("test_gpu_input: ok (%d cases bit-identical: symmetries x axis x fp16/bf16 x MX-fp8/fp4 x cube/slab/2 samples, plain and --half-res pack; %d of them warped: rotation + elastic, zoom in / out, affine)\n", cases, wcases);
    return 0;
}
