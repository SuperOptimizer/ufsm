/* ufsm ink-agree: gated two-model pseudo ink labels for a self-training round (ledger #4, DESIGN 2026-11-29). Two ink maps of one surface
   (uint8 p x 255 TIFFs: A the student, e.g. E2D2's rendered voxel map; B the agreeing reader, e.g. reader3's ink-ext map) are sampled
   (nearest) onto the pixel grid of --like REF (the crop's labels.tif). A pixel is ink when A >= a_hi and B >= b_hi, no ink when A <= a_lo
   and B <= b_lo, unknown otherwise (A confident and B disagreeing, or A unsure). Out: --labels (255 ink / 0) and --mask (255 known)
   TIFFs of REF's size, the on-the-fly ink path's label window form. reader3's no-ink sits near 0.25 (koine label smoothing), hence
   B's own thresholds. */
#include "imgops.h"
#include "optcheck.h"
#include "tiffw.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *opt(int argc, char **argv, const char *name, const char *dflt) {
    for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(name))) return argv[i + 1];
    return dflt;
}
int cmd_ink_agree(int argc, char **argv) {
    const char *pa = opt(argc, argv, "--a", nullptr), *pb = opt(argc, argv, "--b", nullptr), *pr = opt(argc, argv, "--like", nullptr),
               *ol = opt(argc, argv, "--labels", nullptr), *om = opt(argc, argv, "--mask", nullptr);
    const double alo = atof(opt(argc, argv, "--a-lo", "0.1")), ahi = atof(opt(argc, argv, "--a-hi", "0.8")), blo = atof(opt(argc, argv, "--b-lo", "0.35")),
                 bhi = atof(opt(argc, argv, "--b-hi", "0.5"));
    if (!pa || !pb || !pr || !ol || !om || !(alo < ahi) || !(blo <= bhi)) {
        fprintf(stderr, "usage: ufsm ink-agree --a MAP_A.tif --b MAP_B.tif --like REF.tif --labels OUT.tif --mask OUT.tif [--a-lo 0.1 --a-hi 0.8 --b-lo 0.35 --b-hi 0.5]\n"
                        "  ink where A >= a_hi and B >= b_hi, no ink where A <= a_lo and B <= b_lo, unknown elsewhere; on REF's grid (nearest)\n");
        return 2; }
    int aw, ah, bw, bh, rw, rh;
    uint8_t *A = img_read_u8(pa, &aw, &ah), *B = img_read_u8(pb, &bw, &bh), *R = img_read_u8(pr, &rw, &rh);
    if (!A || !B || !R) { fprintf(stderr, "ink-agree: cannot read %s\n", !A ? pa : !B ? pb : pr); free(A); free(B); free(R); return 1; }
    uint8_t *L = calloc((size_t)rw * rh, 1), *M = calloc((size_t)rw * rh, 1);
    const int ahi8 = (int)(ahi * 255 + 0.5), alo8 = (int)(alo * 255 + 0.5), bhi8 = (int)(bhi * 255 + 0.5), blo8 = (int)(blo * 255 + 0.5);
    size_t nink = 0, nneg = 0, ndis = 0, nacon = 0;
    for (int r = 0; r < rh; r++) {
        const int ra = (int)(((double)r + 0.5) * ah / rh), rb = (int)(((double)r + 0.5) * bh / rh);
        for (int c = 0; c < rw; c++) {
            const int ca = (int)(((double)c + 0.5) * aw / rw), cb = (int)(((double)c + 0.5) * bw / rw);
            const int a = A[(size_t)ra * aw + ca], b = B[(size_t)rb * bw + cb]; const size_t k = (size_t)r * rw + c;
            if (a >= ahi8 || a <= alo8) nacon++;
            if (a >= ahi8 && b >= bhi8) { L[k] = 255; M[k] = 255; nink++; }
            else if (a <= alo8 && b <= blo8) { M[k] = 255; nneg++; }
            else if (a >= ahi8 || a <= alo8) ndis++;
        }
    }
    const int bad = tiffw_write(ol, rw, rh, 1, L, 1) || tiffw_write(om, rw, rh, 1, M, 1);
    const double n = (double)rw * rh;
    printf("ink-agree\t%s\tpx %d x %d\tink %.4f\tno-ink %.4f\tA confident %.4f\tB disagrees %.4f\n", pr, rw, rh, nink / n, nneg / n, nacon / n, nacon ? (double)ndis / nacon : 0.0);
    free(A); free(B); free(R); free(L); free(M);
    if (bad) { fprintf(stderr, "ink-agree: cannot write %s / %s\n", ol, om); return 1; }
    return 0;
}
