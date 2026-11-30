/* dino-train GT SupCon points: a reservoir sample of up to cap labelled voxels (codes 1..254) in the window interior [m, P - m)^3,
   optionally only papyrus (raw CT ct > gate; gate < 0: every labelled voxel). Mesh labels include the voids between and inside
   sheets; anchors there teach the embedding the mesh's errors, not the papyrus (upstream dinovol issue; the SSL points were gated
   already). sel[k] = (z P + y) P + x, code[k]; returns the number of candidate voxels seen (the sample holds min(seen, cap)). The
   rng calls are the trainer's (the same sequence as before for gate < 0). */
#pragma once
#include <stdint.h>
#include <stddef.h>
static inline long dn_gt_reservoir(const uint8_t *codes, const uint8_t *ct, int P, int m, float gate, int cap, uint64_t *rs,
                                   uint64_t (*rnext)(uint64_t *), int *sel, int *code) {
    long seen = 0;
    for (int z = m; z < P - m; z++) for (int y = m; y < P - m; y++) {
        const size_t r0 = ((size_t)z * P + y) * P; const uint8_t *row = codes + r0, *crow = ct + r0;
        for (int x = m; x < P - m; x++) {
            const int c = row[x]; if (!c || c == 255) continue;
            if (gate >= 0 && crow[x] <= gate) continue;
            long k = seen++;
            if (k >= cap) { k = (long)(rnext(rs) % (uint64_t)seen); if (k >= cap) continue; }
            sel[k] = (int)(r0 + (size_t)x); code[k] = c;
        }
    }
    return seen;
}

/* dino-pfeats --emb 1 --interp 1 (2026-11-30): the distill head's cells read TRILINEARLY at a point. Cell k of an axis (cs voxels a cell, n cells) holds
   the head's output for voxels [k cs, (k + 1) cs), centre k cs + (cs - 1) / 2 (voxel index coordinates); a point at voxel coordinate v (window frame,
   the centre of its pool cube: lo + (K - 1) / 2) falls between cells i0 and i0 + 1 with weight f on the upper one. Clamped at the window's cells
   (i0 in [0, n - 2], f in [0, 1]; n == 1: i0 0, f 0). The nearest-cell read it replaces floors v / cs: two sheets < cs apart read one vector. */
static inline void dn_interp_stencil(double v, int cs, int n, int *i0, float *f) {
    double u = (v - 0.5 * (cs - 1)) / cs;
    if (n < 2) { *i0 = 0; *f = 0.f; return; }
    if (u < 0) u = 0;
    if (u > n - 1) u = n - 1;
    int k = (int)u; if (k > n - 2) k = n - 2;
    *i0 = k; *f = (float)(u - k);
}
