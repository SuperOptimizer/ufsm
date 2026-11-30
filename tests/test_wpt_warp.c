/* sample_wpt_warp (2026-11-30, src/sample_emb.c): the GT winding points of a warped window, the window's cell centres pulled into the
   source window. Codes encode the source z (code = 1 + z, labelled where (z + y + x) % 3 == 0), so each returned point must carry the
   source z the sampler's own warp pulls its window voxel from (spatial_aug_make + spatial_aug_pull, then the cube symmetry as sample.c
   applies it: source axis perm[d] = flip[d] ? P - 1 - U_d : U_d) within 1.5 voxels (the pulled position rounded, then the +-1 search; 1 without a warp). Also:
   src[k] holds that code; the CT gate drops unlabelled papyrus; the reservoir caps at cap. */
#include "sample_emb.h"
#include "spatial_augment.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint64_t rn(uint64_t *s) { *s += 0x9E3779B97F4A7C15ull; uint64_t z = *s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static int run(const char *what, int P, const int perm[3], const int flip[3], const spatial_aug *sa, int cap, float gate, double tol, int want_min) {
    const size_t p3 = (size_t)P * P * P; uint8_t *codes = calloc(p3, 1), *ct = malloc(p3);
    for (int z = 0; z < P; z++) for (int y = 0; y < P; y++) for (int x = 0; x < P; x++) {
        const size_t q = ((size_t)z * P + y) * P + x; if ((z + y + x) % 3 == 0) codes[q] = (uint8_t)(1 + z); ct[q] = (uint8_t)(x < P / 2 ? 200 : 50); }
    int *sel = malloc(cap * 4), *cd = malloc(cap * 4), *src = malloc(cap * 4); uint64_t rs = 7;
    const long seen = sample_wpt_warp(codes, ct, P, gate, perm, flip, sa, cap, &rs, rn, sel, cd, src);
    const int n = seen < cap ? (int)seen : cap; int bad = 0; double worst = 0;
    float *tab = sa && sa->active ? malloc(6 * (size_t)P * sizeof *tab) : nullptr; if (tab) spatial_aug_tables(sa, tab);
    for (int k = 0; k < n; k++) {
        const int w[3] = {sel[k] / (P * P), sel[k] / P % P, sel[k] % P};
        float U[3] = {(float)w[0], (float)w[1], (float)w[2]}, jac[3];
        if (tab) spatial_aug_pull(sa, tab, w[0], w[1], w[2], U, jac);
        float s[3]; for (int d = 0; d < 3; d++) s[perm[d]] = flip[d] ? P - 1 - U[d] : U[d];
        const double e = fabs((cd[k] - 1) - s[0]); if (e > worst) worst = e;
        if (e > tol) bad++;
        if (codes[src[k]] != cd[k]) bad++;
        if (gate >= 0 && ct[src[k]] <= gate) bad++;
    }
    const int ok = !bad && n >= want_min && n <= cap && seen >= n;
    printf("%-34s %ld candidates, %d kept, worst |z - code| %.2f%s\n", what, seen, n, worst, ok ? "" : "  FAIL");
    free(codes); free(ct); free(sel); free(cd); free(src); free(tab);
    return !ok;
}
int main(void) {
    const int P = 64, id[3] = {0, 1, 2}, nf[3] = {0, 0, 0}, pm[3] = {2, 0, 1}, fl[3] = {1, 0, 1};
    int bad = 0;
    bad += run("no warp, identity symmetry", P, id, nf, nullptr, 4096, -1.f, 1.0, 1000);
    bad += run("no warp, permuted + flipped", P, pm, fl, nullptr, 4096, -1.f, 1.0, 1000);
    spatial_aug a; spatial_aug_make(&a, 12345, P, 25.f, 1.f, 3.f, 1.f);
    if (!a.active) { printf("spatial_aug_make: no warp drawn  FAIL\n"); return 1; }
    bad += run("warp (rot 25 deg, elastic 3)", P, pm, fl, &a, 4096, -1.f, 1.51, 500);
    bad += run("warp, CT gate 100", P, id, nf, &a, 4096, 100.f, 1.51, 200);
    bad += run("warp, reservoir cap 64", P, pm, fl, &a, 64, -1.f, 1.51, 64);
    printf(bad ? "FAILED\n" : "ok\n");
    return bad != 0;
}
