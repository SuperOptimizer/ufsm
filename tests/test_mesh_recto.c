/* sources "recto": {"onfly": {"meshes": ...}} (2026-11-28, atlas; tests/test_mesh_recto.sh makes the meshes and the stored codes):
   test_mesh_recto RECTO.json CODES-ROOT CODES-KEY THICK KNOWN: the source's recto target (level 0) == a brute-force band of the stored codes
   (254 within THICK voxels (Euclidean) of a nonzero code, else 0 within KNOWN (a cube), else 255) over windows that straddle the edges. */
#include "sources.h"
#include "store.h"
#include "zarr3.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 6 && argc != 8) { fprintf(stderr, "usage: test_mesh_recto RECTO.json CODES-ROOT CODES-KEY THICK KNOWN [NEG-ROOT NEG-KEY]\n"); return 2; }
    store_global_init();
    sources *S = sources_load(argv[1]); store *cs = store_open(argv[2]); z3 *cz = cs ? z3_open(cs, argv[3], nullptr) : nullptr;
    if (!S || !cz) { fprintf(stderr, "FAIL: sources_load / the stored codes\n"); return 1; }
    const int T = atoi(argv[4]), K = atoi(argv[5]);
    z3 *r = S->src[0].tgt[CH_RECTO][0];
    if (!r || !S->src[0].tgt_prob254[CH_RECTO]) { fprintf(stderr, "FAIL: no prob254 recto target at level 0\n"); return 1; }
    const z3_meta *m = z3_meta_of(cz); const int64_t *sh = m->shape;
    uint8_t *C = malloc((size_t)sh[0] * sh[1] * sh[2]); const int64_t o0[3] = {0, 0, 0};
    if (!C || z3_read(cz, o0, sh, C, 4)) { fprintf(stderr, "FAIL: read the codes\n"); return 1; }
    uint8_t *G = nullptr;   /* the negatives' codes ("neg": 0 within THICK, 255 where a positive is there too) */
    if (argc == 8) { store *gs = store_open(argv[6]); z3 *gz = gs ? z3_open(gs, argv[7], nullptr) : nullptr; G = malloc((size_t)sh[0] * sh[1] * sh[2]);
                     if (!gz || !G || z3_read(gz, o0, sh, G, 4)) { fprintf(stderr, "FAIL: read the neg codes\n"); return 1; }
                     z3_close(gz);
                     if (S->src[0].radial_sign != -1) { fprintf(stderr, "FAIL: radial_sign %d (want -1)\n", S->src[0].radial_sign); return 1; } }
    size_t nboth = 0;
    int fails = 0; size_t nd = 0, npos = 0, nneg = 0, nv = 0;
    for (int w = 0; w < 5; w++) {
        int64_t o[3], n[3];
        for (int d = 0; d < 3; d++) { n[d] = sh[d] / 3 + 7; o[d] = w == 0 ? 0 : w == 1 ? sh[d] - n[d] : (int64_t)((w * 41 + d * 59) % (int)(sh[d] - n[d] + 1)); }
        const size_t v = (size_t)n[0] * n[1] * n[2]; uint8_t *x = malloc(v);
        if (!x || z3_read(r, o, n, x, 4)) { fprintf(stderr, "FAIL: read the recto target\n"); return 1; }
        for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) for (int64_t xx = 0; xx < n[2]; xx++) {
            const int64_t Z = o[0] + z, Y = o[1] + y, X = o[2] + xx; int near = 0, cube = 0, gn = 0;
            for (int a = -K; a <= K; a++) for (int b = -K; b <= K; b++) for (int c = -K; c <= K; c++) {
                const int64_t p = Z + a, q = Y + b, s = X + c;
                if (p < 0 || q < 0 || s < 0 || p >= sh[0] || q >= sh[1] || s >= sh[2]) continue;
                const size_t k = ((size_t)p * sh[1] + q) * sh[2] + s;
                if (G && G[k] && a * a + b * b + c * c <= T * T) gn = 1;
                if (!C[k]) continue;
                cube = 1; if (a * a + b * b + c * c <= T * T) near = 1;
            }
            uint8_t want = near ? 254 : cube ? 0 : 255; if (gn) { nboth += near; want = near ? 255 : 0; }
            const uint8_t got = x[((size_t)z * n[1] + y) * n[2] + xx];
            nd += want != got; npos += want == 254; nneg += want == 0; nv++;
        }
        free(x);
    }
    fprintf(stderr, "windows: 5, %zu voxels, %zu recto, %zu known not recto (%zu positive and negative), %zu differ\n", nv, npos, nneg, nboth, nd);
    if (nd || !npos || !nneg) { fprintf(stderr, "FAIL: the recto band differs from the stored codes' (or is empty)\n"); fails++; }
    free(C); free(G); z3_close(cz); sources_free(S);
    fprintf(stderr, "%s\n", fails ? "test_mesh_recto: FAILED" : "test_mesh_recto: ok");
    return fails != 0;
}
