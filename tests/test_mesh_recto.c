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
    if (argc != 6) { fprintf(stderr, "usage: test_mesh_recto RECTO.json CODES-ROOT CODES-KEY THICK KNOWN\n"); return 2; }
    store_global_init();
    sources *S = sources_load(argv[1]); store *cs = store_open(argv[2]); z3 *cz = cs ? z3_open(cs, argv[3], nullptr) : nullptr;
    if (!S || !cz) { fprintf(stderr, "FAIL: sources_load / the stored codes\n"); return 1; }
    const int T = atoi(argv[4]), K = atoi(argv[5]);
    z3 *r = S->src[0].tgt[CH_RECTO][0];
    if (!r || !S->src[0].tgt_prob254[CH_RECTO]) { fprintf(stderr, "FAIL: no prob254 recto target at level 0\n"); return 1; }
    const z3_meta *m = z3_meta_of(cz); const int64_t *sh = m->shape;
    uint8_t *C = malloc((size_t)sh[0] * sh[1] * sh[2]); const int64_t o0[3] = {0, 0, 0};
    if (!C || z3_read(cz, o0, sh, C, 4)) { fprintf(stderr, "FAIL: read the codes\n"); return 1; }
    int fails = 0; size_t nd = 0, npos = 0, nneg = 0, nv = 0;
    for (int w = 0; w < 5; w++) {
        int64_t o[3], n[3];
        for (int d = 0; d < 3; d++) { n[d] = sh[d] / 3 + 7; o[d] = w == 0 ? 0 : w == 1 ? sh[d] - n[d] : (int64_t)((w * 41 + d * 59) % (int)(sh[d] - n[d] + 1)); }
        const size_t v = (size_t)n[0] * n[1] * n[2]; uint8_t *x = malloc(v);
        if (!x || z3_read(r, o, n, x, 4)) { fprintf(stderr, "FAIL: read the recto target\n"); return 1; }
        for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) for (int64_t xx = 0; xx < n[2]; xx++) {
            const int64_t Z = o[0] + z, Y = o[1] + y, X = o[2] + xx; int near = 0, cube = 0;
            for (int a = -K; a <= K; a++) for (int b = -K; b <= K; b++) for (int c = -K; c <= K; c++) {
                const int64_t p = Z + a, q = Y + b, s = X + c;
                if (p < 0 || q < 0 || s < 0 || p >= sh[0] || q >= sh[1] || s >= sh[2] || !C[((size_t)p * sh[1] + q) * sh[2] + s]) continue;
                cube = 1; if (a * a + b * b + c * c <= T * T) near = 1;
            }
            const uint8_t want = near ? 254 : cube ? 0 : 255, got = x[((size_t)z * n[1] + y) * n[2] + xx];
            nd += want != got; npos += want == 254; nneg += want == 0; nv++;
        }
        free(x);
    }
    fprintf(stderr, "windows: 5, %zu voxels, %zu recto, %zu known not recto, %zu differ\n", nv, npos, nneg, nd);
    if (nd || !npos || !nneg) { fprintf(stderr, "FAIL: the recto band differs from the stored codes' (or is empty)\n"); fails++; }
    free(C); z3_close(cz); sources_free(S);
    fprintf(stderr, "%s\n", fails ? "test_mesh_recto: FAILED" : "test_mesh_recto: ok");
    return fails != 0;
}
