/* sources "recto": {"onfly": {"meshes": ..., "half": ...}} (2026-11-29, atlas: the dense recto / verso half labels): planar sheets at
   constant x, the axis far at -x (radial = +x), CT 200 papyrus / 0 void, 128^3 at level 0.
   - sheet A x 40..47: recto mesh x 40, verso mesh x 47: its recto half (x 40..42) 254, its verso half (x 45..47) 0 (x 43 / 44 depend on
     the stamps' rounding: not checked);
   - sheets B x 50..57 + C x 58..69 in contact: a recto mesh on B only, a verso mesh on C only: the radial sums exceed maxsum 14: 255;
   - sheet D x 80..87, no meshes: 255; every void voxel 255.
   test_mesh_half DIR */
#include "sources.h"
#include "store.h"
#include "tiffw.h"
#include "z3w.h"
#include "zarr3.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int fails;
static uint8_t ct_at(int x) { return (x >= 40 && x <= 47) || (x >= 50 && x <= 69) || (x >= 80 && x <= 87) ? 200 : 0; }
static void plane(const char *dir, float xv) {
    enum { W = 57, H = 57 }; static float X[W * H], Y[W * H], Z[W * H], Q[W * H];
    for (int r = 0; r < H; r++) for (int c = 0; c < W; c++) { X[r * W + c] = xv; Y[r * W + c] = (float)(8 + 2 * c); Z[r * W + c] = (float)(8 + 2 * r); Q[r * W + c] = 3.0f; }
    char qp[700]; snprintf(qp, sizeof qp, "%s/q.tif", dir);
    if (tifxyz_write(dir, W, H, X, Y, Z, 2, 2.4, -1, "test_mesh_half") || tiffw_write(qp, W, H, 3, Q, 1)) { fprintf(stderr, "FAIL: write %s\n", dir); fails++; }
}
int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: test_mesh_half DIR\n"); return 2; }
    const char *D = argv[1]; char p[600], q[700];
    store_global_init(); setenv("UFSM_MESHCODES_CPU", "1", 1);
    mkdir(D, 0755); snprintf(p, sizeof p, "%s/m", D); mkdir(p, 0755); snprintf(p, sizeof p, "%s/v", D); mkdir(p, 0755); snprintf(p, sizeof p, "%s/ct", D); mkdir(p, 0755);
    snprintf(q, sizeof q, "%s/ct/0", D);
    { const int64_t sh[3] = {128, 128, 128}; z3w *w = z3w_create(q, sh, 128, 0, 0, nullptr); uint8_t *d = malloc(128 * 128 * 128);
      for (int z = 0; z < 128; z++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) d[((size_t)z * 128 + y) * 128 + x] = ct_at(x);
      if (!w || z3w_write_shard(w, 0, 0, 0, d, 1)) { fprintf(stderr, "FAIL: z3w %s\n", q); return 1; }
      z3w_close(w); free(d); }
    snprintf(q, sizeof q, "%s/m/rA.tifxyz", D); plane(q, 40); snprintf(q, sizeof q, "%s/m/rB.tifxyz", D); plane(q, 50);
    snprintf(q, sizeof q, "%s/v/vA.tifxyz", D); plane(q, 47); snprintf(q, sizeof q, "%s/v/vC.tifxyz", D); plane(q, 69);
    char ax[700], sj[700]; snprintf(ax, sizeof ax, "%s/axis.json", D); snprintf(sj, sizeof sj, "%s/half.json", D);
    FILE *f = fopen(ax, "w"); fprintf(f, "{\"control_points\": [{\"z\": 0, \"y\": 64, \"x\": -100000}, {\"z\": 200, \"y\": 64, \"x\": -100000}]}\n"); fclose(f);
    f = fopen(sj, "w");
    fprintf(f, "{\"sources\": [{\"name\": \"half\", \"root\": \"%s\", \"ct\": \"ct\", \"um\": 2.4, \"iso\": 64, \"axis\": \"%s\", \"targets\": {\"recto\": {\"onfly\": "
               "{\"meshes\": {\"dir\": \"%s/m\", \"value\": \"q.tif\"}, \"half\": {\"dir\": \"%s/v\"}}}}}]}\n", D, ax, D, D);
    fclose(f);
    if (fails) return 1;
    sources *S = sources_load(sj);
    z3 *r = S ? S->src[0].tgt[CH_RECTO][0] : nullptr;
    if (!r || !S->src[0].tgt_prob254[CH_RECTO]) { fprintf(stderr, "FAIL: no prob254 recto target at level 0\n"); return 1; }
    size_t bad = 0, nrec = 0, nver = 0, nv = 0;
    for (int w = 0; w < 3; w++) {   /* windows straddling the volume's edges and the meshes' */
        const int64_t o[3] = {w * 20, w == 1 ? 0 : 30, w == 2 ? 70 : 0}, n[3] = {48, 96, 58};
        uint8_t *x = malloc((size_t)n[0] * n[1] * n[2]);
        if (!x || z3_read(r, o, n, x, 4)) { fprintf(stderr, "FAIL: read the half target\n"); return 1; }
        for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) for (int64_t xx = 0; xx < n[2]; xx++) {
            const int64_t Z = o[0] + z, Y = o[1] + y, X = o[2] + xx; const uint8_t g = x[((size_t)z * n[1] + y) * n[2] + xx];
            const int inner = Z >= 12 && Z <= 116 && Y >= 12 && Y <= 116;   /* (the meshes span 8..120) */
            int want = 255;
            if (inner && X >= 40 && X <= 42) want = 254;
            else if (inner && X >= 45 && X <= 47) want = 0;
            else if (inner && (X == 43 || X == 44)) continue;
            else if (!inner && X >= 40 && X <= 47) continue;   /* (the mesh rims) */
            nv++; nrec += g == 254; nver += g == 0;
            if (g != want) { if (bad < 5) fprintf(stderr, "  z %ld y %ld x %ld: %d, want %d\n", (long)Z, (long)Y, (long)X, g, want); bad++; }
        }
        free(x);
    }
    fprintf(stderr, "windows 3, %zu voxels checked, %zu recto half, %zu verso half, %zu differ\n", nv, nrec, nver, bad);
    if (bad || !nrec || !nver) { fprintf(stderr, "FAIL: the half labels\n"); fails++; }
    sources_free(S);
    fprintf(stderr, "%s\n", fails ? "test_mesh_half: FAILED" : "test_mesh_half: ok");
    return fails != 0;
}
