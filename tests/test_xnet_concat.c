/* test_xnet_concat: xconcat (channel concat of two fp16 NDHWC tensors) byte-exact against a host concat, on the 16-byte kernel
   (both channel counts % 8 == 0: 32 + 32 as atlas-mini's decoder, 8 + 24, 480 + 8) and the memcpy2D path (32 + 1, 3 + 5). */
#include "xnet.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int one(int n, int d, int h, int w, int ca, int cb) {
    const size_t rows = (size_t)n * d * h * w; uint16_t *a = malloc(rows * ca * 2), *b = malloc(rows * cb * 2), *y = malloc(rows * (ca + cb) * 2);
    uint32_t s = 12345u + ca * 77u + cb;
    for (size_t i = 0; i < rows * ca; i++) { s = s * 1664525u + 1013904223u; a[i] = (uint16_t)(s >> 16); }
    for (size_t i = 0; i < rows * cb; i++) { s = s * 1664525u + 1013904223u; b[i] = (uint16_t)(s >> 16); }
    xt ta = xt_new(n, d, h, w, ca), tb = xt_new(n, d, h, w, cb); xh2d(ta.p, a, rows * ca * 2); xh2d(tb.p, b, rows * cb * 2);
    xt ty = xconcat(ta, tb); xd2h(y, ty.p, rows * (ca + cb) * 2);
    size_t bad = 0;
    for (size_t r = 0; r < rows; r++) {
        bad += memcmp(y + r * (ca + cb), a + r * ca, (size_t)ca * 2) != 0;
        bad += memcmp(y + r * (ca + cb) + ca, b + r * cb, (size_t)cb * 2) != 0;
    }
    printf("%-5s %dx%dx%dx%d  %3d + %3d: %zu bad rows\n", bad ? "FAIL" : "ok", n, d, h, w, ca, cb, bad);
    xt_free(&ta); xt_free(&tb); xt_free(&ty); free(a); free(b); free(y);
    return bad != 0;
}
int main(void) {
    if (xnet_init(0)) { printf("SKIP: no GPU\n"); return 0; }
    int f = 0;
    f |= one(1, 32, 32, 32, 32, 32); f |= one(2, 9, 7, 13, 8, 24); f |= one(1, 4, 4, 4, 480, 8); f |= one(1, 16, 16, 16, 32, 1); f |= one(1, 5, 6, 7, 3, 5);
    printf("%s\n", f ? "FAIL" : "PASS");
    return f;
}
