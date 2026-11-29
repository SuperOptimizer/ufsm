/* src/xswind.h xs_psi (globwind 2026-11-28): its own unit, so count-field links it without the xs-wind command */
#include "xswind.h"
#include <stdlib.h>

/* ---- the harmonic "outwardness" psi: Laplace on the scroll's cross-section (papyrus plus the gaps it encloses), 0 on a core disk
   around the axis, 1 outside the scroll; grad psi crosses the sheets of a flattened scroll where the radial direction from the axis
   runs along them (the long flat faces' far ends, the folds) ---- */
float *xs_psi(const uint8_t *mk, int H, int W, double ay, double ax, int rc) {
    const size_t n = (size_t)H * W;
    uint8_t *ext = calloc(n, 1); uint32_t *q = malloc(n * 4); size_t qh = 0, qt = 0; if (!ext || !q) return nullptr;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if ((y == 0 || x == 0 || y == H - 1 || x == W - 1) && !mk[(size_t)y * W + x]) { ext[(size_t)y * W + x] = 1; q[qt++] = (uint32_t)((size_t)y * W + x); }
    while (qh < qt) { const size_t i = q[qh++]; const int y = (int)(i / W), x = (int)(i % W); const int ny[4] = {y - 1, y + 1, y, y}, nx[4] = {x, x, x - 1, x + 1};
        for (int k = 0; k < 4; k++) { if (ny[k] < 0 || nx[k] < 0 || ny[k] >= H || nx[k] >= W) continue; const size_t j = (size_t)ny[k] * W + nx[k]; if (ext[j] || mk[j]) continue; ext[j] = 1; q[qt++] = (uint32_t)j; } }
    free(q);
    /* coarse to fine SOR: level l pools 2^l cells (a pooled cell is exterior when all its cells are, core when its centre is) */
    float *P = nullptr; int Hp = 0, Wp = 0;
    for (int l = 4; l >= 0; l--) {
        const int f = 1 << l, Hl = (H + f - 1) / f, Wl = (W + f - 1) / f; const size_t nl = (size_t)Hl * Wl;
        uint8_t *fix = calloc(nl, 1); float *v = malloc(nl * 4); if (!fix || !v) return nullptr;
        for (int y = 0; y < Hl; y++) for (int x = 0; x < Wl; x++) {
            int allx = 1; for (int a = y * f; a < (y + 1) * f && a < H; a++) for (int b = x * f; b < (x + 1) * f && b < W; b++) if (!ext[(size_t)a * W + b]) allx = 0;
            const double dy = (y + 0.5) * f - 0.5 - ay, dx = (x + 0.5) * f - 0.5 - ax; const size_t i = (size_t)y * Wl + x;
            if (allx) { fix[i] = 1; v[i] = 1; } else if (dy * dy + dx * dx <= (double)(rc + f) * (rc + f)) { fix[i] = 1; v[i] = 0; }
            else v[i] = P ? P[(size_t)(y / 2 < Hp ? y / 2 : Hp - 1) * Wp + (x / 2 < Wp ? x / 2 : Wp - 1)] : 0.5f;
        }
        const int it = l == 4 ? 4000 : 600;
        for (int k = 0; k < it; k++) for (int c = 0; c < 2; c++) for (int y = 0; y < Hl; y++) for (int x = (y + c) & 1; x < Wl; x += 2) {
            const size_t i = (size_t)y * Wl + x; if (fix[i]) continue;
            double s = 0; int m = 0;
            if (y > 0) { s += v[i - Wl]; m++; } if (y + 1 < Hl) { s += v[i + Wl]; m++; } if (x > 0) { s += v[i - 1]; m++; } if (x + 1 < Wl) { s += v[i + 1]; m++; }
            v[i] += (float)(1.9 * (s / m - v[i]));
        }
        free(fix); free(P); P = v; Hp = Hl; Wp = Wl;
    }
    free(ext); return P;
}
