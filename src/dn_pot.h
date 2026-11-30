/* train --distill-far W (2026-11-30): the far-pair winding head with the ABSOLUTE integer winding (src/dn_pot.c). A small host MLP u(e) on a point's unit embedding
   (no position) is a potential in units of S turns; for two GT points of one window 1-3 mm apart its difference must equal their signed integer winding
   difference, (k_j - k_i) / 18 / S with k = round(18 q) the meshes' absolute winding (sources "wpts": fine code + coarse turn byte). A pair spans 5-60 turns
   (sheets 50-150 um apart): no aliasing, and u is consistent over pairs (a potential, not a pairwise MLP). Smooth-L1 (Huber) loss. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#define POT_MAXD 128
#define POT_MAXH 256
#define POT_NB 3   /* the accuracy bins: pair distance in thirds of [dmin, dmax] */
typedef struct { int D, H; size_t np; float *p, *g, *m, *v; long t; } dn_pot;   /* params [W1 H x D | b1 H | W2 H | b2 1], grads, Adam moments */
int pot_init(dn_pot *k, int D, int H, uint64_t seed);
void pot_free(dn_pot *k);
/* up to npairs pairs of the n anchors, distance in [dmin, dmax] voxels (~uniform over it), different winding (|dk| >= 1 code); returns the count */
int pot_pairs(const int *ak, const int *xyz, int n, float dmin, float dmax, int npairs, uint64_t *rs, int *pi, int *pj);
/* mean Huber(u_j - u_i - dk / 18 / S, delta) over the m pairs times w; k->g overwritten with d (w loss) / d params; ge [n][D] += d (w loss) / d e. acc (may be null,
   2 + 2 POT_NB + 2 doubles): [0] pairs, [1] with |error| < 1/2 turn, [2 + 2b] / [3 + 2b] per distance third, [8] sum |dk| turns, [9] sum |error| turns */
double pot_loss_grad(dn_pot *k, const float *e, const int *ak, const int *xyz, float dmin, float dmax, const int *pi, const int *pj, int m, float w, float S, float delta, float *ge, double *acc);
void pot_adam(dn_pot *k, float lr);
