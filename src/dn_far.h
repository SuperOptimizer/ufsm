/* train --distill-far W: the far-pair winding-difference head (src/dn_far.c, 2026-11-30). A small host MLP reads the unit embeddings of two GT points of one
   window, 1-3 mm apart (no positions: the difference is solvable only from far context), and predicts their winding difference mod 4 turns as a point
   on the circle (cos, sin of 2 pi dw / 4). Codes: unwrap2's component << 8 | w4 byte (63 codes a turn, 252 = 4 turns); pairs only within one component. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#define FAR_MAXD 128
#define FAR_MAXH 256
#define FAR_NB 3   /* the accuracy bins: pair distance in thirds of [dmin, dmax] (1-3 mm: 1-1.67, 1.67-2.33, 2.33-3 mm) */
typedef struct { int D, H; size_t np; float *p, *g, *m, *v; long t; } dn_far;   /* params [W1 H x 2D | b1 H | W2 2 x H | b2 2], grads, Adam moments */
int far_init(dn_far *k, int D, int H, uint64_t seed);
void far_free(dn_far *k);
/* the target angle of a pair (radians, wrapped difference of the w4 bytes), NAN when the codes are in different components or unlabelled */
double far_angle(int code_i, int code_j);
/* up to npairs pairs of the n anchors, one component, distance in [dmin, dmax] voxels (~uniform over it); returns the count */
int far_pairs(const int *code, const int *xyz, int n, float dmin, float dmax, int npairs, uint64_t *rs, int *pi, int *pj);
/* mean (1 - cos(error)) over the m pairs times w; k->g overwritten with d (w loss) / d params; ge [n][D] += d (w loss) / d e. acc[0] pairs, acc[1] correct
   (|error| < 1/2 turn of 4 = pi / 4), acc[2 + 2b] pairs and acc[3 + 2b] correct per distance third b (acc: 2 + 2 FAR_NB doubles, may be null) */
double far_loss_grad(dn_far *k, const float *e, const int *code, const int *xyz, float dmin, float dmax, const int *pi, const int *pj, int m, float w, float *ge, double *acc);
void far_adam(dn_far *k, float lr);
