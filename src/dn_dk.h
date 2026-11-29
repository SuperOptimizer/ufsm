/* dino-train --dk: the relative-winding pair head (src/dn_dk.c) */
#pragma once
#include <stddef.h>
#include <stdint.h>
#define DK_C 10      /* classes: dk -4..4, |dk| >= 5 */
#define DK_MAXD 64
#define DK_MAXH 256
typedef struct { int D, H; size_t np; float *p, *g, *m, *v; long t; } dn_dk;   /* params [W1 H x 2D | b1 H | W2 C x H | b2 C], grads, Adam moments */
int dk_class(int code_i, int code_j);   /* the class of the pair's GT codes (winding_mod14 1..254), -1 unlabelled */
int dk_init(dn_dk *k, int D, int H, uint64_t seed);
void dk_free(dn_dk *k);
int dk_pairs(const int *code, const int *xyz, int n, float dmax, int npairs, uint64_t *rs, int *pi, int *pj);   /* labelled pairs within dmax, distance ~uniform */
double dk_loss_grad(dn_dk *k, const float *e, const int *code, const int *pi, const int *pj, int m, float w, float *ge, double *acc);
void dk_adam(dn_dk *k, float lr);
