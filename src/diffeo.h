/* ufsm spiral-diffeo (src/diffeo.c): the winding coordinate as an ideal spiral pulled back through a diffeomorphism of the box.
   The map phi: (r, theta, z) -> (R(r, theta, z), theta, z) moves points along the rays from the umbilicus only; R = p0 (U - U_c) + r_c
   with U(r) = A(theta, z) + rho0 * integral_{r_c}^{r} exp(g) dr. So dR / dr = exp(g) > 0 and det J = exp(g) R / r: invertible by
   construction (no clamping, no penalty). The ideal spiral S(R, theta) = R / p0 - dir theta / 2 pi pulled back is W = U - dir theta / 2 pi.
   Tangential components of a general 3-D map change S only by a radial-equivalent shift (S depends on theta linearly), so the radial
   map is the whole quotient that matters for the level sets: a sheet can move, tilt, thin or thicken, but a turn cannot appear or vanish
   without exp(g) doubling over a patch, which the elastic energy on g (its gradient on a coarse lattice) prices.
   Parameters: g on a (z, theta, r) lattice, A on (z, theta), log rho0. Data: the fit fields' phase (robust, confidence weighted), normals
   (sign-free, local basis), density; optional tether to an init model's U. Adam, analytic adjoint (dfo_gradcheck). */
#pragma once
#include "fit.h"

typedef struct {
    const fit_fields *f;            /* a field set (its own box frame) */
    double s, off[3];               /* primary box-local native point p is p * s + off in this set's box-local native frame */
    float w;                        /* weight of its phase / normal / density terms */
} dfo_src;

typedef struct {
    int dir;                        /* +1 / -1 (fit.h convention) */
    double dr, arc;                 /* polar grid: radial step and arc step at the mid radius, in field cells */
    double Lr, Lt, Lz;              /* g / A lattice spacing in field cells: radial, tangential (arc at the mid radius), z */
    int steps, init_steps, nstage;  /* Adam steps of the data stage(s), of the init-fit stage; stages (tangential lattice 2^(nstage-1) Lt .. Lt) */
    float lr_g, lr_a, lr_rho;
    float w_phase, w_normal, w_density, w_init;
    float phase_robust;             /* Cauchy scale in turns (0: plain 1 - cos) */
    float dens_huber, init_huber;   /* Huber scales: log density, turns */
    float reg_r, reg_t, reg_z, reg_0, reg_a;   /* elastic energy on g (first differences per axis, g^2) and A (second differences) */
    float init_reg;                 /* the energy's scale in the init-fit stage (the lattice first reproduces the init W) */
    float conf_min;
    int threads, verbose;
    const fit_model *init;          /* nullptr: the ideal spiral (rho0 from the density, A from the phase) */
    double init_s, init_off[3];     /* primary box-local native p is p * init_s + init_off in the init model's frame */
} dfo_cfg;

typedef struct {
    double eg_min, jac_min;         /* min exp(g) over the box's segments; min det J = exp(g) R / r */
    double pitch_um_med;            /* median local pitch 1 / (rho0 exp g) in um */
    double disagree0, disagree1;    /* share of confident phase (conf >= 0.5) more than 1/4 turn off W: at the start, at the end */
    double recount;                 /* share of box nodes whose integer moved vs the start (|dU - median| > 0.5 turn) */
    double init_nonmono;            /* share of the init model's radial segments with dU / dr <= 0 (not invertible), init only */
    double loss[6];                 /* total, phase, normal, density, init, reg */
    int nz, nt, nr, periodic;
    long long nodes, inside;
} dfo_stats;

dfo_cfg dfo_cfg_default(void);
/* fit; returns a fit_model (dir, one knot pitch 1 / rho0, delta on an L = h lattice) in the primary's frame, origin / um set by the caller */
fit_model *dfo_run(const dfo_src *src, int nsrc, const dfo_cfg *c, dfo_stats *st);
/* the analytic gradient against central differences on a small random problem; returns the number of parameters off (0 = pass) */
int dfo_gradcheck(int verbose);
int cmd_spiral_diffeo(int argc, char **argv);
