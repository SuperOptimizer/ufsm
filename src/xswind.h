/* src/xswind.c: the harmonic "outwardness" of an axial slice (globwind 2026-11-28) */
#pragma once
#include <stdint.h>
/* psi on an H x W slice: Laplace on the scroll's cross-section (the material cells mk != 0 plus the gaps they enclose), 0 on a disk of
   radius rc cells around the axis cell (ay, ax; cell-index coordinates), 1 outside the scroll. grad psi points across the sheets, also
   where the radial direction from the axis runs along them (a flattened scroll's long faces and folds). malloc'd, H x W floats;
   nullptr on allocation failure. Single-threaded (callers parallelise over slices). */
float *xs_psi(const uint8_t *mk, int H, int W, double ay, double ax, int rc);
