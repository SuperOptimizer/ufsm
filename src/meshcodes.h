/* Winding codes on the fly from q-assigned surface meshes (2026-11-11): a derived array (zarr3.h z3_open_derived) whose z3_read(o, n)
   rasterises the quads of <dir>/NAME.tifxyz (x / y / z.tif + the per-vertex winding <value>, e.g. q.tif) that reach the box, on the grid of
   CT level `level`: byte for byte the output of `ufsm raster --value q.tif --binary 0 --level L` (src/ingest.c raster_shard), so no codes
   raster is stored (Paris 4 June at 2.4 um: ~170 GB; at 1.129 um ~770 GB; the meshes are 5.8 GB). The rule is order-defined and kept:
   samples run in (mesh by name, 32 x 32 tile, row, column, a, b) order; a voxel takes the first sample's code and becomes 255 when a
   later sample is more than 4 codes (1/4 turn) from it.
   map: a ufsm reg map (reg.json) whose coarse scan is the meshes' scan: every vertex goes through rmap_c2f (level-0 x, y, z) into the
   fine scan first (the 1.129 um twins); nullptr = the meshes' own scan.
   ct_level: an open array of the target level (meta only: shape, chunk / shard grid); taken over (closed on failure too).
   The known extent (z3_derived_extent: the sampler's draw cells) is the chunks the tiles' bounds reach.
   gpu: the stamp's device for the process: 0 keep the default (the GPU stamp on $UFSM_MESHCODES_GPU, default 0; $UFSM_MESHCODES_CPU=1 or
   a binary without nn_mcodes.o: the CPU), D + 1 GPU D, -1 the CPU (mesh_codes_gpu_config); -2: the COARSE array of the same meshes (2026-11-30, train's absolute winding
   points): byte 1 + floor(round(18 q) / 252) + 100 (1 = below, 254 = above the range), the first sample's, CPU stamp; with the fine array's code c (1 + k mod 252):
   the absolute k = round(18 q) = 252 (byte - 101) + c - 1. Both stamps are byte-identical (test_codes_onfly). */
#pragma once
#include "zarr3.h"
z3 *mesh_codes_open(const char *dir, const char *value, const char *map, int level, z3 *ct_level, int gpu);
/* a cache key for values derived from this array (dcache): "meshcodes-v1-<hash of every input: each mesh's TIFF sizes + mtimes, the value
   name, the map and its field>-L<level>"; the caller appends its own rule parameters (e.g. the pair radius). Lives as long as z. */
const char *mesh_codes_key(const z3 *z);
void mesh_codes_gpu_config(int dev);   /* the stamp on GPU dev (< 0: the CPU) for every mesh codes array of the process */
/* the codes of the box o / n of a mesh codes array z stamped on the device straight into the box at dof (z, y, x) of the dn-shaped device
   array dst on device ddev (the pair rule's tile; nothing copied down, w24 2026-11-27). 0 ok; 2 no mesh tile reaches the box (dst untouched);
   -2 not a mesh codes array / the stamp not on that GPU (the caller reads on the host); -1 a failure */
int mesh_codes_stamp_dev(z3 *z, const int64_t o[3], const int64_t n[3], uint8_t *dst, int ddev, const int dn[3], const int dof[3]);
int mesh_codes_opened(void);   /* mesh codes arrays opened so far (the trainer's planner keeps the device stamp's buffers free when > 0) */
void mesh_codes_stats(uint64_t *gpu_reads, uint64_t *cpu_reads, uint64_t *gpu_fail, double *gpu_s, double *cpu_s);
int cmd_codes_onfly(int argc, char **argv);   /* ufsm codes-onfly: the derived codes over windows, ms and byte diffs vs a stored raster */
