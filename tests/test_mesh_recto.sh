#!/usr/bin/env bash
# sources "recto": {"onfly": {"meshes": {...}, "thick", "known"}} (2026-11-28, atlas): the recto band from meshes on read. The meshes of
# tests/test_codes_onfly.sh, `ufsm raster` writes their stored level-0 codes and a CT (the grid meta); test_mesh_recto compares the
# target with a brute-force band of the stored codes (CPU stamp: byte for byte the raster's).
# Usage: test_mesh_recto.sh UFSM TEST_MESH_RECTO DIR
set -eu
U=$(readlink -f "$1"); T=$(readlink -f "$2"); D=$3; SRC=$(dirname "$(readlink -f "$0")")
rm -rf "$D"; mkdir -p "$D/m"; cd "$D"
sed -n '/^python3 - <<.PY.$/,/^PY$/p' "$SRC/test_codes_onfly.sh" > gen.sh; bash gen.sh
M=$(ls -d m/*.tifxyz)
"$U" raster st0 --shape 256,320,320 --um 2.4 --level 0 --binary 0 --levels 1 --threads 4 --shard 128 --value q.tif $M > r0.log 2>&1 || { echo "FAIL: raster ($D/r0.log)"; exit 1; }
"$U" raster ct --shape 256,320,320 --um 2.4 --levels 1 --threads 4 --shard 128 $M > rc.log 2>&1 || { echo "FAIL: raster ct ($D/rc.log)"; exit 1; }
P=$(pwd)
cat > recto.json <<J
{"sources": [{"name": "recto", "root": "$P", "ct": "ct", "um": 2.4, "targets": {"recto": {"onfly": {"meshes": {"dir": "$P/m", "value": "q.tif"}, "thick": 1, "known": 3}}}}]}
J
UFSM_MESHCODES_CPU=1 "$T" recto.json "$P/st0" 2.4 1 3 > t.log 2>&1 || { echo "FAIL: test_mesh_recto ($D/t.log)"; tail -6 t.log; exit 1; }
grep -E 'windows|voxels' t.log | tail -2
echo "test_mesh_recto: OK"
