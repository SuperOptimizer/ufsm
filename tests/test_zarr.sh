#!/bin/sh
# Reads a local teacher region (volcomp+zstd sharded) and, if UFSM_NET=1, a shard of a published
# prob pyramid over HTTPS with the disk cache, and checks the two code paths agree with python/zarr
# when that is available. Exits nonzero on any failure.
# Always (2026-11-29: the teacher region left the desk with /vesuvius/usrm2, so the suite only printed SKIP): a make_wind_fixture CT
# (volcomp q 2, one 512 shard of 8 chunks) read through `ufsm info` / `ufsm read`: a 128^3 box across every chunk boundary and a box
# inside it agree voxel for voxel (python3 + numpy, when present) and are mostly nonzero.
# Outputs go to a per-run dir ($TMPDIR in the suite), so concurrent suites do not share them.
set -e
U=${B:-build}/ufsm; [ -x "$U" ] || U=./build/ufsm   # the suite's $B, else the release dir
T=$(mktemp -d "${TMPDIR:-/tmp}/ufsm-test-zarr.XXXXXX")
CACHE=${UFSM_CACHE:-$T/cache}
LOCAL_ROOT=/vesuvius/usrm2/teacher_regions
LOCAL_KEY=recto/region_10240_10240_10240.zarr
RAN=0
MF=$(dirname "$U")/make_wind_fixture
if [ -x "$MF" ]; then
    RAN=1
    "$MF" $T/fx 256 2 1 > $T/fx.log 2>&1 || { echo "FAIL: make_wind_fixture ($T/fx.log)"; exit 1; }
    $U info $T/fx ct/9.6 | grep -q 'shape 256 x 256 x 256' || { echo "FAIL: info on the fixture CT"; exit 1; }
    $U read $T/fx ct/9.6 60 40 20 128 128 128 $T/fa.raw > /dev/null
    $U read $T/fx ct/9.6 70 60 50 32 48 64 $T/fb.raw > /dev/null
    [ "$(stat -c %s $T/fa.raw)" = 2097152 ] && [ "$(stat -c %s $T/fb.raw)" = 98304 ] || { echo "FAIL: fixture read sizes"; exit 1; }
    if python3 -I -c "import numpy" 2>/dev/null; then
        python3 -I - $T/fa.raw $T/fb.raw <<'EOF'
import sys, numpy as np
a = np.fromfile(sys.argv[1], np.uint8).reshape(128, 128, 128); b = np.fromfile(sys.argv[2], np.uint8).reshape(32, 48, 64)
assert (a[10:42, 20:68, 30:94] == b).all(), "the inner box differs from the same voxels of the outer box"
assert (a > 0).mean() > 0.9, f"fixture CT mostly zero: {(a > 0).mean():.3f}"
print("fixture reads agree")
EOF
    fi
fi
if [ -d "$LOCAL_ROOT/$LOCAL_KEY" ]; then
    RAN=1
    $U info "$LOCAL_ROOT" "$LOCAL_KEY"
    $U read "$LOCAL_ROOT" "$LOCAL_KEY" 100 200 300 64 96 128 $T/local.raw
    [ "$(stat -c %s $T/local.raw)" = "786432" ]
    # cross-check against the python zarr + volcomp_zarr reader when installed
    PY=${UFSM_PY:-$HOME/usrm2/.venv/bin/python}; export VOLCOMP_LIB=${VOLCOMP_LIB:-$HOME/volume-compressor/build/release/libvolcomp.so}
    # strict-math build (-DUFSM_STRICT_MATH=ON, $BUILD/strict_math = 1): byte-identical; the default fast-math build decodes the lossy
    # chunks with a contracted / reassociated IDCT: +-1 on at most 1e-4 of the voxels (the codec's cross-build allowance)
    STRICT=$(cat "$(dirname "$B")/strict_math" 2>/dev/null || echo 0)
    if $PY -c "import zarr, volcomp_zarr" 2>/dev/null; then
        $PY - <<EOF
import math, numpy as np, zarr, volcomp_zarr
z = zarr.open("$LOCAL_ROOT/$LOCAL_KEY", mode="r")
ref = np.asarray(z[100:164, 200:296, 300:428]).ravel()
got = np.fromfile("$T/local.raw", np.uint8)
assert got.shape == ref.shape, "shape mismatch vs python reader"
if "$STRICT" == "1":
    assert np.array_equal(got, ref), "mismatch vs python reader"
else:
    d = np.abs(got.astype(np.int16) - ref.astype(np.int16))
    assert d.max() <= 1 and (d > 0).sum() <= math.ceil(1e-4 * d.size), f"mismatch vs python reader: {(d > 0).sum()} differ, worst {d.max()}"
print("local read matches python reader")
EOF
    fi
fi
if [ "${UFSM_NET:-0}" = "1" ]; then
    RAN=1
    ROOT=https://dl.ash2txt.org/community-uploads/forrest/volcomp
    KEY=PHerc0800/representations/predictions/surfaces/20250521135224-surface-20260925170000-surface-m7-L0-prob.zarr
    $U info "$ROOT" "$KEY" --cache "$CACHE"
    $U read "$ROOT" "$KEY/138.24" 700 250 250 64 64 64 $T/net.raw --cache "$CACHE"
    # second read must come from the cache: same bytes
    $U read "$ROOT" "$KEY/138.24" 700 250 250 64 64 64 $T/net2.raw --cache "$CACHE"
    cmp $T/net.raw $T/net2.raw
fi
rm -rf "$T"
[ $RAN = 1 ] || { echo "SKIP: test_zarr: no make_wind_fixture beside $U, no local teacher region ($LOCAL_ROOT/$LOCAL_KEY) and UFSM_NET not 1: nothing read"; exit 0; }
echo "zarr ok"
