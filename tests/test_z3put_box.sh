#!/bin/bash
# ufsm z3-put --box (2026-11-28, the mini-input A/B): two unaligned boxes pasted into one sparse array read back byte for byte (zero
# around them and between them, q 0 lossless); a third box touching a shard the first wrote is refused and leaves the array unchanged.
set -u
U=${1:?ufsm binary}; U=$(readlink -f "$U")
D=$(mktemp -d /tmp/test_z3put_box_XXXXXX)
fail() { echo "test_z3put_box: FAIL: $*" >&2; echo "(kept $D)" >&2; exit 1; }
python3 -I - "$D" <<'EOF' || fail "fixture"
import sys, numpy as np
d = sys.argv[1]; r = np.random.default_rng(5)
a = r.integers(1, 256, (100, 140, 90), dtype=np.uint8); a.tofile(d + "/a.raw")
b = r.integers(1, 256, (60, 70, 200), dtype=np.uint8); b.tofile(d + "/b.raw")
c = r.integers(1, 256, (10, 10, 10), dtype=np.uint8); c.tofile(d + "/c.raw")
v = np.zeros((512, 384, 400), np.uint8)
v[30:130, 10:150, 200:290] = a
v[300:360, 260:330, 150:350] = b
v.tofile(d + "/want.raw")
EOF
A="$D/s/arr"; mkdir -p "$D/s"
"$U" z3-put "$A" "$D/a.raw" --shape 512,384,400 --box 30,10,200,100,140,90 --q 0 > "$D/put.log" 2>&1 || fail "z3-put a ($D/put.log)"
"$U" z3-put "$A" "$D/b.raw" --shape 512,384,400 --box 300,260,150,60,70,200 --q 0 >> "$D/put.log" 2>&1 || fail "z3-put b ($D/put.log)"
"$U" z3-put "$A" "$D/c.raw" --shape 512,384,400 --box 120,140,280,10,10,10 --q 0 >> "$D/put.log" 2>&1 && fail "an overlapping box was accepted"
grep -q "exists" "$D/put.log" || fail "no refusal message ($D/put.log)"
"$U" read "$D/s" arr 0 0 0 512 384 400 "$D/got.raw" > "$D/read.log" 2>&1 || fail "read ($D/read.log)"
cmp -s "$D/want.raw" "$D/got.raw" || fail "read-back differs"
echo "test_z3put_box: PASS"
rm -rf "$D"
