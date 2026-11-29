#!/usr/bin/env bash
# train --erf-every N on a voxel net with head slabs (train.c erf_probe ret mode, 2026-11-29): the whole-window ERF probe runs every N steps
# on the first GPU and training goes on unchanged: the "erf step S" lines appear at steps 2 and 4 with finite ratios, and the loss / gn of
# every step line equal a run without the probe (the probe restores its perturbed input rows and unfreezes GroupNorm; --det 1).
# Usage: test_erf_vox.sh UFSM MAKE_WIND_FIXTURE DIR
set -eu
U=$(readlink -f "$1"); MF=$(readlink -f "$2"); D=$3
case "$D" in /*/*) ;; *) echo "test_erf_vox: DIR must be an absolute path below / ($D)"; exit 2;; esac
rm -rf -- "$D"; mkdir -p "$D"; cd "$D"
"$MF" fx 320 2 1 > fx.log 2>&1
fail() { echo "FAIL: $*"; exit 1; }
C=(--task unwrap2 --levels 1 --B 1 --gpus 0 --workers 2 --sampler-slots 2 --val-batches 0 --val-every 100000 --log-every 1 --ckpt-every 1000 --fp4 2
   --input-prec 8 --warmup 0 --seed 5 --wind4-tile 0 --widths 16,32,64 --det 1 --sched wsd --cooldown 0 --opt muon --muon-lr 0.002 --lr 0.001 --P 64 --steps 4)
"$U" train fx/sources-ink.json --out a "${C[@]}" > a.log 2>&1 || fail "plain run ($D/a.log)"
"$U" train fx/sources-ink.json --out b "${C[@]}" --erf-every 2 > b.log 2>&1 || fail "probe run ($D/b.log)"
[ "$(grep -c '^erf step [24]: corner / centre mean [0-9.]* min [0-9.]*' b.log)" = 2 ] || fail "no erf step 2 / 4 lines ($D/b.log)"
k() { sed -nE 's/^(step +[0-9]+ .* loss [^ ]+) .* (gn [^ ]+) .*/\1 \2/p' "$1"; }
[ "$(k a.log | wc -l)" -ge 3 ] || fail "step lines ($D/a.log)"
cmp -s <(k a.log) <(k b.log) || fail "the probe changed training: $(diff <(k a.log) <(k b.log) | head -2 | tr '\n' ' ')"
echo "test_erf_vox: OK ($(grep '^erf step 4' b.log))"
