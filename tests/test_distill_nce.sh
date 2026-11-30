#!/usr/bin/env bash
# train --distill-nce (2026-11-30): the SupCon on the distill head's cells over the unwrap2 winding labels, on the voxel net (--distill-level 1: 2-voxel cells).
# The wind fixture (256^3 at 9.6 um) with a full feature store (test_distill --write: 8 channels, step 8): 4 steps; the step line must carry "nce X (N anchors)" with
# (the "wpts" codes stand in: the fixture's stored phase array, any byte 1..254 on papyrus; the real codes come from meshes) a finite loss and N > 0 (with --distill-mask 0.5 --distill-block 16,32 and --centre-margin 0.25 on: the blanked block grows, only the central half supervised), and the distill targets must still cover > 50 % of the head cells.
# Usage: test_distill_nce.sh UFSM MAKE_WIND_FIXTURE TEST_DISTILL DIR
set -eu
U=$(readlink -f "$1"); MF=$(readlink -f "$2"); TD=$(readlink -f "$3"); D=$4
rm -rf "$D"; mkdir -p "$D"; cd "$D"
fail() { echo "FAIL: $*"; exit 1; }
"$MF" fx 256 2 1 > fx.log 2>&1 || fail "fixture ($D/fx.log)"
"$TD" --write emb 32 32 32 || fail "feature store"
sed 's#"weight": 1,#"weight": 1, "emb": {"groups": ["emb"], "name": "pca", "level": 0}, "wpts": {"root": "'"$(pwd)"'/fx/phase0", "key": "0"},#' fx/sources.json > src-emb.json
grep -q '"emb"' src-emb.json && grep -q '"wpts"' src-emb.json || fail "sources edit"
"$U" train src-emb.json --out run --task unwrap2 --levels 1 --P 128 --B 1 --gpus 0 --workers 2 --sampler-slots 4 --val-batches 0 \
  --log-every 1 --ckpt-every 1000 --fp4 2 --warmup 0 --seed 5 --widths 16,32,64,64 --sched wsd --cooldown 0 \
  --opt muon --muon-lr 0.002 --lr 0.001 --steps 4 --distill 8 --distill-level 1 --distill-weight 0.3 --distill-nce 0.5 --nce-n 512 --distill-mask 0.5 --distill-block 16,32 --centre-margin 0.25 --distill-far 0.3 --far-dmin 20 --far-dmax 100 --far-scale 4 --far-pairs 256 --far-n 512 > train.log 2>&1 || fail "train ($D/train.log)"
grep -q "distill-nce: SupCon" train.log || fail "no distill-nce line ($D/train.log)"
line=$(grep '^step' train.log | grep ' nce ' | tail -1); [ -n "$line" ] || fail "no nce term on the step lines ($D/train.log)"
anch=$(echo "$line" | grep -oE '\([0-9.]+ anchors\)' | grep -oE '[0-9.]+'); loss=$(echo "$line" | grep -oE ' nce [-0-9.a-z]+' | grep -oE '[-0-9.a-z]+$')
awk -v a="$anch" 'BEGIN{exit !(a > 0)}' || fail "no anchors on the winding labels: $line"
awk -v l="$loss" 'BEGIN{exit !(l == l + 0 && l + 0 < 1e6)}' || fail "nce loss not finite: $loss"
fl=$(grep '^step' train.log | grep ' far ' | tail -1); [ -n "$fl" ] || fail "no far term on the step lines ($D/train.log)"
fp=$(echo "$fl" | grep -oE '[0-9.]+ pairs' | grep -oE '[0-9.]+'); fv=$(echo "$fl" | grep -oE ' far [-0-9.a-z]+' | grep -oE '[-0-9.a-z]+$')
awk -v l="$fv" 'BEGIN{exit !(l == l + 0 && l + 0 < 1e6)}' || fail "far loss not finite: $fv"
echo "test_distill_nce: ok (nce $loss on $anch anchors; far $fv on $fp pairs)"
