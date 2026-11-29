#!/usr/bin/env bash
# train --ckpt-every 0 --val-every 0 (2026-11-29, podink's static-image train: `step % ckpt_every` was a SIGFPE right after step 1):
# 0 means "only at the end / on a stop". A 3-step train exits 0 with 3 step lines and writes last.ckpt at step 3;
# --log-every 0, --P 0 and --B 0 are refused (rc 2) before any step.
# Usage: test_train_every0.sh UFSM MAKE_WIND_FIXTURE DIR
set -u
U=$(readlink -f "$1"); MF=$(readlink -f "$2"); D=$3
rm -rf "$D"; mkdir -p "$D"; cd "$D" || exit 1
fail() { echo "FAIL: $*"; exit 1; }
"$MF" fx 256 2 1 > fx.log 2>&1 || fail "fixture ($D/fx.log)"
C=(--task unwrap2 --levels 1 --P 64 --B 1 --gpus 0 --workers 2 --sampler-slots 4 --val-batches 1 --val-train-ok 1 --log-every 1 --fp4 2
   --input-prec 8 --warmup 0 --seed 5 --wind4-tile 0 --widths 16,32,64 --steps 3)
"$U" train fx/sources.json --out a "${C[@]}" --ckpt-every 0 --val-every 0 > a.log 2>&1; rc=$?
[ $rc = 0 ] || fail "train --ckpt-every 0 --val-every 0: rc $rc ($D/a.log)"
[ -s a/last.ckpt ] || fail "no last.ckpt ($D/a)"
head -c 4096 a/last.ckpt | grep -aq '"step":3[,}]' || fail "last.ckpt is not step 3: $(head -c 4096 a/last.ckpt | grep -ao '"step":[0-9]*')"
[ "$(grep -c '^step ' a.log)" = 3 ] || fail "want 3 step lines ($D/a.log)"
for f in "--log-every 0" "--P 0" "--B 0"; do
  read -r k v <<< "$f"
  "$U" train fx/sources.json --out r $k $v "${C[@]}" > r.log 2>&1; rc=$?
  [ $rc = 2 ] || fail "$f: rc $rc, want 2 ($D/r.log)"
  grep -q '^step ' r.log && fail "$f: trained ($D/r.log)"
done
echo "test_train_every0: ok"
