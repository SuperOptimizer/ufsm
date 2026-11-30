#!/usr/bin/env bash
# train --blank A,B,FRAC (2026-11-30, the try9 receptive-field A/B) on the latent net (--lat 4 with a fitted basis, --lat-guide 3, the
# streamed head: try9's input path): FRAC of the window's blocks zeroed in the CT channel (UFSM_BLANK_CHECK: the zero share near FRAC, the
# block growing A -> B), the losses at lr 0 differ from the unblanked run from step 1 (the net sees the mask; the labels are kept), the CT
# slab rewrite is off (it would undo the mask under the head). --centre-margin 0.25 on unwrap2 through the head-slab path changes the
# losses at lr 0 (11-30: the fill ran after the head-slab pass returned, so the margin was ignored there). --blank with --distill-mask refused.
# --pot-w on the latent net with every window warped: points through the warp, a finite far term (below).
# Usage: test_blank.sh UFSM MAKE_WIND_FIXTURE DIR
set -eu
U=$(readlink -f "$1"); MF=$(readlink -f "$2"); D=$3
rm -rf "$D"; mkdir -p "$D"; cd "$D"
fail() { echo "FAIL: $*"; exit 1; }
"$MF" fx 256 2 1 > fx.log 2>&1 || fail "fixture ($D/fx.log)"
C=(--task unwrap2 --levels 1 --P 128 --B 1 --gpus 0 --workers 2 --sampler-slots 4 --val-batches 0 --val-every 1000 --log-every 1 --ckpt-every 1000
   --fp4 2 --input-prec 8 --warmup 0 --wind4-tile 0 --seed 5 --det 1)
"$U" train fx/sources.json --out fit "${C[@]}" --widths 32,64,128 --steps 20 --lat 4 --lat-fit "$D/basis.lcb" --lat-fit-n 8 > fit.log 2>&1 || fail "lat-fit ($D/fit.log)"
L=(--widths 16,32,64 --lat 4 --lat-basis "$D/basis.lcb" --lat-c 29 --lat-step 0.25 --lat-guide 3 --fstem 16 --fstem-drop 0 --lr 0 --muon-lr 0 --steps 4)
"$U" train fx/sources.json --out a "${C[@]}" "${L[@]}" > a.log 2>&1 || fail "plain ($D/a.log)"
UFSM_BLANK_CHECK=1 "$U" train fx/sources.json --out b "${C[@]}" "${L[@]}" --blank 16,32,0.25 > b.log 2>&1 || fail "--blank ($D/b.log)"
"$U" train fx/sources.json --out c "${C[@]}" "${L[@]}" --centre-margin 0.25 > c.log 2>&1 || fail "--centre-margin ($D/c.log)"
grep -q '^blank: 25% of the window' b.log || fail "no blank line ($D/b.log)"
n=$(grep -c '^blank check' b.log); [ "$n" -ge 4 ] || fail "$n blank checks, want one per step ($D/b.log)"
grep '^blank check' b.log | awk '{for (i = 1; i <= NF; i++) if ($i ~ /%$/) { v = $i + 0; if (v < 10 || v > 45) bad = 1 } } END {exit bad}' || fail "zero share far from 25 %: $(grep '^blank check' b.log | tr '\n' ' ')"
first=$(grep '^blank check' b.log | head -1 | grep -oE 'block [0-9]+' | grep -oE '[0-9]+'); last=$(grep '^blank check' b.log | tail -1 | grep -oE 'block [0-9]+' | grep -oE '[0-9]+')
[ "$first" = 16 ] && [ "$last" = 32 ] || fail "the block did not grow 16 -> 32 ($first -> $last)"
losses() { grep '^step ' "$1" | sed -E 's/[0-9.]+ ?(ms|s)\b//g; s/(lr|mlr|t|it\/s|win\/s|gn) [0-9.e+-]+//g' | cut -c1-120; }
[ "$(losses a.log | head -1)" != "$(losses b.log | head -1)" ] || fail "--blank: the same step-1 losses as the plain run (the mask did not reach the net)"
[ "$(losses a.log | head -1)" != "$(losses c.log | head -1)" ] || fail "--centre-margin: the same step-1 losses as the plain run (the margin did not reach the head-slab losses)"
grep -iE '^step .*(nan|inf)' b.log c.log && fail "non-finite losses"
! "$U" train fx/sources.json --out d "${C[@]}" "${L[@]}" --blank 16,32,0.25 --distill-mask 0.5 > d.log 2>&1 || fail "--blank with --distill-mask accepted"
# --pot-w (the far-pair potential on a fresh target-free head) on the same latent net, every window warped (--rotate-p 1 --elastic-p 1):
# the GT winding points through the warp (sample_wpt_warp; before 11-30 a warped window had none), a finite "far" term on the step lines
sed 's#"weight": 1,#"weight": 1, "wpts": {"root": "'"$(pwd)"'/fx/phase0", "key": "0"},#' fx/sources.json > src-w.json
grep -q '"wpts"' src-w.json || fail "sources edit"
L2=(--widths 16,32,64 --lat 4 --lat-basis "$D/basis.lcb" --lat-c 29 --lat-step 0.25 --lat-guide 3 --fstem 16 --fstem-drop 0 --steps 4)
"$U" train src-w.json --out e "${C[@]}" "${L2[@]}" --distill-level 1 --pot-w 0.3 --far-dmin 8 --far-dmax 60 --far-n 512 --rotate-deg 20 --rotate-p 1 --elastic-p 1 --blank 16,32,0.25 > e.log 2>&1 || fail "--pot-w ($D/e.log)"
fl=$(grep '^step' e.log | grep ' far ' | tail -1); [ -n "$fl" ] || fail "no far term on the step lines ($D/e.log)"
fv=$(echo "$fl" | grep -oE ' far [-0-9.a-z]+' | grep -oE '[-0-9.a-z]+$'); fp=$(echo "$fl" | grep -oE '[0-9.]+ pairs' | grep -oE '[0-9.]+')
awk -v l="$fv" -v p="$fp" 'BEGIN{exit !(l == l + 0 && l + 0 < 1e6 && p > 0)}' || fail "far loss not finite or no pairs: $fl"
grep -qE 'GT winding points: window [0-9]+ has [1-9]' e.log || fail "no GT winding points in the warped windows ($D/e.log)"
echo "test_blank: ok ($(grep '^blank check' b.log | head -1 | cut -c1-80); centre margin reaches the losses)"
