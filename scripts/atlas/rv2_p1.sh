#!/bin/bash
# phases 1 + 2 (lead 11-28 14:30, user idea: a recto / verso net from the ATLAS surfaces by the radial-direction flip).
# card 0 from $START (15:30, after the 1299 unroll) by lock turns (gpu0.excl exclusive + score.lock.0):
#   predict the init (verso5 final = export/paris3-surface/recto.ckpt, band_affinity, recto channel 0) at --radial-sign +1 / -1 on the 7 GT
#   boxes, +1 on the 3 held ATLAS slabs; train P1 (the recto head on the facing gated ATLAS patches, sources-recto.json, 45 min, safe lr);
#   predict P1 the same way; release the card; score on the CPU (score.tsv, atlas-rvscore):
#   phase 1  recto F2 vs the GT codes and vs the CT+phase recto face (+1 maps), recall2 on the held ATLAS patches; gate P1 >= init - 0.01
#   phase 2  the -1 (flipped) maps as the VERSO face vs the CT+phase verso face; controls: the +1 map unshifted and shifted 2 / 3 / 4
#            voxels outward, and the -1 map scored as RECTO (a texture-only net: flip == recto, so -1 would score as recto too)
# Launch: setsid nohup bash /vesuvius/ufsm/atlas/rv2/p1.sh > /vesuvius/ufsm/atlas/rv2/p1.log 2>&1 < /dev/null &
set -u
D=/vesuvius/ufsm/atlas/rv2; AB=/vesuvius/ufsm/atlas/ab; A0=/vesuvius/ufsm/atlas; U=/vesuvius/ufsm/atlas/bin/ufsm-atlas-11
CTR=/vesuvius/ufsm/v2/ct; G=/vesuvius/ufsm/gt; MI=$A0/mini; LK=/tmp/ufsm-suite-locks; START=${START:-15:30}
INIT=/vesuvius/ufsm/export/paris3-surface/recto.ckpt
say() { echo "$(date '+%F %T') $*" | tee -a $D/p1.txt; }
cd $D
say "waiting for $START"
until [ "$(date +%H:%M)" \> "$START" ] || [ "$(date +%H:%M)" = "$START" ] || [ -e $D/go ]; do sleep 30; done
exec 8> $LK/gpu0.excl; until flock -x -w 5 -E 75 8; do sleep 60; done
exec 9> /vesuvius/ufsm/inksdk/score.lock.0; until flock -x -w 5 -E 75 9; do sleep 60; done
say "card 0 locked"
GT="139-5 139-2 HOLD C2 C10 C20 C23"; SL="A0800 A0306a A0306b"
pred() {   # pred NAME CKPT SIGN BOX...
  local nm=$1 c=$2 sg=$3; shift 3
  for bb in "$@"; do
    IFS=$'\t' read b k um lv box ax adiv kind < <(grep -P "^$bb\t" $AB/boxes.tsv)
    local o=$D/pred/$nm/$b; [ -e $o.ok ] && continue; mkdir -p $D/pred/$nm
    CUDA_VISIBLE_DEVICES=0 timeout -k 30 1200 ~/bin/memcap -m 24G $U predict $c $CTR $k $o --box $box --um $um --level $lv --full-grid 1 \
      --window 512 --halo 32 --shard 128 --levels 1 --channel 0 --ema 0 --threads 8 --gpu 0 --axis $ax --radial-sign $sg > $o.log 2>&1
    local rc=$?; [ $rc = 0 ] && touch $o.ok; say "predict $nm $b rc $rc"
  done
}
pred init+ $INIT 1 $GT $SL; pred init- $INIT -1 $GT
# ---- phase 1 training
OUT=$D/runs/P1
if [ ! -e $OUT.done ]; then
  mkdir -p $OUT; SRCJ=$D/sources-recto.json; STEPS=1000000; . $D/args.sh
  A+=(--seconds 2700 --warmup-seconds 270)
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 UFSM_SAMPLER_THP=0 UFSM_NCPU=16 timeout -k 30 3300 ~/bin/memcap -t -m 80G $U train "${A[@]}" > $OUT/train.log 2>&1
  rc=$?; say "train P1 rc $rc $(( $(date +%s) - t0 )) s, DEFAULTED $(grep -c DEFAULTED $OUT/train.log)"
  [ $rc = 0 ] && [ -s $OUT/last.ckpt ] && touch $OUT.done
fi
[ -e $OUT.done ] && { pred P1+ $OUT/last.ckpt 1 $GT $SL; pred P1- $OUT/last.ckpt -1 $GT; }
flock -u 9; flock -u 8; exec 9>&- 8>&-
say "card 0 released"
# ---- CPU scoring
S=$D/score.tsv; : > $S
arr() { local o=$1; local sub=""; [ -d $o/rv ] && sub=rv/; echo "$sub$(ls $o/$sub | grep -v json | sort -g | head -1)"; }
sc() { UFSM_NCPU=6 ~/bin/memcap -m 16G $U atlas-rvscore "$@" --out $S 2>> $D/score.err; }
for nm in init P1; do
  for bb in $GT; do
    IFS=$'\t' read b k um lv box ax adiv kind < <(grep -P "^$bb\t" $AB/boxes.tsv)
    case $kind in
      g139)  PH=(--phase $G PHerc0139-wind-20261016/phase/18.72 --phase-div 2); CO=(--codes $G PHerc0139-wind-20261016/codes/18.72 --codes-scale 2);;
      gp4)   PH=(--phase $G paris4-phaseA-evalboxes-20261114/phaseA/9.6); CO=(--codes $G paris4-q9p6/q-9p6.zarr/9.6 --codes-scale 1);;
      g1667) PH=(--phase $MI/phase1667 9.6); CO=(--codes $G PHerc1667-wind-20261016/codes/4.798 --codes-scale 0.5);;
    esac
    X=(--box $box "${PH[@]}" --axis $ax --axis-div $adiv)
    op=$D/pred/$nm+/$b; om=$D/pred/$nm-/$b
    if [ -e $op.ok ]; then
      sc --probz $op $(arr $op) "${X[@]}" "${CO[@]}" --tag $nm+:$b:codes
      sc --probz $op $(arr $op) "${X[@]}" --ct $CTR $k/$lv --gt-face recto --tag $nm+:$b:recto
      for sh in 0 2 3 4; do sc --probz $op $(arr $op) "${X[@]}" --ct $CTR $k/$lv --gt-face verso --shift $sh --tag $nm+:$b:verso-shift$sh; done
    fi
    if [ -e $om.ok ]; then
      sc --probz $om $(arr $om) "${X[@]}" --ct $CTR $k/$lv --gt-face verso --tag $nm-:$b:verso
      sc --probz $om $(arr $om) "${X[@]}" --ct $CTR $k/$lv --gt-face recto --tag $nm-:$b:recto
    fi
    say "scored $nm $b"
  done
  for bb in $SL; do
    IFS=$'\t' read b k um lv box ax adiv kind < <(grep -P "^$bb\t" $AB/boxes.tsv); op=$D/pred/$nm+/$b
    [ -e $op.ok ] && sc --probz $op $(arr $op) --patches $A0/surf/index.tsv --ids $A0/$kind --axis $ax --axis-div $adiv --tag $nm+:$b:patches
  done
done
say "SCORED: $S"
