#!/bin/bash
# atlas A/B rerun (lead 11-28 07:35): the 80-step recipe (8 updates, lr 3e-4 on the cooled try9 checkpoint) damaged the control arm A.
# Recipe 2: lr 3e-5 / muon-lr 3e-4 (x 0.1), warmup 300 steps = 30 updates, 800 steps = 80 updates, P 640, seed 3, same sources.
# Gate: train A2, predict 139-5 + C2, score; B2 trains only if A2's side balanced is within $TOL (0.02) of base on both boxes.
# Then predict A2 / B2 on all boxes, release card 0, score everything (score2.tsv; base / mini rows recomputed with the same scorer).
# Launch: setsid nohup bash /vesuvius/ufsm/atlas/ab/ab2.sh > /vesuvius/ufsm/atlas/ab/ab2.log 2>&1 < /dev/null &
set -u
D=/vesuvius/ufsm/atlas/ab; A0=/vesuvius/ufsm/atlas; MI=$A0/mini; U=/vesuvius/ufsm/bin/ufsm-atlas; US=/vesuvius/ufsm/atlas/bin/ufsm-atlas-9
CTR=/vesuvius/ufsm/v2/ct; G=/vesuvius/ufsm/gt; LK=/tmp/ufsm-suite-locks; TOL=${TOL:-0.02}; STEPS=${STEPS:-800}
say() { echo "$(date '+%F %T') $*" | tee -a $D/ab2.txt; }
cd $D
exec 8> $LK/gpu0.excl; until flock -x -w 5 -E 75 8; do sleep 60; done
exec 9> /vesuvius/ufsm/inksdk/score.lock.0; until flock -x -w 5 -E 75 9; do sleep 60; done
say "card 0 locked; recipe 2: lr 3e-5, muon 3e-4, warmup 300 steps, $STEPS steps"
train() {   # train ARM (A2 / B2)
  local arm=$1 OUT=$D/runs/$1; [ -e $OUT.done ] && return 0; mkdir -p $OUT
  SRCJ=$D/sources-${arm%2}.json; ECHOMAX=4; GPUAUG=3; STICK=8; CTGD=0; ONFLYGPU=0; FIBGPU=0; INKGPU=0; P=640; LR=0.00003; MUONLR=0.0003; WARM=300; . $D/args.sh
  local t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 UFSM_SAMPLER_THP=0 UFSM_INKFLY_GPU_MB=1024 UFSM_NCPU=16 timeout -k 30 4200 ~/bin/memcap -t -m 80G $U train "${A[@]}" > $OUT/train.log 2>&1
  local rc=$?; say "train $arm rc $rc $(( $(date +%s) - t0 )) s, DEFAULTED $(grep -c DEFAULTED $OUT/train.log)"
  [ $rc = 0 ] && [ -s $OUT/last.ckpt ] && touch $OUT.done
}
pred() {   # pred ARM BOX...
  local arm=$1; shift; local c=$D/runs/$arm/last.ckpt
  for bb in "$@"; do
    IFS=$'\t' read b k um lv box ax adiv kind < <(grep -P "^$bb\t" $D/boxes.tsv)
    local o=$D/pred/$arm/$b; [ -e $o.ok ] && continue; mkdir -p $D/pred/$arm
    CUDA_VISIBLE_DEVICES=0 timeout -k 30 1800 ~/bin/memcap -m 24G $U predict $c $CTR $k $o --box $box --um $um --level $lv --full-grid 1 \
      --window 640 --halo 64 --shard 128 --threads 8 --gpu 0 --axis $ax --heads rv > $o.log 2>&1
    local rc=$?; [ $rc = 0 ] && touch $o.ok; say "predict $arm $b rc $rc"
  done
}
score() {   # score ARM OUT.tsv BOX...
  local arm=$1 S=$2; shift 2
  for bb in "$@"; do
    IFS=$'\t' read b k um lv box ax adiv kind < <(grep -P "^$bb\t" $D/boxes.tsv)
    read z y x nz ny nx < <(echo $box | tr , ' ')
    if [ $arm = mini ]; then [ -s $MI/out/${b}_m16.npy ] || continue; P=(--prob $MI/out/${b}_m16.npy --prob-origin $((z - 16)),$((y - 16)),$((x - 16)))
    else o=$D/pred/$arm/$b; [ -e $o.ok ] || continue; P=(--rv $o rv/$(ls $o/rv | grep -v json | sort -g | head -1)); fi
    case $kind in
      g139)  X=(--box $box --phase $G PHerc0139-wind-20261016/phase/18.72 --phase-div 2 --codes $G PHerc0139-wind-20261016/codes/18.72 --codes-scale 2);;
      gp4)   X=(--box $box --phase $G paris4-phaseA-evalboxes-20261114/phaseA/9.6 --codes $G paris4-q9p6/q-9p6.zarr/9.6 --codes-scale 1);;
      g1667) X=(--box $box --phase $MI/phase1667 9.6 --codes $G PHerc1667-wind-20261016/codes/4.798 --codes-scale 0.5);;
      *)     X=(--patches $A0/surf/index.tsv --ids $A0/$kind);;
    esac
    [ $arm != mini ] && case $kind in g*) X+=(--ct $CTR $k/$lv);; esac
    UFSM_NCPU=6 ~/bin/memcap -m 16G $US atlas-rvscore "${P[@]}" "${X[@]}" --axis $ax --axis-div $adiv --tag $arm:$b --out $S 2>> $D/score2.err; say "score $arm $b rc $?"
  done
}
bal() { awk -F'\t' -v t=$1 '$2 == t && $3 == "side" { print $10 }' $2; }   # balanced side accuracy of tag in file
train A2
pred A2 139-5 C2
GS=$D/gate2.tsv; : > $GS; score A2 $GS 139-5 C2
ok=1; for b in 139-5 C2; do
  a=$(bal A2:$b $GS); r=$(bal base:$b $D/score.tsv)
  d=$(awk -v a="$a" -v r="$r" 'BEGIN { if (a == "" || r == "") print "nan"; else printf "%.4f", a - r }')
  say "gate $b: A2 $a base $r delta $d"; awk -v d=$d -v t=$TOL 'BEGIN { exit !(d != "nan" && d >= -t && d <= t) }' || ok=0
done
ALL=$(cut -f1 $D/boxes.tsv)
if [ $ok = 1 ]; then
  say "gate passed: training B2"; train B2
  pred A2 $ALL; [ -e $D/runs/B2.done ] && pred B2 $ALL
else say "gate FAILED: A2 is not within $TOL of base; B2 not trained"; fi
flock -u 9; flock -u 8; exec 9>&- 8>&-
say "card 0 released"
S=$D/score2.tsv; : > $S
for arm in base mini A2 B2; do score $arm $S $ALL; done
say "SCORED2: $S"
