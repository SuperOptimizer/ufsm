#!/bin/bash
# rv3 = P1c (lead 11-28 23:40): recto (ATLAS) + verso twins (radial_sign -1 on the device: ufsm-atlas-15, --gpu-input as P1), init verso5,
# on card 1 in turns of <= 25 min (card-1 rule <= 30): turn 1 trains 1350 s, turn 2 resumes (same seed, ring) for the next 1350 s on one
# 2700 s LR horizon (= P1's 45 min), turn 3 predicts +-1; a gap between turns for podink / the scorers. Then CPU scoring (-15 --gt-face).
# Gate (lead): on the 5 non-0139 boxes, the -1 map as verso beats init- and P1- and the shifted-recto baseline, -1 verso - -1 recto >= 0.05,
# +1 recto >= init - 0.01; 0139 rows separately. Trap: card1.5c-atlas.done.
set -u
D=/vesuvius/ufsm/atlas/rv2; AB=/vesuvius/ufsm/atlas/ab; A0=/vesuvius/ufsm/atlas; U=/vesuvius/ufsm/atlas/bin/ufsm-atlas-15
CTR=/vesuvius/ufsm/v2/ct; LK=/tmp/ufsm-suite-locks; INIT=/vesuvius/ufsm/export/paris3-surface/recto.ckpt; CARD=1; GAP=${GAP:-600}
say() { echo "$(date '+%F %T') $*" | tee -a $D/rv3c.txt; }
cd $D
DONEF=/vesuvius/ufsm/lead/card1.5c-atlas.done
trap 'touch $DONEF; say "exit: touched $DONEF"' EXIT
lock() { exec 8> $LK/gpu$CARD.excl; until flock -x -w 5 -E 75 8; do sleep 60; done; exec 9> /vesuvius/ufsm/inksdk/score.lock.$CARD; until flock -x -w 5 -E 75 9; do flock -u 8; sleep 60; flock -x -w 5 -E 75 8 || true; done; say "card $CARD locked"; }
unlock() { flock -u 9; flock -u 8; exec 9>&- 8>&-; say "card $CARD released"; }
GT="139-5 139-2 HOLD C2 C10 C20 C23"; SL="A0800 A0306a A0306b"
pred() {   # pred NAME CKPT SIGN BOX...
  local nm=$1 c=$2 sg=$3; shift 3
  for bb in "$@"; do
    IFS=$'\t' read b k um lv box ax adiv kind < <(grep -P "^$bb\t" $AB/boxes.tsv)
    local o=$D/pred/$nm/$b; [ -e $o.ok ] && continue; mkdir -p $D/pred/$nm
    CUDA_VISIBLE_DEVICES=$CARD timeout -k 30 1200 ~/bin/memcap -m 24G $U predict $c $CTR $k $o --box $box --um $um --level $lv --full-grid 1 \
      --window 512 --halo 32 --shard 128 --levels 1 --channel 0 --ema 0 --threads 8 --gpu 0 --axis $ax --radial-sign $sg > $o.log 2>&1
    local rc=$?; [ $rc = 0 ] && touch $o.ok; say "predict $nm $b rc $rc"
  done
}
OUT=$D/runs/P1c; mkdir -p $OUT; SRCJ=$D/sources-rv3.json; STEPS=1000000; WORKERS=8
train_turn() {   # train_turn N INITARGS... : one <= 25-min turn
  local n=$1; shift; INITARGS="$*"; . $D/args.sh
  lock; local t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$CARD UFSM_SAMPLER_THP=0 UFSM_NCPU=16 timeout -k 30 1650 ~/bin/memcap -t -m 80G $U train "${A[@]}" --ckpt-ring 2 \
    --schedule-seconds 2700 --warmup-seconds 270 ${TURNARGS[@]} > $OUT/train$n.log 2>&1
  local rc=$?; unlock
  say "train P1c turn $n rc $rc $(( $(date +%s) - t0 )) s, DEFAULTED $(grep -c DEFAULTED $OUT/train$n.log), cuda errors $(grep -c 'cuda error' $OUT/train$n.log), last.ckpt $(stat -c %s $OUT/last.ckpt 2>/dev/null)"
  return $rc
}
if [ ! -e $OUT.t1 ]; then
  TURNARGS=(--schedule-elapsed 0 --limit-seconds 1350)
  train_turn 1 --init-from $INIT --head-map 0,2,3,4,5,6,7 && [ -s $OUT/last.ckpt ] && touch $OUT.t1
  [ -e $OUT.t1 ] || { say "ALERT: turn 1 failed"; exit 1; }
  sleep $GAP
fi
if [ ! -e $OUT.done ]; then
  TURNARGS=(--schedule-elapsed 1350)
  train_turn 2 --resume $OUT/last.ckpt && [ -s $OUT/last.ckpt ] && touch $OUT.done
  [ -e $OUT.done ] || { say "ALERT: turn 2 failed"; exit 1; }
  sleep $GAP
fi
lock; pred P1c+ $OUT/last.ckpt 1 $GT $SL; pred P1c- $OUT/last.ckpt -1 $GT; unlock
S=$D/score-rv3.tsv NMS=P1c bash $D/score_init.sh
say "RV3C DONE"
