#!/usr/bin/env bash
# scripts/dino/eval.sh CKPT|EMB [TAG]: the sheet-identity triplet score of a feature source on the 1667 set (11-24, merge-flag --sheet-pairs):
# P(cos(a, same sheet) > cos(a, adjacent sheet)) over all gaps and the 0-50 / 50-100 / 100-200 / 200+ um GT-gap bins, features read at the
# points TRILINEARLY between cell centres (never the nearest cell: two sheets < 50 um apart share a 77 um cell and score below chance), the
# window ERF (diagnostic only: the train log's "erf step" lines) and the throughput of the feature pass. The gate of the distill line is the
# 0-50 um bin; reference rows (this set, DESIGN 11-24 / 11-30): g256 dense-64 0.979 all / 0.921 0-50, try9 0.940 / 0.849, D-big head 0.709 / 0.436.
# X is one of
#   *.ckpt   a train.c net with a distill head (MODE=emb, default: dino-pfeats --emb 1 --interp 1) or its trunk (MODE=trunk: dec[0] features);
#   *.pt     an upstream dinovol checkpoint (dinovol-probe pfeats: its dense-64 head at the points, a continuous coordinate in the tile);
#   *.dvf    features already computed (any of the above), only scored.
# Env (defaults = the pod's layout; the desk needs UFSM_EVAL_LOCAL=1 or the three below): U binary, ROOT / KEY2 / KEY0 the CT (levels 2 and 0
# of the 1667 scan), PTS / PAIRS the sheet-pairs points and their tsv, OUT the output dir, TRAINLOG a train log whose "erf step" lines are
# echoed, EXTRA more args for the feature command. GPU: the caller holds the GPU locks (this script takes none).
set -u
X=${1:?usage: eval.sh CKPT|EMB [TAG]}; TAG=${2:-$(basename "${X%.*}")}; MODE=${MODE:-emb}
U=${U:-ufsm}; ROOT=${ROOT:-https://dl.ash2txt.org/community-uploads/forrest/volcomp}
SC=PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr; KEY2=${KEY2:-$SC/2}; KEY0=${KEY0:-$SC/0}
if [ -n "${UFSM_EVAL_LOCAL:-}" ]; then PTS=${PTS:-/vesuvius/ufsm/dinovol/sheet/t9.1667.pts}; PAIRS=${PAIRS:-/vesuvius/ufsm/dinovol/sheet/t9.tsv}
  ROOT=${ROOT_LOCAL:-/vesuvius/ufsm/v2/ct}; fi
PTS=${PTS:-/root/emb/t9.1667.pts}; PAIRS=${PAIRS:-/root/emb/t9.tsv}; OUT=${OUT:-/tmp/dinoeval}; mkdir -p "$OUT" || exit 2
[ -s "$PAIRS" ] || { echo "eval.sh: no pairs tsv $PAIRS"; exit 2; }
F=$OUT/$TAG.dvf; LOG=$OUT/$TAG.pf.log; T0=$(date +%s)
case "$X" in
  *.dvf) F=$X; LOG=;;
  *.pt) [ -s "$F" ] || $U dinovol-probe pfeats --ckpt "$X" --root "$ROOT" --key "$KEY2" --points "$PTS" --out "$F.tmp" --stats-dir "$OUT/stats" --gpu 0 \
          --gpu-mem "${GPUMEM:-8}" --threads "${THREADS:-8}" ${EXTRA:-} > "$LOG" 2>&1 && mv "$F.tmp" "$F";;
  *.ckpt) M=--emb\ 1; [ "$MODE" = trunk ] && M=--trunk\ 1
          [ -s "$F" ] || $U dino-pfeats "$X" "$ROOT" "$KEY0" --norm window $M --interp 1 --pt-scale 4 --pool 4 --tile 440 --halo 32 --points "$PTS" \
            --out "$F.tmp" --threads "${THREADS:-12}" ${EXTRA:-} > "$LOG" 2>&1 && mv "$F.tmp" "$F";;
  *) echo "eval.sh: $X is not a .ckpt / .pt / .dvf"; exit 2;;
esac
[ -s "$F" ] || { echo "eval.sh $TAG: NO FEATURES (alert, not a score)"; [ -n "$LOG" ] && tail -3 "$LOG"; exit 1; }
$U dinovol-probe triplets "$F" --pairs "$PAIRS" --scroll 1667 --tag "$TAG" > "$OUT/$TAG.trip" 2>&1 || { echo "eval.sh $TAG: triplets failed (alert)"; tail -3 "$OUT/$TAG.trip"; exit 1; }
# the feature block that holds the net's output: dense (heads, --emb) or the only nonzero one; try9 / tok / ink rows are references
grep -E "^triplets $TAG .* (dense|try9) " "$OUT/$TAG.trip" | sed 's/  */ /g' | tee "$OUT/$TAG.summary"
if [ -n "$LOG" ] && [ -s "$LOG" ]; then echo "eval $TAG: feature pass $(( $(date +%s) - T0 )) s; $(grep -E 'tiles' "$LOG" | tail -1 | cut -c1-200)"; fi
[ -n "${TRAINLOG:-}" ] && grep '^erf step' "$TRAINLOG" | tail -3 | sed "s/^/erf (diagnostic) /"
exit 0
