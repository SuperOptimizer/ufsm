#!/bin/sh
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
          LEVEL=${LEVEL:-0}   # 0: a 2.4 um net on the 9.6 um point grid (CT/0, --pt-scale 4 --pool 4, tile 440); 2: a 9.6 um net (CT/2, scale 1, pool 1, tile 254 = a P 320 window)
          if [ "$LEVEL" = 2 ]; then KC=$KEY2; PS=1; PL=1; TL=${TILE:-254}; else KC=$KEY0; PS=4; PL=4; TL=${TILE:-440}; fi
          [ -s "$F" ] || $U dino-pfeats "$X" "$ROOT" "$KC" --norm window $M --interp 1 --pt-scale $PS --pool $PL --tile $TL --halo 32 --points "$PTS" \
            --out "$F.tmp" --threads "${THREADS:-12}" ${EXTRA:-} > "$LOG" 2>&1 && mv "$F.tmp" "$F";;
  *) echo "eval.sh: $X is not a .ckpt / .pt / .dvf"; exit 2;;
esac
[ -s "$F" ] || { echo "eval.sh $TAG: NO FEATURES (alert, not a score)"; [ -n "$LOG" ] && tail -3 "$LOG"; exit 1; }
$U dinovol-probe triplets "$F" --pairs "$PAIRS" --scroll 1667 --tag "$TAG" > "$OUT/$TAG.trip" 2>&1 || { echo "eval.sh $TAG: triplets failed (alert)"; tail -3 "$OUT/$TAG.trip"; exit 1; }
# the feature block that holds the net's output: dense (heads, --emb) or the only nonzero one; try9 / tok / ink rows are references
grep -E "^triplets $TAG .* (dense|try9) " "$OUT/$TAG.trip" | sed 's/  */ /g' | tee "$OUT/$TAG.summary"
if [ -n "$LOG" ] && [ -s "$LOG" ]; then echo "eval $TAG: feature pass $(( $(date +%s) - T0 )) s; $(grep -E 'tiles' "$LOG" | tail -1 | cut -c1-200)"; fi
[ -n "${TRAINLOG:-}" ] && grep '^erf step' "$TRAINLOG" | tail -3 | sed "s/^/erf (diagnostic) /"
# --- the far-context gate (CTX=1; .ckpt and .pt only): the same triplets, each point at the centre of a window of side P = 128 / 256 / full instead of the
# whole-box tiling, 0-50 / 50-100 um bins; the student passes when full - P128 >= +0.03 at 0-50 um (otherwise "far context" is not real).
# CTXN triplets (default 1500: the first CTXN / 2 rows of the pairs tsv under 50 um gap and the first CTXN / 2 of 50-100 um, spatially clustered like the whole set), LEVEL 0 (2.4 um net: CT/0,
# --pt-scale 4 --pool 4) or 2 (9.6 um net: CT/2, scale 1, pool 1), FULLP the net's training window (default 512 / 320).
if [ -n "${CTX:-}" ] && [ "$CTX" != 0 ]; then
  LEVEL=${LEVEL:-2}; N=${CTXN:-1500}; SUB=$OUT/$TAG.ctx; mkdir -p "$SUB"
  awk -F'\t' -v n="$N" '!/^#/ && $2 == "1667" {r++; if ($3 < 50 && c1 < n / 2) {c1++; print r - 1 "\t" $0} else if ($3 >= 50 && $3 < 100 && c2 < n / 2) {c2++; print r - 1 "\t" $0}}' "$PAIRS" > "$SUB/rows.tsv"
  cut -f2- "$SUB/rows.tsv" > "$SUB/pairs.tsv"; : > "$SUB/pts.f32"
  TAB=$(printf '\t'); while IFS=$TAB read -r r rest; do dd if="$PTS" bs=36 skip="$r" count=1 2> /dev/null >> "$SUB/pts.f32"; done < "$SUB/rows.tsv"
  [ "$LEVEL" = 0 ] && { KEYC=$KEY0; SCALE=4; POOL=4; FULLP=${FULLP:-512}; } || { KEYC=$KEY2; SCALE=1; POOL=1; FULLP=${FULLP:-320}; }
  echo "ctx $TAG: $(wc -l < "$SUB/pairs.tsv") triplets (< 100 um), level $LEVEL, windows 128 / 256 / $FULLP"
  for P in 128 256 $FULLP; do
    FP=$SUB/P$P.dvf
    case "$X" in
      *.ckpt) H=$(( (P - 8 - 2 * POOL) / 2 )); [ -s "$FP" ] || $U dino-pfeats "$X" "$ROOT" "$KEYC" --norm window $M --interp 1 --pt-scale $SCALE --pool $POOL --tile 8 --halo $H \
                --points "$SUB/pts.f32" --out "$FP.tmp" --threads "${THREADS:-12}" ${EXTRA:-} > "$SUB/P$P.log" 2>&1 && mv "$FP.tmp" "$FP";;
      *.pt) [ "$P" -gt 256 ] && continue; [ -s "$FP" ] || $U dinovol-probe pfeats --ckpt "$X" --root "$ROOT" --key "$KEY2" --points "$SUB/pts.f32" --out "$FP.tmp" --stats-dir "$OUT/stats" \
                --tile "$P" --margin $(( (P - 16) / 2 )) --gpu 0 --gpu-mem "${GPUMEM:-8}" --threads "${THREADS:-8}" > "$SUB/P$P.log" 2>&1 && mv "$FP.tmp" "$FP";;
    esac
    [ -s "$FP" ] || { echo "ctx $TAG P$P: NO FEATURES (alert, not a score)"; continue; }
    $U dinovol-probe triplets "$FP" --pairs "$SUB/pairs.tsv" --scroll 1667 --tag "$TAG-P$P" 2>&1 | grep -E " dense " | sed "s/^/ctx P$P /" | sed 's/  */ /g'
  done | tee "$SUB/summary"
  # gate: dense row, columns "| 0-50 n N acc A": acc of the 0-50 bin per window
  acc() { grep "^ctx P$1 " "$SUB/summary" | grep -oE '\| 0-50 n +[0-9]+ acc [0-9.]+' | grep -oE '[0-9.]+$'; }
  a128=$(acc 128); aful=$(acc "${FULLP}"); [ -z "$aful" ] && aful=$(acc 256)
  if [ -n "$a128" ] && [ -n "$aful" ]; then awk -v a="$a128" -v b="$aful" -v t="$TAG" 'BEGIN{d = b - a; printf "FAR-CONTEXT GATE %s: 0-50 um acc P128 %.3f, full %.3f, delta %+.3f -> %s\n", t, a, b, d, d >= 0.03 ? "PASS" : "FAIL"}'
  else echo "FAR-CONTEXT GATE $TAG: missing rows (alert, not a FAIL)"; fi
fi
exit 0
