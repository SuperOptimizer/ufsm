#!/bin/bash
# atlas CPU chain (lead 11-28): after the fibre rasters, (1) the fibre H/V side table on 0175A + 0125 (all gated patches, facing and
# non-facing), (2) atlas-verso (geometric verso labels a / b) on every facing kept patch, per scroll. One heavy job at a time (dev slice).
set -u
A=/vesuvius/ufsm/atlas; K=$A/kept; U=/vesuvius/ufsm/atlas/bin/ufsm-atlas-12; O=$A/verso; F=$A/fib
say() { echo "$(date '+%F %T') $*" >> $O/run.txt; }
until grep -q "RASTER DONE" $F/raster.log; do sleep 60; done
say "rasters: $(grep rc $F/raster.log | tr '\n' ' ')"
: > $F/fib.tsv
for s in PHerc0175A PHerc0125; do
  ax=$(awk -F'\t' -v s=$s '$1 == s { print $2 }' $K/axes.tsv); scan=$(awk -F'\t' -v s=$s '$1 == s { print $3 }' $K/sources.tsv)
  hk=$(ls $F/$s/H | grep -v json | head -1)
  UFSM_NCPU=6 ~/bin/memcap -m 16G ~/bin/lowprio $U atlas-face $A/surf/index.tsv --ids $A/face/$s.all.ids --axis $ax --ct /vesuvius/ufsm/v2/ct $s/$scan/0 --d 3 --every 6 \
    --fib-h $F/$s/H $hk --fib-v $F/$s/V $hk --tag $s --out $F/fib.tsv 2>> $F/fib.err
  rc=$?; say "fib $s rc $rc"
done
# facing (out_brighter > 0.5) vs non-facing, per scroll: patches with >= 50 known fibre samples; H share on the sheet side = H / (H + V)
awk -F'\t' '$3 == "patch" && $12 >= 50 { g = $8 > 0.5 ? "facing" : "nonfacing"; k = $2 "\t" g; n[k]++; hs = $14 / ($14 + $16 + 1e-9); ho = $18 / ($18 + $20 + 1e-9);
  sh[k] += hs; so[k] += ho; hw[k] += (hs > ho) }
  END { print "scroll\tgroup\tpatches\tHshare_sheet\tHshare_other\tH_on_sheet_side"; for (k in n) printf "%s\t%d\t%.3f\t%.3f\t%.3f\n", k, n[k], sh[k] / n[k], so[k] / n[k], hw[k] / n[k] }' $F/fib.tsv | sort > $F/fib-summary.tsv
say "fib summary written"
: > $O/verso.tsv
while IFS=$'\t' read s area scan um; do
  [ -d $A/kept-face/$s ] || continue
  ax=$(awk -F'\t' -v s=$s '$1 == s { print $2 }' $K/axes.tsv)
  ls $A/kept-face/$s | sed 's/\.tifxyz$//' > $O/$s.ids
  UFSM_NCPU=6 ~/bin/memcap -m 16G ~/bin/lowprio $U atlas-verso $A/surf/index.tsv --meshes $A/kept-face/$s --ids $O/$s.ids --axis $ax --ct /vesuvius/ufsm/v2/ct $s/$scan/0 \
    --out $O/labels/$s --tag $s --stats $O/verso.tsv 2>> $O/verso.err
  rc=$?; say "verso $s rc $rc $(grep -P "^atlas-verso\t$s\tsummary" $O/verso.tsv | cut -f5-)"
done < $K/sources.tsv
say "VERSO DONE"
