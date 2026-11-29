#!/bin/bash
# H / V by depth into the sheet (bands 0-2, 3-5, 6-9, 10-14 voxels on the CT-bright side) for 0175A and 0125, 120 random gated patches each
A=/vesuvius/ufsm/atlas; K=$A/kept; F=$A/fib; U=/home/forrest/ufsm-atlas2/build/ufsm
: > $F/depth.tsv
for s in PHerc0175A PHerc0125; do
  ax=$(awk -F'\t' -v s=$s '$1 == s { print $2 }' $K/axes.tsv); scan=$(awk -F'\t' -v s=$s '$1 == s { print $3 }' $K/sources.tsv); hk=$(ls $F/$s/H | grep -v json | head -1)
  awk 'BEGIN { srand(11) } { print rand() "\t" $0 }' $A/face/$s.all.ids | sort | cut -f2 | head -120 > $F/$s.d.ids
  for b in 0,2 3,5 6,9 10,14; do
    UFSM_NCPU=6 ~/bin/memcap -m 16G ~/bin/lowprio $U atlas-face $A/surf/index.tsv --ids $F/$s.d.ids --axis $ax --ct /vesuvius/ufsm/v2/ct $s/$scan/0 --d 3 --every 6 \
      --fib-h $F/$s/H $hk --fib-v $F/$s/V $hk --fib-band $b --tag $s@$b --out $F/depth.tsv 2>> $F/depth.err
  done
done
awk -F'\t' '$3 == "patch" && $12 >= 50 { k = $2; n[k]++; hs[k] += $14 / ($14 + $16 + 1e-9); ho[k] += $18 / ($18 + $20 + 1e-9); kn[k] += ($14 + $16) }
  END { for (k in n) printf "%s\tpatches\t%d\tHshare_sheet\t%.3f\tHshare_other\t%.3f\tfibre_cover_sheet\t%.3f\n", k, n[k], hs[k] / n[k], ho[k] / n[k], kn[k] / n[k] }' $F/depth.tsv | sort > $F/depth-summary.tsv
echo DEPTH DONE
