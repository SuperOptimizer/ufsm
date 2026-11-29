#!/bin/bash
# phase 0 (lead 11-28 14:30): do the gated ATLAS patches face the axis? atlas-face on <= 60 random kept patches per scroll (level-0 CT, d 2)
set -u
A=/vesuvius/ufsm/atlas; K=$A/kept; U=$A/bin/ufsm-atlas-10; O=$A/face; mkdir -p $O
: > $O/face.tsv
while IFS=$'\t' read s area scan um; do
  ax=$(awk -F'\t' -v s=$s '$1 == s { print $2 }' $K/axes.tsv); [ -n "$ax" ] || { echo "$s: no axis"; continue; }
  awk -F'\t' 'FNR > 1 && $18 == "pass" { print $1 }' $K/$s.audit.tsv | awk 'BEGIN { srand(7) } { print rand() "\t" $0 }' | sort | cut -f2 | head -60 > $O/$s.ids
  UFSM_NCPU=6 ~/bin/memcap -m 16G ~/bin/lowprio $U atlas-face $A/surf/index.tsv --ids $O/$s.ids --axis $ax --ct /vesuvius/ufsm/v2/ct $s/$scan/0 --d 2 --every 4 --tag $s --out $O/face.tsv 2>> $O/face.err
  echo "$s rc $? $(grep -P "^atlas-face\t$s\tsummary" $O/face.tsv | cut -f5-)"
done < $K/sources.tsv
echo FACE DONE
