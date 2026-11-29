#!/bin/bash
# phase-1 sources (11-28): one source per scroll from kept-face/<scroll> (the facing gated patches) as an onfly "recto" meshes target
# (band_affinity); level 0, scope local, weight by facing area, holdouts-atlas.json in mask mode where the scan has boxes.
A=/vesuvius/ufsm/atlas; K=$A/kept; F=$A/kept-face; HO=$A/holdouts-atlas.json; OUT=${1:-$A/rv2/sources-recto.json}
for d in $F/*/; do s=$(basename $d); ls $d | sed 's/\.tifxyz$//' | awk -v s=$s '{ print s "\t" $0 }'; done > $A/rv2/face-ids.tsv
awk -F'\t' 'FILENAME == ARGV[1] { if (FNR > 1) a[$1] = $9; next } { ar[$1] += a[$2] } END { for (s in ar) printf "%s\t%.3f\n", s, ar[s] }' $A/surf/index.tsv $A/rv2/face-ids.tsv | sort > $A/rv2/face-area.tsv
jq -n --rawfile ar $A/rv2/face-area.tsv --rawfile sc $K/sources.tsv --rawfile ax $K/axes.tsv --slurpfile hold $HO --arg F $F --arg HO $HO '
  ($hold[0].boxes | map(.ct | split("/") | map(select(length > 0)) | last) | unique) as $hk
  | ($ax | split("\n") | map(select(length > 0) | split("\t")) | map({(.[0]): .[1]}) | add) as $axm
  | ($sc | split("\n") | map(select(length > 0) | split("\t")) | map({(.[0]): {scan: .[2], um: (.[3] | tonumber)}}) | add) as $scm
  | ($ar | split("\n") | map(select(length > 0) | split("\t"))) as $rows
  | ($rows | map(.[1] | tonumber) | add) as $tot
  | {cache: "/home/forrest/ufsm-cache/chunks", holdout_strict: 1,
     sources: ($rows | map(.[0] as $s | {name: ($s + "-atlasR"), scope: "local", root: "/vesuvius/ufsm/v2/ct", ct: ($s + "/" + $scm[$s].scan), um: $scm[$s].um,
       min_level: 0, max_level: 0, axis: $axm[$s], iso: 64, weight: ((.[1] | tonumber) / $tot),
       targets: {recto: {onfly: {meshes: {dir: ($F + "/" + $s), value: "q.tif"}, thick: 1, known: 4}}},
       holdout_file: $HO, holdout_mode: "mask"}
       | ($scm[$s].scan) as $me | if ($hk | any(. == $me)) then . else del(.holdout_file, .holdout_mode) end))}' > $OUT
echo "$OUT: $(jq '.sources | length' $OUT) sources, $(wc -l < $A/rv2/face-ids.tsv) patches, $(awk '{ t += $2 } END { printf "%.1f", t }' $A/rv2/face-area.tsv) cm2"
