#!/bin/bash
# GT check of the geometric verso labels (11-28): atlas-verso on the 0139 ATLAS patches that reach the GT boxes 139-5 / 139-2, the (a) / (b)
# labels and the recto patches rastered as proximity maps (--dist 1: 254 on the mesh), scored with atlas-rvscore --gt-face verso / recto
# (and the recto patches shifted outward by 2..4 voxels: the "recto shifted" baseline).
set -u
A=/vesuvius/ufsm/atlas; U=/home/forrest/ufsm-atlas2/build/ufsm; O=$A/verso/g139; CTR=/vesuvius/ufsm/v2/ct; G=/vesuvius/ufsm/gt
K=PHerc0139/20250728140407-9.362um-1.2m-113keV-masked.zarr; AX=/vesuvius/ufsm/gt/axis/PHerc0139-umb-scan.json; SH=20974,6621,6621
mkdir -p $O; S=$O/score.tsv; : > $S
say() { echo "$(date '+%F %T') $*" >> $O/run.txt; }
# patches whose bbox meets a box (level-0 z, y, x origin + 512, margin 32)
awk -F'\t' 'FNR > 1 && $2 == "PHerc0139" { n = split("5376,3072,3840 5376,4096,2560", B, " "); for (i = 1; i <= n; i++) { split(B[i], o, ",");
  if ($13 <= o[1] + 544 && $16 >= o[1] - 32 && $12 <= o[2] + 544 && $15 >= o[2] - 32 && $11 <= o[3] + 544 && $14 >= o[3] - 32) { print $1; break } } }' $A/surf/index.tsv > $O/ids
say "patches: $(wc -l < $O/ids)"
UFSM_NCPU=6 ~/bin/memcap -m 16G ~/bin/lowprio $U atlas-verso $A/surf/index.tsv --meshes $A/surf/PHerc0139 --ids $O/ids --axis $AX --ct $CTR $K/0 --no-q 10 \
  --out $O/labels --tag g139 --stats $O/verso.tsv 2>> $O/err.log
say "atlas-verso rc $? $(grep -P '\tsummary\t' $O/verso.tsv | cut -f5-)"
R=(); while read id; do R+=($A/surf/PHerc0139/$id.tifxyz); done < $O/ids
for set in a b r; do
  case $set in a) M=($O/labels/*-a.tifxyz);; b) M=($O/labels/*-b.tifxyz);; r) M=("${R[@]}");; esac
  UFSM_NCPU=6 ~/bin/memcap -m 16G ~/bin/lowprio $U raster $O/map-$set --shape $SH --um 9.362 --level 0 --binary 0 --levels 1 --dist 1 --T 1 --threads 6 --shard 256 "${M[@]}" > $O/raster-$set.log 2>&1
  say "raster $set rc $? (${#M[@]} meshes)"
done
sc() { UFSM_NCPU=6 ~/bin/memcap -m 16G $U atlas-rvscore "$@" --out $S 2>> $O/score.err; }
key() { ls $1 | grep -v json | sort -g | head -1; }
for b in 139-5 139-2; do
  box=$(awk -F'\t' -v b=$b '$1 == b { print $5 }' $A/ab/boxes.tsv)
  X=(--box $box --phase $G PHerc0139-wind-20261016/phase/18.72 --phase-div 2 --axis $AX --axis-div 1 --ct $CTR $K/0)
  for set in a b r; do
    sc --probz $O/map-$set $(key $O/map-$set) "${X[@]}" --gt-face verso --tag $set:$b:verso
    sc --probz $O/map-$set $(key $O/map-$set) "${X[@]}" --gt-face recto --tag $set:$b:recto
  done
  for s in 2 3 4 6 8; do sc --probz $O/map-r $(key $O/map-r) "${X[@]}" --gt-face verso --shift $s --tag r:$b:verso-shift$s; done
  say "scored $b"
done
say "GT139 DONE"
