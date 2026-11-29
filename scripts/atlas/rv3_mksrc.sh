#!/bin/bash
# rv3 sources (11-28, lead: recto (ATLAS) + verso (geometric a / b) + flip consistency): sources-recto.json (rv2_mksrc.sh) and, per scroll with
# atlas-verso labels, a twin "-atlasV": "radial_sign": -1 (the direction input reversed: the recto head learns the verso faces), the verso
# labels (verso/labels/<scroll>, -a and -b meshes) as the recto onfly meshes, the ATLAS recto patches as "neg" (known negatives on the
# reversed windows: the flip-consistency term). Default L: the (a) labels alone (11-29 ablation: a-only >= a + b; atlas-verso writes (b) only
# with --b 1). Weights: recto 1 - VFRAC, verso VFRAC, each split by area as before.
A=/vesuvius/ufsm/atlas; IN=${IN:-$A/rv2/sources-recto.json}; L=${L:-$A/verso/labels-a}; OUT=${1:-$A/rv2/sources-rv3.json}; VFRAC=${VFRAC:-0.5}
ls $L > $A/rv2/verso-scrolls.txt
jq --rawfile vs $A/rv2/verso-scrolls.txt --arg L $L --argjson vf $VFRAC '
  ($vs | split("\n") | map(select(length > 0))) as $have
  | .sources |= (map(.weight *= (1 - $vf)) + (map(select((.name | rtrimstr("-atlasR")) as $s | $have | any(. == $s)))
      | map((.name | rtrimstr("-atlasR")) as $s | .name = ($s + "-atlasV") | .radial_sign = -1 | .weight = (.weight * $vf)
            | .targets.recto.onfly.neg = {dir: .targets.recto.onfly.meshes.dir, value: "q.tif"} | .targets.recto.onfly.meshes.dir = ($L + "/" + $s))))' $IN > $OUT
echo "$OUT: $(jq '[.sources[] | select(.radial_sign == -1)] | length' $OUT) verso twins of $(jq '[.sources[] | select(.radial_sign != -1)] | length' $OUT) recto sources"
