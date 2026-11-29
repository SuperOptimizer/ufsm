set -u
D=/vesuvius/ufsm/atlas/rv2; AB=/vesuvius/ufsm/atlas/ab; A0=/vesuvius/ufsm/atlas; U=/vesuvius/ufsm/atlas/bin/ufsm-atlas-13
CTR=/vesuvius/ufsm/v2/ct; G=/vesuvius/ufsm/gt; MI=$A0/mini; LK=/tmp/ufsm-suite-locks; START=${START:-15:30}
INIT=/vesuvius/ufsm/export/paris3-surface/recto.ckpt
say() { echo "$(date '+%F %T') $*" | tee -a $D/score-init.txt; }
GT="139-5 139-2 HOLD C2 C10 C20 C23"; SL="A0800 A0306a A0306b"; NMS=${NMS:-init}
# ---- CPU scoring
S=${S:-$D/score-init.tsv}; : > $S
arr() { local o=$1; local sub=""; [ -d $o/rv ] && sub=rv/; echo "$sub$(ls $o/$sub | grep -v json | sort -g | head -1)"; }
sc() { UFSM_NCPU=6 ~/bin/memcap -m 16G $U atlas-rvscore "$@" --out $S 2>> $D/score.err; }
for nm in $NMS; do
  for bb in $GT; do
    IFS=$'\t' read b k um lv box ax adiv kind < <(grep -P "^$bb\t" $AB/boxes.tsv)
    case $kind in
      g139)  PH=(--phase $G PHerc0139-wind-20261016/phase/18.72 --phase-div 2); CO=(--codes $G PHerc0139-wind-20261016/codes/18.72 --codes-scale 2);;
      gp4)   PH=(--phase $G paris4-phaseA-evalboxes-20261114/phaseA/9.6); CO=(--codes $G paris4-q9p6/q-9p6.zarr/9.6 --codes-scale 1);;
      g1667) PH=(--phase $MI/phase1667 9.6); CO=(--codes $G PHerc1667-wind-20261016/codes/4.798 --codes-scale 0.5);;
    esac
    X=(--box $box "${PH[@]}" --axis $ax --axis-div $adiv)
    op=$D/pred/$nm+/$b; om=$D/pred/$nm-/$b
    if [ -e $op.ok ]; then
      sc --probz $op $(arr $op) "${X[@]}" "${CO[@]}" --tag $nm+:$b:codes
      sc --probz $op $(arr $op) "${X[@]}" --ct $CTR $k/$lv --gt-face recto --tag $nm+:$b:recto
      for sh in 0 2 3 4; do sc --probz $op $(arr $op) "${X[@]}" --ct $CTR $k/$lv --gt-face verso --shift $sh --tag $nm+:$b:verso-shift$sh; done
    fi
    if [ -e $om.ok ]; then
      sc --probz $om $(arr $om) "${X[@]}" --ct $CTR $k/$lv --gt-face verso --tag $nm-:$b:verso
      sc --probz $om $(arr $om) "${X[@]}" --ct $CTR $k/$lv --gt-face recto --tag $nm-:$b:recto
    fi
    say "scored $nm $b"
  done
  for bb in $SL; do
    IFS=$'\t' read b k um lv box ax adiv kind < <(grep -P "^$bb\t" $AB/boxes.tsv); op=$D/pred/$nm+/$b
    [ -e $op.ok ] && sc --probz $op $(arr $op) --patches $A0/surf/index.tsv --ids $A0/$kind --axis $ax --axis-div $adiv --tag $nm+:$b:patches
  done
done
say "SCORED: $S"
