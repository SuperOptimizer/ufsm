# phase-1/3 train args (sourced; 11-28 atlas): verso5's band_affinity recipe (runs/verso5-20261009/run2.sh) from its final model
# (export/paris3-surface/recto.ckpt, step 9900), lr x 0.06 (the lead's 3e-5 class), P 512, seed 3. EXTRA adds --verso flags (phase 3).
U=${U:-/vesuvius/ufsm/atlas/bin/ufsm-atlas-11}; INIT=${INIT:-/vesuvius/ufsm/export/paris3-surface/recto.ckpt}
AUG="--aug-strength 1 --aug-noise-p 0.15 --aug-lowres-p 0.15 --aug-blur-p 0.12 --aug-tone-p 0.15 --aug-bias-p 0.12 --aug-ring-p 0.1 --aug-slice-p 0.1 --aug-seam-p 0.05 --aug-air-p 0.05 --aug-dropslice-p 0.03 --aug-cutout-p 0.03 --aug-chunk-p 0.03 --aug-drop-ignore 1 --aug-affine-p 0.15"
A=($SRCJ --out $OUT --gpus 0 --task band_affinity ${INITARGS:---init-from $INIT --head-map 0,2,3,4,5,6,7} --widths 32,64,96,128,160,192 --scale-cond 1
  --steps ${STEPS:-2000} --warmup ${WARM:-200} --geometry-aug 1 --rotate-p 0 --elastic-p 0 --zoom-p 0.5 --zoom-min 0.7071
  --fp4 2 --mem auto --opt muon --muon-lr ${MUONLR:-0.0003} --lr ${LR:-0.00003} --sched wsd --cooldown 0.25 --down-norm 1 --workers ${WORKERS:-10}
  --seed ${SEED:-3} --input-prec 8 --gn-stats stored --val-batches 8 --log-every 20 --val-every ${VAL:-1000000} --ckpt-every 250 --zfix 1
  --symmetry-p 0.5 --ct-aug 1 $AUG --axis-jitter 32 --P ${P:-512} --B 1 --strict-sources 1 ${EXTRA:-})
