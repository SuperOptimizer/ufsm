#!/bin/bash
# CPU sampler-only pass of the rv3 sources (recto + radial_sign -1 verso twins with neg): N windows, strict sources; counts DEFAULTED
cd /vesuvius/ufsm/atlas/rv2; SRCJ=/vesuvius/ufsm/atlas/rv2/sources-rv3.json; OUT=/vesuvius/ufsm/atlas/rv2/runs/cpu3; WORKERS=${WORKERS:-2}; U=/vesuvius/ufsm/atlas/bin/ufsm-atlas-13; . ./args.sh; mkdir -p $OUT
CUDA_VISIBLE_DEVICES= UFSM_NCPU=6 UFSM_SAMPLER_THP=0 UFSM_SAMPLER_ONLY=${N:-80} UFSM_MESHCODES_CPU=1 timeout -k 10 2400 ~/bin/memcap -m 16G ~/bin/lowprio $U train "${A[@]}" > cpu3.log 2>&1
echo "rc=$? DEFAULTED=$(grep -c DEFAULTED cpu3.log)"
