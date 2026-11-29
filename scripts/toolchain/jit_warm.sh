#!/usr/bin/env bash
# jit_warm.sh BIN [N]: fill mcudahw's kernel cache (~/.cache/mcudahw, or MCUDA_CACHE) for an mcc-built BIN, so no kernel is JIT-compiled
# by the driver inside a training step or a predict. mcudahw hands each kernel's PTX to the driver's ptxas at its first launch; the cache
# is keyed by the PTX, the GPU's name and the driver version, so a new machine, a new GPU model, a new driver or a rebuilt kernel starts
# cold (~4600 kernels, ~350 MB of PTX in a release build; lp_f4fwd_i1 alone ~70 s of ptxas). MCUDA_PRECOMPILE=N compiles every kernel
# the cache lacks, N at a time, then exits: a warm cache costs only the scan. Needs a GPU (a context) but no free memory to speak of.
#   N   threads (default: the cgroup's CPUs, `BIN sysinfo --ncpu`; capped at 64 by mcudahw)
# A no-op (exit 0) for an nvcc / clang build (no mcuda_modules section). Env: CUDA_VISIBLE_DEVICES (the first visible GPU is compiled
# for: run once per GPU model), MCUDA_PRECOMPILE_ONLY (a kernel-name substring), JITLOG (log file, default stderr).
# Called by scripts/pod/setup.sh after the build and by the `jit-warm` CMake target of the mcc toolchain.
set -u
B=${1:?BIN}; [ -x "$B" ] || { echo "jit_warm: no $B" >&2; exit 2; }
[ "${JIT_WARM_ANY:-0}" = 1 ] || readelf -SW "$B" 2>/dev/null | grep -q mcuda_modules || {   # (JIT_WARM_ANY=1: test_run_suite's mock ufsm)
    echo "jit_warm: $B is not an mcc build (no mcuda_modules): nothing to do"; exit 0; }
N=${2:-$("$B" sysinfo --ncpu 2>/dev/null || nproc)}; [[ "$N" =~ ^[0-9]+$ ]] && [ "$N" -ge 1 ] || N=4
C=${MCUDA_CACHE:-$HOME/.cache/mcudahw}; n0=$(ls "$C" 2>/dev/null | wc -l)
L=${JITLOG:-/dev/stderr}; t0=$(date +%s)
# failures (2026-11-29): mcudahw counts them ("N failed") and names most ("mcuda: KERNEL: why"); the kernels of tests/jit_expect_fail.txt
# (devmath_undef_k: an undefined device call on purpose) are discounted, every other one is named and makes the exit 1, so a real JIT
# failure cannot hide behind the known one; a failure mcudahw did not name still counts (the total minus the expected ones seen)
X=$(cd "$(dirname "$0")/../.." && pwd)/tests/jit_expect_fail.txt; E=$(mktemp); trap 'rm -f -- "$E"' EXIT
MCUDA_PRECOMPILE=$N "$B" sysinfo > /dev/null 2> "$E"; rc=$?
cat "$E" >> "$L"
n1=$(ls "$C" 2>/dev/null | wc -l)
nf=$(sed -nE 's/^mcuda: [0-9]+ kernels, [0-9]+ compiled, ([0-9]+) failed.*/\1/p' "$E" | tail -1)
named=$(grep -E '^mcuda: [^ ]+: ' "$E" | grep -vE ': compiled in [0-9.]+ s' | sed -E 's/^mcuda: ([^ ]+): .*/\1/' | sort -u)
expd=$(sed -E 's/#.*//; s/[[:space:]]+//g; /^$/d' "$X" 2>/dev/null | sort -u)
exphit=$(comm -12 <(echo "$named") <(echo "$expd") | grep -c .)
bad=$(comm -23 <(echo "$named") <(echo "$expd") | grep .)
real=$(( ${nf:-0} - exphit )); [ $real -lt 0 ] && real=0
msg="jit_warm: $(basename "$B"): $((n1 - n0)) kernels compiled in $(( $(date +%s) - t0 )) s at $N threads; cache $C: $n1 cubins, $(du -sm "$C" 2>/dev/null | cut -f1) MB"
[ "$exphit" -gt 0 ] && msg="$msg; $exphit expected failure(s) discounted ($(comm -12 <(echo "$named") <(echo "$expd") | tr '\n' ' ' | sed 's/ $//'))"
if [ $real -gt 0 ]; then
  echo "$msg; FAILED: $real kernel(s): $(echo $bad)$([ "$(echo "$bad" | grep -c .)" -lt $real ] && echo " (+ unnamed: see the mcuda lines in $L)")"; exit 1
fi
[ -n "$nf" ] && [ $rc != 0 ] && rc=0   # (the only failures were the expected ones: sysinfo's rc 1 is theirs)
echo "$msg; rc $rc"
exit $rc
