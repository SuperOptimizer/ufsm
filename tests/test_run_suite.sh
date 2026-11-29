#!/usr/bin/env bash
# test_run_suite: the runner's own contract (2026-11-14, ops audit #2 / #7), on a mock manifest; touches no GPU.
#   exit 0 all pass | 1 a failure | 3 GPU tests not run (NOGPU / BUSY / NEED2) | -I makes 3 into 0;
#   a card whose gpu<i>.excl is held exclusively (a training run) -> BUSY after -W s, with the holder's pid in the test log.
set -u
H=$(cd "$(dirname "$0")/.." && pwd); D=${TMPDIR:-/tmp}/trs.$$; mkdir -p "$D"; trap '[ -n "$LP" ] && { pkill -P "$LP"; kill "$LP"; } 2> /dev/null; rm -rf -- "$D"' EXIT; LP=
M=$D/manifest.txt; R=$H/tests/run_suite.sh; fails=0
cat > "$M" <<'EOF'
t_pass  |       | 1 | true
t_skip  |       | 1 | echo SKIP nothing to do
t_gpu   | gpu   | 1 | true
t_gpu2  | gpu2  | 1 | true
t_fail  | slow  | 1 | false
EOF
run() { SUITE_MANIFEST=$M SUITE_LOCK_DIR=$D/locks timeout 120 "$R" -o "$D/out.$1" "${@:2}" > "$D/log.$1" 2>&1; echo $?; }
st() { awk -F'\t' -v t="$2" '$1 == t {print $2}' "$D/out.$1/results.tsv"; }
check() { [ "$2" = "$3" ] && echo "ok: $1" || { echo "FAIL: $1: got '$2', want '$3'"; fails=$((fails + 1)); }; }

check "CPU tests only, -g none: exit 3 (INCOMPLETE)" "$(run a -g none 't_pass|t_skip|^t_gpu$')" 3
check "-g none: t_gpu NOGPU" "$(st a t_gpu)" NOGPU
check "t_skip reported SKIP" "$(st a t_skip)" SKIP
grep -q 'INCOMPLETE: 1 GPU tests not run' "$D/log.a" && echo "ok: summary says INCOMPLETE" || { echo "FAIL: no INCOMPLETE line"; fails=$((fails + 1)); }
check "-I: exit 0" "$(run b -g none -I 't_pass|^t_gpu$')" 0
check "CPU only selection: exit 0" "$(run c -g none 't_pass|t_skip')" 0
check "a failure: exit 1 (beats INCOMPLETE)" "$(run d -g none -t all 't_fail|^t_gpu$')" 1
check "one GPU listed: an untagged gpu2 test is NEED2" "$(run e -g 0 -F -W 2 't_gpu2'; st e t_gpu2)" "3
NEED2"
# a training run's exclusive lock on GPU 0: the test waits -W s and is BUSY, the log names the holder (no GPU is touched: never started)
mkdir -p "$D/locks"; flock -x "$D/locks/gpu0.excl" sleep 300 > /dev/null 2>&1 < /dev/null & LP=$!; sleep 0.5
check "card held exclusively: exit 3" "$(run f -g 0 -F -W 2 '^t_gpu$')" 3
check "card held exclusively: BUSY" "$(st f t_gpu)" BUSY
grep -q 'flock -x' "$D/out.f/logs/t_gpu.log" && echo "ok: the holder is named" || { echo "FAIL: no holder in the log"; cat "$D/out.f/logs/t_gpu.log"; fails=$((fails + 1)); }
# -J: a passing GPU test's MCUDA_KLOG list is stored; the next -J run warms the union first (a mock ufsm records its environment)
# and the GPU test starts only after it
mkdir -p "$D/bin" "$D/klog"
printf '#!/bin/sh\necho "$MCUDA_PRECOMPILE $MCUDA_PRECOMPILE_ONLY" > %s/warm.env; cat "${MCUDA_PRECOMPILE_ONLY#@}" >> %s/warm.env; sleep 1; date +%%s.%%N > %s/warm.t\n' "$D" "$D" "$D" > "$D/bin/ufsm"
chmod +x "$D/bin/ufsm"
cat > "$D/mj.txt" <<'EOF'
t_kg    | gpu   | 1 | echo k_b >> "$MCUDA_KLOG"; echo k_a >> "$MCUDA_KLOG"; echo _Z15devmath_undef_kPi >> "$MCUDA_KLOG"; date +%s.%N > "$UFSM_TEST_TMP/../../t_kg.t"
EOF
jrun() { JIT_WARM_ANY=1 SUITE_MANIFEST=$D/mj.txt SUITE_LOCK_DIR=$D/locks SUITE_KLOG_DIR=$D/klog timeout 120 "$R" -o "$D/out.$1" -B "$D/bin" -g 0 -F "${@:2}" > "$D/log.$1" 2>&1; echo $?; }
pkill -P "$LP" 2> /dev/null; kill "$LP" 2> /dev/null; LP=
check "-J without lists: runs as before" "$(jrun j1 -J 2)" 0
check "the passing GPU test's kernel list is stored" "$(tr '\n' ' ' < "$D/klog/t_kg" 2> /dev/null)" "_Z15devmath_undef_kPi k_a k_b "   # (LC_ALL=C order: same on the desk and the hostfs mbox sort)
check "-J with a list: exit 0" "$(jrun j2 -J 3)" 0
# (_Z15devmath_undef_kPi is in tests/jit_expect_fail.txt: stored with the test's list, left out of the warm-up)
check "the warm-up got N and the list" "$(head -1 "$D/warm.env" 2> /dev/null | cut -d' ' -f1); $(tail -n +2 "$D/warm.env" 2> /dev/null | tr '\n' ' ')" "3; k_a k_b "
check "the GPU test started after the warm-up" "$(awk 'NR == FNR {w = $1; next} {print ($1 > w) ? "after" : "before"}' "$D/warm.t" "$D/out.j2/t_kg.t" 2> /dev/null)" after
# -c's map (tests/srcdeps.awk): a binary depends on the files of the objects its own objects reach through symbols (strong and weak
# references), constructor objects included; a linked but unreferenced object (b.o) and files outside the repo do not count
got=$(awk -v R=/r/ -f "$H/tests/srcdeps.awk" <<'EOF' | sort | tr '\n' ' '
L t CMakeFiles/t.dir/t.o
L t a.o
L t b.o
L t c.o
L t w.o
L u a.o
L u CMakeFiles/u.dir/u.o
U CMakeFiles/t.dir/t.o fa
U CMakeFiles/t.dir/t.o fw
D a.o fa
D b.o fb
D w.o fw
R c.o
H CMakeFiles/t.dir/t.o /r/tests/t.c
H a.o /r/src/a.c
H a.o /r/src/a.h
H a.o /usr/include/stdio.h
H b.o /r/src/b.c
H c.o /r/src/c.cu
H w.o /r/src/w.cu
H CMakeFiles/u.dir/u.o /r/tests/u.c
EOF
)
check "srcdeps.awk: reach map" "$got" "t src/a.c t src/a.h t src/c.cu t src/w.cu t tests/t.c u tests/u.c "
[ $fails = 0 ] && echo "test_run_suite: ok" || { echo "test_run_suite: $fails failure(s)"; exit 1; }
