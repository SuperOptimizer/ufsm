#!/usr/bin/env bash
# tests/run_suite.sh: the ufsm test suite runner (the CMake targets test / test-slow / test-all call it). Pure bash + flock.
#
#   tests/run_suite.sh [options] [REGEX...]     run the tests of the manifest tests/suite.txt (REGEX: only names matching one)
#     -t TIER   fast (default: everything not tagged slow; the merge gate) | slow (only the slow tag) | all |
#               smoke (only the smoke tag: a cross-section of the fast tier for the edit loop, ~1 min)
#     -c REF    only the tests that the files changed since git REF (and uncommitted / untracked ones) can affect (see srcdeps)
#     -j N      tests in parallel (default: cgroup-aware CPUs, 2..16; env SUITE_J)
#     -T N      CPU threads per test, exported as UFSM_NCPU / UFSM_FIT_THREADS / UFSM_TIFF_THREADS / OMP_NUM_THREADS
#               (default 2 CPUs / j, at least 2; env SUITE_THREADS)
#     -B DIR    build dir holding the test binaries ($B in the manifest; default build-verify)
#     -o DIR    output dir: logs/<name>.log, results.tsv, summary.txt (default $TMPDIR/ufsm-suite-<pid>)
#     -g LIST   GPU indices to use, e.g. "0" or "0,1" (default: every GPU nvidia-smi lists, most free memory first);
#               "none" runs no GPU test (they are reported SKIP)
#     -G N      GPU tests at a time per GPU (default: free memory / 2.5 GB, 2..8; env SUITE_GPU_SLOTS)
#     -x S      per-test timeout in seconds (default 1800)
#     -W S      how long a GPU test waits for a card held by someone else (a training run's exclusive lock, or a foreign process
#               with >= 1 GB on it) before it is reported BUSY (default 300; env SUITE_LOCK_WAIT); the wait is per card and suite:
#               once a card timed out, later tests give up on it at once while it stays held
#     -F        ignore foreign GPU processes (only the locks decide)
#     -I        incomplete is fine: exit 0 instead of 3 when GPU tests were not run (the edit loop; never a merge gate)
#     -P        profile: strace marks the tests that open /dev/nvidia* (gpu column "+nv"), nvidia-smi samples their GPU memory
#     -l        list the selected tests and exit
#     -X REGEX  leave out the tests whose name matches (e.g. '~(racecheck|memcheck)' on a shared card)
#     -K TAGS   only the tests carrying one of TAGS (an ERE over tag names, e.g. 'gpu|gpu2': the GPU half alone, for a GPU slot)
#     -J N      JIT warm-up first: the kernels the selected GPU tests loaded when they last passed (per-test lists in $SUITE_KLOG_DIR,
#               default ~/.cache/ufsm-suite/klog, recorded by every GPU test through mcudahw's MCUDA_KLOG) are compiled N at a time by
#               one process (MCUDA_PRECOMPILE=N, MCUDA_PRECOMPILE_ONLY=@list) before any GPU test starts; CPU tests run meanwhile.
#               After a pin move or a kernel edit the tests otherwise JIT inside their timeouts, each kernel once per process that
#               launches it (test_flatten_gpu: 427 s cold vs 22 s warm). Needs an mcudahw with KLOG (microc jitorder-20261120 151dc28+;
#               an older one ignores both variables). A test without a list JITs lazily as before.
# Manifest lines: NAME | TAGS | EST_SECONDS | COMMAND   (bash, run from the repo root, $B = the build dir; # comments)
#   tags: gpu (takes a GPU lock, CUDA_VISIBLE_DEVICES = that GPU), gpu2 (both GPUs when there are two), slow (test-slow tier),
#   flaky (a failure is retried once and reported FLAKY when the retry passes), solo (runs with nothing else in this suite).
# GPU locks are machine-wide ($SUITE_LOCK_DIR, default /tmp/ufsm-suite-locks): a test holds gpu<i>.excl SHARED (flock -s) and one
# slot lock gpu<i>.<slot>. A training run takes gpu<i>.excl EXCLUSIVE (flock -x) for its lifetime, so no suite test lands on its
# card whatever the slot count (the old slot-only scheme leaked: a trainer held slots .0 / .1, a suite sized for free memory took .2+).
# A card with a foreign compute process (>= 1 GB, not a suite test: /proc/<pid>/environ has no UFSM_SUITE_TEST) counts as held too.
# Concurrent suites (several agents on one machine) share the GPUs one test at a time. Tests start longest-first (EST).
# gpu2 tests on a machine with one GPU: the ones tagged l2 run there (UFSM_TEST_GPUS=0,0: train --gpus 0,0 = two logical devices on the
# card, or the test's own one-GPU fallback);
# the others are reported NEED2.
# Statuses: PASS, FLAKY (passed on the retry), SKIP (the test printed a line starting "SKIP" and exited 0), FAIL, TIMEOUT, and the
# not-run ones NOGPU (no GPU here / -g none), BUSY (its card stayed held -W seconds), NEED2 (a gpu2 test, one GPU, not l2).
# Exit 0: everything selected passed. 1: a FAIL / TIMEOUT. 3: no failure, but GPU tests were not run (INCOMPLETE: not a merge gate;
# -I turns it into 0). 2: usage / manifest errors.
# Also (suitefix): a test exiting 77 is SKIP; a gpu test the runner granted a card that still prints "SKIP: no GPU" is FAIL; "PARTIAL: ..."
# lines (a part needing e.g. two GPUs) are listed in the summary, as are the skipped tests with their reason.
set -u
H=$(cd "$(dirname "$0")/.." && pwd); cd "$H" || exit 2
MANIFEST=${SUITE_MANIFEST:-$H/tests/suite.txt}
TIER=fast; CHANGED=; J=${SUITE_J:-}; T=${SUITE_THREADS:-}; BDIR=build-verify; OUT=; GPUS=; GSLOTS=${SUITE_GPU_SLOTS:-}; TO=1800; PROF=0; LIST=0
LWAIT=${SUITE_LOCK_WAIT:-300}; NOFOREIGN=0; INCOK=0; WARM=0; KLOGD=${SUITE_KLOG_DIR:-$HOME/.cache/ufsm-suite/klog}; EXCL=; ONLYTAG=
while getopts "t:c:j:T:B:o:g:G:x:W:J:X:K:FIPlh" o; do case $o in
  J) WARM=$OPTARG;; X) EXCL=$OPTARG;; K) ONLYTAG=$OPTARG;;
  t) TIER=$OPTARG;; c) CHANGED=$OPTARG;; j) J=$OPTARG;; T) T=$OPTARG;; B) BDIR=$OPTARG;; o) OUT=$OPTARG;; g) GPUS=$OPTARG;; G) GSLOTS=$OPTARG;;
  x) TO=$OPTARG;; W) LWAIT=$OPTARG;; F) NOFOREIGN=1;; I) INCOK=1;; P) PROF=1;; l) LIST=1;; *) sed -n '2,40p' "$0"; exit 2;; esac; done
shift $((OPTIND - 1)); FILTERS=("$@")
case $TIER in fast|slow|all|smoke) ;; *) echo "run_suite: tier $TIER (fast|slow|all|smoke)" >&2; exit 2;; esac

# CPUs this process may use: UFSM_NCPU, else min(nproc (affinity), every cgroup v2 cpu.max quota on the path to the root, the v1 cfs quota)
ncpu() {
  [ -n "${UFSM_NCPU:-}" ] && { echo "$UFSM_NCPU"; return; }
  local n q p d cg; n=$(nproc 2> /dev/null || echo 1)
  cg=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup 2> /dev/null); d=/sys/fs/cgroup${cg%/}
  while :; do
    if [ -r "$d/cpu.max" ] && read -r q p < "$d/cpu.max" && [ "$q" != max ] && [ "${p:-0}" -gt 0 ]; then
      q=$((q / p)); [ $q -lt 1 ] && q=1; [ $q -lt $n ] && n=$q; fi
    [ "$d" = /sys/fs/cgroup ] || [ -z "$d" ] && break; d=${d%/*}; [ -z "$d" ] && d=/sys/fs/cgroup
  done
  for d in cpu cpu,cpuacct cpuacct,cpu; do   # (cgroup v1: cfs_quota_us / cfs_period_us, -1 = none)
    if [ -r "/sys/fs/cgroup/$d/cpu.cfs_quota_us" ] && q=$(cat "/sys/fs/cgroup/$d/cpu.cfs_quota_us") && p=$(cat "/sys/fs/cgroup/$d/cpu.cfs_period_us" 2> /dev/null) &&
       [ "${q:-0}" -gt 0 ] && [ "${p:-0}" -gt 0 ]; then q=$((q / p)); [ $q -lt 1 ] && q=1; [ $q -lt $n ] && n=$q; fi
  done
  echo "$n"
}
NC=$(ncpu)
# (measured 2026-11-13: the fast tier averages ~1.1 CPUs a test, and the GPU tests wait on the card: -j CPUs instead of CPUs / 3 took the
#  10-CPU pod from 546 to 361 s; T = 2 CPUs / j threads oversubscribes the few multi-threaded tests a little, which keeps their tail short)
[ -z "$J" ] && { J=$NC; [ $J -lt 2 ] && J=2; [ $J -gt 16 ] && J=16; }
[ -z "$T" ] && { T=$((2 * NC / J)); [ $T -lt 2 ] && T=2; }

# GPUs, most free memory first
GFREE=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2> /dev/null | tr -d ' ' | sort -t, -k2,2nr)
# no nvidia-smi (the glibc-free hostfs pod image): the GPUs from `ufsm sysinfo` ("gpu N: ..., 33.7 GB (33.1 GB free), ..."), MiB free
if [ -z "$GFREE" ] && ! command -v nvidia-smi > /dev/null 2>&1 && [ -x "$BDIR/ufsm" ]; then
  GFREE=$("$BDIR/ufsm" sysinfo 2> /dev/null | awk '/^gpu [0-9]+:/ { i = $2; sub(/:/, "", i); if (match($0, /\(([0-9.]+) GB free/)) {
           f = substr($0, RSTART + 1, RLENGTH - 1); sub(/ GB free/, "", f); printf "%s,%d\n", i, f * 1e9 / 1048576 } }' | sort -t, -k2,2nr)
fi
if [ -z "$GPUS" ]; then
  GPUS=$(echo "$GFREE" | cut -d, -f1 | tr '\n' , | sed 's/,*$//')
  [ -z "$GPUS" ] && GPUS=none
fi
[ "$GPUS" = none ] && GL=() || IFS=, read -ra GL <<< "$GPUS"
# GPU slots: by the least free memory of the GPUs used, 2.5 GB a slot (the largest fast-tier test peaks at ~2 GB), 2..8; a card a
# training run holds keeps 2
if [ -z "$GSLOTS" ]; then
  mf=; for i in "${GL[@]}"; do f=$(echo "$GFREE" | awk -F, -v i="$i" '$1 == i {print $2}'); [ -n "$f" ] && { [ -z "$mf" ] || [ "$f" -lt "$mf" ]; } && mf=$f; done
  GSLOTS=$(( ${mf:-0} / 2500 )); [ $GSLOTS -lt 2 ] && GSLOTS=2; [ $GSLOTS -gt 8 ] && GSLOTS=8
fi
NG=${#GL[@]}; GCAP=$((NG * GSLOTS))
LOCKD=${SUITE_LOCK_DIR:-/tmp/ufsm-suite-locks}; mkdir -p "$LOCKD" 2> /dev/null; chmod 1777 "$LOCKD" 2> /dev/null

# manifest -> selected tests
NAMES=(); declare -A TAGS EST CMD
while IFS= read -r line; do
  line=${line%%$'\r'}; [[ -z "${line// }" || $line == \#* ]] && continue
  IFS='|' read -r n tg es cm <<< "$line"
  # (trimmed in bash: the $(echo) / tr / sed subshells, 4 per line, took 7.5 s wall / 5.7 CPU-s per runner start on the loaded desk)
  n=${n//[[:space:]]/}; tg=${tg//[[:space:]]/}; es=${es//[[:space:]]/}; cm=${cm#"${cm%%[![:space:]]*}"}
  [ -z "$n" ] || [ -z "$cm" ] && { echo "run_suite: bad manifest line: $line" >&2; exit 2; }
  case ",$tg," in *,slow,*) s=1;; *) s=0;; esac
  [ $TIER = fast ] && [ $s = 1 ] && continue
  [ $TIER = slow ] && [ $s = 0 ] && continue
  [ $TIER = smoke ] && { case ",$tg," in *,smoke,*) ;; *) continue;; esac; }
  if [ ${#FILTERS[@]} -gt 0 ]; then m=0; for f in "${FILTERS[@]}"; do [[ $n =~ $f ]] && m=1; done; [ $m = 0 ] && continue; fi
  [ -n "$EXCL" ] && [[ $n =~ $EXCL ]] && continue
  [ -n "$ONLYTAG" ] && ! [[ ",$tg," =~ ,($ONLYTAG), ]] && continue
  [ -n "${TAGS[$n]+x}" ] && { echo "run_suite: duplicate test name $n" >&2; exit 2; }
  NAMES+=("$n"); TAGS[$n]=$tg; EST[$n]=${es:-10}; CMD[$n]=$cm
done < "$MANIFEST"
hastag() { case ",${TAGS[$1]}," in *,$2,*) return 0;; esac; return 1; }

# -c REF: only the tests a change since REF (commits, the working tree and untracked files) can affect. A test depends on the files
# its command and scripts name, and on the repo files its binaries are made of. With a ninja build dir (every preset), that is the map
# tests/srcdeps.awk builds ($BDIR/.srcdeps.map, rebuilt when a binary is newer): the sources and headers (ninja's depfiles) of the
# objects a binary's own objects reach through symbol references, so a one-line .cu edit selects the tests whose binaries call into
# that unit, not every binary that links the GPU ops (2026-11-20: nn_opt.cu 266 -> 69 binaries' tests; nn_gpudec 162 -> 5). Without
# build.ninja, the old rule: DWARF line-table basenames, and every CUDA file for a binary with nn_init. A build-system or runner change
# selects everything. For the edit loop; the merge gate stays -t fast.
depmap() {   # (re)build $BDIR/.srcdeps.map; returns 1 when the build dir has no build.ninja / tools
  local m=${SUITE_SRCDEPS:-$BDIR/.srcdeps}.map
  [ -f "$BDIR/build.ninja" ] && command -v ninja > /dev/null && command -v nm > /dev/null || return 1
  [ -f "$m" ] && [ -z "$(find "$BDIR" -maxdepth 1 -type f -perm -u+x -newer "$m" -print -quit 2> /dev/null)" ] && [ "$m" -nt "$BDIR/build.ninja" ] && [ "$m" -nt "$H/tests/srcdeps.awk" ] && [ "$m" -nt "$H/tests/run_suite.sh" ] && return 0
  ( cd "$BDIR" || exit 1
    awk '/^build [^ :]+: C_EXECUTABLE_LINKER/ { b = $2; sub(/:$/, "", b); for (i = 4; i <= NF && $i !~ /^\|/; i++) if ($i ~ /\.o$/) print "L", b, $i }' build.ninja > .srcdeps.links.$$
    awk '{print $3}' .srcdeps.links.$$ | sort -u > .srcdeps.objs.$$
    { cat .srcdeps.links.$$
      xargs -a .srcdeps.objs.$$ nm -A 2> /dev/null | awk '{o = $1; sub(/:.*/, "", o); if (NF != 3) next; if ($2 ~ /^[TDBRVWCGSIu]$/) print "D", o, $3; else if ($2 ~ /^[Uwv]$/) print "U", o, $3}'   # (w / v: weak references, render.c -> nn_render's rgpu_*)
      xargs -a .srcdeps.objs.$$ readelf -SW 2> /dev/null | awk '/^File: / {o = $2} /\.init_array|\.ctors/ && o != "" {print "R", o; o = ""}'
      ninja -t deps 2> /dev/null | awk '/^[^ ].*: #deps/ {o = $1; sub(/:$/, "", o); next} NF {print "H", o, $1}'
    } | awk -v R="$H/" -f "$H/tests/srcdeps.awk" > .srcdeps.map.$$; rc=$?
    rm -f .srcdeps.links.$$ .srcdeps.objs.$$; exit $rc ) && mv "$BDIR/.srcdeps.map.$$" "$m" || { rm -f "$BDIR/.srcdeps.map.$$"; return 1; }
}
srcdeps() {   # a binary's dependency basenames (one per line), "@cuda" when it links nn.o (the fallback without build.ninja)
  local b=$1 c; c=${SUITE_SRCDEPS:-$BDIR/.srcdeps}/${b##*/}; [ -x "$b" ] || return 0
  if [ ! -f "$c" ] || [ "$c" -ot "$b" ]; then
    mkdir -p "${c%/*}"
    { readelf -wl "$b" 2> /dev/null | grep -oE '[A-Za-z0-9_.+-]+\.(h|cuh|c|cu|inc)$' | sort -u
      nm "$b" 2> /dev/null | grep -qE ' T nn_init$' && echo @cuda; true; }  > "$c.$$" && mv "$c.$$" "$c"
  fi
  cat "$c"
}
if [ -n "$CHANGED" ]; then
  mapfile -t CF < <({ git diff --name-only "$CHANGED" -- 2> /dev/null; git ls-files --others --exclude-standard 2> /dev/null; } | sort -u)
  ALLC=0; for f in "${CF[@]}"; do case $f in Makefile|CMakeLists.txt|CMakePresets.json|*.cmake|cmake/*|tests/run_suite.sh|tests/srcdeps.awk) ALLC=1;; esac; done
  if [ $ALLC = 0 ]; then
    KEEP=(); declare -A MLINE HITB   # manifest lines added or changed since REF: those tests run; HITB: binaries made of a changed file
    while IFS='|' read -r n _; do n=${n#+}; n=${n//[[:space:]]/}; [ -n "$n" ] && MLINE[$n]=1; done < <(git diff "$CHANGED" -- "$MANIFEST" 2> /dev/null | grep -E '^\+[^+#]')
    MAP=0; if depmap; then MAP=1
      while read -r b _; do HITB[$b]=1; done < <(printf '%s\n' "${CF[@]}" | awk 'NR == FNR {c[$1] = 1; next} $2 in c' - "${SUITE_SRCDEPS:-$BDIR/.srcdeps}.map")
    fi
    for n in "${NAMES[@]}"; do
      cm=${CMD[$n]}; bins=(); scripts=(); hit=0; [ -n "${MLINE[$n]+x}" ] && { KEEP+=("$n"); continue; }
      for w in $cm; do w=${w#./}; case $w in \$B/*) bins+=("$BDIR/${w#\$B/}");; build*/*) bins+=("$w");; tests/*) scripts+=("$w");; esac; done
      for s in "${scripts[@]}"; do [ -f "$s" ] && for w in $(grep -oE 'build[a-z0-9-]*/[A-Za-z0-9_]+' "$s" | sort -u); do bins+=("$BDIR/${w#*/}"); done; done
      if [ $MAP = 1 ]; then   # (a binary of another build dir, e.g. build/ufsm for a verify suite, by its namesake in $BDIR)
        for b in "${bins[@]}"; do [ -n "${HITB[${b##*/}]+x}" ] && { hit=1; break; }; done
      else deps=" $(for b in "${bins[@]}"; do srcdeps "$b"; done | sort -u | tr '\n' ' ')"; fi
      [ $hit = 0 ] && for f in "${CF[@]}"; do
        [[ " $cm " == *"$f"* ]] && { hit=1; break; }
        for s in "${scripts[@]}"; do [ "$s" = "$f" ] && hit=1; done; [ $hit = 1 ] && break
        [ $MAP = 1 ] && continue
        case $f in src/*.cu|src/*.cuh) [[ $deps == *" @cuda "* ]] && { hit=1; break; };; esac
        case $f in *.c|*.h|*.cu|*.cuh|*.inc) [[ $deps == *" ${f##*/} "* ]] && { hit=1; break; };; esac
      done
      [ $hit = 0 ] && hastag "$n" anysrc && for f in "${CF[@]}"; do case $f in src/*) hit=1; break;; esac; done   # (whole-tree source checks: lints)
      [ $hit = 1 ] && KEEP+=("$n")
    done
    echo "run_suite: -c $CHANGED: ${#CF[@]} changed files select ${#KEEP[@]} of ${#NAMES[@]} tests ($([ $MAP = 1 ] && echo "symbol-reach map" || echo "line tables"))"
    NAMES=("${KEEP[@]}")
  else echo "run_suite: -c $CHANGED: a build or runner file changed, every test selected"; fi
fi
[ ${#NAMES[@]} = 0 ] && { echo "run_suite: no test selected" >&2; exit 2; }
isgpu() { hastag "$1" gpu || hastag "$1" gpu2; }
# longest first
mapfile -t QUEUE < <(for n in "${NAMES[@]}"; do echo "${EST[$n]} $n"; done | sort -k1,1nr -s | cut -d' ' -f2-)
if [ $LIST = 1 ]; then for n in "${QUEUE[@]}"; do printf '%-48s %-14s %6s  %s\n' "$n" "${TAGS[$n]:--}" "${EST[$n]}" "${CMD[$n]}"; done; exit 0; fi

# old default output dirs (failed runs keep theirs; on tmpfs that is RAM): this user's, older than 2 days, their runner gone
for d in "${TMPDIR:-/tmp}"/ufsm-suite-*; do
  [ -d "$d" ] && [ -O "$d" ] && [[ ${d##*/} =~ ^ufsm-suite-([0-9]+)$ ]] || continue
  kill -0 "${BASH_REMATCH[1]}" 2> /dev/null && continue
  [ -n "$(find "$d" -maxdepth 0 -mtime +2 2> /dev/null)" ] && case "$d" in */ufsm-suite-[0-9]*) rm -rf -- "$d";; esac
done
[ -z "$OUT" ] && OUT=${TMPDIR:-/tmp}/ufsm-suite-$$
mkdir -p "$OUT/logs" "$OUT/res" "$OUT/tmp" || exit 2
OUT=$(cd "$OUT" && pwd)
# a card another run in this OUT gave up on (busy.<i>) is not this run's: a reused -o OUT kept the marker and every GPU test of the rerun
# reported BUSY at once, -W notwithstanding (merge3 11-15: 201 BUSY after 1 s); the results of the earlier run are overwritten anyway
rm -f -- "$OUT"/busy.*
# -J N: one warm-up process ahead of the GPU tests (they wait for it; CPU tests do not), over the union of their recorded kernel lists
WARMING=0
if [ "$WARM" -gt 0 ] && [ $NG -gt 0 ] && [ -x "$BDIR/ufsm" ]; then
  wl=(); for n in "${NAMES[@]}"; do isgpu "$n" && [ -s "$KLOGD/$n" ] && wl+=("$KLOGD/$n"); done
  if [ ${#wl[@]} -gt 0 ]; then
    # (the kernels of tests/jit_expect_fail.txt fail to compile on purpose: left out; the warm-up runs through jit_warm.sh, which names
    # any other failed kernel and exits 1 on it, 2026-11-29: a slot's _jitwarm FAILed on devmath_undef_k alone, "1 failed", unnamed)
    sort -u "${wl[@]}" | grep -vxF -f <(sed -E 's/#.*//; s/[[:space:]]+//g; /^$/d' tests/jit_expect_fail.txt) > "$OUT/warm.list"
  fi
  if [ ${#wl[@]} -gt 0 ] && [ -s "$OUT/warm.list" ]; then   # (an empty @FILE would not mean "none")
    n=_jitwarm; TAGS[$n]=gpu; EST[$n]=3600; CMD[$n]="MCUDA_PRECOMPILE_ONLY=@$OUT/warm.list bash $H/scripts/toolchain/jit_warm.sh $(cd "$BDIR" && pwd)/ufsm $WARM"
    NAMES=("$n" "${NAMES[@]}"); QUEUE=("$n" "${QUEUE[@]}"); WARMING=1
    echo "run_suite: -J $WARM: warming $(wc -l < "$OUT/warm.list") kernels of ${#wl[@]} GPU tests first"
  fi
fi
TIMEBIN=; [ -x /usr/bin/time ] && TIMEBIN=/usr/bin/time
# a test binary in the build dir that no manifest line runs (a merge that added a test to tests/targets.cmake only): say so
declare -A MWORD; while read -r w; do MWORD[$w]=1; done < <(grep -oE '[A-Za-z0-9_]+' "$MANIFEST" | sort -u)   # (one grep, not one per binary)
for f in "$BDIR"/test_*; do [ -x "$f" ] || continue; [ -n "${MWORD[${f##*/}]+x}" ] || echo "run_suite: WARNING: $f is not in $MANIFEST (add a line, or it never runs)"; done
echo "run_suite: ${#QUEUE[@]} tests ($TIER) from $BDIR, -j $J, $T threads/test, GPUs ${GPUS} x $GSLOTS, logs $OUT/logs ($(hostname), $NC CPUs)"

# profile: nvidia-smi samples every 0.5 s, each GPU process mapped to its test through /proc/<pid>/environ (UFSM_SUITE_TEST)
SAMPLER=
if [ $PROF = 1 ] && [ $NG -gt 0 ]; then
  ( while :; do
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2> /dev/null | while IFS=', ' read -r p m; do
        t=$(tr '\0' '\n' < /proc/$p/environ 2> /dev/null | sed -n 's/^UFSM_SUITE_TEST=//p'); [ -n "$t" ] && echo "$t $m"; done
      sleep 0.5; done ) >> "$OUT/gpumem.txt" 2> /dev/null &
  SAMPLER=$!
fi

# one test (runs in a background subshell): GPU lock, timeout, timing, one retry for flaky tests -> $OUT/res/<name>
# res line: status rc wall user sys maxrss_mb gpus attempts
# who holds card $1: the exclusive lock's holder (lslocks), else a foreign compute process (>= 1 GB, no UFSM_SUITE_TEST / UFSM_SUITE_GUEST in its
# environment; nvidia-smi sampled at most every 10 s into $OUT/gpuusers); prints "pid command" or nothing when the card is free of both
UUIDS=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2> /dev/null | tr -d ' ')
holder() {
  local i=$1 lf=$LOCKD/gpu$1.excl p
  if command -v lslocks > /dev/null; then
    p=$(lslocks -n -o PID,MODE,PATH 2> /dev/null | awk -v f="$lf" '$3 == f && $2 == "WRITE" {print $1; exit}')
    [ -n "$p" ] && { echo "$p $(tr '\0' ' ' < /proc/$p/cmdline 2> /dev/null | cut -c1-120) (exclusive lock $lf)"; return; }
  fi
  foreign "$i"
}
# a foreign compute process on card $1 (the half of holder() the poll loop needs once it holds gpu<i>.excl shared: no exclusive holder
# can exist then, so no lslocks; that ran every 0.2-0.6 s per waiting test and cost ~1 core while a -W 3600 suite waited, 2026-11-20)
foreign() {
  local i=$1 p u m f c t
  [ $NOFOREIGN = 1 ] && return
  f=$OUT/gpuusers; t=$f.$BASHPID
  if [ ! -f "$f" ] || [ $(( $(date +%s) - $(stat -c %Y "$f" 2> /dev/null || echo 0) )) -ge 10 ]; then
    nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits 2> /dev/null | tr -d ' ' > "$t" && mv -f "$t" "$f"
  fi
  [ -f "$f" ] || return
  u=$(echo "$UUIDS" | awk -F, -v i="$i" '$1 == i {print $2}'); [ -z "$u" ] && return
  while IFS=, read -r p c m; do
    [ "$c" = "$u" ] && [ "${m:-0}" -ge 1024 ] || continue
    tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep -qE '^UFSM_SUITE_(TEST|GUEST)=' && continue   # (GUEST: a trainer's side work on a shared card, e.g. try9's CT decode + ink on card 1: suites run beside it)
    echo "$p $(tr '\0' ' ' < /proc/$p/cmdline 2> /dev/null | cut -c1-120) (${m} MiB on GPU $i, not a suite test)"; return
  done < "$f"
}

# one test (runs in a background subshell): GPU lock, timeout, timing, one retry for flaky tests -> $OUT/res/<name>
# res line: status rc wall user sys maxrss_mb gpus attempts
run_one() {
  local n=$1 cm=${CMD[$1]} log=$OUT/logs/$1.log tmp=$OUT/tmp/$1 g= fds=() a rc st=FAIL wall=0 us=0 sy=0 rss=0 want=1 lg=
  if isgpu "$n"; then
    hastag "$n" gpu2 && [ $NG -ge 2 ] && want=2
    hastag "$n" gpu2 && [ $NG = 1 ] && lg=0,0      # (only l2 tests get here on one GPU: the scheduler reports the others NEED2)
    local got=() fd fx i k lf h w0 said= busy
    w0=$(date +%s)
    while [ ${#got[@]} -lt $want ]; do      # first free slot, GPUs in preference order; poll (machine-wide locks)
      busy=0
      for i in "${GL[@]}"; do
        [[ " ${got[*]} " == *" $i "* ]] && continue
        exec {fx}> "$LOCKD/gpu$i.excl" || continue
        h=
        if ! flock -s -n $fx || { h=$(foreign "$i"); [ -n "$h" ]; }; then   # held exclusively (a trainer) or a foreign process on it
          exec {fx}>&-; busy=$((busy + 1)); [ -z "$said" ] && h=${h:-$(holder "$i")}
          [ -z "$said" ] && { echo "run_suite: $n waits for GPU $i: held by ${h:-? (exclusive lock)}"; said=1; }
          continue
        fi
        for ((k = 0; k < GSLOTS; k++)); do
          lf=$LOCKD/gpu$i.$k; exec {fd}> "$lf" || continue
          if flock -n $fd; then got+=("$i"); fds+=($fd $fx); break; fi
          exec {fd}>&-
        done
        if [[ " ${got[*]} " == *" $i "* ]]; then rm -f "$OUT/busy.$i"
        else   # every slot held: by this suite's own tests (it never starts more than its slots: wait) or by someone else
          exec {fx}>&-
          local own=0; for ((k = 0; k < GSLOTS; k++)); do grep -qx "$i.$k" "$OUT"/slots.* 2> /dev/null && own=$((own + 1)); done
          if [ $own -lt $GSLOTS ]; then busy=$((busy + 1))
            [ -z "$said" ] && { h=$(lslocks -n -o PID,PATH 2> /dev/null | awk -v d="$LOCKD/gpu$i." 'index($2, d) == 1 {print $1; exit}')
              echo "run_suite: $n waits for GPU $i: its slot locks are held by pid ${h:-?} $( [ -n "$h" ] && tr '\0' ' ' < /proc/$h/cmdline 2> /dev/null | cut -c1-120)"; said=1; }
          fi
        fi
        [ ${#got[@]} -ge $want ] && break
      done
      # all or nothing: a gpu2 test that holds one slot while it polls for the second deadlocks once every slot is held that way (4 gpu2
      # tests on 2 GPUs x 2 slots stalled the 2026-11-11 suite for 80 min), so a partial set is released before the retry
      if [ ${#got[@]} -lt $want ]; then
        for fd in "${fds[@]}"; do exec {fd}>&-; done; got=(); fds=()
        # held cards: give up after -W s; a card another test of this suite already timed out on (busy.<i>) gives up at once
        if [ $busy -gt 0 ] && [ $busy -gt $(( ${#GL[@]} - want )) ]; then
          local allb=1; for i in "${GL[@]}"; do [ -f "$OUT/busy.$i" ] || allb=0; done
          if [ $allb = 1 ] || [ $(( $(date +%s) - w0 )) -ge "$LWAIT" ]; then
            for i in "${GL[@]}"; do touch "$OUT/busy.$i"; done
            { echo "# $n [${TAGS[$n]}]: BUSY, not run: no GPU free after $(( $(date +%s) - w0 )) s"; for i in "${GL[@]}"; do echo "#   GPU $i: $(holder "$i")"; done; } > "$log"
            echo "BUSY 0 0 0 0 0 - 0" > "$OUT/res/$n"; return
          fi
        fi
        # poll back-off: 0.2-0.6 s for the first 10 s (a slot of this or another suite frees soon), then 2-4 s while a card stays held
        # by a trainer or a foreign process (minutes to hours under -W 3600; the poll is cheap now, but dozens of waiting tests add up)
        if [ $(( $(date +%s) - w0 )) -lt 10 ]; then sleep 0.$((RANDOM % 5 + 2)); else sleep $((RANDOM % 3 + 2)); fi
      fi
    done
    g=$(IFS=,; echo "${got[*]}")
    local slotrec=$OUT/slots.$BASHPID; : > "$slotrec"
    for fd in "${fds[@]}"; do lf=$(readlink /proc/$BASHPID/fd/$fd 2> /dev/null); [[ $lf =~ /gpu([0-9]+)\.([0-9]+)$ ]] && echo "${BASH_REMATCH[1]}.${BASH_REMATCH[2]}" >> "$slotrec"; done
  fi
  for a in 1 2; do
    rm -rf -- "$tmp"; mkdir -p "$tmp"
    local pre=(); [ $PROF = 1 ] && command -v strace > /dev/null && pre=(strace -f -qq --seccomp-bpf -e trace=openat -o "$OUT/tmp/$n.strace")
    command -v stdbuf > /dev/null && pre=(stdbuf -oL -eL "${pre[@]}")   # line-buffered stdout: logs interleave stdout and stderr in order
    local t0 t1; t0=$(date +%s.%N)
    local to=$TO es=${EST[$n]%.*}; [ "${es:-0}" -gt "$to" ] && to=$es   # a test whose EST exceeds -x gets EST as its timeout (the solo racecheck runs: measured x 1.5, sweep 11-14)
    local mark="$OUT/$n.$a.$BASHPID"
    ( export UFSM_SUITE_RUN="$mark" B="$BDIR" TMPDIR="$tmp" UFSM_TEST_TMP="$tmp" UFSM_SUITE_TEST="$n" UFSM_PRED_NO_AXIS=1 UFSM_NCPU=$T UFSM_FIT_THREADS=$T UFSM_TIFF_THREADS=$T \
             OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T UFSM_STARTUP_TIMES=${UFSM_STARTUP_TIMES:-0}
      # a test without the gpu tag sees no GPU: one that needs it fails or skips here instead of using a card without the lock (2026-11-13:
      # test_attn, test_attn_ray / _dfm, test_spiralfit, test_countfield, test_mesh_phase ran untagged on GPUs held by training runs)
      if [ -n "$g" ]; then export CUDA_VISIBLE_DEVICES=$g; else export CUDA_VISIBLE_DEVICES=; fi
      [ -n "$lg" ] && export UFSM_TEST_GPUS=$lg      # (an l2 test on one card: two logical devices)
      [ -n "$g" ] && [ "$n" != _jitwarm ] && export MCUDA_KLOG="$OUT/tmp/$n.klog"   # (the kernels it loads: -J's lists)
      echo $BASHPID > "$OUT/tmp/$n.pid"
      echo "# $n [${TAGS[$n]}] attempt $a gpu=${g:--} $(date '+%F %T') on $(hostname)"; echo "# $cm"
      if [ -n "$TIMEBIN" ]; then exec $TIMEBIN -f '%e %U %S %M' -o "$OUT/tmp/$n.time" timeout -k 20 "$to" "${pre[@]}" bash -c "$cm"
      else TIMEFORMAT='%R %U %S 0'; { time timeout -k 20 "$to" "${pre[@]}" bash -c "$cm" 2>&1; } 2> "$OUT/tmp/$n.time"; fi
    ) > "$log.$a" 2>&1 < /dev/null
    rc=$?; t1=$(date +%s.%N)
    # what the test left running: timeout -k only escalates while its own child lives, so a process that traps SIGTERM (ufsm train
    # checkpoints on it) outlived a test killed for its time and spun on (2026-11-15 pod: an mcc-miscompiled train, 4 h at 200 % CPU,
    # orphaned, holding /root/mega.lock). Every process carrying this attempt's marker goes.
    if [ $rc != 0 ]; then
      local lp= ef; for ef in /proc/[0-9]*/environ; do tr '\0' '\n' < "$ef" 2> /dev/null | grep -qx "UFSM_SUITE_RUN=$mark" && { ef=${ef#/proc/}; lp="$lp ${ef%/environ}"; }; done   # (no grep -z: mbox)
      [ -n "$lp" ] && { kill -KILL $lp 2> /dev/null; echo "run_suite: killed what the test left running: $(echo $lp)" >> "$log.$a"; }
    fi
    read -r wall us sy rss < <(tail -n1 "$OUT/tmp/$n.time" 2> /dev/null); [[ ${wall:-x} =~ ^[0-9.]+$ ]] || { wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN {printf "%.2f", b - a}'); us=0; sy=0; rss=0; }
    rss=$(( ${rss:-0} / 1024 ))
    # rc 77 is the automake SKIP code (test_lldec documents it); "SKIP: no GPU" from a test the runner granted a card means the card
    # was unusable (a dead context, no memory), so it is a failure, not a skip (tests/test_gpu.h, mini audit suite.md 1)
    if [ $rc = 0 ] || [ $rc = 77 ]; then st=PASS; { [ $rc = 77 ] || grep -q '^SKIP' "$log.$a"; } && st=SKIP; [ $a = 2 ] && [ $st = PASS ] && st=FLAKY
      if [ $st = SKIP ] && [ -n "$g" ] && grep -q '^SKIP: no GPU' "$log.$a"; then st=FAIL; echo "run_suite: FAIL: granted GPU $g but the test reports no GPU" >> "$log.$a"; fi
    elif [ $rc = 124 ] || [ $rc = 137 ]; then st=TIMEOUT; else st=FAIL; fi
    [ $a = 1 ] && mv "$log.1" "$log" || { echo; echo "######## retry (attempt 1 failed above)"; cat "$log.2"; } >> "$log"
    rm -f "$log.2"
    [ $rc = 0 ] || ! hastag "$n" flaky && break
  done
  if [ $PROF = 1 ] && [ -f "$OUT/tmp/$n.strace" ]; then grep -q '/dev/nvidia' "$OUT/tmp/$n.strace" && g="${g:-}+nv"; rm -f "$OUT/tmp/$n.strace"; fi
  rm -f "$OUT/tmp/$n.pid"
  if [ -s "$OUT/tmp/$n.klog" ]; then   # a passing GPU test's kernel list replaces its old one (-J)
    local kt="$KLOGD/$n.$BASHPID"   # (not $BASHPID in the redirect: that expands in sort's forked child)
    { [ $st = PASS ] || [ $st = FLAKY ]; } && mkdir -p "$KLOGD" && LC_ALL=C sort -u "$OUT/tmp/$n.klog" > "$kt" && mv -f "$kt" "$KLOGD/$n"
    rm -f "$OUT/tmp/$n.klog"
  fi
  for fd in "${fds[@]}"; do exec {fd}>&-; done
  rm -f "$OUT/slots.$BASHPID"
  [ $rc = 0 ] && rm -rf -- "$tmp"
  echo "$st $rc $wall $us $sy $rss ${g:--} $a" > "$OUT/res/$n"
}

# scheduler: start longest-first while slots are free; GPU tests only while this suite has a GPU slot free (a CPU test goes instead)
# no python3 here (the hostfs pod image): the tests that need it are SKIP "python3 missing", never run (they would fail, or pass
# vacuously): a command that runs python3 or a .py, or a tests/*.sh it names that calls python3 (2026-11-29, image v3)
declare -A NEEDPY
if [ -n "${UFSM_SUITE_NO_PYTHON:-}" ] || ! command -v python3 > /dev/null 2>&1; then   # (UFSM_SUITE_NO_PYTHON=1: as if absent, for tests of this)
  for n in "${QUEUE[@]}"; do
    cm=${CMD[$n]}
    if [[ $cm =~ (^|[^A-Za-z0-9_])python3?([^A-Za-z0-9_]|$) || $cm =~ \.py([^A-Za-z0-9_]|$) ]]; then NEEDPY[$n]=1; continue; fi
    for w in $cm; do [[ $w == tests/*.sh || $w == */tests/*.sh ]] && [ -f "$H/tests/${w##*/}" ] && grep -q 'python3' "$H/tests/${w##*/}" && { NEEDPY[$n]=1; break; }; done
  done
fi
declare -A PNAME PGPU; RUN=0; GBUSY=0; SOLO=0; DONE=0; TOT=${#QUEUE[@]}; T0=$(date +%s)
finish() {
  local p=$1 n=${PNAME[$1]} r; r=$(cat "$OUT/res/$n" 2> /dev/null || echo "FAIL ? 0 0 0 0 - 1")
  RUN=$((RUN - 1)); [ "${PGPU[$p]}" = 1 ] && GBUSY=$((GBUSY - 1)); hastag "$n" solo && SOLO=0; DONE=$((DONE + 1)); [ "$n" = _jitwarm ] && WARMING=0
  unset "PNAME[$p]" "PGPU[$p]"
  set -- $r; printf '[%3d/%d %5ds] %-7s %7.1fs  %s\n' $DONE $TOT $(( $(date +%s) - T0 )) "$1" "$3" "$n"
}
cleanup() {   # the tests: timeout leads its own process group, its parent (time) pid is in tmp/<name>.pid
  trap - INT TERM; [ -n "$SAMPLER" ] && kill "$SAMPLER" 2> /dev/null; local f c
  for f in "$OUT"/tmp/*.pid; do [ -f "$f" ] || continue; for c in $(pgrep -P "$(cat "$f")" 2> /dev/null); do kill -TERM -- -"$c" 2> /dev/null; done; done
  for p in "${!PNAME[@]}"; do kill -- "$p" 2> /dev/null; done; }
trap 'cleanup; echo "run_suite: interrupted" >&2; exit 130' INT TERM
while [ ${#QUEUE[@]} -gt 0 ] || [ $RUN -gt 0 ]; do
  started=0
  if [ $SOLO = 0 ] && [ $RUN -lt $J ]; then
    for i in "${!QUEUE[@]}"; do
      n=${QUEUE[$i]}
      if [ -n "${NEEDPY[$n]+x}" ]; then echo "SKIP 0 0 0 0 0 - 0" > "$OUT/res/$n"; echo "SKIP: python3 missing (not run)" > "$OUT/logs/$n.log"
        unset "QUEUE[$i]"; QUEUE=("${QUEUE[@]}"); DONE=$((DONE + 1)); printf '[%3d/%d] %-7s (%s)  %s\n' $DONE $TOT SKIP "python3 missing" "$n"; started=1; break; fi
      if isgpu "$n"; then
        nr=; [ $NG = 0 ] && nr="NOGPU no GPU (-g none / no nvidia-smi)"
        [ $NG = 1 ] && hastag "$n" gpu2 && ! hastag "$n" l2 && nr="NEED2 a gpu2 test without the l2 tag, one GPU here"
        if [ -n "$nr" ]; then echo "${nr%% *} 0 0 0 0 0 - 0" > "$OUT/res/$n"; echo "# not run: ${nr#* }" > "$OUT/logs/$n.log"
          unset "QUEUE[$i]"; QUEUE=("${QUEUE[@]}"); DONE=$((DONE + 1)); printf '[%3d/%d] %-7s (%s)  %s\n' $DONE $TOT "${nr%% *}" "${nr#* }" "$n"; started=1; break; fi
        [ $WARMING = 1 ] && [ "$n" != _jitwarm ] && continue
        [ $GBUSY -ge $GCAP ] && continue
      fi
      if hastag "$n" solo; then [ $RUN -gt 0 ] && continue; SOLO=1; fi
      run_one "$n" & p=$!
      PNAME[$p]=$n; PGPU[$p]=0; isgpu "$n" && { PGPU[$p]=1; GBUSY=$((GBUSY + 1)); }; RUN=$((RUN + 1))
      unset "QUEUE[$i]"; QUEUE=("${QUEUE[@]}"); started=1; break
    done
  fi
  [ $started = 1 ] && continue
  [ $RUN = 0 ] && continue
  wait -n -p fin; [ -n "${fin:-}" ] && [ -n "${PNAME[$fin]+x}" ] && finish "$fin"
done
[ -n "$SAMPLER" ] && { kill "$SAMPLER" 2> /dev/null; wait "$SAMPLER" 2> /dev/null; }

# results
{ printf 'name\tstatus\trc\twall_s\tuser_s\tsys_s\tmaxrss_mb\tgpu\tattempts\tgpu_mem_mb\ttags\n'
  for n in "${NAMES[@]}"; do
    r=$(cat "$OUT/res/$n" 2> /dev/null || echo "FAIL ? 0 0 0 0 - 0"); set -- $r
    gm=0; [ -f "$OUT/gpumem.txt" ] && gm=$(awk -v t="$n" '$1 == t && $2 > m {m = $2} END {print m + 0}' "$OUT/gpumem.txt")
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$gm" "${TAGS[$n]:--}"
  done; } > "$OUT/results.tsv"
WALL=$(( $(date +%s) - T0 ))
NINC=$(awk -F'\t' 'NR > 1 && ($2 == "NOGPU" || $2 == "BUSY" || $2 == "NEED2")' "$OUT/results.tsv" | wc -l)
FAILS=$(awk -F'\t' 'NR > 1 && ($2 == "FAIL" || $2 == "TIMEOUT") {print $1}' "$OUT/results.tsv")
{ echo; echo "==== failing tests: logs (last 40 lines; full logs in $OUT/logs)"
  for n in $FAILS; do echo; echo "---- $n: $(awk -F'\t' -v t="$n" '$1 == t {print $2 " rc " $3 " after " $4 " s"}' "$OUT/results.tsv")"; echo "     $OUT/logs/$n.log"
    tail -n 40 "$OUT/logs/$n.log" | sed 's/^/     | /'; done
  echo
  echo "==== summary ($TIER, $BDIR, $(hostname), wall ${WALL} s, -j $J)"
  awk -F'\t' 'NR > 1 {c[$2]++; cpu += $5 + $6} END {for (s in c) printf "  %-8s %d\n", s, c[s]; printf "  cpu      %.0f s (user + sys)\n", cpu}' "$OUT/results.tsv"
  F=$(awk -F'\t' 'NR > 1 && $2 == "FLAKY" {printf " %s", $1}' "$OUT/results.tsv"); [ -n "$F" ] && echo "  flaky (passed on the retry):$F"
  if [ -n "$FAILS" ]; then echo "  FAILED: $(echo $FAILS)"
  elif [ "$NINC" -gt 0 ]; then echo "  INCOMPLETE: $NINC GPU tests not run (NOGPU / BUSY / NEED2): the passes above are no merge gate"
  else echo "  ALL PASSED"; fi
} | tee "$OUT/summary.txt" | { [ -n "$FAILS" ] && cat || sed -n '/^==== summary/,$p'; }
echo "results: $OUT/results.tsv"
# INCOMPLETE (exit 3): no failure, but GPU tests did not run for lack of a GPU (-g none, no nvidia-smi, or a test's "SKIP: no GPU"):
# not a gate result (ops audit 2026-11-14: a GPU-less run must not read as a green merge gate)
NOGPU=$(awk -F'\t' 'NR > 1 && $2 == "SKIP" && $11 ~ /(^|,)gpu2?(,|$)/ {print $1}' "$OUT/results.tsv" | while read -r n; do
  grep -qE '^(SKIP: no GPU|# no GPU)' "$OUT/logs/$n.log" 2> /dev/null && echo "$n"; done)
NI=$(echo -n "$NOGPU" | grep -c .)
{ S=$(awk -F'\t' 'NR > 1 && $2 == "SKIP" {print $1}' "$OUT/results.tsv")
  [ -n "$S" ] && { echo "  skipped:"; for n in $S; do echo "    $n: $(grep -m1 -E '^(SKIP|# no GPU)' "$OUT/logs/$n.log" 2> /dev/null | cut -c1-150)"; done; }
  P=$(for n in "${NAMES[@]}"; do grep -l '^PARTIAL' "$OUT/logs/$n.log" 2> /dev/null; done)   # (this run's tests: -o may hold older logs)
  [ -n "$P" ] && { echo "  partial (passed, a part not run here):"; for f in $P; do grep -m3 '^PARTIAL' "$f" | sed "s|^|    $(basename "$f" .log): |" | cut -c1-170; done; }
  [ -z "$FAILS" ] && [ "$NI" -gt 0 ] && echo "INCOMPLETE: $NI GPU tests skipped for lack of a GPU (exit 3: not a gate result)"
} | tee -a "$OUT/summary.txt"
[ -n "$FAILS" ] && exit 1
{ [ "$NINC" -gt 0 ] || [ "$NI" -gt 0 ]; } && [ $INCOK = 0 ] && exit 3
exit 0
