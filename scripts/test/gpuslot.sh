#!/usr/bin/env bash
# scripts/test/gpuslot.sh: the batched desk GPU slot (lead 2026-11-20). Agents queue the GPU tests their branch touches; the builds happen
# beforehand on the CPU; inksdk opens one short card slot (<= 15 min, daily or twice a day) and `drain` runs every queued request in it,
# back to back, so the card stops costing one window per agent.
#
#   gpuslot.sh add REF [REGEX]      queue REF (a commit of this clone) for the next slot: its touched fast-tier tests (run_suite -c against
#                                   its merge base with origin/master), or only the tests matching REGEX. Prints the ticket.
#   gpuslot.sh rm TICKET...         drop queued requests (a stale / superseded head), logged in results.txt
#   gpuslot.sh prep [-b N]          build every queued commit not built yet (ROOT/<sha>: release + verify, -j N, default 4); build [-b N]
#                                   SHA...: only those (one per parallel builder). Per-sha lock; .prebuilt dirs (hand builds) are skipped
#   gpuslot.sh drain [-g GPU] [-m MIN] [-x S] [-w MIN2]
#                                   the slot: first takes gpu<GPU>.excl SHARED, waiting up to MIN2 minutes (default 10) for a job that
#                                   holds it exclusively, and keeps it for the slot, so no exclusive job (an unroll, a trainer) starts on
#                                   the card meanwhile; then runs the built requests in queue order on GPU (default 1) until MIN minutes
#                                   (default 15) are used, each test at most S seconds (default 300; ~racecheck / ~memcheck never run here)
#   gpuslot.sh status               the queue and the last results
# Results: ROOT/results.txt gets one line per request (time, ticket, ref, rc, status counts, the summary path), and "SLOT BLOCKED by ..."
# when the card stayed held; the full runner output stays in ROOT/<sha>/slot-<ticket>/. ROOT: /vesuvius/ufsm/suite (desk_suite.sh's bare
# repo and sha dirs), env SUITE_ROOT. Requests stay queued while BUSY / not built / out of slot time; they leave the queue on a result
# (rc 0 / 1), on a selection error (rc 2), or after GPUSLOT_EXPIRE_H hours (default 72: an 11-21 request was retried for four days).
# Queue fields are separated by \x1f (11-25: a '|' separator split regexes like 'test_(a|b)'; a tab would collapse the empty REGEX
# field under read's whitespace IFS rules; old '|' lines are still read).
set -u
ROOT=${SUITE_ROOT:-/vesuvius/ufsm/suite}; Q=$ROOT/slot.queue; RES=$ROOT/results.txt; EXPH=${GPUSLOT_EXPIRE_H:-72}
LOCKD=${SUITE_LOCK_DIR:-/tmp/ufsm-suite-locks}
mkdir -p "$ROOT" || exit 2
[ -d "$ROOT/repo.git" ] || git init -q --bare "$ROOT/repo.git" || exit 2
cmd=${1:-status}; shift
qlock() { exec 8> "$ROOT/slot.lock"; flock 8; }
built() { [ -f "$ROOT/${1:0:12}/.built" ]; }
# one queue line -> T SHA BASE REF RX WHO (\x1f format, or the old T|SHA|BASE|REF|RX|WHO where RX may hold '|')
qparse() {
  local l=$1
  if [[ $l == *$'\x1f'* ]]; then IFS=$'\x1f' read -r T SHA BASE REF RX WHO <<< "$l"
  else IFS='|' read -r T SHA BASE REF _ <<< "$l"; WHO=${l##*|}; RX=${l#"$T|$SHA|$BASE|$REF|"}; RX=${RX%"|$WHO"}; fi
}
qline() { printf '%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s\n' "$T" "$SHA" "$BASE" "$REF" "$RX" "$WHO"; }
# age in hours of ticket T (mmddHHMMSS-pid, this year or the last)
tage() { local s=${1%%-*} y e; y=$(date +%Y); e=$(date -d "$y-${s:0:2}-${s:2:2} ${s:4:2}:${s:6:2}:${s:8:2}" +%s 2> /dev/null) || { echo 0; return; }
  [ "$e" -gt "$(date +%s)" ] && e=$(date -d "$((y - 1))-${s:0:2}-${s:2:2} ${s:4:2}:${s:6:2}:${s:8:2}" +%s); echo $(( ($(date +%s) - e) / 3600 )); }

case $cmd in
add)
  REF=${1:?REF}; RX=${2:-}
  [ "$REF" = HEAD ] && REF=$(git rev-parse --abbrev-ref HEAD)
  SHA=$(git rev-parse --verify "$REF^{commit}") || exit 2
  BASE=$(git merge-base "$SHA" origin/master 2> /dev/null || git merge-base "$SHA" master) || exit 2
  git push -q "$ROOT/repo.git" "$SHA:refs/suite/${SHA:0:12}" "$BASE:refs/suite/base-${BASE:0:12}" || exit 2
  qlock; T=$(date +%m%d%H%M%S)-$$; WHO=${USER:-?}
  qline >> "$Q"
  echo "gpuslot: queued $T: $REF = ${SHA:0:12} ($( [ -n "$RX" ] && echo "tests matching $RX" || echo "touched tests vs ${BASE:0:12}"))"
  ;;
prep|build)
  # prep [-b N] builds every queued request not built yet, one after the other; build [-b N] SHA... builds those (parallel builders run one
  # `build` each). Safe beside other builders (lead 11-27: three sha dirs were wiped mid-build that day, the last one mccdecl's prebuild):
  #  - a per-sha flock (ROOT/.locks/<sha12>.lock, non-blocking): a sha another builder holds is skipped, never touched;
  #  - a dir with .prebuilt (an agent building it by hand: touch ROOT/<sha12>/.prebuilt first) is skipped, never removed;
  #  - a dir without a lock holder whose build.log changed in the last 15 min (an old prep / a hand build without the lock) is skipped;
  #  - only then is a stale partial dir removed and rebuilt in place (in place, not tmp + rename: the verify binaries find their .ptxz
  #    sidecars by absolute path and run only where they were built).
  # A failed build leaves build.failed: not rebuilt by prep (rm it, or queue a new head), and drain keeps the ticket queued with a note.
  BJ=4; [ "${1:-}" = -b ] && { BJ=$2; shift 2; }
  BCMD=${GPUSLOT_BUILD_CMD:-}   # (tests: a stand-in for the cmake steps, run in the sha dir)
  mkdir -p "$ROOT/.locks"
  build1() {   # SHA REF TICKET
    local SHA=$1 REF=$2 T=$3 S=${1:0:12} W=$ROOT/${1:0:12}
    built "$SHA" && return 0
    [ -f "$W/.prebuilt" ] && { echo "gpuslot: $S ($REF) is prebuilt by hand (.prebuilt): skip"; return 0; }
    [ -f "$W/build.failed" ] && return 0   # (a failed build is not retried every prep)
    exec 6> "$ROOT/.locks/$S.lock"
    flock -n 6 || { echo "gpuslot: $S ($REF) is being built by another builder: skip"; exec 6>&-; return 0; }
    if [ -f "$W/build.log" ] && [ -n "$(find "$W/build.log" -mmin -15 2> /dev/null)" ] && ! built "$SHA"; then
      echo "gpuslot: $S ($REF): build.log changed in the last 15 min without a lock holder: skip"; exec 6>&-; return 0; fi
    echo "gpuslot: building $S ($REF)"
    rm -rf -- "${ROOT:?}/$S"
    mkdir -p "$W" && git -C "$ROOT/repo.git" archive "$SHA" | tar -x -C "$W" || { exec 6>&-; return 1; }
    if [ -n "$BCMD" ]; then ( cd "$W" && bash -c "$BCMD" > build.log 2>&1 )
    else ( cd "$W" && { cmake --preset release && cmake --preset verify; } > build.log 2>&1 &&
      nice -n 19 cmake --build build -j "$BJ" --target ufsm test_sheet make_pipeline_fixture test_http_reader test_sampler_safety test_formats >> build.log 2>&1 &&
      nice -n 19 cmake --build build-verify -j "$BJ" --target suite-bins >> build.log 2>&1 ); fi && touch "$W/.built" ||
      { touch "$W/build.failed"; printf '%s %s %-28s BUILD FAILED %s\n' "$(date '+%m-%d %H:%M')" "$T" "$REF" "$W/build.log" | tee -a "$RES"; }
    exec 6>&-
  }
  [ -s "$Q" ] || { echo "gpuslot: queue empty"; exit 0; }
  declare -A seen want; for s in "$@"; do want[${s:0:12}]=1; done
  [ "$cmd" = build ] && [ $# -eq 0 ] && { echo "usage: gpuslot.sh build [-b N] SHA..."; exit 2; }
  while IFS= read -r l; do [ -z "$l" ] && continue; qparse "$l"
    S=${SHA:0:12}; [ -n "${seen[$S]+x}" ] && continue; seen[$S]=1
    [ "$cmd" = build ] && [ -z "${want[$S]+x}" ] && continue
    build1 "$SHA" "$REF" "$T"
  done < "$Q"
  ;;
drain)
  G=1; MIN=15; X=300; WMIN=10
  while getopts "g:m:x:w:" o; do case $o in g) G=$OPTARG;; m) MIN=$OPTARG;; x) X=$OPTARG;; w) WMIN=$OPTARG;; *) exit 2;; esac; done
  [ -s "$Q" ] || { echo "gpuslot: queue empty"; exit 0; }
  qlock
  # reserve the card: a shared hold on gpu<G>.excl waits for an exclusive holder and keeps new exclusive jobs off it during the slot
  # (11-23 / 11-24: the slots found card 1 held exclusively by an unroll, so every request came back BUSY)
  mkdir -p "$LOCKD"; exec 7> "$LOCKD/gpu$G.excl"
  if ! flock -s -n 7; then
    h=$(lslocks -n -o PID,MODE,PATH 2> /dev/null | awk -v f="$LOCKD/gpu$G.excl" '$3 == f && $2 == "WRITE" {print $1; exit}')
    hc=$( [ -n "$h" ] && tr '\0' ' ' < /proc/$h/cmdline 2> /dev/null | cut -c1-100)
    # a trainer is exempt from the slot windows (lead 11-25): no wait, the requests wait for the next window. Exclusive non-training jobs
    # (unrolls, benches, profiles) must be off the card in 13:00-13:15 / 21:00-21:15, so for them the drain waits <= -w minutes.
    tr_=0; if [ -n "$h" ]; then
      for p in $h $(pgrep -P "$h" 2> /dev/null); do grep -qE '(^| )train( |$)|train\.sh' <<< "$(tr '\0' ' ' < /proc/$p/cmdline 2> /dev/null)" && tr_=1; done; fi
    if [ $tr_ = 1 ]; then
      printf '%s SLOT BLOCKED by trainer: card %s, pid %s %s; %s requests wait for the next window\n' "$(date '+%m-%d %H:%M')" "$G" "$h" "$hc" \
        "$(grep -c . "$Q")" | tee -a "$RES"
      exit 3; fi
    echo "gpuslot: card $G held by pid ${h:-?} $hc: waiting <= $WMIN min (exclusive non-training jobs stay off the card in the slot windows)"
    if ! flock -s -w $((WMIN * 60)) 7; then
      printf '%s SLOT BLOCKED: card %s held exclusively by pid %s %s for %s min; %s requests stay queued\n' "$(date '+%m-%d %H:%M')" "$G" "${h:-?}" \
        "$( [ -n "$h" ] && tr '\0' ' ' < /proc/$h/cmdline 2> /dev/null | cut -c1-100)" "$WMIN" "$(grep -c . "$Q")" | tee -a "$RES"
      exit 3; fi
  fi
  END=$(( $(date +%s) + MIN * 60 )); : > "$Q.left"
  while IFS= read -r l; do
    [ -z "$l" ] && continue; qparse "$l"
    S=${SHA:0:12}; W=$ROOT/$S; left=$(( END - $(date +%s) )); age=$(tage "$T")
    if [ "$age" -ge "$EXPH" ]; then printf '%s %s %-28s EXPIRED after %s h in the queue\n' "$(date '+%m-%d %H:%M')" "$T" "$REF" "$age" | tee -a "$RES"; continue; fi
    # a failed build keeps its ticket (lead 11-27: a clobbered build is not the branch's failure); one note, then it waits for a rebuild
    # (rm ROOT/<sha12>/build.failed), a gpuslot rm, or the expiry
    if [ -f "$W/build.failed" ]; then
      [ -f "$W/build.failed.noted" ] || { printf '%s %s %-28s build failed, kept queued (rm %s/build.failed to rebuild, or gpuslot rm %s) %s\n' \
        "$(date '+%m-%d %H:%M')" "$T" "$REF" "$W" "$T" "$W/build.log" | tee -a "$RES"; touch "$W/build.failed.noted"; }
      qline >> "$Q.left"; continue; fi
    if ! built "$SHA" || [ $left -lt 60 ]; then qline >> "$Q.left"; continue; fi
    O=$W/slot-$T; rm -rf -- "$O"
    # the request's tests: REGEX, or the touched ones (-c needs git: the sha dir is an archive, so its selection runs on a scratch clone)
    sel=(); if [ -n "$RX" ]; then sel=("$RX"); else
      git -C "$W" rev-parse -q --verify HEAD > /dev/null 2>&1 || { git -C "$W" init -q && git -C "$W" fetch -q "$ROOT/repo.git" "refs/suite/$S" "refs/suite/base-${BASE:0:12}" && git -C "$W" reset -q "$SHA"; }
      sel=(-c "$BASE"); fi
    echo "gpuslot: $T $REF ($S): ${left} s left in the slot"
    # (GPU tests only: the CPU half is the agent's own gate; never sanitizers on a shared card)
    # (-J: the selected tests' kernels JIT-compiled first, outside every test's timeout: a pin bump changes the PTX, and a cold mcudahw cache
    # pushed test_pipeline_cli's 2-step train past its 60 s in the 11-28 19:10 slot; on an idle card 0 the cold test passes in 71 s, warm 15 s)
    ( cd "$W" && timeout -k 30 "$left" tests/run_suite.sh -B build-verify -t fast -g "$G" -x "$X" -W 60 -J 6 -o "$O" -X '~(racecheck|memcheck)' \
        -K 'gpu|gpu2' "${sel[@]}" ) > "$O.log" 2>&1
    rc=$?
    sum=$(awk -F'\t' 'NR > 1 {c[$2]++} END {for (s in c) printf "%s %d ", s, c[s]}' "$O/results.tsv" 2> /dev/null)
    [ -z "$sum" ] && sum="no results: $(grep -m1 -E 'run_suite:|invalid|error' "$O.log" | cut -c1-100)"
    printf '%s %s %-28s rc %s  %s %s\n' "$(date '+%m-%d %H:%M')" "$T" "$REF" "$rc" "$sum" "$O/summary.txt" | tee -a "$RES"
    # (BUSY / NOGPU / slot timeout: stays queued; a pass, a failure or a bad selection leave. rc 3 with nothing BUSY / NOGPU / TIMEOUT is
    #  only NEED2 (2-GPU tests a one-card slot cannot run): done too, else it reran every round, laminae / 5f2371c8 x3 on 11-26)
    case $rc in 0|1|2) ;; 3) [[ "$sum" =~ BUSY|NOGPU|TIMEOUT|no\ results ]] && qline >> "$Q.left";; *) qline >> "$Q.left";; esac
    # unrun 2-GPU tests are a gap, not a pass (lead 11-27): ROOT/need2.txt keeps "OPEN date ticket ref sha tests"; scripts/test/need2.sh runs
    # them on a later master when both cards are free and marks the lines CLOSED
    if [ "$rc" = 3 ] && ! [[ "$sum" =~ BUSY|NOGPU|TIMEOUT|no\ results ]]; then
      n2=$(awk -F'\t' '$2 == "NEED2" {printf "%s%s", s, $1; s = ","}' "$O/results.tsv" 2> /dev/null)
      [ -n "$n2" ] && printf 'OPEN %s %s %s %s %s\n' "$(date '+%m-%d %H:%M')" "$T" "$REF" "$SHA" "$n2" >> "$ROOT/need2.txt"
    fi
  done < "$Q"
  mv -f "$Q.left" "$Q"
  ;;
status)
  echo "queue ($Q):"; [ -s "$Q" ] && while IFS= read -r l; do [ -z "$l" ] && continue; qparse "$l"
    printf '  %s %-28s %s %-9s %4s h  %s\n' "$T" "$REF" "${SHA:0:12}" "$(built "$SHA" && echo built || { [ -f "$ROOT/${SHA:0:12}/build.failed" ] && echo FAILED || echo "not built"; })" "$(tage "$T")" "${RX:-touched}"; done < "$Q"
  echo "last results ($RES):"; tail -n 8 "$RES" 2> /dev/null; true
  ;;
rm)   # gpuslot.sh rm TICKET... : drop queued requests (stale / superseded heads; lead 11-27), under the queue lock, logged in results.txt
  [ $# -ge 1 ] || { echo "usage: gpuslot.sh rm TICKET..."; exit 2; }
  qlock; [ -s "$Q" ] || { echo "gpuslot: queue empty"; exit 0; }
  : > "$Q.rm"; nrm=0
  while IFS= read -r l; do [ -z "$l" ] && continue; qparse "$l"; keep=1
    for t in "$@"; do [ "$T" = "$t" ] && keep=0; done
    if [ $keep = 1 ]; then printf '%s\n' "$l" >> "$Q.rm"; else nrm=$((nrm + 1))
      printf '%s %s %-28s removed by %s\n' "$(date '+%m-%d %H:%M')" "$T" "$REF" "${USER:-?}" | tee -a "$RES"; fi
  done < "$Q"
  mv -f "$Q.rm" "$Q"; [ $nrm = $# ] || { echo "gpuslot: removed $nrm of $# (unknown tickets ignored)"; exit 1; }
  ;;
*) sed -n '2,22p' "$0"; exit 2;;
esac
