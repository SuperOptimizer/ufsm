#!/bin/sh
# scripts/toolchain/hostfs-make.sh [--print] (2026-11-29): build the static ufsm WITHOUT CMake, inside the microc hostfs image (its mcc, make,
# sh, awk, sed; no C++, no git), the same commands as `cmake --preset hostfs` (cmake/hostfs.cmake + CMakeLists.txt with UFSM_HOSTFS_BUILD,
# release, UFSM_MARCH x86-64-v3): every src/*.c, third_party/surfcomp/surfcomp.c, src/nn_*.cu and src/lp_*.cu, globbed as CMake globs
# them, gen/opt_names.c as cmake/optnames.cmake writes it, the objects linked in CMake's order. Writes OUT/hostfs.mk and runs make on it
# with -j = the cgroup's CPUs (cpu.max quota / period; v1 cfs_quota_us / period_us; else the online CPUs), never nproc (pods show the host).
# The flag classes mirror CMakeLists.txt: keep them in step; tests/test_hostfs_make.sh compares --print with the CMake preset's
# compile_commands.json and fails on any difference (a source, a flag, the order).
#   --print     print "SOURCE<TAB>COMMAND" per object (no -o / -c: what the drift test compares) and the link order, then stop
# Env: ROOT (the rootfs whose /usr/mcc, /usr/linux-x64, /usr/cuda are used: / inside the image; a rootfs path elsewhere), SRC (the ufsm
#   tree, default: this script's ../..), OUT (the build directory and the compiles' working directory, default SRC/build-hostfs; its
#   objects go to OUT/hm/), UFSM_MARCH (x86-64-v3), UFSM_ARCH (120), JOBS (override the cgroup count), MAKE (make).
# Output: OUT/ufsm. Exit status: make's.
set -u
PRINT=0; [ "${1:-}" = --print ] && PRINT=1
here=$(cd "$(dirname "$0")" && pwd)
SRC=${SRC:-$(cd "$here/../.." && pwd)}; ROOT=${ROOT:-/}; ROOT=${ROOT%/}; OUT=${OUT:-$SRC/build-hostfs}
MARCH=${UFSM_MARCH:-x86-64-v3}; ARCH=${UFSM_ARCH:-120}; MCC=$ROOT/usr/mcc
[ -x "$MCC" ] || { echo "hostfs-make: no mcc at $MCC (ROOT=$ROOT)" >&2; exit 2; }
[ -f "$SRC/src/main.c" ] || { echo "hostfs-make: no ufsm tree at $SRC" >&2; exit 2; }
# UFSM_MCC_REV as CMakeLists.txt: the first line of ROOT/usr/VERSION, else the mcc binary's modification time (%Y%m%d%H%M%S, local time)
if [ -f "$ROOT/usr/VERSION" ]; then REV=$(head -n 1 "$ROOT/usr/VERSION" | tr -d ' \t\r'); else REV=$(date -r "$MCC" +%Y%m%d%H%M%S); fi
# the flag classes (CMakeLists.txt: UFSM_CFLAGS / UFSM_MCC_FP_CFLAGS under UFSM_HOSTFS_BUILD, UFSM_IEEE_CFLAGS for UFSM_EXACT_HOST,
# UFSM_CU_FLAGS + UFSM_CU_FAST for the .cu units, -fmad=false for UFSM_EXACT_CU, CUDA_API_PER_THREAD_DEFAULT_STREAM for nn_flat)
INC="-I$SRC/src -I$SRC/third_party -I$SRC/third_party/surfcomp"
HOST="$MCC -DUFSM_MCC_REV=$REV -D_GNU_SOURCE $INC -I$ROOT/usr/linux-x64/ext/include -isystem $ROOT/usr/cuda/include -std=c23 -O3 -march=$MARCH -fno-math-errno -g -pthread -ffast-math -fno-finite-math-only"
MAIN="$MCC -DUFSM_MCC_REV=$REV -D_GNU_SOURCE $INC -isystem $ROOT/usr/linux-x64/ext/include -std=c23 -O3 -march=$MARCH -fno-math-errno -g -pthread -ffast-math -fno-finite-math-only"
CUB="-I$SRC/src -x c -O3 -D_GNU_SOURCE -DUFSM_CUDA_VERSION=mcc -isystem $ROOT/usr/cuda/include -include $ROOT/usr/cuda/include/mcuda_device.h -include $SRC/src/ufsm_dev.cuh --cuda-arch=${ARCH}0a"
EXACT_HOST=" zarr3 "; EXACT_CU=" nn_gpudec nn_rectosp "; NOWARN=" surfcomp "
cmd() {   # cmd SOURCE: the compile command (no -o / -c)
  f=$1; b=$(basename "$f"); n=${b%.*}
  case "$b" in
    main.c|sysinfo_cli.c|opt_names.c) echo "$MAIN";;
    *.cu) d=; [ "$n" = nn_flat ] && d="-DCUDA_API_PER_THREAD_DEFAULT_STREAM=1 "
          case "$EXACT_CU" in *" $n "*) echo "$MCC ${d}-DUFSM_ARCH=$ARCH $CUB -fmad=false";; *) echo "$MCC ${d}-DUFSM_ARCH=$ARCH $CUB --cuda-fast-math";; esac;;
    *.c) x=; case "$EXACT_HOST" in *" $n "*) x=" -fno-fast-math -ffp-contract=off";; esac; case "$NOWARN" in *" $n "*) x="$x -w";; esac; echo "$HOST$x";;
  esac
}
# the sources in CMake's link order (the hostfs preset's Unix Makefiles generator: the ufsm target's own sources first): main.c,
# sysinfo_cli.c, gen/opt_names.c, then src/*.c (sorted, without those two), surfcomp, nn_*.cu, lp_*.cu
list() {
  echo src/main.c; echo src/sysinfo_cli.c; echo GEN/opt_names.c
  (cd "$SRC" && for f in src/*.c; do case "$f" in src/main.c|src/sysinfo_cli.c) ;; *) echo "$f";; esac; done | LC_ALL=C sort
   echo third_party/surfcomp/surfcomp.c
   ls src/nn_*.cu | LC_ALL=C sort; ls src/lp_*.cu | LC_ALL=C sort)
}
path() { case "$1" in GEN/*) echo "$OUT/gen/${1#GEN/}";; *) echo "$SRC/$1";; esac; }
if [ $PRINT = 1 ]; then
  list | while read -r f; do printf '%s\t%s\n' "$(path "$f")" "$(cmd "$f")"; done
  exit 0
fi
# gen/opt_names.c (cmake/optnames.cmake): every "--name" literal and opt_p("--prefix") in src/*.{c,h,cu,cuh}, sorted, unique
mkdir -p "$OUT/gen" "$OUT/hm"
(cd "$SRC/src" && ls *.c *.h *.cu *.cuh | LC_ALL=C sort | sed "s|^|$SRC/src/|") | while read -r f; do cat "$f"; echo; done | awk '
  { s = $0; while (match(s, /"--[A-Za-z0-9][A-Za-z0-9_%.-]*/)) { n = substr(s, RSTART + 1, RLENGTH - 1); if (!(n in N)) { N[n] = 1; nn++ }; s = substr(s, RSTART + RLENGTH) }
    s = $0; while (match(s, /opt_p\("--[^"]*"\)/)) { p = substr(s, RSTART + 7, RLENGTH - 9); if (!(p in P)) { P[p] = 1; np++ }; s = substr(s, RSTART + RLENGTH) } }
  END { for (n in N) print "N\t" n; for (p in P) print "P\t" p; print "C\t" nn + 0 "\t" np + 0 }' | LC_ALL=C sort -t "	" -k1,1 -k2,2 > "$OUT/hm/optnames.tsv"
{ printf '/* generated by cmake/optnames.cmake: do not edit */\n#include <stddef.h>\nconst char *const ufsm_opt_names[] = {\n'
  awk -F '\t' '$1 == "N" { printf "    \"%s\",\n", $2 }' "$OUT/hm/optnames.tsv"
  printf '    nullptr};\nconst int ufsm_opt_nnames = %s;\nconst char *const ufsm_opt_prefixes[] = {\n' "$(awk -F '\t' '$1 == "C" { print $2 }' "$OUT/hm/optnames.tsv")"
  awk -F '\t' '$1 == "P" { printf "    \"%s\",\n", $2 }' "$OUT/hm/optnames.tsv"
  printf '    nullptr};\nconst int ufsm_opt_nprefixes = %s;\n' "$(awk -F '\t' '$1 == "C" { print $3 }' "$OUT/hm/optnames.tsv")"; } > "$OUT/hm/opt_names.c.new"
if [ -f "$OUT/gen/opt_names.c" ] && cmp -s "$OUT/hm/opt_names.c.new" "$OUT/gen/opt_names.c"; then rm -f "$OUT/hm/opt_names.c.new"; else mv "$OUT/hm/opt_names.c.new" "$OUT/gen/opt_names.c"; fi
# the Makefile: one rule per object (OUT/hm/<source path>.o, the compile run in OUT), the link as CMake's (mcc -static, the ext
# libraries by path, the mux CUDA run time)
L="$ROOT/usr/linux-x64/ext/lib"
{ echo "# generated by scripts/toolchain/hostfs-make.sh: do not edit"
  printf 'all: ufsm\n'
  objs=
  for f in $(list); do
    o=hm/${f#GEN/}.o; s=$(path "$f"); objs="$objs $o"
    printf '%s: %s\n\t@mkdir -p %s\n\t%s -o %s -c %s\n' "$o" "$s" "$(dirname "$o")" "$(cmd "$f")" "$o" "$s"
  done
  printf 'ufsm:%s\n\t%s -static%s -o ufsm -L%s -Wl,-rpath,%s %s/libcurl.a %s/libzstd.a %s/libblosc.a %s/libz.a %s/libcrypto.a -ljpeg -lm -lpthread -lcudart -lcublasLt -lstdc++ -ldl\n' \
    "$objs" "$MCC" "$objs" "$ROOT/usr/cuda/lib64" "$ROOT/usr/cuda/lib64" "$L" "$L" "$L" "$L" "$L"
} > "$OUT/hostfs.mk"
# -j: the cgroup's CPUs
J=${JOBS:-}
if [ -z "$J" ] && [ -r /sys/fs/cgroup/cpu.max ]; then read -r q p < /sys/fs/cgroup/cpu.max; [ "$q" != max ] && J=$(( (q + p - 1) / p )); fi
if [ -z "$J" ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us); [ "$q" -gt 0 ] && J=$(( (q + p - 1) / p )); fi
[ -z "$J" ] && J=$(getconf _NPROCESSORS_ONLN 2> /dev/null || echo 4)
[ "$J" -ge 1 ] 2> /dev/null || J=1
echo "hostfs-make: $(list | wc -l | tr -d ' ') objects, make -j $J in $OUT (ROOT=${ROOT:-/}, mcc rev $REV)"
cd "$OUT" && exec ${MAKE:-make} -f hostfs.mk -j "$J"
