#!/bin/bash
# test_hostfs_make.sh (2026-11-29): the CMake-free build (scripts/toolchain/hostfs-make.sh) must run the same compiles as `cmake --preset
# hostfs`: configure the preset (Unix Makefiles) into a temporary build dir (compile_commands.json, link.txt for ufsm), then compare, per
# object of the ufsm target, the source list, their order (the link order) and each command with -MD / -MT / -MF / -o / -c removed,
# against hostfs-make.sh --print run with the same ROOT / OUT. Any difference fails (the two would diverge silently otherwise), and so
# does a gen/opt_names.c that differs from cmake/optnames.cmake's. Needs a hostfs rootfs (UFSM_HOSTFS, else /vesuvius/ufsm/hostfs/rootfs: the desk copy the image build refreshes)
# and cmake + make + jq: without them SKIP (exit 77).
set -uo pipefail
S=$(cd "$(dirname "$0")/.." && pwd); R=${UFSM_HOSTFS:-/vesuvius/ufsm/hostfs/rootfs}
[ -x "$R/usr/mcc" ] || { echo "test_hostfs_make: SKIP: no hostfs rootfs at $R (UFSM_HOSTFS)"; exit 77; }
command -v cmake > /dev/null && command -v make > /dev/null && command -v jq > /dev/null || { echo "test_hostfs_make: SKIP: no cmake / make / jq"; exit 77; }
T=$(mktemp -d "${TMPDIR:-/tmp}/hostfs_make.XXXXXX"); trap 'case "$T" in /*/hostfs_make.*) rm -rf -- "$T";; esac' EXIT
B=$T/build
UFSM_HOSTFS=$R cmake -S "$S" -B "$B" -G "Unix Makefiles" -DCMAKE_TOOLCHAIN_FILE="$S/cmake/hostfs.cmake" -DCMAKE_BUILD_TYPE=Release -DUFSM_MARCH=x86-64-v3 \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON > "$T/cfg.log" 2>&1 || { echo "test_hostfs_make: FAIL (cmake configure, $T/cfg.log)"; tail -5 "$T/cfg.log"; exit 1; }
# the CMake side (the preset's generator, Unix Makefiles): the ufsm link line (CMakeFiles/ufsm.dir/link.txt) gives the objects in link
# order, compile_commands.json each object's command, normalised
link=$(cat "$B/CMakeFiles/ufsm.dir/link.txt")
echo "$link" | tr ' ' '\n' | grep '\.o$' > "$T/objs.txt"
norm() { sed -E 's/ -MD -MT [^ ]+ -MF [^ ]+//; s/ -o [^ ]+//; s/ -c [^ ]+$//; s/ +/ /g; s/ $//'; }
jq -r '.[] | [.output, .file, .command] | @tsv' "$B/compile_commands.json" > "$T/cc.tsv"
while read -r o; do
  c=$(awk -F '\t' -v o="$o" '$1 == o { print $2 "\t" $3; exit }' "$T/cc.tsv")
  [ -n "$c" ] || { echo "test_hostfs_make: FAIL (no compile for $o)"; exit 1; }
  printf '%s\t%s\n' "${c%%$'\t'*}" "$(printf '%s\n' "${c#*$'\t'}" | norm)"
done < "$T/objs.txt" > "$T/cmake.tsv"
# the script side
SRC=$S ROOT=$R OUT=$B sh "$S/scripts/toolchain/hostfs-make.sh" --print | awk -F '\t' '{ gsub(/ +/, " ", $2); sub(/ $/, "", $2); print $1 "\t" $2 }' > "$T/make.tsv"
n1=$(wc -l < "$T/cmake.tsv"); n2=$(wc -l < "$T/make.tsv")
if ! cmp -s "$T/cmake.tsv" "$T/make.tsv"; then
  echo "test_hostfs_make: FAIL: hostfs-make.sh --print differs from the CMake hostfs preset ($n2 vs $n1 objects); first differences:"
  diff "$T/cmake.tsv" "$T/make.tsv" | head -n 12 | cut -c1-400; exit 1
fi
# the link line (objects aside) and gen/opt_names.c
lk=$(echo "$link" | tr ' ' '\n' | grep -v '\.o$' | grep -v '^:$\|^&&$\|^$' | tr '\n' ' ' | sed 's/ *$//')
cmake -DSRC="$S/src" -DOUT="$T/opt_cmake.c" -P "$S/cmake/optnames.cmake" > /dev/null 2>&1 || { echo "test_hostfs_make: FAIL (cmake/optnames.cmake)"; exit 1; }
rm -f "$B/gen/opt_names.c"
SRC=$S ROOT=$R OUT=$B JOBS=1 MAKE=true sh "$S/scripts/toolchain/hostfs-make.sh" > /dev/null 2>&1
lm=$(grep -A1 '^ufsm:' "$B/hostfs.mk" | tail -n 1 | tr ' \t' '\n\n' | grep -v '\.o$' | grep -v '^$' | tr '\n' ' ' | sed 's/ *$//')
[ "$lk" = "$lm" ] || { echo "test_hostfs_make: FAIL: link flags differ:"; echo " cmake: $lk"; echo " make:  $lm"; exit 1; }
cmp -s "$T/opt_cmake.c" "$B/gen/opt_names.c" || { echo "test_hostfs_make: FAIL: gen/opt_names.c differs from cmake/optnames.cmake's"; diff "$T/opt_cmake.c" "$B/gen/opt_names.c" | head -5; exit 1; }
echo "test_hostfs_make: ok ($n1 objects: sources, order, commands, link flags and gen/opt_names.c as the CMake hostfs preset)"
