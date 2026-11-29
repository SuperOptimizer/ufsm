#!/usr/bin/env bash
# test_unroll_bincopy.sh (2026-11-28): unroll.sh runs from its own copy in $O/bin, where $H is that directory, so every $H/<file> it
# calls must be in the copy list. auto_axis.sh was not: every scroll whose axis is "auto" (corpus list.tsv) failed prep with exit 127
# (PHerc1299 u2). Static check, CPU, < 1 s.
set -u
cd "$(dirname "$0")/.." || exit 1
F=scripts/unroll/unroll.sh; fails=0
cpl=$(grep -E 'mkdir -p \$O/bin && cp ' $F)
[ -n "$cpl" ] || { echo "FAIL: no copy line"; exit 1; }
for f in $(grep -oE '\$H/[A-Za-z0-9_]+\.(sh|tsv)' $F | sort -u); do
  b=${f#\$H/}
  if [[ "$cpl" == *"/$b "* ]]; then echo "ok: $b copied"; else echo "FAIL: $b used as \$H/$b but not copied to \$O/bin"; fails=$((fails + 1)); fi
  [ -e scripts/unroll/$b ] || [ -n "$(find scripts -name $b -print -quit)" ] || { echo "FAIL: $b not in the repo"; fails=$((fails + 1)); }
done
[ $fails = 0 ] && echo "test_unroll_bincopy: ok" || echo "test_unroll_bincopy: $fails failure(s)"
exit $((fails != 0))
