#!/bin/bash
# table.sh [score3.tsv]: the base / A2 / B2 / mini table from atlas-rvscore rows (side balanced, F2 best [thr] and @0.5; ATLAS slabs: both, recall2)
S=${1:-/vesuvius/ufsm/atlas/ab/score3.tsv}
awk -F'\t' '
  { split($2, t, ":"); a = t[1]; b = t[2]; arms[a] = 1; if (!(b in seen)) { seen[b] = 1; order[++nb] = b } }
  $3 == "side"   { side[a, b] = $10 }
  $3 == "f1"     { fb[a, b] = sprintf("%.3f [%.1f]", $12, $6) }
  $3 == "f1@0.5" { fh[a, b] = sprintf("%.3f", $12) }
  $3 == "patches" { if ($7 == "outer_recto") { both[a, b] = $12; rec[a, b] = $16 } else rec[a, b] = $8 }
  END {
    n = split("base A2 B2 mini", A, " ")
    printf "| box | metric |"; for (i = 1; i <= n; i++) printf " %s |", A[i]; printf " B2-A2 |\n|---|---|"; for (i = 1; i <= n + 1; i++) printf "---|"; printf "\n"
    for (j = 1; j <= nb; j++) { b = order[j]
      if (b ~ /^A0/) { m[1] = "both"; m[2] = "recall2" } else { m[1] = "side bal"; m[2] = "F2 best [thr]"; m[3] = "F2 @0.5" }
      for (k = 1; k <= (b ~ /^A0/ ? 2 : 3); k++) {
        printf "| %s | %s |", b, m[k]
        for (i = 1; i <= n; i++) { a = A[i]; v = m[k] == "both" ? both[a, b] : m[k] == "recall2" ? rec[a, b] : m[k] == "side bal" ? side[a, b] : m[k] == "F2 @0.5" ? fh[a, b] : fb[a, b]
          printf " %s |", v == "" ? "-" : v; val[i] = v + 0 }
        printf " %+.3f |\n", val[3] - val[2]
      }
      delete m
    }
  }' $S
