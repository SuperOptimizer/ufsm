#!/bin/bash
# init / P1 / P1c (rv3) best-F2 table on the GT faces from score-init.tsv, score-p1.tsv, score-rv3.tsv (atlas-rvscore rows "f1"):
# per box: +1 recto, -1 verso, -1 recto, flip = -1 verso - -1 recto, the shifted-recto baseline (best of shift 2 / 3 / 4); the mean over the
# 5 non-0139 boxes (the gate) and over the two 0139 boxes (in-distribution: the ATLAS patches come from 0139) separately.
D=/vesuvius/ufsm/atlas/rv2
cat $D/score-init.tsv $D/score-p1.tsv $D/score-rv3.tsv 2>/dev/null | awk -F'\t' '$3 == "f1" { k = $2; if (!(k in b) || $12 + 0 > b[k]) b[k] = $12 + 0 }
  END {
    split("HOLD C2 C10 C20 C23 139-5 139-2", B, " "); split("init P1 P1c", N, " ")
    printf "%-6s %-5s %7s %7s %7s %7s %7s\n", "box", "net", "+1rec", "-1ver", "-1rec", "flip", "shift"
    for (n = 1; n <= 3; n++) for (i = 1; i <= 7; i++) {
      bx = B[i]; nm = N[n]; r = b[nm "+:" bx ":recto"]; v = b[nm "-:" bx ":verso"]; q = b[nm "-:" bx ":recto"]
      s = b[nm "+:" bx ":verso-shift2"]; if (b[nm "+:" bx ":verso-shift3"] > s) s = b[nm "+:" bx ":verso-shift3"]; if (b[nm "+:" bx ":verso-shift4"] > s) s = b[nm "+:" bx ":verso-shift4"]
      if (r == "" && v == "") continue
      printf "%-6s %-5s %7.3f %7.3f %7.3f %+7.3f %7.3f\n", bx, nm, r, v, q, v - q, s
      g = i <= 5 ? "non0139" : "0139"; R[nm, g] += r; V[nm, g] += v; Q[nm, g] += q; S[nm, g] += s; C[nm, g]++
    }
    for (n = 1; n <= 3; n++) for (gi = 1; gi <= 2; gi++) { g = gi == 1 ? "non0139" : "0139"; nm = N[n]; c = C[nm, g]; if (!c) continue
      printf "MEAN %-7s %-5s +1rec %.3f  -1ver %.3f  -1rec %.3f  flip %+.3f  shift %.3f  (%d boxes)\n", g, nm, R[nm, g] / c, V[nm, g] / c, Q[nm, g] / c, (V[nm, g] - Q[nm, g]) / c, S[nm, g] / c, c }
  }'
