"""train --ink-loss brier-nnpu against ScribblePU's own formula (villa_pr/brier_nnpu.py VillaBrierNNPULoss.forward, batch_neg_risk=True,
github.com/DomRusso2/scribble-pu, MIT), transcribed to numpy float64. The C test (test_ink_pu --dump) writes 4 cases of fixed tensors
with the GPU's loss and gradient; here the loss is recomputed from their formula and the gradient by central differences of it.
Target layout as theirs: channel 0 the positive mask (our label >= 127), 1 the certain-blank mask (our --ink-air lattice: label 255,
known), 2 the ignore mask (our unknown voxels). usage: test_ink_pu_ref.py BUILD_DIR (default build-verify)"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
B = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "build-verify")
CFG = dict(alpha=7.0, rho=0.96, y_lo=0.25, y_hi=0.82, w_blank=1.0 / 6.0, min_pos_px=30, min_unlabeled_px=50, pi_u_cap=0.55, pi_tot_cap=0.65)


def villa_loss(logits, tgt, alpha, rho, y_lo, y_hi, w_blank, min_pos_px, min_unlabeled_px, pi_u_cap, pi_tot_cap):
    """VillaBrierNNPULoss.forward (batch_neg_risk=True) line by line; logits (n,), tgt (3, n)"""
    pos = tgt[0] > 0.5
    certain_blank = tgt[1] > 0.5
    valid = tgt[2] <= 0.5
    pos = pos & valid
    unlabeled = valid & (~pos) & (~certain_blank)
    p = 1.0 / (1.0 + np.exp(-logits))
    l_pos = (p - y_hi) ** 2
    l_neg = (p - y_lo) ** 2
    eff_alpha = max(1.05, alpha * rho)
    losses = []
    nP = float(pos.sum())
    nU = float(unlabeled.sum())
    if nP >= min_pos_px and nU >= min_unlabeled_px:
        nV = nP + nU
        frac_U = nU / nV
        pi_u = min(pi_u_cap, max(0.0, (eff_alpha - 1.0) * nP / nU))
        pi_tot = min(pi_tot_cap, max(0.01, eff_alpha * nP / nV))
        R_neg = l_neg[unlabeled].mean() - pi_u * l_neg[pos].mean()
        losses.append(pi_tot * l_pos[pos].mean() + frac_U * max(R_neg, 0.0))
    pu_loss = float(np.mean(losses)) if losses else 0.0
    blank_mask = certain_blank & valid
    if blank_mask.any():
        return (1.0 - w_blank) * pu_loss + w_blank * l_neg[blank_mask].mean()
    return pu_loss


with tempfile.TemporaryDirectory(prefix="ufsm-inkpu-") as tmp:
    r = subprocess.run([str(B / "test_ink_pu"), "--dump", tmp], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    print(r.stdout, end="")
    assert r.returncode == 0, "test_ink_pu --dump failed"
    raw = (pathlib.Path(tmp) / "pu.bin").read_bytes()
fails, off, rng = 0, 0, np.random.default_rng(3)
for k in range(4):
    n = int(np.frombuffer(raw, np.int32, 1, off)[0]); off += 4
    z = np.frombuffer(raw, np.float16, n, off).astype(np.float64); off += 2 * n
    ink = np.frombuffer(raw, np.uint8, n, off); off += n
    m = np.frombuffer(raw, np.uint8, n, off); off += n
    ldev = float(np.frombuffer(raw, np.float32, 1, off)[0]); off += 4
    gdev = np.frombuffer(raw, np.float32, n, off).astype(np.float64); off += 4 * n
    tgt = np.stack([((ink >= 127) & (ink != 255) & (m > 0)).astype(np.float64), ((ink == 255) & (m > 0)).astype(np.float64), (m == 0).astype(np.float64)])
    lref = villa_loss(z, tgt, **CFG)
    gmax, emax = float(np.abs(gdev).max()), 0.0
    for i in rng.integers(0, n, 100):   # central differences of their formula at 100 voxels
        h = 1e-5
        zp, zm = z.copy(), z.copy(); zp[i] += h; zm[i] -= h
        cd = (villa_loss(zp, tgt, **CFG) - villa_loss(zm, tgt, **CFG)) / (2 * h)
        emax = max(emax, abs(cd - gdev[i]))
    rel = abs(ldev - lref) / max(abs(lref), 1e-12)
    ok = rel <= 1e-5 and emax <= 2e-3 * gmax + 1e-9
    print(f"case {k}: loss device {ldev:.9g} villa {lref:.9g} (relative {rel:.2e}); gradient vs central differences of villa's formula: max |d| {emax:.3g} of max |g| {gmax:.3g}{'' if ok else '  FAIL'}")
    fails += not ok
print("test_ink_pu_ref: " + ("ok" if not fails else f"{fails} failures"))
sys.exit(1 if fails else 0)
