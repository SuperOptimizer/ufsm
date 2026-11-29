"""ufsm ink-agree: the gated two-model pseudo labels (self-training, ledger #4). A on REF's grid, B at half resolution (nearest): every
class of the rule (both ink, both no-ink, A confident and B disagreeing, A unsure) checked pixel by pixel against numpy."""
import pathlib
import subprocess
import tempfile

import numpy as np
import tifffile

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = ROOT / "build/ufsm"
rng = np.random.default_rng(5)
H, W = 64, 96
A = rng.integers(0, 256, (H, W), dtype=np.uint8)
B = rng.integers(0, 256, (H // 2, W // 2), dtype=np.uint8)
with tempfile.TemporaryDirectory(prefix="ufsm-agree-") as tmp:
    t = pathlib.Path(tmp)
    tifffile.imwrite(t / "a.tif", A); tifffile.imwrite(t / "b.tif", B); tifffile.imwrite(t / "ref.tif", np.zeros((H, W), np.uint8))
    r = subprocess.run([str(BIN), "ink-agree", "--a", t / "a.tif", "--b", t / "b.tif", "--like", t / "ref.tif", "--labels", t / "l.tif", "--mask", t / "m.tif"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    assert r.returncode == 0, r.stdout
    L, M = tifffile.imread(t / "l.tif"), tifffile.imread(t / "m.tif")
Bu = np.repeat(np.repeat(B, 2, 0), 2, 1)   # nearest at the centre of each REF pixel: B pixel (r // 2, c // 2)
ahi, alo, bhi, blo = round(0.8 * 255), round(0.1 * 255), round(0.5 * 255), round(0.35 * 255)
ink = (A >= ahi) & (Bu >= bhi)
neg = (A <= alo) & (Bu <= blo)
assert L.shape == (H, W) and M.shape == (H, W)
assert np.array_equal(L == 255, ink), "ink pixels"
assert np.array_equal(M == 255, ink | neg), "known pixels"
assert ink.sum() > 20 and neg.sum() > 20, (ink.sum(), neg.sum())
print(f"test_ink_agree: ok ({ink.sum()} ink, {neg.sum()} no-ink of {H * W}); {r.stdout.strip()}")
