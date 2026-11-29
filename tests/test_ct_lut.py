"""ufsm ct-lut: the quantile map of a source CT histogram onto a reference one (ink-ext --ct-lut). Identity on equal histograms, a pure
shift of the material values recovered, 0 (masked air) kept, monotone, and the summed-lines input."""
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = ROOT / "build/ufsm"


def lut(ref, src, tmp):
    t = pathlib.Path(tmp)
    (t / "r.txt").write_text("\n".join(" ".join(str(v) for v in line) for line in ref) + "\n")
    (t / "s.txt").write_text("\n".join(" ".join(str(v) for v in line) for line in src) + "\n")
    r = subprocess.run([str(BIN), "ct-lut", str(t / "o.txt"), str(t / "r.txt"), str(t / "s.txt")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    assert r.returncode == 0, r.stdout
    v = [int(x) for x in (t / "o.txt").read_text().split()]
    assert len(v) == 256 and v[0] == 0, v[:4]
    assert all(v[k] <= v[k + 1] for k in range(1, 255)), "not monotone"
    return v


with tempfile.TemporaryDirectory(prefix="ufsm-ctlut-") as tmp:
    h = [1000] + [0] * 255
    for k in range(60, 181):
        h[k] = 100 + (k % 7)
    v = lut([h], [h], tmp)
    assert all(v[k] == k for k in range(60, 181)), "identity"
    s = [1000] + [0] * 255
    for k in range(60, 181):
        s[k - 30] = h[k]   # the source is the reference shifted down by 30
    half = [[x // 2 for x in s], [x - x // 2 for x in s]]   # two lines, summed
    v = lut([h], half, tmp)
    bad = [k for k in range(30, 151) if v[k] != k + 30]
    assert not bad, f"shift not recovered at {bad[:5]}: {[v[k] for k in bad[:5]]}"
print("test_ct_lut: ok")
