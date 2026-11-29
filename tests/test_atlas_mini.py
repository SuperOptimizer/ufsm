#!/usr/bin/env python3
"""ufsm atlas-mini (C / CUDA, fp16 activations) against the released atlas-mini-h PyTorch model (fp32, no autocast) on one 128^3 CT
window: band logits max / mean |delta|, band probability max |delta|, normal |cosine| (sign-free) on the band (p > 0.5).

Needs the pinned atlas-mini-h tree (UFSM_ATLAS_MINI, default /vesuvius/ufsm/atlas/mini: src/atlas-mini-h, src/villa/dinovol, hf/ with
base_backbone.safetensors + atlas-mini-h.safetensors, in/C10.ct.raw 576^3) and a python with torch + safetensors + timm (UFSM_ATLAS_PY, default
that tree's venv/bin/python; the test re-runs itself under it). Skips (exit 0) when any of these, the GPU or build/ufsm is missing.
Bounds (fp16, UFSM_AM_LP=0, vs fp32): logits mean |d| <= 0.02 and max |d| <= 0.5, probability max |d| <= 0.03, normal |cos| mean >= 0.999.
The default MX-fp4 tail + stem (2026-11-28: mean |d| 0.24, gated by F2 on the 7 GT boxes instead): logits mean |d| <= 0.35, prob mean |d| <= 0.02."""
import os, pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
UFSM = pathlib.Path(os.environ.get("UFSM_ATLAS_BIN", str(ROOT / "build/ufsm")))   # UFSM_ATLAS_BIN: another binary (e.g. to show a regression)
A = pathlib.Path(os.environ.get("UFSM_ATLAS_MINI", "/vesuvius/ufsm/atlas/mini"))
W = 128


def skip(msg):
    print(f"SKIP: {msg}"); sys.exit(0)


def main():
    for p in [A / "src/atlas-mini-h/model.py", A / "src/villa/dinovol", A / "hf/atlas-mini-h.safetensors", A / "hf/base_backbone.safetensors", A / "in/C10.ct.raw", UFSM]:
        if not p.exists():
            skip(f"{p} missing")
    try:
        import numpy as np, torch, safetensors, timm  # noqa: F401
    except ImportError:
        py = os.environ.get("UFSM_ATLAS_PY", str(A / "venv/bin/python"))
        if os.environ.get("UFSM_ATLAS_REEXEC") or not pathlib.Path(py).exists():
            skip("torch / safetensors / timm missing")
        os.environ["UFSM_ATLAS_REEXEC"] = "1"
        os.execv(py, [py, "-I", __file__])
    import numpy as np, torch
    if subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode != 0 or os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        skip("no GPU")
    sys.path.insert(0, str(A / "src/villa/dinovol")); sys.path.insert(0, str(A / "src/atlas-mini-h"))
    import model as am
    from safetensors.torch import load_file
    am.base_backbone_weights = lambda: load_file(str(A / "hf/base_backbone.safetensors"))
    ct = np.fromfile(A / "in/C10.ct.raw", np.uint8).reshape(576, 576, 576)
    o = int(os.environ.get("UFSM_ATLAS_TILE_AT", "224"))
    tile = np.ascontiguousarray(ct[o:o + W, o:o + W, o:o + W]); del ct
    def run_c(lp):   # UFSM_AM_LP=0: the fp16 xnet decoder (with normals); 4: the default MX-fp4 tail + stem (band only)
        with tempfile.TemporaryDirectory() as td:
            tp = pathlib.Path(td) / "tile.u8"; tile.tofile(tp)
            r = subprocess.run([str(UFSM), "atlas-mini", "--hf", str(A / "hf"), "--raw-in", str(tp), "--tile-out", td], capture_output=True, text=True,
                               env=dict(os.environ, UFSM_AM_LP=str(lp), **({"UFSM_AM_GEMM8": "0"} if lp == 0 else {})))
            print(r.stderr.strip())
            if r.returncode != 0:
                print("FAIL: ufsm atlas-mini rc", r.returncode); sys.exit(1)
            return (np.fromfile(pathlib.Path(td) / "band.f32", np.float32).reshape(W, W, W),
                    np.fromfile(pathlib.Path(td) / "normal.f32", np.float32).reshape(3, W, W, W))
    band_c, nrm_c = run_c(0)
    band_4, _ = run_c(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    net = am.AtlasMiniH()
    missing, unexpected = net.load_state_dict(load_file(str(A / "hf/atlas-mini-h.safetensors")), strict=False)
    assert not unexpected and not any(k.startswith("decoder.") for k in missing)
    net = net.eval().to(dev)
    with torch.inference_mode():
        band, nrm = net(torch.from_numpy(tile)[None].to(dev))
    band_r = band[0, 0].float().cpu().numpy(); nrm_r = nrm[0].float().cpu().numpy()
    d = np.abs(band_c.astype(np.float64) - band_r)
    pc, pr = 1 / (1 + np.exp(-band_c.astype(np.float64))), 1 / (1 + np.exp(-band_r.astype(np.float64)))
    on = pr > 0.5
    cos = np.abs((nrm_c * nrm_r).sum(0))[on] if on.any() else np.ones(1)
    print(f"band logits: max |d| {d.max():.4f}, mean |d| {d.mean():.5f} (ref range {band_r.min():.2f}..{band_r.max():.2f}); prob max |d| {np.abs(pc - pr).max():.4f}; "
          f"band voxels {on.mean():.4f}; normal |cos| mean {cos.mean():.6f} min {cos.min():.4f}")
    d4 = np.abs(band_4.astype(np.float64) - band_r); p4 = 1 / (1 + np.exp(-band_4.astype(np.float64)))
    print(f"MX-fp4 default: band logits max |d| {d4.max():.4f}, mean |d| {d4.mean():.5f}; prob mean |d| {np.abs(p4 - pr).mean():.5f}")
    # multi-window determinism (11-28: a stream race in the MX stem made multi-window outputs differ between runs; one window was exact)
    crop = np.ascontiguousarray(np.fromfile(A / "in/C10.ct.raw", np.uint8).reshape(576, 576, 576)[160:416, 160:416, 160:416])
    outs = []
    with tempfile.TemporaryDirectory() as td:
        cp = pathlib.Path(td) / "crop.u8"; crop.tofile(cp)
        for k in range(2):
            op = pathlib.Path(td) / f"o{k}.u8"
            r = subprocess.run([str(UFSM), "atlas-mini", "--hf", str(A / "hf"), "--raw-in", str(cp), "--shape", "256,256,256", "--raw-out", str(op)],
                               capture_output=True, text=True, env=dict(os.environ, UFSM_AM_LP="4"))
            if r.returncode != 0:
                print(r.stderr.strip()); print("FAIL: ufsm atlas-mini (crop) rc", r.returncode); sys.exit(1)
            outs.append(op.read_bytes())
    same = outs[0] == outs[1]
    print(f"256^3 crop (27 windows, MX-fp4) twice: {'byte-identical' if same else 'DIFFERENT'}")
    ok = same and d.mean() <= 0.02 and d.max() <= 0.5 and np.abs(pc - pr).max() <= 0.03 and cos.mean() >= 0.999 and d4.mean() <= 0.35 and np.abs(p4 - pr).mean() <= 0.02
    print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
