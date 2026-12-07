"""Diagnose rmsnorm_fwd: deterministic all-ones input + per-row error stats."""
import ctypes
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "src")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from t4lora import driver

N, EPS = 3584, 1e-6
BLOCK = (256, 1, 1)
RNG = np.random.default_rng(1)


def run(x, w, kernel="rmsnorm_fwd_f16"):
    bx, by, bw = driver.Buffer.like(x), driver.Buffer.like(x), driver.Buffer.like(w)
    bx.from_np(x)
    bw.from_np(w)
    mod = driver.load("rmsnorm")
    fn = driver.function(mod, kernel)
    args = [bx.arg(), by.arg(), bw.arg(), ctypes.c_int(N), ctypes.c_float(EPS)]
    driver.launch(fn, (x.shape[0], 1, 1), BLOCK, args)
    driver.sync()
    y = np.empty_like(x)
    by.to_np(y)
    return y.astype(np.float32)


def ref_of(x, w):
    xf = x.astype(np.float32)
    return xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + EPS) * w.astype(np.float32)


def show(tag, x, w, kernel):
    y = run(x, w, kernel)
    r = ref_of(x, w)
    err = np.abs(y - r).max(axis=1)
    print(f"\n[{tag} {kernel}] rows={x.shape[0]} y.min={y.min():.5f} y.max={y.max():.5f} "
          f"ref.min={r.min():.5f} ref.max={r.max():.5f}", flush=True)
    print(f"  err mean={err.mean():.5f} max={err.max():.5f} "
          f"row={int(err.argmax())} rows_bad(>0.05)={int((err > 0.05).sum())}/{len(err)}", flush=True)
    j = int(err.argmax())
    ss = float((x[j].astype(np.float32) ** 2).mean())
    print(f"  worst row {j}: ss={ss:.6f} scale_ref={1/np.sqrt(ss+EPS):.6f} "
          f"y[:4]={y[j,:4]} ref[:4]={r[j,:4]}", flush=True)
    if (err > 0.05).sum() > 1:
        bad = np.where(err > 0.05)[0][:8]
        print("  bad rows:", bad.tolist(), "errs:", [round(float(err[b]), 3) for b in bad], flush=True)


def main():
    driver.init()
    ones = np.ones((4, N), dtype=np.float16)
    w1 = np.ones(N, dtype=np.float16)
    print("cubin dir:", driver.cubin_dir())
    for k in ("rmsnorm_fwd_f16", "rmsnorm_fwd_f16_v2"):
        show("ones x=1 w=1 (expect ~1.0)", ones, w1, k)

    xr = RNG.standard_normal((64, N), dtype=np.float32).astype(np.float16)
    wr = RNG.standard_normal(N, dtype=np.float32).astype(np.float16)
    for k in ("rmsnorm_fwd_f16", "rmsnorm_fwd_f16_v2"):
        show("random 64 random w", xr, wr, k)


if __name__ == "__main__":
    main()
