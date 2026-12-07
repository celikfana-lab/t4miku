"""Kernel workbench: parity vs numpy + bandwidth. No torch, no C++.

Kernels are driven through the ctypes CUDA driver API; numpy is only the
reference implementation and data source.
"""
import ctypes
import json
import os
import sys
import time

import numpy as np

DATASET = "/kaggle/input/t4lora-src"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (DATASET, ROOT, os.path.join(ROOT, "src")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from t4lora import driver

OUTDIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
R = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
BLOCK = (256, 1, 1)


def arg(a):
    return a.arg()


def upload(arr):
    b = driver.Buffer.like(arr)
    b.from_np(arr)
    return b


def timeit(fn, grid, args, iters=100):
    for _ in range(5):
        driver.launch(fn, grid, BLOCK, args)
    driver.sync()
    t = time.perf_counter()
    for _ in range(iters):
        driver.launch(fn, grid, BLOCK, args)
    driver.sync()
    return (time.perf_counter() - t) / iters * 1e3


def record(name, ms, gbps, err):
    R[name] = {"ms": round(ms, 4), "gbps": round(gbps, 1), "max_abs_err": float(err)}
    print(f"[{name}] ms={ms:.4f} gbps={gbps:.1f} max_abs_err={err:.5f}", flush=True)


def t_rmsnorm():
    eps, N = 1e-6, 3584
    mod = driver.load("rmsnorm")
    fn = driver.function(mod, "rmsnorm_fwd_f16")
    rng = np.random.default_rng(1)

    rows = 256
    x = rng.standard_normal((rows, N), dtype=np.float32).astype(np.float16)
    w = rng.standard_normal(N, dtype=np.float32).astype(np.float16)
    bx, by, bw = upload(x), driver.Buffer.like(x), upload(w)
    args = [arg(bx), arg(by), arg(bw), ctypes.c_int(N), ctypes.c_float(eps)]
    driver.launch(fn, (rows, 1, 1), BLOCK, args)
    driver.sync()
    y = np.empty_like(x)
    by.to_np(y)
    xf = x.astype(np.float32)
    ref = (xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + eps) * w.astype(np.float32))
    err = float(np.abs(y.astype(np.float32) - ref).max())

    rows = 8192
    x = rng.standard_normal((rows, N), dtype=np.float32).astype(np.float16)
    bx2, by2 = upload(x), driver.Buffer.like(x)
    args2 = [arg(bx2), arg(by2), arg(bw), ctypes.c_int(N), ctypes.c_float(eps)]
    ms = timeit(fn, (rows, 1, 1), args2)
    record("k1_fwd", ms, 2 * rows * N * 2 / ms / 1e6, err)

    if "k1b" in WANT:
        dy = rng.standard_normal((rows, N), dtype=np.float32).astype(np.float16)
        bdy, bdx = upload(dy), driver.Buffer.like(dy)
        r = (1.0 / np.sqrt((x.astype(np.float32) ** 2).mean(-1) + eps)).astype(np.float32)
        br = upload(np.ascontiguousarray(r))
        modb = driver.load("rmsnorm_bwd")
        fnb = driver.function(modb, "rmsnorm_bwd_f16")
        ab = [arg(bdy), arg(bx2), arg(bw), arg(br), arg(bdx), ctypes.c_int(N)]
        driver.launch(fnb, (rows, 1, 1), BLOCK, ab)
        driver.sync()
        dx = np.empty_like(dy)
        bdx.to_np(dx)
        dz = dy.astype(np.float32) * w.astype(np.float32)
        c = (dz * x.astype(np.float32)).sum(-1, keepdims=True)
        refb = r[:, None] * dz - c * r[:, None] ** 3 / N * x.astype(np.float32)
        errb = float(np.abs(dx.astype(np.float32) - refb).max())
        msb = timeit(fnb, (rows, 1, 1), ab)
        record("k1b", msb, 4 * rows * N * 2 / msb / 1e6, errb)


def t_rope():
    heads, D = 28, 128
    half = D // 2
    mod = driver.load("rope")
    fn = driver.function(mod, "rope_fwd_f16")
    rng = np.random.default_rng(2)

    def make(rows):
        x = rng.standard_normal((rows, heads, D), dtype=np.float32).astype(np.float16)
        pos = np.arange(rows, dtype=np.float32)
        inv = 1.0 / (1_000_000.0 ** (np.arange(0, half, 2, dtype=np.float32) / D))
        ang = pos[:, None] * inv[None, :]
        cos = np.repeat(np.cos(ang), 2, axis=1).astype(np.float32)
        sin = np.repeat(np.sin(ang), 2, axis=1).astype(np.float32)
        return x, np.ascontiguousarray(cos), np.ascontiguousarray(sin)

    rows = 256
    x, cos, sin = make(rows)
    bx, by, bc, bs = upload(x), driver.Buffer.like(x), upload(cos), upload(sin)
    args = [arg(bx), arg(by), arg(bc), arg(bs),
            ctypes.c_int(rows), ctypes.c_int(heads), ctypes.c_int(D)]
    grid = (min(4096, (rows * heads * (D // 8) + 255) // 256), 1, 1)
    driver.launch(fn, grid, BLOCK, args)
    driver.sync()
    y = np.empty_like(x)
    by.to_np(y)
    xh = x.astype(np.float32)
    x1, x2 = xh[..., :half], xh[..., half:]
    ref = np.concatenate([x1 * cos[:, None, :] - x2 * sin[:, None, :],
                          x2 * cos[:, None, :] + x1 * sin[:, None, :]], axis=-1)
    err = float(np.abs(y.astype(np.float32) - ref).max())

    rows = 2048
    x, cos, sin = make(rows)
    bx2, by2, bc2, bs2 = upload(x), driver.Buffer.like(x), upload(cos), upload(sin)
    args2 = [arg(bx2), arg(by2), arg(bc2), arg(bs2),
             ctypes.c_int(rows), ctypes.c_int(heads), ctypes.c_int(D)]
    grid2 = (min(4096, (rows * heads * (D // 8) + 255) // 256), 1, 1)
    ms = timeit(fn, grid2, args2)
    record("k2", ms, 2 * rows * heads * D * 2 / ms / 1e6, err)


def t_swiglu():
    I = 18944
    mod = driver.load("swiglu")
    fn = driver.function(mod, "swiglu_fwd_f16")
    rng = np.random.default_rng(3)

    rows = 128
    a = rng.standard_normal((rows, I), dtype=np.float32).astype(np.float16)
    b = rng.standard_normal((rows, I), dtype=np.float32).astype(np.float16)
    ba, bb, by = upload(a), upload(b), driver.Buffer.like(a)
    n = rows * I
    args = [arg(ba), arg(bb), arg(by), ctypes.c_long(n)]
    driver.launch(fn, (min(4096, (n // 8 + 255) // 256), 1, 1), BLOCK, args)
    driver.sync()
    y = np.empty_like(a)
    by.to_np(y)
    af, bf = a.astype(np.float32), b.astype(np.float32)
    ref = (af / (1.0 + np.exp(-af))) * bf
    err = float(np.abs(y.astype(np.float32) - ref).max())

    rows = 4096
    a = rng.standard_normal((rows, I), dtype=np.float32).astype(np.float16)
    b = rng.standard_normal((rows, I), dtype=np.float32).astype(np.float16)
    ba2, bb2, by2 = upload(a), upload(b), driver.Buffer.like(a)
    n = rows * I
    args2 = [arg(ba2), arg(bb2), arg(by2), ctypes.c_long(n)]
    grid = (min(4096, (n // 8 + 255) // 256), 1, 1)
    ms = timeit(fn, grid, args2)
    record("k3", ms, 3 * n * 2 / ms / 1e6, err)


def t_ce():
    V = 152064
    mod = driver.load("ce")
    fn = driver.function(mod, "ce_fwd_f16")
    rng = np.random.default_rng(4)

    def make(rows):
        logits = (rng.standard_normal((rows, V), dtype=np.float32) * 3).astype(np.float16)
        labels = rng.integers(0, V, size=rows).astype(np.int32)
        return logits, labels

    rows = 32
    logits, labels = make(rows)
    bl, blab = upload(logits), upload(labels)
    blse = driver.Buffer(rows * 4, (rows,), np.float32)
    blos = driver.Buffer(rows * 4, (rows,), np.float32)
    args = [arg(bl), arg(blab), arg(blse), arg(blos), ctypes.c_int(V)]
    driver.launch(fn, (rows, 1, 1), BLOCK, args)
    driver.sync()
    loss = np.empty(rows, dtype=np.float32)
    blos.to_np(loss)
    lf = logits.astype(np.float32)
    m = lf.max(1, keepdims=True)
    lse = (m + np.log(np.exp(lf - m).sum(1, keepdims=True))).squeeze(1)
    ref = lse - lf[np.arange(rows), labels]
    err = float(np.abs(loss - ref).max())

    rows = 512
    logits, labels = make(rows)
    bl2, blab2 = upload(logits), upload(labels)
    blse2 = driver.Buffer(rows * 4, (rows,), np.float32)
    blos2 = driver.Buffer(rows * 4, (rows,), np.float32)
    args2 = [arg(bl2), arg(blab2), arg(blse2), arg(blos2), ctypes.c_int(V)]
    ms = timeit(fn, (rows, 1, 1), args2, iters=20)
    record("k4", ms, rows * V * 2 / ms / 1e6, err)


ONLY = [s for s in os.environ.get("T4_ONLY", "").split(",") if s]
WANT = set(ONLY) | {"k1", "k1b", "k2", "k3", "k4"}
TESTS = {"k1": t_rmsnorm, "k2": t_rope, "k3": t_swiglu, "k4": t_ce}


def main():
    try:
        driver.init()
    except Exception as e:
        print("CUDA driver init failed:", e)
        print("No usable NVIDIA GPU in this runtime.")
        print("Colab: Runtime -> Change runtime type -> T4 GPU, then re-run.")
        raise SystemExit(3)
    print("cuda driver initialized", flush=True)
    for name, fn in TESTS.items():
        if ONLY and name not in ONLY:
            continue
        try:
            fn()
        except Exception as e:
            import traceback
            R[name + "_error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
    with open(os.path.join(OUTDIR, "workbench.json"), "w") as f:
        json.dump(R, f, indent=1)
    print("WROTE workbench.json", flush=True)


if __name__ == "__main__":
    main()
