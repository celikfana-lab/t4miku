"""K1-K3 parity + bandwidth on T4 (rmsnorm, rope, swiglu). One GPU run.

For each kernel: run ours, compare to a torch reference, time both.
"""
import ctypes
import json
import os
import sys
import time

DATASET = "/kaggle/input/t4lora-src"
for p in (DATASET, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import torch
from t4lora import driver

OUT = {}


def timed(fn, iters=100):
    for _ in range(10):
        fn()
    driver.sync()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    driver.sync()
    return (time.perf_counter() - t) / iters * 1e3  # ms


def report(name, ms, gbps, err):
    OUT[name] = {"ms": round(ms, 4), "gbps": round(gbps, 1),
                 "max_abs_err": float(err)}
    print(name, json.dumps(OUT[name]), flush=True)


def test_rmsnorm():
    rows, N, eps = 4096, 3584, 1e-6
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(rows, N, device="cuda", dtype=torch.float16, generator=g)
    w = torch.randn(N, device="cuda", dtype=torch.float16, generator=g)
    y = torch.empty_like(x)
    mod = driver.load("rmsnorm")
    fn = driver.function(mod, "rmsnorm_fwd_f16")
    args = [driver.ptr(x), driver.ptr(y), driver.ptr(w), ctypes.c_int(N), ctypes.c_float(eps)]
    driver.launch(fn, (rows, 1, 1), (256, 1, 1), args)
    driver.sync()
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).half()
    err = (y.float() - ref.float()).abs().max()
    ms = timed(lambda: driver.launch(fn, (rows, 1, 1), (256, 1, 1), args))
    report("rmsnorm", ms, 2 * rows * N * 2 / ms / 1e6, err)


def test_rope():
    rows, heads, D = 2048, 28, 128
    half = D // 2
    g = torch.Generator(device="cuda").manual_seed(2)
    x = torch.randn(rows, heads, D, device="cuda", dtype=torch.float16, generator=g)
    y = torch.empty_like(x)
    import math
    pos = torch.arange(rows, device="cuda", dtype=torch.float32)
    inv = 1.0 / (1_000_000.0 ** (torch.arange(0, half, 2, device="cuda", dtype=torch.float32) / D))
    ang = torch.outer(pos, inv)                    # [rows, half/2]
    cos = torch.repeat_interleave(torch.cos(ang), 2, dim=1).contiguous()
    sin = torch.repeat_interleave(torch.sin(ang), 2, dim=1).contiguous()
    mod = driver.load("rope")
    fn = driver.function(mod, "rope_fwd_f16")
    total = rows * heads * (D // 8)
    grid = (min(4096, (total + 255) // 256), 1, 1)
    args = [driver.ptr(x), driver.ptr(y), driver.ptr(cos), driver.ptr(sin),
            ctypes.c_int(rows), ctypes.c_int(heads), ctypes.c_int(D)]
    driver.launch(fn, grid, (256, 1, 1), args)
    driver.sync()
    xh = x.float()
    x1 = xh[..., :half]
    x2 = xh[..., half:]
    r1 = x1 * cos[:, None, :] - x2 * sin[:, None, :]
    r2 = x2 * cos[:, None, :] + x1 * sin[:, None, :]
    ref = torch.cat([r1, r2], dim=-1).half()
    err = (y.float() - ref.float()).abs().max()
    ms = timed(lambda: driver.launch(fn, grid, (256, 1, 1), args))
    report("rope", ms, 2 * rows * heads * D * 2 / ms / 1e6, err)


def test_swiglu():
    rows, I = 4096, 18944
    n = rows * I
    g = torch.Generator(device="cuda").manual_seed(3)
    a = torch.randn(rows, I, device="cuda", dtype=torch.float16, generator=g)
    b = torch.randn(rows, I, device="cuda", dtype=torch.float16, generator=g)
    y = torch.empty_like(a)
    mod = driver.load("swiglu")
    fn = driver.function(mod, "swiglu_fwd_f16")
    grid = (min(4096, (n // 8 + 255) // 256), 1, 1)
    args = [driver.ptr(a), driver.ptr(b), driver.ptr(y), ctypes.c_long(n)]
    driver.launch(fn, grid, (256, 1, 1), args)
    driver.sync()
    ref = (torch.nn.functional.silu(a.float()) * b.float()).half()
    err = (y.float() - ref.float()).abs().max()
    ms = timed(lambda: driver.launch(fn, grid, (256, 1, 1), args))
    report("swiglu", ms, 3 * n * 2 / ms / 1e6, err)


if __name__ == "__main__":
    torch.cuda.init()
    print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
    test_rmsnorm()
    test_rope()
    test_swiglu()
    with open("/kaggle/working/k13_report.json", "w") as f:
        json.dump(OUT, f, indent=1)
    bad = [k for k, v in OUT.items() if v["max_abs_err"] > 0.05]
    print("BAD:", bad if bad else "none")
    if bad:
        raise SystemExit(1)
