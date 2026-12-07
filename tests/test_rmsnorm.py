"""K1 correctness + bandwidth check for rmsnorm_fwd_f16 (sm_75).

Runs on Kaggle with the t4lora-src dataset mounted, or locally if a GPU exists.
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


def time_kernel(fn, grid, block, args, iters=200):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(10):
        driver.launch(fn, grid, block, args)
    driver.sync()
    start.record()
    for _ in range(iters):
        driver.launch(fn, grid, block, args)
    end.record()
    driver.sync()
    return start.elapsed_time(end) / iters


def main():
    torch.cuda.init()
    print("torch", torch.__version__, "| device", torch.cuda.get_device_name(0))
    rows, N, eps = 8192, 3584, 1e-6
    g = torch.Generator(device="cuda").manual_seed(1337)
    x = torch.randn(rows, N, device="cuda", dtype=torch.float16, generator=g)
    w = torch.randn(N, device="cuda", dtype=torch.float16, generator=g)
    y = torch.empty_like(x)

    mod = driver.load("rmsnorm")
    fn = driver.function(mod, "rmsnorm_fwd_f16")
    args = [driver.ptr(x), driver.ptr(y), driver.ptr(w),
            ctypes.c_int(N), ctypes.c_float(eps)]
    grid, block = (rows, 1, 1), (256, 1, 1)
    driver.launch(fn, grid, block, args)
    driver.sync()

    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).half()
    diff = (y.float() - ref.float()).abs()
    report = {
        "rows": rows, "N": N,
        "max_abs_err": float(diff.max()),
        "mean_abs_err": float(diff.mean()),
        "allclose_atol2e-2": bool(torch.allclose(y.float(), ref.float(), atol=2e-2, rtol=2e-2)),
    }
    ms = time_kernel(fn, grid, block, args)
    report["ms"] = round(ms, 4)
    # x read + y write (+ w mostly L2-resident)
    report["gbps"] = round(2 * rows * N * 2 / (ms * 1e-3) / 1e9, 1)

    # torch comparison for context
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).half()
    torch.cuda.synchronize()
    report["torch_ms_fp32math"] = round((time.perf_counter() - t0) / 50 * 1e3, 4)

    print(json.dumps(report, indent=1))
    with open("/kaggle/working/k1_report.json", "w") as f:
        json.dump(report, f)
    if not report["allclose_atol2e-2"]:
        raise SystemExit("MISMATCH")


if __name__ == "__main__":
    main()
