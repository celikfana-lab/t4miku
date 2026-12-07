"""Tensor-core peak on the local GPU: fp32 vs fp16 accumulate, m16n8k8."""
import ctypes
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "src")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from t4lora import driver

BLOCK, WARPS = (256, 1, 1), 8
MMA_PER_ITER = 4
FLOPS_PER_MMA = 2 * 16 * 8 * 8  # 2048


def bench(fn, blocks, iters, reps=3):
    out = driver.Buffer(16)
    args = [out.arg(), ctypes.c_int(iters)]
    for _ in range(2):
        driver.launch(fn, (blocks, 1, 1), BLOCK, args)
    driver.sync()
    t = time.perf_counter()
    for _ in range(reps):
        driver.launch(fn, (blocks, 1, 1), BLOCK, args)
    driver.sync()
    dt = (time.perf_counter() - t) / reps
    flops = blocks * WARPS * MMA_PER_ITER * iters * FLOPS_PER_MMA
    return dt, flops / dt / 1e12


def main():
    driver.init()
    mod = driver.load("bench")
    f32 = driver.function(mod, "mma_peak_f32")
    f16 = driver.function(mod, "mma_peak_f16")
    print(f"{'blocks':>7} {'f32acc TFLOPS':>14} {'f16acc TFLOPS':>14} {'ratio':>6}", flush=True)
    iters = 2048
    for blocks in (80, 160, 320, 640):
        _, t32 = bench(f32, blocks, iters)
        _, t16 = bench(f16, blocks, iters)
        print(f"{blocks:7d} {t32:14.2f} {t16:14.2f} {t16/t32:6.2f}", flush=True)


if __name__ == "__main__":
    main()
