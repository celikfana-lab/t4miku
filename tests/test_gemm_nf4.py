#!/usr/bin/env python3
"""Parity + throughput for gemm_nf4_f16 (hand-PTX ldmatrix/mma GEMM).

Reference is computed by dequantizing the *packed bytes* in numpy, so the test
checks the kernel's nibble order, scale indexing and fragment layout - not my
quantizer.
"""
import ctypes
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from t4lora import driver as D  # noqa: E402

NF4 = np.array([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
    0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0], dtype=np.float32)


def quantize_nf4(w, blk):
    """w [N,K] f32 -> (packed uint8 [N,K/2], absmax f32 [N,K/blk])."""
    n, k = w.shape
    assert k % blk == 0 and k % 2 == 0
    wr = w.reshape(n, k // blk, blk)
    absmax = np.abs(wr).max(axis=2).astype(np.float32)
    absmax[absmax == 0] = 1e-8
    scale = absmax / 1.0
    norm = wr / scale[:, :, None]
    # nearest LUT entry
    idx = np.abs(norm[:, :, :, None] - NF4[None, None, None, :]).argmin(axis=3)
    idx = idx.astype(np.uint8).reshape(n, k)
    packed = ((idx[:, 0::2] << 4) | idx[:, 1::2]).astype(np.uint8)
    return packed, absmax.reshape(-1)


def dequant_ref(packed, absmax, n, k, blk):
    codes = np.empty((n, k), dtype=np.uint8)
    codes[:, 0::2] = packed >> 4
    codes[:, 1::2] = packed & 0xF
    # flat absmax is n-major then block index; repeating each value blk times
    # lands it exactly on its own block. reshape(n,k) is already correct.
    scale = np.repeat(absmax, blk).reshape(n, k)
    return (NF4[codes] * scale).astype(np.float16)


def run(m, n, k, blk=64, iters=0):
    # ptx/gemm_nf4.ptx deliberately requires K % 32 == 0 (see its header) so the
    # global->shared staging branch collapses to one predicated v4 load. The
    # plain-C reference in c/ tolerates ragged K.
    assert k % 32 == 0, f"PTX gemm requires K % 32 == 0, got K={k}"
    rng = np.random.default_rng(0)
    A = (rng.standard_normal((m, k)) * 0.1).astype(np.float16)
    W = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
    packed, absmax = quantize_nf4(W, blk)
    deq = dequant_ref(packed, absmax, n, k, blk)
    ref = (A.astype(np.float32) @ deq.astype(np.float32).T)

    A_b = D.Buffer.from_np(A)
    B_b = D.Buffer.from_np(packed)
    S_b = D.Buffer.from_np(absmax)
    C_b = D.Buffer(np.dtype(np.float16).itemsize * m * n, (m, n), np.float16)
    zero = ctypes.c_void_p(0)

    mod = D.load("gemm_nf4")
    fn = D.function(mod, "gemm_nf4_f16")
    grid = ((n + 63) // 64, (m + 63) // 64, 1)
    args = [A_b.arg(), B_b.arg(), C_b.arg(), S_b.arg(), zero, zero, zero,
            ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k),
            ctypes.c_int(int(np.log2(blk)))]

    D.launch(fn, grid, (256, 1, 1), args)
    D.sync()
    C = C_b.to_np()
    err = float(np.abs(C.astype(np.float32) - ref).max())
    rel = err / max(float(np.abs(ref).max()), 1e-9)

    ms = float("nan")
    if iters:
        for _ in range(2):
            D.launch(fn, grid, (256, 1, 1), args)
        D.sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            D.launch(fn, grid, (256, 1, 1), args)
        D.sync()
        ms = (time.perf_counter() - t0) * 1e3 / iters

    if iters:
        flops = 2.0 * m * n * k * iters
        t = ms * 1e-3
        tflops = flops / t / 1e12
        # traffic: A read once, B read K/2 bytes/row, C written once
        gb = (A.nbytes + packed.nbytes + C.nbytes) / 1e9
        gbs = gb / t
    else:
        tflops = gbs = float("nan")

    for b in (A_b, B_b, S_b, C_b):
        b.free()
    return err, rel, ms, tflops, gbs


if __name__ == "__main__":
    D.init()
    print(f"{'M':>5} {'N':>5} {'K':>5}  {'max_abs_err':>12} {'rel':>9} "
          f"{'ms':>8} {'TFLOPS':>7} {'GB/s':>7}  verdict")
    ok = True
    cases = [(64, 64, 64), (128, 128, 256), (256, 512, 512),
             (37, 91, 160), (1, 1, 32), (200, 200, 3584)]
    for m, n, k in cases:
        err, rel, _, _, _ = run(m, n, k)
        good = rel < 2e-2
        ok &= good
        print(f"{m:>5} {n:>5} {k:>5}  {err:>12.6e} {rel:>9.2e} "
              f"{'-':>8} {'-':>7} {'-':>7}  {'PASS' if good else 'FAIL'}")

    print("\n-- throughput (7B-ish shapes: 3584 x 18944, split in N) --")
    its = int(os.environ.get("ITERS", "20"))
    for m, n, k in [(128, 18944, 3584), (512, 18944, 3584), (2048, 3584, 3584)]:
        err, rel, ms, tf, gb = run(m, n, k, iters=its)
        print(f"{m:>5} {n:>5} {k:>5}  {err:>12.6e} {rel:>9.2e} "
              f"{ms:>8.3f} {tf:>7.1f} {gb:>7.1f}  "
              f"{'PASS' if rel < 2e-2 else 'FAIL'}")
    sys.exit(0 if ok else 1)
