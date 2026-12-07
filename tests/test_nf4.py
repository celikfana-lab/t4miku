"""NF4 dequant parity: kernel vs numpy reference (bnb nibble convention)."""
import ctypes
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "src")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from t4lora import driver

LUT = np.array([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
                -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
                0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                0.7229568362236023, 1.0], dtype=np.float32)
N, K, BS = 256, 3584, 64
BPR = K // BS


def reference(packed, absmax):
    b = packed.reshape(N, K // 2).astype(np.uint32)
    hi = LUT[b >> 4]
    lo = LUT[b & 0xF]
    ref = np.empty((N, K), np.float32)
    ref[:, 0::2] = hi
    ref[:, 1::2] = lo
    scale = np.repeat(absmax.reshape(N, BPR), BS, axis=1)
    return (ref * scale).astype(np.float16)


def main():
    driver.init()
    rng = np.random.default_rng(0)
    packed = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
    absmax = (rng.random(N * BPR, dtype=np.float32) + 0.1).astype(np.float32)
    ref = reference(packed, absmax)

    bW = driver.Buffer(packed.nbytes); bW.from_np(packed)
    bA = driver.Buffer(absmax.nbytes); bA.from_np(absmax)
    bOut = driver.Buffer(ref.nbytes)
    mod = driver.load("nf4")
    fn = driver.function(mod, "nf4_dequant_f16")
    total = N * (K // 8)
    grid = ((total + 255) // 256, 1, 1)
    args = [bW.arg(), bOut.arg(), bA.arg(), ctypes.c_void_p(0),
            ctypes.c_void_p(0), ctypes.c_void_p(0),
            ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(6)]
    driver.launch(fn, grid, (256, 1, 1), args)
    driver.sync()
    out = np.empty((N, K), np.float16)
    bOut.to_np(out)
    err = np.abs(out.astype(np.float32) - ref.astype(np.float32)).max()
    print(f"nf4 dequant max_abs_err={err:.6f}")
    raise SystemExit(0 if err < 0.02 else 1)


if __name__ == "__main__":
    main()
