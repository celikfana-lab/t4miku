"""Single-session workbench: validate + benchmark every kernel we have, then
(optionally) run the HF baseline. One Kaggle run replaces many tiny ones.

env flags:
  T4_RUN_BASELINE=1   also run the HF PEFT/bnb QLoRA baseline
  T4_ONLY=k1,k2       restrict to named tests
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

OUTDIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
R = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
ONLY = [s for s in os.environ.get("T4_ONLY", "").split(",") if s]


def want(name):
    return not ONLY or name in ONLY


def timed(fn, iters=100):
    for _ in range(10):
        fn()
    driver.sync()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    driver.sync()
    return (time.perf_counter() - t) / iters * 1e3


def check(name, got, ref, atol=5e-2):
    err = float((got.float() - ref.float()).abs().max())
    R[name] = {"max_abs_err": err, "ok": err <= atol}
    print(f"[{name}] max_abs_err={err:.5f} ok={err <= atol}", flush=True)
    return err <= atol


def t_rmsnorm():
    rows, N, eps = 4096, 3584, 1e-6
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(rows, N, device="cuda", dtype=torch.float16, generator=g)
    w = torch.randn(N, device="cuda", dtype=torch.float16, generator=g)
    y = torch.empty_like(x)
    rstd = torch.empty(rows, device="cuda", dtype=torch.float32)
    mod = driver.load("rmsnorm")
    fn = driver.function(mod, "rmsnorm_fwd_f16")
    args = [driver.ptr(x), driver.ptr(y), driver.ptr(w), ctypes.c_int(N), ctypes.c_float(eps)]
    driver.launch(fn, (rows, 1, 1), (256, 1, 1), args)
    driver.sync()
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).half()
    ok = check("k1_fwd", y, ref)
    ms = timed(lambda: driver.launch(fn, (rows, 1, 1), (256, 1, 1), args))
    R["k1_fwd"].update(ms=round(ms, 4), gbps=round(2 * rows * N * 2 / ms / 1e6, 1))

    # backward: dx = rstd*(dy*w) - (sum(dy*w*x) * rstd^3/N) * x
    if want("k1b"):
        dy = torch.randn_like(x)
        dx = torch.empty_like(x)
        r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        modb = driver.load("rmsnorm_bwd")
        fnb = driver.function(modb, "rmsnorm_bwd_f16")
        ab = [driver.ptr(dy), driver.ptr(x), driver.ptr(w), driver.ptr(r.contiguous()),
              driver.ptr(dx), ctypes.c_int(N)]
        driver.launch(fnb, (rows, 1, 1), (256, 1, 1), ab)
        driver.sync()
        dz = dy.float() * w.float()
        c = (dz * xf).sum(-1, keepdim=True)
        refb = (r * dz - c * r**3 / N * xf).half()
        check("k1b", dx, refb, atol=8e-2)
        msb = timed(lambda: driver.launch(fnb, (rows, 1, 1), (256, 1, 1), ab))
        R["k1b"].update(ms=round(msb, 4))


def t_rope():
    rows, heads, D = 2048, 28, 128
    half = D // 2
    g = torch.Generator(device="cuda").manual_seed(2)
    x = torch.randn(rows, heads, D, device="cuda", dtype=torch.float16, generator=g)
    y = torch.empty_like(x)
    pos = torch.arange(rows, device="cuda", dtype=torch.float32)
    inv = 1.0 / (1_000_000.0 ** (torch.arange(0, half, 2, device="cuda", dtype=torch.float32) / D))
    ang = torch.outer(pos, inv)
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
    x1, x2 = xh[..., :half], xh[..., half:]
    ref = torch.cat([x1 * cos[:, None, :] - x2 * sin[:, None, :],
                     x2 * cos[:, None, :] + x1 * sin[:, None, :]], dim=-1).half()
    check("k2", y, ref)
    ms = timed(lambda: driver.launch(fn, grid, (256, 1, 1), args))
    R["k2"].update(ms=round(ms, 4), gbps=round(2 * rows * heads * D * 2 / ms / 1e6, 1))


def t_swiglu():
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
    check("k3", y, ref, atol=8e-2)
    ms = timed(lambda: driver.launch(fn, grid, (256, 1, 1), args))
    R["k3"].update(ms=round(ms, 4), gbps=round(3 * n * 2 / ms / 1e6, 1))


def t_ce():
    rows, V = 512, 152064
    g = torch.Generator(device="cuda").manual_seed(4)
    logits = (torch.randn(rows, V, device="cuda", generator=g) * 3).half()
    labels = torch.randint(0, V, (rows,), device="cuda", generator=g)
    lse = torch.empty(rows, device="cuda", dtype=torch.float32)
    loss = torch.empty(rows, device="cuda", dtype=torch.float32)
    mod = driver.load("ce")
    fn = driver.function(mod, "ce_fwd_f16")
    args = [driver.ptr(logits), driver.ptr(labels), driver.ptr(lse), driver.ptr(loss), ctypes.c_int(V)]
    driver.launch(fn, (rows, 1, 1), (256, 1, 1), args)
    driver.sync()
    ref = torch.nn.functional.cross_entropy(logits.float(), labels, reduction="none")
    err = float((loss - ref).abs().max())
    R["k4"] = {"max_abs_err": err, "ok": err < 5e-3}
    print(f"[k4] max_abs_err={err:.6f}", flush=True)
    ms = timed(lambda: driver.launch(fn, (rows, 1, 1), (256, 1, 1), args), iters=30)
    R["k4"].update(ms=round(ms, 4), gbps=round(rows * V * 2 / ms / 1e6, 1))


TESTS = {"k1": t_rmsnorm, "k1b": t_rmsnorm, "k2": t_rope, "k3": t_swiglu, "k4": t_ce}


def main():
    torch.cuda.init()
    R["env"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "cc": torch.cuda.get_device_capability(0),
                "sms": torch.cuda.get_device_properties(0).multi_processor_count}
    pkgs = {}
    for name in ["bitsandbytes", "transformers", "peft", "accelerate", "triton",
                 "xformers", "flash_attn", "ninja"]:
        try:
            m = __import__(name)
            pkgs[name] = getattr(m, "__version__", "ok")
        except Exception as e:
            pkgs[name] = f"MISSING:{type(e).__name__}"
    R["packages"] = pkgs
    R["nvcc"] = os.popen("which nvcc && nvcc --version | tail -1").read().strip()
    R["smi"] = os.popen("nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader").read().strip()
    print("ENV", R["env"], "\nPKGS", pkgs, "\nNVCC", R["nvcc"], "\nSMI", R["smi"], flush=True)
    for name, fn in TESTS.items():
        if not want(name):
            continue
        if name == "k1b" and want("k1"):
            continue  # k1 test already ran k1b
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
