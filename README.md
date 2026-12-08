# t4miku

Hand-written **PTX and plain C** kernels for **7B QLoRA fine-tuning on Tesla T4
(sm_75)**, with a ctypes CUDA-driver loader instead of a C++/torch extension.

The shipped kernels are raw `.ptx` text assembled by `ptxas`. There is no CUDA
C++ anywhere in the path: no nvcc, no lambdas, no templates, no torch.

## Why T4 is special (and painful)

Verified against ptxas + the Turing whitepaper:

| Thing | Reality on sm_75 |
|---|---|
| Tensor-core MMA shape | `mma.sync.aligned.m16n8k8` only. `m16n8k16` is sm_80+ |
| fp16x2 convert | `cvt.rn.f16x2.f32` is sm_80+; Turing needs 2x `cvt.rn.f16.f32` + `mov.b32` |
| Async copy / TMA / WGMMA | absent |
| Peak | 65 TFLOPS *fp16-accumulate*; **32.6 TFLOPS fp32-accumulate** |
| SM | 40 SMs, 64 KB smem/block, 6 MB L2, 256 KB regfile/SM |

So every Ampere tutorial needs re-deriving, and the honest training roofline is
~32.6 TFLOPS (or 65 with blocked fp16 accumulation).

## Layout

```
ptx/                hand-written PTX kernels -> ptxas -> build/*.cubin  (SHIPPED)
c/                  plain-C reference implementations -> build/c_ref/  (parity only)
src/t4lora/         driver.py: ctypes CUDA driver API (ctx, memcpy, launch, Buffer)
tools/              build scripts (clang->ptxas locally, nvcc on any CUDA box)
tests/workbench.py  parity vs numpy + bandwidth, writes workbench.json
scripts/            Kaggle helpers (push kernel, poll, fetch output)
kaggle/             kernel-metadata + runners per experiment
PLAN.md             full roadmap and findings
```

Dependencies for `./run.sh`: `nvcc`, `python3`, `numpy`. That's it.

No C++, no pybind11, no `torch.utils.cpp_extension`, and **no torch anywhere in
the kernel path**. Kernels are compiled to `sm_75.cubin`, uploaded with
`cuMemcpyHtoD`, and launched through `cuLaunchKernel`; numpy is only used as the
reference implementation in the workbench. torch appears only later, when a
trainer wraps the kernels.

## C, and raw PTX (no CUDA C++, no nvcc in the kernel path)

There are two implementations of every kernel, and they are meant to be diffed
against each other rather than trusted:

| dir | what | built by | shipped? |
|-----|------|----------|----------|
| `ptx/` | hand-written PTX text, `.visible .entry` | `tools/build_ptx.sh` (ptxas only) | **yes** |
| `c/` | plain-C reference, valid in the C subset of CUDA C | `tools/build_nvcc.sh` or `tools/build_c.sh` | no |

`c/` is **C**, not C++: no lambdas, no `auto`, no templates, no classes, no
operator overloading, no references. `extern "C"` is wrapped in `#ifdef
__cplusplus` so the same file is legal C and still yields unmangled entry
points when a CUDA compiler forces C++ mode on it.

`ptx/` is assembled by `ptxas` directly. No `nvcc`, no `clang`, no CUDA C is
involved. `run.sh` uses this path.

### Where PTX actually pays, and where it doesn't

Being straight about this, because "write it all in PTX" would be the wrong
engineering call if taken literally:

* **`ptx/gemm_nf4.ptx`** -- PTX is structurally required here. Turing needs
  `ldmatrix.m8n8.x4.shared.b16` (PTX ISA: *requires sm_75 or higher*, and it
  has **no C intrinsic at all**) plus `mma.m16n8k8` (the widest fp32-accumulate
  shape on sm_75; `m16n8k16` is sm_80+, and `wmma` only exposes m16n16k16).
  The generated PTX contains **zero `ld.shared`** -- every shared-memory read
  goes through `ldmatrix`. 61 registers, 0 spills, 20 KB smem.
* **`ptx/rmsnorm_fwd.ptx`** -- the pattern for an elementwise kernel. It is
  also the honest counterexample: 4 FLOP/byte against 243 GB/s of a 320 GB/s
  memory system means the DRAM controller is the wall, so PTX here buys ~0.
  It exists to keep the reduction/`rsqrt.approx`/f16x2-pack idiom in one place.

### Remaining work

`ptx/` currently covers the GEMM (the hot part) and RMSNorm forward. The other
five elementwise kernels still ship from `c/` and are mechanical to convert;
they are bandwidth-bound, so the conversion is about consistency, not speed.

## Run

```bash
./run.sh              # detect arch, build, run workbench
./run.sh sm_75        # force T4
```

On Colab (T4):

```python
!git clone https://github.com/celikfana-lab/t4miku
%cd t4miku
!./run.sh
```

On Kaggle: `kaggle/workbench/bootstrap.py` clones this repo at run time, builds
for sm_75 and runs the workbench (no dataset versioning needed).

**Kaggle batch GPU is not a usable path in practice.** Measured: six separate
pushes (including a CPU-only hello-world with `enable_gpu: false`) sat in
`QUEUED` for 57-69 minutes without ever being dispatched. Colab is the working
GPU here. `scripts/kaggle_run.sh` is kept because it is correct, and it now
fails fast instead of hanging -- every remote call is wrapped in `timeout`, the
deadline is re-checked after each poll, and six consecutive unparseable
statuses abort with exit 3. It previously survived a DNS outage by spinning
for ~18 hours.

## Status

- K1 RMSNorm fwd, K1b bwd, K2 RoPE, K3 SwiGLU, K4 fused CE: compiled, awaiting
  GPU parity run.
- Next: fused NF4 dequant+MMA GEMM with block-wise fp16 accumulation (2x tensor
  rate), LoRA+epilogue fusion, chunked lm_head/CE.
