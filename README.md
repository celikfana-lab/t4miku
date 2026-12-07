# t4miku

Hand-written CUDA C / inline PTX kernels for **7B QLoRA fine-tuning on Tesla T4
(sm_75)**, with a ctypes CUDA-driver loader instead of a C++/torch extension.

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
kernels/            CUDA C (+ inline PTX) kernels, extern "C" entry points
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

## Status

- K1 RMSNorm fwd, K1b bwd, K2 RoPE, K3 SwiGLU, K4 fused CE: compiled, awaiting
  GPU parity run.
- Next: fused NF4 dequant+MMA GEMM with block-wise fp16 accumulation (2x tensor
  rate), LoRA+epilogue fusion, chunked lm_head/CE.
