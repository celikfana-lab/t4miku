# T4-Miku: max-speed 7B LoRA fine-tuning on Tesla T4 (sm_75)

A hand-written CUDA/PTX + C training stack for 4-bit QLoRA of 7B-class LLMs on
1-2x Tesla T4, stealing the good ideas from Unsloth and FlashAttention and
tuning them for Turing specifically.

## Ground truth (recon 2026-12-07)

| Thing | State |
|---|---|
| Local GPU | none (Intel Iris Xe). No torch, no nvcc locally |
| GPU work | Kaggle kernels (`kaggle` CLI 2.2.5, auth OK, has T4 + T4x2 shapes) |
| unsloth repo | current main, kernels are **Triton** (`unsloth/kernels/*.py`) |
| flash-attention repo | current main, **requires sm80+** (`FLASH_UNSUPPORTED_ARCH` for < 8.0) |
| training data | `.../ai_train/nonsense_lora.jsonl`, 700 instruction/output pairs, 256 KB |
| Kaggle budget | ~30 GPU h/week, 12 h/session, 16 GB per T4, 29 GB RAM, ~20 GB disk |

Consequences:
- FA2 CUDA cannot be used or even compiled for T4. It is a *reference* for the
  online-softmax algorithm only.
- Every kernel must be ours or Triton. We write CUDA C++ with inline PTX mma.
- Kernels are smoke-tested + benchmarked on Kaggle (push -> poll -> output).

## Hardware facts that drive every decision (TU104 / T4, sm_75)

- 40 SMs, 2560 FP32 lanes, 320 tensor cores; 16 GB GDDR6, ~320 GB/s.
- Tensor cores: **`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`**.
  VERIFIED with ptxas: `m16n8k16` is rejected for sm_75 ("requires sm_80").
  Turing also has legacy `m8n8k4`. **No** bf16, **no** TF32, **no** `cp.async`,
  **no** TMA, **no** WGMMA.
- 64 KB shared mem / block (96 KB unified L1/smem / SM), 6 MB L2.
- Peak: 512 FMA/clk/SM = 1024 FLOP/clk/SM. T4 40 SM @1.59 GHz:
  **65 TFLOPS with fp16 accumulate, ~32.6 TFLOPS with fp32 accumulate.**
  Training needs fp32 acc -> the honest roofline is 32.6 TFLOPS.
  (LoRA bwd is ~1x fwd: no dW for frozen weights -> ~4*N*T FLOPs per token.)
- 2x T4 is PCIe-only (no NVLink). DDP is still viable because **only LoRA grads
  (~0.1-1% of params, tens of MB) need allreduce**, not the 4-bit base.

## What we steal, and from where

**From Unsloth** (algorithms only, rewritten in CUDA):
1. Chunked/fused cross-entropy — never materialize `[B*T, 152064]` logits
   (that's ~600 MB fp16 at T=2048 and the #1 OOM cause on 16 GB).
2. Fused RMSNorm (+ residual add), fused RoPE, fused SwiGLU.
3. LoRA SGMV "shrink/grow" (originally Punica): `A @ x` then `B @ h`,
   batched over adapters, no padding waste.
4. 4-bit NF4 gemv/gemm dequant-on-the-fly; grad checkpointing offload.
5. Token packing + loss masking (attention is quadratic, padding is 2x waste).

**From FlashAttention**:
1. Online softmax (running max + rescaled accumulator), one pass over K/V.
2. Causal masking by tile (skip fully-masked blocks, handle diagonal block).
3. GQA: pack 4-8 query heads per KV head into the same tile.
4. Swizzled smem layouts + `ldmatrix` to feed mma without bank conflicts.
5. (Not portable to Turing: warp specialization, cp.async pipeline, TMA.)

**Turing-specific wins nobody ships**:
- Register-staged double buffering replacing `cp.async`: `ld.global.nc.L2::128B`
  into 4x `float4` per thread, `st.shared`, `ldmatrix.x4`, ping-pong.
- 64 KB smem budget: KV tiles of 64x128 fp16 fit exactly; 2 blocks/SM.
- `L2::persisting` access window on the KV cache / LoRA weights (6 MB L2).
- fp16 master weights for LoRA with fp32 grad accumulation (avoids bf16).
- Persistent-CTA GEMM epilogue to fuse bias/residual/next-op.
- Loss scaling only where needed: fp32 CE logsumexp, fp16 matmuls.

## Kernel roadmap

| ID | Kernel | Bound | Est. win vs baseline | Status |
|----|--------|-------|----------------------|--------|
| K1 | fused RMSNorm(+residual) | HBM | 1.5-2x on that op | todo |
| K2 | fused RoPE (GPT-NeoX, hd=128) | HBM | 1.5-2x | todo |
| K3 | fused SwiGLU | HBM | 1.3-1.6x | todo |
| K4 | chunked online CE + z-loss | HBM/avoid OOM | removes 600 MB spike | todo |
| K5 | LoRA SGMV shrink/grow | HBM/latency | 2-3x vs PEFT path | todo |
| K6a | NF4 dequant -> fp16 (bnb layout) | HBM | done: exact (0.0 err) | done |
| K6b | NF4 dequant+mma fused GEMM | tensor | the hard one, 1.5-2x | todo |
| K7 | FlashAttention-Turing fwd/bwd | tensor | 1.5-2.5x, -50% mem | todo |
| K8 | fused QKV+RoPE, residual+norm epilogue | HBM | 1.2-1.4x | todo |

## Measured on T4 (Colab, sm_75, 2026-12-07)

| kernel | ms | GB/s | max abs err vs numpy fp32 |
|---|---|---|---|
| K1 RMSNorm fwd | 0.484 | 242.7 | 3.9e-3 |
| K1b RMSNorm bwd | 0.834 | ~240 | 3.9e-3 |
| K2 RoPE | 0.125 | 234.1 | 1.9e-3 |
| K3 SwiGLU | 1.880 | 247.6 | 3.9e-3 |
| K4 fused CE | 0.602 | 258.8 | 3.1e-4 |

All memory-bound kernels sit at ~235-259 GB/s = T4 practical HBM ceiling
(~320 GB/s theoretical). They are done; no more tuning will pay here.

Engineering note: hand-written `shfl.sync` inline asm with the `"=r"(u) : "r"(u)`
same-variable form was **miscompiled by nvcc** for the block reduction (shuffle
became a no-op; sums came out 1/32 of true). `__shfl_down_sync` intrinsic is
correct and emits the same SHFL.SYNC. Do not hand-roll it again.

## 4-bit path on Turing (what the docs actually allow)

- `.s4/.u4` mma exists on sm_75: `mma.m8n8k32` sub-byte integer, PTX ISA 6.5+
  (verified in the ISA target table). It is **s32 accumulate + satfinite**,
  i.e. an inference op: it cannot produce the fp32 gradients LoRA needs, and
  per-block scales would have to be applied outside the MMA anyway.
- So QLoRA on T4 = **4-bit storage, fp16 compute**. The optimization target is
  the dequant->mma path, not int4 tensor cores:
  1. nibble split via `prmt`/`lop3` (2 weights per byte),
  2. NF4 LUT in registers, fetched with `shfl.idx` by nibble index (bnb's trick),
  3. scale by absmax (double-quant: codebook lookup + per-256-block offset),
  4. pack to half2 in smem, feed `ldmatrix` + `mma.m16n8k8`.
- Our edge over bitsandbytes' `gemm_4bit_sm75` (which already does 1-4 with fp32
  acc): block-wise **fp16 accumulate** (2x tensor rate) + fused LoRA/epilogue.

## Milestones

- **M0 Probe**: Kaggle env report (torch/cuda/nvcc/smem/L2), hello-CUDA-ext
  compiled for `sm_75`, package inventory, 1x vs 2x T4 shape check.  <- now
- **M1 Baseline**: HF PEFT + bitsandbytes NF4 QLoRA, Qwen2.5-7B, seq 2048,
  measure tok/s, peak mem, loss parity reference. Slow but correct.
- **M2 End-to-end ours**: K1-K5 + trainer + checkpointing; loss curves must
  match M1 within fp16 noise.
- **M3 Attention**: K7 fwd (+bwd), fused QKV/RoPE (K8).
- **M4 Quantized GEMM**: K6, autotuned tile shapes for sm_75.
- **M5 Scale**: 2x T4 DDP (LoRA-only allreduce, bucketed), seq 4096, packing.
- **M6 Results**: honest ablation table vs unsloth/HF on identical hardware.

## Non-goals
- bf16/TF32 paths (hardware absent), Hopper/Ampere features, training from
  scratch, multi-node. 8B Llama-3.1 is possible but 7.6B Qwen2.5 is the testbed.

## Implementation policy (user directive)

- **Hot loops in inline PTX/asm**: `mma.sync`, `ldmatrix`, `shfl.sync` reductions,
  `rsqrt.approx`, `cvt.rn.f16x2.f32`, `ld.global.nc` + L2 hints, the attention
  online-softmax rescale, NF4 nibble unpack.
- **Cold code in plain CUDA C**: grid mapping, epilogues, masking, indexing.
- **No C++**: kernels are `.cu` C files with `extern "C"` entry points; no
  pybind11, no torch C++ extension, no templates/classes/STL.
- **No runtime compiler**: kernels are precompiled offline to `sm_75.cubin` and
  loaded through the CUDA driver API from Python `ctypes` (`src/t4lora/driver.py`).
  Tensors cross the boundary as raw `data_ptr()` integers.
- Local toolchain (no GPU needed): `clang++ --cuda-device-only` -> PTX ->
  `ptxas -v` -> cubin. ptxas reports registers/spills; the same .cu compiles on
  Kaggle with nvcc if ever needed.

## Kaggle workflow

```bash
scripts/kaggle_run.sh kaggle/probe      # push, poll, download output/
```
Each kernel dir = `kernel-metadata.json` + a `.py`. Outputs land in
`<dir>/out/` (logs + JSON reports). Kernels are private by default.
