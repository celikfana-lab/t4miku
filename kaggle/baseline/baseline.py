"""M1 baseline: HF PEFT + bitsandbytes NF4 QLoRA on Qwen2.5-7B, Tesla T4.

Measures tokens/s, step time and peak memory on synthetic token ids so the
number is pure training throughput (no tokenizer/dataloader noise). This is the
reference our own kernels must beat, and the loss curve our trainer must match.

Env knobs are read from env vars to keep the file Kaggle-friendly:
  T4_MODEL, T4_SEQ, T4_MICRO_BS, T4_ACCUM, T4_STEPS, T4_LORA_R
"""
import json
import os
import time

import torch

MODEL = os.environ.get("T4_MODEL", "Qwen/Qwen2.5-7B-Instruct")
SEQ = int(os.environ.get("T4_SEQ", "2048"))
MICRO_BS = int(os.environ.get("T4_MICRO_BS", "2"))
ACCUM = int(os.environ.get("T4_ACCUM", "4"))
STEPS = int(os.environ.get("T4_STEPS", "10"))
WARMUP = int(os.environ.get("T4_WARMUP", "3"))
LORA_R = int(os.environ.get("T4_LORA_R", "16"))
OUT = os.environ.get("T4_OUT", "/kaggle/working/baseline.json")
CACHE = os.environ.get("T4_CACHE", "/kaggle/temp/hf")

report = {"model": MODEL, "seq": SEQ, "micro_bs": MICRO_BS, "accum": ACCUM,
          "steps": STEPS, "lora_r": LORA_R, "torch": torch.__version__,
          "gpu": torch.cuda.get_device_name(0)}


def log(*a):
    print(*a, flush=True)


def main():
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    try:
        import bitsandbytes  # noqa
    except Exception:
        log("installing bitsandbytes")
        os.system("pip -q install bitsandbytes")
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    report["bnb"] = bnb.__version__
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=CACHE)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb_cfg, device_map={"": 0},
        torch_dtype=torch.float16, cache_dir=CACHE,
    )
    report["load_s"] = round(time.time() - t0, 1)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(
        r=LORA_R, lora_alpha=LORA_R * 2, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.train()
    model.config.use_cache = False

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report["trainable_params"] = n_train
    opt = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad],
                              lr=2e-4, betas=(0.9, 0.999), eps=1e-8,
                              weight_decay=0.0)

    vocab = model.config.vocab_size
    g = torch.Generator(device="cuda").manual_seed(1234)
    x = torch.randint(0, vocab, (MICRO_BS, SEQ), device="cuda", generator=g)
    y = torch.randint(0, vocab, (MICRO_BS, SEQ), device="cuda", generator=g)

    def one_step():
        opt.zero_grad(set_to_none=True)
        for _ in range(ACCUM):
            out = model(input_ids=x, labels=y, use_cache=False)
            (out.loss / ACCUM).backward()
        opt.step()
        return out.loss.detach()

    # warmup on a side stream so allocator/cudnn plans settle
    for _ in range(WARMUP):
        one_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    times, losses = [], []
    ev0.record()
    for _ in range(STEPS):
        t = time.perf_counter()
        loss = one_step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        losses.append(float(loss))
    ev1.record()
    torch.cuda.synchronize()
    total_s = ev0.elapsed_time(ev1) / 1e3

    tokens = STEPS * ACCUM * MICRO_BS * SEQ
    report.update({
        "step_s_median": round(sorted(times)[len(times) // 2], 4),
        "step_s_mean": round(sum(times) / len(times), 4),
        "tokens_per_s": round(tokens / total_s, 1),
        "tokens_per_s_median": round(ACCUM * MICRO_BS * SEQ /
                                     sorted(times)[len(times) // 2], 1),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "loss_first": losses[0], "loss_last": losses[-1],
        "losses": [round(v, 5) for v in losses],
    })
    log(json.dumps(report, indent=1))
    with open(OUT, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
