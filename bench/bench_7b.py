"""7B QLoRA throughput: identical protocol for Unsloth vs plain HF PEFT+bnb.

Protocol pinned to Unsloth's published T4 benchmark so the numbers compare:
bsz=2, grad_accum=4, seq=2048, 60 timed steps, rank 16, all linear layers,
gradient checkpointing on, adamw_8bit, fp16.

  BENCH_MODE=unsloth  (default)  |  BENCH_MODE=hf
"""
import json
import os
import time

import torch

MODE = os.environ.get("BENCH_MODE", "unsloth")
MODEL = os.environ.get("BENCH_MODEL", "")
BS = int(os.environ.get("BENCH_BS", "2"))
GA = int(os.environ.get("BENCH_GA", "4"))
SEQ = int(os.environ.get("BENCH_SEQ", "2048"))
STEPS = int(os.environ.get("BENCH_STEPS", "60"))
WARMUP = int(os.environ.get("BENCH_WARMUP", "3"))
R = int(os.environ.get("BENCH_R", "16"))

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_unsloth():
    from unsloth import FastLanguageModel
    mid = MODEL or "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
    model, tok = FastLanguageModel.from_pretrained(
        mid, max_seq_length=SEQ, dtype=None, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=R, target_modules=TARGETS, lora_alpha=R * 2, lora_dropout=0,
        bias="none", use_gradient_checkpointing="unsloth",
        random_state=3407, max_seq_length=SEQ)
    return model, mid


def build_hf():
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    mid = MODEL or "Qwen/Qwen2.5-7B-Instruct"
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(mid, quantization_config=cfg,
                                                 device_map={"": 0}, torch_dtype=torch.float16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=R, lora_alpha=R * 2, lora_dropout=0, bias="none", task_type="CAUSAL_LM",
        target_modules=TARGETS))
    return model, mid


def main():
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    t0 = time.time()
    model, mid = (build_unsloth() if MODE == "unsloth" else build_hf())
    load_s = time.time() - t0
    model.train()
    if hasattr(model, "config"):
        model.config.use_cache = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = [p for p in model.parameters() if p.requires_grad]
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(params, lr=2e-4, betas=(0.9, 0.999), eps=1e-8)

    vocab = model.config.vocab_size
    g = torch.Generator(device="cuda").manual_seed(1234)
    x = torch.randint(0, vocab, (BS, SEQ), device="cuda", generator=g)
    y = torch.randint(0, vocab, (BS, SEQ), device="cuda", generator=g)

    def step():
        opt.zero_grad(set_to_none=True)
        for _ in range(GA):
            out = model(input_ids=x, labels=y, use_cache=False)
            (out.loss / GA).backward()
        opt.step()
        return float(out.loss.detach())

    for _ in range(WARMUP):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    losses = []
    ev0.record()
    for _ in range(STEPS):
        losses.append(step())
    ev1.record()
    torch.cuda.synchronize()
    total = ev0.elapsed_time(ev1) / 1e3
    tokens = STEPS * GA * BS * SEQ
    rep = {"mode": MODE, "model": mid, "load_s": round(load_s, 1),
           "tokens": tokens, "seconds": round(total, 1),
           "tokens_per_s": round(tokens / total, 1),
           "step_s": round(total / STEPS, 3),
           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
           "trainable_params": trainable,
           "loss_first": losses[0], "loss_last": losses[-1],
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    print(json.dumps(rep, indent=1))
    with open(f"/kaggle/working/bench_{MODE}.json" if os.path.isdir("/kaggle/working")
              else f"bench_{MODE}.json", "w") as f:
        json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main()
