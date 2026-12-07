#!/usr/bin/env python3
"""Download a HF snapshot without torch. Default: Qwen2.5-7B-Instruct (~15 GB)."""
import argparse
import os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--dir", default="models")
    a = ap.parse_args()
    dst = os.path.join(a.dir, a.model.split("/")[-1])
    os.makedirs(dst, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("pip install huggingface_hub")
    p = snapshot_download(a.model, local_dir=dst,
                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
    print(p)


if __name__ == "__main__":
    main()
