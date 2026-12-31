#!/usr/bin/env python3
"""Generate text from an Atlas checkpoint.

Examples:
  python generate.py --checkpoint checkpoints/atlas-10m/latest.pt \
      --prompt "Atlas is"
  python generate.py --checkpoint latest.pt --tokenizer tokenizer.json \
      --prompt "The model" --max-new-tokens 200 --temperature 0.7

The tokenizer must match the one the checkpoint was trained with; the
checkpoint records it and this script refuses a silent mismatch.
Requires PyTorch (Kaggle/Colab, or any machine with torch installed).
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas_model import load_checkpoint  # noqa: E402
from atlas_tokenizer import load_tokenizer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text from Atlas.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", default=None, help="BPE tokenizer JSON path")
    p.add_argument("--prompt", default="Atlas is")
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    model, step, extra = load_checkpoint(args.checkpoint, device=args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    trained_with = extra.get("tokenizer")
    if trained_with and trained_with != tokenizer.name:
        raise SystemExit(
            f"tokenizer mismatch: checkpoint was trained with "
            f"'{trained_with}', you passed '{tokenizer.name}'. "
            f"Pass the matching --tokenizer file."
        )
    if tokenizer.vocab_size > model.config.vocab_size:
        raise SystemExit(
            f"tokenizer vocab {tokenizer.vocab_size} exceeds model vocab "
            f"{model.config.vocab_size} -- wrong tokenizer for this checkpoint."
        )

    ids = tokenizer.encode(args.prompt) or [32]  # space, if prompt empty
    idx = torch.tensor([ids], dtype=torch.long, device=args.device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
    )
    print(f"[checkpoint step {step}, preset {extra.get('preset', '?')}]")
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
