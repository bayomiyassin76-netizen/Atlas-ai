#!/usr/bin/env python3
"""Atlas AI training loop: one relay leg on a free GPU (Kaggle / Colab).

One invocation = one leg of the checkpoint relay:
  load latest checkpoint if given -> train N steps -> save checkpoint ->
  print eval loss. The next engine (the other free GPU) resumes from the
  saved file. Free quotas are finite, so every leg saves before it ends
  and this script never assumes the session will survive.

Data must be licence-clean (see ../data/DATASET_LICENCES.md). Sources:
  --data PATH [PATH ...]   local .txt files or directories of .txt files
  --hf-dataset NAME        optional Hugging Face dataset (needs `datasets`
                           package; check its licence first, record it)
With neither, a tiny built-in sample text is used -- smoke testing only.

Examples:
  python train.py --smoke
  python train.py --preset atlas-10m --data corpus/ --steps 2000 \
      --out checkpoints/atlas-10m/latest.pt
  python train.py --data corpus/ --steps 2000 \
      --resume checkpoints/atlas-10m/latest.pt \
      --out checkpoints/atlas-10m/latest.pt

Requires PyTorch (preinstalled on Kaggle/Colab). Not run on the Muse VM.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas_model import (  # noqa: E402
    PRESETS,
    AtlasConfig,
    AtlasLM,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)
from atlas_tokenizer import ByteTokenizer, load_tokenizer, train_bpe  # noqa: E402

# Original sample text written for this project (no licence issues).
# Smoke tests only -- a real run needs a real licence-clean corpus.
SAMPLE_TEXT = (
    "Atlas is a small language model trained from nothing. "
    "It learns one checkpoint at a time, on free machines, taking turns. "
    "Every step is saved, so no work is ever lost when a session ends. "
    "The model reads text, guesses the next token, and slowly gets better. "
    "Small models learn simple patterns first: common words, then grammar, "
    "then meaning. Patience is part of the design. "
) * 40


def read_local_texts(paths: list[str]) -> list[str]:
    texts: list[str] = []
    for path in paths:
        files = (
            sorted(glob.glob(os.path.join(path, "**", "*.txt"), recursive=True))
            if os.path.isdir(path)
            else [path]
        )
        for file in files:
            with open(file, encoding="utf-8", errors="replace") as fh:
                texts.append(fh.read())
    if not texts:
        raise SystemExit(f"no .txt data found under: {paths}")
    return texts


def read_hf_texts(name: str, split: str, text_column: str, limit: int) -> list[str]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "--hf-dataset needs the `datasets` package "
            "(preinstalled on Kaggle/Colab; elsewhere: pip install datasets). "
            "Check the dataset licence before using it -- see "
            "data/DATASET_LICENCES.md."
        ) from exc
    ds = load_dataset(name, split=split, streaming=True)
    texts = []
    for row in ds:
        texts.append(row[text_column])
        if limit and len(texts) >= limit:
            break
    return texts


def build_token_stream(texts: list[str], tokenizer) -> torch.Tensor:
    ids: list[int] = []
    for text in texts:
        ids.extend(tokenizer.encode(text))
        ids.append(0)  # document separator (byte 0 / BPE id 0 slot)
    return torch.tensor(ids, dtype=torch.long)


def get_batch(data: torch.Tensor, batch_size: int, block_size: int,
              device: str) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def eval_loss(model: AtlasLM, data: torch.Tensor, batch_size: int,
              block_size: int, device: str, batches: int = 20) -> float:
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, batch_size, block_size, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def lr_at(step: int, warmup: int, total: int, peak: float, floor_ratio: float = 0.1) -> float:
    """Linear warmup, then cosine decay to floor_ratio * peak."""
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    progress = min(1.0, (step - warmup) / max(total - warmup, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (floor_ratio + (1.0 - floor_ratio) * cosine)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Atlas for one relay leg.")
    p.add_argument("--preset", default="atlas-10m", choices=sorted(PRESETS))
    p.add_argument("--data", nargs="*", default=[], help=".txt files/dirs")
    p.add_argument("--hf-dataset", default=None, help="HF dataset name (licence-checked)")
    p.add_argument("--hf-split", default="train")
    p.add_argument("--hf-text-column", default="text")
    p.add_argument("--hf-limit", type=int, default=0, help="max rows, 0 = all")
    p.add_argument("--tokenizer", default=None, help="BPE tokenizer JSON path")
    p.add_argument("--train-tokenizer", action="store_true",
                   help="train BPE on the corpus first (needs --tokenizer path)")
    p.add_argument("--steps", type=int, default=1000, help="steps this leg")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--resume", default=None, help="checkpoint to resume from")
    p.add_argument("--out", default="checkpoints/atlas/latest.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--smoke", action="store_true",
                   help="tiny CPU run on sample text to prove the loop works")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.smoke:
        args.preset = "atlas-smoke"
        args.steps = min(args.steps, 30)
        args.batch_size = 4
        args.eval_every = 10
        args.save_every = 10
        args.warmup = 5
        if args.out == "checkpoints/atlas/latest.pt":
            args.out = "checkpoints/smoke-pytorch/latest.pt"

    # --- data -----------------------------------------------------------
    if args.data:
        texts = read_local_texts(args.data)
        source = f"local:{','.join(args.data)}"
    elif args.hf_dataset:
        texts = read_hf_texts(args.hf_dataset, args.hf_split,
                              args.hf_text_column, args.hf_limit)
        source = f"hf:{args.hf_dataset}"
    else:
        texts = [SAMPLE_TEXT]
        source = "built-in-sample (SMOKE ONLY, not real training data)"
    print(f"data source: {source}  ({sum(len(t) for t in texts):,} chars)")

    # --- tokenizer --------------------------------------------------------
    if args.train_tokenizer:
        if not args.tokenizer:
            raise SystemExit("--train-tokenizer needs --tokenizer PATH to save to")
        vocab = PRESETS[args.preset].vocab_size
        tokenizer = train_bpe(texts, vocab, args.tokenizer)
        print(f"trained BPE tokenizer vocab={tokenizer.vocab_size} -> {args.tokenizer}")
    else:
        tokenizer = load_tokenizer(args.tokenizer)
    print(f"tokenizer: {tokenizer.name} vocab={tokenizer.vocab_size}")

    stream = build_token_stream(texts, tokenizer)
    split = int(0.99 * len(stream))
    train_data, val_data = stream[:split], stream[split:]
    if len(val_data) < 200:  # tiny corpus: validate on the tail anyway
        val_data = stream[-max(len(stream) // 10, 2):]
    print(f"tokens: {len(stream):,} total, {len(train_data):,} train")

    # --- model + optimizer (fresh or resumed) -----------------------------
    device = args.device
    if args.resume and os.path.exists(args.resume):
        # Build optimizer after loading so its state can be restored.
        model, start_step, extra = load_checkpoint(args.resume, device=device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
        )
        _, _, _ = load_checkpoint(args.resume, device=device, optimizer=optimizer)
        print(f"resumed {args.resume} at step {start_step} "
              f"(previous leg: {extra.get('source', 'unknown')})")
        if extra.get("tokenizer") and extra["tokenizer"] != tokenizer.name:
            raise SystemExit(
                f"tokenizer mismatch: checkpoint used '{extra['tokenizer']}', "
                f"this run has '{tokenizer.name}'. Refusing to corrupt the model."
            )
    else:
        if args.resume:
            print(f"resume path {args.resume} not found -- starting fresh "
                  f"(step 0). This is normal for the very first leg.")
        config = AtlasConfig(**vars(PRESETS[args.preset]))
        if isinstance(tokenizer, ByteTokenizer):
            config.vocab_size = tokenizer.vocab_size
        elif tokenizer.vocab_size != config.vocab_size:
            config.vocab_size = tokenizer.vocab_size
        model = AtlasLM(config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
        )
        start_step = 0

    model.train()
    block = model.config.block_size
    print(f"model: {count_parameters(model) / 1e6:.2f}M params on {device}, "
          f"block={block}, batch={args.batch_size}")
    if device == "cpu" and not args.smoke:
        print("WARNING: training on CPU. Real legs belong on the free "
              "Kaggle/Colab T4 -- CPU is for smoke tests only.")

    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total_steps = start_step + args.steps
    started = time.time()

    def checkpoint(step: int) -> None:
        save_checkpoint(
            args.out, model, optimizer, step,
            extra={"tokenizer": tokenizer.name, "source": source,
                   "preset": args.preset},
        )
        print(f"  checkpoint saved -> {args.out} (step {step})")

    # --- training loop ------------------------------------------------------
    for step in range(start_step, total_steps):
        lr = lr_at(step, args.warmup, total_steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, args.batch_size, block, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=use_amp):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        done = step + 1
        if done % 50 == 0 or done == total_steps:
            elapsed = time.time() - started
            print(f"step {done}/{total_steps} loss {loss.item():.4f} "
                  f"lr {lr:.2e} ({elapsed:.0f}s this leg)")
        if done % args.eval_every == 0 or done == total_steps:
            print(f"  eval loss @ step {done}: "
                  f"{eval_loss(model, val_data, args.batch_size, block, device):.4f}")
        if done % args.save_every == 0:
            checkpoint(done)

    checkpoint(total_steps)  # always save at leg end, whatever happens next
    final_eval = eval_loss(model, val_data, args.batch_size, block, device)
    print(f"LEG DONE: step {total_steps}, eval loss {final_eval:.4f}, "
          f"checkpoint {args.out}")
    print("Next leg: upload/copy this checkpoint to the other engine and "
          "resume from it. Log quota + checkpoint in the manager.")


if __name__ == "__main__":
    main()
