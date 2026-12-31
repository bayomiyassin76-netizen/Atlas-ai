#!/usr/bin/env python3
"""Atlas tokenizer: byte-level BPE when available, raw bytes otherwise.

Two modes, both fully owned (trained only on Atlas's own licence-clean
corpus, never borrowed from another model):

1. Byte-level BPE via the Hugging Face `tokenizers` library, trained on
   the Atlas corpus and saved as a JSON file that travels with the
   checkpoint. This is the mode for real runs (vocab 8192 / 16384 / ...).
2. Raw byte fallback (vocab 256, one token per UTF-8 byte). Zero
   dependencies, works anywhere, fine for smoke runs. Slower per word,
   but it can never hit an unknown token.

The checkpoint records which mode produced it (see train.py `extra`), and
generate.py refuses to mix them up silently.
"""
from __future__ import annotations

import os


class ByteTokenizer:
    """One token per UTF-8 byte. vocab_size is always 256."""

    name = "byte"
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(int(i) % 256 for i in ids).decode("utf-8", errors="replace")


class BPETokenizer:
    """Byte-level BPE trained on the Atlas corpus (tokenizers library)."""

    name = "bpe"

    def __init__(self, path: str) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - depends on runtime
            raise RuntimeError(
                "BPE tokenizer file given but the `tokenizers` package is "
                "not installed. On Kaggle/Colab it is preinstalled; "
                "elsewhere: pip install tokenizers"
            ) from exc
        self._tok = Tokenizer.from_file(path)
        self.path = path
        self.vocab_size = self._tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode([int(i) for i in ids])


def train_bpe(texts, vocab_size: int, out_path: str) -> BPETokenizer:
    """Train a byte-level BPE tokenizer on an iterable of texts.

    Train this once per corpus on CPU (free), save the JSON next to the
    checkpoints, and reuse it for every relay leg. Changing the tokenizer
    mid-run invalidates the embedding matrix, so it is part of the model.
    """
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:  # pragma: no cover - depends on runtime
        raise RuntimeError(
            "`tokenizers` package needed to train BPE; it is preinstalled "
            "on Kaggle/Colab. Elsewhere: pip install tokenizers"
        ) from exc

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>"],
    )
    tok.train_from_iterator(texts, trainer=trainer)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tok.save(out_path)
    return BPETokenizer(out_path)


def load_tokenizer(path: str | None):
    """BPE tokenizer if a file is given, byte fallback otherwise."""
    if path:
        return BPETokenizer(path)
    return ByteTokenizer()
