#!/usr/bin/env python3
"""Atlas AI core model: decoder-only transformer written from scratch.

Original architecture code for Yassin's Atlas AI project. The model is
trained from random initialization only -- no pretrained weights are ever
loaded into it. Checkpoints carry model + optimizer + step + config so a
free GPU session (Kaggle, then Colab, then Kaggle again) can pick up
exactly where the previous one stopped: the checkpoint relay.

Requires PyTorch (preinstalled on Kaggle and Colab free runtimes).
This file is not run on the Muse VM, where torch is not installed;
core/smoke_numpy.py is the local proof of the save/resume logic.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AtlasConfig:
    """Hyperparameters for one Atlas model size."""

    vocab_size: int = 8192
    block_size: int = 512        # max context length in tokens
    n_layer: int = 6
    n_head: int = 5
    n_embd: int = 320
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must divide evenly by "
                f"n_head ({self.n_head})"
            )


# Model ladder. Sizes are honest approximations of the names; use
# estimate_parameters() for the exact count of any preset.
PRESETS: dict[str, AtlasConfig] = {
    # ~10.2M params. Smoke / first relay proof, then basic English.
    "atlas-10m": AtlasConfig(
        vocab_size=8192, block_size=512, n_layer=6, n_head=5, n_embd=320
    ),
    # ~49.9M params. First real run once the 10M relay is proven.
    "atlas-50m": AtlasConfig(
        vocab_size=16384, block_size=1024, n_layer=10, n_head=9, n_embd=576
    ),
    # ~122.7M params.
    "atlas-125m": AtlasConfig(
        vocab_size=16384, block_size=1024, n_layer=12, n_head=12, n_embd=864
    ),
    # ~353.7M params. Months of free quota; do not start here.
    "atlas-350m": AtlasConfig(
        vocab_size=49152, block_size=1024, n_layer=24, n_head=16, n_embd=1024
    ),
    # Tiny config for --smoke runs on CPU. Not a real Atlas size.
    "atlas-smoke": AtlasConfig(
        vocab_size=256, block_size=128, n_layer=2, n_head=2, n_embd=64
    ),
}


def estimate_parameters(config: AtlasConfig) -> int:
    """Exact parameter count for a config, without building the model.

    Mirrors the modules below: token + position embeddings, per-layer
    attention (fused QKV + output proj) and MLP (4x hidden), LayerNorms,
    and a tied output head (no extra parameters).
    """
    d, v, t, layers = (
        config.n_embd,
        config.vocab_size,
        config.block_size,
        config.n_layer,
    )
    b = 1 if config.bias else 0
    embeddings = v * d + t * d
    per_layer = (
        2 * d                       # ln_1 weight + bias
        + (d * 3 * d + b * 3 * d)   # fused QKV projection
        + (d * d + b * d)           # attention output projection
        + 2 * d                     # ln_2 weight + bias
        + (d * 4 * d + b * 4 * d)   # MLP up projection
        + (4 * d * d + b * d)       # MLP down projection
    )
    final_ln = 2 * d
    return embeddings + layers * per_layer + final_ln


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters of a built model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: AtlasConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        # Causal mask, registered as a buffer so it moves with .to(device).
        self.register_buffer(
            "bias_mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, embd = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # (batch, seq, embd) -> (batch, head, seq, head_dim)
        q = q.view(batch, seq, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq, self.n_head, self.head_dim).transpose(1, 2)

        if hasattr(F, "scaled_dot_product_attention"):
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
        else:  # older torch fallback, explicit masked attention
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            att = att.masked_fill(self.bias_mask[:, :, :seq, :seq] == 0, float("-inf"))
            att = self.attn_dropout(F.softmax(att, dim=-1))
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(batch, seq, embd)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config: AtlasConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, config: AtlasConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class AtlasLM(nn.Module):
    """Atlas decoder-only language model, random initialization."""

    def __init__(self, config: AtlasConfig) -> None:
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList(Block(config) for _ in range(config.n_layer)),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying: output head shares the token embedding matrix.
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # Scale residual projections down with depth (GPT-2 style) so deep
        # stacks start stable.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq = idx.shape
        if seq > self.config.block_size:
            raise ValueError(
                f"sequence length {seq} exceeds block_size "
                f"{self.config.block_size}"
            )
        positions = torch.arange(seq, device=idx.device)
        x = self.transformer.drop(
            self.transformer.wte(idx) + self.transformer.wpe(positions)
        )
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
    ) -> torch.Tensor:
        """Autoregressive sampling. idx is (batch, seq) token ids."""
        self.eval()
        for _ in range(max_new_tokens):
            window = idx[:, -self.config.block_size :]
            logits, _ = self(window)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# ---------------------------------------------------------------------------
# Checkpoints: the relay baton. Always save model + optimizer + step +
# config together, atomically (write temp file, then rename), so a session
# killed mid-save can never corrupt the last good checkpoint.
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str,
    model: AtlasLM,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    extra: dict | None = None,
) -> str:
    """Atomically save a full training checkpoint. Returns the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "format": "atlas-checkpoint-v1",
        "config": asdict(model.config),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": int(step),
        "extra": extra or {},
    }
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)  # atomic on the same filesystem
    return path


def load_checkpoint(
    path: str,
    device: str | torch.device = "cpu",
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[AtlasLM, int, dict]:
    """Load a checkpoint, rebuilding the model from its saved config.

    Returns (model, step, extra). If an optimizer is passed and the
    checkpoint holds optimizer state, it is restored too, so training
    resumes with momentum intact instead of restarting cold.
    """
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != "atlas-checkpoint-v1":
        raise ValueError(f"{path} is not an atlas-checkpoint-v1 file")
    config = AtlasConfig(**payload["config"])
    model = AtlasLM(config)
    model.load_state_dict(payload["model"])
    model.to(device)
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
    return model, int(payload["step"]), payload.get("extra", {})


if __name__ == "__main__":
    for name, cfg in PRESETS.items():
        print(f"{name:12} {estimate_parameters(cfg) / 1e6:7.2f}M params  {cfg}")
