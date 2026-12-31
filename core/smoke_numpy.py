#!/usr/bin/env python3
"""Atlas relay proof that runs anywhere: tiny transformer, numpy only.

WHY THIS EXISTS: torch is not installed on the Muse VM, and real Atlas
training happens on the free Kaggle/Colab T4s with core/train.py. This
script proves the part that must never break -- train a few steps, save a
checkpoint atomically, exit, resume from that exact checkpoint in a new
process, keep training with optimizer state intact, generate text --
using a miniature character-level transformer and a hand-written
reverse-mode autograd engine. No torch, no downloads, no GPU.

It is a proof of the save/resume relay logic, NOT Atlas training. The
model here is ~30k parameters learning a paragraph; Atlas-10M on Kaggle
is the real thing.

Usage:
  python3 core/smoke_numpy.py --fresh --steps 80   # leg 1: fresh train
  python3 core/smoke_numpy.py --steps 40           # leg 2: resumes
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

# ---------------------------------------------------------------------------
# Tiny reverse-mode autograd over numpy arrays (enough ops for a transformer)
# ---------------------------------------------------------------------------

def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Sum a broadcast gradient back down to the operand's shape."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    def __init__(self, data, _children=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_children)

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)

        out._backward = _backward
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.data.shape)

        out._backward = _backward
        return out

    __rmul__ = __mul__

    def __matmul__(self, other):
        out = Tensor(self.data @ other.data, (self, other))

        def _backward():
            self.grad += out.grad @ np.swapaxes(other.data, -1, -2)
            other.grad += np.swapaxes(self.data, -1, -2) @ out.grad

        out._backward = _backward
        return out

    def transpose(self, axes):
        out = Tensor(np.transpose(self.data, axes), (self,))
        inverse = np.argsort(axes)

        def _backward():
            self.grad += np.transpose(out.grad, inverse)

        out._backward = _backward
        return out

    def reshape(self, shape):
        out = Tensor(self.data.reshape(shape), (self,))

        def _backward():
            self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,))

        def _backward():
            self.grad += out.grad * (1.0 - t * t)

        out._backward = _backward
        return out

    def softmax(self):
        shifted = self.data - self.data.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=-1, keepdims=True)
        out = Tensor(probs, (self,))

        def _backward():
            dot = np.sum(out.grad * probs, axis=-1, keepdims=True)
            self.grad += probs * (out.grad - dot)

        out._backward = _backward
        return out

    def backward(self):
        topo, seen = [], set()

        def build(node):
            if id(node) not in seen:
                seen.add(id(node))
                for child in node._prev:
                    build(child)
                topo.append(node)

        build(self)
        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean cross-entropy over rows; gradient is (softmax - onehot) / N."""
    data = logits.data
    shifted = data - data.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    n = len(targets)
    loss = -np.log(probs[np.arange(n), targets] + 1e-12).mean()
    out = Tensor(loss, (logits,))

    def _backward():
        grad = probs.copy()
        grad[np.arange(n), targets] -= 1.0
        logits.grad += out.grad * grad / n

    out._backward = _backward
    return out


# ---------------------------------------------------------------------------
# Miniature transformer (char level). Same shape of computation as
# atlas_model.py -- embeddings, causal multi-head attention, MLP, residual
# stream -- minus LayerNorm, which a 2-layer toy does not need.
# ---------------------------------------------------------------------------

CONFIG = {"d_model": 32, "n_head": 4, "n_layer": 2, "block_size": 40, "mlp": 64}

SAMPLE_TEXT = (
    "atlas is a small model that learns from nothing. "
    "it trains on free machines, one checkpoint at a time. "
    "every checkpoint is saved, so no work is ever lost. "
    "kaggle trains first, then colab continues from the same file. "
    "the model reads text and guesses the next letter. "
    "slowly the guesses get better and the loss goes down. "
    "small steps, saved often, beat big plans that never start. "
) * 6


def init_params(vocab_size: int, cfg: dict, rng: np.random.Generator) -> dict:
    d, mlp = cfg["d_model"], cfg["mlp"]

    def w(*shape, scale=0.08):
        return Tensor(rng.normal(0.0, scale, size=shape))

    params = {
        "wte": w(vocab_size, d, scale=0.10),
        "wpe": w(cfg["block_size"], d, scale=0.05),
        "wout": w(d, vocab_size),
        "bout": Tensor(np.zeros(vocab_size)),
    }
    for layer in range(cfg["n_layer"]):
        p = f"l{layer}."
        params[p + "wq"] = w(d, d)
        params[p + "wk"] = w(d, d)
        params[p + "wv"] = w(d, d)
        params[p + "wo"] = w(d, d)
        params[p + "bo"] = Tensor(np.zeros(d))
        params[p + "w1"] = w(d, mlp)
        params[p + "b1"] = Tensor(np.zeros(mlp))
        params[p + "w2"] = w(mlp, d)
        params[p + "b2"] = Tensor(np.zeros(d))
    return params


def forward(params: dict, cfg: dict, ids: np.ndarray) -> Tensor:
    """ids: (T,) token ids -> logits Tensor (T, vocab)."""
    seq = len(ids)
    d, heads = cfg["d_model"], cfg["n_head"]
    head_dim = d // heads
    one_hot = np.zeros((seq, params["wte"].data.shape[0]))
    one_hot[np.arange(seq), ids] = 1.0
    x = Tensor(one_hot) @ params["wte"] + Tensor(params["wpe"].data[:seq])
    mask = np.where(np.tril(np.ones((seq, seq))) == 1, 0.0, -1e9)

    for layer in range(cfg["n_layer"]):
        p = f"l{layer}."
        q = (x @ params[p + "wq"]).reshape((seq, heads, head_dim)).transpose((1, 0, 2))
        k = (x @ params[p + "wk"]).reshape((seq, heads, head_dim)).transpose((1, 0, 2))
        v = (x @ params[p + "wv"]).reshape((seq, heads, head_dim)).transpose((1, 0, 2))
        scores = (q @ k.transpose((0, 2, 1))) * (1.0 / np.sqrt(head_dim)) + mask
        att = scores.softmax() @ v                       # (heads, T, head_dim)
        att = att.transpose((1, 0, 2)).reshape((seq, d))
        x = x + (att @ params[p + "wo"] + params[p + "bo"])
        x = x + ((x @ params[p + "w1"] + params[p + "b1"]).tanh()
                 @ params[p + "w2"] + params[p + "b2"])
    return x @ params["wout"] + params["bout"]


# ---------------------------------------------------------------------------
# Checkpoint: params + Adam moments + step + vocab, written atomically --
# the same contract as atlas_model.save_checkpoint, in numpy clothing.
# ---------------------------------------------------------------------------

def save_checkpoint(path, params, adam_m, adam_v, step, vocab, cfg):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {f"param::{k}": v.data for k, v in params.items()}
    payload.update({f"adam_m::{k}": v for k, v in adam_m.items()})
    payload.update({f"adam_v::{k}": v for k, v in adam_v.items()})
    payload["step"] = np.array(step)
    payload["vocab"] = np.array(json.dumps(vocab))
    payload["config"] = np.array(json.dumps(cfg))
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **payload)
    os.replace(tmp, path)  # atomic: a killed save never corrupts the last good one


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        params = {k[7:]: Tensor(data[k]) for k in data.files if k.startswith("param::")}
        adam_m = {k[8:]: data[k] for k in data.files if k.startswith("adam_m::")}
        adam_v = {k[8:]: data[k] for k in data.files if k.startswith("adam_v::")}
        step = int(data["step"])
        vocab = json.loads(str(data["vocab"]))
        cfg = json.loads(str(data["config"]))
    return params, adam_m, adam_v, step, vocab, cfg


def window_loss(params, cfg, ids, start):
    block = cfg["block_size"]
    x, y = ids[start : start + block], ids[start + 1 : start + block + 1]
    return cross_entropy(forward(params, cfg, x), y)


def eval_loss(params, cfg, ids, windows=8):
    block = cfg["block_size"]
    starts = np.linspace(0, len(ids) - block - 2, windows).astype(int)
    return float(np.mean([window_loss(params, cfg, ids, int(s)).data for s in starts]))


def generate(params, cfg, vocab, prompt, chars=120, temperature=0.7, seed=7):
    stoi = {c: i for i, c in enumerate(vocab)}
    rng = np.random.default_rng(seed)
    ids = [stoi.get(c, stoi.get(" ", 0)) for c in prompt.lower()]
    for _ in range(chars):
        window = np.array(ids[-cfg["block_size"]:])
        logits = forward(params, cfg, window).data[-1] / temperature
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        ids.append(int(rng.choice(len(vocab), p=probs)))
    return "".join(vocab[i] for i in ids)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_ckpt = os.path.join(here, "..", "checkpoints", "smoke", "latest.npz")
    ap = argparse.ArgumentParser(description="Atlas numpy relay smoke proof.")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--fresh", action="store_true", help="ignore any checkpoint")
    ap.add_argument("--checkpoint", default=os.path.normpath(default_ckpt))
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--prompt", default="atlas ")
    ap.add_argument("--generate-chars", type=int, default=120)
    args = ap.parse_args()

    vocab = sorted(set(SAMPLE_TEXT))
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = np.array([stoi[c] for c in SAMPLE_TEXT])

    if not args.fresh and os.path.exists(args.checkpoint):
        params, adam_m, adam_v, step, ck_vocab, cfg = load_checkpoint(args.checkpoint)
        assert ck_vocab == vocab, "checkpoint vocab does not match sample text"
        print(f"RESUMED checkpoint {args.checkpoint} at step {step} "
              f"(optimizer state restored)")
    else:
        cfg = dict(CONFIG)
        rng = np.random.default_rng(1337)
        params = init_params(len(vocab), cfg, rng)
        adam_m = {k: np.zeros_like(v.data) for k, v in params.items()}
        adam_v = {k: np.zeros_like(v.data) for k, v in params.items()}
        step = 0
        print(f"FRESH start (random initialization), vocab={len(vocab)}, "
              f"params={sum(v.data.size for v in params.values()):,}")

    print(f"eval loss before leg: {eval_loss(params, cfg, ids):.4f}")
    block = cfg["block_size"]
    batch = 4
    for leg_step in range(args.steps):
        step += 1
        loss = None
        for b in range(batch):
            start = (step * 37 + b * 101) % (len(ids) - block - 1)
            part = window_loss(params, cfg, ids, start)
            loss = part if loss is None else loss + part
        loss = loss * (1.0 / batch)
        for p in params.values():
            p.grad = np.zeros_like(p.data)
        loss.backward()
        # Adam with bias correction, moments carried across relay legs.
        for name, p in params.items():
            adam_m[name] = 0.9 * adam_m[name] + 0.1 * p.grad
            adam_v[name] = 0.999 * adam_v[name] + 0.001 * p.grad ** 2
            m_hat = adam_m[name] / (1 - 0.9 ** step)
            v_hat = adam_v[name] / (1 - 0.999 ** step)
            p.data -= args.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        if leg_step % 20 == 0 or leg_step == args.steps - 1:
            print(f"  step {step} train loss {float(loss.data):.4f}")

    save_checkpoint(args.checkpoint, params, adam_m, adam_v, step, vocab, cfg)
    print(f"eval loss after leg:  {eval_loss(params, cfg, ids):.4f}")
    print(f"checkpoint saved -> {args.checkpoint} (step {step})")
    print(f"generated: {generate(params, cfg, vocab, args.prompt, args.generate_chars)!r}")


if __name__ == "__main__":
    main()
