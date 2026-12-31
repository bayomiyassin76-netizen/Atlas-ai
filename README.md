# Atlas AI

Original language model trained from random initialization, owned end to
end: weights, training code, datasets, infrastructure. Free servers only,
no credit card, no paid anything, no pretending quotas are unlimited.
Full plan and rules: `PLAN.md`.

Free GPUs cannot merge into one cluster. Atlas uses a **checkpoint relay**:
Kaggle trains a leg, saves the checkpoint, Colab resumes from that exact
file, saves again, repeat. Training engines are Kaggle (~30 GPU-h/week)
and Google Colab (free T4). No laptop training.

## Layout

- `core/atlas_model.py` — decoder-only transformer from scratch (PyTorch),
  presets `atlas-10m` (10.2M) / `atlas-50m` (49.9M) / `atlas-125m`
  (122.7M) / `atlas-350m` (353.7M), atomic checkpoint save/load
  (model + optimizer + step + config).
- `core/atlas_tokenizer.py` — byte-level BPE trained on Atlas's own corpus,
  raw-byte fallback (vocab 256) for smoke runs.
- `core/train.py` — one relay leg: local `.txt` corpus or optional HF
  dataset, cosine LR + warmup, grad clip, periodic eval + checkpoint,
  `--resume`, `--smoke`.
- `core/generate.py` — generate text from a checkpoint.
- `core/smoke_numpy.py` — numpy-only proof of the save/resume relay that
  runs anywhere (tiny char transformer, hand-written autograd). Real
  training is the PyTorch code on Kaggle/Colab.
- `notebooks/atlas_kaggle.ipynb` — Kaggle leg: GPU assert, embedded core,
  resume from attached checkpoint, train, save to `/kaggle/working`,
  optional HF Hub push via `HF_TOKEN` secret.
- `notebooks/atlas_colab.ipynb` — Colab leg: free T4 assert, Drive sync
  to `MyDrive/atlas-ai/checkpoints`, train, sync back.
- `data/DATASET_LICENCES.md` — licence-clean sources, banned sources,
  per-source recording rule.
- `manager/` — quota/job/checkpoint registry (stdlib only, no keys).
- Checkpoints are not stored in GitHub; they live in private model storage.

## Run order

1. `python3 core/smoke_numpy.py --fresh --steps 80`, then again without
   `--fresh` — proves resume locally.
2. Kaggle notebook, `atlas-10m`, smoke leg — proves the relay on a real GPU.
3. Build a licence-clean corpus (dataset card first), train the BPE
   tokenizer on the first real leg, then `atlas-50m`.
4. Log every leg in the manager: quota used + checkpoint registered.

## Honest limits

Even Atlas-350M, after months of free quota, will be far below frontier
models and below a fine-tuned 8B helper. Atlas-10M learns basic English
patterns at best. The point is ownership: a model that is truly Yassin's,
improving one saved checkpoint at a time.


## Current status

Atlas code, tokenizer, training relay, notebooks, and manager are built.
A local smoke run proved save/resume. No cloud training leg has run yet,
so there are no trained Atlas weights to download from this repository.

Atlas is the original from-scratch model. Separate tools in Yassin's wider
system (for example image or 3D generation on Kaggle) are not inside Atlas
and do not require 40GB of VRAM to run Atlas itself.
