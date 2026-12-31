# ATLAS AI — FREE SERVER NETWORK

Built 2026-12-30 from Yassin's spec. Rules kept exactly: no credit card,
no paid subscriptions, no paid APIs, no automatic paid upgrades, no
unauthorized resource usage, no pretending free quotas are unlimited,
save every checkpoint, resume when resources return.

Final goal kept: an original language model trained from random
initialization, gradually improved, with ownership of weights, training
code, datasets and infrastructure.

## The honest architecture (read this first)

Free GPUs from different companies **cannot be merged into one cluster**.
Kaggle, Colab, ZeroGPU and the laptop cannot do distributed training
together — they are separate machines on separate networks with session
limits. Anyone promising that is lying.

What actually works is a **checkpoint relay**:

1. Kaggle trains the checkpoint for up to 12 hours in the background.
2. Checkpoint is saved to Hugging Face Hub.
3. Colab loads that exact checkpoint and continues training.
4. Checkpoint saved again. Kaggle takes the next leg when quota returns.
   (No laptop training — Yassin's order, 2026-12-30.)
5. Repeat forever. One model, many engines, taking turns.

That is the whole network. The manager tool tracks whose turn it is,
how much quota is left, and where the latest checkpoint lives.

## Service roles (quotas checked 2026-12-30, re-check before use)

| Service | Real job in Atlas | Free quota | Catch |
|---|---|---|---|
| Kaggle | Main training engine | ~30 GPU-h/week, 2×T4 16GB, 12h runs | Phone-verified already; weekly reset |
| Google Colab | Second training engine | Free T4, unpublished limits | Tab must stay open; idle disconnect |
| HF ZeroGPU | Demo only | 5 min/day | Minutes — never train here |
| RTX 5060 laptop | NOT a training engine (Yassin order) | — | Chat/eval only if he asks |
| GitHub Codespaces | CPU dev + dataset prep | 120 core-h/month | No GPU |
| Cloudflare Workers + D1 | Progress API + checkpoint registry | 100k req/day, D1 5GB | 10ms CPU per request |
| Railway | Manager API test | $5 credit/month, sleeps | Stops when credit ends |
| Render | Backup API host | 750 h/month, sleeps | Slow wake |
| Netlify / Vercel | Status page + chat UI | Free static caps | Static only |
| Hugging Face Hub | Checkpoints + datasets | 100GB private | Public repos are downloadable by anyone |
| GitHub | Code + config backup | Free | Never commit keys or weights |

PyTorch is the training framework, Hugging Face tokenizers/datasets are
the data tools, GitHub is version control. Those are tools, not servers.

## Model ladder from random initialization

Training from scratch is the opposite of the Qwen fine-tune: Qwen
started smart and we specialised it; Atlas starts knowing nothing and
must learn language itself. That needs far more data, so size honestly
(~20 tokens per parameter is the usual compute-optimal rule):

| Model | Params | Tokens needed | Kaggle-only time (est.) |
|---|---|---|---|
| Atlas-10M | 10M | ~0.2B | days — learns basic English patterns |
| Atlas-50M | 50M | ~1B | ~1–2 weeks of quota |
| Atlas-125M | 125M | ~2.5B | ~1 month of quota |
| Atlas-350M | 350M | ~7B | several months |

Times are estimates from rough token rates, not promises. Even
Atlas-350M will be far below Muse/frontier and below the trained
Qwen 8B helper — it is a model Yassin truly owns, which is the point.
Start at Atlas-50M: big enough to feel real, small enough to finish.

Data must be licence-clean for ownership: public-domain / permissively
licensed text only, recorded per source in the dataset card. No
scraping anything against its terms.

## Manager

`manager/atlas_manager.py` (stdlib Python, no installs, no keys):

- `plan` — rules, relay shape, model ladder
- `services` — every service, quota and catch
- `size 125` — tokens, checkpoint size, GPU-hour estimates
- `quota kaggle 3` — log 3 GPU-hours used; `quota` shows the ledger
- `job add "train atlas-50m shard 4" --service kaggle`
- `checkpoint <file> --step 12000 --service kaggle` — SHA256 registry
- `next` — resume point + next queued job + launch checklist

It never logs in, never holds a token, and never starts a cloud job.
Launching is a browser/human step; the manager decides and records.

## Build order

1. **Now:** manager + registry (this pack), dataset licence list,
   tokenizer training on Codespaces CPU.
2. **Next:** Atlas-10M smoke run on Kaggle to prove the relay end to
   end (train → Hub checkpoint → Colab resume → eval).
3. **Then:** Atlas-50M real run, checkpoint every session, eval loss
   logged in the manager after every leg.
4. **Later:** Cloudflare progress API + Netlify/Vercel status page,
   ZeroGPU chat demo once the model can hold a sentence.
5. **Always:** free plan only, no card anywhere, quota ledger updated,
   checkpoint saved before any session ends.

## What still needs Yassin

- Colab: tap Yes then 30 on the phone verification (already waiting).
- Kaggle run 2 (Qwen) still needs the laptop bridge or a Kaggle API
  token in the Secure Vault — separate from Atlas, do not confuse them.
- Hugging Face account for checkpoint storage (free, no card) when
  Atlas training starts; private repo if weights stay his alone.
- Any account signup: name whose name it is in first, adult holder
  where terms require it, never a card "just for verification" without
  his explicit word.
