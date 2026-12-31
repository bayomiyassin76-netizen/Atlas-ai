# Atlas AI — connection map

Built 2026-12-30. **Nothing in `hosting/` is live.** The code is
deploy-ready; the accounts mostly do not exist yet, and creating them
is a browser/human step (this build had no browser). Quotas below were
checked 2026-12-30 per `../PLAN.md` — re-check each one at signup,
because free tiers change.

## Rules for every signup (no exceptions)

1. **Name whose name the account is in before creating it.** Accounts
   are Yassin's; where a service's terms require an adult holder, that
   is a parent decision first, not a workaround.
2. **No credit card, ever** — not for payment, not "just for
   verification". If a free signup demands a card, stop, do not enter
   one, and use the backup for that role.
3. **Never press upgrade / enable billing / start a paid trial.**
   Hitting a free limit means wait for the reset or switch engines.
4. **Secrets live in dashboards, never in code or GitHub**: the API
   shared secret (`ATLAS_SECRET`), HF tokens, Kaggle API token. One
   long random secret, stored in the Secure Vault / password manager.
5. Quotas are finite. Log usage in the manager / `/quota` endpoint;
   never pretend a free tier is unlimited.

## The relay flow

```
Kaggle trains (≤12h background)
  -> checkpoint saved to HF Hub (private repo) + SHA256 computed
  -> POST /checkpoint to the progress API (step, service, sha256, eval_loss)
  -> Colab loads that exact checkpoint, trains, saves back to HF Hub
  -> POST /checkpoint again
  -> laptop (RTX 5060, D:) continues overnight, same save + register
  -> status page reads GET /status and shows the latest checkpoint
  -> repeat. One model, many engines, taking turns.
```

Free GPUs cannot be merged into one cluster — this relay is the whole
network. The API registry is the scoreboard, HF Hub is the baton,
GitHub holds code (never weights, never keys).

## Service map

| # | Service | Role | Free quota (re-check) | Status 2026-12-30 | Needed |
|---|---------|------|----------------------|-------------------|--------|
| 1 | GitHub | Code + config backup | Free repos | **Connected** | Now |
| 2 | Google Drive | File backup | Existing account | **Connected** | Now (backup) |
| 3 | Kaggle | Main training engine | ~30 GPU-h/week, 2×T4 16GB, 12h runs | **Phone-verified account** | Now |
| 4 | Google Colab | Second training engine | Free T4, unpublished limits, tab open | **Waiting Yassin's phone tap** (Yes, then 30) | Now |
| 5 | Laptop RTX 5060 | Overnight training + chat | 8GB VRAM, D: | Available | Now |
| 6 | Hugging Face Hub | Checkpoint + dataset store | 100GB private (last check) | Needs free signup; code-ready | **Next** — relay needs it |
| 7 | Cloudflare Workers + D1 | Progress API + registry | ~100k req/day, D1 5GB, ~10ms CPU/req | Code-ready (`cloudflare/`), needs free signup | **Next** — primary API |
| 8 | Netlify *or* Vercel | Status page (static) | Free static caps | Code-ready (`status-page/`), needs free signup | **Next** — pick ONE |
| 9 | GitHub Codespaces | CPU dev + dataset prep | 120 core-h/month, **no GPU** | Code-ready (`.devcontainer/`) via GitHub | Later, as needed |
| 10 | Render | Backup API host | 750 h/month, sleeps, ephemeral disk | Code-ready (`api/`), needs free signup | Later backup only |
| 11 | Railway | Backup API host | ~$5 credit/month, stops when spent | Code-ready (`api/`), needs free signup | Later backup only |
| 12 | HF ZeroGPU Space | Chat demo | ~5 min/day | Code-ready (`hf-space/`), needs HF account + a checkpoint | Later, model first |

**Do not connect all hosting duplicates at once.** Cloudflare (API) +
one static host (page) is the whole hosting layer. Render/Railway are
spares for the day Cloudflare is unavailable; signing up for all three
API hosts and both static hosts now only creates five dashboards to
babysit and five chances to misclick an upgrade.

## Exact next steps, in order

### 0. Colab phone tap (Yassin, 1 minute, already waiting)
Tap **Yes**, then **30**, on the phone verification. Until then Colab
is not usable as the second engine.

### 1. Hugging Face account + private checkpoint repo (free, no card)
1. Sign up at huggingface.co (email or GitHub/Google login). If a card
   is demanded at any point: stop.
2. New → Model repo named `atlas-checkpoints`, visibility **Private**
   (public repos are downloadable by anyone; private keeps the
   weights Yassin's alone).
3. Settings → Access Tokens → create a **write** token for training
   notebooks and a **read** token for the demo later. Store both in
   the Secure Vault; paste into Kaggle/Colab secrets at run time,
   never into a notebook cell that gets saved or shared.
4. Record the repo id (`username/atlas-checkpoints`) — it goes in the
   training notebooks and later in the Space's `ATLAS_HF_REPO`.

### 2. Cloudflare account + deploy the progress API (free, no card)
1. Sign up at cloudflare.com, **Free plan**. Skip every "add a domain /
   upgrade" prompt; a `workers.dev` subdomain is enough. If a card is
   demanded: stop, use Render (step 5) as the API host instead.
2. Install Wrangler (`npm install -g wrangler`) on the laptop, then:
   ```bash
   cd hosting/cloudflare
   wrangler login
   wrangler d1 create atlas-progress        # copy the database_id it prints
   # paste that id into wrangler.toml (REPLACE_AFTER_D1_CREATE)
   wrangler d1 execute atlas-progress --remote --file=schema.sql
   wrangler secret put ATLAS_SECRET         # type a long random secret
   wrangler deploy
   ```
3. Verify: `curl https://atlas-progress-api.<account>.workers.dev/status`
   should return `{"ok":true,...,"latest_checkpoint":null}`.
4. Test a write with the secret header, then a duplicate (should say
   `"duplicate":true`), then without the header (should be `401`).

### 3. One static host for the status page (free, no card)
Pick **Netlify** (simplest drag-and-drop) *or* Vercel — not both.
1. First set `ATLAS_API_URL` at the top of `status-page/index.html`
   to the Worker URL from step 2 (until then the page honestly shows
   labelled sample data).
2. Netlify: sign up free (GitHub login), Add new site → Deploy
   manually → drag the `status-page/` folder in. Or connect the
   GitHub repo with publish directory `hosting/status-page`.
   Vercel equivalent: sign up free, Import repo, root directory
   `hosting/status-page`, framework preset "Other", no build command.
3. Open the page: banner must say **Live data** and the checkpoint
   table must match `GET /status`. If it still says sample data, the
   API URL is wrong — fix that, don't fake the numbers.
4. Never press upgrade; free static caps are far above this page.

### 4. Codespaces (only when CPU dev is needed)
From the Atlas GitHub repo: Code → Codespaces → Create. It reads
`hosting/.devcontainer/devcontainer.json` (move `.devcontainer/` to
the repo root when the repo is created, or point Codespaces at it).
CPU only — dataset prep, tokenizer, tests. **Stop the codespace when
done** so the 120 core-hours/month are not burned idle.

### 5. Render backup API (only if Cloudflare is unavailable)
Follow `api/README.md`: free signup (stop if a card is demanded),
deploy `hosting/api` via `render.yaml`, set `ATLAS_SECRET` in the
dashboard, curl `/status`. Remember: sleeps when idle, SQLite disk is
ephemeral — a convenience copy, never the record.

### 6. Railway (only if Render also fails, and only if no card is asked)
Follow `api/README.md`. Railway has historically asked some users for
card verification; if it does, **stop** — that breaks the rules and
Cloudflare/Render already cover the role.

### 7. HF ZeroGPU demo (only after a real checkpoint exists)
In the HF account from step 1: New Space → Gradio → ZeroGPU hardware,
upload `hf-space/` (`app.py`, `requirements.txt`, `README.md`), set
`ATLAS_HF_REPO` (+ read-only `ATLAS_HF_TOKEN` if private) in Space
settings, and wire `load_checkpoint()` to the Atlas model code. Until
a checkpoint exists the Space honestly says "model not trained yet".
~5 min/day of GPU: demo only, never training.

## What is actually needed now vs later

- **Now:** Colab tap (step 0). Training can start on Kaggle + laptop
  with checkpoints on Drive as a stopgap, but HF Hub (step 1) should
  land before the first real relay leg.
- **Next (one sitting):** HF repo → Cloudflare API → one static host.
  That completes the hosting layer; everything else is a spare.
- **Later:** Codespaces when dataset work starts; Render/Railway only
  on Cloudflare failure; ZeroGPU demo only with a checkpoint to show.
