# Atlas progress API — Python backup host (Railway / Render)

Stdlib-only `server.py` + SQLite, same endpoints as the Cloudflare
Worker in `../cloudflare/`. **Not live.** No Railway or Render account
exists yet, and this is a *backup* host: do not connect Railway, Render
and Cloudflare all at once (see `../CONNECT.md`). Recommended order:
Cloudflare first, this only if Cloudflare is unavailable.

## Honest limits

- **Railway free**: trial/hobby credit (about $5/month at last check —
  re-check), service sleeps/stops when credit ends. Railway has
  historically asked some users for a card to verify; if it asks,
  **stop — no card, ever**. Use Render or Cloudflare instead.
- **Render free**: 750 instance-hours/month, sleeps when idle, slow
  first wake (~a minute). No card for the free plan at last check —
  re-check at signup; if a card is demanded, stop.
- **Ephemeral disk on both**: the SQLite file can disappear on
  redeploy/restart. Checkpoint rows here are a convenience copy;
  Cloudflare D1 + the manager's local registry are the record.

## Run locally (already tested 2026-12-30)

```bash
cd hosting/api
ATLAS_SECRET=choose-a-long-random-string PORT=8000 python3 server.py
curl localhost:8000/status
curl -X POST localhost:8000/checkpoint \
  -H 'Content-Type: application/json' \
  -H 'X-Atlas-Secret: choose-a-long-random-string' \
  -d '{"step":12000,"service":"kaggle","sha256":"<64 hex>","eval_loss":2.41,"model":"atlas-50m","location":"hf://USER/atlas-checkpoints/step-12000"}'
```

Without `ATLAS_SECRET` set, writes return `503 secret_not_configured`
on purpose — the registry never accepts unauthenticated writes.

## Deploy on Render (free, backup)

1. Free signup at render.com (GitHub login is easiest; no card — if a
   card is demanded, stop and report).
2. New → Web Service → connect the Atlas GitHub repo, root directory
   `hosting/api`. Render reads `render.yaml`, or set manually:
   build `true`, start `python3 server.py`, plan **Free**.
3. Environment: add `ATLAS_SECRET` (long random string, dashboard
   only). `PORT` is provided by Render.
4. Deploy, then `curl https://<service>.onrender.com/status`.
5. Never press upgrade; sleeping is expected and fine.

## Deploy on Railway (only if Render fails and no card is asked)

1. Free signup at railway.app (GitHub login; **if a card is asked for
   verification, stop** — that breaks the Atlas rules).
2. New Project → Deploy from GitHub repo, root directory `hosting/api`.
   Railway reads `Procfile` (`web: python3 server.py`).
3. Variables: add `ATLAS_SECRET`. `PORT` is provided by Railway.
4. Settings → Networking → Generate Domain, then curl `/status`.
5. Watch the credit meter; when it ends the service stops. That is
   acceptable — never add a card to keep it alive.
