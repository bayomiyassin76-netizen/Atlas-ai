-- Atlas AI progress registry — Cloudflare D1 schema (free tier: 5GB).
-- Apply once after creating the database:
--   wrangler d1 create atlas-progress
--   wrangler d1 execute atlas-progress --remote --file=schema.sql
-- Safe to re-run: every statement is IF NOT EXISTS.

CREATE TABLE IF NOT EXISTS checkpoints (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  step       INTEGER NOT NULL CHECK (step >= 0),
  service    TEXT    NOT NULL,               -- kaggle | colab | laptop | ...
  sha256     TEXT    NOT NULL UNIQUE,        -- 64 hex chars, of the checkpoint file
  eval_loss  REAL,                           -- NULL until evaluated
  model      TEXT,                           -- e.g. atlas-50m
  location   TEXT,                           -- e.g. hf://user/atlas-checkpoints/step-12000
  notes      TEXT,
  created_at TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_checkpoints_step
  ON checkpoints (step DESC, id DESC);

CREATE TABLE IF NOT EXISTS quota_log (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  service     TEXT NOT NULL,                 -- kaggle | colab | ...
  used_hours  REAL NOT NULL CHECK (used_hours >= 0),
  quota_hours REAL,                          -- known cap for the period, if any
  period      TEXT,                          -- e.g. 2026-W01, or "week of 2026-12-28"
  notes       TEXT,
  created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_quota_service
  ON quota_log (service, id DESC);
