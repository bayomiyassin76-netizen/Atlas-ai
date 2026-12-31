#!/usr/bin/env python3
"""Atlas AI progress API — stdlib-only Python + SQLite.

Same endpoints as ../cloudflare/worker.js, for Railway / Render (backup
hosts) and for local testing. No pip installs, no keys in code.

NOT LIVE until deployed on an account Yassin approves (free, no card).
See ../CONNECT.md and README.md in this folder.

Endpoints:
  GET  /status       public: latest checkpoint + counts + quota summary
  GET  /checkpoints  public: recent checkpoints (?limit=1..200)
  GET  /quota        public: recent quota log rows
  POST /checkpoint   secret: {step, service, sha256, eval_loss,
                     model?, location?, notes?}
  POST /quota        secret: {service, used_hours, quota_hours?,
                     period?, notes?}

Auth: header X-Atlas-Secret must equal env ATLAS_SECRET. If ATLAS_SECRET
is not set, writes are refused (503) instead of left open.

Env:
  PORT           listen port (Railway/Render set this; default 8000)
  ATLAS_SECRET   shared secret for writes (set in host dashboard only)
  ATLAS_DB_PATH  SQLite file (default ./atlas_progress.sqlite3)
                 NOTE: on free Railway/Render the disk is ephemeral —
                 rows can vanish on redeploy/restart. That is exactly
                 why Cloudflare D1 is the primary registry and this is
                 the backup/test host.
"""

import hmac
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

SERVICES = {"kaggle", "colab", "laptop", "codespaces", "zerogpu", "other"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
DB_PATH = os.environ.get("ATLAS_DB_PATH", "atlas_progress.sqlite3")

SCHEMA = """
CREATE TABLE IF NOT EXISTS checkpoints (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  step INTEGER NOT NULL CHECK (step >= 0),
  service TEXT NOT NULL,
  sha256 TEXT NOT NULL UNIQUE,
  eval_loss REAL,
  model TEXT,
  location TEXT,
  notes TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_step
  ON checkpoints (step DESC, id DESC);
CREATE TABLE IF NOT EXISTS quota_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  service TEXT NOT NULL,
  used_hours REAL NOT NULL CHECK (used_hours >= 0),
  quota_hours REAL,
  period TEXT,
  notes TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_quota_service
  ON quota_log (service, id DESC);
"""


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def valid_checkpoint(b):
    if not isinstance(b.get("step"), int) or isinstance(b.get("step"), bool) or b["step"] < 0:
        return "step must be a non-negative integer"
    if b.get("service") not in SERVICES:
        return "service must be one of: " + ", ".join(sorted(SERVICES))
    if not isinstance(b.get("sha256"), str) or not SHA256_RE.match(b["sha256"]):
        return "sha256 must be 64 hex characters"
    el = b.get("eval_loss")
    if el is not None and (not is_number(el) or el < 0):
        return "eval_loss must be a non-negative number or null"
    for k in ("model", "location", "notes"):
        if b.get(k) is not None and not isinstance(b.get(k), str):
            return f"{k} must be a string"
    return None


def valid_quota(b):
    if b.get("service") not in SERVICES:
        return "service must be one of: " + ", ".join(sorted(SERVICES))
    if not is_number(b.get("used_hours")) or b["used_hours"] < 0:
        return "used_hours must be a non-negative number"
    qh = b.get("quota_hours")
    if qh is not None and (not is_number(qh) or qh <= 0):
        return "quota_hours must be a positive number or null"
    for k in ("period", "notes"):
        if b.get(k) is not None and not isinstance(b.get(k), str):
            return f"{k} must be a string"
    return None


class Handler(BaseHTTPRequestHandler):
    server_version = "AtlasProgress/1"

    def log_message(self, fmt, *args):  # keep logs one-line, no headers
        sys.stderr.write("%s %s\n" % (self.command, self.path))

    def send_json(self, status, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Atlas-Secret")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def fail(self, status, error, detail=None):
        self.send_json(status, {"ok": False, "error": error, "detail": detail})

    def do_OPTIONS(self):
        self.send_json(200, {"ok": True})

    def read_json(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if length <= 0 or length > 65536:
            return None
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        return body if isinstance(body, dict) else None

    def require_secret(self):
        expected = os.environ.get("ATLAS_SECRET", "")
        if not expected:
            self.fail(503, "secret_not_configured",
                      "Set ATLAS_SECRET in the host environment before accepting writes.")
            return False
        given = self.headers.get("X-Atlas-Secret", "")
        if not hmac.compare_digest(given, expected):
            self.fail(401, "unauthorized", "Missing or wrong X-Atlas-Secret header.")
            return False
        return True

    @staticmethod
    def clamp_limit(query):
        try:
            n = int(parse_qs(query).get("limit", ["50"])[0])
        except ValueError:
            n = 50
        return min(200, max(1, n))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        conn = db()
        try:
            if path in ("/", "/status"):
                latest = conn.execute(
                    "SELECT id, step, service, sha256, eval_loss, model, location,"
                    " notes, created_at FROM checkpoints"
                    " ORDER BY step DESC, id DESC LIMIT 1").fetchone()
                count = conn.execute("SELECT COUNT(*) AS n FROM checkpoints").fetchone()["n"]
                quota = conn.execute(
                    "SELECT service, SUM(used_hours) AS used_hours,"
                    " MAX(quota_hours) AS quota_hours,"
                    " MAX(created_at) AS last_logged_at"
                    " FROM quota_log GROUP BY service ORDER BY service").fetchall()
                self.send_json(200, {
                    "ok": True,
                    "service": "atlas-progress-api",
                    "backend": "python-sqlite",
                    "version": 1,
                    "live": True,
                    "checkpoint_count": count,
                    "latest_checkpoint": dict(latest) if latest else None,
                    "quota": [dict(r) for r in quota],
                    "time": datetime.now(timezone.utc).isoformat(),
                })
            elif path == "/checkpoints":
                rows = conn.execute(
                    "SELECT id, step, service, sha256, eval_loss, model, location,"
                    " notes, created_at FROM checkpoints"
                    " ORDER BY step DESC, id DESC LIMIT ?",
                    (self.clamp_limit(parsed.query),)).fetchall()
                self.send_json(200, {"ok": True, "checkpoints": [dict(r) for r in rows]})
            elif path == "/quota":
                rows = conn.execute(
                    "SELECT id, service, used_hours, quota_hours, period, notes,"
                    " created_at FROM quota_log ORDER BY id DESC LIMIT ?",
                    (self.clamp_limit(parsed.query),)).fetchall()
                self.send_json(200, {"ok": True, "quota": [dict(r) for r in rows]})
            else:
                self.fail(404, "not_found", f"GET {path}")
        finally:
            conn.close()

    def do_POST(self):
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path not in ("/checkpoint", "/quota"):
            self.fail(404, "not_found", f"POST {path}")
            return
        if not self.require_secret():
            return
        body = self.read_json()
        if body is None:
            self.fail(400, "invalid_json")
            return
        conn = db()
        try:
            if path == "/checkpoint":
                problem = valid_checkpoint(body)
                if problem:
                    self.fail(400, "invalid_checkpoint", problem)
                    return
                sha = body["sha256"].lower()
                existing = conn.execute(
                    "SELECT id FROM checkpoints WHERE sha256 = ?", (sha,)).fetchone()
                if existing:
                    self.send_json(200, {"ok": True, "duplicate": True, "id": existing["id"],
                                         "detail": "Checkpoint already registered; nothing changed."})
                    return
                cur = conn.execute(
                    "INSERT INTO checkpoints (step, service, sha256, eval_loss, model, location, notes)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (body["step"], body["service"], sha, body.get("eval_loss"),
                     body.get("model"), body.get("location"), body.get("notes")))
                conn.commit()
                self.send_json(201, {"ok": True, "duplicate": False, "id": cur.lastrowid})
            else:
                problem = valid_quota(body)
                if problem:
                    self.fail(400, "invalid_quota", problem)
                    return
                cur = conn.execute(
                    "INSERT INTO quota_log (service, used_hours, quota_hours, period, notes)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (body["service"], body["used_hours"], body.get("quota_hours"),
                     body.get("period"), body.get("notes")))
                conn.commit()
                self.send_json(201, {"ok": True, "id": cur.lastrowid})
        finally:
            conn.close()


def main():
    port = int(os.environ.get("PORT", "8000"))
    db().close()  # create schema up front so a bad DB path fails loudly
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"atlas-progress-api listening on 0.0.0.0:{port} db={DB_PATH} "
          f"writes={'enabled' if os.environ.get('ATLAS_SECRET') else 'DISABLED (no ATLAS_SECRET)'}",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
