// Atlas AI progress API — Cloudflare Worker + D1 (free tier only).
// NOT LIVE until: Cloudflare account exists (free, no card), D1 database
// is created, schema.sql is applied, ATLAS_SECRET is set as a Worker
// secret, and `wrangler deploy` is run. See ../CONNECT.md.
//
// Endpoints:
//   GET  /status       public: latest checkpoint + counts + quota summary
//   GET  /checkpoints  public: recent checkpoints (?limit=1..200)
//   GET  /quota        public: recent quota log rows
//   POST /checkpoint   secret: register {step, service, sha256, eval_loss,
//                      model?, location?, notes?}
//   POST /quota        secret: log {service, used_hours, quota_hours?,
//                      period?, notes?}
//
// Auth: header `X-Atlas-Secret` must equal env.ATLAS_SECRET (a Worker
// secret, never hardcoded here). If the secret is not configured, writes
// are refused (503) rather than left open.
//
// Free-tier notes (re-check before use): Workers free plan ~100k
// requests/day, ~10ms CPU per request; D1 free plan 5GB storage.
// This API does tiny indexed queries only, so it fits easily. Never
// press upgrade; if a limit is hit, wait for the daily reset.

const SERVICES = ["kaggle", "colab", "laptop", "codespaces", "zerogpu", "other"];

function json(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      // Status page is hosted on a different origin (Netlify/Vercel).
      "access-control-allow-origin": "*",
      "access-control-allow-headers": "content-type, x-atlas-secret",
      "access-control-allow-methods": "GET, POST, OPTIONS",
      "cache-control": "no-store",
    },
  });
}

function fail(status, error, detail) {
  return json({ ok: false, error, detail: detail || null }, status);
}

// Constant-time-ish comparison so the secret is not leaked by timing.
function secretMatches(given, expected) {
  if (typeof given !== "string" || typeof expected !== "string") return false;
  if (given.length !== expected.length) return false;
  let diff = 0;
  for (let i = 0; i < given.length; i++) diff |= given.charCodeAt(i) ^ expected.charCodeAt(i);
  return diff === 0;
}

function requireSecret(request, env) {
  if (!env.ATLAS_SECRET) {
    return fail(503, "secret_not_configured",
      "Set the ATLAS_SECRET Worker secret before accepting writes.");
  }
  if (!secretMatches(request.headers.get("x-atlas-secret"), env.ATLAS_SECRET)) {
    return fail(401, "unauthorized", "Missing or wrong X-Atlas-Secret header.");
  }
  return null;
}

async function readJson(request) {
  try {
    const body = await request.json();
    if (body === null || typeof body !== "object" || Array.isArray(body)) return null;
    return body;
  } catch {
    return null;
  }
}

function validCheckpoint(b) {
  if (!Number.isInteger(b.step) || b.step < 0) return "step must be a non-negative integer";
  if (!SERVICES.includes(b.service)) return `service must be one of: ${SERVICES.join(", ")}`;
  if (typeof b.sha256 !== "string" || !/^[0-9a-f]{64}$/i.test(b.sha256)) {
    return "sha256 must be 64 hex characters";
  }
  if (b.eval_loss !== undefined && b.eval_loss !== null &&
      (typeof b.eval_loss !== "number" || !Number.isFinite(b.eval_loss) || b.eval_loss < 0)) {
    return "eval_loss must be a non-negative number or null";
  }
  for (const k of ["model", "location", "notes"]) {
    if (b[k] !== undefined && b[k] !== null && typeof b[k] !== "string") {
      return `${k} must be a string`;
    }
  }
  return null;
}

function validQuota(b) {
  if (!SERVICES.includes(b.service)) return `service must be one of: ${SERVICES.join(", ")}`;
  if (typeof b.used_hours !== "number" || !Number.isFinite(b.used_hours) || b.used_hours < 0) {
    return "used_hours must be a non-negative number";
  }
  if (b.quota_hours !== undefined && b.quota_hours !== null &&
      (typeof b.quota_hours !== "number" || !Number.isFinite(b.quota_hours) || b.quota_hours <= 0)) {
    return "quota_hours must be a positive number or null";
  }
  for (const k of ["period", "notes"]) {
    if (b[k] !== undefined && b[k] !== null && typeof b[k] !== "string") {
      return `${k} must be a string`;
    }
  }
  return null;
}

function clampLimit(url) {
  const n = parseInt(url.searchParams.get("limit") || "50", 10);
  if (Number.isNaN(n)) return 50;
  return Math.min(200, Math.max(1, n));
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname.replace(/\/+$/, "") || "/";

    if (request.method === "OPTIONS") return json({ ok: true });
    if (!env.DB) return fail(503, "db_not_bound", "D1 binding DB is missing in wrangler.toml.");

    try {
      if (request.method === "GET" && (path === "/" || path === "/status")) {
        const latest = await env.DB.prepare(
          "SELECT id, step, service, sha256, eval_loss, model, location, notes, created_at " +
          "FROM checkpoints ORDER BY step DESC, id DESC LIMIT 1"
        ).first();
        const count = await env.DB.prepare(
          "SELECT COUNT(*) AS n FROM checkpoints"
        ).first();
        const quota = await env.DB.prepare(
          "SELECT service, SUM(used_hours) AS used_hours, MAX(quota_hours) AS quota_hours, " +
          "MAX(created_at) AS last_logged_at FROM quota_log GROUP BY service ORDER BY service"
        ).all();
        return json({
          ok: true,
          service: "atlas-progress-api",
          backend: "cloudflare-worker-d1",
          version: 1,
          live: true,
          checkpoint_count: count ? count.n : 0,
          latest_checkpoint: latest || null,
          quota: quota.results || [],
          time: new Date().toISOString(),
        });
      }

      if (request.method === "GET" && path === "/checkpoints") {
        const rows = await env.DB.prepare(
          "SELECT id, step, service, sha256, eval_loss, model, location, notes, created_at " +
          "FROM checkpoints ORDER BY step DESC, id DESC LIMIT ?"
        ).bind(clampLimit(url)).all();
        return json({ ok: true, checkpoints: rows.results || [] });
      }

      if (request.method === "GET" && path === "/quota") {
        const rows = await env.DB.prepare(
          "SELECT id, service, used_hours, quota_hours, period, notes, created_at " +
          "FROM quota_log ORDER BY id DESC LIMIT ?"
        ).bind(clampLimit(url)).all();
        return json({ ok: true, quota: rows.results || [] });
      }

      if (request.method === "POST" && path === "/checkpoint") {
        const denied = requireSecret(request, env);
        if (denied) return denied;
        const body = await readJson(request);
        if (!body) return fail(400, "invalid_json");
        const problem = validCheckpoint(body);
        if (problem) return fail(400, "invalid_checkpoint", problem);
        const sha = body.sha256.toLowerCase();
        const existing = await env.DB.prepare(
          "SELECT id FROM checkpoints WHERE sha256 = ?"
        ).bind(sha).first();
        if (existing) {
          return json({ ok: true, duplicate: true, id: existing.id,
                        detail: "Checkpoint already registered; nothing changed." });
        }
        const result = await env.DB.prepare(
          "INSERT INTO checkpoints (step, service, sha256, eval_loss, model, location, notes) " +
          "VALUES (?, ?, ?, ?, ?, ?, ?)"
        ).bind(body.step, body.service, sha,
               body.eval_loss ?? null, body.model ?? null,
               body.location ?? null, body.notes ?? null).run();
        return json({ ok: true, duplicate: false,
                      id: result.meta ? result.meta.last_row_id : null }, 201);
      }

      if (request.method === "POST" && path === "/quota") {
        const denied = requireSecret(request, env);
        if (denied) return denied;
        const body = await readJson(request);
        if (!body) return fail(400, "invalid_json");
        const problem = validQuota(body);
        if (problem) return fail(400, "invalid_quota", problem);
        const result = await env.DB.prepare(
          "INSERT INTO quota_log (service, used_hours, quota_hours, period, notes) " +
          "VALUES (?, ?, ?, ?, ?)"
        ).bind(body.service, body.used_hours, body.quota_hours ?? null,
               body.period ?? null, body.notes ?? null).run();
        return json({ ok: true,
                      id: result.meta ? result.meta.last_row_id : null }, 201);
      }

      return fail(404, "not_found", `${request.method} ${path}`);
    } catch (err) {
      return fail(500, "internal_error", String(err && err.message ? err.message : err));
    }
  },
};
