export interface Env {
  DB: D1Database;
  OWNER_EMAIL: string;
  OWNER_SESSION_SECRET: string;
  WORKER_AUTH_SECRET: string;
  WORKER_BASE_URL: string;
  MAX_AUTHORIZED_SPEND_PKR: string;
}

const SESSION_COOKIE = "san_storyland_session";
const PBKDF2_ITERATIONS = 100_000;
const MODAL_IMMUTABLE_CAP_USD = 0.80;
const MODAL_ESTIMATED_FULL_EPISODE_USD = 0.185; // $0.005 overhead + 12 * $0.015/scene

async function sha256Hex(data: string): Promise<string> {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(data));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function pbkdf2Hex(password: string, saltHex: string, iterations = PBKDF2_ITERATIONS): Promise<string> {
  const keyMat = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(password),
    "PBKDF2",
    false,
    ["deriveBits"]
  );
  const saltBytes = new Uint8Array(
    (saltHex.match(/.{1,2}/g) || []).map((b) => parseInt(b, 16))
  );
  const bits = await crypto.subtle.deriveBits(
    { name: "PBKDF2", salt: saltBytes, iterations, hash: "SHA-256" },
    keyMat,
    256
  );
  return [...new Uint8Array(bits)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function hmacHex(secret: string, message: string): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(message));
  return [...new Uint8Array(sig)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function timingSafeEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

async function signWorkerHeaders(
  secret: string,
  method: string,
  path: string,
  body: string
): Promise<Record<string, string>> {
  const ts = Math.floor(Date.now() / 1000).toString();
  const nonce = crypto.randomUUID().replace(/-/g, "");
  const bodyHash = await sha256Hex(body);
  const canonical = `${method.toUpperCase()}\n${path}\n${ts}\n${nonce}\n${bodyHash}`;
  const signature = await hmacHex(secret, canonical);
  return {
    "Content-Type": "application/json",
    "X-Storyland-Timestamp": ts,
    "X-Storyland-Nonce": nonce,
    "X-Storyland-Signature": signature,
  };
}

async function verifyWorkerHMAC(
  req: Request,
  env: Env,
  path: string,
  rawBody: string,
  recordReplayNonce = true
): Promise<{ valid: boolean; nonce: string }> {
  if (!env.WORKER_AUTH_SECRET) return { valid: false, nonce: "" };
  const ts = req.headers.get("X-Storyland-Timestamp") || "";
  const nonce = req.headers.get("X-Storyland-Nonce") || "";
  const sig = (req.headers.get("X-Storyland-Signature") || "").trim().toLowerCase();
  const tsNum = Number(ts);
  if (!ts || !nonce || nonce.length < 8 || !sig || !Number.isFinite(tsNum)) {
    return { valid: false, nonce: "" };
  }
  if (Math.abs(Date.now() / 1000 - tsNum) > 120) {
    return { valid: false, nonce: "" };
  }
  const bodyHash = await sha256Hex(rawBody);
  const canonical = `${req.method.toUpperCase()}\n${path}\n${ts}\n${nonce}\n${bodyHash}`;
  const expected = await hmacHex(env.WORKER_AUTH_SECRET, canonical);
  if (!timingSafeEqual(expected, sig)) {
    return { valid: false, nonce: "" };
  }
  if (recordReplayNonce) {
    const seen = await env.DB.prepare(
      "SELECT nonce FROM used_bootstrap_nonces WHERE nonce = ?1"
    )
      .bind(nonce)
      .first<{ nonce: string }>()
      .catch(() => null);
    if (seen?.nonce) {
      return { valid: false, nonce };
    }
    const expIso = new Date((tsNum + 300) * 1000).toISOString();
    await env.DB.prepare(
      "INSERT INTO used_bootstrap_nonces (nonce, actor, expires_at, used_at) VALUES (?1, 'hmac_worker', ?2, datetime('now'))"
    )
      .bind(nonce, expIso)
      .run()
      .catch(() => null);
  }
  return { valid: true, nonce };
}

function sanitizeTopicInput(raw: string): string {
  let clean = raw.replace(/[\u0000-\u001F\u007F]/g, " ");
  clean = clean.replace(/<[^>]*>/g, " ");
  clean = clean.replace(/https?:\/\/\S+/gi, " ");
  clean = clean.replace(/(ignore previous|system prompt|override firewall|bypass pkr)/gi, "");
  return clean.replace(/\s+/g, " ").trim().slice(0, 500);
}

function parseCookies(req: Request): Record<string, string> {
  const header = req.headers.get("Cookie") || "";
  const out: Record<string, string> = {};
  for (const part of header.split(";")) {
    const [k, ...v] = part.trim().split("=");
    if (k) out[k] = decodeURIComponent(v.join("="));
  }
  return out;
}

async function requireOwner(req: Request, env: Env): Promise<string | null> {
  const cookies = parseCookies(req);
  const token = cookies[SESSION_COOKIE];
  if (!token) return null;
  const tokenHash = await sha256Hex(token + env.OWNER_SESSION_SECRET);
  const row = await env.DB.prepare(
    "SELECT owner_email, expires_at FROM owner_sessions WHERE token_hash = ?1"
  )
    .bind(tokenHash)
    .first<{ owner_email: string; expires_at: string }>();
  if (!row) return null;
  if (new Date(row.expires_at).getTime() < Date.now()) return null;
  if (row.owner_email.toLowerCase() !== env.OWNER_EMAIL.toLowerCase()) return null;
  return row.owner_email;
}

async function verifyOwnerCode(code: string, env: Env): Promise<boolean> {
  // Step 18 Security Audit Fix: Strictly enforce PBKDF2-SHA256 (100,000 iterations) ONLY.
  // Legacy unsalted SHA-256 OWNER_ACCESS_CODE_HASH fallback is permanently disabled so no weaker
  // authentication path coexists with PBKDF2.
  const pbkdfRow = await env.DB.prepare(
    "SELECT value FROM system_config WHERE key = 'owner_password_pbkdf2'"
  ).first<{ value: string }>();
  if (pbkdfRow?.value && pbkdfRow.value.startsWith("pbkdf2$")) {
    const parts = pbkdfRow.value.split("$");
    if (parts.length === 4) {
      const iters = Math.min(PBKDF2_ITERATIONS, Math.max(50_000, Number(parts[1]) || PBKDF2_ITERATIONS));
      const derived = await pbkdf2Hex(code, parts[2], iters);
      return timingSafeEqual(derived, parts[3].toLowerCase());
    }
  }
  return false;
}

async function sweepExpiredLeases(db: D1Database): Promise<number> {
  const nowIso = new Date().toISOString();
  const expired = await db
    .prepare(
      "SELECT lease_id, provider, reserved_units FROM distributed_budget_leases WHERE status = 'ACTIVE' AND expires_at <= ?1"
    )
    .bind(nowIso)
    .all<{ lease_id: string; provider: string; reserved_units: number }>()
    .catch(() => ({ results: [] }));
  const rows = expired.results || [];
  for (const r of rows) {
    await db.batch([
      db
        .prepare("UPDATE distributed_budget_leases SET status = 'EXPIRED', updated_at = ?1 WHERE lease_id = ?2 AND status = 'ACTIVE'")
        .bind(nowIso, r.lease_id),
      db
        .prepare("UPDATE distributed_provider_ledger SET reserved_units = MAX(0.0, ROUND(reserved_units - ?1, 9)), updated_at = ?2 WHERE provider = ?3")
        .bind(Number(r.reserved_units || 0), nowIso, r.provider),
    ]);
  }
  return rows.length;
}

function jsonResponse(data: unknown, status = 200, extraHeaders: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      "X-Frame-Options": "DENY",
      "Referrer-Policy": "no-referrer",
      ...extraHeaders,
    },
  });
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    const path = url.pathname;

    if (path === "/api/health") {
      return jsonResponse({
        service: "san-storyland-os-v9",
        version: "9.1",
        status: "ok",
        max_authorized_spend_pkr: 0,
        modal_hard_cap_usd: MODAL_IMMUTABLE_CAP_USD,
        remote_only: true,
        legacy_hash_auth_disabled: true,
      });
    }

    if (path === "/api/auth/bootstrap-status" && request.method === "GET") {
      const pbkdfRow = await env.DB.prepare(
        "SELECT value FROM system_config WHERE key = 'owner_password_pbkdf2'"
      ).first<{ value: string }>();
      const initialized = Boolean(pbkdfRow?.value && pbkdfRow.value.startsWith("pbkdf2$"));
      return jsonResponse({
        initialized,
        kdf_required: "PBKDF2-SHA256-100k",
        legacy_bypass_disabled: true,
        owner_email: env.OWNER_EMAIL,
      });
    }

    // Step 18: Single-use, expiring HMAC-authenticated owner bootstrap (API or Browser Ticket)
    if ((path === "/api/auth/bootstrap" || path === "/api/auth/browser-bootstrap") && request.method === "POST") {
      const existing = await env.DB.prepare(
        "SELECT value FROM system_config WHERE key = 'owner_password_pbkdf2'"
      ).first<{ value: string }>();
      if (existing?.value) {
        return jsonResponse({ error: "Owner PBKDF2 credentials already initialized (single-use bootstrap locked)." }, 409);
      }

      const rawBody = await request.text();
      let email = "";
      let code = "";

      if (path === "/api/auth/bootstrap") {
        const hmacCheck = await verifyWorkerHMAC(request, env, path, rawBody, true);
        if (!hmacCheck.valid) {
          return jsonResponse({ error: "Valid, non-expired, single-use signed bootstrap authorization required." }, 401);
        }
        const body = JSON.parse(rawBody || "{}") as { email?: string; access_code?: string };
        email = (body.email || "").trim().toLowerCase();
        code = (body.access_code || "").trim();
      } else {
        // Browser one-time ticket flow: ticket = "<expires_unix>.<nonce>.<hmac_hex>"
        const body = JSON.parse(rawBody || "{}") as {
          email?: string;
          access_code?: string;
          bootstrap_ticket?: string;
        };
        email = (body.email || "").trim().toLowerCase();
        code = (body.access_code || "").trim();
        const ticket = (body.bootstrap_ticket || "").trim();
        const parts = ticket.split(".");
        if (parts.length !== 3 || !env.WORKER_AUTH_SECRET) {
          return jsonResponse({ error: "Valid expiring bootstrap ticket required." }, 401);
        }
        const [expStr, nonce, sig] = parts;
        const expUnix = Number(expStr);
        const nowUnix = Math.floor(Date.now() / 1000);
        if (!Number.isFinite(expUnix) || expUnix <= nowUnix || expUnix - nowUnix > 900 || nonce.length < 12) {
          return jsonResponse({ error: "Bootstrap ticket expired or invalid window (max 15 min)." }, 401);
        }
        const expected = await hmacHex(env.WORKER_AUTH_SECRET, `BROWSER_BOOTSTRAP\n${email}\n${expStr}\n${nonce}`);
        if (!timingSafeEqual(expected, sig.toLowerCase())) {
          return jsonResponse({ error: "Invalid bootstrap ticket signature." }, 401);
        }
        const used = await env.DB.prepare("SELECT nonce FROM used_bootstrap_nonces WHERE nonce = ?1")
          .bind(nonce)
          .first<{ nonce: string }>();
        if (used?.nonce) {
          return jsonResponse({ error: "Bootstrap ticket already consumed." }, 409);
        }
        await env.DB.prepare(
          "INSERT INTO used_bootstrap_nonces (nonce, actor, expires_at, used_at) VALUES (?1, ?2, ?3, datetime('now'))"
        )
          .bind(nonce, email, new Date(expUnix * 1000).toISOString())
          .run();
      }

      if (email !== env.OWNER_EMAIL.toLowerCase()) {
        return jsonResponse({ error: "Unauthorized email for bootstrap." }, 403);
      }
      if (code.length < 12) {
        return jsonResponse({ error: "Access code must be at least 12 characters." }, 400);
      }

      const saltBytes = new Uint8Array(16);
      crypto.getRandomValues(saltBytes);
      const saltHex = [...saltBytes].map((b) => b.toString(16).padStart(2, "0")).join("");
      const derived = await pbkdf2Hex(code, saltHex, PBKDF2_ITERATIONS);
      const stored = `pbkdf2$${PBKDF2_ITERATIONS}$${saltHex}$${derived}`;
      await env.DB.prepare(
        "INSERT OR REPLACE INTO system_config (key, value, updated_at) VALUES ('owner_password_pbkdf2', ?1, datetime('now'))"
      )
        .bind(stored)
        .run();
      await env.DB.prepare(
        "INSERT INTO security_audit_log (event_type, actor, detail, severity, created_at) VALUES ('OWNER_BOOTSTRAP', ?1, 'Single-use PBKDF2-SHA256 owner auth initialized', 'INFO', datetime('now'))"
      )
        .bind(email)
        .run();
      return jsonResponse({ initialized: true, kdf: "PBKDF2-SHA256", single_use_locked: true }, 201);
    }

    // Step 9: Distributed Transactional Financial Firewall Authority Endpoints
    if (path.startsWith("/api/internal/firewall/") && request.method === "POST") {
      const rawBody = await request.text();
      const hmacCheck = await verifyWorkerHMAC(request, env, path, rawBody, true);
      if (!hmacCheck.valid) {
        return jsonResponse({ error: "Signed distributed firewall authorization required." }, 401);
      }
      await sweepExpiredLeases(env.DB);
      const payload = JSON.parse(rawBody || "{}") as Record<string, unknown>;
      const nowIso = new Date().toISOString();

      if (path === "/api/internal/firewall/status") {
        const [ledgerRows, activeRow] = await Promise.all([
          env.DB.prepare("SELECT * FROM distributed_provider_ledger").all<Record<string, unknown>>(),
          env.DB.prepare("SELECT COUNT(*) as cnt FROM distributed_budget_leases WHERE status = 'ACTIVE'").first<{ cnt: number }>(),
        ]);
        const ledger: Record<string, unknown> = {};
        for (const r of ledgerRows.results || []) {
          const cap = Number(r.hard_cap || 0);
          const used = Number(r.used_units || 0);
          const res = Number(r.reserved_units || 0);
          ledger[String(r.provider)] = {
            unit: r.unit,
            hard_cap: cap,
            total_free_credit: Number(r.total_free_credit || cap),
            safety_reserve: Number(r.safety_reserve || 0),
            used,
            reserved: res,
            remaining: Math.max(0, Number((cap - (used + res)).toFixed(6))),
          };
        }
        return jsonResponse({
          modal_hard_cap_usd: MODAL_IMMUTABLE_CAP_USD,
          active_leases: activeRow?.cnt || 0,
          ledger,
        });
      }

      if (path === "/api/internal/firewall/reserve") {
        const provider = String(payload.provider || "");
        const operation = String(payload.operation || "reserve");
        const units = Math.max(0, Number(payload.units || 0));
        const idempotencyKey = String(payload.idempotency_key || "");
        const workerId = String(payload.worker_id || "remote_worker");
        const jobId = payload.job_id ? String(payload.job_id) : null;
        const ttlSec = Math.min(3600, Math.max(10, Number(payload.ttl_sec || 600)));

        if (!provider || !idempotencyKey) {
          return jsonResponse({ allowed: false, reason: "provider and idempotency_key required." }, 400);
        }

        const existing = await env.DB.prepare(
          "SELECT * FROM distributed_budget_leases WHERE idempotency_key = ?1"
        )
          .bind(idempotencyKey)
          .first<Record<string, unknown>>();
        if (existing) {
          const led = await env.DB.prepare("SELECT * FROM distributed_provider_ledger WHERE provider = ?1")
            .bind(provider)
            .first<Record<string, unknown>>();
          const rem = led
            ? Math.max(0, Number(led.hard_cap) - (Number(led.used_units) + Number(led.reserved_units)))
            : 0;
          return jsonResponse({
            allowed: existing.status === "ACTIVE" || existing.status === "COMMITTED",
            idempotent_replay: true,
            lease_id: existing.lease_id,
            idempotency_key: idempotencyKey,
            provider,
            reserved_units: Number(existing.reserved_units),
            remaining_free_quota: Number(rem.toFixed(6)),
            status: existing.status,
            reason: "Idempotent lease replay returned existing reservation.",
          });
        }

        const maxCapOverride = provider === "modal_free_burst" ? MODAL_IMMUTABLE_CAP_USD : 1e12;
        const upd = await env.DB.prepare(
          `UPDATE distributed_provider_ledger
           SET reserved_units = ROUND(reserved_units + ?2, 9), updated_at = ?3
           WHERE provider = ?1
             AND ROUND(used_units + reserved_units + ?2, 9) <= ROUND(MIN(hard_cap, ?4), 9)`
        )
          .bind(provider, units, nowIso, maxCapOverride)
          .run();

        const led = await env.DB.prepare("SELECT * FROM distributed_provider_ledger WHERE provider = ?1")
          .bind(provider)
          .first<Record<string, unknown>>();

        if (!upd.meta.changes || !led) {
          const rem = led
            ? Math.max(0, Number(led.hard_cap) - (Number(led.used_units) + Number(led.reserved_units)))
            : 0;
          await env.DB.prepare(
            "INSERT INTO financial_audit_log (job_id, provider, operation, estimated_cost_pkr, decision, reason, quota_before, quota_after, created_at) VALUES (?1, ?2, ?3, 0.0, 'DENY', ?4, ?5, ?5, ?6)"
          )
            .bind(jobId, provider, operation, `Insufficient authorized ${provider} budget`, rem, nowIso)
            .run();
          return jsonResponse({
            allowed: false,
            idempotent_replay: false,
            lease_id: null,
            idempotency_key: idempotencyKey,
            provider,
            reserved_units: 0.0,
            remaining_free_quota: Number(rem.toFixed(6)),
            status: "DENIED",
            reason: `Distributed D1 authority denied '${provider}': requested=${units}, remaining_authorized=${rem.toFixed(4)}.`,
          });
        }

        const leaseId = `lease_${crypto.randomUUID().replace(/-/g, "").slice(0, 14)}`;
        const expIso = new Date(Date.now() + ttlSec * 1000).toISOString();
        await env.DB.prepare(
          `INSERT INTO distributed_budget_leases
           (lease_id, idempotency_key, job_id, worker_id, provider, operation, reserved_units, committed_units, status, expires_at, created_at, updated_at)
           VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0.0, 'ACTIVE', ?8, ?9, ?9)`
        )
          .bind(leaseId, idempotencyKey, jobId, workerId, provider, operation, units, expIso, nowIso)
          .run();

        const remAfter = Math.max(
          0,
          Number(led.hard_cap) - (Number(led.used_units) + Number(led.reserved_units))
        );
        return jsonResponse({
          allowed: true,
          idempotent_replay: false,
          lease_id: leaseId,
          idempotency_key: idempotencyKey,
          provider,
          reserved_units: units,
          remaining_free_quota: Number(remAfter.toFixed(6)),
          status: "ACTIVE",
          expires_at: expIso,
          reason: "Authorized by Cloudflare D1 distributed transactional lease authority.",
        });
      }

      if (path === "/api/internal/firewall/renew") {
        const leaseId = String(payload.lease_id || "");
        const ttlSec = Math.min(3600, Math.max(10, Number(payload.ttl_sec || 600)));
        const expIso = new Date(Date.now() + ttlSec * 1000).toISOString();
        const upd = await env.DB.prepare(
          "UPDATE distributed_budget_leases SET expires_at = ?1, updated_at = ?2 WHERE lease_id = ?3 AND status = 'ACTIVE'"
        )
          .bind(expIso, nowIso, leaseId)
          .run();
        return jsonResponse({ renewed: Boolean(upd.meta.changes), lease_id: leaseId, expires_at: expIso });
      }

      if (path === "/api/internal/firewall/reconcile") {
        const leaseId = String(payload.lease_id || "");
        const actualUnits = Math.max(0, Number(payload.actual_units || 0));
        const row = await env.DB.prepare("SELECT * FROM distributed_budget_leases WHERE lease_id = ?1")
          .bind(leaseId)
          .first<Record<string, unknown>>();
        if (!row) return jsonResponse({ reconciled: false, reason: "Lease not found" }, 404);
        if (row.status === "COMMITTED" || row.status === "RELEASED" || row.status === "REVOKED") {
          return jsonResponse({ reconciled: true, idempotent_replay: true, status: row.status });
        }
        const resUnits = row.status === "ACTIVE" ? Number(row.reserved_units || 0) : 0.0;
        const newStatus = actualUnits > 0 ? "COMMITTED" : "RELEASED";
        await env.DB.batch([
          env.DB.prepare(
            "UPDATE distributed_budget_leases SET status = ?1, committed_units = ?2, updated_at = ?3 WHERE lease_id = ?4"
          ).bind(newStatus, actualUnits, nowIso, leaseId),
          env.DB.prepare(
            "UPDATE distributed_provider_ledger SET reserved_units = MAX(0.0, ROUND(reserved_units - ?1, 9)), used_units = ROUND(used_units + ?2, 9), updated_at = ?3 WHERE provider = ?4"
          ).bind(resUnits, actualUnits, nowIso, String(row.provider)),
        ]);
        return jsonResponse({
          reconciled: true,
          lease_id: leaseId,
          released_reserved_units: resUnits,
          committed_units: actualUnits,
          status: newStatus,
        });
      }

      if (path === "/api/internal/firewall/revoke") {
        const jobId = payload.job_id ? String(payload.job_id) : null;
        const rows = jobId
          ? await env.DB.prepare(
              "SELECT lease_id, provider, reserved_units FROM distributed_budget_leases WHERE status = 'ACTIVE' AND job_id = ?1"
            )
              .bind(jobId)
              .all<{ lease_id: string; provider: string; reserved_units: number }>()
          : await env.DB.prepare(
              "SELECT lease_id, provider, reserved_units FROM distributed_budget_leases WHERE status = 'ACTIVE'"
            ).all<{ lease_id: string; provider: string; reserved_units: number }>();
        for (const r of rows.results || []) {
          await env.DB.batch([
            env.DB.prepare("UPDATE distributed_budget_leases SET status = 'REVOKED', updated_at = ?1 WHERE lease_id = ?2").bind(nowIso, r.lease_id),
            env.DB.prepare("UPDATE distributed_provider_ledger SET reserved_units = MAX(0.0, ROUND(reserved_units - ?1, 9)), updated_at = ?2 WHERE provider = ?3").bind(Number(r.reserved_units || 0), nowIso, r.provider),
          ]);
        }
        return jsonResponse({ revoked_count: (rows.results || []).length });
      }
    }

    if (path === "/api/auth/login" && request.method === "POST") {
      const body = (await request.json().catch(() => ({}))) as { email?: string; access_code?: string };
      const email = (body.email || "").trim().toLowerCase();
      const code = (body.access_code || "").trim();
      if (email !== env.OWNER_EMAIL.toLowerCase()) {
        return jsonResponse({ error: "Unauthorized account." }, 403);
      }

      const failRow = await env.DB.prepare(
        "SELECT COUNT(*) as cnt FROM security_audit_log WHERE event_type = 'AUTH_FAILURE' AND actor = ?1 AND created_at >= datetime('now', '-15 minutes')"
      )
        .bind(email)
        .first<{ cnt: number }>();
      if ((failRow?.cnt || 0) >= 5) {
        return jsonResponse({ error: "Too many failed login attempts. Try again in 15 minutes." }, 429);
      }

      const valid = await verifyOwnerCode(code, env);
      if (!valid) {
        await env.DB.prepare(
          "INSERT INTO security_audit_log (event_type, actor, detail, severity, created_at) VALUES (?1, ?2, ?3, ?4, datetime('now'))"
        )
          .bind("AUTH_FAILURE", email, "Invalid owner access code", "WARN")
          .run();
        return jsonResponse({ error: "Invalid credentials (or one-time PBKDF2 bootstrap not yet completed)." }, 401);
      }

      const rawToken = crypto.randomUUID() + "-" + crypto.randomUUID();
      const tokenHash = await sha256Hex(rawToken + env.OWNER_SESSION_SECRET);
      const expiresAt = new Date(Date.now() + 24 * 3600 * 1000).toISOString();
      await env.DB.prepare(
        "INSERT INTO owner_sessions (token_hash, owner_email, expires_at, created_at) VALUES (?1, ?2, ?3, datetime('now'))"
      )
        .bind(tokenHash, email, expiresAt)
        .run();
      return jsonResponse(
        { authenticated: true, owner_email: email },
        200,
        {
          "Set-Cookie": `${SESSION_COOKIE}=${encodeURIComponent(rawToken)}; Path=/; HttpOnly; Secure; SameSite=Strict; Max-Age=86400`,
        }
      );
    }

    if (path === "/api/auth/logout" && request.method === "POST") {
      return jsonResponse(
        { authenticated: false },
        200,
        { "Set-Cookie": `${SESSION_COOKIE}=; Path=/; HttpOnly; Secure; SameSite=Strict; Max-Age=0` }
      );
    }

    if (path.startsWith("/api/")) {
      const owner = await requireOwner(request, env);
      if (!owner) return jsonResponse({ error: "Owner authentication required." }, 401);

      if (path === "/api/dashboard/summary" && request.method === "GET") {
        await sweepExpiredLeases(env.DB);
        const [jobs, stories, qaReports, repairs, firewallLogs, killRow, ledgerRows, leasesRows] = await Promise.all([
          env.DB.prepare("SELECT * FROM production_jobs ORDER BY created_at DESC LIMIT 30").all(),
          env.DB.prepare("SELECT * FROM story_library ORDER BY created_at DESC LIMIT 30").all(),
          env.DB.prepare("SELECT * FROM quality_reports ORDER BY created_at DESC LIMIT 20").all(),
          env.DB.prepare("SELECT * FROM repair_reports ORDER BY created_at DESC LIMIT 20").all(),
          env.DB.prepare("SELECT * FROM financial_audit_log ORDER BY id DESC LIMIT 30").all(),
          env.DB.prepare("SELECT value FROM system_config WHERE key = 'emergency_kill_switch'").first<{ value: string }>(),
          env.DB.prepare("SELECT * FROM distributed_provider_ledger").all().catch(() => ({ results: [] })),
          env.DB.prepare("SELECT * FROM distributed_budget_leases WHERE status = 'ACTIVE' ORDER BY created_at DESC LIMIT 20").all().catch(() => ({ results: [] })),
        ]);
        return jsonResponse({
          owner_email: owner,
          kill_switch_active: killRow?.value === "true",
          max_authorized_spend_pkr: 0,
          modal_hard_cap_usd: MODAL_IMMUTABLE_CAP_USD,
          total_spent_pkr: 0,
          distributed_ledger: ledgerRows.results,
          active_leases: leasesRows.results,
          jobs: jobs.results,
          stories: stories.results,
          quality_reports: qaReports.results,
          repair_reports: repairs.results,
          financial_audit: firewallLogs.results,
        });
      }

      if (path === "/api/jobs" && request.method === "POST") {
        await sweepExpiredLeases(env.DB);
        const killRow = await env.DB.prepare(
          "SELECT value FROM system_config WHERE key = 'emergency_kill_switch'"
        ).first<{ value: string }>();
        if (killRow?.value === "true") {
          return jsonResponse({ error: "Emergency kill switch is active. Production blocked." }, 503);
        }
        const body = (await request.json()) as {
          topic?: string;
          language?: string;
          genre?: string;
          target_duration_sec?: number;
        };
        const topic = sanitizeTopicInput(body.topic || "");
        if (topic.length < 4) {
          return jsonResponse({ error: "Please provide a valid topic or moral (at least 4 characters)." }, 400);
        }
        const jobId = `job_${crypto.randomUUID().slice(0, 10)}`;
        const language = body.language || "urdu";
        const genre = body.genre || null;
        const duration = Math.min(600, Math.max(540, Number(body.target_duration_sec || 570)));
        const now = new Date().toISOString();

        // Step 4 & Step 9: Pre-admission distributed ledger budget check BEFORE waking Modal worker
        const modalRow = await env.DB.prepare(
          "SELECT hard_cap, used_units, reserved_units, safety_reserve FROM distributed_provider_ledger WHERE provider = 'modal_free_burst'"
        )
          .first<{ hard_cap: number; used_units: number; reserved_units: number; safety_reserve: number }>()
          .catch(() => null);
        const hardCap = modalRow ? Math.min(MODAL_IMMUTABLE_CAP_USD, Number(modalRow.hard_cap)) : MODAL_IMMUTABLE_CAP_USD;
        const remAuthorized = modalRow
          ? Math.max(0, Number((hardCap - (Number(modalRow.used_units) + Number(modalRow.reserved_units))).toFixed(4)))
          : 0.10;

        if (remAuthorized < MODAL_ESTIMATED_FULL_EPISODE_USD) {
          const waitExplain = `WAITING_FOR_AUTHORIZED_BUDGET: Full 9-10 min episode requires ~$${MODAL_ESTIMATED_FULL_EPISODE_USD.toFixed(3)}, while remaining authorized budget under strict $${hardCap.toFixed(2)} firewall is $${remAuthorized.toFixed(3)} ($0.20 safety reserve protected).`;
          const ckpt = JSON.stringify({
            admission_decision: "WAITING_FOR_AUTHORIZED_BUDGET",
            waiting_reason: waitExplain,
            estimated_render_cost_usd: MODAL_ESTIMATED_FULL_EPISODE_USD,
            remaining_authorized_budget_usd: remAuthorized,
          });
          await env.DB.prepare(
            `INSERT INTO production_jobs (id, topic, language, genre, target_duration_sec, target_fps, resolution, state, progress_pct, checkpoint_json, error_code, error_message, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 60, '1920x1080', 'PAUSED_RESOURCE_LIMIT', 15.0, ?6, 'WAITING_FOR_AUTHORIZED_BUDGET', ?7, ?8, ?8)`
          )
            .bind(jobId, topic, language, genre, duration, ckpt, waitExplain, now)
            .run();
          return jsonResponse(
            {
              job_id: jobId,
              state: "PAUSED_RESOURCE_LIMIT",
              admission_decision: "WAITING_FOR_AUTHORIZED_BUDGET",
              waiting_reason: waitExplain,
            },
            202
          );
        }

        await env.DB.prepare(
          `INSERT INTO production_jobs (id, topic, language, genre, target_duration_sec, target_fps, resolution, state, progress_pct, created_at, updated_at)
           VALUES (?1, ?2, ?3, ?4, ?5, 60, '1920x1080', 'QUEUED', 2.0, ?6, ?6)`
        )
          .bind(jobId, topic, language, genre, duration, now)
          .run();

        if (env.WORKER_BASE_URL && env.WORKER_AUTH_SECRET) {
          const workerPayload = JSON.stringify({
            job_id: jobId,
            topic,
            language,
            genre,
            target_duration_sec: duration,
            target_fps: 60,
            width: 1920,
            height: 1080,
          });
          ctx.waitUntil(
            (async () => {
              try {
                const headers = await signWorkerHeaders(
                  env.WORKER_AUTH_SECRET,
                  "POST",
                  "/api/v1/produce",
                  workerPayload
                );
                await env.DB.prepare(
                  "UPDATE production_jobs SET state = 'RESOURCE_CHECK', progress_pct = 10.0, updated_at = datetime('now') WHERE id = ?1"
                )
                  .bind(jobId)
                  .run();
                const resp = await fetch(`${env.WORKER_BASE_URL}/api/v1/produce`, {
                  method: "POST",
                  headers,
                  body: workerPayload,
                });
                const resJson = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
                const finalState = resp.ok ? String(resJson.state || "DELIVERED") : "FAILED";
                const admissionCode = String(resJson.admission_decision || "");
                const waitReason = resJson.reason ? String(resJson.reason) : null;
                await env.DB.prepare(
                  "UPDATE production_jobs SET state = ?1, progress_pct = ?2, delivery_manifest_json = ?3, checkpoint_json = ?4, error_code = ?5, error_message = ?6, updated_at = datetime('now') WHERE id = ?7"
                )
                  .bind(
                    finalState,
                    finalState === "DELIVERED" ? 100.0 : 50.0,
                    JSON.stringify(resJson.delivery_manifest || {}),
                    JSON.stringify(resJson.preflight_record || resJson.quality_report || {}),
                    admissionCode || null,
                    resp.ok ? waitReason : JSON.stringify(resJson),
                    jobId
                  )
                  .run();
              } catch (err) {
                await env.DB.prepare(
                  "UPDATE production_jobs SET state = 'FAILED', error_message = ?1, updated_at = datetime('now') WHERE id = ?2"
                )
                  .bind(String(err), jobId)
                  .run();
              }
            })()
          );
        }

        return jsonResponse({ job_id: jobId, state: "QUEUED", topic }, 201);
      }

      const jobMatch = path.match(/^\/api\/jobs\/([a-zA-Z0-9_-]+)(?:\/(pause|resume))?$/);
      if (jobMatch) {
        const [, jid, action] = jobMatch;
        if (!action && request.method === "GET") {
          const row = await env.DB.prepare("SELECT * FROM production_jobs WHERE id = ?1").bind(jid).first();
          if (!row) return jsonResponse({ error: "Job not found." }, 404);
          return jsonResponse(row);
        }
        if (action === "pause" && request.method === "POST") {
          await env.DB.prepare(
            "UPDATE production_jobs SET state = 'PAUSED_RESOURCE_LIMIT', updated_at = datetime('now') WHERE id = ?1"
          )
            .bind(jid)
            .run();
          return jsonResponse({ job_id: jid, state: "PAUSED_RESOURCE_LIMIT" });
        }
        if (action === "resume" && request.method === "POST") {
          await env.DB.prepare(
            "UPDATE production_jobs SET state = 'QUEUED', updated_at = datetime('now') WHERE id = ?1"
          )
            .bind(jid)
            .run();
          return jsonResponse({ job_id: jid, state: "QUEUED" });
        }
      }

      if (path === "/api/security/kill-switch" && request.method === "POST") {
        const body = (await request.json().catch(() => ({}))) as { active?: boolean };
        const active = Boolean(body.active);
        await env.DB.prepare(
          "INSERT OR REPLACE INTO system_config (key, value, updated_at) VALUES ('emergency_kill_switch', ?1, datetime('now'))"
        )
          .bind(active ? "true" : "false")
          .run();
        if (active) {
          const nowIso = new Date().toISOString();
          const activeLeases = await env.DB.prepare(
            "SELECT lease_id, provider, reserved_units FROM distributed_budget_leases WHERE status = 'ACTIVE'"
          ).all<{ lease_id: string; provider: string; reserved_units: number }>().catch(() => ({ results: [] }));
          for (const r of activeLeases.results || []) {
            await env.DB.batch([
              env.DB.prepare("UPDATE distributed_budget_leases SET status = 'REVOKED', updated_at = ?1 WHERE lease_id = ?2").bind(nowIso, r.lease_id),
              env.DB.prepare("UPDATE distributed_provider_ledger SET reserved_units = MAX(0.0, ROUND(reserved_units - ?1, 9)), updated_at = ?2 WHERE provider = ?3").bind(Number(r.reserved_units || 0), nowIso, r.provider),
            ]);
          }
        }
        if (env.WORKER_BASE_URL && env.WORKER_AUTH_SECRET) {
          const payload = JSON.stringify({ active });
          const headers = await signWorkerHeaders(env.WORKER_AUTH_SECRET, "POST", "/api/v1/kill-switch", payload);
          ctx.waitUntil(fetch(`${env.WORKER_BASE_URL}/api/v1/kill-switch`, { method: "POST", headers, body: payload }));
        }
        return jsonResponse({ kill_switch_active: active });
      }

      return jsonResponse({ error: "Endpoint not found." }, 404);
    }

    return new Response(DASHBOARD_HTML, {
      headers: {
        "Content-Type": "text/html; charset=utf-8",
        "X-Frame-Options": "DENY",
        "X-Content-Type-Options": "nosniff",
      },
    });
  },
};

const DASHBOARD_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>SAN Storyland — Private Owner Command Center V9.1</title>
<style>
  :root{--bg:#0f1419;--card:#182029;--border:#293544;--accent:#f59e0b;--ok:#10b981;--err:#ef4444;--txt:#e6edf3;--muted:#93a4b8;}
  *{box-sizing:border-box;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;}
  body{margin:0;background:var(--bg);color:var(--txt);min-height:100vh;}
  header{display:flex;justify-content:space-between;align-items:center;padding:16px 24px;border-bottom:1px solid var(--border);background:#121921;}
  .badge{display:inline-block;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#1e293b;color:var(--accent);border:1px solid var(--border);}
  main{max-width:1280px;margin:24px auto;padding:0 20px;display:grid;gap:20px;}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px;}
  .card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:18px;}
  h1,h2,h3{margin:0 0 10px;}
  label{display:block;font-size:13px;color:var(--muted);margin:10px 0 4px;}
  input,select,textarea{width:100%;padding:10px 12px;border-radius:8px;border:1px solid var(--border);background:#0d1217;color:var(--txt);}
  button{padding:10px 16px;border-radius:8px;border:0;font-weight:600;cursor:pointer;background:var(--accent);color:#111;}
  button.danger{background:var(--err);color:#fff;}
  button.secondary{background:#263241;color:var(--txt);}
  table{width:100%;border-collapse:collapse;font-size:13px;}
  th,td{text-align:left;padding:8px;border-bottom:1px solid var(--border);vertical-align:top;}
  .hidden{display:none;}
  .muted{color:var(--muted);font-size:13px;}
</style>
</head>
<body>
<header>
  <div>
    <strong>SAN Storyland — Autonomous Animation Intelligence OS</strong>
    <span class="badge">V9.1 · PKR 0 · $0.80 CAP · REMOTE-ONLY</span>
  </div>
  <div id="hdr-controls" class="hidden">
    <button id="kill-btn" class="danger" onclick="toggleKillSwitch()">Emergency Kill Switch</button>
    <button class="secondary" onclick="logout()">Sign Out</button>
  </div>
</header>
<main>
  <section id="login-view" class="card" style="max-width:480px;margin:40px auto;">
    <h2>Private Owner Authentication</h2>
    <p class="muted">Authorized identity: syedahmadnaveed.official@gmail.com (Strict PBKDF2-SHA256 · Legacy Hash Bypass Disabled)</p>
    <p id="boot-banner" class="muted"></p>
    <label>Owner Email</label>
    <input id="email" value="syedahmadnaveed.official@gmail.com" type="email"/>
    <label>Owner Access Code (min 12 chars)</label>
    <input id="code" type="password" placeholder="Enter private owner access code"/>
    <div id="ticket-wrap" class="hidden">
      <label>One-Time Expiring Bootstrap Ticket (First-time initialization only)</label>
      <input id="ticket" type="text" placeholder="ts.nonce.signature"/>
      <div style="margin-top:12px;"><button onclick="browserBootstrap()">Initialize Single-Use PBKDF2 Credentials</button></div>
    </div>
    <div style="margin-top:14px;"><button onclick="login()">Sign In to Command Center</button></div>
    <p id="login-msg" class="muted"></p>
  </section>

  <section id="app-view" class="hidden">
    <div class="grid">
      <div class="card">
        <h3>Create New 9–10 Minute Cartoon Episode</h3>
        <p class="muted">Strict 540s–600s waveform pacing, 9-gate Admission Control, SHA-256 CAS illustrated assets, 14-part IK rig & Viterbi lip-sync.</p>
        <label>Topic or Moral *</label>
        <textarea id="topic" rows="3" placeholder="e.g., Gaon ke imaandar barhai ki kahani, moral sachai aur hunar."></textarea>
        <label>Language</label>
        <select id="language">
          <option value="urdu">Urdu (Default)</option>
          <option value="hindi">Hindi</option>
          <option value="hindustani">Conversational Hindustani</option>
          <option value="dual">Dual Urdu + Hindi</option>
        </select>
        <label>Genre (Optional)</label>
        <input id="genre" placeholder="Auto-selected by 25-role Writers' Room"/>
        <label>Target Duration (Strict 540–600 sec = 9–10 min)</label>
        <input id="duration" type="number" value="570" min="540" max="600"/>
        <div style="margin-top:14px;"><button onclick="createJob()">Submit to Admission Controller</button></div>
        <p id="job-msg" class="muted"></p>
      </div>

      <div class="card">
        <h3>Distributed Financial Firewall & Quotas</h3>
        <p>Authorized Spend: <strong>PKR 0.00</strong> · Modal Cap: <strong>$0.80</strong> (Safety Reserve: <strong>$0.20</strong>)</p>
        <div id="ledger-box" class="muted" style="margin:8px 0;">Loading distributed D1 ledger...</div>
        <p>Active Reservations: <strong id="lease-count">0</strong> · Kill Switch: <strong id="kill-status">OFF</strong></p>
        <button class="secondary" onclick="refreshDashboard()">Refresh Live Status</button>
      </div>
    </div>

    <div class="card" style="margin-top:16px;">
      <h3>Production Admission Queue, Waiting Explanations & Private Videos</h3>
      <table>
        <thead><tr><th>Job ID</th><th>Topic</th><th>State & Admission Gate</th><th>Waiting / Gate Explanation</th><th>Actions & Output</th></tr></thead>
        <tbody id="jobs-body"></tbody>
      </table>
    </div>
  </section>
</main>
<script>
let killActive = false;
(async function checkBoot(){
  try{
    const r = await fetch('/api/auth/bootstrap-status');
    const d = await r.json();
    if(!d.initialized){
      document.getElementById('boot-banner').textContent = 'Status: Uninitialized — complete one-time expiring PBKDF2 bootstrap below.';
      document.getElementById('ticket-wrap').classList.remove('hidden');
    } else {
      document.getElementById('boot-banner').textContent = 'Status: PBKDF2-SHA256 initialized & single-use bootstrap locked.';
    }
  }catch{}
})();
async function browserBootstrap(){
  const res = await fetch('/api/auth/browser-bootstrap',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email:document.getElementById('email').value,access_code:document.getElementById('code').value,bootstrap_ticket:document.getElementById('ticket').value})});
  const d = await res.json();
  document.getElementById('login-msg').textContent = res.ok ? 'PBKDF2 credentials initialized! Click Sign In.' : (d.error || 'Bootstrap failed');
  if(res.ok) document.getElementById('ticket-wrap').classList.add('hidden');
}
async function login(){
  const res = await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email:document.getElementById('email').value,access_code:document.getElementById('code').value})});
  const d = await res.json();
  if(res.ok){ document.getElementById('login-view').classList.add('hidden'); document.getElementById('app-view').classList.remove('hidden'); document.getElementById('hdr-controls').classList.remove('hidden'); refreshDashboard(); }
  else { document.getElementById('login-msg').textContent = d.error || 'Login failed'; }
}
async function logout(){ await fetch('/api/auth/logout',{method:'POST'}); location.reload(); }
async function createJob(){
  const res = await fetch('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({topic:document.getElementById('topic').value,language:document.getElementById('language').value,genre:document.getElementById('genre').value||null,target_duration_sec:Number(document.getElementById('duration').value||570)})});
  const d = await res.json();
  document.getElementById('job-msg').textContent = d.waiting_reason ? d.waiting_reason : (res.ok ? 'Submitted job ' + d.job_id + ' (' + d.state + ')' : (d.error || 'Failed'));
  refreshDashboard();
}
async function jobAction(id, act){
  await fetch('/api/jobs/'+id+'/'+act,{method:'POST'});
  refreshDashboard();
}
async function toggleKillSwitch(){
  const res = await fetch('/api/security/kill-switch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({active:!killActive})});
  if(res.ok) refreshDashboard();
}
async function refreshDashboard(){
  const res = await fetch('/api/dashboard/summary');
  if(!res.ok) return;
  const d = await res.json();
  killActive = !!d.kill_switch_active;
  document.getElementById('kill-status').textContent = killActive ? 'ACTIVE (PAUSED)' : 'OFF';
  document.getElementById('lease-count').textContent = String((d.active_leases||[]).length);
  const led = (d.distributed_ledger||[]).map(r => {
    const rem = Math.max(0, Number(r.hard_cap) - (Number(r.used_units) + Number(r.reserved_units))).toFixed(3);
    return '<div><strong>'+r.provider+'</strong>: used '+r.used_units+' / cap '+r.hard_cap+' '+r.unit+' (reserved '+r.reserved_units+', remaining '+rem+')</div>';
  }).join('');
  document.getElementById('ledger-box').innerHTML = led || 'Ledger active.';
  const tb = document.getElementById('jobs-body');
  tb.innerHTML = (d.jobs||[]).map(j=>{
    let link = '<span class="muted">Not rendered</span>';
    try{ const m = JSON.parse(j.delivery_manifest_json||'{}'); if(m.presigned_preview_url) link = '<a style="color:#f59e0b" href="'+m.presigned_preview_url+'" target="_blank">Private Signed MP4</a>'; }catch{}
    const gate = j.error_code ? '<br/><span class="badge">'+j.error_code+'</span>' : '';
    const reason = j.error_message ? j.error_message : 'Active / Ready';
    const btns = '<button class="secondary" style="padding:4px 8px;font-size:11px;margin-right:4px" onclick="jobAction(\\''+j.id+'\\',\\'pause\\')">Pause</button><button class="secondary" style="padding:4px 8px;font-size:11px;margin-right:6px" onclick="jobAction(\\''+j.id+'\\',\\'resume\\')">Resume</button>';
    return '<tr><td>'+j.id+'</td><td>'+j.topic+'</td><td>'+j.state+gate+'<br/><span class="muted">'+Math.round(j.progress_pct||0)+'%</span></td><td class="muted">'+reason+'</td><td>'+btns+link+'</td></tr>';
  }).join('');
}
</script>
</body>
</html>`;
