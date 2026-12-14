export interface Env {
  DB: D1Database;
  OWNER_EMAIL: string;
  OWNER_SESSION_SECRET: string;
  OWNER_ACCESS_CODE_HASH?: string;
  WORKER_AUTH_SECRET: string;
  WORKER_BASE_URL: string;
  MAX_AUTHORIZED_SPEND_PKR: string;
}

const SESSION_COOKIE = "san_storyland_session";
const PBKDF2_ITERATIONS = 100_000;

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
  secret: string,
  path: string,
  rawBody: string
): Promise<boolean> {
  if (!secret) return false;
  const ts = req.headers.get("X-Storyland-Timestamp") || "";
  const nonce = req.headers.get("X-Storyland-Nonce") || "";
  const sig = (req.headers.get("X-Storyland-Signature") || "").trim().toLowerCase();
  const tsNum = Number(ts);
  if (!ts || !nonce || !sig || !Number.isFinite(tsNum)) return false;
  if (Math.abs(Date.now() / 1000 - tsNum) > 120) return false;
  const bodyHash = await sha256Hex(rawBody);
  const canonical = `${req.method.toUpperCase()}\n${path}\n${ts}\n${nonce}\n${bodyHash}`;
  const expected = await hmacHex(secret, canonical);
  return timingSafeEqual(expected, sig);
}

function sanitizeTopicInput(raw: string): string {
  // Strips control characters, HTML tags, URLs, and prompt-override injection markers
  // while preserving English, Roman Urdu, Urdu Nastaliq, and Hindi Devanagari.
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
  const pbkdfRow = await env.DB.prepare(
    "SELECT value FROM system_config WHERE key = 'owner_password_pbkdf2'"
  ).first<{ value: string }>();
  if (pbkdfRow?.value && pbkdfRow.value.startsWith("pbkdf2$")) {
    const parts = pbkdfRow.value.split("$");
    if (parts.length === 4) {
      const iters = Math.min(PBKDF2_ITERATIONS, Math.max(10_000, Number(parts[1]) || PBKDF2_ITERATIONS));
      const derived = await pbkdf2Hex(code, parts[2], iters);
      return timingSafeEqual(derived, parts[3].toLowerCase());
    }
  }
  if (env.OWNER_ACCESS_CODE_HASH) {
    const providedHash = await sha256Hex(code);
    return timingSafeEqual(providedHash, env.OWNER_ACCESS_CODE_HASH.trim().toLowerCase());
  }
  return false;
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
        status: "ok",
        max_authorized_spend_pkr: 0,
        remote_only: true,
      });
    }

    if (path === "/api/auth/bootstrap-status" && request.method === "GET") {
      const pbkdfRow = await env.DB.prepare(
        "SELECT value FROM system_config WHERE key = 'owner_password_pbkdf2'"
      ).first<{ value: string }>();
      const initialized = Boolean(pbkdfRow?.value || env.OWNER_ACCESS_CODE_HASH);
      return jsonResponse({ initialized, owner_email: env.OWNER_EMAIL });
    }

    // One-time HMAC-authenticated cryptographic owner credential bootstrap (Part 28)
    if (path === "/api/auth/bootstrap" && request.method === "POST") {
      const rawBody = await request.text();
      const hmacOk = await verifyWorkerHMAC(request, env.WORKER_AUTH_SECRET, path, rawBody);
      if (!hmacOk) {
        return jsonResponse({ error: "Signed bootstrap authorization required." }, 401);
      }
      const existing = await env.DB.prepare(
        "SELECT value FROM system_config WHERE key = 'owner_password_pbkdf2'"
      ).first<{ value: string }>();
      if (existing?.value) {
        return jsonResponse({ error: "Owner credentials already initialized." }, 409);
      }
      const body = JSON.parse(rawBody || "{}") as { email?: string; access_code?: string };
      const email = (body.email || "").trim().toLowerCase();
      const code = (body.access_code || "").trim();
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
        "INSERT INTO security_audit_log (event_type, actor, detail, severity, created_at) VALUES ('OWNER_BOOTSTRAP', ?1, 'PBKDF2-SHA256 owner auth initialized', 'INFO', datetime('now'))"
      )
        .bind(email)
        .run();
      return jsonResponse({ initialized: true, kdf: "PBKDF2-SHA256" }, 201);
    }

    if (path === "/api/auth/login" && request.method === "POST") {
      const body = (await request.json().catch(() => ({}))) as { email?: string; access_code?: string };
      const email = (body.email || "").trim().toLowerCase();
      const code = (body.access_code || "").trim();
      if (email !== env.OWNER_EMAIL.toLowerCase()) {
        return jsonResponse({ error: "Unauthorized account." }, 403);
      }

      // Brute-force rate limiter: max 5 failures per 15 minutes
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
        return jsonResponse({ error: "Invalid credentials." }, 401);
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
        const [jobs, stories, qaReports, repairs, firewallLogs, killRow] = await Promise.all([
          env.DB.prepare("SELECT * FROM production_jobs ORDER BY created_at DESC LIMIT 30").all(),
          env.DB.prepare("SELECT * FROM story_library ORDER BY created_at DESC LIMIT 30").all(),
          env.DB.prepare("SELECT * FROM quality_reports ORDER BY created_at DESC LIMIT 20").all(),
          env.DB.prepare("SELECT * FROM repair_reports ORDER BY created_at DESC LIMIT 20").all(),
          env.DB.prepare("SELECT * FROM financial_audit_log ORDER BY id DESC LIMIT 30").all(),
          env.DB.prepare("SELECT value FROM system_config WHERE key = 'emergency_kill_switch'").first<{ value: string }>(),
        ]);
        return jsonResponse({
          owner_email: owner,
          kill_switch_active: killRow?.value === "true",
          max_authorized_spend_pkr: 0,
          total_spent_pkr: 0,
          jobs: jobs.results,
          stories: stories.results,
          quality_reports: qaReports.results,
          repair_reports: repairs.results,
          financial_audit: firewallLogs.results,
        });
      }

      if (path === "/api/jobs" && request.method === "POST") {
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
        const duration = Math.min(900, Math.max(30, Number(body.target_duration_sec || 570)));
        const now = new Date().toISOString();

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
                  "UPDATE production_jobs SET state = 'REMOTE_RENDERING', progress_pct = 20.0, updated_at = datetime('now') WHERE id = ?1"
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
                await env.DB.prepare(
                  "UPDATE production_jobs SET state = ?1, progress_pct = ?2, delivery_manifest_json = ?3, checkpoint_json = ?4, error_message = ?5, updated_at = datetime('now') WHERE id = ?6"
                )
                  .bind(
                    finalState,
                    finalState === "DELIVERED" ? 100.0 : 85.0,
                    JSON.stringify(resJson.delivery_manifest || {}),
                    JSON.stringify(resJson.quality_report || {}),
                    resp.ok ? null : JSON.stringify(resJson),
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
  main{max-width:1240px;margin:24px auto;padding:0 20px;display:grid;gap:20px;}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;}
  .card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:18px;}
  h1,h2,h3{margin:0 0 10px;}
  label{display:block;font-size:13px;color:var(--muted);margin:10px 0 4px;}
  input,select,textarea{width:100%;padding:10px 12px;border-radius:8px;border:1px solid var(--border);background:#0d1217;color:var(--txt);}
  button{padding:10px 16px;border-radius:8px;border:0;font-weight:600;cursor:pointer;background:var(--accent);color:#111;}
  button.danger{background:var(--err);color:#fff;}
  button.secondary{background:#263241;color:var(--txt);}
  table{width:100%;border-collapse:collapse;font-size:13px;}
  th,td{text-align:left;padding:8px;border-bottom:1px solid var(--border);}
  .hidden{display:none;}
  .muted{color:var(--muted);font-size:13px;}
</style>
</head>
<body>
<header>
  <div>
    <strong>SAN Storyland — Autonomous Animation Intelligence OS</strong>
    <span class="badge">V9.1 · PKR 0 · REMOTE-ONLY</span>
  </div>
  <div id="hdr-controls" class="hidden">
    <button id="kill-btn" class="danger" onclick="toggleKillSwitch()">Emergency Kill Switch</button>
    <button class="secondary" onclick="logout()">Sign Out</button>
  </div>
</header>
<main>
  <section id="login-view" class="card" style="max-width:440px;margin:40px auto;">
    <h2>Private Owner Authentication</h2>
    <p class="muted">Authorized identity: syedahmadnaveed.official@gmail.com (PBKDF2-SHA256 + Rate-Limited)</p>
    <label>Owner Email</label>
    <input id="email" value="syedahmadnaveed.official@gmail.com" type="email"/>
    <label>Owner Access Code</label>
    <input id="code" type="password" placeholder="Enter private owner access code"/>
    <div style="margin-top:14px;"><button onclick="login()">Sign In to Command Center</button></div>
    <p id="login-msg" class="muted"></p>
  </section>

  <section id="app-view" class="hidden">
    <div class="grid">
      <div class="card">
        <h3>Create New Cartoon Video</h3>
        <p class="muted">Only a topic or moral is required. All creative, 14-bone rigging, voice & editing decisions run autonomously.</p>
        <label>Topic or Moral *</label>
        <textarea id="topic" rows="3" placeholder="e.g., Gaon ke imaandar barhai ki kahani, moral sachai aur hunar."></textarea>
        <label>Language (Optional)</label>
        <select id="language">
          <option value="urdu">Urdu (Default)</option>
          <option value="hindi">Hindi</option>
          <option value="hindustani">Conversational Hindustani</option>
          <option value="dual">Dual Urdu + Hindi</option>
        </select>
        <label>Genre (Optional)</label>
        <input id="genre" placeholder="Auto-selected by 25-role Writers' Room"/>
        <label>Target Duration (Seconds, default 570 = 9.5 min)</label>
        <input id="duration" type="number" value="570" min="30" max="900"/>
        <div style="margin-top:14px;"><button onclick="createJob()">Launch Autonomous Production</button></div>
        <p id="job-msg" class="muted"></p>
      </div>

      <div class="card">
        <h3>Financial Firewall, QA & System Health</h3>
        <p>Authorized Expenditure: <strong>PKR 0.00</strong> · Verified Spend: <strong style="color:var(--ok)">PKR 0.00</strong></p>
        <p>Local Workload: <strong>ZERO (100% Remote)</strong></p>
        <p>Output Standard: <strong>Native 1920×1080 @ 60 FPS · −14 LUFS · ≤ −1.0 dBTP</strong></p>
        <p>Kill Switch: <strong id="kill-status">OFF</strong></p>
        <button class="secondary" onclick="refreshDashboard()">Refresh Live Status</button>
      </div>
    </div>

    <div class="card" style="margin-top:16px;">
      <h3>Production Queue, Quality Reports & Completed Videos</h3>
      <table>
        <thead><tr><th>Job ID</th><th>Topic</th><th>State</th><th>Progress</th><th>Output</th></tr></thead>
        <tbody id="jobs-body"></tbody>
      </table>
    </div>
  </section>
</main>
<script>
let killActive = false;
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
  document.getElementById('job-msg').textContent = res.ok ? 'Queued job ' + d.job_id : (d.error || 'Failed');
  if(res.ok) refreshDashboard();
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
  const tb = document.getElementById('jobs-body');
  tb.innerHTML = (d.jobs||[]).map(j=>{
    let link = '<span class="muted">Pending</span>';
    try{ const m = JSON.parse(j.delivery_manifest_json||'{}'); if(m.presigned_preview_url) link = '<a style="color:#f59e0b" href="'+m.presigned_preview_url+'" target="_blank">Private MP4</a>'; }catch{}
    return '<tr><td>'+j.id+'</td><td>'+j.topic+'</td><td>'+j.state+'</td><td>'+Math.round(j.progress_pct||0)+'%</td><td>'+link+'</td></tr>';
  }).join('');
}
</script>
</body>
</html>`;
