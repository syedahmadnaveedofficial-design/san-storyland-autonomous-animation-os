-- SAN Storyland Autonomous Animation Intelligence OS V9.1
-- Migration 0002: Distributed Transactional Financial Firewall, Expiring Bootstrap Nonces & Durable Admission Manifests

CREATE TABLE IF NOT EXISTS distributed_provider_ledger (
    provider TEXT PRIMARY KEY,
    unit TEXT NOT NULL,
    hard_cap REAL NOT NULL,
    total_free_credit REAL NOT NULL,
    safety_reserve REAL NOT NULL DEFAULT 0.0,
    used_units REAL NOT NULL DEFAULT 0.0,
    reserved_units REAL NOT NULL DEFAULT 0.0,
    commercial_allowed INTEGER NOT NULL DEFAULT 1,
    no_card_verified INTEGER NOT NULL DEFAULT 1,
    privacy_safe INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

-- Seed verified live resource balances (Step 2: Modal $1.00 free no-card credit, $0.70 consumed, $0.80 strict cap, $0.20 safety reserve -> $0.10 remaining authorized)
INSERT OR IGNORE INTO distributed_provider_ledger (
    provider, unit, hard_cap, total_free_credit, safety_reserve, used_units, reserved_units, commercial_allowed, no_card_verified, privacy_safe, updated_at
) VALUES
    ('modal_free_burst', 'usd_credit', 0.80, 1.00, 0.20, 0.70, 0.0, 1, 1, 1, datetime('now')),
    ('cloudflare_workers_ai', 'neurons_per_day', 9000.0, 10000.0, 1000.0, 0.0, 0.0, 1, 1, 1, datetime('now')),
    ('groq', 'requests_per_day', 950.0, 1000.0, 50.0, 0.0, 0.0, 1, 1, 1, datetime('now')),
    ('openrouter_free', 'requests_per_day', 45.0, 50.0, 5.0, 0.0, 0.0, 1, 1, 1, datetime('now')),
    ('gemini_free', 'requests_per_day', 200.0, 250.0, 50.0, 0.0, 0.0, 1, 1, 0, datetime('now')),
    ('backblaze_b2', 'gb_storage', 9.5, 10.0, 0.5, 0.55, 0.0, 1, 1, 1, datetime('now')),
    ('huggingface_dataset', 'gb_storage', 95.0, 100.0, 5.0, 0.05, 0.0, 1, 1, 1, datetime('now')),
    ('cloudflare_workers', 'requests_per_day', 95000.0, 100000.0, 5000.0, 0.0, 0.0, 1, 1, 1, datetime('now'));

-- Ensure modal_free_burst always reflects at least $0.70 verified consumed credit and strict <= $0.80 cap
UPDATE distributed_provider_ledger
SET hard_cap = 0.80,
    safety_reserve = 0.20,
    used_units = CASE WHEN used_units < 0.70 THEN 0.70 ELSE used_units END,
    updated_at = datetime('now')
WHERE provider = 'modal_free_burst';

CREATE TABLE IF NOT EXISTS distributed_budget_leases (
    lease_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    job_id TEXT,
    worker_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    operation TEXT NOT NULL,
    reserved_units REAL NOT NULL,
    committed_units REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (provider) REFERENCES distributed_provider_ledger(provider)
);

CREATE INDEX IF NOT EXISTS idx_budget_leases_status_exp ON distributed_budget_leases(status, expires_at);
CREATE INDEX IF NOT EXISTS idx_budget_leases_job ON distributed_budget_leases(job_id);

CREATE TABLE IF NOT EXISTS used_bootstrap_nonces (
    nonce TEXT PRIMARY KEY,
    actor TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    used_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_admission_manifests (
    job_id TEXT PRIMARY KEY,
    decision TEXT NOT NULL,
    admitted INTEGER NOT NULL DEFAULT 0,
    blocking_reasons_json TEXT NOT NULL,
    gates_json TEXT NOT NULL,
    asset_manifest_json TEXT NOT NULL,
    shot_manifest_json TEXT NOT NULL,
    preflight_json TEXT NOT NULL,
    resume_after_utc TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
