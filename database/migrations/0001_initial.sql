-- SAN Storyland Autonomous Animation Intelligence OS V9.1
-- Isolated Cloudflare D1 Production Schema (Private Production State)

CREATE TABLE IF NOT EXISTS system_config (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

INSERT OR IGNORE INTO system_config (key, value, updated_at) VALUES
    ('emergency_kill_switch', 'false', datetime('now')),
    ('max_authorized_spend_pkr', '0', datetime('now')),
    ('allow_local_compute', 'false', datetime('now')),
    ('default_resolution', '1920x1080', datetime('now')),
    ('default_fps', '60', datetime('now'));

CREATE TABLE IF NOT EXISTS production_jobs (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT 'urdu',
    genre TEXT,
    target_duration_sec INTEGER NOT NULL DEFAULT 570,
    target_fps INTEGER NOT NULL DEFAULT 60,
    resolution TEXT NOT NULL DEFAULT '1920x1080',
    state TEXT NOT NULL DEFAULT 'QUEUED',
    previous_state TEXT,
    progress_pct REAL NOT NULL DEFAULT 0.0,
    retry_count INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 3,
    checkpoint_json TEXT,
    error_code TEXT,
    error_message TEXT,
    story_id TEXT,
    delivery_manifest_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_state ON production_jobs(state);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON production_jobs(created_at DESC);

CREATE TABLE IF NOT EXISTS job_state_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    from_state TEXT,
    to_state TEXT NOT NULL,
    reason TEXT,
    metadata_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES production_jobs(id)
);

CREATE TABLE IF NOT EXISTS story_library (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    title TEXT NOT NULL,
    topic TEXT NOT NULL,
    moral TEXT NOT NULL,
    genre TEXT NOT NULL,
    language TEXT NOT NULL,
    concept_hash TEXT NOT NULL,
    synopsis TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    originality_score REAL NOT NULL,
    storage_key TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS character_library (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    archetype TEXT NOT NULL,
    gender TEXT NOT NULL,
    age_group TEXT NOT NULL,
    clothing_style TEXT NOT NULL,
    palette_json TEXT NOT NULL,
    rig_profile_json TEXT NOT NULL,
    voice_profile_id TEXT NOT NULL,
    reusable INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS voice_library (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    language TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    speaker_style TEXT NOT NULL,
    pitch_shift REAL NOT NULL DEFAULT 0.0,
    speaking_rate REAL NOT NULL DEFAULT 1.0,
    license TEXT NOT NULL,
    validated INTEGER NOT NULL DEFAULT 0,
    benchmark_notes TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quality_reports (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    storytelling_score REAL NOT NULL,
    visual_animation_score REAL NOT NULL,
    voice_audio_score REAL NOT NULL,
    technical_pass INTEGER NOT NULL,
    overall_pass INTEGER NOT NULL,
    defects_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS repair_reports (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    defect_type TEXT NOT NULL,
    target_component TEXT NOT NULL,
    action_taken TEXT NOT NULL,
    resolved INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS financial_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT,
    provider TEXT NOT NULL,
    operation TEXT NOT NULL,
    estimated_cost_pkr REAL NOT NULL,
    decision TEXT NOT NULL,
    reason TEXT NOT NULL,
    quota_before REAL,
    quota_after REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS provider_quotas (
    provider TEXT PRIMARY KEY,
    unit TEXT NOT NULL,
    free_limit REAL NOT NULL,
    used_amount REAL NOT NULL DEFAULT 0.0,
    reserved_amount REAL NOT NULL DEFAULT 0.0,
    period TEXT NOT NULL,
    commercial_allowed INTEGER NOT NULL DEFAULT 1,
    no_card_verified INTEGER NOT NULL DEFAULT 1,
    privacy_safe INTEGER NOT NULL DEFAULT 1,
    reset_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS security_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    ip_hash TEXT,
    detail TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'INFO',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS owner_sessions (
    token_hash TEXT PRIMARY KEY,
    owner_email TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);
