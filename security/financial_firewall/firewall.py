from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from schemas.production import (
    FinancialAuthorizationDecision,
    FinancialAuthorizationRequest,
)
from security.secret_management.redactor import get_secret


class EpisodeReservation(dict):
    """
    Atomic episode compute reservation receipt supporting both dictionary indexing
    (`res["allowed"]`, `res["reserved_units"]`) and attribute access (`res.allowed`).
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"'EpisodeReservation' has no attribute '{name}'") from exc


@dataclass
class ProviderQuotaPolicy:
    provider: str
    unit: str
    free_limit: float
    used: float = 0.0
    reserved: float = 0.0
    aggregate_compute_units: float = 0.0
    wall_clock_seconds: float = 0.0
    commercial_allowed: bool = True
    no_card_verified: bool = True
    privacy_safe: bool = True
    overage_risk: bool = False

    @property
    def remaining(self) -> float:
        return max(0.0, round(self.free_limit - (self.used + self.reserved), 9))


class DistributedSQLiteLeaseAuthority:
    """
    Step 9: Cross-process atomic transactional lease authority using SQLite `BEGIN IMMEDIATE`
    file-level locking. Mirrors the Cloudflare D1 `distributed_provider_ledger` and
    `distributed_budget_leases` schema 1-to-1 so genuine multi-process / multi-worker
    distributed concurrency, idempotency keys, lease expiration, renewal, crash recovery,
    reconciliation, and emergency revocation are deterministically verifiable without
    relying on a single-process `threading.RLock`.
    """

    MODAL_IMMUTABLE_CAP_USD = 0.80

    def __init__(self, db_path: Path, initial_policies: dict[str, ProviderQuotaPolicy]) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema(initial_policies)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self, policies: dict[str, ProviderQuotaPolicy]) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS distributed_provider_ledger (
                    provider TEXT PRIMARY KEY,
                    unit TEXT NOT NULL,
                    hard_cap REAL NOT NULL,
                    used_units REAL NOT NULL DEFAULT 0.0,
                    reserved_units REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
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
                    expires_at REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            for name, p in policies.items():
                cap = (
                    min(self.MODAL_IMMUTABLE_CAP_USD, p.free_limit)
                    if name == "modal_free_burst"
                    else p.free_limit
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO distributed_provider_ledger
                    (provider, unit, hard_cap, used_units, reserved_units, updated_at)
                    VALUES (?, ?, ?, ?, 0.0, ?)
                    """,
                    (name, p.unit, cap, p.used, now_iso),
                )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _sweep_expired_in_tx(self, conn: sqlite3.Connection, now_ts: float, now_iso: str) -> int:
        rows = conn.execute(
            "SELECT lease_id, provider, reserved_units FROM distributed_budget_leases WHERE status = 'ACTIVE' AND expires_at <= ?",
            (now_ts,),
        ).fetchall()
        for r in rows:
            conn.execute(
                "UPDATE distributed_budget_leases SET status = 'EXPIRED', updated_at = ? WHERE lease_id = ?",
                (now_iso, r["lease_id"]),
            )
            conn.execute(
                "UPDATE distributed_provider_ledger SET reserved_units = MAX(0.0, ROUND(reserved_units - ?, 9)), updated_at = ? WHERE provider = ?",
                (float(r["reserved_units"]), now_iso, r["provider"]),
            )
        return len(rows)

    def reserve(
        self,
        *,
        provider: str,
        operation: str,
        units: float,
        idempotency_key: str,
        worker_id: str,
        job_id: str | None = None,
        ttl_sec: float = 600.0,
    ) -> dict[str, Any]:
        clean_units = round(max(0.0, float(units)), 9)
        now_ts = time.time()
        now_iso = datetime.now(timezone.utc).isoformat()
        exp_ts = now_ts + max(1.0, float(ttl_sec))

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            self._sweep_expired_in_tx(conn, now_ts, now_iso)

            # Idempotency check: duplicate request returns original decision without double-charging
            existing = conn.execute(
                "SELECT * FROM distributed_budget_leases WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                led = conn.execute(
                    "SELECT * FROM distributed_provider_ledger WHERE provider = ?",
                    (provider,),
                ).fetchone()
                rem = (
                    max(
                        0.0,
                        round(
                            float(led["hard_cap"])
                            - (float(led["used_units"]) + float(led["reserved_units"])),
                            9,
                        ),
                    )
                    if led
                    else 0.0
                )
                conn.execute("COMMIT;")
                return {
                    "allowed": existing["status"] in ("ACTIVE", "COMMITTED"),
                    "idempotent_replay": True,
                    "lease_id": existing["lease_id"],
                    "idempotency_key": idempotency_key,
                    "provider": provider,
                    "reserved_units": float(existing["reserved_units"]),
                    "remaining_free_quota": rem,
                    "status": existing["status"],
                    "reason": "Idempotent lease replay returned existing reservation.",
                }

            led = conn.execute(
                "SELECT * FROM distributed_provider_ledger WHERE provider = ?",
                (provider,),
            ).fetchone()
            if led is None:
                conn.execute("ROLLBACK;")
                return {
                    "allowed": False,
                    "idempotent_replay": False,
                    "lease_id": None,
                    "idempotency_key": idempotency_key,
                    "provider": provider,
                    "reserved_units": 0.0,
                    "remaining_free_quota": 0.0,
                    "status": "DENIED",
                    "reason": f"Unknown provider '{provider}' in distributed ledger.",
                }

            hard_cap = (
                min(self.MODAL_IMMUTABLE_CAP_USD, float(led["hard_cap"]))
                if provider == "modal_free_burst"
                else float(led["hard_cap"])
            )
            used = float(led["used_units"])
            reserved = float(led["reserved_units"])
            rem_before = max(0.0, round(hard_cap - (used + reserved), 9))

            if round(used + reserved + clean_units, 9) > round(hard_cap, 9):
                conn.execute("COMMIT;")
                return {
                    "allowed": False,
                    "idempotent_replay": False,
                    "lease_id": None,
                    "idempotency_key": idempotency_key,
                    "provider": provider,
                    "reserved_units": 0.0,
                    "remaining_free_quota": rem_before,
                    "status": "DENIED",
                    "reason": (
                        f"Distributed authority denied '{provider}': requested={clean_units}, "
                        f"remaining_authorized={rem_before:.4f} {led['unit']} (cap={hard_cap})."
                    ),
                }

            lease_id = f"lease_{uuid.uuid4().hex[:14]}"
            conn.execute(
                """
                UPDATE distributed_provider_ledger
                SET reserved_units = ROUND(reserved_units + ?, 9), updated_at = ?
                WHERE provider = ?
                """,
                (clean_units, now_iso, provider),
            )
            conn.execute(
                """
                INSERT INTO distributed_budget_leases
                (lease_id, idempotency_key, job_id, worker_id, provider, operation, reserved_units, committed_units, status, expires_at, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0.0, 'ACTIVE', ?, ?, ?)
                """,
                (
                    lease_id,
                    idempotency_key,
                    job_id,
                    worker_id,
                    provider,
                    operation,
                    clean_units,
                    exp_ts,
                    now_iso,
                    now_iso,
                ),
            )
            rem_after = max(0.0, round(rem_before - clean_units, 9))
            conn.execute("COMMIT;")
            return {
                "allowed": True,
                "idempotent_replay": False,
                "lease_id": lease_id,
                "idempotency_key": idempotency_key,
                "provider": provider,
                "reserved_units": clean_units,
                "remaining_free_quota": rem_after,
                "status": "ACTIVE",
                "expires_at": exp_ts,
                "reason": "Authorized by distributed transactional lease authority.",
            }
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def renew(self, lease_id: str, ttl_sec: float = 600.0) -> dict[str, Any]:
        now_ts = time.time()
        now_iso = datetime.now(timezone.utc).isoformat()
        new_exp = now_ts + max(1.0, float(ttl_sec))
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            self._sweep_expired_in_tx(conn, now_ts, now_iso)
            row = conn.execute(
                "SELECT * FROM distributed_budget_leases WHERE lease_id = ?", (lease_id,)
            ).fetchone()
            if row is None or row["status"] != "ACTIVE":
                conn.execute("COMMIT;")
                return {"renewed": False, "lease_id": lease_id, "status": row["status"] if row else "MISSING"}
            conn.execute(
                "UPDATE distributed_budget_leases SET expires_at = ?, updated_at = ? WHERE lease_id = ?",
                (new_exp, now_iso, lease_id),
            )
            conn.execute("COMMIT;")
            return {"renewed": True, "lease_id": lease_id, "expires_at": new_exp, "status": "ACTIVE"}
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def reconcile_lease(self, lease_id: str, actual_units: float) -> dict[str, Any]:
        clean_actual = round(max(0.0, float(actual_units)), 9)
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT * FROM distributed_budget_leases WHERE lease_id = ?", (lease_id,)
            ).fetchone()
            if row is None:
                conn.execute("COMMIT;")
                return {"reconciled": False, "reason": "Lease not found"}
            if row["status"] in ("COMMITTED", "RELEASED", "REVOKED"):
                conn.execute("COMMIT;")
                return {"reconciled": True, "idempotent_replay": True, "status": row["status"]}

            prov = row["provider"]
            res_u = float(row["reserved_units"]) if row["status"] == "ACTIVE" else 0.0
            new_status = "COMMITTED" if clean_actual > 0 else "RELEASED"
            conn.execute(
                "UPDATE distributed_budget_leases SET status = ?, committed_units = ?, updated_at = ? WHERE lease_id = ?",
                (new_status, clean_actual, now_iso, lease_id),
            )
            conn.execute(
                """
                UPDATE distributed_provider_ledger
                SET reserved_units = MAX(0.0, ROUND(reserved_units - ?, 9)),
                    used_units = ROUND(used_units + ?, 9),
                    updated_at = ?
                WHERE provider = ?
                """,
                (res_u, clean_actual, now_iso, prov),
            )
            conn.execute("COMMIT;")
            return {
                "reconciled": True,
                "lease_id": lease_id,
                "released_reserved_units": res_u,
                "committed_units": clean_actual,
                "status": new_status,
            }
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def revoke_all_active(self, job_id: str | None = None) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            if job_id:
                rows = conn.execute(
                    "SELECT lease_id, provider, reserved_units FROM distributed_budget_leases WHERE status = 'ACTIVE' AND job_id = ?",
                    (job_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT lease_id, provider, reserved_units FROM distributed_budget_leases WHERE status = 'ACTIVE'"
                ).fetchall()
            for r in rows:
                conn.execute(
                    "UPDATE distributed_budget_leases SET status = 'REVOKED', updated_at = ? WHERE lease_id = ?",
                    (now_iso, r["lease_id"]),
                )
                conn.execute(
                    "UPDATE distributed_provider_ledger SET reserved_units = MAX(0.0, ROUND(reserved_units - ?, 9)), updated_at = ? WHERE provider = ?",
                    (float(r["reserved_units"]), now_iso, r["provider"]),
                )
            conn.execute("COMMIT;")
            return len(rows)
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def get_ledger_snapshot(self) -> dict[str, dict[str, Any]]:
        now_ts = time.time()
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            self._sweep_expired_in_tx(conn, now_ts, now_iso)
            rows = conn.execute("SELECT * FROM distributed_provider_ledger").fetchall()
            conn.execute("COMMIT;")
            out: dict[str, dict[str, Any]] = {}
            for r in rows:
                cap = float(r["hard_cap"])
                used = float(r["used_units"])
                res = float(r["reserved_units"])
                out[r["provider"]] = {
                    "unit": r["unit"],
                    "hard_cap": cap,
                    "used": round(used, 6),
                    "reserved": round(res, 6),
                    "remaining": max(0.0, round(cap - (used + res), 6)),
                }
            return out
        finally:
            conn.close()


class RemoteCloudflareD1LeaseClient:
    """
    Step 9: HMAC-authenticated HTTP client talking to the live Cloudflare D1
    transactional reservation endpoints on `san-storyland-os-v9.san-storyland.workers.dev`.
    Coordinates atomic reservations across all independent remote Modal containers.
    """

    def __init__(self, control_plane_url: str, worker_auth_secret: str) -> None:
        self.base_url = control_plane_url.rstrip("/")
        self.secret = worker_auth_secret.encode("utf-8")

    def _signed_post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        ts = str(int(time.time()))
        nonce = secrets.token_hex(16)
        body_hash = hashlib.sha256(raw).hexdigest()
        canonical = f"POST\n{path}\n{ts}\n{nonce}\n{body_hash}".encode("utf-8")
        sig = hmac.new(self.secret, canonical, hashlib.sha256).hexdigest()
        headers = {
            "Content-Type": "application/json",
            "X-Storyland-Timestamp": ts,
            "X-Storyland-Nonce": nonce,
            "X-Storyland-Signature": sig,
        }
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(f"{self.base_url}{path}", headers=headers, content=raw)
            if resp.status_code >= 500:
                raise RuntimeError(f"Distributed D1 authority HTTP {resp.status_code}")
            return resp.json()

    def reserve(self, **kwargs: Any) -> dict[str, Any]:
        return self._signed_post("/api/internal/firewall/reserve", kwargs)

    def renew(self, lease_id: str, ttl_sec: float = 600.0) -> dict[str, Any]:
        return self._signed_post(
            "/api/internal/firewall/renew", {"lease_id": lease_id, "ttl_sec": ttl_sec}
        )

    def reconcile_lease(self, lease_id: str, actual_units: float) -> dict[str, Any]:
        return self._signed_post(
            "/api/internal/firewall/reconcile",
            {"lease_id": lease_id, "actual_units": actual_units},
        )

    def revoke_all_active(self, job_id: str | None = None) -> int:
        res = self._signed_post("/api/internal/firewall/revoke", {"job_id": job_id})
        return int(res.get("revoked_count", 0))

    def get_ledger_snapshot(self) -> dict[str, dict[str, Any]]:
        res = self._signed_post("/api/internal/firewall/status", {})
        return dict(res.get("ledger") or {})


class ZeroCostFinancialFirewall:
    """
    Centralized Fail-Closed PKR 0 Financial Firewall with Distributed Transactional Leases
    (Step 2 & Step 9).
    - Strict immutable `MODAL_HARD_CAP_USD = 0.80`: ANY unauthorized attempt to configure
      `MODAL_MAX_SPEND_USD > 0.80` or `MAX_AUTHORIZED_SPEND_PKR > 0` raises `PermissionError`!
    - Coordinates reservations across independent workers/processes via:
        1. `DistributedSQLiteLeaseAuthority` (when `authority_db_path` or `DISTRIBUTED_FIREWALL_DB_PATH` is set), or
        2. `RemoteCloudflareD1LeaseClient` (when `CONTROL_PLANE_URL` + `WORKER_AUTH_SECRET` are set in remote production).
    - Supports idempotency keys, lease expiration, lease renewal, crash recovery, duplicate
      reservation prevention, actual consumption reconciliation, and emergency revocation.
    """

    MODAL_HARD_CAP_USD = 0.80
    MODAL_PROTECTED_RESERVE_USD = 0.20
    MODAL_PER_SCENE_ESTIMATE_USD = 0.015
    MODAL_ORCHESTRATOR_OVERHEAD_USD = 0.005
    HF_CPU_PER_SCENE_ESTIMATE_MIN = 1.25
    HF_CPU_OVERHEAD_MIN = 0.50

    COMPUTE_PROVIDERS = frozenset(
        {"modal_free_burst", "huggingface_space_cpu", "cloudflare_workers_ai"}
    )

    def __init__(
        self,
        *,
        authority_db_path: Path | str | None = None,
        control_plane_url: str | None = None,
        worker_id: str | None = None,
        initial_modal_used_usd: float | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.worker_id = worker_id or f"worker_{os.getpid()}_{uuid.uuid4().hex[:6]}"

        raw_pkr_cap = float(os.environ.get("MAX_AUTHORIZED_SPEND_PKR", "0"))
        if raw_pkr_cap > 0.0:
            raise PermissionError(
                f"Unauthorized financial limit increase rejected: MAX_AUTHORIZED_SPEND_PKR={raw_pkr_cap} > 0.0."
            )
        self.max_authorized_spend_pkr: float = 0.0

        raw_modal_cap = float(os.environ.get("MODAL_MAX_SPEND_USD", "0.80"))
        if raw_modal_cap > self.MODAL_HARD_CAP_USD + 1e-9:
            raise PermissionError(
                f"Unauthorized financial firewall increase rejected (Step 2): "
                f"MODAL_MAX_SPEND_USD={raw_modal_cap} > {self.MODAL_HARD_CAP_USD:.2f}."
            )

        self.allow_local_compute: bool = (
            os.environ.get("ALLOW_LOCAL_COMPUTE", "false").lower() == "true"
        )
        self.kill_switch_active: bool = (
            os.environ.get("EMERGENCY_KILL_SWITCH", "false").lower() == "true"
        )
        self.policies: dict[str, ProviderQuotaPolicy] = self._default_verified_policies(
            initial_modal_used_usd=initial_modal_used_usd
        )
        self.aggregate_compute_units: float = 0.0
        self.wall_clock_elapsed_sec: float = 0.0
        self.provider_compute_units: dict[str, float] = {
            name: 0.0 for name in self.policies
        }
        self._reservations: dict[str, dict[str, Any]] = {}
        self._idempotency_cache: dict[str, FinancialAuthorizationDecision] = {}
        self.audit_log: list[dict[str, Any]] = []

        # Configure distributed transactional authority
        eff_db_path = authority_db_path or os.environ.get("DISTRIBUTED_FIREWALL_DB_PATH")
        eff_cp_url = control_plane_url or os.environ.get("CONTROL_PLANE_URL")
        auth_sec = get_secret("WORKER_AUTH_SECRET")

        self._sqlite_authority: DistributedSQLiteLeaseAuthority | None = None
        self._remote_d1_authority: RemoteCloudflareD1LeaseClient | None = None

        if eff_db_path:
            self._sqlite_authority = DistributedSQLiteLeaseAuthority(
                Path(eff_db_path), self.policies
            )
            self._sync_policies_from_authority()
        elif eff_cp_url and auth_sec:
            self._remote_d1_authority = RemoteCloudflareD1LeaseClient(eff_cp_url, auth_sec)
            try:
                self._sync_policies_from_authority()
            except Exception:
                pass

    def _get_authority(self) -> DistributedSQLiteLeaseAuthority | RemoteCloudflareD1LeaseClient | None:
        return self._sqlite_authority or self._remote_d1_authority

    def _sync_policies_from_authority(self) -> None:
        authority = self._get_authority()
        if authority is None:
            return
        snap = authority.get_ledger_snapshot()
        with self._lock:
            for prov, info in snap.items():
                if prov in self.policies:
                    p = self.policies[prov]
                    cap = float(info.get("hard_cap", p.free_limit))
                    if prov == "modal_free_burst":
                        cap = min(self.MODAL_HARD_CAP_USD, cap)
                    p.free_limit = cap
                    p.used = float(info.get("used", p.used))
                    p.reserved = float(info.get("reserved", p.reserved))

    @classmethod
    def _default_verified_policies(
        cls, initial_modal_used_usd: float | None = None
    ) -> dict[str, ProviderQuotaPolicy]:
        configured_modal_cap = float(os.environ.get("MODAL_MAX_SPEND_USD", "0.80"))
        if configured_modal_cap > cls.MODAL_HARD_CAP_USD + 1e-9:
            raise PermissionError(
                f"Unauthorized financial firewall increase rejected: {configured_modal_cap} > {cls.MODAL_HARD_CAP_USD}"
            )
        safe_modal_cap = max(0.0, min(cls.MODAL_HARD_CAP_USD, configured_modal_cap))
        modal_used = (
            float(initial_modal_used_usd)
            if initial_modal_used_usd is not None
            else float(os.environ.get("MODAL_VERIFIED_USED_USD", "0.0"))
        )
        return {
            "groq": ProviderQuotaPolicy(
                provider="groq",
                unit="requests_per_day",
                free_limit=950.0,
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "openrouter_free": ProviderQuotaPolicy(
                provider="openrouter_free",
                unit="requests_per_day",
                free_limit=45.0,
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "gemini_free": ProviderQuotaPolicy(
                provider="gemini_free",
                unit="requests_per_day",
                free_limit=200.0,
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=False,
            ),
            "backblaze_b2": ProviderQuotaPolicy(
                provider="backblaze_b2",
                unit="gb_storage",
                free_limit=9.5,
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "huggingface_dataset": ProviderQuotaPolicy(
                provider="huggingface_dataset",
                unit="gb_storage",
                free_limit=95.0,
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "huggingface_space_cpu": ProviderQuotaPolicy(
                provider="huggingface_space_cpu",
                unit="render_minutes",
                free_limit=1440.0,
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "cloudflare_workers": ProviderQuotaPolicy(
                provider="cloudflare_workers",
                unit="requests_per_day",
                free_limit=95000.0,
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "cloudflare_workers_ai": ProviderQuotaPolicy(
                provider="cloudflare_workers_ai",
                unit="neurons_per_day",
                free_limit=9000.0,
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "modal_free_burst": ProviderQuotaPolicy(
                provider="modal_free_burst",
                unit="usd_credit",
                free_limit=safe_modal_cap,
                used=max(0.0, modal_used),
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
        }

    def set_provider_free_limit(self, provider: str, new_limit: float) -> None:
        """
        Enforces Step 2 strict owner financial authorization lock:
        Raising `modal_free_burst` above `$0.80` autonomously is strictly forbidden.
        """
        if provider == "modal_free_burst" and float(new_limit) > self.MODAL_HARD_CAP_USD + 1e-9:
            raise PermissionError(
                f"Unauthorized financial firewall limit increase denied: "
                f"cannot raise modal_free_burst cap to ${float(new_limit):.2f} > ${self.MODAL_HARD_CAP_USD:.2f}."
            )
        with self._lock:
            if provider not in self.policies:
                raise KeyError(f"Unknown provider '{provider}'.")
            self.policies[provider].free_limit = max(0.0, float(new_limit))

    def activate_kill_switch(self, reason: str = "owner_triggered") -> None:
        with self._lock:
            self.kill_switch_active = True
            authority = self._get_authority()
            if authority is not None:
                try:
                    authority.revoke_all_active()
                    self._sync_policies_from_authority()
                except Exception:
                    pass
            self._record(None, "system", "kill_switch", 0.0, "DENY", f"Kill switch active: {reason}")

    def deactivate_kill_switch(self) -> None:
        with self._lock:
            self.kill_switch_active = False
            self._record(None, "system", "kill_switch", 0.0, "ALLOW", "Kill switch deactivated")

    def reserve_distributed_lease(
        self,
        *,
        provider: str,
        operation: str,
        units: float,
        idempotency_key: str,
        job_id: str | None = None,
        ttl_sec: float = 600.0,
    ) -> dict[str, Any]:
        """
        Step 9: Atomically reserves quota through the distributed transactional authority
        (or local transactional lock if running offline unit tests without a DB file),
        guaranteeing idempotency, TTL expiration, and cross-worker race prevention.
        """
        with self._lock:
            if self.kill_switch_active:
                return {
                    "allowed": False,
                    "lease_id": None,
                    "idempotency_key": idempotency_key,
                    "provider": provider,
                    "reserved_units": 0.0,
                    "reason": "Emergency kill switch is active.",
                }

        authority = self._get_authority()
        if authority is not None:
            res = authority.reserve(
                provider=provider,
                operation=operation,
                units=units,
                idempotency_key=idempotency_key,
                worker_id=self.worker_id,
                job_id=job_id,
                ttl_sec=ttl_sec,
            )
            try:
                self._sync_policies_from_authority()
            except Exception:
                pass
            return res

        # In-memory idempotent fallback for unit tests without DB path
        with self._lock:
            if idempotency_key in self._reservations:
                existing = self._reservations[idempotency_key]
                return dict(existing) | {"idempotent_replay": True}

            policy = self.policies.get(provider)
            unit_type = policy.unit if policy else "units"
            dec = self.authorize(
                FinancialAuthorizationRequest(
                    job_id=job_id,
                    provider=provider,
                    operation=operation,
                    units=units,
                    unit_type=unit_type,
                    estimated_cost_pkr=0.0,
                )
            )
            lease_id = f"lease_{uuid.uuid4().hex[:14]}" if dec.allowed else None
            rec = {
                "allowed": dec.allowed,
                "idempotent_replay": False,
                "lease_id": lease_id,
                "reservation_id": lease_id,
                "idempotency_key": idempotency_key,
                "provider": provider,
                "unit": unit_type,
                "reserved_units": float(units) if dec.allowed else 0.0,
                "remaining_reserved": float(units) if dec.allowed else 0.0,
                "remaining_free_quota": dec.remaining_free_quota,
                "job_id": job_id,
                "released": not dec.allowed,
                "expires_at": time.time() + ttl_sec,
                "reason": dec.reason,
            }
            self._reservations[idempotency_key] = rec
            if lease_id:
                self._reservations[lease_id] = rec
            return rec

    def renew_distributed_lease(self, lease_id: str, ttl_sec: float = 600.0) -> dict[str, Any]:
        authority = self._get_authority()
        if authority is not None:
            return authority.renew(lease_id, ttl_sec=ttl_sec)
        with self._lock:
            rec = self._reservations.get(lease_id)
            if not rec or rec.get("released"):
                return {"renewed": False, "lease_id": lease_id}
            rec["expires_at"] = time.time() + ttl_sec
            return {"renewed": True, "lease_id": lease_id, "expires_at": rec["expires_at"]}

    def reconcile_distributed_lease(self, lease_id: str, actual_units: float) -> dict[str, Any]:
        authority = self._get_authority()
        if authority is not None:
            res = authority.reconcile_lease(lease_id, actual_units=actual_units)
            try:
                self._sync_policies_from_authority()
            except Exception:
                pass
            return res
        released = self.release_unused_reservation(lease_id, actual_units=actual_units)
        return {"reconciled": True, "lease_id": lease_id, "released_units": released}

    def revoke_distributed_leases(self, job_id: str | None = None) -> int:
        authority = self._get_authority()
        if authority is not None:
            cnt = authority.revoke_all_active(job_id=job_id)
            try:
                self._sync_policies_from_authority()
            except Exception:
                pass
            return cnt
        with self._lock:
            cnt = 0
            seen: set[str] = set()
            for rec in list(self._reservations.values()):
                lid = rec.get("lease_id")
                if not lid or lid in seen or rec.get("released"):
                    continue
                if job_id is not None and rec.get("job_id") != job_id:
                    continue
                seen.add(lid)
                self.release_unused_reservation(lid)
                cnt += 1
            return cnt

    def authorize(
        self, req: FinancialAuthorizationRequest, idempotency_key: str | None = None
    ) -> FinancialAuthorizationDecision:
        with self._lock:
            if idempotency_key and idempotency_key in self._idempotency_cache:
                return self._idempotency_cache[idempotency_key]

            if self.kill_switch_active:
                return self._deny(req, "Emergency kill switch is active.")

            if req.is_local_compute and not self.allow_local_compute:
                return self._deny(req, "Local computing fallback is strictly prohibited (Section 3.9).")

            if req.estimated_cost_pkr > 0 or req.estimated_cost_pkr > self.max_authorized_spend_pkr:
                return self._deny(
                    req,
                    f"Paid operation denied: estimated_cost_pkr={req.estimated_cost_pkr} > PKR 0.",
                )

            if req.requires_payment_method:
                return self._deny(req, "Operation requires a payment method or billing upgrade.")

            if req.has_uncontrolled_overage:
                return self._deny(req, "Provider has uncontrolled overage risk.")

            policy = self.policies.get(req.provider)
            if policy is None:
                return self._deny(
                    req, f"Fail-closed: unknown or unverified provider '{req.provider}'."
                )

            if not policy.commercial_allowed:
                return self._deny(req, f"Provider '{req.provider}' is not commercially eligible.")

            if not policy.no_card_verified:
                return self._deny(req, f"Provider '{req.provider}' lacks verified no-card protection.")

            if policy.overage_risk:
                return self._deny(req, f"Provider '{req.provider}' flagged for overage risk.")

            if req.contains_private_data and not policy.privacy_safe:
                return self._deny(
                    req,
                    f"Privacy block: provider '{req.provider}' is not cleared for private production data.",
                )

            authority = self._get_authority()
            if authority is not None:
                ikey = idempotency_key or f"auth_{uuid.uuid4().hex}"
                res = authority.reserve(
                    provider=req.provider,
                    operation=req.operation,
                    units=req.units,
                    idempotency_key=ikey,
                    worker_id=self.worker_id,
                    job_id=req.job_id,
                )
                self._sync_policies_from_authority()
                if not res.get("allowed"):
                    dec = self._deny(req, str(res.get("reason") or "Distributed quota exhausted."))
                    if idempotency_key:
                        self._idempotency_cache[idempotency_key] = dec
                    return dec

                lid = str(res.get("lease_id") or f"lease_{uuid.uuid4().hex[:10]}")
                self._reservations[lid] = {
                    "reservation_id": lid,
                    "lease_id": lid,
                    "provider": req.provider,
                    "unit": policy.unit,
                    "reserved_units": float(req.units),
                    "remaining_reserved": float(req.units),
                    "job_id": req.job_id,
                    "released": False,
                }
                dec = FinancialAuthorizationDecision(
                    allowed=True,
                    reason="Authorized via distributed transactional lease authority.",
                    provider=req.provider,
                    operation=req.operation,
                    estimated_cost_pkr=0.0,
                    remaining_free_quota=float(res.get("remaining_free_quota", policy.remaining)),
                )
                if idempotency_key:
                    self._idempotency_cache[idempotency_key] = dec
                return dec

            effective_cap = (
                min(self.MODAL_HARD_CAP_USD, policy.free_limit)
                if req.provider == "modal_free_burst"
                else policy.free_limit
            )
            projected_total = round(policy.used + policy.reserved + req.units, 9)
            if projected_total > round(effective_cap, 9):
                return self._deny(
                    req,
                    f"Free quota exhausted for '{req.provider}': requested={req.units}, remaining={policy.remaining:.3f} {policy.unit}.",
                )

            before = policy.remaining
            policy.reserved = round(policy.reserved + req.units, 9)
            after = policy.remaining
            self._record(
                req.job_id,
                req.provider,
                req.operation,
                0.0,
                "ALLOW",
                f"Reserved {req.units} {policy.unit}",
                before,
                after,
            )
            dec = FinancialAuthorizationDecision(
                allowed=True,
                reason="Authorized within verified PKR 0 free quota.",
                provider=req.provider,
                operation=req.operation,
                estimated_cost_pkr=0.0,
                remaining_free_quota=after,
            )
            if idempotency_key:
                self._idempotency_cache[idempotency_key] = dec
            return dec

    def _accumulate_compute_metrics(
        self,
        policy: ProviderQuotaPolicy,
        compute_units: float,
        wall_clock_sec: float | None = None,
        force_global_compute: bool = False,
    ) -> None:
        clean_units = max(0.0, float(compute_units))
        clean_wall = max(0.0, float(wall_clock_sec or 0.0))
        policy.aggregate_compute_units = round(policy.aggregate_compute_units + clean_units, 9)
        policy.wall_clock_seconds = round(policy.wall_clock_seconds + clean_wall, 6)
        self.provider_compute_units[policy.provider] = round(
            self.provider_compute_units.get(policy.provider, 0.0) + clean_units, 9
        )
        if force_global_compute or policy.provider in self.COMPUTE_PROVIDERS:
            self.aggregate_compute_units = round(self.aggregate_compute_units + clean_units, 9)
        if clean_wall > 0.0:
            self.wall_clock_elapsed_sec = round(self.wall_clock_elapsed_sec + clean_wall, 6)

    def reconcile(
        self,
        provider: str,
        reserved_units: float,
        actual_units: float,
        job_id: str | None = None,
        operation: str = "reconcile",
        wall_clock_sec: float | None = None,
        aggregate_compute_units: float | None = None,
        lease_id: str | None = None,
    ) -> None:
        authority = self._get_authority()
        if authority is not None and lease_id:
            authority.reconcile_lease(lease_id, actual_units=actual_units)
            self._sync_policies_from_authority()
            return

        with self._lock:
            policy = self.policies.get(provider)
            if not policy:
                return
            before = policy.remaining
            clean_reserved = max(0.0, float(reserved_units))
            clean_actual = max(0.0, float(actual_units))
            committed_units = (
                max(clean_actual, max(0.0, float(aggregate_compute_units)))
                if aggregate_compute_units is not None
                else clean_actual
            )
            policy.reserved = round(max(0.0, policy.reserved - clean_reserved), 9)
            policy.used = round(policy.used + committed_units, 9)

            compute_delta = (
                max(0.0, float(aggregate_compute_units))
                if aggregate_compute_units is not None
                else clean_actual
            )
            self._accumulate_compute_metrics(
                policy,
                compute_delta,
                wall_clock_sec=wall_clock_sec,
                force_global_compute=(aggregate_compute_units is not None),
            )

            after = policy.remaining
            self._record(
                job_id,
                provider,
                operation,
                0.0,
                "RECONCILE",
                f"Released {clean_reserved}, committed {committed_units} {policy.unit}",
                before,
                after,
            )

    def estimate_and_reserve_episode(
        self,
        num_scenes: int,
        provider: str = "modal_free_burst",
        job_id: str | None = None,
        per_scene_units: float | None = None,
        overhead_units: float | None = None,
        idempotency_key: str | None = None,
    ) -> EpisodeReservation:
        if int(num_scenes) < 1:
            raise ValueError("num_scenes must be >= 1")

        scenes_count = int(num_scenes)
        with self._lock:
            policy = self.policies.get(provider)
            unit_type = policy.unit if policy is not None else "compute_units"

            if per_scene_units is not None:
                eff_per_scene = max(0.0, float(per_scene_units))
            elif provider == "modal_free_burst":
                eff_per_scene = self.MODAL_PER_SCENE_ESTIMATE_USD
            elif provider == "huggingface_space_cpu":
                eff_per_scene = self.HF_CPU_PER_SCENE_ESTIMATE_MIN
            else:
                eff_per_scene = 1.0

            if overhead_units is not None:
                eff_overhead = max(0.0, float(overhead_units))
            elif provider == "modal_free_burst":
                eff_overhead = self.MODAL_ORCHESTRATOR_OVERHEAD_USD
            elif provider == "huggingface_space_cpu":
                eff_overhead = self.HF_CPU_OVERHEAD_MIN
            else:
                eff_overhead = 0.0

            estimated_units = round(eff_overhead + scenes_count * eff_per_scene, 6)
            authority = self._get_authority()
            if authority is not None:
                ikey = idempotency_key or f"ep_{job_id or uuid.uuid4().hex[:10]}_{provider}_{scenes_count}"
                lease_res = self.reserve_distributed_lease(
                    provider=provider,
                    operation=f"episode_parallel_reservation_{scenes_count}_scenes",
                    units=estimated_units,
                    idempotency_key=ikey,
                    job_id=job_id,
                )
                lid = str(lease_res.get("lease_id") or f"resv_{uuid.uuid4().hex[:12]}")
                allowed = bool(lease_res.get("allowed"))
                reserved_amt = float(lease_res.get("reserved_units", 0.0)) if allowed else 0.0
                if allowed:
                    self._reservations[lid] = {
                        "reservation_id": lid,
                        "lease_id": lid,
                        "provider": provider,
                        "unit": unit_type,
                        "num_scenes": scenes_count,
                        "reserved_units": reserved_amt,
                        "remaining_reserved": reserved_amt,
                        "job_id": job_id,
                        "released": False,
                    }
                return EpisodeReservation(
                    reservation_id=lid,
                    lease_id=lid if allowed else None,
                    idempotency_key=ikey,
                    idempotent_replay=bool(lease_res.get("idempotent_replay", False)),
                    allowed=allowed,
                    provider=provider,
                    unit=unit_type,
                    num_scenes=scenes_count,
                    estimated_units=estimated_units,
                    reserved_units=reserved_amt,
                    remaining_free_quota=lease_res.get("remaining_free_quota"),
                    estimated_cost_pkr=0.0,
                    reason=str(lease_res.get("reason", "")),
                    job_id=job_id,
                )

            decision = self.authorize(
                FinancialAuthorizationRequest(
                    job_id=job_id,
                    provider=provider,
                    operation=f"episode_parallel_reservation_{scenes_count}_scenes",
                    units=estimated_units,
                    unit_type=unit_type,
                    estimated_cost_pkr=0.0,
                    is_local_compute=False,
                ),
                idempotency_key=idempotency_key,
            )
            reservation_id = f"resv_{uuid.uuid4().hex[:12]}"
            reserved_amt = estimated_units if decision.allowed else 0.0

            if decision.allowed:
                self._reservations[reservation_id] = {
                    "reservation_id": reservation_id,
                    "provider": provider,
                    "unit": unit_type,
                    "num_scenes": scenes_count,
                    "reserved_units": reserved_amt,
                    "remaining_reserved": reserved_amt,
                    "job_id": job_id,
                    "released": False,
                }

            return EpisodeReservation(
                reservation_id=reservation_id,
                allowed=decision.allowed,
                provider=provider,
                unit=unit_type,
                num_scenes=scenes_count,
                estimated_units=estimated_units,
                reserved_units=reserved_amt,
                remaining_free_quota=decision.remaining_free_quota,
                estimated_cost_pkr=0.0,
                reason=decision.reason,
                job_id=job_id,
            )

    def release_unused_reservation(
        self,
        reservation_or_provider: EpisodeReservation | dict[str, Any] | str,
        unused_units: float | None = None,
        actual_units: float | None = None,
        wall_clock_sec: float | None = None,
        job_id: str | None = None,
    ) -> float:
        authority = self._get_authority()
        lease_id: str | None = None
        if isinstance(reservation_or_provider, dict):
            lease_id = reservation_or_provider.get("lease_id") or reservation_or_provider.get("reservation_id")
        elif isinstance(reservation_or_provider, str) and (
            reservation_or_provider.startswith("lease_") or reservation_or_provider in self._reservations
        ):
            lease_id = reservation_or_provider

        if authority is not None and lease_id and lease_id.startswith("lease_"):
            committed = 0.0 if actual_units is None else max(0.0, float(actual_units))
            res = authority.reconcile_lease(lease_id, actual_units=committed)
            self._sync_policies_from_authority()
            rel = max(0.0, float(res.get("released_reserved_units", 0.0)) - committed)
            return round(rel, 9)

        with self._lock:
            res_id: str | None = None
            if isinstance(reservation_or_provider, dict):
                raw_id = reservation_or_provider.get("reservation_id")
                if isinstance(raw_id, str):
                    res_id = raw_id
            elif isinstance(reservation_or_provider, str) and reservation_or_provider in self._reservations:
                res_id = reservation_or_provider

            if res_id is not None:
                rec = self._reservations.get(res_id)
                if rec is None:
                    return 0.0
                rem_res = float(rec.get("remaining_reserved", 0.0))
                if rem_res <= 0.0:
                    return 0.0

                prov = str(rec["provider"])
                eff_job_id = job_id or rec.get("job_id")
                policy = self.policies.get(prov)
                if policy is None:
                    return 0.0

                before = policy.remaining
                if actual_units is not None:
                    committed = round(max(0.0, float(actual_units)), 9)
                    released = round(max(0.0, rem_res - committed), 9)
                    policy.reserved = round(max(0.0, policy.reserved - rem_res), 9)
                    policy.used = round(policy.used + committed, 9)
                    self._accumulate_compute_metrics(
                        policy,
                        committed,
                        wall_clock_sec=wall_clock_sec,
                        force_global_compute=True,
                    )
                    rec["remaining_reserved"] = 0.0
                    rec["released"] = True
                    after = policy.remaining
                    self._record(
                        eff_job_id,
                        prov,
                        "release_unused_reservation",
                        0.0,
                        "RELEASE",
                        f"Reservation {res_id}: released {released}, committed {committed} {policy.unit}",
                        before,
                        after,
                    )
                    return released

                to_release = (
                    rem_res
                    if unused_units is None
                    else round(min(rem_res, max(0.0, float(unused_units))), 9)
                )
                policy.reserved = round(max(0.0, policy.reserved - to_release), 9)
                rec["remaining_reserved"] = round(max(0.0, rem_res - to_release), 9)
                if rec["remaining_reserved"] <= 0.0:
                    rec["released"] = True
                if wall_clock_sec is not None and wall_clock_sec > 0:
                    self._accumulate_compute_metrics(policy, 0.0, wall_clock_sec=wall_clock_sec)
                after = policy.remaining
                self._record(
                    eff_job_id,
                    prov,
                    "release_unused_reservation",
                    0.0,
                    "RELEASE",
                    f"Reservation {res_id}: released {to_release} unused {policy.unit}",
                    before,
                    after,
                )
                return to_release

            if isinstance(reservation_or_provider, dict):
                if not reservation_or_provider.get("allowed"):
                    return 0.0
                prov_name = str(reservation_or_provider.get("provider", ""))
                fallback_units = float(reservation_or_provider.get("reserved_units", 0.0))
                eff_job = job_id or reservation_or_provider.get("job_id")
            else:
                prov_name = str(reservation_or_provider)
                fallback_units = None
                eff_job = job_id

            policy = self.policies.get(prov_name)
            if policy is None or policy.reserved <= 0.0:
                return 0.0

            before = policy.remaining
            if actual_units is not None:
                base_reserved = (
                    min(policy.reserved, max(0.0, float(unused_units)))
                    if unused_units is not None
                    else (
                        min(policy.reserved, max(0.0, fallback_units))
                        if fallback_units is not None
                        else policy.reserved
                    )
                )
                committed = round(max(0.0, float(actual_units)), 9)
                released = round(max(0.0, base_reserved - committed), 9)
                policy.reserved = round(max(0.0, policy.reserved - base_reserved), 9)
                policy.used = round(policy.used + committed, 9)
                self._accumulate_compute_metrics(
                    policy,
                    committed,
                    wall_clock_sec=wall_clock_sec,
                    force_global_compute=True,
                )
                after = policy.remaining
                self._record(
                    eff_job,
                    prov_name,
                    "release_unused_reservation",
                    0.0,
                    "RELEASE",
                    f"Released {released}, committed {committed} {policy.unit}",
                    before,
                    after,
                )
                return released

            requested_release = (
                max(0.0, float(unused_units))
                if unused_units is not None
                else (max(0.0, fallback_units) if fallback_units is not None else policy.reserved)
            )
            released = round(min(policy.reserved, requested_release), 9)
            policy.reserved = round(max(0.0, policy.reserved - released), 9)
            after = policy.remaining
            self._record(
                eff_job,
                prov_name,
                "release_unused_reservation",
                0.0,
                "RELEASE",
                f"Released {released} unused {policy.unit}",
                before,
                after,
            )
            return released

    def get_summary(self) -> dict[str, Any]:
        authority = self._get_authority()
        if authority is not None:
            try:
                self._sync_policies_from_authority()
            except Exception:
                pass
        with self._lock:
            return {
                "total_spent_pkr": 0.0,
                "max_authorized_spend_pkr": self.max_authorized_spend_pkr,
                "modal_hard_cap_usd": self.MODAL_HARD_CAP_USD,
                "modal_protected_reserve_usd": self.MODAL_PROTECTED_RESERVE_USD,
                "distributed_authority_mode": (
                    "cloudflare_d1_remote"
                    if self._remote_d1_authority is not None
                    else ("sqlite_cross_process" if self._sqlite_authority is not None else "in_process")
                ),
                "worker_id": self.worker_id,
                "kill_switch_active": self.kill_switch_active,
                "allow_local_compute": self.allow_local_compute,
                "aggregate_compute_units": round(self.aggregate_compute_units, 6),
                "wall_clock_elapsed_sec": round(self.wall_clock_elapsed_sec, 3),
                "aggregate_compute_by_provider": {
                    k: round(v, 6) for k, v in self.provider_compute_units.items()
                },
                "providers": {
                    name: {
                        "unit": p.unit,
                        "free_limit": p.free_limit,
                        "used": round(p.used, 4),
                        "reserved": round(p.reserved, 4),
                        "remaining": round(p.remaining, 4),
                        "aggregate_compute_units": round(p.aggregate_compute_units, 6),
                        "wall_clock_seconds": round(p.wall_clock_seconds, 3),
                        "privacy_safe": p.privacy_safe,
                        "no_card_verified": p.no_card_verified,
                    }
                    for name, p in self.policies.items()
                },
            }

    def _deny(
        self, req: FinancialAuthorizationRequest, reason: str
    ) -> FinancialAuthorizationDecision:
        with self._lock:
            self._record(
                req.job_id, req.provider, req.operation, req.estimated_cost_pkr, "DENY", reason
            )
            return FinancialAuthorizationDecision(
                allowed=False,
                reason=reason,
                provider=req.provider,
                operation=req.operation,
                estimated_cost_pkr=req.estimated_cost_pkr,
                remaining_free_quota=self.policies[req.provider].remaining
                if req.provider in self.policies
                else 0.0,
            )

    def _record(
        self,
        job_id: str | None,
        provider: str,
        operation: str,
        cost_pkr: float,
        decision: str,
        reason: str,
        quota_before: float | None = None,
        quota_after: float | None = None,
    ) -> None:
        with self._lock:
            self.audit_log.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "job_id": job_id,
                    "provider": provider,
                    "operation": operation,
                    "estimated_cost_pkr": cost_pkr,
                    "decision": decision,
                    "reason": reason,
                    "quota_before": quota_before,
                    "quota_after": quota_after,
                }
            )
