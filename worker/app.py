from __future__ import annotations

import asyncio
import uuid
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request

from core.orchestrator.pipeline import AutonomousProductionPipeline
from core.orchestrator.state_machine import ProductionJobRecord
from schemas.production import JobCreateRequest
from security.authentication.hmac_auth import ReplayProtectedHMACAuth
from security.financial_firewall.firewall import ZeroCostFinancialFirewall
from security.secret_management.redactor import get_secret, redact_secrets

app = FastAPI(
    title="SAN Storyland V9.1 Remote Render Worker",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

firewall = ZeroCostFinancialFirewall()
pipeline = AutonomousProductionPipeline(firewall=firewall, strict_neural_tts=True)
_concurrency_lock = asyncio.Semaphore(1)
_active_jobs: dict[str, dict[str, Any]] = {}


def _get_auth() -> ReplayProtectedHMACAuth:
    secret = get_secret("WORKER_AUTH_SECRET", required=True)
    assert secret is not None
    return ReplayProtectedHMACAuth(secret=secret, max_skew_sec=120, rate_limit_per_min=30)


_auth: ReplayProtectedHMACAuth | None = None


def _require_hmac(
    request: Request,
    raw_body: bytes,
    ts: str | None,
    nonce: str | None,
    sig: str | None,
) -> None:
    global _auth
    if _auth is None:
        _auth = _get_auth()
    ok, reason = _auth.verify_request(request.method, request.url.path, raw_body, ts, nonce, sig)
    if not ok:
        raise HTTPException(status_code=401, detail=reason)


@app.get("/")
async def public_health() -> dict[str, str]:
    return {"service": "san-storyland-render-worker", "version": "9.1.0", "status": "ok"}


@app.post("/api/v1/kill-switch")
async def set_kill_switch(
    request: Request,
    x_storyland_timestamp: str | None = Header(default=None),
    x_storyland_nonce: str | None = Header(default=None),
    x_storyland_signature: str | None = Header(default=None),
) -> dict[str, Any]:
    raw = await request.body()
    _require_hmac(request, raw, x_storyland_timestamp, x_storyland_nonce, x_storyland_signature)
    body = await request.json()
    active = bool(body.get("active", True))
    if active:
        firewall.activate_kill_switch("remote_owner_command")
    else:
        firewall.deactivate_kill_switch()
    return {"kill_switch_active": firewall.kill_switch_active}


@app.get("/api/v1/status")
async def worker_status(
    request: Request,
    x_storyland_timestamp: str | None = Header(default=None),
    x_storyland_nonce: str | None = Header(default=None),
    x_storyland_signature: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_hmac(request, b"", x_storyland_timestamp, x_storyland_nonce, x_storyland_signature)
    return {
        "worker": "san-storyland-render-worker-v9",
        "firewall": firewall.get_summary(),
        "active_jobs_count": len(_active_jobs),
    }


@app.post("/api/v1/preflight")
async def preflight_admission_check(
    request: Request,
    x_storyland_timestamp: str | None = Header(default=None),
    x_storyland_nonce: str | None = Header(default=None),
    x_storyland_signature: str | None = Header(default=None),
) -> dict[str, Any]:
    """
    Step 21: HMAC-authenticated Preflight Admission Check.
    Evaluates Gates A-G, asset contracts, 540-600s waveform duration, Vision QA readiness,
    and distributed financial budget WITHOUT launching expensive pixel rendering.
    """
    raw = await request.body()
    _require_hmac(request, raw, x_storyland_timestamp, x_storyland_nonce, x_storyland_signature)
    if firewall.kill_switch_active:
        raise HTTPException(status_code=503, detail="Emergency kill switch is active.")

    payload = await request.json()
    job_id = str(payload.get("job_id") or f"preflight_{uuid.uuid4().hex[:8]}")
    req_fields = {
        k: v
        for k, v in payload.items()
        if k in {"topic", "language", "genre", "target_duration_sec", "target_fps", "width", "height"}
    }
    req = JobCreateRequest(**req_fields)
    job = ProductionJobRecord(
        job_id=job_id,
        topic=req.topic,
        language=req.language.value,
        genre=req.genre,
        target_duration_sec=req.target_duration_sec,
        target_fps=req.target_fps,
        resolution=f"{req.width}x{req.height}",
    )
    return await pipeline.execute_job(
        job,
        req,
        upload_to_private_storage=bool(payload.get("upload_manifests", False)),
        preflight_only=True,
        require_parallel_modal_budget=True,
    )


@app.post("/api/v1/produce")
async def produce_video(
    request: Request,
    x_storyland_timestamp: str | None = Header(default=None),
    x_storyland_nonce: str | None = Header(default=None),
    x_storyland_signature: str | None = Header(default=None),
) -> dict[str, Any]:
    raw = await request.body()
    _require_hmac(request, raw, x_storyland_timestamp, x_storyland_nonce, x_storyland_signature)

    if firewall.kill_switch_active:
        raise HTTPException(status_code=503, detail="Emergency kill switch is active.")

    payload = await request.json()
    job_id = str(payload.get("job_id") or f"job_{uuid.uuid4().hex[:10]}")
    preflight_only = bool(payload.get("preflight_only", False))
    req_fields = {
        k: v
        for k, v in payload.items()
        if k in {"topic", "language", "genre", "target_duration_sec", "target_fps", "width", "height"}
    }
    req = JobCreateRequest(**req_fields)

    if _concurrency_lock.locked():
        raise HTTPException(status_code=429, detail="Worker busy: concurrency limit (1) reached.")

    async with _concurrency_lock:
        job = ProductionJobRecord(
            job_id=job_id,
            topic=req.topic,
            language=req.language.value,
            genre=req.genre,
            target_duration_sec=req.target_duration_sec,
            target_fps=req.target_fps,
            resolution=f"{req.width}x{req.height}",
        )
        _active_jobs[job_id] = {"state": job.state.value}
        try:
            result = await pipeline.execute_job(
                job,
                req,
                upload_to_private_storage=True,
                preflight_only=preflight_only,
                require_parallel_modal_budget=True,
            )
            _active_jobs[job_id] = {"state": result.get("state")}
            return result
        except Exception as exc:
            safe_err = redact_secrets(str(exc))
            _active_jobs[job_id] = {"state": "FAILED", "error": safe_err}
            raise HTTPException(status_code=500, detail=safe_err)
        finally:
            _active_jobs.pop(job_id, None)
