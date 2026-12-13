from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from core.memory.creative_memory import CreativeMemoryStore
from core.orchestrator.pipeline import AutonomousProductionPipeline
from core.orchestrator.state_machine import ProductionJobRecord, ProductionStateMachine
from engines.originality.inspector import OriginalityInspector
from engines.rigging.skeleton import SkeletalAnimationEngine, solve_two_bone_ik
from schemas.production import (
    FinancialAuthorizationRequest,
    JobCreateRequest,
    LanguageCode,
    ProductionState,
)
from security.authentication.hmac_auth import ReplayProtectedHMACAuth
from security.financial_firewall.firewall import ZeroCostFinancialFirewall
from security.secret_management.redactor import redact_secrets


def test_financial_firewall_fail_closed_pkr_zero():
    fw = ZeroCostFinancialFirewall()

    # Paid operation MUST be denied
    paid = fw.authorize(
        FinancialAuthorizationRequest(
            provider="groq", operation="llm", units=1, unit_type="requests_per_day", estimated_cost_pkr=50.0
        )
    )
    assert not paid.allowed

    # Local compute fallback MUST be denied
    local = fw.authorize(
        FinancialAuthorizationRequest(
            provider="huggingface_space_cpu", operation="render", units=1, unit_type="render_minutes", is_local_compute=True
        )
    )
    assert not local.allowed

    # Unknown provider MUST be denied fail-closed
    unknown = fw.authorize(
        FinancialAuthorizationRequest(
            provider="unverified_cloud", operation="gpu", units=1, unit_type="min"
        )
    )
    assert not unknown.allowed

    # Private data to unpaid Gemini tier MUST be denied
    priv_gemini = fw.authorize(
        FinancialAuthorizationRequest(
            provider="gemini_free", operation="llm", units=1, unit_type="requests_per_day", contains_private_data=True
        )
    )
    assert not priv_gemini.allowed

    # Verified free Groq request MUST be allowed and tracked
    ok = fw.authorize(
        FinancialAuthorizationRequest(
            provider="groq", operation="llm", units=1, unit_type="requests_per_day", contains_private_data=True
        )
    )
    assert ok.allowed
    assert fw.get_summary()["total_spent_pkr"] == 0.0

    # Kill switch blocks everything
    fw.activate_kill_switch("test")
    blocked = fw.authorize(
        FinancialAuthorizationRequest(provider="groq", operation="llm", units=1, unit_type="requests_per_day")
    )
    assert not blocked.allowed


def test_hmac_auth_and_replay_protection():
    auth = ReplayProtectedHMACAuth(secret="super_secret_test_key_v91_123456")
    body = b'{"topic":"test"}'
    headers = auth.sign_request("POST", "/api/v1/produce", body)

    ok, _ = auth.verify_request(
        "POST",
        "/api/v1/produce",
        body,
        headers["X-Storyland-Timestamp"],
        headers["X-Storyland-Nonce"],
        headers["X-Storyland-Signature"],
    )
    assert ok

    # Exact replay MUST be rejected
    ok_replay, reason = auth.verify_request(
        "POST",
        "/api/v1/produce",
        body,
        headers["X-Storyland-Timestamp"],
        headers["X-Storyland-Nonce"],
        headers["X-Storyland-Signature"],
    )
    assert not ok_replay
    assert "Replay" in reason


def test_secret_redactor():
    sample = "Failed with Bearer abcdefghijklmnopqrstuvwxyz123456 and gsk_1234567890abcdefghij"
    redacted = redact_secrets(sample)
    assert "gsk_" not in redacted
    assert "abcdefghijklmnopqrstuvwxyz" not in redacted


def test_state_machine_prevents_unvalidated_delivery():
    sm = ProductionStateMachine()
    job = ProductionJobRecord(job_id="j1", topic="test")
    job.state = ProductionState.READY_FOR_DELIVERY
    with pytest.raises(PermissionError):
        sm.transition(job, ProductionState.DELIVERED, "attempt bypass")


def test_two_bone_ik_and_rig_pose():
    joint, eff = solve_two_bone_ik((0.0, 0.0), (80.0, 20.0), 54.0, 50.0)
    assert joint != (0.0, 0.0)
    assert eff[0] > 0
    rig = SkeletalAnimationEngine()
    pose = rig.evaluate_pose(1.2, "stir_pot", "happiness", True, "AA", 0.7)
    assert pose.viseme == "AA"
    silent_pose = rig.evaluate_pose(1.2, "talk_open", "neutral", False, "AA", 0.7)
    assert silent_pose.viseme == "REST"
    assert silent_pose.jaw_open == 0.0


def test_originality_inspector():
    insp = OriginalityInspector()
    prior = ["Chacha Kareem ne sardi ki subah chai banayi aur imandari dikhayi."]
    dup = insp.inspect("Chacha Kareem ne sardi ki subah chai banayi aur imandari dikhayi.", prior)
    assert not dup["passed"]
    fresh = insp.inspect("Pahadon ke beech ek chhote se school mein naye ustad ne kitab kholi.", prior)
    assert fresh["passed"]


@pytest.mark.asyncio
async def test_native_1080p60_pipeline_end_to_end_ci():
    fw = ZeroCostFinancialFirewall()
    mem = CreativeMemoryStore()
    pipe = AutonomousProductionPipeline(firewall=fw, memory=mem, strict_neural_tts=False)
    req = JobCreateRequest(
        topic="Sardi mein ek gareeb chai wale ki kahani, moral imaandari.",
        language=LanguageCode.URDU,
        target_duration_sec=30,
        target_fps=60,
        width=1920,
        height=1080,
    )
    job = ProductionJobRecord(job_id="ci_test_001", topic=req.topic)
    res = await pipe.execute_job(
        job,
        req,
        upload_to_private_storage=False,
        allow_test_fixture_audio=True,
    )
    # In CI without neural TTS weights, QA strictly catches non-neural voice fixture
    # while validating 1920x1080 @ 60 FPS, 48kHz stereo, and PKR 0 firewall!
    qa = res["quality_report"]
    assert qa["technical_pass"] is True
    assert qa["metrics"]["ffprobe"]["width"] == 1920
    assert qa["metrics"]["ffprobe"]["height"] == 1080
    assert qa["metrics"]["ffprobe"]["fps"] >= 59.5
    assert qa["metrics"]["ffprobe"]["audio_sample_rate"] == 48000
    assert qa["metrics"]["ffprobe"]["audio_channels"] == 2
