from __future__ import annotations

import asyncio
import math
import subprocess
import wave
from pathlib import Path

import cairo
import numpy as np
import pytest

from core.memory.creative_memory import CreativeMemoryStore
from core.orchestrator.pipeline import AutonomousProductionPipeline
from core.orchestrator.state_machine import ProductionJobRecord, ProductionStateMachine
from engines.compositing.compositor import SceneVisualCompositor
from engines.lipsync.aligner import UrduHindiLipSyncEngine
from engines.originality.inspector import OriginalityInspector
from engines.quality.inspector import IndependentQualityAssurance
from engines.rigging.skeleton import SkeletalAnimationEngine, solve_two_bone_ik
from engines.storytelling.writers_room import (
    REQUIRED_LONG_FORM_ENVIRONMENTS,
    AutonomousWritersRoom,
)
from schemas.production import (
    CharacterAppearance,
    FinancialAuthorizationRequest,
    JobCreateRequest,
    LanguageCode,
    ProductionState,
    SceneSpec,
    Screenplay,
    VisemeFrame,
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


def test_scene_visual_compositor_perspective_and_lighting():
    compositor = SceneVisualCompositor()

    # Perspective scaling must strictly grow from far ground plane toward foreground
    far_scale = compositor.compute_perspective_scale(0.60, base_scale=1.0)
    mid_scale = compositor.compute_perspective_scale(0.78, base_scale=1.0)
    near_scale = compositor.compute_perspective_scale(0.92, base_scale=1.0)
    assert far_scale < mid_scale < near_scale
    assert math.isclose(mid_scale, 1.0, rel_tol=1e-6)

    # Create a warm golden-hour background surface (brighter on the right)
    w, h = 320, 180
    bg_surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    bg_ctx = cairo.Context(bg_surf)
    grad = cairo.LinearGradient(0, 0, w, 0)
    grad.add_color_stop_rgb(0.0, 0.45, 0.30, 0.22)
    grad.add_color_stop_rgb(1.0, 0.96, 0.78, 0.44)
    bg_ctx.set_source(grad)
    bg_ctx.rectangle(0, 0, w, h)
    bg_ctx.fill()

    profile = compositor.analyze_background(bg_surf)
    assert profile.warmth > 0.1
    assert profile.light_dir_x > 0.0
    assert 0.0 < profile.luminance < 1.0

    # Verify contact/cast shadow and unified lighting integration measurably paint the frame
    before = bytes(bg_surf.get_data())
    compositor.draw_contact_and_cast_shadow(bg_ctx, w * 0.5, h * 0.82, scale=0.6, time_of_day="dawn")
    compositor.apply_lighting_integration(bg_ctx, w, h, time_of_day="dawn", weather="winter_fog")
    bg_surf.flush()
    after = bytes(bg_surf.get_data())
    assert after != before


def test_lipsync_formant_alignment_and_speaker_lock(tmp_path: Path):
    sr = 16000

    def _tone(freq_hz: float, dur_sec: float, amp: float = 0.65) -> np.ndarray:
        t = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
        return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)

    silence = np.zeros(int(sr * 0.15), dtype=np.float32)
    # Construct distinct spectral bands: silence -> low formant (400 Hz) -> mid formant (1600 Hz) -> fricative (4800 Hz) -> silence
    signal = np.concatenate(
        [
            silence,
            _tone(400.0, 0.25),
            _tone(1600.0, 0.25),
            _tone(4800.0, 0.25),
            silence,
        ]
    )
    pcm = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)

    wav_path = tmp_path / "formant_probe.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    engine = UrduHindiLipSyncEngine()
    frames = engine.align_audio_to_visemes(
        wav_path=wav_path,
        text="Oonchi chai shuru karein!",
        speaker_id="char_kareem",
        fps=60,
        start_offset_sec=0.0,
    )
    assert len(frames) >= 55

    # Leading & trailing silence MUST be REST with jaw_open == 0.0
    assert frames[0].viseme == "REST" and frames[0].jaw_open == 0.0
    assert frames[-1].viseme == "REST" and frames[-1].jaw_open == 0.0

    # Spectral formant bands should classify into matching viseme families
    low_band_visemes = {f.viseme for f in frames if 0.18 <= f.time_sec <= 0.36}
    mid_band_visemes = {f.viseme for f in frames if 0.43 <= f.time_sec <= 0.61}
    high_band_visemes = {f.viseme for f in frames if 0.68 <= f.time_sec <= 0.86}

    assert low_band_visemes & {"OO", "OH"}
    assert "EE" in mid_band_visemes
    assert high_band_visemes & {"SH", "FV"}

    # Strict speaker-lock validation passes when only expected speaker moves
    lock_ok = engine.validate_speaker_lock(frames, expected_speaker_id="char_kareem")
    assert lock_ok["speaker_lock_valid"] is True
    assert lock_ok["silent_speaker_violations"] == 0
    assert lock_ok["active_frames_expected_speaker"] > 20

    # Injecting a moving frame for a non-speaking character MUST fail speaker-lock check
    corrupted = list(frames) + [
        VisemeFrame(time_sec=0.5, viseme="AA", jaw_open=0.72, speaker_id="char_bilal")
    ]
    lock_fail = engine.validate_speaker_lock(corrupted, expected_speaker_id="char_kareem")
    assert lock_fail["speaker_lock_valid"] is False
    assert lock_fail["silent_speaker_violations"] == 1
    assert "char_bilal" in lock_fail["violating_speakers"]


def test_qa_fail_closed_vision_and_dbtp_parsing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    qa = IndependentQualityAssurance()
    dummy_mp4 = tmp_path / "dummy.mp4"
    dummy_mp4.write_bytes(b"0000")

    # 1. Verify True Peak (dBTP / dBFS) vs Sample Peak parsing from ebur128 Summary block
    fake_ebur128_stderr = (
        "[Parsed_ebur128_0 @ 0x1] Summary:\n"
        "  Integrated loudness:\n"
        "    I:         -14.2 LUFS\n"
        "    Threshold: -24.5 LUFS\n"
        "  Sample peak:\n"
        "    Peak:       -1.8 dBFS\n"
        "  True peak:\n"
        "    Peak:       -1.1 dBTP\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0] if args else [], returncode=0, stdout="", stderr=fake_ebur128_stderr
        ),
    )
    loudness = qa.measure_encoded_loudness(dummy_mp4)
    assert loudness["integrated_lufs"] == -14.2
    assert loudness["true_peak_dbtp"] == -1.1
    assert loudness["sample_peak_dbfs"] == -1.8

    # 2. Verify fail-closed Vision QA: vision_checked=False when run_vision_qa=True MUST NOT pass
    char = CharacterAppearance(
        character_id="c_kareem",
        name="Chacha Kareem",
        role="protagonist",
        gender="elder_male",
        age_group="elder",
        archetype="chai_wala",
        clothing_style="kurta_shalwar_shawl",
        voice_profile_id="urdu_elder_male",
    )
    scenes = [
        SceneSpec(
            scene_id=f"sc_{i:02d}",
            scene_number=i,
            location="Village Chai Stall",
            environment_preset="winter_village_chai_stall",
            characters=["c_kareem"],
            shot_duration_sec=10.0,
        )
        for i in range(1, 9)
    ]
    screenplay = Screenplay(
        screenplay_id="sp_qa_test",
        job_id="job_qa_test",
        title="QA Fail-Closed Test",
        language=LanguageCode.URDU,
        genre="moral_emotional_comedy",
        moral="Honesty matters.",
        synopsis="Test synopsis",
        characters=[char],
        scenes=scenes,
        estimated_duration_sec=80.0,
        word_count=250,
    )

    monkeypatch.setattr(
        qa,
        "probe_video",
        lambda _p: {
            "width": 1920,
            "height": 1080,
            "fps": 60.0,
            "video_codec": "h264",
            "audio_codec": "aac",
            "audio_sample_rate": 48000,
            "audio_channels": 2,
            "duration_sec": 80.0,
            "size_bytes": 1_500_000,
        },
    )
    monkeypatch.setattr(
        qa,
        "measure_temporal_motion",
        lambda _p, _d=None: {
            "motion_checked": True,
            "frames_sampled": 4,
            "inter_frame_diffs": [10.2, 11.4, 9.8],
            "mean_inter_frame_diff": 10.467,
            "max_inter_frame_diff": 11.4,
            "static_slideshow_detected": False,
        },
    )
    monkeypatch.setattr(
        qa,
        "inspect_keyframes_with_vision",
        lambda _p, _d: {
            "vision_checked": False,
            "vision_gate_status": "UNVERIFIED",
            "visual_score": None,
            "overall_visual_score": None,
            "notes": "Simulated vision provider unavailable",
        },
    )

    report_fail_closed = qa.inspect_final_production(
        job_id="job_qa_test",
        screenplay=screenplay,
        final_mp4=dummy_mp4,
        originality_report={"originality_score": 92.0, "passed": True},
        voice_metadata=[{"neural_verified": True}],
        firewall_summary={"total_spent_pkr": 0.0},
        run_vision_qa=True,
    )
    assert report_fail_closed.technical_pass is True
    assert report_fail_closed.overall_pass is False
    assert report_fail_closed.visual_animation_score == 0.0
    assert report_fail_closed.metrics["vision_gate_status"] == "UNVERIFIED"
    assert any(d.target_component == "vision_qa" for d in report_fail_closed.defects)

    # Explicit offline CI mode (run_vision_qa=False) passes cleanly
    report_offline_ci = qa.inspect_final_production(
        job_id="job_qa_test",
        screenplay=screenplay,
        final_mp4=dummy_mp4,
        originality_report={"originality_score": 92.0, "passed": True},
        voice_metadata=[{"neural_verified": True}],
        firewall_summary={"total_spent_pkr": 0.0},
        run_vision_qa=False,
    )
    assert report_offline_ci.overall_pass is True


@pytest.mark.asyncio
async def test_writers_room_long_form_12_scene_structure():
    class _OfflineStubLLM:
        async def complete_json(self, *args, **kwargs):
            raise RuntimeError("Offline CI mode — exercise deterministic long-form structure")

    mem = CreativeMemoryStore()
    room = AutonomousWritersRoom(_OfflineStubLLM(), mem, OriginalityInspector())

    winner, concepts = await room.run_concept_tournament(
        topic="Sardi mein ek gareeb chai wale ki imaandari",
        language=LanguageCode.URDU,
    )
    assert len(concepts) >= 3

    story = await room.write_full_story(
        concept=winner,
        language=LanguageCode.URDU,
        target_duration_sec=570,
    )
    acts = story["acts"]
    assert len(acts) >= 12
    total_lines = sum(len(act.get("dialogue", [])) for act in acts)
    assert total_lines >= 64
    assert story["word_count"] >= 1100
    env_presets = {act.get("environment_preset") for act in acts}
    assert set(REQUIRED_LONG_FORM_ENVIRONMENTS).issubset(env_presets)


@pytest.mark.asyncio
async def test_native_1080p60_pipeline_end_to_end_ci():
    fw = ZeroCostFinancialFirewall()
    mem = CreativeMemoryStore()
    pipe = AutonomousProductionPipeline(firewall=fw, memory=mem, strict_neural_tts=False)

    # Keep offline GitHub Actions CI independent of external Vision API keys
    orig_inspect = pipe.qa.inspect_final_production
    pipe.qa.inspect_final_production = lambda *args, **kwargs: orig_inspect(
        *args, **{**kwargs, "run_vision_qa": False}
    )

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
