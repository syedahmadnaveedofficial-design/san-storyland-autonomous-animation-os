from __future__ import annotations

import io
import math
import multiprocessing
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core.memory.asset_cache import ContentAddressableAssetCache
from core.memory.creative_memory import CreativeMemoryStore
from core.orchestrator.admission_control import ProductionAdmissionController
from core.orchestrator.asset_workflow import QuotaAwareAssetProductionWorkflow
from core.orchestrator.pipeline import AutonomousProductionPipeline
from core.orchestrator.shot_manifest import DurableShotManifestManager
from core.orchestrator.state_machine import ProductionJobRecord
from engines.characters.illustrated_character import IllustratedCharacterStudio
from engines.environment.illustrated_bg import IllustratedBackgroundGenerator
from engines.food.prop_interaction import InteractivePropEngine
from engines.lipsync.aligner import UrduHindiLipSyncEngine
from engines.quality.inspector import IndependentQualityAssurance
from engines.rendering.renderer import Native60FPSVectorRenderer
from engines.rigging.validator import ArticulatedRigValidator
from engines.screenplay.generator import ScreenplayAndStoryboardEngine
from engines.storyboard.animatic import TimedAnimaticEngine
from engines.storytelling.writers_room import AutonomousWritersRoom
from engines.voice.studio import UrduHindiVoiceStudio
from integrations.llm.router import PrivacyAwareLLMRouter
from schemas.contracts import (
    AdmissionDecisionCode,
    AssetProvenanceRecord,
    AssetQualityStatus,
    ForcedAlignmentEvidence,
)
from schemas.production import (
    CharacterAppearance,
    DialogueLine,
    EmotionType,
    FinancialAuthorizationRequest,
    JobCreateRequest,
    LanguageCode,
    ProductionState,
    SceneSpec,
    Screenplay,
)
from security.financial_firewall.firewall import ZeroCostFinancialFirewall


def _make_illustrated_char_png_bytes() -> bytes:
    """Builds a clean high-detail synthetic RGBA character sheet on pure #FFFFFF studio background."""
    img = Image.new("RGB", (384, 576), (255, 255, 255))
    d = ImageDraw.Draw(img)
    ink = (42, 26, 18)
    skin = (214, 158, 118)
    kurta = (46, 90, 107)
    shalwar = (224, 212, 184)
    shoe = (74, 44, 24)
    d.ellipse((142, 42, 242, 146), fill=skin, outline=ink, width=4)
    d.rounded_rectangle((118, 146, 266, 356), radius=20, fill=kurta, outline=ink, width=4)
    d.rounded_rectangle((62, 156, 116, 330), radius=14, fill=kurta, outline=ink, width=4)
    d.rounded_rectangle((268, 156, 322, 330), radius=14, fill=kurta, outline=ink, width=4)
    d.rounded_rectangle((124, 352, 184, 536), radius=12, fill=shalwar, outline=ink, width=4)
    d.rounded_rectangle((120, 528, 188, 556), radius=8, fill=shoe, outline=ink, width=4)
    d.rounded_rectangle((200, 352, 260, 536), radius=12, fill=shalwar, outline=ink, width=4)
    d.rounded_rectangle((196, 528, 264, 556), radius=8, fill=shoe, outline=ink, width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_illustrated_bg_png_bytes(seed_shift: int = 0) -> bytes:
    """Builds a non-flat high-contrast 1920x1080 illustrated environment PNG (>25 KB)."""
    rng = np.random.default_rng(100 + seed_shift)
    y = np.linspace(0.0, 1.0, 1080, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, 1920, dtype=np.float32)[None, :]
    r = np.clip(235.0 - 95.0 * y + 35.0 * x + rng.normal(0, 9, (1080, 1920)), 15, 250).astype(np.uint8)
    g = np.clip(195.0 - 70.0 * y + 25.0 * (1.0 - x) + rng.normal(0, 9, (1080, 1920)), 15, 245).astype(np.uint8)
    b = np.clip(130.0 - 40.0 * y + rng.normal(0, 9, (1080, 1920)), 10, 220).astype(np.uint8)
    arr = np.dstack([r, g, b])
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_two_scene_screenplay() -> Screenplay:
    c1 = CharacterAppearance(
        character_id="c_ibrahim",
        name="Ustad Ibrahim",
        role="protagonist",
        gender="elder_male",
        age_group="elder",
        archetype="village_carpenter",
        clothing_style="kurta_shalwar_shawl",
        voice_profile_id="ur_hi_elder_warm_01",
    )
    c2 = CharacterAppearance(
        character_id="c_noor",
        name="Noor",
        role="sidekick",
        gender="child_girl",
        age_group="child",
        archetype="clever_apprentice",
        clothing_style="shalwar_kameez_dupatta",
        voice_profile_id="ur_hi_child_girl_01",
    )
    scenes = [
        SceneSpec(
            scene_id="sc_01",
            scene_number=1,
            location="Carpenter Workshop",
            environment_preset="carpenter_workshop",
            characters=["c_ibrahim", "c_noor"],
            character_positions={"c_ibrahim": (0.35, 0.78), "c_noor": (0.65, 0.80)},
            dialogue=[
                DialogueLine(
                    line_id="l_01",
                    speaker_id="c_ibrahim",
                    speaker_name="Ustad Ibrahim",
                    text_roman="Noor beti, gaz se lakri ka naap theek lo aur randa seedha chalao!",
                    gesture="measure_wood",
                    duration_sec=3.8,
                ),
                DialogueLine(
                    line_id="l_02",
                    speaker_id="c_noor",
                    speaker_name="Noor",
                    text_roman="Abba jaan, maine safed khariya se bilkul seedha nishan laga diya hai!",
                    gesture="mark_wood",
                    duration_sec=3.6,
                ),
            ],
            shot_duration_sec=9.0,
        ),
        SceneSpec(
            scene_id="sc_02",
            scene_number=2,
            location="School Courtyard",
            environment_preset="village_school_courtyard",
            characters=["c_ibrahim", "c_noor"],
            character_positions={"c_ibrahim": (0.36, 0.78), "c_noor": (0.64, 0.80)},
            dialogue=[
                DialogueLine(
                    line_id="l_03",
                    speaker_id="c_ibrahim",
                    speaker_name="Ustad Ibrahim",
                    text_roman="Aari se purani shahteer cheertay hi khufia waqf nama nikal aaya!",
                    gesture="saw_wood",
                    duration_sec=3.9,
                ),
            ],
            shot_duration_sec=6.0,
        ),
    ]
    return Screenplay(
        screenplay_id="sp_closure_01",
        job_id="job_closure_01",
        title="Ustad Ibrahim Ka Sachcha Darwaza",
        language=LanguageCode.URDU,
        genre="moral_drama",
        moral="Imaandari aur hunar sadiyon tak qaim rehte hain.",
        synopsis="Honest carpenter discovers hidden school waqf deed.",
        characters=[c1, c2],
        scenes=scenes,
        estimated_duration_sec=15.0,
        word_count=40,
    )


def _multiprocess_reserve_worker(db_path_str: str, worker_idx: int, out_q: Any) -> None:
    fw = ZeroCostFinancialFirewall(
        authority_db_path=Path(db_path_str),
        worker_id=f"mp_worker_{worker_idx}",
        initial_modal_used_usd=0.70,
    )
    res = fw.reserve_distributed_lease(
        provider="modal_free_burst",
        operation="parallel_container_scene_render",
        units=0.05,
        idempotency_key=f"mp_unique_req_{worker_idx}",
        job_id="job_mp_race",
    )
    out_q.put((worker_idx, bool(res["allowed"]), res.get("lease_id")))


# 1. Unauthorized Financial Limit Changes Rejection (Step 2 & Step 17)
def test_unauthorized_financial_limit_increase_strictly_rejected(monkeypatch: pytest.MonkeyPatch):
    # Env attempt to raise MODAL_MAX_SPEND_USD from 0.80 to 0.90 MUST raise PermissionError
    monkeypatch.setenv("MODAL_MAX_SPEND_USD", "0.90")
    with pytest.raises(PermissionError, match="0.80"):
        ZeroCostFinancialFirewall()

    monkeypatch.setenv("MODAL_MAX_SPEND_USD", "0.80")
    monkeypatch.setenv("MAX_AUTHORIZED_SPEND_PKR", "5")
    with pytest.raises(PermissionError, match="PKR"):
        ZeroCostFinancialFirewall()

    monkeypatch.setenv("MAX_AUTHORIZED_SPEND_PKR", "0")
    fw = ZeroCostFinancialFirewall()
    with pytest.raises(PermissionError, match="0.80"):
        fw.set_provider_free_limit("modal_free_burst", 0.90)


# 2. Cross-Process Distributed Reservations, Idempotency, Expiry & Revocation (Step 9 & Step 17)
def test_distributed_cross_process_reservations_idempotency_and_crash_recovery(tmp_path: Path):
    db_path = tmp_path / "distributed_firewall.sqlite3"
    # Seed ledger with $0.70 consumed under $0.80 cap -> strictly $0.10 remaining authorized!
    coord = ZeroCostFinancialFirewall(
        authority_db_path=db_path, worker_id="coordinator", initial_modal_used_usd=0.70
    )
    assert math.isclose(
        coord.get_summary()["providers"]["modal_free_burst"]["remaining"], 0.10, abs_tol=1e-6
    )

    # Spawn 6 independent OS processes concurrently requesting $0.05 each -> AT MOST 2 can succeed!
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_multiprocess_reserve_worker, args=(str(db_path), i, q))
        for i in range(6)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20.0)

    outcomes = [q.get(timeout=5.0) for _ in range(6)]
    allowed_leases = [lid for _idx, ok, lid in outcomes if ok and lid]
    assert len(allowed_leases) == 2
    assert coord.get_summary()["providers"]["modal_free_burst"]["remaining"] == 0.0

    # Idempotency check: re-submitting an existing idempotency key returns the same lease without double-charging
    w0 = ZeroCostFinancialFirewall(authority_db_path=db_path, worker_id="replay_checker")
    winning_idx = next(idx for idx, ok, _ in outcomes if ok)
    replay = w0.reserve_distributed_lease(
        provider="modal_free_burst",
        operation="parallel_container_scene_render",
        units=0.05,
        idempotency_key=f"mp_unique_req_{winning_idx}",
        job_id="job_mp_race",
    )
    assert replay["allowed"] is True
    assert replay["idempotent_replay"] is True

    # Emergency revocation releases active leases back to authorized pool ($0.10)
    revoked = coord.revoke_distributed_leases(job_id="job_mp_race")
    assert revoked == 2
    assert abs(coord.get_summary()["providers"]["modal_free_burst"]["remaining"] - 0.10) < 1e-6

    # Crash recovery via TTL lease expiration
    short_lease = coord.reserve_distributed_lease(
        provider="modal_free_burst",
        operation="short_lived_worker",
        units=0.08,
        idempotency_key="crash_test_key_01",
        ttl_sec=1.0,
    )
    assert short_lease["allowed"] is True
    assert abs(coord.get_summary()["providers"]["modal_free_burst"]["remaining"] - 0.02) < 1e-6
    time.sleep(1.15)
    # Expired lease automatically swept and recovered
    assert abs(coord.get_summary()["providers"]["modal_free_burst"]["remaining"] - 0.10) < 1e-6


# 3. Primitive Fallback Rejection at Final Renderer Entry Point (Step 5 & Step 17)
def test_final_renderer_refuses_primitive_placeholder_assets(tmp_path: Path):
    fw = ZeroCostFinancialFirewall()
    renderer = Native60FPSVectorRenderer(cache_dir=tmp_path / "rcache", firewall=fw)
    # Ensure no Cloudflare credentials so illustrated assets are unavailable
    renderer.bg_gen.cf_account = None
    renderer.bg_gen.cf_token = None
    renderer.illustrated_char_studio.cf_account = None
    renderer.illustrated_char_studio.cf_token = None

    sp = _build_two_scene_screenplay()
    chars = {c.character_id: c for c in sp.characters}
    dummy_wav = tmp_path / "silent.wav"
    UrduHindiVoiceStudio._write_test_fixture_speech_envelope(dummy_wav, 2.0, 48000)

    # Production mode (allow_internal_placeholder=False) MUST refuse primitive fallback!
    with pytest.raises(PermissionError, match="EnvironmentAssetContract Violation"):
        renderer.render_scene(
            scene=sp.scenes[0],
            characters_by_id=chars,
            viseme_timeline=[],
            master_audio_wav=dummy_wav,
            out_mp4=tmp_path / "blocked.mp4",
            allow_internal_placeholder=False,
        )
    assert not (tmp_path / "blocked.mp4").exists()


# 4. Rejected Character Artwork & CAS Invariant Enforcement (Step 5, 7 & 17)
def test_rejected_character_artwork_barred_from_cas_and_renderer(tmp_path: Path):
    cas = ContentAddressableAssetCache(local_root=tmp_path / "cas", use_remote_b2=False)
    sample_png = tmp_path / "bad_char.png"
    sample_png.write_bytes(_make_illustrated_char_png_bytes())

    # Submitting REJECTED or INTERNAL_PLACEHOLDER asset to CAS MUST raise ValueError
    for forbidden_status in (
        AssetQualityStatus.REJECTED,
        AssetQualityStatus.INTERNAL_PLACEHOLDER,
        AssetQualityStatus.PENDING_INSPECTION,
    ):
        with pytest.raises(ValueError, match="CAS admission rejected"):
            cas.put_approved_asset(
                category="character_model_sheet",
                identity_key="char_bad",
                file_path=sample_png,
                quality_status=forbidden_status,
                provenance=AssetProvenanceRecord(provider="test", model_id="flux"),
            )

    # Pre-render Vision QA rejecting character artwork marks contract REJECTED and blocks Admission Control
    fw = ZeroCostFinancialFirewall()
    sp = _build_two_scene_screenplay()
    char_studio = IllustratedCharacterStudio(firewall=fw, cache_dir=tmp_path / "cc", use_b2_cache=False)
    key = char_studio._character_cache_key(sp.characters[0])
    (tmp_path / "cc").mkdir(parents=True, exist_ok=True)
    Image.open(io.BytesIO(_make_illustrated_char_png_bytes())).convert("RGBA").save(
        tmp_path / "cc" / f"char_{key}.png"
    )

    rejected_contract = char_studio.prepare_character_contract(
        sp.characters[0],
        vision_inspector=lambda _p, _k: {
            "vision_checked": True,
            "character_craft": 40,
            "primitive_geometric_detected": True,
            "critical_defect": True,
            "critique": "Primitive geometric figure detected",
        },
    )
    assert rejected_contract.quality_status == AssetQualityStatus.REJECTED
    assert cas.lookup_approved_asset("character_model_sheet", key) is None


# 5. Exhausted Illustration Quota, Interrupted Asset Generation & Durable Quota-Recovery Resume (Steps 6, 7 & 17)
def test_interrupted_asset_generation_quota_pause_and_cas_resumption(tmp_path: Path):
    fw = ZeroCostFinancialFirewall()
    # Allow exactly 300 Neurons (2 assets x 150 Neurons), so the 3rd asset hits quota exhaustion!
    fw.set_provider_free_limit("cloudflare_workers_ai", 300.0)

    cas = ContentAddressableAssetCache(local_root=tmp_path / "cas", firewall=fw, use_remote_b2=False)
    char_studio = IllustratedCharacterStudio(
        firewall=fw, cache_dir=tmp_path / "char_c", cas_cache=cas, use_b2_cache=False
    )
    bg_gen = IllustratedBackgroundGenerator(
        firewall=fw, cache_dir=tmp_path / "bg_c", cas_cache=cas, use_b2_cache=False
    )
    char_studio.cf_account = "cf_acc_test"
    char_studio.cf_token = "cf_tok_test"
    bg_gen.cf_account = "cf_acc_test"
    bg_gen.cf_token = "cf_tok_test"

    gen_calls = {"char": 0, "bg": 0}
    orig_char_gen = char_studio.get_or_generate_character_png
    orig_bg_gen = bg_gen.get_or_generate_background_png

    def _stub_char_gen(char: CharacterAppearance, job_id: str | None = None) -> Path | None:
        key = char_studio._character_cache_key(char)
        hit = cas.lookup_approved_asset("character_model_sheet", key)
        if hit is not None:
            out = char_studio.cache_dir / f"char_{key}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(hit[0].read_bytes())
            return out
        dec = fw.authorize(
            FinancialAuthorizationRequest(
                job_id=job_id,
                provider="cloudflare_workers_ai",
                operation="flux_char",
                units=150.0,
                unit_type="neurons_per_day",
            )
        )
        if not dec.allowed:
            char_studio._last_failure_reasons[key] = f"Quota exhausted: {dec.reason}"
            return None
        gen_calls["char"] += 1
        fw.reconcile("cloudflare_workers_ai", 150.0, 150.0, job_id=job_id)
        out = char_studio.cache_dir / f"char_{key}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        rgba = char_studio.extract_transparent_rgba(Image.open(io.BytesIO(_make_illustrated_char_png_bytes())))
        assert rgba is not None
        rgba.save(out, format="PNG")
        return out

    def _stub_bg_gen(
        location: str, preset: str, time_of_day: str, weather: str, width: int = 1920, height: int = 1080, job_id: str | None = None
    ) -> Path | None:
        key = bg_gen.compute_environment_key(preset, location, time_of_day, weather, width, height)
        hit = cas.lookup_approved_asset("environment_layer", key)
        if hit is not None:
            out = bg_gen.cache_dir / f"bg_{key}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(hit[0].read_bytes())
            return out
        dec = fw.authorize(
            FinancialAuthorizationRequest(
                job_id=job_id,
                provider="cloudflare_workers_ai",
                operation="flux_bg",
                units=150.0,
                unit_type="neurons_per_day",
            )
        )
        if not dec.allowed:
            bg_gen._last_failure_reasons[key] = f"Quota exhausted: {dec.reason}"
            return None
        gen_calls["bg"] += 1
        fw.reconcile("cloudflare_workers_ai", 150.0, 150.0, job_id=job_id)
        out = bg_gen.cache_dir / f"bg_{key}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(_make_illustrated_bg_png_bytes(gen_calls["bg"]))
        return out

    char_studio.get_or_generate_character_png = _stub_char_gen  # type: ignore[method-assign]
    bg_gen.get_or_generate_background_png = _stub_bg_gen  # type: ignore[method-assign]

    sp = _build_two_scene_screenplay()
    manifest_path = tmp_path / "manifests" / "job_resume_assets.json"
    workflow = QuotaAwareAssetProductionWorkflow(char_studio, bg_gen, fw)

    # Pass 1: 2 characters succeed (300 Neurons), then environment #1 hits quota exhaustion!
    r1 = workflow.produce_or_resume_assets(
        job_id="job_resume", screenplay=sp, manifest_path=manifest_path
    )
    assert r1["decision"] == AdmissionDecisionCode.WAITING_FOR_PROVIDER_QUOTA
    assert r1["manifest"]["approved_characters"] == 2
    assert r1["manifest"]["approved_environments"] == 0
    assert r1["manifest"]["resume_verification_after_utc"] is not None
    assert gen_calls == {"char": 2, "bg": 0}

    # Simulate verified UTC daily Neuron recovery -> resume ONLY unfinished environments!
    fw.set_provider_free_limit("cloudflare_workers_ai", 900.0)
    # Clear local sprite files to prove CAS reuse without re-calling character generation!
    for p in (tmp_path / "char_c").glob("char_*.png"):
        p.unlink()

    r2 = workflow.produce_or_resume_assets(
        job_id="job_resume", screenplay=sp, manifest_path=manifest_path
    )
    assert r2["decision"] == AdmissionDecisionCode.ADMITTED
    assert r2["manifest"]["approved_characters"] == 2
    assert r2["manifest"]["approved_environments"] == 2
    # Characters were NOT regenerated (still 2), and ONLY the 2 missing environments were generated!
    assert gen_calls == {"char": 2, "bg": 2}


# 6. Strict 540s..600s Waveform Duration Engine & QA Rejection of <540s / >600s (Step 8 & Step 17)
@pytest.mark.asyncio
async def test_strict_540_600_waveform_duration_engine_and_qa_bounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    fw = ZeroCostFinancialFirewall()
    router = PrivacyAwareLLMRouter(fw)
    router.groq_key = router.openrouter_key = router.gemini_key = None
    wr = AutonomousWritersRoom(router, CreativeMemoryStore())
    winner, _ = await wr.run_concept_tournament(
        "Gaon ke imaandar barhai ki kahani, moral sachai aur hunar.", LanguageCode.URDU
    )
    story = await wr.write_full_story(winner, LanguageCode.URDU, target_duration_sec=570)
    sp = ScreenplayAndStoryboardEngine().generate("job_dur_01", story, LanguageCode.URDU, winner.genre)

    # Simulate over-long synthesized waveforms summing to ~648.05s (exact failure mode of bench_ca586ff4!)
    for sc in sp.scenes:
        for ln in sc.dialogue:
            ln.duration_sec = 10.35
            ln.pause_after_sec = 0.48
    animatic_engine = TimedAnimaticEngine()
    assert animatic_engine.calculate_timeline_duration(sp) > 635.0

    resynth_calls: list[str] = []

    def _mock_resynth(ln: DialogueLine) -> float:
        resynth_calls.append(ln.line_id)
        return round(max(1.8, len(ln.text_roman.split()) * 0.42), 3)

    fixed_over = animatic_engine.enforce_waveform_duration_contract(
        sp, target_duration_sec=570, resynthesize_line=_mock_resynth
    )
    assert fixed_over["within_contract"] is True
    assert 540.0 <= fixed_over["final_duration_sec"] <= 600.0
    assert len(resynth_calls) > 0

    # Simulate under-short synthesized waveforms summing to ~475s (< 540s)
    for sc in sp.scenes:
        for ln in sc.dialogue:
            ln.duration_sec = 7.2
            ln.pause_after_sec = 0.30
    assert animatic_engine.calculate_timeline_duration(sp) < 515.0
    fixed_under = animatic_engine.enforce_waveform_duration_contract(
        sp, target_duration_sec=570, resynthesize_line=_mock_resynth
    )
    assert fixed_under["within_contract"] is True
    assert 540.0 <= fixed_under["final_duration_sec"] <= 600.0

    # Verify IndependentQualityAssurance rejects 605.0s and 535.0s (no 520..620 loophole!)
    qa = IndependentQualityAssurance()
    dummy_mp4 = tmp_path / "ep.mp4"
    dummy_mp4.write_bytes(b"0000")
    monkeypatch.setattr(qa, "measure_encoded_loudness", lambda _p: {"integrated_lufs": -14.2, "true_peak_dbtp": -1.6})
    monkeypatch.setattr(qa, "measure_temporal_motion", lambda _p, _d=None: {"motion_checked": True, "mean_inter_frame_diff": 8.0, "static_slideshow_detected": False})
    monkeypatch.setattr(qa, "audit_video_frames_cv", lambda _p, _d=None: {"cv_checked": False, "cv_pass": True})

    for bad_dur in (535.0, 605.0, 648.05):
        monkeypatch.setattr(
            qa,
            "probe_video",
            lambda _p, d=bad_dur: {
                "width": 1920, "height": 1080, "fps": 60.0, "video_codec": "h264",
                "audio_codec": "aac", "audio_sample_rate": 48000, "audio_channels": 2,
                "duration_sec": d, "size_bytes": 5_000_000,
            },
        )
        rep = qa.inspect_final_production(
            "job_dur_qa", sp, dummy_mp4, {"originality_score": 92.0, "passed": True},
            [{"neural_verified": True}], {"total_spent_pkr": 0.0},
            run_vision_qa=False, target_duration_sec=570,
        )
        assert rep.technical_pass is False
        assert rep.overall_pass is False


# 7. Admission Control Blocks Expensive Render on Missing Assets, Insufficient Budget ($0.10 < $0.185),
#    Invalid Alignment, Invalid Duration, and Unavailable Vision QA (Steps 4, 13, 14, 15, 17, 21)
@pytest.mark.asyncio
async def test_admission_control_prevents_expensive_render_across_failure_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # Guarantee zero Vision keys for deterministic UNVERIFIED test
    for k in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    fw = ZeroCostFinancialFirewall(initial_modal_used_usd=0.70)
    pipe = AutonomousProductionPipeline(
        firewall=fw, memory=CreativeMemoryStore(), strict_neural_tts=False, asset_manifest_dir=tmp_path / "m"
    )
    # Spy on renderer.render_scene: it MUST NEVER be called when preflight fails!
    monkeypatch.setattr(
        pipe.renderer,
        "render_scene",
        lambda *a, **kw: pytest.fail("Expensive renderer MUST NOT start when preflight fails!"),
    )

    req = JobCreateRequest(
        topic="Gaon ke imaandar barhai ki kahani, moral sachai aur hunar.",
        language=LanguageCode.URDU,
        target_duration_sec=570,
    )
    job = ProductionJobRecord(job_id="job_block_01", topic=req.topic)
    res = await pipe.execute_job(
        job,
        req,
        upload_to_private_storage=False,
        allow_test_fixture_audio=True,
        allow_internal_test_placeholders=False,
        require_parallel_modal_budget=True,
    )
    assert res["state"] in (
        ProductionState.PAUSED_QUALITY_FAILURE.value,
        ProductionState.PAUSED_RESOURCE_LIMIT.value,
    )
    assert res["admitted_for_final_render"] is False

    # Now verify Gate G specifically: when assets, speech, Viterbi alignment, rig, 540-600s animatic,
    # and Vision QA ALL PASS, $0.10 remaining authorized budget (< $0.185 for 12 scenes) returns
    # WAITING_FOR_AUTHORIZED_BUDGET without touching the $0.20 safety reserve!
    controller = ProductionAdmissionController()
    sp = _build_two_scene_screenplay()
    # Expand to 12 scenes totaling 570s so full-episode budget ($0.185 > $0.10) is tested
    sp.scenes = [
        sp.scenes[0].model_copy(update={"scene_id": f"sc_{i:02d}", "scene_number": i, "shot_duration_sec": 47.5})
        for i in range(1, 13)
    ]
    cas = ContentAddressableAssetCache(local_root=tmp_path / "cas_g", use_remote_b2=False)
    c_png = tmp_path / "c.png"
    c_png.write_bytes(_make_illustrated_char_png_bytes())
    b_png = tmp_path / "b.png"
    b_png.write_bytes(_make_illustrated_bg_png_bytes())

    char_studio = IllustratedCharacterStudio(cas_cache=cas, cache_dir=tmp_path / "cs_g", use_b2_cache=False)
    bg_gen = IllustratedBackgroundGenerator(cas_cache=cas, cache_dir=tmp_path / "bg_g", use_b2_cache=False)
    char_contracts = {}
    for c in sp.characters:
        k = char_studio._character_cache_key(c)
        (tmp_path / "cs_g").mkdir(parents=True, exist_ok=True)
        rgba = char_studio.extract_transparent_rgba(Image.open(c_png))
        assert rgba is not None
        rgba.save(tmp_path / "cs_g" / f"char_{k}.png")
        char_contracts[c.character_id] = char_studio.prepare_character_contract(c)

    env_contracts = {}
    for sc in sp.scenes:
        ek = bg_gen.compute_environment_key(sc.environment_preset, sc.location, sc.time_of_day, sc.weather)
        (tmp_path / "bg_g").mkdir(parents=True, exist_ok=True)
        (tmp_path / "bg_g" / f"bg_{ek}.png").write_bytes(b_png.read_bytes())
        env_contracts[sc.scene_id] = bg_gen.prepare_environment_contract(sc)

    animatic = {
        "total_duration_sec": 570.0,
        "wide_shot_ratio": 0.18,
        "wide_shot_cap_passed": True,
        "screen_direction_violations": 0,
        "shots": [
            {
                "shot_id": f"{sc.scene_id}_sh_01",
                "scene_id": sc.scene_id,
                "start_sec": 0.0,
                "end_sec": 47.5,
                "shot_type": "medium",
            }
            for sc in sp.scenes
        ],
    }
    shot_manifest = DurableShotManifestManager().build_manifest(
        "job_g_test", sp, animatic, char_contracts, env_contracts
    )
    voice_meta = [
        {"neural_verified": True, "spoken_devanagari": "नूर बेटी नाप ठीक लो", "acoustic_qc": {"valid": True}}
        for sc in sp.scenes for _ in sc.dialogue
    ]
    align_ev = [
        ForcedAlignmentEvidence(
            line_id=ln.line_id,
            speaker_id=ln.speaker_id,
            phoneme_source="kokoro_ipa_viterbi",
            phoneme_sequence=["n", "uː", "r"],
            phoneme_timestamps=[],
            silence_intervals_sec=[(0.0, 0.1)],
            mean_alignment_confidence=0.86,
            max_boundary_sync_error_ms=8.33,
            speaker_lock_verified=True,
            audio_duration_sec=3.6,
        )
        for sc in sp.scenes for ln in sc.dialogue if not ln.is_narration
    ]
    rig_rep = ArticulatedRigValidator().validate_character_parts()

    pf_budget_wait = controller.evaluate_preflight_admission(
        job_id="job_g_test",
        screenplay=sp,
        originality_report={"passed": True, "originality_score": 93.0},
        voice_metadata=voice_meta,
        alignment_evidence=align_ev,
        character_contracts=char_contracts,
        environment_contracts=env_contracts,
        rig_validation_report=rig_rep,
        animatic_report=animatic,
        shot_manifest=shot_manifest,
        firewall=fw,
        vision_qa_status={"operational": True, "reason": "Groq Vision ready"},
        target_duration_sec=570.0,
        require_parallel_modal_budget=True,
    )
    assert pf_budget_wait.decision == AdmissionDecisionCode.WAITING_FOR_AUTHORIZED_BUDGET
    assert pf_budget_wait.admitted_for_final_render is False
    assert pf_budget_wait.modal_hard_cap_usd == 0.80
    assert pf_budget_wait.remaining_authorized_budget_usd == 0.10
    assert pf_budget_wait.estimated_episode_render_cost_usd == 0.185

    # Also test Vision QA unavailable -> WAITING_FOR_QUALITY_VERIFICATION
    pf_no_vision = controller.evaluate_preflight_admission(
        job_id="job_novis",
        screenplay=sp,
        originality_report={"passed": True, "originality_score": 93.0},
        voice_metadata=voice_meta,
        alignment_evidence=align_ev,
        character_contracts=char_contracts,
        environment_contracts=env_contracts,
        rig_validation_report=rig_rep,
        animatic_report=animatic,
        shot_manifest=shot_manifest,
        firewall=ZeroCostFinancialFirewall(initial_modal_used_usd=0.20),
        vision_qa_status={"operational": False, "reason": "UNVERIFIED"},
        target_duration_sec=570.0,
    )
    assert pf_no_vision.decision == AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION
    assert pf_no_vision.admitted_for_final_render is False

    # Also test invalid duration (648.05s) -> BLOCKED_BY_DURATION
    pf_bad_dur = controller.evaluate_preflight_admission(
        job_id="job_baddur",
        screenplay=sp,
        originality_report={"passed": True, "originality_score": 93.0},
        voice_metadata=voice_meta,
        alignment_evidence=align_ev,
        character_contracts=char_contracts,
        environment_contracts=env_contracts,
        rig_validation_report=rig_rep,
        animatic_report=animatic | {"total_duration_sec": 648.05},
        shot_manifest=shot_manifest,
        firewall=ZeroCostFinancialFirewall(initial_modal_used_usd=0.20),
        vision_qa_status={"operational": True},
        target_duration_sec=570.0,
    )
    assert pf_bad_dur.decision == AdmissionDecisionCode.BLOCKED_BY_DURATION

    # Also test invalid speech alignment (speaker_lock_verified=False) -> WAITING_FOR_QUALITY_VERIFICATION
    bad_align = [align_ev[0].model_copy(update={"speaker_lock_verified": False})] + align_ev[1:]
    pf_bad_align = controller.evaluate_preflight_admission(
        job_id="job_badalign",
        screenplay=sp,
        originality_report={"passed": True, "originality_score": 93.0},
        voice_metadata=voice_meta,
        alignment_evidence=bad_align,
        character_contracts=char_contracts,
        environment_contracts=env_contracts,
        rig_validation_report=rig_rep,
        animatic_report=animatic,
        shot_manifest=shot_manifest,
        firewall=ZeroCostFinancialFirewall(initial_modal_used_usd=0.20),
        vision_qa_status={"operational": True},
        target_duration_sec=570.0,
    )
    assert pf_bad_align.decision == AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION


# 8. Viterbi Forced Acoustic Alignment Timestamps, Confidence & Silence Intervals (Step 13 & Step 17)
def test_viterbi_forced_acoustic_alignment_timestamps_and_confidence(tmp_path: Path):
    sr = 16000
    t1 = np.arange(int(sr * 0.22), dtype=np.float32) / sr
    silence = np.zeros(int(sr * 0.14), dtype=np.float32)
    # Distinct vowel (420 Hz) -> sibilant (5200 Hz) -> front vowel (1750 Hz)
    sig = np.concatenate(
        [
            silence,
            0.6 * np.sin(2 * np.pi * 420.0 * t1),
            0.5 * np.sin(2 * np.pi * 5200.0 * t1),
            0.6 * np.sin(2 * np.pi * 1750.0 * t1),
            silence,
        ]
    ).astype(np.float32)
    wav_path = tmp_path / "viterbi_probe.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(sig * 32767.0, -32768, 32767).astype(np.int16).tobytes())

    aligner = UrduHindiLipSyncEngine()
    frames, ev = aligner.align_audio_with_evidence(
        wav_path=wav_path,
        text="Ustad shabash ji",
        speaker_id="c_ibrahim",
        line_id="ln_viterbi_01",
        fps=60,
        kokoro_phonemes="ustaːd ʃaːbaːʃ dʒiː",
    )
    assert ev.phoneme_source == "kokoro_ipa_viterbi"
    assert len(ev.phoneme_timestamps) >= 3
    # Verify strictly monotonic phoneme timestamps
    for idx in range(len(ev.phoneme_timestamps) - 1):
        assert ev.phoneme_timestamps[idx].start_sec < ev.phoneme_timestamps[idx].end_sec
        assert ev.phoneme_timestamps[idx].end_sec <= ev.phoneme_timestamps[idx + 1].start_sec + 1e-4
    assert len(ev.silence_intervals_sec) >= 2
    assert ev.mean_alignment_confidence >= 0.50
    assert ev.max_boundary_sync_error_ms <= 10.0
    assert ev.speaker_lock_verified is True
    assert frames[0].viseme == "REST" and frames[-1].viseme == "REST"


# 9. Incremental Shot-Level Manifest & Selective Shot Rerendering (Step 16 & Step 17)
def test_durable_shot_manifest_selective_rerendering_preserves_approved_shots(tmp_path: Path):
    sp = _build_two_scene_screenplay()
    animatic = TimedAnimaticEngine().build_timed_animatic(sp, target_duration_sec=30)
    mgr = DurableShotManifestManager()
    entries = mgr.build_manifest("job_shot_01", sp, animatic, {}, {})
    assert len(entries) >= 4

    shot_files: dict[str, Path] = {}
    for idx, e in enumerate(entries):
        f = tmp_path / f"{e.shot_id}.mp4"
        f.write_bytes(f"approved_shot_payload_{idx}".encode("utf-8"))
        shot_files[e.shot_id] = f
        mgr.mark_shot_rendered_and_inspected(
            entries, e.shot_id, artifact_path=f, quality_approved=True
        )

    assert mgr.all_shots_approved(entries) is True
    assert len(mgr.shots_requiring_render(entries)) == 0

    # Fail ONLY 1 shot -> verify ONLY that 1 shot is scheduled for rerender while all others stay APPROVED!
    failed_id = entries[1].shot_id
    preserved_hashes = {e.shot_id: e.content_sha256 for e in entries if e.shot_id != failed_id}
    invalidated = mgr.invalidate_failed_or_dependent_shots(
        entries, failed_shot_ids={failed_id}, reason="hand_prop_clip_defect"
    )
    assert invalidated == [failed_id]
    requiring = mgr.shots_requiring_render(entries)
    assert [e.shot_id for e in requiring] == [failed_id]
    for e in entries:
        if e.shot_id != failed_id:
            assert e.render_status == "RENDERED"
            assert e.quality_status == "APPROVED"
            assert e.content_sha256 == preserved_hashes[e.shot_id]


# 10. 9-Sequence 14-Part Rig Pixel Validation & 7 Carpenter/Story Physical Props Validation (Steps 10, 11, 12)
def test_14_part_9_sequence_rig_carpenter_props_and_speech_capability():
    rig_report = ArticulatedRigValidator().validate_character_parts()
    assert rig_report["passed"] is True
    assert rig_report["sequences_tested"] == 9
    assert rig_report["sub_layers_verified"] >= 14

    prop_engine = InteractivePropEngine()
    carpenter_actions = (
        "measure_wood",
        "mark_wood",
        "plane_wood",
        "saw_wood",
        "assemble_joint",
        "read_scroll",
        "exchange_payment",
    )
    distinct_props: set[str] = set()
    for act in carpenter_actions:
        rep = prop_engine.validate_physical_interaction(act)
        assert rep["valid"] is True, f"Failed physical interaction for {act}: {rep}"
        distinct_props.add(rep["prop_name"])
    # Verify carpenter actions use distinct physical woodworking/deed/coin props (never mapped to wooden_spoon!)
    assert "wooden_spoon" not in distinct_props
    assert {
        "measuring_scale",
        "marking_chalk",
        "hand_plane_randa",
        "hand_saw_aari",
        "wooden_beam_joint",
        "waqf_scroll",
        "coin_pouch",
    } == distinct_props

    voice_cap = UrduHindiVoiceStudio(strict_neural_only=False).verify_urdu_hindi_language_capability()
    assert voice_cap["g2p_all_scripts_verified"] is True
    assert voice_cap["unauthorized_voice_cloning_used"] is False
    assert len(voice_cap["distinct_base_kokoro_voices"]) >= 4


# 11. Autonomous Pre-Render Vision QA Regeneration (Character & Environment)
def test_autonomous_prerender_vision_qa_regeneration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    sp = _build_two_scene_screenplay()
    cas = ContentAddressableAssetCache(local_root=tmp_path / "cas_regen", use_remote_b2=False)
    char_studio = IllustratedCharacterStudio(cas_cache=cas, cache_dir=tmp_path / "cs_regen", use_b2_cache=False)
    bg_gen = IllustratedBackgroundGenerator(cas_cache=cas, cache_dir=tmp_path / "bg_regen", use_b2_cache=False)
    char_studio.cf_account = "mock_acct"
    char_studio.cf_token = "mock_tok"
    bg_gen.cf_account = "mock_acct"
    bg_gen.cf_token = "mock_tok"

    char_calls: list[dict[str, Any]] = []
    bg_calls: list[dict[str, Any]] = []

    def fake_char_gen(char, job_id=None, *, force_regenerate=False, extra_prompt_guidance=""):
        char_calls.append({"force": force_regenerate, "guidance": extra_prompt_guidance})
        key = char_studio._character_cache_key(char)
        out = char_studio.cache_dir / f"char_{key}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        rgba = char_studio.extract_transparent_rgba(Image.open(io.BytesIO(_make_illustrated_char_png_bytes())))
        assert rgba is not None
        rgba.save(out)
        return out

    def fake_bg_gen(location, preset, time_of_day, weather, width=1920, height=1080, job_id=None, *, force_regenerate=False, extra_prompt_guidance=""):
        bg_calls.append({"force": force_regenerate, "guidance": extra_prompt_guidance})
        key = bg_gen.compute_environment_key(preset, location, time_of_day, weather, width, height)
        out = bg_gen.cache_dir / f"bg_{key}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(_make_illustrated_bg_png_bytes())
        return out

    monkeypatch.setattr(char_studio, "get_or_generate_character_png", fake_char_gen)
    monkeypatch.setattr(bg_gen, "get_or_generate_background_png", fake_bg_gen)

    # Vision QA rejects attempt 1, approves attempt 2!
    c_attempts = {"n": 0}
    def char_vision(_p: Path, _k: str) -> dict[str, Any]:
        c_attempts["n"] += 1
        if c_attempts["n"] == 1:
            return {"vision_checked": True, "character_craft": 48.0, "critical_defect": True, "critique": "Minor outline break"}
        return {"vision_checked": True, "character_craft": 88.0, "critical_defect": False, "primitive_geometric_detected": False}

    b_attempts = {"n": 0}
    def bg_vision(_p: Path, _k: str) -> dict[str, Any]:
        b_attempts["n"] += 1
        if b_attempts["n"] == 1:
            return {"vision_checked": True, "background_craft": 52.0, "critical_defect": True, "critique": "Stray silhouette"}
        return {"vision_checked": True, "background_craft": 90.0, "critical_defect": False, "primitive_geometric_detected": False}

    c_contract = char_studio.prepare_character_contract(sp.characters[0], vision_inspector=char_vision, max_regen_attempts=2)
    assert c_contract.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
    assert len(char_calls) == 2
    assert char_calls[0]["force"] is False
    assert char_calls[1]["force"] is True and bool(char_calls[1]["guidance"])

    e_contract = bg_gen.prepare_environment_contract(sp.scenes[0], vision_inspector=bg_vision, max_regen_attempts=2)
    assert e_contract.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
    assert len(bg_calls) == 2
    assert bg_calls[0]["force"] is False
    assert bg_calls[1]["force"] is True and bool(bg_calls[1]["guidance"])


# 12. Optimized 1080p60 Double-Buffered Renderer Throughput Benchmark & Multi-Provider Compute Router
def test_optimized_renderer_throughput_and_compute_router(tmp_path: Path):
    from core.orchestrator.compute_router import RemoteComputeRouter
    from engines.rendering.renderer import Native60FPSVectorRenderer

    fw = ZeroCostFinancialFirewall(initial_modal_used_usd=0.70)
    router = RemoteComputeRouter(fw)
    table = router.snapshot_routing_table()
    assert table["story_llm"]["eligible"] is True
    assert table["asset_generation"]["selected_provider"] == "cloudflare_workers_ai"
    assert table["private_storage"]["selected_provider"] == "backblaze_b2"
    # Under $0.80 cap ($0.10 remaining), a $0.185 full episode render MUST fail closed
    assert table["scene_rendering"]["eligible"] is False
    assert table["scene_rendering"]["selected_provider"] is None

    # Render a real 2.0s 1920x1080 @ 60 FPS (120 frames) scene with cached lighting overlay
    # + double-buffered FFmpeg `-tune animation` to measure real remote throughput!
    sp = _build_two_scene_screenplay()
    sc = sp.scenes[0].model_copy(update={"shot_duration_sec": 2.0})
    chars = {c.character_id: c for c in sp.characters}
    wav = tmp_path / "bench_audio.wav"
    sr = 48000
    t_arr = np.linspace(0.0, 2.0, int(sr * 2.0), endpoint=False)
    pcm = (np.sin(2.0 * np.pi * 220.0 * t_arr) * 8000.0).astype(np.int16)
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    out_mp4 = tmp_path / "bench_1080p60.mp4"

    renderer = Native60FPSVectorRenderer(firewall=fw, cache_dir=tmp_path / "rcache")
    stats = renderer.render_scene(
        scene=sc,
        characters_by_id=chars,
        viseme_timeline=[],
        master_audio_wav=wav,
        out_mp4=out_mp4,
        width=1920,
        height=1080,
        fps=60,
        job_id="bench_throughput",
        allow_internal_placeholder=True,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 15_000
    assert stats["frames_rendered"] == 120
    assert stats["render_wall_sec"] > 0.0
    assert stats["fps_achieved"] > 5.0
    assert stats["double_buffered_ffmpeg"] is True
    assert stats["static_lighting_overlay_cached"] is True
