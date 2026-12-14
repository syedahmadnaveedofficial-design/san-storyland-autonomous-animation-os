from __future__ import annotations

import threading
from pathlib import Path

import cairo
import numpy as np
import pytest
from PIL import Image, ImageDraw

from core.memory.creative_memory import CreativeMemoryStore
from engines.food.prop_interaction import InteractivePropEngine
from engines.lipsync.aligner import UrduHindiLipSyncEngine
from engines.quality.inspector import IndependentQualityAssurance
from engines.rigging.articulated_puppet import ArticulatedPuppetDecomposer, ArticulatedPuppetRenderer
from engines.rigging.skeleton import SkeletalAnimationEngine
from engines.screenplay.generator import ScreenplayAndStoryboardEngine
from engines.storyboard.animatic import TimedAnimaticEngine
from engines.storytelling.writers_room import AutonomousWritersRoom
from engines.voice.studio import UrduHindiVoiceStudio
from engines.voice.urdu_hindi_g2p import UrduHindiG2PProcessor
from integrations.llm.router import PrivacyAwareLLMRouter
from schemas.production import DialogueLine, FinancialAuthorizationRequest, LanguageCode
from security.financial_firewall.firewall import ZeroCostFinancialFirewall


def _make_synthetic_character_rgba() -> Image.Image:
    img = Image.new("RGBA", (320, 560), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    # Head, torso, arms, legs with clear anatomical silhouette
    draw.ellipse((118, 25, 202, 130), fill=(215, 160, 118, 255), outline=(40, 26, 18, 255), width=3)
    draw.rectangle((100, 135, 220, 330), fill=(58, 102, 128, 255), outline=(40, 26, 18, 255), width=3)
    draw.rectangle((48, 145, 98, 325), fill=(58, 102, 128, 255), outline=(40, 26, 18, 255), width=3)
    draw.rectangle((222, 145, 272, 325), fill=(58, 102, 128, 255), outline=(40, 26, 18, 255), width=3)
    draw.rectangle((108, 330, 152, 540), fill=(44, 72, 92, 255), outline=(40, 26, 18, 255), width=3)
    draw.rectangle((168, 330, 212, 540), fill=(44, 72, 92, 255), outline=(40, 26, 18, 255), width=3)
    return img


def test_14_part_contour_rig_ik_and_foot_lock():
    img = _make_synthetic_character_rgba()
    decomposer = ArticulatedPuppetDecomposer()
    parts = decomposer.decompose_rgba_image(img)
    assert parts.width > 0 and parts.height > 0

    renderer = ArticulatedPuppetRenderer()
    rig = SkeletalAnimationEngine()
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 640, 640)
    ctx = cairo.Context(surf)

    pose_stand = rig.evaluate_pose(0.4, "talk_open", "happiness", True, "AA", 0.6)
    t_stand = renderer.draw_articulated_puppet(
        ctx, parts, pose_stand, 320.0, 380.0, 1.0,
        action="talk_open", emotion="happiness", is_speaking=True, time_sec=0.4, facing=1,
    )
    pose_walk = rig.evaluate_pose(1.1, "walk_in", "neutral", False, "REST", 0.0)
    t_walk = renderer.draw_articulated_puppet(
        ctx, parts, pose_walk, 320.0, 380.0, 1.0,
        action="walk_in", emotion="neutral", is_speaking=False, time_sec=1.1, facing=1,
    )
    assert abs(t_walk["leg_stride_deg"]) > 1.0
    assert "r_hand_world" in t_stand and len(t_stand["r_hand_world"]) == 2
    assert t_stand.get("stance_foot_slip_px", 0.0) <= 2.0


def test_urdu_hindi_g2p_and_forced_lipsync(tmp_path: Path):
    dev = UrduHindiG2PProcessor.normalize_to_devanagari(
        text_roman="Ustad Ibrahim ne imaandari se 10 ashrafiyan wapas lauta deen."
    )
    assert any("\u0900" <= ch <= "\u097F" for ch in dev)
    assert "दस" in dev

    dev_from_urdu = UrduHindiG2PProcessor.normalize_to_devanagari(text_urdu="سچائی اور ایمانداری")
    assert any("\u0900" <= ch <= "\u097F" for ch in dev_from_urdu)

    wav = tmp_path / "line.wav"
    UrduHindiVoiceStudio._write_test_fixture_speech_envelope(wav, 2.0, 48000)
    aligner = UrduHindiLipSyncEngine()
    vis = aligner.align_audio_to_visemes(
        wav, "Ustad Ibrahim ne imaandari dikhayi", "char_001", fps=60, kokoro_phonemes="ustaːd ɪbraːhiːm"
    )
    lock = aligner.validate_speaker_lock(vis, "char_001")
    assert lock["valid"] is True
    assert lock["active_frames_expected_speaker"] > 10


@pytest.mark.asyncio
async def test_topic_generalization_and_timed_animatic():
    fw = ZeroCostFinancialFirewall()
    mem = CreativeMemoryStore()
    router = PrivacyAwareLLMRouter(fw)
    # Force deterministic offline path for CI without external network keys
    router.groq_key = None
    router.openrouter_key = None
    router.gemini_key = None

    wr = AutonomousWritersRoom(router, mem)
    topic = "Gaon ke imaandar barhai ki kahani, moral sachai aur hunar."
    winner, concepts = await wr.run_concept_tournament(topic, LanguageCode.URDU)
    assert len(concepts) >= 3
    assert "chai" not in winner.title.lower()

    story = await wr.write_full_story(winner, LanguageCode.URDU, target_duration_sec=570)
    assert len(story["acts"]) == 12
    assert story["word_count"] >= 950

    sp = ScreenplayAndStoryboardEngine().generate("job_gen_01", story, LanguageCode.URDU, winner.genre)
    animatic = TimedAnimaticEngine().build_timed_animatic(sp, target_duration_sec=570)
    assert animatic["total_shots"] >= 50
    assert animatic["wide_shot_cap_passed"] is True
    assert animatic["screen_direction_violations"] == 0
    assert 520.0 <= animatic["total_duration_sec"] <= 620.0


def test_five_phase_physical_prop_state_machine():
    prop = InteractivePropEngine()
    s_reach = prop.evaluate_interaction_phase(0.05)
    s_act = prop.evaluate_interaction_phase(0.55)
    s_rel = prop.evaluate_interaction_phase(0.95)
    assert s_reach["phase"] == "REACH" and s_reach["hand_attached"] is False
    assert s_act["phase"] == "ACTIVATE" and s_act["hand_attached"] is True and s_act["fill_level"] > 0.4
    assert s_rel["phase"] == "RELEASE" and s_rel["hand_attached"] is False


def test_atomic_firewall_concurrent_budget():
    fw = ZeroCostFinancialFirewall()
    # Modal hard cap is $0.80; launch 10 concurrent threads each requesting $0.20 -> at most 4 can succeed
    results: list[bool] = []
    lock = threading.Lock()

    def _worker():
        dec = fw.authorize(
            FinancialAuthorizationRequest(
                provider="modal_free_burst",
                operation="scene_render",
                units=0.20,
                unit_type="usd_credit",
                estimated_cost_pkr=0.0,
            )
        )
        with lock:
            results.append(dec.allowed)

    threads = [threading.Thread(target=_worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(results) == 4
    assert fw.policies["modal_free_burst"].remaining <= 0.001
