from __future__ import annotations

import asyncio
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

from core.memory.creative_memory import CreativeMemoryStore
from core.orchestrator.compute_router import RemoteComputeRouter
from core.orchestrator.pipeline import AutonomousProductionPipeline
from core.orchestrator.state_machine import ProductionJobRecord
from engines.food.prop_interaction import InteractivePropEngine
from engines.lipsync.aligner import UrduHindiLipSyncEngine
from engines.rigging.validator import ArticulatedRigValidator
from engines.voice.studio import UrduHindiVoiceStudio
from schemas.production import DialogueLine, EmotionType, JobCreateRequest, LanguageCode
from security.financial_firewall.firewall import ZeroCostFinancialFirewall


def run_targeted_remote_speech_and_viterbi_probes(work_dir: Path) -> dict[str, Any]:
    """
    Steps 12 & 13: Small targeted remote neural Urdu/Hindi speech & monotonic Viterbi
    forced acoustic alignment verification across 4 distinct character voices & scripts
    (without synthesizing a full 59-line episode).
    """
    studio = UrduHindiVoiceStudio(strict_neural_only=True, cache_dir=work_dir / "tts_cache")
    aligner = UrduHindiLipSyncEngine()
    cap = studio.verify_urdu_hindi_language_capability()

    probes = [
        (
            DialogueLine(
                line_id="probe_urdu_elder",
                speaker_id="c_ibrahim",
                speaker_name="Ustad Ibrahim",
                text_roman="Noor beti, pehle gaz se lakri ka naap theek lo aur randa seedha chalao.",
                text_urdu="نور بیٹی، پہلے گز سے لکڑی کا ناپ ٹھیک لو اور رندا سیدھا چلاؤ۔",
                emotion=EmotionType.AFFECTION,
            ),
            "ur_hi_elder_warm_01",
            LanguageCode.URDU,
        ),
        (
            DialogueLine(
                line_id="probe_roman_child",
                speaker_id="c_noor",
                speaker_name="Noor",
                text_roman="Abba jaan, maine safed khariya se bilkul seedha nishan laga diya hai!",
                emotion=EmotionType.HAPPINESS,
            ),
            "ur_hi_child_girl_01",
            LanguageCode.HINDUSTANI,
        ),
        (
            DialogueLine(
                line_id="probe_hindi_mentor",
                speaker_id="c_salman",
                speaker_name="Masterji Salman",
                text_roman="Ustad Ibrahim ki imaandari ne bees saal purani sachai zinda kar di.",
                text_hindi="उस्ताद इब्राहीम की ईमानदारी ने बीस साल पुरानी सच्चाई ज़िंदा कर दी।",
                emotion=EmotionType.SERIOUSNESS,
            ),
            "ur_hi_adult_male_01",
            LanguageCode.HINDI,
        ),
        (
            DialogueLine(
                line_id="probe_narrator",
                speaker_id="narrator",
                speaker_name="Narrator",
                is_narration=True,
                text_roman="Suraj ki pehli kiranon ke saath karkhanay mein sheesham ki mehak phail rahi thi.",
                emotion=EmotionType.AFFECTION,
            ),
            "narrator",
            LanguageCode.URDU,
        ),
    ]

    results: list[dict[str, Any]] = []
    for ln, profile_id, lang in probes:
        wav_path = work_dir / f"{ln.line_id}.wav"
        try:
            meta = studio.synthesize_line(ln, profile_id, lang, wav_path, allow_test_fixture_audio=False)
            frames, ev = aligner.align_audio_with_evidence(
                wav_path=wav_path,
                text=ln.text_roman,
                speaker_id=ln.speaker_id,
                line_id=ln.line_id,
                fps=60,
                kokoro_phonemes=str(meta.get("phonemes_ipa") or "") or None,
            )
            results.append(
                {
                    "line_id": ln.line_id,
                    "voice_profile": profile_id,
                    "kokoro_voice": meta.get("voice"),
                    "neural_verified": meta.get("neural_verified"),
                    "spoken_devanagari": meta.get("spoken_devanagari"),
                    "phonemes_ipa_sample": str(meta.get("phonemes_ipa", ""))[:80],
                    "duration_sec": meta.get("duration_sec"),
                    "acoustic_qc": meta.get("acoustic_qc"),
                    "viterbi_phoneme_source": ev.phoneme_source,
                    "viterbi_phoneme_count": len(ev.phoneme_timestamps),
                    "first_3_phoneme_timestamps": [
                        p.model_dump(mode="json") for p in ev.phoneme_timestamps[:3]
                    ],
                    "silence_intervals_sec": ev.silence_intervals_sec,
                    "mean_alignment_confidence": ev.mean_alignment_confidence,
                    "max_boundary_sync_error_ms": ev.max_boundary_sync_error_ms,
                    "speaker_lock_verified": ev.speaker_lock_verified,
                    "viseme_frames_count": len(frames),
                }
            )
        except Exception as exc:
            results.append({"line_id": ln.line_id, "neural_verified": False, "error": str(exc)})

    all_passed = len(results) == 4 and all(
        bool(r.get("neural_verified"))
        and bool((r.get("acoustic_qc") or {}).get("valid"))
        and bool(r.get("speaker_lock_verified"))
        and int(r.get("viterbi_phoneme_count", 0)) >= 5
        for r in results
    )
    return {
        "all_probes_verified": all_passed,
        "capability": {
            "engine": cap["engine"],
            "lang_code": cap["lang_code"],
            "license": cap["license"],
            "distinct_base_kokoro_voices": cap["distinct_base_kokoro_voices"],
            "pitch_differentiation_semitones_span": cap["pitch_differentiation_semitones_span"],
            "g2p_all_scripts_verified": cap["g2p_all_scripts_verified"],
            "linguistic_assessment": cap["linguistic_assessment"],
        },
        "probes": results,
    }


def run_live_distributed_d1_lease_probe(fw: ZeroCostFinancialFirewall) -> dict[str, Any]:
    """
    Step 9: Verifies live distributed reservation authority against Cloudflare D1:
      1. Confirms modal_free_burst hard_cap == 0.80, used >= 0.70, remaining <= 0.10.
      2. Confirms an episode request of $0.185 (> $0.10) is atomically DENIED fail-closed.
      3. Reserves a small $0.02 test lease with an idempotency key, replays the same key
         (verifying idempotent_replay == True and zero double charge), and immediately
         releases it with 0.0 actual consumption so $0.00 is consumed!
    """
    run_nonce = uuid.uuid4().hex[:8]
    denied_ep = fw.estimate_and_reserve_episode(
        num_scenes=12,
        provider="modal_free_burst",
        job_id=f"preflight_probe_12sc_{run_nonce}",
        idempotency_key=f"preflight_12sc_over_budget_{run_nonce}",
    )
    lease_key = f"preflight_atomic_idempotency_probe_{run_nonce}"
    r1 = fw.reserve_distributed_lease(
        provider="modal_free_burst",
        operation="distributed_d1_probe",
        units=0.02,
        idempotency_key=lease_key,
        job_id="preflight_d1_probe",
        ttl_sec=60.0,
    )
    r2 = fw.reserve_distributed_lease(
        provider="modal_free_burst",
        operation="distributed_d1_probe",
        units=0.02,
        idempotency_key=lease_key,
        job_id="preflight_d1_probe",
        ttl_sec=60.0,
    )
    rel = None
    if r1.get("allowed") and r1.get("lease_id"):
        rel = fw.reconcile_distributed_lease(str(r1["lease_id"]), actual_units=0.0)

    return {
        "authority_mode": fw.get_summary().get("distributed_authority_mode"),
        "over_budget_12_scene_denied": (not denied_ep.allowed),
        "over_budget_estimated_usd": denied_ep.estimated_units,
        "small_lease_allowed": bool(r1.get("allowed")),
        "idempotent_replay_verified": bool(r2.get("idempotent_replay")),
        "zero_spend_release_reconciled": rel,
        "post_probe_modal_ledger": fw.get_summary()["providers"]["modal_free_burst"],
    }


async def main() -> None:
    os.environ["MODAL_MAX_SPEND_USD"] = "0.80"
    os.environ["MAX_AUTHORIZED_SPEND_PKR"] = "0"
    os.environ["ALLOW_LOCAL_COMPUTE"] = "false"

    work_dir = Path(tempfile.mkdtemp(prefix="stage21_preflight_"))
    fw = ZeroCostFinancialFirewall(
        control_plane_url=os.environ.get("CONTROL_PLANE_URL"),
        initial_modal_used_usd=0.70,
    )

    # 1. Targeted 4-voice neural Kokoro-82M + Viterbi forced-alignment verification (Steps 12 & 13)
    speech_probe_report = run_targeted_remote_speech_and_viterbi_probes(work_dir)

    # 2. 14-part 9-sequence rig pixel audit & 7 physical carpenter/story prop audit (Steps 10 & 11)
    rig_report = ArticulatedRigValidator().validate_character_parts()
    prop_engine = InteractivePropEngine()
    prop_reports = {
        act: prop_engine.validate_physical_interaction(act)
        for act in (
            "measure_wood",
            "mark_wood",
            "plane_wood",
            "saw_wood",
            "assemble_joint",
            "read_scroll",
            "exchange_payment",
        )
    }

    # 3. Distributed Cloudflare D1 transactional lease & $0.80 cap verification (Step 9)
    d1_lease_report = run_live_distributed_d1_lease_probe(fw)

    # 4. Complete Stage 21 Preflight Admission Run (prepares/reuses approved B2 CAS illustrated
    #    character & environment contracts, enforces 540-600s animatic, checks live Vision QA,
    #    and pauses cleanly at Gate G WAITING_FOR_AUTHORIZED_BUDGET without waking Modal!)
    pipe = AutonomousProductionPipeline(
        firewall=fw,
        memory=CreativeMemoryStore(),
        strict_neural_tts=bool(speech_probe_report.get("all_probes_verified", False)),
        asset_manifest_dir=work_dir / "manifests",
    )
    req = JobCreateRequest(
        topic="Gaon ke imaandar barhai ki kahani, moral sachai aur hunar.",
        language=LanguageCode.URDU,
        target_duration_sec=570,
        target_fps=60,
        width=1920,
        height=1080,
    )
    job = ProductionJobRecord(job_id="preflight_v91_closure", topic=req.topic)
    upload_ok = bool(os.environ.get("B2_KEY_ID") and os.environ.get("B2_APPLICATION_KEY"))
    res = await pipe.execute_job(
        job,
        req,
        upload_to_private_storage=upload_ok,
        allow_test_fixture_audio=not bool(speech_probe_report.get("all_probes_verified", False)),
        allow_internal_test_placeholders=False,
        preflight_only=True,
        require_parallel_modal_budget=True,
        run_prerender_vision_qa=True,
    )
    vision_discovery = pipe.qa.discover_vision_qa_capability(probe_network=True)

    pf_rec = res.get("preflight_record") or {}
    gates_raw = pf_rec.get("gates") or {}
    asset_raw = res.get("asset_manifest") or {}

    sample_char_vision = {}
    sample_char_contract = {}
    for _cid, cdict in (asset_raw.get("character_contracts") or {}).items():
        if not sample_char_contract:
            sample_char_contract = {
                "character_id": cdict.get("character_id"),
                "character_name": cdict.get("character_name"),
                "quality_status": cdict.get("quality_status"),
                "artwork_type": cdict.get("artwork_type"),
                "content_sha256": cdict.get("content_sha256"),
                "cas_storage_key": cdict.get("cas_storage_key"),
                "rejection_reason": cdict.get("rejection_reason"),
            }
        if cdict.get("vision_inspection"):
            sample_char_vision = cdict["vision_inspection"]
            break
    sample_env_vision = {}
    sample_env_contract = {}
    for _sid, edict in (asset_raw.get("environment_contracts") or {}).items():
        if not sample_env_contract:
            sample_env_contract = {
                "location_id": edict.get("location_id"),
                "preset": edict.get("preset"),
                "quality_status": edict.get("quality_status"),
                "artwork_type": edict.get("artwork_type"),
                "content_sha256": edict.get("content_sha256"),
                "cas_storage_key": edict.get("cas_storage_key"),
                "rejection_reason": edict.get("rejection_reason"),
            }
        if edict.get("vision_inspection"):
            sample_env_vision = edict["vision_inspection"]
            break

    output = {
        "job_id": res.get("job_id"),
        "state": res.get("state"),
        "admission_decision": res.get("admission_decision"),
        "admitted_for_final_render": bool(res.get("admitted_for_final_render", False)),
        "reason": res.get("reason"),
        "shot_manifest_count": res.get("shot_manifest_count", 0),
        "preflight_record": {
            k: v for k, v in pf_rec.items() if k != "gates"
        },
        "gates_summary": {
            gk: {
                "status": gv.get("status"),
                "blocking_decision": gv.get("blocking_decision"),
                "summary": gv.get("summary"),
            }
            for gk, gv in gates_raw.items()
        },
        "asset_manifest_summary": {
            k: v
            for k, v in asset_raw.items()
            if k not in ("character_contracts", "environment_contracts")
        },
        "prerender_asset_vision_qa_samples": {
            "sample_character_contract": sample_char_contract,
            "sample_environment_contract": sample_env_contract,
            "sample_character_vision_qa": sample_char_vision,
            "sample_environment_vision_qa": sample_env_vision,
        },
        "targeted_speech_and_viterbi_report": speech_probe_report,
        "rig_9_sequence_validation": {
            "passed": rig_report["passed"],
            "sub_layers_verified": rig_report["sub_layers_verified"],
            "sequences_tested": rig_report["sequences_tested"],
        },
        "carpenter_prop_validation": {
            k: {"valid": v["valid"], "prop_name": v["prop_name"], "foley": v["synchronized_foley"]}
            for k, v in prop_reports.items()
        },
        "distributed_d1_lease_probe": d1_lease_report,
        "compute_router_snapshot": RemoteComputeRouter(fw).snapshot_routing_table(),
        "live_vision_qa_discovery": vision_discovery,
    }
    print("STAGE21_PREFLIGHT_EVIDENCE_JSON_START")
    print(json.dumps(output, indent=2))
    print("STAGE21_PREFLIGHT_EVIDENCE_JSON_END")


if __name__ == "__main__":
    asyncio.run(main())
