from __future__ import annotations

from typing import Any

from schemas.contracts import (
    AdmissionDecisionCode,
    AssetQualityStatus,
    CharacterAssetContract,
    EnvironmentAssetContract,
    ForcedAlignmentEvidence,
    GateEvidenceRecord,
    GateIdentifier,
    GateStatus,
    ProductionPreflightRecord,
    ShotManifestEntry,
)
from schemas.production import Screenplay
from security.financial_firewall.firewall import ZeroCostFinancialFirewall


class ProductionAdmissionController:
    """
    Steps 4, 14 & 21: Preventive Quality-by-Design & Distributed Resource Admission Control.
    Evaluates mandatory pre-render Gates A through G and emits an explicit, machine-readable
    `AdmissionDecisionCode` plus a `ProductionPreflightRecord`.

    Invariant:
      NO expensive remote pixel rendering may start unless `decision == AdmissionDecisionCode.ADMITTED`
      (or `allow_internal_test_placeholders=True` strictly in offline unit tests).
    """

    STRICT_MIN_DURATION_SEC = 540.0
    STRICT_MAX_DURATION_SEC = 600.0
    MODAL_PROTECTED_RESERVE_USD = 0.20
    MODAL_TOTAL_FREE_CREDIT_USD = 1.00

    def evaluate_preflight_admission(
        self,
        *,
        job_id: str,
        screenplay: Screenplay,
        originality_report: dict[str, Any],
        voice_metadata: list[dict[str, Any]],
        alignment_evidence: list[ForcedAlignmentEvidence],
        character_contracts: dict[str, CharacterAssetContract],
        environment_contracts: dict[str, EnvironmentAssetContract],
        rig_validation_report: dict[str, Any],
        animatic_report: dict[str, Any],
        shot_manifest: list[ShotManifestEntry],
        firewall: ZeroCostFinancialFirewall,
        vision_qa_status: dict[str, Any],
        target_duration_sec: float = 570.0,
        require_parallel_modal_budget: bool = True,
        allow_internal_test_placeholders: bool = False,
    ) -> ProductionPreflightRecord:
        gates: dict[str, GateEvidenceRecord] = {}
        blocking_reasons: list[str] = []
        primary_decision: AdmissionDecisionCode | None = None

        def _record_blocker(code: AdmissionDecisionCode, reason: str) -> None:
            nonlocal primary_decision
            blocking_reasons.append(reason)
            if primary_decision is None:
                primary_decision = code

        # 0. Security & Firewall Integrity Check
        fw_summary = firewall.get_summary()
        modal_prov = fw_summary.get("providers", {}).get("modal_free_burst", {})
        modal_cap = float(modal_prov.get("free_limit", ZeroCostFinancialFirewall.MODAL_HARD_CAP_USD))
        modal_used = float(modal_prov.get("used", 0.0))
        modal_reserved = float(modal_prov.get("reserved", 0.0))

        if fw_summary.get("kill_switch_active"):
            _record_blocker(
                AdmissionDecisionCode.BLOCKED_BY_SECURITY,
                "Emergency kill switch is active.",
            )
        if modal_cap > ZeroCostFinancialFirewall.MODAL_HARD_CAP_USD + 1e-9:
            _record_blocker(
                AdmissionDecisionCode.BLOCKED_BY_SECURITY,
                f"Unauthorized financial firewall cap {modal_cap:.2f} > $0.80.",
            )
        if float(fw_summary.get("total_spent_pkr", 0.0)) > 0.0:
            _record_blocker(
                AdmissionDecisionCode.BLOCKED_BY_SECURITY,
                "Expenditure > PKR 0 detected.",
            )

        # Gate A — Story Approval
        orig_passed = bool(originality_report.get("passed", False))
        orig_score = float(originality_report.get("originality_score", 0.0))
        is_long_form = target_duration_sec >= 540.0
        min_scenes = 10 if is_long_form else 1
        story_ok = (
            orig_passed
            and orig_score >= 75.0
            and len(screenplay.scenes) >= min_scenes
            and len(screenplay.characters) >= 1
            and bool(screenplay.moral.strip())
        )
        gates[GateIdentifier.GATE_A_STORY.value] = GateEvidenceRecord(
            gate=GateIdentifier.GATE_A_STORY,
            status=GateStatus.PASSED if story_ok else GateStatus.FAILED,
            blocking_decision=None if story_ok else AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION,
            summary=(
                f"Story '{screenplay.title}' verified ({len(screenplay.scenes)} scenes, originality={orig_score:.1f})."
                if story_ok
                else f"Story gate failed (passed={orig_passed}, score={orig_score:.1f}, scenes={len(screenplay.scenes)})."
            ),
            evidence={
                "originality_passed": orig_passed,
                "originality_score": orig_score,
                "scene_count": len(screenplay.scenes),
                "word_count": screenplay.word_count,
                "character_count": len(screenplay.characters),
            },
        )
        if not story_ok:
            _record_blocker(
                AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION,
                gates[GateIdentifier.GATE_A_STORY.value].summary,
            )

        # Gate B — Speech & Forced Acoustic Alignment Approval
        total_lines = sum(len(sc.dialogue) for sc in screenplay.scenes)
        neural_lines = sum(1 for m in voice_metadata if m.get("neural_verified"))
        valid_acoustics = sum(
            1 for m in voice_metadata if (m.get("acoustic_qc") or {}).get("valid", True)
        )
        devanagari_lines = sum(
            1
            for m in voice_metadata
            if any("\u0900" <= ch <= "\u097F" for ch in str(m.get("spoken_devanagari", "")))
        )
        non_narr_lines = sum(
            1 for sc in screenplay.scenes for ln in sc.dialogue if not ln.is_narration
        )
        align_ok = (
            len(alignment_evidence) >= non_narr_lines
            and all(
                ev.speaker_lock_verified and ev.mean_alignment_confidence >= 0.45
                for ev in alignment_evidence
            )
        )

        if allow_internal_test_placeholders:
            speech_ok = len(voice_metadata) >= total_lines and align_ok
        else:
            speech_ok = (
                total_lines > 0
                and neural_lines == total_lines
                and valid_acoustics == len(voice_metadata)
                and devanagari_lines == len(voice_metadata)
                and align_ok
            )

        gates[GateIdentifier.GATE_B_SPEECH.value] = GateEvidenceRecord(
            gate=GateIdentifier.GATE_B_SPEECH,
            status=(
                GateStatus.SKIPPED_INTERNAL_TEST
                if (allow_internal_test_placeholders and speech_ok and neural_lines < total_lines)
                else (GateStatus.PASSED if speech_ok else GateStatus.FAILED)
            ),
            blocking_decision=None if speech_ok else AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION,
            summary=(
                f"Speech & Viterbi forced alignment verified ({len(voice_metadata)}/{total_lines} lines)."
                if speech_ok
                else f"Speech or forced acoustic alignment failed (neural={neural_lines}/{total_lines}, align_ok={align_ok})."
            ),
            evidence={
                "total_dialogue_lines": total_lines,
                "neural_verified_lines": neural_lines,
                "devanagari_g2p_lines": devanagari_lines,
                "valid_acoustic_lines": valid_acoustics,
                "aligned_character_lines": len(alignment_evidence),
                "expected_character_lines": non_narr_lines,
                "mean_alignment_confidence": round(
                    sum(e.mean_alignment_confidence for e in alignment_evidence)
                    / max(1, len(alignment_evidence)),
                    4,
                ),
            },
        )
        if not speech_ok:
            _record_blocker(
                AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION,
                gates[GateIdentifier.GATE_B_SPEECH.value].summary,
            )

        # Gate C — Character Asset Approval
        req_char_ids = sorted({cid for sc in screenplay.scenes for cid in sc.characters})
        approved_chars = [
            cid
            for cid in req_char_ids
            if cid in character_contracts
            and character_contracts[cid].quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
            and character_contracts[cid].artwork_type == "illustrated_2d_hand_drawn"
        ]
        placeholder_chars = [
            cid
            for cid in req_char_ids
            if cid in character_contracts
            and (
                character_contracts[cid].quality_status == AssetQualityStatus.INTERNAL_PLACEHOLDER
                or character_contracts[cid].artwork_type == "primitive_vector_placeholder"
            )
        ]
        quota_blocked_chars = [
            cid
            for cid in req_char_ids
            if cid in character_contracts
            and character_contracts[cid].quality_status == AssetQualityStatus.UNAVAILABLE
            and "quota" in str(character_contracts[cid].rejection_reason or "").lower()
        ]
        rejected_chars = [
            cid
            for cid in req_char_ids
            if cid in character_contracts
            and character_contracts[cid].quality_status == AssetQualityStatus.REJECTED
        ]

        if allow_internal_test_placeholders:
            char_gate_ok = len(rejected_chars) == 0 and all(
                cid in character_contracts for cid in req_char_ids
            )
        else:
            char_gate_ok = len(approved_chars) == len(req_char_ids) and len(placeholder_chars) == 0

        char_block_code: AdmissionDecisionCode | None = None
        if not char_gate_ok:
            if quota_blocked_chars:
                char_block_code = AdmissionDecisionCode.WAITING_FOR_PROVIDER_QUOTA
            elif rejected_chars:
                char_block_code = AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION
            else:
                char_block_code = AdmissionDecisionCode.WAITING_FOR_ASSETS

        gates[GateIdentifier.GATE_C_CHARACTER.value] = GateEvidenceRecord(
            gate=GateIdentifier.GATE_C_CHARACTER,
            status=(
                GateStatus.SKIPPED_INTERNAL_TEST
                if (allow_internal_test_placeholders and char_gate_ok and len(approved_chars) < len(req_char_ids))
                else (
                    GateStatus.PASSED
                    if char_gate_ok
                    else (
                        GateStatus.WAITING
                        if char_block_code
                        in (
                            AdmissionDecisionCode.WAITING_FOR_PROVIDER_QUOTA,
                            AdmissionDecisionCode.WAITING_FOR_ASSETS,
                        )
                        else GateStatus.FAILED
                    )
                )
            ),
            blocking_decision=char_block_code,
            summary=(
                f"Character assets approved ({len(approved_chars)}/{len(req_char_ids)} illustrated)."
                if char_gate_ok
                else (
                    f"Character assets incomplete: approved={len(approved_chars)}/{len(req_char_ids)}, "
                    f"placeholders={len(placeholder_chars)}, rejected={len(rejected_chars)}, "
                    f"quota_waiting={len(quota_blocked_chars)}."
                )
            ),
            evidence={
                "required_characters": req_char_ids,
                "approved_characters": approved_chars,
                "placeholder_characters": placeholder_chars,
                "rejected_characters": rejected_chars,
                "quota_waiting_characters": quota_blocked_chars,
            },
        )
        if not char_gate_ok and char_block_code is not None:
            _record_blocker(char_block_code, gates[GateIdentifier.GATE_C_CHARACTER.value].summary)

        # Gate D — Environment Asset Approval
        req_scene_ids = [sc.scene_id for sc in screenplay.scenes]
        approved_envs = [
            sid
            for sid in req_scene_ids
            if sid in environment_contracts
            and environment_contracts[sid].quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
            and environment_contracts[sid].artwork_type == "illustrated_2d_layered"
        ]
        placeholder_envs = [
            sid
            for sid in req_scene_ids
            if sid in environment_contracts
            and (
                environment_contracts[sid].quality_status == AssetQualityStatus.INTERNAL_PLACEHOLDER
                or environment_contracts[sid].artwork_type == "primitive_vector_placeholder"
            )
        ]
        quota_blocked_envs = [
            sid
            for sid in req_scene_ids
            if sid in environment_contracts
            and environment_contracts[sid].quality_status == AssetQualityStatus.UNAVAILABLE
            and "quota" in str(environment_contracts[sid].rejection_reason or "").lower()
        ]
        rejected_envs = [
            sid
            for sid in req_scene_ids
            if sid in environment_contracts
            and environment_contracts[sid].quality_status == AssetQualityStatus.REJECTED
        ]

        if allow_internal_test_placeholders:
            env_gate_ok = len(rejected_envs) == 0 and all(
                sid in environment_contracts for sid in req_scene_ids
            )
        else:
            env_gate_ok = len(approved_envs) == len(req_scene_ids) and len(placeholder_envs) == 0

        env_block_code: AdmissionDecisionCode | None = None
        if not env_gate_ok:
            if quota_blocked_envs:
                env_block_code = AdmissionDecisionCode.WAITING_FOR_PROVIDER_QUOTA
            elif rejected_envs:
                env_block_code = AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION
            else:
                env_block_code = AdmissionDecisionCode.WAITING_FOR_ASSETS

        gates[GateIdentifier.GATE_D_ENVIRONMENT.value] = GateEvidenceRecord(
            gate=GateIdentifier.GATE_D_ENVIRONMENT,
            status=(
                GateStatus.SKIPPED_INTERNAL_TEST
                if (allow_internal_test_placeholders and env_gate_ok and len(approved_envs) < len(req_scene_ids))
                else (
                    GateStatus.PASSED
                    if env_gate_ok
                    else (
                        GateStatus.WAITING
                        if env_block_code
                        in (
                            AdmissionDecisionCode.WAITING_FOR_PROVIDER_QUOTA,
                            AdmissionDecisionCode.WAITING_FOR_ASSETS,
                        )
                        else GateStatus.FAILED
                    )
                )
            ),
            blocking_decision=env_block_code,
            summary=(
                f"Environment assets approved ({len(approved_envs)}/{len(req_scene_ids)} illustrated scenes)."
                if env_gate_ok
                else (
                    f"Environment assets incomplete: approved={len(approved_envs)}/{len(req_scene_ids)}, "
                    f"placeholders={len(placeholder_envs)}, rejected={len(rejected_envs)}, "
                    f"quota_waiting={len(quota_blocked_envs)}."
                )
            ),
            evidence={
                "required_scenes": req_scene_ids,
                "approved_scenes": approved_envs,
                "placeholder_scenes": placeholder_envs,
                "rejected_scenes": rejected_envs,
                "quota_waiting_scenes": quota_blocked_envs,
            },
        )
        if not env_gate_ok and env_block_code is not None:
            _record_blocker(env_block_code, gates[GateIdentifier.GATE_D_ENVIRONMENT.value].summary)

        # Gate E — Animation & 14-Part Rig Approval
        rigs_ok = bool(rig_validation_report.get("passed", False))
        gates[GateIdentifier.GATE_E_ANIMATION.value] = GateEvidenceRecord(
            gate=GateIdentifier.GATE_E_ANIMATION,
            status=GateStatus.PASSED if rigs_ok else GateStatus.FAILED,
            blocking_decision=None if rigs_ok else AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION,
            summary=(
                "14-part articulated rigs, foot-lock constraints, and prop interactions verified."
                if rigs_ok
                else f"Rig/acting validation failed: {rig_validation_report.get('reason', 'invalid rig')}."
            ),
            evidence=rig_validation_report,
        )
        if not rigs_ok:
            _record_blocker(
                AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION,
                gates[GateIdentifier.GATE_E_ANIMATION.value].summary,
            )

        # Gate F — Animatic & Strict 540s..600s Waveform Duration Approval
        animatic_dur = float(animatic_report.get("total_duration_sec", 0.0))
        wide_ok = bool(animatic_report.get("wide_shot_cap_passed", False))
        axis_ok = int(animatic_report.get("screen_direction_violations", 0)) == 0
        if is_long_form:
            dur_ok = self.STRICT_MIN_DURATION_SEC <= animatic_dur <= self.STRICT_MAX_DURATION_SEC
        else:
            dur_ok = animatic_dur >= 6.0

        animatic_ok = dur_ok and wide_ok and axis_ok and len(shot_manifest) > 0
        gates[GateIdentifier.GATE_F_ANIMATIC.value] = GateEvidenceRecord(
            gate=GateIdentifier.GATE_F_ANIMATIC,
            status=GateStatus.PASSED if animatic_ok else GateStatus.FAILED,
            blocking_decision=(
                None
                if animatic_ok
                else (
                    AdmissionDecisionCode.BLOCKED_BY_DURATION
                    if not dur_ok
                    else AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION
                )
            ),
            summary=(
                f"Waveform-timed animatic approved ({animatic_dur:.2f}s within [540s, 600s], {len(shot_manifest)} shots)."
                if (animatic_ok and is_long_form)
                else (
                    f"Short-form animatic approved ({animatic_dur:.2f}s, {len(shot_manifest)} shots)."
                    if animatic_ok
                    else f"Animatic gate blocked: duration={animatic_dur:.2f}s (required 540.0s..600.0s), wide_ok={wide_ok}, axis_ok={axis_ok}."
                )
            ),
            evidence={
                "animatic_duration_sec": animatic_dur,
                "duration_contract_min_sec": self.STRICT_MIN_DURATION_SEC if is_long_form else 6.0,
                "duration_contract_max_sec": self.STRICT_MAX_DURATION_SEC if is_long_form else 539.9,
                "duration_within_contract": dur_ok,
                "wide_shot_ratio": animatic_report.get("wide_shot_ratio"),
                "wide_shot_cap_passed": wide_ok,
                "screen_direction_violations": animatic_report.get("screen_direction_violations"),
                "shot_count": len(shot_manifest),
            },
        )
        if not animatic_ok:
            _record_blocker(
                AdmissionDecisionCode.BLOCKED_BY_DURATION
                if not dur_ok
                else AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION,
                gates[GateIdentifier.GATE_F_ANIMATIC.value].summary,
            )

        # Vision QA Operational Readiness Check (Required before expensive production render)
        vision_ready = (
            True
            if allow_internal_test_placeholders
            else bool(vision_qa_status.get("operational", False))
        )
        if not vision_ready:
            _record_blocker(
                AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION,
                f"Independent Vision QA is not operational: {vision_qa_status.get('reason', 'UNVERIFIED')}.",
            )

        # Gate G — Distributed Resource & Authorized Financial Budget Approval
        scenes_needing_render = len(
            {
                s.scene_id
                for s in shot_manifest
                if not (s.render_status == "RENDERED" and s.quality_status == "APPROVED")
            }
        ) or len(screenplay.scenes)

        est_render_cost_usd = (
            round(
                ZeroCostFinancialFirewall.MODAL_ORCHESTRATOR_OVERHEAD_USD
                + scenes_needing_render * ZeroCostFinancialFirewall.MODAL_PER_SCENE_ESTIMATE_USD,
                4,
            )
            if require_parallel_modal_budget
            else 0.0
        )
        remaining_authorized_usd = round(max(0.0, modal_cap - (modal_used + modal_reserved)), 4)
        remaining_total_credit_usd = round(
            max(0.0, self.MODAL_TOTAL_FREE_CREDIT_USD - modal_used), 4
        )
        safety_reserve_intact = (
            round(remaining_total_credit_usd - est_render_cost_usd, 4)
            >= self.MODAL_PROTECTED_RESERVE_USD
            if require_parallel_modal_budget
            else True
        )
        budget_ok = (
            (est_render_cost_usd <= remaining_authorized_usd and safety_reserve_intact)
            if require_parallel_modal_budget
            else True
        )

        gates[GateIdentifier.GATE_G_RESOURCE.value] = GateEvidenceRecord(
            gate=GateIdentifier.GATE_G_RESOURCE,
            status=GateStatus.PASSED if budget_ok else GateStatus.WAITING,
            blocking_decision=None if budget_ok else AdmissionDecisionCode.WAITING_FOR_AUTHORIZED_BUDGET,
            summary=(
                f"Authorized rendering budget sufficient (est=${est_render_cost_usd:.3f} <= remaining=${remaining_authorized_usd:.3f})."
                if budget_ok
                else (
                    f"Insufficient authorized Modal budget under strict $0.80 firewall: "
                    f"estimated=${est_render_cost_usd:.3f} > remaining_authorized=${remaining_authorized_usd:.3f} "
                    f"(total remaining=${remaining_total_credit_usd:.2f}, protected safety reserve=${self.MODAL_PROTECTED_RESERVE_USD:.2f})."
                )
            ),
            evidence={
                "modal_hard_cap_usd": modal_cap,
                "modal_consumed_usd": modal_used,
                "modal_reserved_usd": modal_reserved,
                "remaining_authorized_budget_usd": remaining_authorized_usd,
                "remaining_total_credit_usd": remaining_total_credit_usd,
                "protected_safety_reserve_usd": self.MODAL_PROTECTED_RESERVE_USD,
                "scenes_requiring_render": scenes_needing_render,
                "estimated_episode_render_cost_usd": est_render_cost_usd,
                "safety_reserve_intact": safety_reserve_intact,
                "budget_sufficient": budget_ok,
            },
        )
        if not budget_ok:
            _record_blocker(
                AdmissionDecisionCode.WAITING_FOR_AUTHORIZED_BUDGET,
                gates[GateIdentifier.GATE_G_RESOURCE.value].summary,
            )

        # Gate H & Gate I remain PENDING at preflight stage (evaluated post-shot & post-assembly)
        gates[GateIdentifier.GATE_H_SHOT.value] = GateEvidenceRecord(
            gate=GateIdentifier.GATE_H_SHOT,
            status=GateStatus.WAITING,
            summary="Pending incremental shot-level rendering & inspection.",
            evidence={"shots_scheduled": len(shot_manifest)},
        )
        gates[GateIdentifier.GATE_I_EPISODE.value] = GateEvidenceRecord(
            gate=GateIdentifier.GATE_I_EPISODE,
            status=GateStatus.WAITING,
            summary="Pending final episode assembly & 3-dimension verification.",
            evidence={},
        )

        final_decision = (
            AdmissionDecisionCode.ADMITTED
            if (primary_decision is None and not blocking_reasons)
            else (primary_decision or AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION)
        )
        placeholders_present = bool(placeholder_chars or placeholder_envs)

        return ProductionPreflightRecord(
            job_id=job_id,
            decision=final_decision,
            admitted_for_final_render=(final_decision == AdmissionDecisionCode.ADMITTED),
            modal_hard_cap_usd=modal_cap,
            modal_consumed_usd=modal_used,
            modal_remaining_total_credit_usd=remaining_total_credit_usd,
            modal_protected_safety_reserve_usd=self.MODAL_PROTECTED_RESERVE_USD,
            remaining_authorized_budget_usd=remaining_authorized_usd,
            estimated_episode_render_cost_usd=est_render_cost_usd,
            budget_sufficient=budget_ok,
            approved_characters_count=len(approved_chars),
            required_characters_count=len(req_char_ids),
            approved_environments_count=len(approved_envs),
            required_environments_count=len(req_scene_ids),
            primitive_placeholders_present=placeholders_present,
            rigs_validated=rigs_ok,
            speech_quality_verified=speech_ok,
            forced_lipsync_verified=align_ok,
            storyboard_approved=wide_ok and axis_ok,
            animatic_duration_sec=animatic_dur,
            duration_within_540_600_contract=dur_ok,
            vision_qa_operational=vision_ready,
            gates=gates,
            blocking_reasons=blocking_reasons,
            resume_manifest_key=f"jobs/{job_id}/manifests/preflight_record.json",
        )
