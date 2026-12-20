from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from schemas.contracts import (
    AssetQualityStatus,
    CharacterAssetContract,
    EnvironmentAssetContract,
    ShotManifestEntry,
)
from schemas.production import Screenplay


class DurableShotManifestManager:
    """
    Step 16: Incremental Shot-Level Production & Selective Repair Manifest.
    - Builds a durable shot manifest linking every shot (`ShotManifestEntry`) to its
      exact approved character content hashes, approved environment content hash,
      audio/viseme dependencies, camera framing, and per-shot resource estimate.
    - Tracks render status (`PENDING`, `RENDERED`, `INVALIDATED`) and quality status
      (`PENDING`, `APPROVED`, `FAILED`, `UNVERIFIED`).
    - When a shot or scene fails inspection or an underlying asset/engine is repaired,
      invalidates ONLY the affected shots while preserving all unaffected `APPROVED`
      shots so full-episode rerendering is strictly eliminated.
    """

    MODAL_COST_PER_SECOND_USD = 0.00031  # ~$0.18 across 580s (~$0.015/scene)

    def build_manifest(
        self,
        job_id: str,
        screenplay: Screenplay,
        animatic_report: dict[str, Any],
        character_contracts: dict[str, CharacterAssetContract],
        environment_contracts: dict[str, EnvironmentAssetContract],
    ) -> list[ShotManifestEntry]:
        entries: list[ShotManifestEntry] = []
        scenes_by_id = {sc.scene_id: sc for sc in screenplay.scenes}

        for raw_shot in animatic_report.get("shots", []):
            scene_id = str(raw_shot["scene_id"])
            sc = scenes_by_id.get(scene_id)
            if sc is None:
                continue

            char_hashes: dict[str, str] = {}
            for cid in sc.characters:
                c_contract = character_contracts.get(cid)
                if (
                    c_contract is not None
                    and c_contract.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
                    and c_contract.content_sha256
                ):
                    char_hashes[cid] = c_contract.content_sha256

            env_contract = environment_contracts.get(scene_id)
            env_hash = (
                env_contract.content_sha256
                if (
                    env_contract is not None
                    and env_contract.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
                    and env_contract.content_sha256
                )
                else ""
            )

            dur = round(max(0.1, float(raw_shot["end_sec"]) - float(raw_shot["start_sec"])), 3)
            prop_act = raw_shot.get("prop_action")
            props = [str(prop_act)] if prop_act else []
            audio_deps = [ln.line_id for ln in sc.dialogue]

            entries.append(
                ShotManifestEntry(
                    shot_id=str(raw_shot["shot_id"]),
                    scene_id=scene_id,
                    scene_number=sc.scene_number,
                    start_sec=float(raw_shot["start_sec"]),
                    end_sec=float(raw_shot["end_sec"]),
                    duration_sec=dur,
                    shot_type=str(raw_shot["shot_type"]),
                    focus_character_id=raw_shot.get("focus_character_id"),
                    listener_character_id=raw_shot.get("listener_character_id"),
                    approved_character_hashes=char_hashes,
                    approved_environment_hash=env_hash,
                    prop_dependencies=props,
                    animation_timeline={
                        "acting_objective": raw_shot.get("acting_objective", "deliver_dialogue"),
                        "emotion": raw_shot.get("emotion", "neutral"),
                        "prop_phase": raw_shot.get("prop_phase", "NONE"),
                    },
                    audio_dependencies=audio_deps,
                    camera_configuration={
                        "shot_type": str(raw_shot["shot_type"]),
                        "camera_zoom": float(raw_shot.get("camera_zoom", 1.0)),
                        "pan_x": float(raw_shot.get("pan_x", 0.0)),
                        "pan_y": float(raw_shot.get("pan_y", 0.0)),
                        "screen_direction_valid": bool(raw_shot.get("screen_direction_valid", True)),
                    },
                    resource_estimate_usd=round(dur * self.MODAL_COST_PER_SECOND_USD, 6),
                )
            )
        return entries

    @staticmethod
    def mark_shot_rendered_and_inspected(
        entries: list[ShotManifestEntry],
        shot_id: str,
        *,
        artifact_path: Path | None,
        quality_approved: bool,
        defect_reason: str | None = None,
        b2_storage_key: str | None = None,
    ) -> None:
        content_hash: str | None = None
        if artifact_path is not None and artifact_path.exists():
            content_hash = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

        for entry in entries:
            if entry.shot_id == shot_id:
                entry.render_status = "RENDERED"
                entry.quality_status = "APPROVED" if quality_approved else "FAILED"
                entry.content_sha256 = content_hash
                entry.artifact_path = str(artifact_path) if artifact_path else entry.artifact_path
                entry.b2_storage_key = b2_storage_key or entry.b2_storage_key
                if not quality_approved and defect_reason:
                    entry.repair_history.append(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "event": "QUALITY_FAILED",
                            "defect": defect_reason,
                        }
                    )
                break

    @staticmethod
    def invalidate_failed_or_dependent_shots(
        entries: list[ShotManifestEntry],
        *,
        failed_shot_ids: set[str] | None = None,
        updated_character_id: str | None = None,
        updated_scene_id: str | None = None,
        reason: str = "targeted_component_repair",
    ) -> list[str]:
        """
        Invalidates ONLY the failed shots or shots depending on a modified character/scene,
        strictly preserving all unaffected `APPROVED` shots.
        Returns the list of shot_ids scheduled for selective rerendering.
        """
        invalidated: list[str] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        for entry in entries:
            hit = False
            if failed_shot_ids and entry.shot_id in failed_shot_ids:
                hit = True
            elif updated_scene_id and entry.scene_id == updated_scene_id:
                hit = True
            elif updated_character_id and (
                updated_character_id in entry.approved_character_hashes
                or entry.focus_character_id == updated_character_id
            ):
                hit = True

            if hit:
                entry.render_status = "INVALIDATED"
                entry.quality_status = "PENDING"
                entry.content_sha256 = None
                entry.repair_history.append(
                    {
                        "timestamp": now_iso,
                        "event": "SELECTIVE_RERENDER_SCHEDULED",
                        "reason": reason,
                    }
                )
                invalidated.append(entry.shot_id)
        return invalidated

    @staticmethod
    def shots_requiring_render(entries: list[ShotManifestEntry]) -> list[ShotManifestEntry]:
        return [
            e
            for e in entries
            if not (
                e.render_status == "RENDERED"
                and e.quality_status == "APPROVED"
                and e.content_sha256
            )
        ]

    @staticmethod
    def scenes_requiring_render(entries: list[ShotManifestEntry]) -> list[str]:
        needed = {
            e.scene_id
            for e in entries
            if not (
                e.render_status == "RENDERED"
                and e.quality_status == "APPROVED"
                and e.content_sha256
            )
        }
        ordered: list[str] = []
        for e in entries:
            if e.scene_id in needed and e.scene_id not in ordered:
                ordered.append(e.scene_id)
        return ordered

    @staticmethod
    def all_shots_approved(entries: list[ShotManifestEntry]) -> bool:
        return bool(entries) and all(
            e.render_status == "RENDERED"
            and e.quality_status == "APPROVED"
            and bool(e.content_sha256)
            for e in entries
        )

    @staticmethod
    def to_json_bytes(entries: list[ShotManifestEntry]) -> bytes:
        return json.dumps(
            [e.model_dump(mode="json") for e in entries], indent=2, sort_keys=True
        ).encode("utf-8")
