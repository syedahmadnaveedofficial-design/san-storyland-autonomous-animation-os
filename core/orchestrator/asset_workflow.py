from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from engines.characters.illustrated_character import IllustratedCharacterStudio
from engines.environment.illustrated_bg import IllustratedBackgroundGenerator
from schemas.contracts import (
    AdmissionDecisionCode,
    AssetQualityStatus,
    CharacterAssetContract,
    EnvironmentAssetContract,
)
from schemas.production import Screenplay
from security.financial_firewall.firewall import ZeroCostFinancialFirewall


class QuotaAwareAssetProductionWorkflow:
    """
    Step 6: Durable, Quota-Aware Incremental Asset Production & Resumption Workflow.
    - Discovers eligible illustration capability and inspects available internal quota.
    - Reuses approved SHA-256 CAS assets first so identical characters and recurring
      South Asian locations consume ZERO additional Neurons.
    - Generates missing assets incrementally, persisting a durable manifest checkpoint
      after every asset.
    - When Cloudflare daily Neurons become exhausted:
        * Preserves all completed `PROFESSIONAL_APPROVED` assets in CAS & manifest.
        * Pauses unfinished tasks cleanly (`WAITING_FOR_PROVIDER_QUOTA`) without
          substituting primitive geometric fallbacks.
        * Schedules legitimate quota-recovery verification (next UTC reset window) and
          on `produce_or_resume_assets(...)` resumes ONLY unfinished asset tasks!
    """

    def __init__(
        self,
        char_studio: IllustratedCharacterStudio,
        bg_generator: IllustratedBackgroundGenerator,
        firewall: ZeroCostFinancialFirewall,
    ) -> None:
        self.char_studio = char_studio
        self.bg_gen = bg_generator
        self.firewall = firewall

    @staticmethod
    def next_utc_quota_verifiable_window(now: datetime | None = None) -> str:
        cur = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        tomorrow_midnight = datetime(
            cur.year, cur.month, cur.day, 0, 5, 0, tzinfo=timezone.utc
        ) + timedelta(days=1)
        return tomorrow_midnight.isoformat()

    def inspect_provider_capability(self) -> dict[str, Any]:
        fw = self.firewall.get_summary()
        cf_policy = fw.get("providers", {}).get("cloudflare_workers_ai", {})
        rem_neurons = float(cf_policy.get("remaining", 0.0))
        has_creds = bool(self.char_studio.cf_account and self.char_studio.cf_token)
        return {
            "provider": "cloudflare_workers_ai",
            "model_id": IllustratedCharacterStudio.MODEL_ID,
            "license": "Apache-2.0",
            "commercial_eligible": True,
            "free_tier_hard_capped": True,
            "credentials_present": has_creds,
            "remaining_internal_neurons": rem_neurons,
            "neurons_per_request": IllustratedCharacterStudio.NEURONS_PER_GENERATION,
        }

    def produce_or_resume_assets(
        self,
        *,
        job_id: str,
        screenplay: Screenplay,
        manifest_path: Path,
        width: int = 1920,
        height: int = 1080,
        allow_internal_placeholder: bool = False,
        vision_inspector: Callable[[Path, str], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        existing_manifest: dict[str, Any] = {}
        if manifest_path.exists():
            try:
                existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                existing_manifest = {}

        char_contracts: dict[str, CharacterAssetContract] = {}
        for cid, raw_c in (existing_manifest.get("character_contracts") or {}).items():
            try:
                c_obj = CharacterAssetContract(**raw_c)
                if c_obj.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED:
                    char_contracts[cid] = c_obj
            except Exception:
                pass

        env_contracts: dict[str, EnvironmentAssetContract] = {}
        for sid, raw_e in (existing_manifest.get("environment_contracts") or {}).items():
            try:
                e_obj = EnvironmentAssetContract(**raw_e)
                if e_obj.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED:
                    env_contracts[sid] = e_obj
            except Exception:
                pass

        chars_by_id = {c.character_id: c for c in screenplay.characters}
        req_char_ids = sorted(
            {cid for sc in screenplay.scenes for cid in sc.characters if cid in chars_by_id}
        )

        cap_info = self.inspect_provider_capability()
        quota_exhausted = False
        quota_blocker: str | None = None

        def _persist(status_code: AdmissionDecisionCode) -> dict[str, Any]:
            unfinished_chars = [
                cid
                for cid in req_char_ids
                if cid not in char_contracts
                or char_contracts[cid].quality_status != AssetQualityStatus.PROFESSIONAL_APPROVED
            ]
            unfinished_envs = [
                sc.scene_id
                for sc in screenplay.scenes
                if sc.scene_id not in env_contracts
                or env_contracts[sc.scene_id].quality_status
                != AssetQualityStatus.PROFESSIONAL_APPROVED
            ]
            payload = {
                "job_id": job_id,
                "status": status_code.value,
                "provider_capability": cap_info,
                "approved_characters": len(req_char_ids) - len(unfinished_chars),
                "required_characters": len(req_char_ids),
                "approved_environments": len(screenplay.scenes) - len(unfinished_envs),
                "required_environments": len(screenplay.scenes),
                "unfinished_character_ids": unfinished_chars,
                "unfinished_scene_ids": unfinished_envs,
                "quota_blocker": quota_blocker,
                "resume_verification_after_utc": (
                    self.next_utc_quota_verifiable_window() if quota_exhausted else None
                ),
                "character_contracts": {
                    k: v.model_dump(mode="json") for k, v in char_contracts.items()
                },
                "environment_contracts": {
                    k: v.model_dump(mode="json") for k, v in env_contracts.items()
                },
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            return payload

        # 1. Incremental Character Asset Production (resuming ONLY unfinished characters)
        for cid in req_char_ids:
            if (
                cid in char_contracts
                and char_contracts[cid].quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
            ):
                continue

            c_contract = self.char_studio.prepare_character_contract(
                chars_by_id[cid],
                job_id=job_id,
                allow_internal_placeholder=allow_internal_placeholder,
                vision_inspector=vision_inspector,
            )
            char_contracts[cid] = c_contract

            if (
                not allow_internal_placeholder
                and c_contract.quality_status == AssetQualityStatus.UNAVAILABLE
                and "quota" in str(c_contract.rejection_reason or "").lower()
            ):
                quota_exhausted = True
                quota_blocker = c_contract.rejection_reason
                _persist(AdmissionDecisionCode.WAITING_FOR_PROVIDER_QUOTA)
                break
            _persist(AdmissionDecisionCode.WAITING_FOR_ASSETS)

        # 2. Incremental Environment Asset Production (deduplicated across recurring presets via CAS!)
        env_by_hash: dict[str, EnvironmentAssetContract] = {}
        for existing_env in env_contracts.values():
            if existing_env.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED:
                env_by_hash[existing_env.persistent_location_hash] = existing_env

        if not quota_exhausted:
            for sc in screenplay.scenes:
                if (
                    sc.scene_id in env_contracts
                    and env_contracts[sc.scene_id].quality_status
                    == AssetQualityStatus.PROFESSIONAL_APPROVED
                ):
                    continue

                loc_hash = self.bg_gen.compute_environment_key(
                    sc.environment_preset, sc.location, sc.time_of_day, sc.weather, width, height
                )
                if loc_hash in env_by_hash:
                    reused = env_by_hash[loc_hash].model_copy(
                        update={"location_id": sc.location}
                    )
                    env_contracts[sc.scene_id] = reused
                    _persist(AdmissionDecisionCode.WAITING_FOR_ASSETS)
                    continue

                e_contract = self.bg_gen.prepare_environment_contract(
                    sc,
                    width=width,
                    height=height,
                    job_id=job_id,
                    allow_internal_placeholder=allow_internal_placeholder,
                    vision_inspector=vision_inspector,
                )
                env_contracts[sc.scene_id] = e_contract
                if e_contract.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED:
                    env_by_hash[loc_hash] = e_contract

                if (
                    not allow_internal_placeholder
                    and e_contract.quality_status == AssetQualityStatus.UNAVAILABLE
                    and "quota" in str(e_contract.rejection_reason or "").lower()
                ):
                    quota_exhausted = True
                    quota_blocker = e_contract.rejection_reason
                    _persist(AdmissionDecisionCode.WAITING_FOR_PROVIDER_QUOTA)
                    break
                _persist(AdmissionDecisionCode.WAITING_FOR_ASSETS)

        # Determine final asset workflow status
        all_chars_ok = all(
            cid in char_contracts
            and (
                char_contracts[cid].quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
                or (
                    allow_internal_placeholder
                    and char_contracts[cid].quality_status
                    == AssetQualityStatus.INTERNAL_PLACEHOLDER
                )
            )
            for cid in req_char_ids
        )
        all_envs_ok = all(
            sc.scene_id in env_contracts
            and (
                env_contracts[sc.scene_id].quality_status
                == AssetQualityStatus.PROFESSIONAL_APPROVED
                or (
                    allow_internal_placeholder
                    and env_contracts[sc.scene_id].quality_status
                    == AssetQualityStatus.INTERNAL_PLACEHOLDER
                )
            )
            for sc in screenplay.scenes
        )
        any_rejected = any(
            c.quality_status == AssetQualityStatus.REJECTED for c in char_contracts.values()
        ) or any(e.quality_status == AssetQualityStatus.REJECTED for e in env_contracts.values())

        if quota_exhausted:
            final_code = AdmissionDecisionCode.WAITING_FOR_PROVIDER_QUOTA
        elif any_rejected:
            final_code = AdmissionDecisionCode.WAITING_FOR_QUALITY_VERIFICATION
        elif all_chars_ok and all_envs_ok:
            final_code = AdmissionDecisionCode.ADMITTED
        else:
            final_code = AdmissionDecisionCode.WAITING_FOR_ASSETS

        manifest = _persist(final_code)
        return {
            "decision": final_code,
            "character_contracts": char_contracts,
            "environment_contracts": env_contracts,
            "manifest": manifest,
        }
