from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class AssetQualityStatus(str, Enum):
    """Step 5: Explicit Design-by-Contract production asset classifications."""

    PROFESSIONAL_APPROVED = "PROFESSIONAL_APPROVED"
    PENDING_INSPECTION = "PENDING_INSPECTION"
    REJECTED = "REJECTED"
    INTERNAL_PLACEHOLDER = "INTERNAL_PLACEHOLDER"
    UNAVAILABLE = "UNAVAILABLE"


class AdmissionDecisionCode(str, Enum):
    """Step 4: Machine-readable Production Admission Control decisions."""

    ADMITTED = "ADMITTED"
    WAITING_FOR_ASSETS = "WAITING_FOR_ASSETS"
    WAITING_FOR_PROVIDER_QUOTA = "WAITING_FOR_PROVIDER_QUOTA"
    WAITING_FOR_AUTHORIZED_BUDGET = "WAITING_FOR_AUTHORIZED_BUDGET"
    WAITING_FOR_QUALITY_VERIFICATION = "WAITING_FOR_QUALITY_VERIFICATION"
    BLOCKED_BY_DURATION = "BLOCKED_BY_DURATION"
    BLOCKED_BY_SECURITY = "BLOCKED_BY_SECURITY"
    BLOCKED_BY_PROVIDER_ELIGIBILITY = "BLOCKED_BY_PROVIDER_ELIGIBILITY"


class GateIdentifier(str, Enum):
    """Step 14: Preventive Quality-by-Design mandatory gates A through I."""

    GATE_A_STORY = "GATE_A_STORY"
    GATE_B_SPEECH = "GATE_B_SPEECH"
    GATE_C_CHARACTER = "GATE_C_CHARACTER"
    GATE_D_ENVIRONMENT = "GATE_D_ENVIRONMENT"
    GATE_E_ANIMATION = "GATE_E_ANIMATION"
    GATE_F_ANIMATIC = "GATE_F_ANIMATIC"
    GATE_G_RESOURCE = "GATE_G_RESOURCE"
    GATE_H_SHOT = "GATE_H_SHOT"
    GATE_I_EPISODE = "GATE_I_EPISODE"


class GateStatus(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    WAITING = "WAITING"
    UNVERIFIED = "UNVERIFIED"
    SKIPPED_INTERNAL_TEST = "SKIPPED_INTERNAL_TEST"


class AssetProvenanceRecord(BaseModel):
    provider: str
    model_id: str
    model_version: str = "v1"
    generation_params: dict[str, Any] = Field(default_factory=dict)
    source_type: Literal["generated_remote", "cas_cache_reuse", "internal_test_placeholder"] = (
        "generated_remote"
    )
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class AssetLicenseRecord(BaseModel):
    spdx_id: str = "Apache-2.0"
    commercial_eligible: bool = True
    third_party_proprietary_copied: bool = False
    attribution_notes: str = "Original SAN Storyland V9.1 asset via Apache-2.0 pipeline"


class CharacterAssetContract(BaseModel):
    """Step 5: Design-by-Contract specification for every character production asset."""

    character_id: str
    character_name: str
    persistent_identity_hash: str
    asset_version: str = "v9.1.6"
    content_sha256: str | None = None
    provenance: AssetProvenanceRecord
    licensing: AssetLicenseRecord = Field(default_factory=AssetLicenseRecord)
    artwork_type: Literal[
        "illustrated_2d_hand_drawn", "primitive_vector_placeholder", "unavailable"
    ]
    rig_compatibility: dict[str, Any] = Field(default_factory=dict)
    alpha_mask_integrity: dict[str, Any] = Field(default_factory=dict)
    canonical_proportions: dict[str, Any] = Field(default_factory=dict)
    required_viewing_angles: list[str] = Field(
        default_factory=lambda: ["three_quarter_front", "front", "side_mirrored"]
    )
    quality_status: AssetQualityStatus
    vision_inspection: dict[str, Any] = Field(default_factory=dict)
    local_cache_path: str | None = None
    cas_storage_key: str | None = None
    rejection_reason: str | None = None


class EnvironmentAssetContract(BaseModel):
    """Step 5: Design-by-Contract specification for every environment production asset."""

    location_id: str
    preset: str
    persistent_location_hash: str
    environment_version: str = "v9.1.6"
    content_sha256: str | None = None
    provenance: AssetProvenanceRecord
    licensing: AssetLicenseRecord = Field(default_factory=AssetLicenseRecord)
    artwork_type: Literal[
        "illustrated_2d_layered", "primitive_vector_placeholder", "unavailable"
    ]
    ground_plane_metadata: dict[str, Any] = Field(default_factory=dict)
    layer_metadata: dict[str, Any] = Field(default_factory=dict)
    lighting_metadata: dict[str, Any] = Field(default_factory=dict)
    perspective_metadata: dict[str, Any] = Field(default_factory=dict)
    quality_status: AssetQualityStatus
    vision_inspection: dict[str, Any] = Field(default_factory=dict)
    local_cache_path: str | None = None
    cas_storage_key: str | None = None
    rejection_reason: str | None = None


class GateEvidenceRecord(BaseModel):
    gate: GateIdentifier
    status: GateStatus
    blocking_decision: AdmissionDecisionCode | None = None
    summary: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    evaluated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class PhonemeTimestampRecord(BaseModel):
    """Step 13: Forced acoustic alignment phoneme boundary & confidence evidence."""

    phoneme: str
    viseme: str
    start_sec: float
    end_sec: float
    duration_sec: float
    acoustic_confidence: float = Field(ge=0.0, le=1.0)


class ForcedAlignmentEvidence(BaseModel):
    line_id: str
    speaker_id: str
    phoneme_source: Literal["kokoro_ipa_viterbi", "text_g2p_viterbi"]
    phoneme_sequence: list[str]
    phoneme_timestamps: list[PhonemeTimestampRecord]
    silence_intervals_sec: list[tuple[float, float]]
    mean_alignment_confidence: float = Field(ge=0.0, le=1.0)
    max_boundary_sync_error_ms: float = Field(ge=0.0)
    speaker_lock_verified: bool
    audio_duration_sec: float


class ShotManifestEntry(BaseModel):
    """Step 16: Durable per-shot production manifest record supporting selective rerendering."""

    shot_id: str
    scene_id: str
    scene_number: int
    start_sec: float
    end_sec: float
    duration_sec: float
    shot_type: str
    focus_character_id: str | None = None
    listener_character_id: str | None = None
    approved_character_hashes: dict[str, str] = Field(default_factory=dict)
    approved_environment_hash: str
    prop_dependencies: list[str] = Field(default_factory=list)
    animation_timeline: dict[str, Any] = Field(default_factory=dict)
    audio_dependencies: list[str] = Field(default_factory=list)
    camera_configuration: dict[str, Any] = Field(default_factory=dict)
    resource_estimate_usd: float = 0.0
    render_status: Literal["PENDING", "RENDERED", "INVALIDATED", "SKIPPED"] = "PENDING"
    quality_status: Literal["PENDING", "APPROVED", "FAILED", "UNVERIFIED"] = "PENDING"
    content_sha256: str | None = None
    artifact_path: str | None = None
    b2_storage_key: str | None = None
    repair_history: list[dict[str, Any]] = Field(default_factory=list)


class ProductionPreflightRecord(BaseModel):
    """Step 21: Strict preflight verification record before any expensive final render."""

    job_id: str
    decision: AdmissionDecisionCode
    admitted_for_final_render: bool
    modal_hard_cap_usd: float = 0.80
    modal_consumed_usd: float
    modal_remaining_total_credit_usd: float
    modal_protected_safety_reserve_usd: float = 0.20
    remaining_authorized_budget_usd: float
    estimated_episode_render_cost_usd: float
    budget_sufficient: bool
    approved_characters_count: int
    required_characters_count: int
    approved_environments_count: int
    required_environments_count: int
    primitive_placeholders_present: bool
    rigs_validated: bool
    speech_quality_verified: bool
    forced_lipsync_verified: bool
    storyboard_approved: bool
    animatic_duration_sec: float
    duration_within_540_600_contract: bool
    vision_qa_operational: bool
    gates: dict[str, GateEvidenceRecord] = Field(default_factory=dict)
    blocking_reasons: list[str] = Field(default_factory=list)
    resume_manifest_key: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
