from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from schemas.production import ProductionState


VALID_TRANSITIONS: dict[ProductionState, set[ProductionState]] = {
    ProductionState.QUEUED: {
        ProductionState.RESOURCE_CHECK,
        ProductionState.CANCELLED,
        ProductionState.FAILED,
    },
    ProductionState.RESOURCE_CHECK: {
        ProductionState.STORY_CONCEPT_GENERATION,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.PAUSED_AUTHORIZATION_REQUIRED,
        ProductionState.CANCELLED,
        ProductionState.FAILED,
    },
    ProductionState.STORY_CONCEPT_GENERATION: {
        ProductionState.STORY_WRITING,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.STORY_WRITING: {
        ProductionState.STORY_QUALITY_REVIEW,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.STORY_QUALITY_REVIEW: {
        ProductionState.SCREENPLAY_GENERATION,
        ProductionState.STORY_WRITING,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.SCREENPLAY_GENERATION: {
        ProductionState.VOICE_GENERATION,
        ProductionState.STORYBOARD_GENERATION,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.STORYBOARD_GENERATION: {
        ProductionState.CHARACTER_PREPARATION,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.PAUSED_AUTHORIZATION_REQUIRED,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.CHARACTER_PREPARATION: {
        ProductionState.ENVIRONMENT_PREPARATION,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.PAUSED_AUTHORIZATION_REQUIRED,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.ENVIRONMENT_PREPARATION: {
        ProductionState.VOICE_GENERATION,
        ProductionState.ANIMATION_PRODUCTION,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.PAUSED_AUTHORIZATION_REQUIRED,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.VOICE_GENERATION: {
        ProductionState.LIP_SYNC_GENERATION,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.PAUSED_AUTHORIZATION_REQUIRED,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.LIP_SYNC_GENERATION: {
        ProductionState.STORYBOARD_GENERATION,
        ProductionState.ANIMATION_PRODUCTION,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.ANIMATION_PRODUCTION: {
        ProductionState.REMOTE_RENDERING,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.PAUSED_AUTHORIZATION_REQUIRED,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.REMOTE_RENDERING: {
        ProductionState.POST_PRODUCTION,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.POST_PRODUCTION: {
        ProductionState.QUALITY_INSPECTION,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.QUALITY_INSPECTION: {
        ProductionState.FINAL_MASTERING,
        ProductionState.AUTONOMOUS_REPAIR,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.AUTONOMOUS_REPAIR: {
        ProductionState.STORY_WRITING,
        ProductionState.VOICE_GENERATION,
        ProductionState.ANIMATION_PRODUCTION,
        ProductionState.REMOTE_RENDERING,
        ProductionState.POST_PRODUCTION,
        ProductionState.QUALITY_INSPECTION,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.PAUSED_RESOURCE_LIMIT,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.FINAL_MASTERING: {
        ProductionState.READY_FOR_DELIVERY,
        ProductionState.PAUSED_QUALITY_FAILURE,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.READY_FOR_DELIVERY: {
        ProductionState.DELIVERED,
        ProductionState.FAILED,
        ProductionState.CANCELLED,
    },
    ProductionState.PAUSED_RESOURCE_LIMIT: {
        ProductionState.RESOURCE_CHECK,
        ProductionState.CANCELLED,
    },
    ProductionState.PAUSED_QUALITY_FAILURE: {
        ProductionState.AUTONOMOUS_REPAIR,
        ProductionState.CANCELLED,
    },
    ProductionState.PAUSED_AUTHORIZATION_REQUIRED: {
        ProductionState.RESOURCE_CHECK,
        ProductionState.CANCELLED,
    },
    ProductionState.DELIVERED: set(),
    ProductionState.FAILED: {ProductionState.QUEUED},
    ProductionState.CANCELLED: set(),
}

PROGRESS_BY_STATE: dict[ProductionState, float] = {
    ProductionState.QUEUED: 2.0,
    ProductionState.RESOURCE_CHECK: 5.0,
    ProductionState.STORY_CONCEPT_GENERATION: 12.0,
    ProductionState.STORY_WRITING: 20.0,
    ProductionState.STORY_QUALITY_REVIEW: 26.0,
    ProductionState.SCREENPLAY_GENERATION: 32.0,
    ProductionState.STORYBOARD_GENERATION: 38.0,
    ProductionState.CHARACTER_PREPARATION: 44.0,
    ProductionState.ENVIRONMENT_PREPARATION: 50.0,
    ProductionState.VOICE_GENERATION: 60.0,
    ProductionState.LIP_SYNC_GENERATION: 66.0,
    ProductionState.ANIMATION_PRODUCTION: 74.0,
    ProductionState.REMOTE_RENDERING: 84.0,
    ProductionState.POST_PRODUCTION: 90.0,
    ProductionState.QUALITY_INSPECTION: 93.0,
    ProductionState.AUTONOMOUS_REPAIR: 88.0,
    ProductionState.FINAL_MASTERING: 96.0,
    ProductionState.READY_FOR_DELIVERY: 99.0,
    ProductionState.DELIVERED: 100.0,
}


@dataclass
class ProductionJobRecord:
    job_id: str
    topic: str
    language: str = "urdu"
    genre: str | None = None
    target_duration_sec: int = 570
    target_fps: int = 60
    resolution: str = "1920x1080"
    state: ProductionState = ProductionState.QUEUED
    previous_state: ProductionState | None = None
    progress_pct: float = 2.0
    retry_count: int = 0
    max_retries: int = 3
    final_qa_passed: bool = False
    checkpoints: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ProductionStateMachine:
    """Durable, idempotent 24-state production state machine (Section 27)."""

    def transition(
        self,
        job: ProductionJobRecord,
        target: ProductionState,
        reason: str = "",
        checkpoint_data: dict[str, Any] | None = None,
    ) -> ProductionJobRecord:
        # Idempotent transition if already in target state
        if job.state == target:
            if checkpoint_data:
                job.checkpoints[target.value] = checkpoint_data
            return job

        allowed = VALID_TRANSITIONS.get(job.state, set())
        if target not in allowed:
            raise ValueError(
                f"Invalid state transition for job {job.job_id}: {job.state.value} -> {target.value}"
            )

        if target == ProductionState.DELIVERED and not job.final_qa_passed:
            raise PermissionError(
                "Cannot mark job DELIVERED before final quality validation has passed."
            )

        if target == ProductionState.AUTONOMOUS_REPAIR:
            if job.retry_count >= job.max_retries:
                raise RuntimeError(
                    f"Bounded retry limit ({job.max_retries}) reached; pause instead of looping."
                )
            job.retry_count += 1

        prev = job.state
        job.previous_state = prev
        job.state = target
        if target in PROGRESS_BY_STATE:
            job.progress_pct = PROGRESS_BY_STATE[target]
        job.updated_at = datetime.now(timezone.utc).isoformat()
        if checkpoint_data:
            job.checkpoints[target.value] = checkpoint_data
        job.history.append(
            {
                "from": prev.value,
                "to": target.value,
                "reason": reason,
                "timestamp": job.updated_at,
            }
        )
        return job
