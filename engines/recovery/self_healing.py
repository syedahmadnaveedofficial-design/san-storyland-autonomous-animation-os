from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from schemas.production import ProductionState, QualityReport


@dataclass
class RepairPlan:
    should_retry: bool
    next_state: ProductionState
    target_component: str
    reason: str


class AutonomousSelfHealingEngine:
    """
    Bounded defect localization & targeted repair planner (Section 22).
    Never enters infinite loops and never lowers quality thresholds.
    """

    def plan_repair(
        self,
        report: QualityReport,
        current_retry: int,
        max_retries: int = 3,
    ) -> RepairPlan:
        if report.overall_pass:
            return RepairPlan(
                should_retry=False,
                next_state=ProductionState.FINAL_MASTERING,
                target_component="none",
                reason="All quality dimensions passed.",
            )

        if current_retry >= max_retries:
            return RepairPlan(
                should_retry=False,
                next_state=ProductionState.PAUSED_QUALITY_FAILURE,
                target_component="quality_gate",
                reason=f"Bounded retry limit ({max_retries}) exhausted without resolving critical defects.",
            )

        critical = [d for d in report.defects if d.severity == "critical"]
        primary = critical[0] if critical else (report.defects[0] if report.defects else None)
        if primary is None:
            return RepairPlan(
                should_retry=False,
                next_state=ProductionState.PAUSED_QUALITY_FAILURE,
                target_component="unknown",
                reason="Quality gate failed without actionable defect target.",
            )

        if primary.dimension == "security":
            return RepairPlan(
                should_retry=False,
                next_state=ProductionState.PAUSED_AUTHORIZATION_REQUIRED,
                target_component=primary.target_component,
                reason=primary.description,
            )

        state_map = {
            "writers_room": ProductionState.STORY_WRITING,
            "voice_studio": ProductionState.VOICE_GENERATION,
            "audio_mastering": ProductionState.POST_PRODUCTION,
            "renderer": ProductionState.REMOTE_RENDERING,
        }
        target_state = state_map.get(primary.target_component, ProductionState.REMOTE_RENDERING)
        return RepairPlan(
            should_retry=True,
            next_state=target_state,
            target_component=primary.target_component,
            reason=f"Repairing {primary.target_component}: {primary.remediation_hint}",
        )
