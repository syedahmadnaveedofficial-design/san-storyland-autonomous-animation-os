from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from security.financial_firewall.firewall import ZeroCostFinancialFirewall


@dataclass(frozen=True)
class ComputeRouteDecision:
    stage: str
    selected_provider: str | None
    eligible: bool
    remaining_quota: float
    unit: str
    reason: str
    evaluated_candidates: list[dict[str, Any]]


class RemoteComputeRouter:
    """
    Quota-aware automatic remote provider selector (Strictly PKR 0, Zero Local Compute).
    Evaluates verified free-tier providers from `ZeroCostFinancialFirewall` and routes each
    pipeline stage to the highest-priority provider with sufficient remaining headroom.
    Never falls back to paid tiers or local laptop compute.
    """

    STAGE_CANDIDATES: dict[str, tuple[str, ...]] = {
        "story_llm": ("groq_llm", "openrouter_free", "gemini_free"),
        "asset_generation": ("cloudflare_workers_ai",),
        "vision_qa": ("groq_llm", "cloudflare_workers_ai", "openrouter_free", "gemini_free"),
        "scene_rendering": ("modal_free_burst",),
        "private_storage": ("backblaze_b2", "huggingface_private_dataset"),
        "control_plane": ("cloudflare_workers",),
    }

    def __init__(self, firewall: ZeroCostFinancialFirewall) -> None:
        self.firewall = firewall

    def select_provider(
        self,
        stage: str,
        required_units: float,
        *,
        contains_private_data: bool = False,
    ) -> ComputeRouteDecision:
        candidates = self.STAGE_CANDIDATES.get(stage, ())
        summary = self.firewall.get_summary()
        providers = summary.get("providers", {})
        evaluated: list[dict[str, Any]] = []

        if summary.get("kill_switch_active"):
            return ComputeRouteDecision(
                stage=stage,
                selected_provider=None,
                eligible=False,
                remaining_quota=0.0,
                unit="none",
                reason="Emergency kill switch active — all remote providers blocked.",
                evaluated_candidates=[],
            )

        for pname in candidates:
            info = providers.get(pname)
            if not info:
                evaluated.append({"provider": pname, "eligible": False, "reason": "unregistered"})
                continue
            rem = float(info.get("remaining", 0.0))
            no_card = bool(info.get("no_card_verified", False))
            privacy_ok = (not contains_private_data) or bool(info.get("privacy_safe", False))
            has_headroom = rem + 1e-9 >= float(required_units)

            if not no_card:
                evaluated.append({"provider": pname, "eligible": False, "remaining": rem, "reason": "no_card_unverified"})
                continue
            if not privacy_ok:
                evaluated.append({"provider": pname, "eligible": False, "remaining": rem, "reason": "privacy_restricted"})
                continue
            if not has_headroom:
                evaluated.append({"provider": pname, "eligible": False, "remaining": rem, "reason": f"insufficient_quota({rem:.4f}<{required_units:.4f})"})
                continue

            evaluated.append({"provider": pname, "eligible": True, "remaining": rem, "reason": "selected"})
            return ComputeRouteDecision(
                stage=stage,
                selected_provider=pname,
                eligible=True,
                remaining_quota=rem,
                unit=str(info.get("unit", "units")),
                reason=f"Selected '{pname}' with {rem:.4f} {info.get('unit', 'units')} remaining (PKR 0 verified).",
                evaluated_candidates=evaluated,
            )

        return ComputeRouteDecision(
            stage=stage,
            selected_provider=None,
            eligible=False,
            remaining_quota=0.0,
            unit="none",
            reason=f"No eligible zero-cost remote provider has >= {required_units:.4f} units for stage '{stage}'.",
            evaluated_candidates=evaluated,
        )

    def snapshot_routing_table(self) -> dict[str, dict[str, Any]]:
        """Returns a live zero-spend routing matrix across all pipeline stages."""
        probes = {
            "story_llm": 1.0,
            "asset_generation": 150.0,
            "vision_qa": 1.0,
            "scene_rendering": 0.185,
            "private_storage": 0.05,
            "control_plane": 1.0,
        }
        out: dict[str, dict[str, Any]] = {}
        for stage, units in probes.items():
            dec = self.select_provider(stage, units)
            out[stage] = {
                "selected_provider": dec.selected_provider,
                "eligible": dec.eligible,
                "remaining_quota": dec.remaining_quota,
                "unit": dec.unit,
                "reason": dec.reason,
            }
        return out
