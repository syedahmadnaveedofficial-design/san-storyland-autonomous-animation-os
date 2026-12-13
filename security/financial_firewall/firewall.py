from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from schemas.production import (
    FinancialAuthorizationDecision,
    FinancialAuthorizationRequest,
)


@dataclass
class ProviderQuotaPolicy:
    provider: str
    unit: str
    free_limit: float
    used: float = 0.0
    reserved: float = 0.0
    commercial_allowed: bool = True
    no_card_verified: bool = True
    privacy_safe: bool = True
    overage_risk: bool = False

    @property
    def remaining(self) -> float:
        return max(0.0, self.free_limit - (self.used + self.reserved))


class ZeroCostFinancialFirewall:
    """
    Centralized fail-closed PKR 0 Financial Firewall (Section 23).
    Every external API, compute, rendering, storage, and delivery call MUST pass
    authorize() before execution and reconcile() after completion.
    """

    def __init__(self) -> None:
        self.max_authorized_spend_pkr: float = float(
            os.environ.get("MAX_AUTHORIZED_SPEND_PKR", "0")
        )
        self.allow_local_compute: bool = (
            os.environ.get("ALLOW_LOCAL_COMPUTE", "false").lower() == "true"
        )
        self.kill_switch_active: bool = (
            os.environ.get("EMERGENCY_KILL_SWITCH", "false").lower() == "true"
        )
        self.policies: dict[str, ProviderQuotaPolicy] = self._default_verified_policies()
        self.audit_log: list[dict[str, Any]] = []

    @staticmethod
    def _default_verified_policies() -> dict[str, ProviderQuotaPolicy]:
        # Strictly verified zero-card free quotas for syedahmadnaveed.official@gmail.com
        return {
            "groq": ProviderQuotaPolicy(
                provider="groq",
                unit="requests_per_day",
                free_limit=950.0,  # safety margin below 1,000 RPD
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "openrouter_free": ProviderQuotaPolicy(
                provider="openrouter_free",
                unit="requests_per_day",
                free_limit=45.0,  # safety margin below 50 RPD free cap
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "gemini_free": ProviderQuotaPolicy(
                provider="gemini_free",
                unit="requests_per_day",
                free_limit=200.0,
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=False,  # Unpaid tier trains on prompts; never send private data!
            ),
            "backblaze_b2": ProviderQuotaPolicy(
                provider="backblaze_b2",
                unit="gb_storage",
                free_limit=9.5,  # safety margin below 10 GB free cap
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "huggingface_dataset": ProviderQuotaPolicy(
                provider="huggingface_dataset",
                unit="gb_storage",
                free_limit=95.0,  # safety margin below 100 GB private dataset free cap
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "huggingface_space_cpu": ProviderQuotaPolicy(
                provider="huggingface_space_cpu",
                unit="render_minutes",
                free_limit=1440.0,  # free CPU basic (2 vCPU / 16 GB RAM), no card
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "cloudflare_workers": ProviderQuotaPolicy(
                provider="cloudflare_workers",
                unit="requests_per_day",
                free_limit=95000.0,  # safety margin below 100k RPD free cap
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "cloudflare_workers_ai": ProviderQuotaPolicy(
                provider="cloudflare_workers_ai",
                unit="neurons_per_day",
                free_limit=9000.0,  # safety margin below 10,000 free Neurons/day (hard-capped on Free plan)
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
            "modal_free_burst": ProviderQuotaPolicy(
                provider="modal_free_burst",
                unit="usd_credit",
                # Owner verified: ONLY $1.00 immediately usable without payment method.
                # Hard-capped at $0.80 to prevent exhaustion or billing triggers.
                free_limit=float(os.environ.get("MODAL_MAX_SPEND_USD", "0.80")),
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
        }

    def activate_kill_switch(self, reason: str = "owner_triggered") -> None:
        self.kill_switch_active = True
        self._record(None, "system", "kill_switch", 0.0, "DENY", f"Kill switch active: {reason}")

    def deactivate_kill_switch(self) -> None:
        self.kill_switch_active = False
        self._record(None, "system", "kill_switch", 0.0, "ALLOW", "Kill switch deactivated")

    def authorize(
        self, req: FinancialAuthorizationRequest
    ) -> FinancialAuthorizationDecision:
        if self.kill_switch_active:
            return self._deny(req, "Emergency kill switch is active.")

        if req.is_local_compute and not self.allow_local_compute:
            return self._deny(req, "Local computing fallback is strictly prohibited (Section 3.9).")

        if req.estimated_cost_pkr > 0 or req.estimated_cost_pkr > self.max_authorized_spend_pkr:
            return self._deny(
                req,
                f"Paid operation denied: estimated_cost_pkr={req.estimated_cost_pkr} > PKR 0.",
            )

        if req.requires_payment_method:
            return self._deny(req, "Operation requires a payment method or billing upgrade.")

        if req.has_uncontrolled_overage:
            return self._deny(req, "Provider has uncontrolled overage risk.")

        policy = self.policies.get(req.provider)
        if policy is None:
            return self._deny(
                req, f"Fail-closed: unknown or unverified provider '{req.provider}'."
            )

        if not policy.commercial_allowed:
            return self._deny(req, f"Provider '{req.provider}' is not commercially eligible.")

        if not policy.no_card_verified:
            return self._deny(req, f"Provider '{req.provider}' lacks verified no-card protection.")

        if policy.overage_risk:
            return self._deny(req, f"Provider '{req.provider}' flagged for overage risk.")

        if req.contains_private_data and not policy.privacy_safe:
            return self._deny(
                req,
                f"Privacy block: provider '{req.provider}' is not cleared for private production data.",
            )

        if req.units > policy.remaining:
            return self._deny(
                req,
                f"Free quota exhausted for '{req.provider}': requested={req.units}, remaining={policy.remaining:.3f} {policy.unit}.",
            )

        before = policy.remaining
        policy.reserved += req.units
        after = policy.remaining
        self._record(
            req.job_id,
            req.provider,
            req.operation,
            0.0,
            "ALLOW",
            f"Reserved {req.units} {policy.unit}",
            before,
            after,
        )
        return FinancialAuthorizationDecision(
            allowed=True,
            reason="Authorized within verified PKR 0 free quota.",
            provider=req.provider,
            operation=req.operation,
            estimated_cost_pkr=0.0,
            remaining_free_quota=after,
        )

    def reconcile(
        self,
        provider: str,
        reserved_units: float,
        actual_units: float,
        job_id: str | None = None,
        operation: str = "reconcile",
    ) -> None:
        policy = self.policies.get(provider)
        if not policy:
            return
        before = policy.remaining
        policy.reserved = max(0.0, policy.reserved - reserved_units)
        policy.used += max(0.0, actual_units)
        after = policy.remaining
        self._record(
            job_id,
            provider,
            operation,
            0.0,
            "RECONCILE",
            f"Released {reserved_units}, committed {actual_units} {policy.unit}",
            before,
            after,
        )

    def get_summary(self) -> dict[str, Any]:
        return {
            "total_spent_pkr": 0.0,
            "max_authorized_spend_pkr": self.max_authorized_spend_pkr,
            "kill_switch_active": self.kill_switch_active,
            "allow_local_compute": self.allow_local_compute,
            "providers": {
                name: {
                    "unit": p.unit,
                    "free_limit": p.free_limit,
                    "used": round(p.used, 4),
                    "reserved": round(p.reserved, 4),
                    "remaining": round(p.remaining, 4),
                    "privacy_safe": p.privacy_safe,
                    "no_card_verified": p.no_card_verified,
                }
                for name, p in self.policies.items()
            },
        }

    def _deny(
        self, req: FinancialAuthorizationRequest, reason: str
    ) -> FinancialAuthorizationDecision:
        self._record(
            req.job_id, req.provider, req.operation, req.estimated_cost_pkr, "DENY", reason
        )
        return FinancialAuthorizationDecision(
            allowed=False,
            reason=reason,
            provider=req.provider,
            operation=req.operation,
            estimated_cost_pkr=req.estimated_cost_pkr,
            remaining_free_quota=self.policies[req.provider].remaining
            if req.provider in self.policies
            else 0.0,
        )

    def _record(
        self,
        job_id: str | None,
        provider: str,
        operation: str,
        cost_pkr: float,
        decision: str,
        reason: str,
        quota_before: float | None = None,
        quota_after: float | None = None,
    ) -> None:
        self.audit_log.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "job_id": job_id,
                "provider": provider,
                "operation": operation,
                "estimated_cost_pkr": cost_pkr,
                "decision": decision,
                "reason": reason,
                "quota_before": quota_before,
                "quota_after": quota_after,
            }
        )
