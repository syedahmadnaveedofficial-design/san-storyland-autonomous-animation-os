from __future__ import annotations

import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from schemas.production import (
    FinancialAuthorizationDecision,
    FinancialAuthorizationRequest,
)


class EpisodeReservation(dict):
    """
    Atomic episode compute reservation receipt supporting both dictionary indexing
    (`res["allowed"]`, `res["reserved_units"]`) and attribute access (`res.allowed`).
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"'EpisodeReservation' has no attribute '{name}'") from exc


@dataclass
class ProviderQuotaPolicy:
    provider: str
    unit: str
    free_limit: float
    used: float = 0.0
    reserved: float = 0.0
    aggregate_compute_units: float = 0.0
    wall_clock_seconds: float = 0.0
    commercial_allowed: bool = True
    no_card_verified: bool = True
    privacy_safe: bool = True
    overage_risk: bool = False

    @property
    def remaining(self) -> float:
        return max(0.0, round(self.free_limit - (self.used + self.reserved), 9))


class ZeroCostFinancialFirewall:
    """
    Centralized fail-closed PKR 0 Financial Firewall (Section 23 & Part 24).
    - Thread-safe atomic reservations via `threading.RLock()` so concurrent parallel
      scene workers can NEVER exceed `free_limit` (especially `modal_free_burst <= $0.80`).
    - Separately tracks `aggregate_compute_units` across parallel containers vs
      `wall_clock_elapsed_sec` elapsed wall-clock time.
    - Exposes `estimate_and_reserve_episode(num_scenes)` and `release_unused_reservation(...)`.
    """

    MODAL_HARD_CAP_USD = 0.80
    MODAL_PER_SCENE_ESTIMATE_USD = 0.015
    MODAL_ORCHESTRATOR_OVERHEAD_USD = 0.005
    HF_CPU_PER_SCENE_ESTIMATE_MIN = 1.25
    HF_CPU_OVERHEAD_MIN = 0.50

    COMPUTE_PROVIDERS = frozenset(
        {"modal_free_burst", "huggingface_space_cpu", "cloudflare_workers_ai"}
    )

    def __init__(self) -> None:
        self._lock = threading.RLock()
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
        self.aggregate_compute_units: float = 0.0
        self.wall_clock_elapsed_sec: float = 0.0
        self.provider_compute_units: dict[str, float] = {
            name: 0.0 for name in self.policies
        }
        self._reservations: dict[str, dict[str, Any]] = {}
        self.audit_log: list[dict[str, Any]] = []

    @classmethod
    def _default_verified_policies(cls) -> dict[str, ProviderQuotaPolicy]:
        # Strictly verified zero-card free quotas for syedahmadnaveed.official@gmail.com
        configured_modal_cap = float(os.environ.get("MODAL_MAX_SPEND_USD", "0.80"))
        safe_modal_cap = max(0.0, min(cls.MODAL_HARD_CAP_USD, configured_modal_cap))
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
                # Strictly hard-capped <= $0.80 to prevent exhaustion or billing triggers.
                free_limit=safe_modal_cap,
                commercial_allowed=True,
                no_card_verified=True,
                privacy_safe=True,
            ),
        }

    def activate_kill_switch(self, reason: str = "owner_triggered") -> None:
        with self._lock:
            self.kill_switch_active = True
            self._record(None, "system", "kill_switch", 0.0, "DENY", f"Kill switch active: {reason}")

    def deactivate_kill_switch(self) -> None:
        with self._lock:
            self.kill_switch_active = False
            self._record(None, "system", "kill_switch", 0.0, "ALLOW", "Kill switch deactivated")

    def authorize(
        self, req: FinancialAuthorizationRequest
    ) -> FinancialAuthorizationDecision:
        with self._lock:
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

            effective_cap = (
                min(self.MODAL_HARD_CAP_USD, policy.free_limit)
                if req.provider == "modal_free_burst"
                else policy.free_limit
            )
            projected_total = round(policy.used + policy.reserved + req.units, 9)
            if projected_total > round(effective_cap, 9):
                return self._deny(
                    req,
                    f"Free quota exhausted for '{req.provider}': requested={req.units}, remaining={policy.remaining:.3f} {policy.unit}.",
                )

            before = policy.remaining
            policy.reserved = round(policy.reserved + req.units, 9)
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

    def _accumulate_compute_metrics(
        self,
        policy: ProviderQuotaPolicy,
        compute_units: float,
        wall_clock_sec: float | None = None,
        force_global_compute: bool = False,
    ) -> None:
        clean_units = max(0.0, float(compute_units))
        clean_wall = max(0.0, float(wall_clock_sec or 0.0))
        policy.aggregate_compute_units = round(policy.aggregate_compute_units + clean_units, 9)
        policy.wall_clock_seconds = round(policy.wall_clock_seconds + clean_wall, 6)
        self.provider_compute_units[policy.provider] = round(
            self.provider_compute_units.get(policy.provider, 0.0) + clean_units, 9
        )
        if force_global_compute or policy.provider in self.COMPUTE_PROVIDERS:
            self.aggregate_compute_units = round(self.aggregate_compute_units + clean_units, 9)
        if clean_wall > 0.0:
            self.wall_clock_elapsed_sec = round(self.wall_clock_elapsed_sec + clean_wall, 6)

    def reconcile(
        self,
        provider: str,
        reserved_units: float,
        actual_units: float,
        job_id: str | None = None,
        operation: str = "reconcile",
        wall_clock_sec: float | None = None,
        aggregate_compute_units: float | None = None,
    ) -> None:
        with self._lock:
            policy = self.policies.get(provider)
            if not policy:
                return
            before = policy.remaining
            clean_reserved = max(0.0, float(reserved_units))
            clean_actual = max(0.0, float(actual_units))
            committed_units = (
                max(clean_actual, max(0.0, float(aggregate_compute_units)))
                if aggregate_compute_units is not None
                else clean_actual
            )
            policy.reserved = round(max(0.0, policy.reserved - clean_reserved), 9)
            policy.used = round(policy.used + committed_units, 9)

            compute_delta = (
                max(0.0, float(aggregate_compute_units))
                if aggregate_compute_units is not None
                else clean_actual
            )
            self._accumulate_compute_metrics(
                policy,
                compute_delta,
                wall_clock_sec=wall_clock_sec,
                force_global_compute=(aggregate_compute_units is not None),
            )

            after = policy.remaining
            self._record(
                job_id,
                provider,
                operation,
                0.0,
                "RECONCILE",
                f"Released {clean_reserved}, committed {committed_units} {policy.unit}",
                before,
                after,
            )

    def estimate_and_reserve_episode(
        self,
        num_scenes: int,
        provider: str = "modal_free_burst",
        job_id: str | None = None,
        per_scene_units: float | None = None,
        overhead_units: float | None = None,
    ) -> EpisodeReservation:
        """
        Atomically estimates aggregate parallel compute units for an episode of `num_scenes`
        and reserves the budget upfront before spawning remote scene workers.
        """
        if int(num_scenes) < 1:
            raise ValueError("num_scenes must be >= 1")

        scenes_count = int(num_scenes)
        with self._lock:
            policy = self.policies.get(provider)
            unit_type = policy.unit if policy is not None else "compute_units"

            if per_scene_units is not None:
                eff_per_scene = max(0.0, float(per_scene_units))
            elif provider == "modal_free_burst":
                eff_per_scene = self.MODAL_PER_SCENE_ESTIMATE_USD
            elif provider == "huggingface_space_cpu":
                eff_per_scene = self.HF_CPU_PER_SCENE_ESTIMATE_MIN
            else:
                eff_per_scene = 1.0

            if overhead_units is not None:
                eff_overhead = max(0.0, float(overhead_units))
            elif provider == "modal_free_burst":
                eff_overhead = self.MODAL_ORCHESTRATOR_OVERHEAD_USD
            elif provider == "huggingface_space_cpu":
                eff_overhead = self.HF_CPU_OVERHEAD_MIN
            else:
                eff_overhead = 0.0

            estimated_units = round(eff_overhead + scenes_count * eff_per_scene, 6)
            decision = self.authorize(
                FinancialAuthorizationRequest(
                    job_id=job_id,
                    provider=provider,
                    operation=f"episode_parallel_reservation_{scenes_count}_scenes",
                    units=estimated_units,
                    unit_type=unit_type,
                    estimated_cost_pkr=0.0,
                    is_local_compute=False,
                )
            )
            reservation_id = f"resv_{uuid.uuid4().hex[:12]}"
            reserved_amt = estimated_units if decision.allowed else 0.0

            if decision.allowed:
                self._reservations[reservation_id] = {
                    "reservation_id": reservation_id,
                    "provider": provider,
                    "unit": unit_type,
                    "num_scenes": scenes_count,
                    "reserved_units": reserved_amt,
                    "remaining_reserved": reserved_amt,
                    "job_id": job_id,
                    "released": False,
                }

            return EpisodeReservation(
                reservation_id=reservation_id,
                allowed=decision.allowed,
                provider=provider,
                unit=unit_type,
                num_scenes=scenes_count,
                estimated_units=estimated_units,
                reserved_units=reserved_amt,
                remaining_free_quota=decision.remaining_free_quota,
                estimated_cost_pkr=0.0,
                reason=decision.reason,
                job_id=job_id,
            )

    def release_unused_reservation(
        self,
        reservation_or_provider: EpisodeReservation | dict[str, Any] | str,
        unused_units: float | None = None,
        actual_units: float | None = None,
        wall_clock_sec: float | None = None,
        job_id: str | None = None,
    ) -> float:
        """
        Atomically releases unused reserved quota (either by reservation receipt/ID
        or by provider + unit count), optionally committing `actual_units` and
        separately recording `wall_clock_sec` vs `aggregate_compute_units`.
        Returns the exact float units released back to free quota.
        """
        with self._lock:
            res_id: str | None = None
            if isinstance(reservation_or_provider, dict):
                raw_id = reservation_or_provider.get("reservation_id")
                if isinstance(raw_id, str):
                    res_id = raw_id
            elif isinstance(reservation_or_provider, str) and reservation_or_provider in self._reservations:
                res_id = reservation_or_provider

            if res_id is not None:
                rec = self._reservations.get(res_id)
                if rec is None:
                    return 0.0
                rem_res = float(rec.get("remaining_reserved", 0.0))
                if rem_res <= 0.0:
                    return 0.0

                prov = str(rec["provider"])
                eff_job_id = job_id or rec.get("job_id")
                policy = self.policies.get(prov)
                if policy is None:
                    return 0.0

                before = policy.remaining
                if actual_units is not None:
                    committed = round(max(0.0, float(actual_units)), 9)
                    released = round(max(0.0, rem_res - committed), 9)
                    policy.reserved = round(max(0.0, policy.reserved - rem_res), 9)
                    policy.used = round(policy.used + committed, 9)
                    self._accumulate_compute_metrics(
                        policy,
                        committed,
                        wall_clock_sec=wall_clock_sec,
                        force_global_compute=True,
                    )
                    rec["remaining_reserved"] = 0.0
                    rec["released"] = True
                    after = policy.remaining
                    self._record(
                        eff_job_id,
                        prov,
                        "release_unused_reservation",
                        0.0,
                        "RELEASE",
                        f"Reservation {res_id}: released {released}, committed {committed} {policy.unit}",
                        before,
                        after,
                    )
                    return released

                to_release = (
                    rem_res
                    if unused_units is None
                    else round(min(rem_res, max(0.0, float(unused_units))), 9)
                )
                policy.reserved = round(max(0.0, policy.reserved - to_release), 9)
                rec["remaining_reserved"] = round(max(0.0, rem_res - to_release), 9)
                if rec["remaining_reserved"] <= 0.0:
                    rec["released"] = True
                if wall_clock_sec is not None and wall_clock_sec > 0:
                    self._accumulate_compute_metrics(policy, 0.0, wall_clock_sec=wall_clock_sec)
                after = policy.remaining
                self._record(
                    eff_job_id,
                    prov,
                    "release_unused_reservation",
                    0.0,
                    "RELEASE",
                    f"Reservation {res_id}: released {to_release} unused {policy.unit}",
                    before,
                    after,
                )
                return to_release

            # Fallback: provider-based release
            if isinstance(reservation_or_provider, dict):
                if not reservation_or_provider.get("allowed"):
                    return 0.0
                prov_name = str(reservation_or_provider.get("provider", ""))
                fallback_units = float(reservation_or_provider.get("reserved_units", 0.0))
                eff_job = job_id or reservation_or_provider.get("job_id")
            else:
                prov_name = str(reservation_or_provider)
                fallback_units = None
                eff_job = job_id

            policy = self.policies.get(prov_name)
            if policy is None or policy.reserved <= 0.0:
                return 0.0

            before = policy.remaining
            if actual_units is not None:
                base_reserved = (
                    min(policy.reserved, max(0.0, float(unused_units)))
                    if unused_units is not None
                    else (
                        min(policy.reserved, max(0.0, fallback_units))
                        if fallback_units is not None
                        else policy.reserved
                    )
                )
                committed = round(max(0.0, float(actual_units)), 9)
                released = round(max(0.0, base_reserved - committed), 9)
                policy.reserved = round(max(0.0, policy.reserved - base_reserved), 9)
                policy.used = round(policy.used + committed, 9)
                self._accumulate_compute_metrics(
                    policy,
                    committed,
                    wall_clock_sec=wall_clock_sec,
                    force_global_compute=True,
                )
                after = policy.remaining
                self._record(
                    eff_job,
                    prov_name,
                    "release_unused_reservation",
                    0.0,
                    "RELEASE",
                    f"Released {released}, committed {committed} {policy.unit}",
                    before,
                    after,
                )
                return released

            requested_release = (
                max(0.0, float(unused_units))
                if unused_units is not None
                else (max(0.0, fallback_units) if fallback_units is not None else policy.reserved)
            )
            released = round(min(policy.reserved, requested_release), 9)
            policy.reserved = round(max(0.0, policy.reserved - released), 9)
            after = policy.remaining
            self._record(
                eff_job,
                prov_name,
                "release_unused_reservation",
                0.0,
                "RELEASE",
                f"Released {released} unused {policy.unit}",
                before,
                after,
            )
            return released

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_spent_pkr": 0.0,
                "max_authorized_spend_pkr": self.max_authorized_spend_pkr,
                "kill_switch_active": self.kill_switch_active,
                "allow_local_compute": self.allow_local_compute,
                "aggregate_compute_units": round(self.aggregate_compute_units, 6),
                "wall_clock_elapsed_sec": round(self.wall_clock_elapsed_sec, 3),
                "aggregate_compute_by_provider": {
                    k: round(v, 6) for k, v in self.provider_compute_units.items()
                },
                "providers": {
                    name: {
                        "unit": p.unit,
                        "free_limit": p.free_limit,
                        "used": round(p.used, 4),
                        "reserved": round(p.reserved, 4),
                        "remaining": round(p.remaining, 4),
                        "aggregate_compute_units": round(p.aggregate_compute_units, 6),
                        "wall_clock_seconds": round(p.wall_clock_seconds, 3),
                        "privacy_safe": p.privacy_safe,
                        "no_card_verified": p.no_card_verified,
                    }
                    for name, p in self.policies.items()
                },
            }

    def _deny(
        self, req: FinancialAuthorizationRequest, reason: str
    ) -> FinancialAuthorizationDecision:
        with self._lock:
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
        with self._lock:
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
