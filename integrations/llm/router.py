from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from schemas.production import FinancialAuthorizationRequest
from security.financial_firewall.firewall import ZeroCostFinancialFirewall
from security.secret_management.redactor import get_secret, redact_secrets


class PrivacyAwareLLMRouter:
    """
    Zero-cost multi-provider LLM router (GroqCloud -> OpenRouter :free -> privacy-gated Gemini Flash).
    Every call is authorized by ZeroCostFinancialFirewall before network execution.
    """

    def __init__(self, firewall: ZeroCostFinancialFirewall) -> None:
        self.firewall = firewall
        self.groq_key = get_secret("GROQ_API_KEY")
        self.openrouter_key = get_secret("OPENROUTER_API_KEY")
        self.gemini_key = get_secret("GEMINI_API_KEY")

    def available_providers(self, contains_private_data: bool = False) -> list[str]:
        order: list[str] = []
        if self.groq_key:
            order.append("groq")
        if self.openrouter_key:
            order.append("openrouter_free")
        # Never route private production data to unpaid Gemini tier (training policy)
        if self.gemini_key and not contains_private_data:
            order.append("gemini_free")
        return order

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        job_id: str | None = None,
        contains_private_data: bool = False,
        temperature: float = 0.75,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        raw = await self.complete_text(
            system_prompt=system_prompt + "\nReturn ONLY valid JSON matching the requested schema.",
            user_prompt=user_prompt,
            job_id=job_id,
            contains_private_data=contains_private_data,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        return self._extract_json(raw)

    async def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        job_id: str | None = None,
        contains_private_data: bool = False,
        temperature: float = 0.75,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        providers = self.available_providers(contains_private_data=contains_private_data)
        if not providers:
            raise RuntimeError("No eligible free LLM providers are configured for this request.")

        errors: list[str] = []
        for provider in providers:
            decision = self.firewall.authorize(
                FinancialAuthorizationRequest(
                    job_id=job_id,
                    provider=provider,
                    operation="llm_inference",
                    units=1.0,
                    unit_type="requests_per_day",
                    estimated_cost_pkr=0.0,
                    contains_private_data=contains_private_data,
                )
            )
            if not decision.allowed:
                errors.append(f"{provider}: {decision.reason}")
                continue

            try:
                if provider == "groq":
                    text = await self._call_groq(system_prompt, user_prompt, temperature, max_tokens, json_mode)
                elif provider == "openrouter_free":
                    text = await self._call_openrouter(system_prompt, user_prompt, temperature, max_tokens)
                elif provider == "gemini_free":
                    text = await self._call_gemini(system_prompt, user_prompt, temperature, max_tokens)
                else:
                    raise RuntimeError(f"Unsupported provider: {provider}")
                self.firewall.reconcile(provider, reserved_units=1.0, actual_units=1.0, job_id=job_id)
                return text
            except Exception as exc:
                self.firewall.reconcile(provider, reserved_units=1.0, actual_units=1.0, job_id=job_id)
                errors.append(f"{provider}: {redact_secrets(str(exc))}")

        raise RuntimeError("All eligible free LLM providers failed: " + " | ".join(errors))

    async def _call_groq(
        self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int, json_mode: bool
    ) -> str:
        model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.groq_key}", "Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    async def _call_openrouter(
        self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int
    ) -> str:
        model = os.environ.get("OPENROUTER_FREE_MODEL", "openrouter/free")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.openrouter_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/syedahmadnaveedofficial-design/san-storyland-autonomous-animation-os",
                    "X-Title": "SAN Storyland V9.1",
                },
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    async def _call_gemini(
        self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int
    ) -> str:
        model = os.environ.get("GEMINI_FREE_MODEL", "gemini-2.5-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.gemini_key}"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]

    @staticmethod
    def _extract_json(raw: str) -> dict[str, Any]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if not match:
                raise ValueError("LLM response did not contain valid JSON.")
            return json.loads(match.group(0))
