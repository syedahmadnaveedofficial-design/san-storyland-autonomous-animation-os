from __future__ import annotations

import os
import re
from typing import Iterable

SECRET_ENV_NAMES = (
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "HF_TOKEN",
    "B2_KEY_ID",
    "B2_APPLICATION_KEY",
    "CLOUDFLARE_API_TOKEN",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "WORKER_AUTH_SECRET",
    "OWNER_SESSION_SECRET",
    "OWNER_ACCESS_CODE_HASH",
)

SECRET_PATTERNS = (
    re.compile(r"(gsk_[A-Za-z0-9]{16,})"),
    re.compile(r"(sk-or-v1-[A-Za-z0-9]{16,})"),
    re.compile(r"(hf_[A-Za-z0-9]{16,})"),
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(ak-[A-Za-z0-9]{16,})"),
    re.compile(r"(as-[A-Za-z0-9]{16,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9\._\-]{16,})"),
)


def get_secret(name: str, required: bool = False) -> str | None:
    value = os.environ.get(name, "").strip()
    if required and not value:
        raise RuntimeError(f"Required secret '{name}' is not configured in the environment.")
    return value or None


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    if not text:
        return text
    redacted = text
    for env_name in SECRET_ENV_NAMES:
        val = os.environ.get(env_name, "").strip()
        if val and len(val) >= 6:
            redacted = redacted.replace(val, f"[REDACTED:{env_name}]")
    for s in extra_secrets:
        if s and len(s) >= 6:
            redacted = redacted.replace(s, "[REDACTED]")
    for pat in SECRET_PATTERNS:
        redacted = pat.sub("[REDACTED_TOKEN]", redacted)
    return redacted
