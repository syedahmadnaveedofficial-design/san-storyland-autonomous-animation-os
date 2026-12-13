from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from collections import deque


class ReplayProtectedHMACAuth:
    """
    Short-lived HMAC-SHA256 request signing + nonce replay protection +
    sliding-window rate limiting for the public-source remote worker.
    """

    def __init__(
        self,
        secret: str,
        max_skew_sec: int = 120,
        rate_limit_per_min: int = 30,
    ) -> None:
        if not secret or len(secret) < 16:
            raise ValueError("WORKER_AUTH_SECRET must be at least 16 characters.")
        self._secret = secret.encode("utf-8")
        self.max_skew_sec = max_skew_sec
        self.rate_limit_per_min = rate_limit_per_min
        self._seen_nonces: dict[str, float] = {}
        self._request_times: deque[float] = deque()

    def sign_request(
        self, method: str, path: str, body: bytes, timestamp: int | None = None, nonce: str | None = None
    ) -> dict[str, str]:
        ts = str(timestamp if timestamp is not None else int(time.time()))
        nc = nonce or secrets.token_hex(16)
        body_hash = hashlib.sha256(body).hexdigest()
        canonical = f"{method.upper()}\n{path}\n{ts}\n{nc}\n{body_hash}".encode("utf-8")
        sig = hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()
        return {
            "X-Storyland-Timestamp": ts,
            "X-Storyland-Nonce": nc,
            "X-Storyland-Signature": sig,
        }

    def verify_request(
        self,
        method: str,
        path: str,
        body: bytes,
        timestamp_header: str | None,
        nonce_header: str | None,
        signature_header: str | None,
    ) -> tuple[bool, str]:
        now = time.time()
        self._prune(now)

        if len(self._request_times) >= self.rate_limit_per_min:
            return False, "Rate limit exceeded."

        if not timestamp_header or not nonce_header or not signature_header:
            return False, "Missing required authentication headers."

        try:
            ts = int(timestamp_header)
        except ValueError:
            return False, "Invalid timestamp header."

        if abs(now - ts) > self.max_skew_sec:
            return False, "Request signature expired or clock skew too large."

        if nonce_header in self._seen_nonces:
            return False, "Replay detected: nonce already used."

        body_hash = hashlib.sha256(body).hexdigest()
        canonical = f"{method.upper()}\n{path}\n{ts}\n{nonce_header}\n{body_hash}".encode("utf-8")
        expected = hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()

        if not hmac.compare_digest(expected, signature_header.strip().lower()):
            return False, "Invalid HMAC signature."

        self._seen_nonces[nonce_header] = now + self.max_skew_sec * 2
        self._request_times.append(now)
        return True, "Authenticated."

    def _prune(self, now: float) -> None:
        expired = [k for k, exp in self._seen_nonces.items() if exp < now]
        for k in expired:
            del self._seen_nonces[k]
        cutoff = now - 60.0
        while self._request_times and self._request_times[0] < cutoff:
            self._request_times.popleft()
