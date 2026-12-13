# Security Policy — SAN Storyland Autonomous Animation Intelligence OS V9.1

## Scope & Isolation
- Public repository contains **only** redistributable source code, schemas, migrations, tests, and documentation.
- All production credentials, owner sessions, private creative memory, generated scripts, audio, and final MP4 videos remain strictly private in isolated project storage (`san-storyland-private-v9` and `san-storyland/storyland-private-data`).

## Controls Enforced
1. **Fail-Closed PKR 0 Financial Firewall**: Every external API, compute, rendering, storage, and transfer operation is checked prior to execution. Paid, unknown-cost, overage-risk, or local-compute operations are denied by default.
2. **Worker Endpoint Hardening**: Every remote worker endpoint requires HMAC-SHA256 signed requests with short-lived timestamps, nonce replay protection, strict schema validation, rate limiting, concurrency limits, automatic `/tmp` cleanup, log redaction, and an emergency kill switch.
3. **Owner-Only Dashboard**: Authenticated via PBKDF2-SHA256 + signed HttpOnly/SameSite=Strict session cookies, rate limiting, and time-limited presigned download URLs.
4. **Privacy-Aware LLM Routing**: Private creative memory and internal identifiers are never transmitted to free-tier LLM providers whose terms permit training on unpaid prompts.

## Reporting a Vulnerability
Do not open public issues for security vulnerabilities. Contact the authorized project administrator directly.
