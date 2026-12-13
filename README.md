# SAN Storyland Autonomous Animation Intelligence OS V9.1

Public source repository for **SAN Storyland Autonomous Animation Intelligence OS V9.1** — a completely remote, strictly zero-cost (PKR 0) autonomous traditional South Asian 2D cartoon production studio.

## Core Principles
- **AI-Powered, Not AI-Looking**: Traditional Autodraft-inspired 2D skeletal vector animation, clean outlines, expressive facial acting, layered South Asian villages/kitchens/bazaars, and dedicated food animation — never generative AI video morphing or static slideshows.
- **Story-First**: 25-role virtual writers' room, 3–5 concept tournament, originality inspection, cultural authenticity, and natural Urdu/Hindi dialogue.
- **Quality-First**: Independent 3-dimension QA (Storytelling, Visual/Animation, Voice/Audio), native 1920×1080 @ 60 FPS (H.264 Rec.709), EBU R128 −14 LUFS / −1 dBTP stereo mastering, and bounded autonomous self-healing.
- **Remote-Only & Zero-Cost**: Fail-closed PKR 0 Financial Firewall, zero local compute/storage, isolated Cloudflare Workers/Pages/D1 control plane, hardened remote CPU worker, and private Backblaze B2 / Hugging Face dataset storage.

## Repository Layout
- `apps/api/` — Cloudflare Worker API, D1 persistence, signed B2 delivery, owner auth
- `apps/dashboard/` — Private Owner Command Center (React + Vite + Cloudflare Pages)
- `core/` — 24-state production orchestrator, scheduler, private creative memory, resource manager
- `engines/` — Storytelling, screenplay, storyboard, 2D character/rigging/animation, environment, food animation, camera director, Urdu/Hindi voice, lip-sync, audio mastering, native 1080p60 vector renderer, editing, originality, continuity, QA, and self-healing recovery
- `integrations/` — GroqCloud/OpenRouter/privacy-gated Gemini routers, neural TTS adapters, Backblaze B2 & HF private storage, remote compute adapters
- `worker/` — Hardened FastAPI Docker render/TTS worker with HMAC auth, replay protection, rate limiting, and kill switch
- `security/` — Fail-closed PKR 0 financial firewall, authentication, secret redaction, audit logging
- `database/migrations/` — Cloudflare D1 SQL migrations
- `schemas/` — Validated Pydantic v2 & JSON Schema contracts
- `tests/` — Automated unit, integration, security, firewall, animation, audio, and rendering tests

## License
Apache License 2.0 — see [LICENSE](LICENSE). All private stories, credentials, creative memory, and rendered videos are strictly excluded from this public repository.
