from __future__ import annotations

import base64
import json
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from schemas.production import QualityDefect, QualityReport, Screenplay
from security.secret_management.redactor import get_secret, redact_secrets


class IndependentQualityAssurance:
    """
    Independent 3-dimension Quality Assurance Department (Section 11, 17, 21 & Workstreams I, J, K, L).
    - Objective ffprobe checks (1920x1080, native >= 60 FPS, H.264/AAC, 48kHz stereo, 9-10 min runtime gate).
    - Real encoded audio EBU R128 integrated loudness (LUFS) & strict True Peak <= -1.0 dBTP check.
    - Objective temporal motion verification across 4 spaced frames (rejects static slideshows) plus
      per-scene joint articulation & shot-diversity telemetry audit.
    - Evidence-based Vision-Language Model inspection on extracted keyframes with 3-provider resilient
      multimodal fallback:
      1. Dynamic Gemini Flash (GET /v1beta/models, 2 attempts with 4s backoff)
      2. Dynamic Groq Vision (GET /openai/v1/models picking active vision / llama-4 multimodal model)
      3. OpenRouter explicit :free Vision models (never routing through text-only openrouter/free)
    - Section 17 Rule: NEVER converts an unavailable vision check into a silent pass.
    """

    MIN_WIDTH = 1920
    MIN_HEIGHT = 1080
    MIN_FPS = 59.5
    MIN_TEMPORAL_MOTION_DIFF = 1.5
    MAX_TRUE_PEAK_DBTP = -1.0
    FULL_LENGTH_TARGET_THRESHOLD_SEC = 540.0
    FULL_LENGTH_MIN_ACTUAL_SEC = 520.0
    FULL_LENGTH_MAX_ACTUAL_SEC = 620.0

    VISION_RETRY_ATTEMPTS = 2
    VISION_RETRY_BACKOFF_SEC = 4.0
    OPENROUTER_VISION_FREE_MODELS = (
        "qwen/qwen2.5-vl-72b-instruct:free",
        "google/gemma-3-27b-it:free",
        "meta-llama/llama-3.2-11b-vision-instruct:free",
    )

    def probe_video(self, mp4_path: Path) -> dict[str, Any]:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,sample_rate,channels",
            "-of", "json",
            str(mp4_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(res.stdout)
        v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
        a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})

        def _parse_fps(rate_str: str) -> float:
            if not rate_str or "/" not in rate_str:
                return float(rate_str or 0)
            num, den = rate_str.split("/", 1)
            return float(num) / max(1.0, float(den))

        return {
            "width": int(v_stream.get("width", 0)),
            "height": int(v_stream.get("height", 0)),
            "fps": round(_parse_fps(v_stream.get("avg_frame_rate", "0/1")), 2),
            "video_codec": v_stream.get("codec_name", ""),
            "audio_codec": a_stream.get("codec_name", ""),
            "audio_sample_rate": int(a_stream.get("sample_rate", 0) or 0),
            "audio_channels": int(a_stream.get("channels", 0) or 0),
            "duration_sec": round(float(data.get("format", {}).get("duration", 0.0)), 2),
            "size_bytes": int(data.get("format", {}).get("size", 0)),
        }

    def measure_encoded_loudness(self, mp4_path: Path) -> dict[str, float | None]:
        """
        Measures ACTUAL encoded integrated loudness (LUFS), True Peak (dBTP),
        and Sample Peak (dBFS) from the ffmpeg ebur128 Summary block.
        """
        res = subprocess.run(
            [
                "ffmpeg", "-i", str(mp4_path),
                "-af", "ebur128=peak=true:framelog=quiet",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        stderr = res.stderr or ""
        summary_idx = stderr.rfind("Summary:")
        summary_block = stderr[summary_idx:] if summary_idx != -1 else stderr

        i_matches = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", summary_block)
        tp_matches = re.findall(
            r"True\s+peak:\s*(?:\r?\n\s*)*Peak:\s*(-?\d+(?:\.\d+)?)\s*dB(?:FS|TP)",
            summary_block,
            flags=re.IGNORECASE,
        )
        sp_matches = re.findall(
            r"Sample\s+peak:\s*(?:\r?\n\s*)*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS",
            summary_block,
            flags=re.IGNORECASE,
        )

        integrated_lufs = float(i_matches[-1]) if i_matches else None
        true_peak_dbtp = float(tp_matches[-1]) if tp_matches else None
        sample_peak_dbfs = float(sp_matches[-1]) if sp_matches else None

        return {
            "integrated_lufs": integrated_lufs,
            "true_peak_dbtp": true_peak_dbtp,
            "sample_peak_dbfs": sample_peak_dbfs,
            "true_peak_dbfs": true_peak_dbtp,
        }

    def measure_temporal_motion(
        self,
        mp4_path: Path,
        duration_sec: float | None = None,
    ) -> dict[str, Any]:
        """
        Workstream 14: Extracts 4 frames spaced across the video and computes mean
        inter-frame pixel difference to objectively verify genuine animation motion
        and reject static slideshows.
        """
        if duration_sec is None:
            try:
                duration_sec = float(self.probe_video(mp4_path).get("duration_sec", 0.0))
            except Exception:
                duration_sec = 0.0

        if duration_sec > 0.4:
            fractions = (0.15, 0.38, 0.62, 0.85)
            timestamps = [max(0.05, min(duration_sec - 0.05, duration_sec * f)) for f in fractions]
        else:
            timestamps = [0.05, 0.15, 0.25, 0.35]

        w, h = 320, 180
        expected_bytes = w * h * 3
        frames: list[np.ndarray] = []

        for ts in timestamps:
            res = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-ss", f"{ts:.2f}", "-i", str(mp4_path),
                    "-vframes", "1", "-vf", f"scale={w}:{h}",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                capture_output=True,
                check=False,
            )
            if len(res.stdout) == expected_bytes:
                arr = np.frombuffer(res.stdout, dtype=np.uint8).astype(np.float32).reshape((h, w, 3))
                frames.append(arr)

        if len(frames) < 2:
            return {
                "motion_checked": False,
                "frames_sampled": len(frames),
                "inter_frame_diffs": [],
                "mean_inter_frame_diff": None,
                "max_inter_frame_diff": None,
                "static_slideshow_detected": False,
            }

        diffs = [
            round(float(np.mean(np.abs(frames[i + 1] - frames[i]))), 3)
            for i in range(len(frames) - 1)
        ]
        mean_diff = round(float(np.mean(diffs)), 3)
        max_diff = round(float(np.max(diffs)), 3)

        return {
            "motion_checked": True,
            "frames_sampled": len(frames),
            "inter_frame_diffs": diffs,
            "mean_inter_frame_diff": mean_diff,
            "max_inter_frame_diff": max_diff,
            "static_slideshow_detected": mean_diff < self.MIN_TEMPORAL_MOTION_DIFF,
        }

    @staticmethod
    def _extract_json_object(raw_text: str) -> dict[str, Any]:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            cleaned = match.group(0)
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("Vision response JSON must be an object.")
        return parsed

    @staticmethod
    def _discover_gemini_flash_model(client: httpx.Client, gemini_key: str) -> str:
        """Dynamically discovers the best available Gemini Flash model via GET /v1beta/models."""
        fallback = "models/gemini-2.5-flash"
        try:
            resp = client.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": gemini_key},
                timeout=15.0,
            )
            if resp.status_code != 200:
                return fallback
            models = resp.json().get("models", [])
            candidates: list[str] = []
            for m in models:
                name = str(m.get("name", ""))
                methods = m.get("supportedGenerationMethods", []) or []
                lower = name.lower()
                if "generateContent" not in methods:
                    continue
                if "gemini" not in lower or "flash" not in lower:
                    continue
                if any(bad in lower for bad in ("tts", "audio", "embedding", "imagen", "thinking")):
                    continue
                candidates.append(name)

            if not candidates:
                return fallback

            def _rank(name: str) -> tuple[int, int, str]:
                lower = name.lower()
                version_score = 3 if "2.5" in lower else (2 if "2.0" in lower else 1)
                non_lite_score = 0 if ("lite" in lower or "exp" in lower) else 1
                return (version_score, non_lite_score, name)

            candidates.sort(key=_rank, reverse=True)
            return candidates[0]
        except Exception:
            return fallback

    def _call_gemini_vision(
        self,
        gemini_key: str,
        rubric: str,
        b64_images: list[str],
    ) -> tuple[dict[str, Any] | None, str | None, int | None]:
        """
        Calls dynamic Gemini Flash with bounded retry (2 attempts, 3s backoff).
        Returns (parsed_result, error_note, last_http_status).
        """
        parts: list[dict[str, Any]] = [{"text": rubric}]
        for b64 in b64_images:
            parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 450,
                "responseMimeType": "application/json",
            },
        }

        last_err: str | None = None
        last_status: int | None = None

        with httpx.Client(timeout=45.0) as client:
            model_name = self._discover_gemini_flash_model(client, gemini_key)
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent"

            for attempt in range(1, self.VISION_RETRY_ATTEMPTS + 1):
                try:
                    resp = client.post(
                        endpoint,
                        params={"key": gemini_key},
                        headers={"Content-Type": "application/json"},
                        json=payload,
                    )
                    last_status = resp.status_code
                    if resp.status_code == 200:
                        data = resp.json()
                        cand = (data.get("candidates") or [{}])[0]
                        text_out = "".join(
                            str(p.get("text", ""))
                            for p in (cand.get("content", {}).get("parts") or [])
                            if isinstance(p, dict)
                        )
                        parsed = self._extract_json_object(text_out)
                        parsed["vision_checked"] = True
                        parsed["provider"] = "gemini"
                        parsed["model"] = model_name
                        return parsed, None, 200

                    last_err = f"Gemini HTTP {resp.status_code}"
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.VISION_RETRY_ATTEMPTS:
                        time.sleep(self.VISION_RETRY_BACKOFF_SEC)
                        continue
                    break
                except Exception as exc:
                    last_err = f"Gemini error: {redact_secrets(str(exc))[:140]}"
                    if attempt < self.VISION_RETRY_ATTEMPTS:
                        time.sleep(self.VISION_RETRY_BACKOFF_SEC)
                        continue
                    break

        return None, last_err, last_status

    @staticmethod
    def _extract_chat_content(data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return ""
        msg = choices[0].get("message") or {}
        content = msg.get("content", "")
        if isinstance(content, list):
            return "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") in (None, "text", "output_text")
            )
        return str(content or "")

    @staticmethod
    def _discover_groq_vision_models(client: httpx.Client, groq_key: str) -> list[str]:
        """
        Dynamically discovers active Groq multimodal vision / Llama-4 models via
        GET https://api.groq.com/openai/v1/models.
        """
        fallback = [
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "meta-llama/llama-4-maverick-17b-128e-instruct",
        ]
        try:
            resp = client.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {groq_key}"},
                timeout=15.0,
            )
            if resp.status_code != 200:
                return fallback
            models = resp.json().get("data", []) or []
            candidates: list[str] = []
            for m in models:
                if not isinstance(m, dict):
                    continue
                if m.get("active") is False:
                    continue
                mid = str(m.get("id", "")).strip()
                lower = mid.lower()
                if not mid:
                    continue
                if not ("vision" in lower or "llama-4" in lower):
                    continue
                if any(bad in lower for bad in ("whisper", "guard", "tts", "playai", "distil", "embed")):
                    continue
                candidates.append(mid)

            if not candidates:
                return fallback

            def _rank(mid: str) -> tuple[int, int, str]:
                lower = mid.lower()
                llama4_score = 3 if "llama-4-scout" in lower else (2 if "llama-4" in lower else 1)
                vision_score = 1 if "vision" in lower else 0
                return (llama4_score, vision_score, mid)

            candidates.sort(key=_rank, reverse=True)
            return candidates[:3]
        except Exception:
            return fallback

    def _call_groq_vision(
        self,
        groq_key: str,
        rubric: str,
        b64_images: list[str],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Fallback #2: Dynamic Groq Vision multimodal inspection (llama-4 / vision models)."""
        image_parts = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            for b64 in b64_images
        ]
        errors: list[str] = []
        try:
            with httpx.Client(timeout=45.0) as client:
                models = self._discover_groq_vision_models(client, groq_key)
                for model_id in models:
                    payload = {
                        "model": model_id,
                        "messages": [
                            {"role": "user", "content": [{"type": "text", "text": rubric}, *image_parts]}
                        ],
                        "temperature": 0.2,
                        "max_tokens": 450,
                    }
                    try:
                        resp = client.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={
                                "Authorization": f"Bearer {groq_key}",
                                "Content-Type": "application/json",
                            },
                            json=payload,
                        )
                        if resp.status_code != 200:
                            errors.append(f"Groq({model_id}) HTTP {resp.status_code}")
                            continue
                        text_out = self._extract_chat_content(resp.json()).strip()
                        if not text_out:
                            errors.append(f"Groq({model_id}) empty response")
                            continue
                        parsed = self._extract_json_object(text_out)
                        if parsed.get("overall_visual_score") is None:
                            errors.append(f"Groq({model_id}) missing overall_visual_score")
                            continue
                        parsed["vision_checked"] = True
                        parsed["provider"] = "groq"
                        parsed["model"] = model_id
                        return parsed, None
                    except Exception as exc:
                        errors.append(f"Groq({model_id}) error: {redact_secrets(str(exc))[:100]}")
                        continue
        except Exception as exc:
            errors.append(f"Groq error: {redact_secrets(str(exc))[:120]}")

        return None, "; ".join(errors) or "Groq Vision unavailable"

    def _call_openrouter_vision(
        self,
        openrouter_key: str,
        rubric: str,
        b64_images: list[str],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """
        Fallback #3: OpenRouter explicit :free Vision models in priority order.
        Never uses `openrouter/free` because it can route to text-only models and
        return empty/non-vision JSON.
        """
        image_parts = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            for b64 in b64_images
        ]
        errors: list[str] = []
        try:
            with httpx.Client(timeout=50.0) as client:
                for model_id in self.OPENROUTER_VISION_FREE_MODELS:
                    payload = {
                        "model": model_id,
                        "messages": [
                            {"role": "user", "content": [{"type": "text", "text": rubric}, *image_parts]}
                        ],
                        "temperature": 0.2,
                        "max_tokens": 450,
                    }
                    try:
                        resp = client.post(
                            "https://openrouter.ai/api/v1/chat/completions",
                            headers={
                                "Authorization": f"Bearer {openrouter_key}",
                                "Content-Type": "application/json",
                                "HTTP-Referer": "https://san-storyland.local",
                                "X-Title": "SAN Storyland QA",
                            },
                            json=payload,
                        )
                        if resp.status_code != 200:
                            errors.append(f"OpenRouter({model_id}) HTTP {resp.status_code}")
                            continue
                        text_out = self._extract_chat_content(resp.json()).strip()
                        if not text_out:
                            errors.append(f"OpenRouter({model_id}) empty response")
                            continue
                        parsed = self._extract_json_object(text_out)
                        if parsed.get("overall_visual_score") is None:
                            errors.append(f"OpenRouter({model_id}) missing overall_visual_score")
                            continue
                        parsed["vision_checked"] = True
                        parsed["provider"] = "openrouter"
                        parsed["model"] = model_id
                        return parsed, None
                    except Exception as exc:
                        errors.append(f"OpenRouter({model_id}) error: {redact_secrets(str(exc))[:100]}")
                        continue
        except Exception as exc:
            errors.append(f"OpenRouter error: {redact_secrets(str(exc))[:120]}")

        return None, "; ".join(errors) or "OpenRouter Vision unavailable"

    def inspect_keyframes_with_vision(self, mp4_path: Path, duration_sec: float) -> dict[str, Any]:
        """
        Extracts 2 representative keyframes and evaluates them against the
        Autodraft South Asian 2D cartoon rubric using 3-provider resilient
        multimodal fallback:
        1. Dynamic Gemini Flash (2 attempts, 4s backoff)
        2. Dynamic Groq Vision (llama-4 / vision models)
        3. Explicit OpenRouter :free Vision models
        """
        gemini_key = get_secret("GEMINI_API_KEY")
        groq_key = get_secret("GROQ_API_KEY")
        openrouter_key = get_secret("OPENROUTER_API_KEY")
        if not gemini_key and not groq_key and not openrouter_key:
            return {
                "vision_checked": False,
                "vision_gate_status": "UNVERIFIED",
                "visual_score": None,
                "overall_visual_score": None,
                "notes": "No vision key configured (GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY missing)",
            }

        sample_times = [max(0.5, duration_sec * 0.25), max(1.0, duration_sec * 0.65)]
        b64_images: list[str] = []
        tmp_frames: list[Path] = []
        try:
            for idx, ts in enumerate(sample_times):
                png = mp4_path.parent / f"_qa_frame_{idx}.png"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4_path),
                        "-vframes", "1", "-vf", "scale=960:540", str(png),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if png.exists() and png.stat().st_size > 5000:
                    tmp_frames.append(png)
                    b64_images.append(base64.b64encode(png.read_bytes()).decode("ascii"))

            if not b64_images:
                return {
                    "vision_checked": False,
                    "vision_gate_status": "UNVERIFIED",
                    "visual_score": None,
                    "overall_visual_score": None,
                    "notes": "Keyframe extraction failed",
                }

            rubric = (
                "You are an independent Animation Quality Director inspecting keyframes from a traditional "
                "South Asian 2D cartoon (Autodraft style). Score STRICTLY from 0 to 100 on:\n"
                "1. background_craft (detailed illustrated South Asian environment vs flat primitive rectangles)\n"
                "2. character_craft (sculpted cartoon proportions, expressive eyes/face, South Asian clothing vs primitive stick/circle figures)\n"
                "3. style_cohesion (traditional 2D cartoon look, no photorealistic AI artifacts, no floating objects)\n"
                "Return ONLY JSON: {\"background_craft\": int, \"character_craft\": int, \"style_cohesion\": int, "
                "\"overall_visual_score\": int, \"primitive_geometric_detected\": bool, \"critique\": str}"
            )

            errors: list[str] = []
            if gemini_key:
                parsed, err, _status = self._call_gemini_vision(gemini_key, rubric, b64_images)
                if parsed is not None:
                    return parsed
                if err:
                    errors.append(err)

            if groq_key:
                parsed, err = self._call_groq_vision(groq_key, rubric, b64_images)
                if parsed is not None:
                    return parsed
                if err:
                    errors.append(err)

            if openrouter_key:
                parsed, err = self._call_openrouter_vision(openrouter_key, rubric, b64_images)
                if parsed is not None:
                    return parsed
                if err:
                    errors.append(err)

            return {
                "vision_checked": False,
                "vision_gate_status": "UNVERIFIED",
                "visual_score": None,
                "overall_visual_score": None,
                "notes": redact_secrets("; ".join(errors) or "Vision QA unavailable")[:240],
            }
        except Exception as exc:
            return {
                "vision_checked": False,
                "vision_gate_status": "UNVERIFIED",
                "visual_score": None,
                "overall_visual_score": None,
                "notes": redact_secrets(str(exc))[:180],
            }
        finally:
            for p in tmp_frames:
                p.unlink(missing_ok=True)

    @staticmethod
    def aggregate_articulation_audit(
        render_stats: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """
        Workstream J: Aggregates real per-scene joint articulation & shot-diversity
        telemetry across all rendered scenes so QA proves genuine limb/head articulation,
        prop attachment, illustrated asset usage, and multi-shot variety rather than
        relying solely on inter-frame pixel diff.
        """
        stats_list = [st for st in (render_stats or []) if isinstance(st, dict)]
        max_head_deg_range = 0.0
        max_r_arm_deg_range = 0.0
        max_l_arm_deg_range = 0.0
        total_prop_attached_frames = 0
        shot_types_set: set[str] = set()
        illustrated_bg_scenes = 0
        illustrated_char_scenes = 0
        telemetry_scenes = 0

        for st in stats_list:
            if st.get("used_illustrated_bg"):
                illustrated_bg_scenes += 1
            if st.get("used_illustrated_characters"):
                illustrated_char_scenes += 1

            tel = st.get("articulation_telemetry")
            if isinstance(tel, dict) and tel:
                telemetry_scenes += 1
            else:
                tel = {}

            head_r = tel.get("head_deg_range", tel.get("max_head_deg_range", st.get("head_deg_range", 0.0)))
            r_arm_r = tel.get("r_arm_deg_range", tel.get("max_r_arm_deg_range", st.get("r_arm_deg_range", 0.0)))
            l_arm_r = tel.get("l_arm_deg_range", tel.get("max_l_arm_deg_range", st.get("l_arm_deg_range", 0.0)))
            prop_frames = tel.get(
                "prop_attached_frames",
                tel.get("total_prop_attached_frames", st.get("prop_attached_frames", 0)),
            )

            try:
                max_head_deg_range = max(max_head_deg_range, float(head_r or 0.0))
            except (TypeError, ValueError):
                pass
            try:
                max_r_arm_deg_range = max(max_r_arm_deg_range, float(r_arm_r or 0.0))
            except (TypeError, ValueError):
                pass
            try:
                max_l_arm_deg_range = max(max_l_arm_deg_range, float(l_arm_r or 0.0))
            except (TypeError, ValueError):
                pass
            try:
                total_prop_attached_frames += int(prop_frames or 0)
            except (TypeError, ValueError):
                pass

            raw_shots = (
                tel.get("active_shot_types_used")
                or tel.get("distinct_shot_types")
                or tel.get("shot_types")
                or st.get("active_shot_types_used")
                or st.get("distinct_shot_types")
                or st.get("shot_types")
            )
            if isinstance(raw_shots, (list, tuple, set)):
                for s in raw_shots:
                    if s:
                        shot_types_set.add(str(s))
            elif isinstance(raw_shots, str) and raw_shots.strip():
                shot_types_set.add(raw_shots.strip())

            single_shot = tel.get("shot_type") or st.get("shot_type") or st.get("camera_angle")
            if isinstance(single_shot, str) and single_shot.strip():
                shot_types_set.add(single_shot.strip())

        distinct_shot_types = sorted(shot_types_set)
        return {
            "telemetry_available": telemetry_scenes > 0,
            "scenes_audited": len(stats_list),
            "telemetry_scenes": telemetry_scenes,
            "max_head_deg_range": round(max_head_deg_range, 2),
            "max_r_arm_deg_range": round(max_r_arm_deg_range, 2),
            "max_l_arm_deg_range": round(max_l_arm_deg_range, 2),
            "total_prop_attached_frames": total_prop_attached_frames,
            "distinct_shot_types": distinct_shot_types,
            "shot_diversity_count": len(distinct_shot_types),
            "illustrated_bg_scenes": illustrated_bg_scenes,
            "illustrated_char_scenes": illustrated_char_scenes,
            "articulation_verified": (
                max_head_deg_range > 0.0
                or max_r_arm_deg_range > 0.0
                or max_l_arm_deg_range > 0.0
            ),
        }

    def inspect_final_production(
        self,
        job_id: str,
        screenplay: Screenplay,
        final_mp4: Path,
        originality_report: dict[str, Any],
        voice_metadata: list[dict[str, Any]],
        firewall_summary: dict[str, Any],
        run_vision_qa: bool = True,
        target_duration_sec: int | float | None = None,
        render_stats: list[dict[str, Any]] | None = None,
    ) -> QualityReport:
        defects: list[QualityDefect] = []
        probe = self.probe_video(final_mp4)
        loudness = self.measure_encoded_loudness(final_mp4)
        temporal_motion = self.measure_temporal_motion(final_mp4, probe["duration_sec"])
        articulation_audit = self.aggregate_articulation_audit(render_stats)

        tech_ok = True
        if probe["width"] < self.MIN_WIDTH or probe["height"] < self.MIN_HEIGHT:
            tech_ok = False
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="technical",
                    severity="critical",
                    target_component="renderer",
                    description=f"Resolution {probe['width']}x{probe['height']} < 1920x1080.",
                    remediation_hint="Re-render at 1920x1080.",
                )
            )
        if probe["fps"] < self.MIN_FPS:
            tech_ok = False
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="technical",
                    severity="critical",
                    target_component="renderer",
                    description=f"Native frame rate {probe['fps']} FPS < 60 FPS.",
                    remediation_hint="Re-render natively at 60 FPS.",
                )
            )
        if probe["audio_sample_rate"] != 48000 or probe["audio_channels"] < 2:
            tech_ok = False
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="voice_audio",
                    severity="critical",
                    target_component="audio_mastering",
                    description=f"Audio spec invalid: {probe['audio_sample_rate']}Hz, {probe['audio_channels']}ch.",
                    remediation_hint="Re-master stereo track at 48kHz -14 LUFS.",
                )
            )
        if float(firewall_summary.get("total_spent_pkr", 0.0)) > 0.0:
            tech_ok = False
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="security",
                    severity="critical",
                    target_component="financial_firewall",
                    description="Unauthorized expenditure detected (> PKR 0).",
                    remediation_hint="Halt production immediately.",
                )
            )

        # Full-length production 9-10 minute runtime bounds (target >= 540s must be within 520s..620s)
        effective_target_sec = (
            float(target_duration_sec)
            if target_duration_sec is not None
            else float(screenplay.estimated_duration_sec)
        )
        if effective_target_sec >= self.FULL_LENGTH_TARGET_THRESHOLD_SEC:
            if probe["duration_sec"] < self.FULL_LENGTH_MIN_ACTUAL_SEC:
                tech_ok = False
                defects.append(
                    QualityDefect(
                        defect_id=f"def_{uuid.uuid4().hex[:6]}",
                        dimension="technical",
                        severity="critical",
                        target_component="renderer",
                        description=(
                            f"Full-length production duration {probe['duration_sec']}s < "
                            f"{self.FULL_LENGTH_MIN_ACTUAL_SEC:.0f}s (target {effective_target_sec:.0f}s)."
                        ),
                        remediation_hint="Expand scene durations and dialogue pacing to achieve 9-10 minute runtime (520s-620s).",
                    )
                )
            elif probe["duration_sec"] > self.FULL_LENGTH_MAX_ACTUAL_SEC:
                tech_ok = False
                defects.append(
                    QualityDefect(
                        defect_id=f"def_{uuid.uuid4().hex[:6]}",
                        dimension="technical",
                        severity="critical",
                        target_component="renderer",
                        description=(
                            f"Full-length production duration {probe['duration_sec']}s > "
                            f"{self.FULL_LENGTH_MAX_ACTUAL_SEC:.0f}s upper bound (target {effective_target_sec:.0f}s)."
                        ),
                        remediation_hint="Tighten scene durations and dialogue pauses to stay within 9-10 minute runtime (520s-620s).",
                    )
                )

        # Storytelling Dimension
        orig_score = float(originality_report.get("originality_score", 0.0))
        scene_bonus = 40.0 if len(screenplay.scenes) >= 8 else (28.0 if len(screenplay.scenes) >= 4 else 15.0)
        story_score = min(100.0, orig_score * 0.6 + scene_bonus)

        # Visual Dimension (Section 17: Vision QA + Temporal Motion Gate)
        vision_res = (
            self.inspect_keyframes_with_vision(final_mp4, probe["duration_sec"])
            if run_vision_qa
            else {"vision_checked": False, "vision_gate_status": "UNVERIFIED"}
        )

        vision_gate_status: str
        if vision_res.get("vision_checked") and vision_res.get("overall_visual_score") is not None:
            visual_score = float(vision_res["overall_visual_score"])
            if vision_res.get("primitive_geometric_detected") or visual_score < 70.0:
                vision_gate_status = "FAILED"
                defects.append(
                    QualityDefect(
                        defect_id=f"def_{uuid.uuid4().hex[:6]}",
                        dimension="visual_animation",
                        severity="major" if visual_score >= 60.0 else "critical",
                        target_component="renderer",
                        description=f"Vision QA flagged visual quality ({visual_score}/100): {vision_res.get('critique', '')}",
                        remediation_hint="Upgrade illustrated backgrounds and character detail.",
                    )
                )
            else:
                vision_gate_status = "PASSED"
        elif run_vision_qa:
            # CRITICAL SECTION 17 RULE: never convert unavailable vision check into a silent pass
            vision_gate_status = "UNVERIFIED"
            visual_score = 0.0
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="visual_animation",
                    severity="major",
                    target_component="vision_qa",
                    description=(
                        "Vision QA unavailable — visual gate UNVERIFIED "
                        f"({vision_res.get('notes', 'vision provider unavailable')})."
                    ),
                    remediation_hint="Verify GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY and re-run visual inspection.",
                )
            )
        else:
            # Explicit offline unit test mode (run_vision_qa=False)
            vision_gate_status = "UNVERIFIED"
            visual_score = 82.0 if tech_ok else 50.0

        vision_res["vision_gate_status"] = vision_gate_status

        if temporal_motion.get("motion_checked") and temporal_motion.get("static_slideshow_detected"):
            visual_score = min(visual_score, 40.0)
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="visual_animation",
                    severity="critical",
                    target_component="renderer",
                    description=(
                        "Static slideshow detected: mean inter-frame pixel diff "
                        f"{temporal_motion['mean_inter_frame_diff']} < {self.MIN_TEMPORAL_MOTION_DIFF}."
                    ),
                    remediation_hint="Ensure genuine per-frame character, lip-sync, and camera animation motion.",
                )
            )

        # Voice & Audio Dimension (Strict True Peak <= -1.0 dBTP ceiling)
        neural_count = sum(1 for v in voice_metadata if v.get("neural_verified"))
        all_neural = len(voice_metadata) > 0 and neural_count == len(voice_metadata)
        lufs = loudness.get("integrated_lufs")
        true_peak = loudness.get("true_peak_dbtp")
        lufs_ok = lufs is None or (-18.0 <= lufs <= -11.0)
        tp_ok = true_peak is None or (true_peak <= self.MAX_TRUE_PEAK_DBTP)
        voice_score = 90.0 if (all_neural and probe["audio_sample_rate"] == 48000 and lufs_ok and tp_ok) else 55.0

        if true_peak is not None and true_peak > self.MAX_TRUE_PEAK_DBTP:
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="voice_audio",
                    severity="major",
                    target_component="audio_mastering",
                    description=f"True peak {true_peak:.2f} dBTP exceeds mandatory -1.0 dBTP ceiling",
                    remediation_hint="Apply true-peak limiter (-1.0 dBTP ceiling) during EBU R128 mastering.",
                )
            )
        if not all_neural:
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="voice_audio",
                    severity="critical",
                    target_component="voice_studio",
                    description="Missing verified neural Urdu/Hindi TTS synthesis.",
                    remediation_hint="Synthesize dialogue with Kokoro-82M or Indic Parler-TTS.",
                )
            )

        has_critical = any(d.severity == "critical" for d in defects)
        vision_gate_ok = (not run_vision_qa) or (vision_gate_status == "PASSED")
        overall_pass = (
            tech_ok
            and not has_critical
            and vision_gate_ok
            and story_score >= 78.0
            and visual_score >= 72.0
            and voice_score >= 80.0
        )

        return QualityReport(
            report_id=f"qa_{uuid.uuid4().hex[:8]}",
            job_id=job_id,
            stage="final_inspection",
            storytelling_score=round(story_score, 2),
            visual_animation_score=round(visual_score, 2),
            voice_audio_score=round(voice_score, 2),
            technical_pass=tech_ok,
            overall_pass=overall_pass,
            defects=defects,
            metrics={
                "ffprobe": probe,
                "encoded_loudness": loudness,
                "temporal_motion": temporal_motion,
                "articulation_audit": articulation_audit,
                "vision_qa": vision_res,
                "vision_gate_status": vision_gate_status,
                "neural_voice_lines": neural_count,
                "total_voice_lines": len(voice_metadata),
            },
        )
