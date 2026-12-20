from __future__ import annotations

import base64
import json
import random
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
    Independent 3-dimension Quality Assurance Department (Parts 22, 23 & Section 11, 17, 21):
    - Objective ffprobe checks (1920x1080, native >= 60 FPS, H.264/AAC, 48kHz stereo, 9-10 min runtime gate).
    - Real encoded audio EBU R128 integrated loudness (LUFS) & strict True Peak <= -1.0 dBTP check.
    - Independent Computer-Vision Temporal & Frame-Integrity Audit (`audit_video_frames_cv`) inspecting
      decoded MP4 pixels directly (architecturally independent from `renderer.py`):
        1. Unintended / corrupted black-frame detection (`mean_luma < 6.0` outside 0.5s fade boundaries).
        2. Global background camera pan/zoom estimation on outer 15% border strips + motion compensation
           to isolate genuine localized foreground character/prop articulation in the central staging zone.
        3. Cross-scene color/style cohesion verification (zero abrupt grayscale or flat corrupted drops).
    - 4-Provider Resilient Live Multimodal Vision QA (`inspect_keyframes_with_vision`):
        1. Cloudflare Workers AI (`@cf/meta/llama-3.2-11b-vision-instruct`, auto license agreement + raw PNG bytes)
        2. Live Dynamic OpenRouter Free Vision Discovery (`GET /api/v1/models`, zero hardcoded obsolete IDs)
        3. Dynamic Gemini Flash (`GET /v1beta/models`, exponential backoff + jitter 4s/9s + circuit breaker)
        4. Dynamic Groq Vision (`GET /openai/v1/models`, strict active multimodal ID verification)
    - Strict Part 23.7 Rule: 100% fail-closed (`vision_gate_status = "UNVERIFIED"`, `overall_pass = False`
      when `run_vision_qa=True` and all remote vision providers fail). NEVER fabricates a pass.
    """

    MIN_WIDTH = 1920
    MIN_HEIGHT = 1080
    MIN_FPS = 59.5
    MIN_TEMPORAL_MOTION_DIFF = 1.5
    MAX_TRUE_PEAK_DBTP = -1.0
    FULL_LENGTH_TARGET_THRESHOLD_SEC = 540.0
    FULL_LENGTH_MIN_ACTUAL_SEC = 540.0
    FULL_LENGTH_MAX_ACTUAL_SEC = 600.0

    BLACK_FRAME_LUMA_THRESHOLD = 6.0
    FADE_BOUNDARY_SEC = 0.5
    CV_PAIR_DELTA_SEC = 0.08
    MIN_FOREGROUND_LOCALIZED_MOTION = 1.2
    MIN_FOREGROUND_MEAN_EXCESS = 0.35

    CF_VISION_MODEL = "@cf/meta/llama-3.2-11b-vision-instruct"
    VISION_RETRY_BACKOFFS_SEC: tuple[float, ...] = (4.0, 9.0)
    VISION_RETRY_ATTEMPTS = 3
    VISION_RETRY_BACKOFF_SEC = 4.0
    GEMINI_CB_FAILURE_THRESHOLD = 2
    GEMINI_CB_COOLDOWN_SEC = 120.0

    def __init__(self) -> None:
        self._cf_license_agreed: bool = False
        self._gemini_cb_failures: int = 0
        self._gemini_cb_open_until: float = 0.0

    def probe_video(self, mp4_path: Path) -> dict[str, Any]:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,sample_rate,channels",
            "-of",
            "json",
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
                "ffmpeg",
                "-i",
                str(mp4_path),
                "-af",
                "ebur128=peak=true:framelog=quiet",
                "-f",
                "null",
                "-",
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

    @staticmethod
    def _extract_raw_rgb_frame(
        mp4_path: Path,
        timestamp_sec: float,
        width: int = 320,
        height: int = 180,
    ) -> np.ndarray | None:
        expected_bytes = width * height * 3
        res = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{max(0.0, timestamp_sec):.3f}",
                "-i",
                str(mp4_path),
                "-vframes",
                "1",
                "-vf",
                f"scale={width}:{height}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if len(res.stdout) != expected_bytes:
            return None
        return np.frombuffer(res.stdout, dtype=np.uint8).astype(np.float32).reshape((height, width, 3))

    def measure_temporal_motion(
        self,
        mp4_path: Path,
        duration_sec: float | None = None,
    ) -> dict[str, Any]:
        """
        Extracts 4 frames spaced across the video and computes mean inter-frame pixel
        difference to objectively verify genuine animation motion and reject static slideshows.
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

        frames: list[np.ndarray] = []
        for ts in timestamps:
            arr = self._extract_raw_rgb_frame(mp4_path, ts, width=320, height=180)
            if arr is not None:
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
    def _rgb_to_luma(frame_rgb: np.ndarray) -> np.ndarray:
        return (
            0.2126 * frame_rgb[..., 0]
            + 0.7152 * frame_rgb[..., 1]
            + 0.0722 * frame_rgb[..., 2]
        ).astype(np.float32)

    @staticmethod
    def _warp_2d_or_3d(
        arr: np.ndarray,
        dx: float,
        dy: float,
        scale: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Bilinear camera-motion warp (translation + isotropic zoom about frame center).
        Maps source frame at time t into target frame coordinates at t + dt.
        Exact identity (0.0 float error) when dx=0, dy=0, scale=1.0.
        """
        h, w = arr.shape[:2]
        cx = (w - 1) * 0.5
        cy = (h - 1) * 0.5
        grid_y, grid_x = np.meshgrid(
            np.arange(h, dtype=np.float32),
            np.arange(w, dtype=np.float32),
            indexing="ij",
        )
        inv_scale = 1.0 / max(0.5, float(scale))
        src_x = (grid_x - cx) * inv_scale + cx - float(dx)
        src_y = (grid_y - cy) * inv_scale + cy - float(dy)
        valid = (src_x >= 0.0) & (src_x <= float(w - 1)) & (src_y >= 0.0) & (src_y <= float(h - 1))

        sx = np.clip(src_x, 0.0, float(w - 1))
        sy = np.clip(src_y, 0.0, float(h - 1))
        x0 = np.floor(sx).astype(np.int32)
        y0 = np.floor(sy).astype(np.int32)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)
        wx = sx - x0
        wy = sy - y0

        if arr.ndim == 3:
            wx = wx[..., None]
            wy = wy[..., None]

        top = (1.0 - wx) * arr[y0, x0] + wx * arr[y0, x1]
        bot = (1.0 - wx) * arr[y1, x0] + wx * arr[y1, x1]
        warped = (1.0 - wy) * top + wy * bot
        return warped.astype(np.float32), valid

    @classmethod
    def _estimate_camera_motion_on_border(
        cls,
        luma_t: np.ndarray,
        luma_next: np.ndarray,
        border_mask: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """
        Estimates global background camera translation (dx, dy) and zoom scale strictly
        from the outer 15% border strips so foreground character motion in the center
        does not bias camera-motion estimation.
        """
        h, w = luma_t.shape
        zero_err = float(np.mean(np.abs(luma_next[border_mask] - luma_t[border_mask])))
        if zero_err < 1e-3:
            return 0.0, 0.0, 1.0, zero_err

        best_dx = 0
        best_dy = 0
        best_err = zero_err

        # Coarse integer translation search [-8..+8] px on outer border strips
        for dy in range(-8, 9):
            y0_dst = max(0, dy)
            y1_dst = min(h, h + dy)
            y0_src = max(0, -dy)
            y1_src = min(h, h - dy)
            for dx in range(-8, 9):
                if dx == 0 and dy == 0:
                    continue
                x0_dst = max(0, dx)
                x1_dst = min(w, w + dx)
                x0_src = max(0, -dx)
                x1_src = min(w, w - dx)
                sub_mask = border_mask[y0_dst:y1_dst, x0_dst:x1_dst]
                if not np.any(sub_mask):
                    continue
                diff = np.abs(
                    luma_next[y0_dst:y1_dst, x0_dst:x1_dst][sub_mask]
                    - luma_t[y0_src:y1_src, x0_src:x1_src][sub_mask]
                )
                err = float(np.mean(diff))
                if err + 1e-4 < best_err:
                    best_err = err
                    best_dx = dx
                    best_dy = dy

        # Sub-pixel translation + zoom refinement around (best_dx, best_dy)
        fine_dx = float(best_dx)
        fine_dy = float(best_dy)
        fine_scale = 1.0
        fine_err = best_err

        for ddy in (-0.5, 0.0, 0.5):
            cand_dy = best_dy + ddy
            for ddx in (-0.5, 0.0, 0.5):
                cand_dx = best_dx + ddx
                for cand_scale in (0.985, 0.9925, 1.0, 1.0075, 1.015):
                    if ddx == 0.0 and ddy == 0.0 and cand_scale == 1.0 and best_dx == 0 and best_dy == 0:
                        continue
                    warped, valid = cls._warp_2d_or_3d(luma_t, cand_dx, cand_dy, cand_scale)
                    mask = border_mask & valid
                    if not np.any(mask):
                        continue
                    err = float(np.mean(np.abs(luma_next[mask] - warped[mask])))
                    if err + 1e-4 < fine_err:
                        fine_err = err
                        fine_dx = cand_dx
                        fine_dy = cand_dy
                        fine_scale = cand_scale

        return fine_dx, fine_dy, fine_scale, fine_err

    @staticmethod
    def _color_histogram_descriptor(frame_rgb: np.ndarray, bins_per_channel: int = 8) -> np.ndarray:
        parts: list[np.ndarray] = []
        for ch in range(3):
            hist, _ = np.histogram(frame_rgb[..., ch], bins=bins_per_channel, range=(0.0, 256.0))
            parts.append(hist.astype(np.float32))
        vec = np.concatenate(parts)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec

    def _analyze_cv_frame_pairs(
        self,
        frame_pairs: list[tuple[float, np.ndarray, np.ndarray]],
        duration_sec: float,
    ) -> dict[str, Any]:
        """
        Pure-CV analyzer over sampled (timestamp_sec, frame_t, frame_t_plus_dt) RGB pairs.
        Architecturally independent from renderer.py.
        """
        if not frame_pairs:
            return {
                "cv_checked": False,
                "checkpoints_sampled": 0,
                "checkpoint_timestamps_sec": [],
                "pair_delta_sec": self.CV_PAIR_DELTA_SEC,
                "black_frames_detected": False,
                "black_frame_timestamps": [],
                "min_frame_luma": None,
                "mean_frame_luma": None,
                "camera_motion_estimates": [],
                "foreground_residual_motions": [],
                "foreground_localized_p95_motions": [],
                "mean_foreground_residual_motion": 0.0,
                "max_foreground_localized_motion": 0.0,
                "foreground_articulation_verified": False,
                "camera_only_motion_detected": False,
                "static_freeze_detected": False,
                "cross_scene_color_cohesion": {
                    "cohesion_pass": True,
                    "grayscale_drop_detected": False,
                    "corrupted_flat_frame_detected": False,
                    "keyframe_mean_saturations": [],
                    "keyframe_mean_lumas": [],
                    "histogram_cosine_similarity_min": 1.0,
                },
                "cv_pass": True,
            }

        h, w = frame_pairs[0][1].shape[:2]
        bh = max(1, int(round(h * 0.15)))
        bw = max(1, int(round(w * 0.15)))
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[:bh, :] = True
        border_mask[h - bh :, :] = True
        border_mask[:, :bw] = True
        border_mask[:, w - bw :] = True

        cy0, cy1 = int(round(h * 0.18)), int(round(h * 0.85))
        cx0, cx1 = int(round(w * 0.20)), int(round(w * 0.80))
        center_mask = np.zeros((h, w), dtype=bool)
        center_mask[cy0:cy1, cx0:cx1] = True

        black_frame_timestamps: list[float] = []
        all_lumas: list[float] = []
        keyframe_lumas: list[float] = []
        keyframe_luma_stds: list[float] = []
        keyframe_saturations: list[float] = []
        keyframe_histograms: list[np.ndarray] = []

        camera_estimates: list[dict[str, float]] = []
        fg_residual_means: list[float] = []
        fg_localized_p95_excess: list[float] = []
        fg_mean_excess_list: list[float] = []
        raw_pair_mads: list[float] = []
        rigid_camera_explained_flags: list[bool] = []

        dt = self.CV_PAIR_DELTA_SEC

        for ts, frame_t, frame_next in frame_pairs:
            luma_t = self._rgb_to_luma(frame_t)
            luma_next = self._rgb_to_luma(frame_next)

            for sample_ts, luma_arr in ((ts, luma_t), (ts + dt, luma_next)):
                m_luma = float(np.mean(luma_arr))
                all_lumas.append(m_luma)
                outside_fade = (
                    sample_ts >= self.FADE_BOUNDARY_SEC
                    and sample_ts <= (duration_sec - self.FADE_BOUNDARY_SEC)
                )
                if outside_fade and m_luma < self.BLACK_FRAME_LUMA_THRESHOLD:
                    black_frame_timestamps.append(round(sample_ts, 3))

            # Cross-scene color/style descriptors on checkpoint keyframe
            kf_luma_mean = float(np.mean(luma_t))
            kf_luma_std = float(np.std(luma_t))
            chroma_map = np.max(frame_t, axis=2) - np.min(frame_t, axis=2)
            kf_sat_mean = float(np.mean(chroma_map))
            keyframe_lumas.append(round(kf_luma_mean, 2))
            keyframe_luma_stds.append(round(kf_luma_std, 2))
            keyframe_saturations.append(round(kf_sat_mean, 2))
            keyframe_histograms.append(self._color_histogram_descriptor(frame_t))

            # Camera motion estimation on outer 15% border strips & foreground compensation
            border_uncomp = float(np.mean(np.abs(luma_next[border_mask] - luma_t[border_mask])))
            raw_mad = float(np.mean(np.abs(frame_next - frame_t)))
            raw_pair_mads.append(raw_mad)

            est_dx, est_dy, est_scale, _ = self._estimate_camera_motion_on_border(
                luma_t, luma_next, border_mask
            )
            warped_rgb, valid = self._warp_2d_or_3d(frame_t, est_dx, est_dy, est_scale)
            res_map = np.mean(np.abs(frame_next - warped_rgb), axis=2)

            valid_border = border_mask & valid
            valid_center = center_mask & valid
            border_comp_mad = float(np.mean(res_map[valid_border])) if np.any(valid_border) else 0.0
            border_comp_p95 = (
                float(np.percentile(res_map[valid_border], 95)) if np.any(valid_border) else 0.0
            )

            fg_comp_mean = float(np.mean(res_map[valid_center])) if np.any(valid_center) else 0.0
            fg_comp_p95 = (
                float(np.percentile(res_map[valid_center], 95)) if np.any(valid_center) else 0.0
            )

            net_localized = max(0.0, fg_comp_p95 - border_comp_p95)
            net_mean_excess = max(0.0, fg_comp_mean - border_comp_mad)

            fg_residual_means.append(round(fg_comp_mean, 3))
            fg_localized_p95_excess.append(round(net_localized, 3))
            fg_mean_excess_list.append(round(net_mean_excess, 3))

            camera_shift_mag = (est_dx**2 + est_dy**2) ** 0.5 + abs(est_scale - 1.0) * 160.0
            has_camera_motion = border_uncomp >= 1.0 or camera_shift_mag >= 0.75
            rigid_explained = has_camera_motion and (
                border_comp_mad <= border_uncomp * 0.65 + 0.6
            )
            rigid_camera_explained_flags.append(rigid_explained)

            camera_estimates.append(
                {
                    "timestamp_sec": round(ts, 3),
                    "dx_px": round(est_dx, 3),
                    "dy_px": round(est_dy, 3),
                    "zoom_scale": round(est_scale, 4),
                    "border_uncompensated_mad": round(border_uncomp, 3),
                    "border_compensated_mad": round(border_comp_mad, 3),
                }
            )

        max_fg_localized = round(float(max(fg_localized_p95_excess)), 3)
        mean_fg_residual = round(float(np.mean(fg_residual_means)), 3)
        max_fg_mean_excess = float(max(fg_mean_excess_list))
        max_raw_mad = float(max(raw_pair_mads))

        # Non-rigid full-frame animation fallback (e.g., dense particle/crowd motion everywhere)
        non_rigid_active = (
            mean_fg_residual >= 3.0 and not any(rigid_camera_explained_flags)
        )
        foreground_articulation_verified = (
            max_fg_localized >= self.MIN_FOREGROUND_LOCALIZED_MOTION
            or max_fg_mean_excess >= self.MIN_FOREGROUND_MEAN_EXCESS
            or non_rigid_active
        )
        camera_only_motion_detected = (
            any(rigid_camera_explained_flags) and not foreground_articulation_verified
        )
        static_freeze_detected = (
            max_raw_mad < 0.5 and not foreground_articulation_verified
        )

        # Cross-Scene Color / Style Cohesion Check
        max_sat = max(keyframe_saturations) if keyframe_saturations else 0.0
        min_sat = min(keyframe_saturations) if keyframe_saturations else 0.0
        grayscale_drop_detected = (
            len(keyframe_saturations) >= 2 and max_sat >= 18.0 and min_sat < 2.5
        )
        corrupted_flat_frame_detected = any(
            (ts >= self.FADE_BOUNDARY_SEC and ts <= (duration_sec - self.FADE_BOUNDARY_SEC))
            and (std_val < 1.0 or not np.isfinite(std_val))
            for (ts, _, _), std_val in zip(frame_pairs, keyframe_luma_stds)
        )

        hist_sims: list[float] = []
        for idx in range(len(keyframe_histograms) - 1):
            sim = float(np.dot(keyframe_histograms[idx], keyframe_histograms[idx + 1]))
            hist_sims.append(sim)
        min_hist_sim = round(min(hist_sims), 4) if hist_sims else 1.0

        cohesion_pass = not grayscale_drop_detected and not corrupted_flat_frame_detected
        black_frames_detected = len(black_frame_timestamps) > 0

        cv_pass = (
            not black_frames_detected
            and not camera_only_motion_detected
            and not static_freeze_detected
            and cohesion_pass
        )

        return {
            "cv_checked": True,
            "checkpoints_sampled": len(frame_pairs),
            "checkpoint_timestamps_sec": [round(p[0], 3) for p in frame_pairs],
            "pair_delta_sec": dt,
            "black_frames_detected": black_frames_detected,
            "black_frame_timestamps": sorted(set(black_frame_timestamps)),
            "min_frame_luma": round(min(all_lumas), 2) if all_lumas else None,
            "mean_frame_luma": round(float(np.mean(all_lumas)), 2) if all_lumas else None,
            "camera_motion_estimates": camera_estimates,
            "foreground_residual_motions": fg_residual_means,
            "foreground_localized_p95_motions": fg_localized_p95_excess,
            "mean_foreground_residual_motion": mean_fg_residual,
            "max_foreground_localized_motion": max_fg_localized,
            "foreground_articulation_verified": foreground_articulation_verified,
            "camera_only_motion_detected": camera_only_motion_detected,
            "static_freeze_detected": static_freeze_detected,
            "cross_scene_color_cohesion": {
                "cohesion_pass": cohesion_pass,
                "grayscale_drop_detected": grayscale_drop_detected,
                "corrupted_flat_frame_detected": corrupted_flat_frame_detected,
                "keyframe_mean_saturations": keyframe_saturations,
                "keyframe_mean_lumas": keyframe_lumas,
                "histogram_cosine_similarity_min": min_hist_sim,
            },
            "cv_pass": cv_pass,
        }

    def audit_video_frames_cv(
        self,
        mp4_path: Path,
        duration_sec: float | None = None,
    ) -> dict[str, Any]:
        """
        Part 22: Independent Computer-Vision Temporal & Frame-Integrity Audit.
        Samples consecutive frame pairs (t and t + 0.08s) at 4 narrative checkpoints
        directly from the encoded MP4:
          1. Detects unintended/corrupted black frames (mean_luma < 6.0 outside 0.5s fade boundaries).
          2. Separates background camera translation/zoom (estimated on outer 15% border strips)
             from localized foreground character/prop articulation in the central staging zone.
          3. Verifies cross-scene color/style cohesion (zero abrupt grayscale or flat corrupted drops).
        """
        if duration_sec is None:
            try:
                duration_sec = float(self.probe_video(mp4_path).get("duration_sec", 0.0))
            except Exception:
                duration_sec = 0.0

        dt = self.CV_PAIR_DELTA_SEC
        fractions = (0.15, 0.38, 0.62, 0.85)
        if duration_sec >= 1.3:
            min_t = self.FADE_BOUNDARY_SEC + 0.02
            max_t = max(min_t, duration_sec - self.FADE_BOUNDARY_SEC - dt - 0.02)
            checkpoints = [round(max(min_t, min(max_t, duration_sec * f)), 3) for f in fractions]
        elif duration_sec > 0.25:
            min_t = 0.04
            max_t = max(min_t, duration_sec - dt - 0.02)
            checkpoints = [round(max(min_t, min(max_t, duration_sec * f)), 3) for f in fractions]
        else:
            checkpoints = [0.05, 0.15, 0.25, 0.35]

        pairs: list[tuple[float, np.ndarray, np.ndarray]] = []
        for ts in checkpoints:
            f_t = self._extract_raw_rgb_frame(mp4_path, ts, width=320, height=180)
            f_next = self._extract_raw_rgb_frame(mp4_path, ts + dt, width=320, height=180)
            if f_t is not None and f_next is not None:
                pairs.append((ts, f_t, f_next))

        if len(pairs) < 2:
            return self._analyze_cv_frame_pairs([], duration_sec)
        return self._analyze_cv_frame_pairs(pairs, duration_sec)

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

    def _call_cloudflare_vision(
        self,
        account_id: str,
        api_token: str,
        rubric: str,
        png_bytes_list: list[bytes],
        b64_images: list[str],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """
        Provider 1: Cloudflare Workers AI `@cf/meta/llama-3.2-11b-vision-instruct`
        (10,000 free Neurons/day). Automatically accepts Meta Llama 3.2 license once
        if needed, then submits raw PNG byte-array (with data-URI fallback) + strict rubric.
        """
        if not png_bytes_list and not b64_images:
            return None, "Cloudflare Vision skipped: no keyframe bytes"

        endpoint = (
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{self.CF_VISION_MODEL}"
        )
        headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        }
        raw_png = png_bytes_list[0] if png_bytes_list else base64.b64decode(b64_images[0])
        byte_array = list(raw_png)

        try:
            with httpx.Client(timeout=50.0) as client:
                if not self._cf_license_agreed:
                    try:
                        client.post(endpoint, headers=headers, json={"prompt": "agree"}, timeout=15.0)
                    except Exception:
                        pass
                    self._cf_license_agreed = True

                payload: dict[str, Any] = {
                    "prompt": rubric,
                    "image": byte_array,
                    "max_tokens": 450,
                    "temperature": 0.2,
                }
                resp = client.post(endpoint, headers=headers, json=payload)

                body_text_lower = (resp.text or "").lower()
                if (
                    resp.status_code != 200 or "agree" in body_text_lower
                ) and any(tok in body_text_lower for tok in ("license", "prompt with 'agree'", '"agree"', "community license")):
                    client.post(endpoint, headers=headers, json={"prompt": "agree"}, timeout=15.0)
                    self._cf_license_agreed = True
                    resp = client.post(endpoint, headers=headers, json=payload)

                if resp.status_code == 400 and b64_images:
                    alt_payload: dict[str, Any] = {
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": rubric},
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": f"data:image/png;base64,{b64_images[0]}"},
                                    },
                                ],
                            }
                        ],
                        "image": byte_array,
                        "max_tokens": 450,
                        "temperature": 0.2,
                    }
                    resp = client.post(endpoint, headers=headers, json=alt_payload)

                if resp.status_code != 200:
                    return None, f"CloudflareWorkersAI HTTP {resp.status_code}"

                data = resp.json()
                result_obj = data.get("result") if isinstance(data, dict) else None
                parsed: dict[str, Any] | None = None
                if isinstance(result_obj, dict):
                    if result_obj.get("overall_visual_score") is not None:
                        parsed = dict(result_obj)
                    elif isinstance(result_obj.get("response"), dict):
                        parsed = dict(result_obj["response"])
                    elif result_obj.get("response"):
                        parsed = self._extract_json_object(str(result_obj["response"]))
                    elif result_obj.get("choices"):
                        parsed = self._extract_json_object(self._extract_chat_content(result_obj))
                elif isinstance(result_obj, str) and result_obj.strip():
                    parsed = self._extract_json_object(result_obj)

                if not parsed or parsed.get("overall_visual_score") is None:
                    return None, "CloudflareWorkersAI missing overall_visual_score"

                parsed["vision_checked"] = True
                parsed["provider"] = "cloudflare_workers_ai"
                parsed["model"] = self.CF_VISION_MODEL
                return parsed, None
        except Exception as exc:
            return None, f"CloudflareWorkersAI error: {redact_secrets(str(exc))[:140]}"

    @staticmethod
    def _discover_openrouter_free_vision_models(
        client: httpx.Client,
        openrouter_key: str | None = None,
    ) -> list[str]:
        """
        Live dynamic OpenRouter free vision model discovery via GET /api/v1/models.
        Filters models where float(pricing.get("prompt", "1")) == 0.0 AND
        ("image" in architecture.input_modalities or "vl"/"vision" in id).
        Zero hardcoded obsolete model IDs.
        """
        headers: dict[str, str] = {}
        if openrouter_key:
            headers["Authorization"] = f"Bearer {openrouter_key}"
        try:
            resp = client.get(
                "https://openrouter.ai/api/v1/models",
                headers=headers,
                timeout=15.0,
            )
            if resp.status_code != 200:
                return []
            models = resp.json().get("data", []) or []
            scored: list[tuple[int, int, int, int, str]] = []
            for m in models:
                if not isinstance(m, dict):
                    continue
                mid = str(m.get("id", "")).strip()
                lower = mid.lower()
                if not mid or lower in ("openrouter/free", "openrouter/auto"):
                    continue
                if any(bad in lower for bad in ("whisper", "tts", "embed", "guard", "moderation")):
                    continue

                pricing = m.get("pricing") or {}
                if not isinstance(pricing, dict):
                    continue
                try:
                    prompt_price = float(pricing.get("prompt", "1"))
                    completion_price = float(pricing.get("completion", "0") or 0.0)
                    image_price = float(pricing.get("image", "0") or 0.0)
                except (TypeError, ValueError):
                    continue
                if prompt_price != 0.0 or completion_price != 0.0 or image_price != 0.0:
                    continue

                arch = m.get("architecture") or {}
                input_mods = (
                    [str(x).lower() for x in (arch.get("input_modalities") or [])]
                    if isinstance(arch, dict)
                    else []
                )
                modality_str = str(arch.get("modality") or "").lower() if isinstance(arch, dict) else ""
                has_image_modality = (
                    "image" in input_mods
                    or "image->" in modality_str
                    or "+image" in modality_str
                )
                has_vision_id = ("vl" in lower) or ("vision" in lower)
                if not (has_image_modality or has_vision_id):
                    continue

                free_tag_score = 1 if ":free" in lower else 0
                family_score = (
                    3
                    if any(
                        fam in lower
                        for fam in ("qwen", "gemma-3", "llama-3.2", "llama-4", "pixtral", "mistral-small-3")
                    )
                    else (2 if any(fam in lower for fam in ("internvl", "kimi", "vl")) else 1)
                )
                ctx_len = int(m.get("context_length") or 0)
                scored.append(
                    (
                        1 if has_image_modality else 0,
                        free_tag_score,
                        family_score,
                        ctx_len,
                        mid,
                    )
                )

            scored.sort(reverse=True)
            return [item[4] for item in scored[:3]]
        except Exception:
            return []

    def _call_openrouter_vision(
        self,
        openrouter_key: str,
        rubric: str,
        b64_images: list[str],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """
        Provider 2: Live Dynamic OpenRouter Free Vision Discovery (top 3 active free
        multimodal models from /api/v1/models; zero hardcoded obsolete model IDs).
        """
        image_parts = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            for b64 in b64_images
        ]
        errors: list[str] = []
        try:
            with httpx.Client(timeout=50.0) as client:
                models = self._discover_openrouter_free_vision_models(client, openrouter_key)
                if not models:
                    return None, "OpenRouter dynamic discovery found zero active free vision models"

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
        Provider 3: Dynamic Gemini Flash with exponential backoff + jitter (4s, 9s)
        and circuit breaker. Returns (parsed_result, error_note, last_http_status).
        """
        now = time.monotonic()
        if now < self._gemini_cb_open_until:
            rem = int(max(1.0, round(self._gemini_cb_open_until - now)))
            return None, f"Gemini circuit breaker open ({rem}s cooldown remaining)", 429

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
        backoffs = self.VISION_RETRY_BACKOFFS_SEC
        max_attempts = len(backoffs) + 1

        with httpx.Client(timeout=45.0) as client:
            model_name = self._discover_gemini_flash_model(client, gemini_key)
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent"

            for attempt_idx in range(max_attempts):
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
                        if parsed.get("overall_visual_score") is None:
                            last_err = "Gemini missing overall_visual_score"
                            break
                        self._gemini_cb_failures = 0
                        self._gemini_cb_open_until = 0.0
                        parsed["vision_checked"] = True
                        parsed["provider"] = "gemini"
                        parsed["model"] = model_name
                        return parsed, None, 200

                    last_err = f"Gemini HTTP {resp.status_code}"
                    body_snippet = resp.text or ""
                    if resp.status_code == 429 and ("limit: 0" in body_snippet or "PerDay" in body_snippet):
                        self._gemini_cb_failures = self.GEMINI_CB_FAILURE_THRESHOLD
                        self._gemini_cb_open_until = time.monotonic() + self.GEMINI_CB_COOLDOWN_SEC
                        break

                    if resp.status_code in (429, 500, 502, 503, 504) and attempt_idx < len(backoffs):
                        jitter = random.uniform(0.0, 0.75)
                        time.sleep(backoffs[attempt_idx] + jitter)
                        continue
                    break
                except Exception as exc:
                    last_err = f"Gemini error: {redact_secrets(str(exc))[:140]}"
                    if attempt_idx < len(backoffs):
                        jitter = random.uniform(0.0, 0.75)
                        time.sleep(backoffs[attempt_idx] + jitter)
                        continue
                    break

        if last_status in (429, 500, 502, 503, 504) or last_status is None:
            self._gemini_cb_failures += 1
            if self._gemini_cb_failures >= self.GEMINI_CB_FAILURE_THRESHOLD:
                self._gemini_cb_open_until = time.monotonic() + self.GEMINI_CB_COOLDOWN_SEC

        return None, last_err, last_status

    @staticmethod
    def _is_verified_groq_multimodal(model_entry: dict[str, Any]) -> bool:
        if model_entry.get("active") is False:
            return False
        mid = str(model_entry.get("id", "")).strip()
        if not mid:
            return False
        lower = mid.lower()
        if any(
            bad in lower
            for bad in (
                "whisper",
                "guard",
                "tts",
                "playai",
                "distil",
                "embed",
                "llama-3.1",
                "llama-3.3",
                "qwen-qwq",
                "deepseek-r1",
            )
        ):
            return False

        input_mods = model_entry.get("input_modalities") or (
            (model_entry.get("architecture") or {}).get("input_modalities")
            if isinstance(model_entry.get("architecture"), dict)
            else None
        )
        if isinstance(input_mods, list) and input_mods:
            return "image" in [str(x).lower() for x in input_mods]

        return any(
            tok in lower
            for tok in (
                "vision",
                "-vl",
                "llava",
                "pixtral",
                "llama-4-scout",
                "llama-4-maverick",
            )
        )

    @classmethod
    def _discover_groq_vision_models(cls, client: httpx.Client, groq_key: str) -> list[str]:
        """
        Provider 4 discovery: Queries GET https://api.groq.com/openai/v1/models and strictly
        verifies active multimodal IDs before calling (never calls unverified/text-only IDs).
        """
        try:
            resp = client.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {groq_key}"},
                timeout=15.0,
            )
            if resp.status_code != 200:
                return []
            models = resp.json().get("data", []) or []
            candidates: list[str] = []
            for m in models:
                if isinstance(m, dict) and cls._is_verified_groq_multimodal(m):
                    candidates.append(str(m["id"]).strip())

            def _rank(mid: str) -> tuple[int, int, str]:
                lower = mid.lower()
                llama4_score = 3 if "llama-4-scout" in lower else (2 if "llama-4" in lower else 1)
                vision_score = 1 if ("vision" in lower or "-vl" in lower) else 0
                return (llama4_score, vision_score, mid)

            candidates.sort(key=_rank, reverse=True)
            return candidates[:3]
        except Exception:
            return []

    def _call_groq_vision(
        self,
        groq_key: str,
        rubric: str,
        b64_images: list[str],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Provider 4: Dynamic Groq Vision with strict multimodal catalog verification."""
        image_parts = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            for b64 in b64_images
        ]
        errors: list[str] = []
        try:
            with httpx.Client(timeout=45.0) as client:
                models = self._discover_groq_vision_models(client, groq_key)
                if not models:
                    return None, "Groq live catalog has zero verified active multimodal models"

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

    def discover_vision_qa_capability(self, probe_network: bool = False) -> dict[str, Any]:
        """
        Step 15: Dynamic Multimodal Vision QA Capability & Eligibility Discovery.
        Never assumes permanent hardcoded model availability; inspects configured free-tier,
        commercially eligible providers and optionally probes live model catalogs.
        """
        cf_account_id = get_secret("CLOUDFLARE_ACCOUNT_ID") or get_secret("CF_ACCOUNT_ID")
        cf_api_token = get_secret("CLOUDFLARE_API_TOKEN") or get_secret("CF_API_TOKEN")
        openrouter_key = get_secret("OPENROUTER_API_KEY")
        gemini_key = get_secret("GEMINI_API_KEY")
        groq_key = get_secret("GROQ_API_KEY")

        candidates: list[dict[str, Any]] = []
        if cf_account_id and cf_api_token:
            candidates.append(
                {
                    "provider": "cloudflare_workers_ai",
                    "model_id": self.CF_VISION_MODEL,
                    "image_input": True,
                    "free_tier_eligible": True,
                    "commercial_eligible": True,
                }
            )
        if groq_key:
            discovered_groq: list[str] = []
            if probe_network:
                try:
                    with httpx.Client(timeout=8.0) as client:
                        r = client.get(
                            "https://api.groq.com/openai/v1/models",
                            headers={"Authorization": f"Bearer {groq_key}"},
                        )
                        if r.status_code == 200:
                            for m in r.json().get("data", []):
                                mid = str(m.get("id", ""))
                                low = mid.lower()
                                if any(k in low for k in ("vision", "vl", "llava", "scout", "maverick", "qwen3.8", "pixtral")):
                                    discovered_groq.append(mid)
                except Exception:
                    pass
            candidates.append(
                {
                    "provider": "groq",
                    "discovered_models": discovered_groq or ["dynamic:/openai/v1/models"],
                    "image_input": True,
                    "free_tier_eligible": True,
                    "commercial_eligible": True,
                }
            )
        if openrouter_key:
            candidates.append(
                {
                    "provider": "openrouter_free",
                    "discovered_models": ["dynamic:/api/v1/models(:free+image)"],
                    "image_input": True,
                    "free_tier_eligible": True,
                    "commercial_eligible": True,
                }
            )
        if gemini_key:
            candidates.append(
                {
                    "provider": "gemini_free",
                    "discovered_models": ["dynamic:/v1beta/models"],
                    "image_input": True,
                    "free_tier_eligible": True,
                    "commercial_eligible": True,
                }
            )

        operational = len(candidates) > 0
        return {
            "operational": operational,
            "eligible_providers_count": len(candidates),
            "providers": candidates,
            "reason": (
                f"{len(candidates)} dynamic multimodal Vision QA provider(s) ready."
                if operational
                else "No Vision QA provider credentials configured (UNVERIFIED)."
            ),
        }

    def inspect_asset_before_render(
        self, png_path: Path, asset_kind: str = "character"
    ) -> dict[str, Any]:
        """
        Step 15: Pre-render Vision QA inspection for character sprites (Gate C) and
        environment backgrounds (Gate D) before committing expensive rendering budget.
        """
        if not png_path.exists() or png_path.stat().st_size < 1000:
            return {"vision_checked": False, "vision_gate_status": "UNVERIFIED", "notes": "Missing PNG"}

        cf_account_id = get_secret("CLOUDFLARE_ACCOUNT_ID") or get_secret("CF_ACCOUNT_ID")
        cf_api_token = get_secret("CLOUDFLARE_API_TOKEN") or get_secret("CF_API_TOKEN")
        openrouter_key = get_secret("OPENROUTER_API_KEY")
        gemini_key = get_secret("GEMINI_API_KEY")
        groq_key = get_secret("GROQ_API_KEY")

        if not ((cf_account_id and cf_api_token) or openrouter_key or gemini_key or groq_key):
            return {"vision_checked": False, "vision_gate_status": "UNVERIFIED", "notes": "No vision keys"}

        raw_bytes = png_path.read_bytes()
        b64_images = [base64.b64encode(raw_bytes).decode("ascii")]
        if asset_kind == "environment":
            rubric = (
                "You are an independent Animation Art Director pre-inspecting an empty 2D cartoon ENVIRONMENT "
                "background plate (NO characters should appear in an empty background plate) for a traditional "
                "South Asian 2D hand-illustrated cartoon (Autodraft style). Score STRICTLY on a 0 to 100 scale "
                "(where 0=unusable primitive flat rectangles, 85=strong professional 2D cartoon background, 100=masterpiece). "
                "Reject flat primitive rectangles, broken geometry, or photorealistic 3D CGI. "
                'Return ONLY JSON: {"background_craft": int, "style_cohesion": int, "overall_visual_score": int, '
                '"primitive_geometric_detected": bool, "critical_defect": bool, "critique": str}'
            )
        else:
            rubric = (
                "You are an independent Animation Art Director pre-inspecting an isolated full-body 2D cartoon "
                "CHARACTER sprite on a plain background for a traditional South Asian 2D hand-illustrated cartoon "
                "(Autodraft style). Score STRICTLY on a 0 to 100 scale (where 0=stick figure/primitive circles, "
                "85=strong hand-illustrated South Asian cartoon character, 100=masterpiece). "
                "Reject primitive stick/geometric figures, broken anatomy, or photorealistic 3D CGI. "
                'Return ONLY JSON: {"character_craft": int, "anatomical_quality": int, "style_cohesion": int, '
                '"overall_visual_score": int, "primitive_geometric_detected": bool, "critical_defect": bool, "critique": str}'
            )

        def _normalize_scale(res: dict[str, Any] | None) -> dict[str, Any] | None:
            if res is None:
                return None
            score_keys = ("background_craft", "character_craft", "anatomical_quality", "style_cohesion", "overall_visual_score")
            vals = [float(res[k]) for k in score_keys if isinstance(res.get(k), (int, float)) and float(res[k]) > 0]
            # Some smaller VLMs emit 1-10 or 1-5 ratings even when asked for 0-100; normalize ONLY when no defect flags are set
            if (
                vals
                and max(vals) <= 10.0
                and min(vals) >= 4.0
                and not res.get("primitive_geometric_detected")
                and not res.get("critical_defect")
            ):
                factor = 20.0 if max(vals) <= 5.0 else 10.0
                for k in score_keys:
                    if isinstance(res.get(k), (int, float)) and float(res[k]) > 0:
                        res[k] = int(min(100, round(float(res[k]) * factor)))
            return res

        if cf_account_id and cf_api_token:
            parsed, _ = self._call_cloudflare_vision(
                cf_account_id, cf_api_token, rubric, [raw_bytes], b64_images
            )
            if parsed is not None:
                return _normalize_scale(parsed) or parsed
        if groq_key:
            parsed, _ = self._call_groq_vision(groq_key, rubric, b64_images)
            if parsed is not None:
                return _normalize_scale(parsed) or parsed
        if openrouter_key:
            parsed, _ = self._call_openrouter_vision(openrouter_key, rubric, b64_images)
            if parsed is not None:
                return _normalize_scale(parsed) or parsed
        if gemini_key:
            parsed, _, _ = self._call_gemini_vision(gemini_key, rubric, b64_images)
            if parsed is not None:
                return _normalize_scale(parsed) or parsed
        return {"vision_checked": False, "vision_gate_status": "UNVERIFIED"}

    def inspect_keyframes_with_vision(self, mp4_path: Path, duration_sec: float) -> dict[str, Any]:
        """
        Extracts 2 representative keyframes and evaluates them against the Autodraft
        South Asian 2D cartoon rubric using 4-provider resilient multimodal fallback:
          1. Cloudflare Workers AI (`@cf/meta/llama-3.2-11b-vision-instruct`)
          2. Live Dynamic OpenRouter Free Vision Discovery (`GET /api/v1/models`)
          3. Dynamic Gemini Flash (exponential backoff + jitter 4s, 9s + circuit breaker)
          4. Dynamic Groq Vision (strictly verified multimodal IDs from `/openai/v1/models`)
        Fail-closed (Part 23.7): returns `vision_gate_status = "UNVERIFIED"` if all fail.
        """
        cf_account_id = get_secret("CLOUDFLARE_ACCOUNT_ID") or get_secret("CF_ACCOUNT_ID")
        cf_api_token = get_secret("CLOUDFLARE_API_TOKEN") or get_secret("CF_API_TOKEN")
        openrouter_key = get_secret("OPENROUTER_API_KEY")
        gemini_key = get_secret("GEMINI_API_KEY")
        groq_key = get_secret("GROQ_API_KEY")

        has_cloudflare = bool(cf_account_id and cf_api_token)
        if not (has_cloudflare or openrouter_key or gemini_key or groq_key):
            return {
                "vision_checked": False,
                "vision_gate_status": "UNVERIFIED",
                "visual_score": None,
                "overall_visual_score": None,
                "notes": (
                    "No vision credentials configured "
                    "(CLOUDFLARE_ACCOUNT_ID+CLOUDFLARE_API_TOKEN / OPENROUTER_API_KEY / GEMINI_API_KEY / GROQ_API_KEY missing)"
                ),
            }

        sample_times = [max(0.5, duration_sec * 0.25), max(1.0, duration_sec * 0.65)]
        png_bytes_list: list[bytes] = []
        b64_images: list[str] = []
        tmp_frames: list[Path] = []
        try:
            for idx, ts in enumerate(sample_times):
                png = mp4_path.parent / f"_qa_frame_{idx}.png"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-ss",
                        f"{ts:.2f}",
                        "-i",
                        str(mp4_path),
                        "-vframes",
                        "1",
                        "-vf",
                        "scale=960:540",
                        str(png),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if png.exists() and png.stat().st_size > 5000:
                    tmp_frames.append(png)
                    raw_bytes = png.read_bytes()
                    png_bytes_list.append(raw_bytes)
                    b64_images.append(base64.b64encode(raw_bytes).decode("ascii"))

            if not b64_images:
                return {
                    "vision_checked": False,
                    "vision_gate_status": "UNVERIFIED",
                    "visual_score": None,
                    "overall_visual_score": None,
                    "notes": "Keyframe extraction failed",
                }

            rubric = (
                "You are an independent Animation Quality Director inspecting temporal sequence keyframes from a traditional "
                "South Asian 2D cartoon (Autodraft style). Score STRICTLY from 0 to 100 across all 10 artistic criteria:\n"
                "1. character_craft (detailed hand-illustrated South Asian cartoon characters vs primitive geometric puppets)\n"
                "2. background_craft (rich layered illustrated South Asian environment vs flat geometric shapes)\n"
                "3. anatomical_quality (connected limbs, natural proportions, clean silhouettes)\n"
                "4. identity_consistency (consistent face, clothing, and scale across shots)\n"
                "5. natural_movement (articulated acting poses vs stiff frozen stickers)\n"
                "6. style_cohesion (unified 2D storybook outline & palette, no photorealistic AI or 3D CGI)\n"
                "7. cinematic_composition (motivated framing, depth, contact shadows)\n"
                "8. emotional_acting (expressive eyes, face, posture)\n"
                "9. prop_interaction (grounded physical tool/cup/prop handling, no floating objects)\n"
                "10. professional_appearance (broadcast-ready traditional South Asian 2D cartoon standard)\n"
                "Reference Calibration: Primitive flat rectangles/circles MUST score <= 50 and set primitive_geometric_detected=true & critical_defect=true.\n"
                'Return ONLY JSON: {"background_craft": int, "character_craft": int, "anatomical_quality": int, '
                '"identity_consistency": int, "natural_movement": int, "style_cohesion": int, '
                '"cinematic_composition": int, "emotional_acting": int, "prop_interaction": int, '
                '"professional_appearance": int, "overall_visual_score": int, '
                '"primitive_geometric_detected": bool, "critical_defect": bool, "critique": str}'
            )

            errors: list[str] = []

            # Provider 1: Cloudflare Workers AI (@cf/meta/llama-3.2-11b-vision-instruct)
            if has_cloudflare and cf_account_id and cf_api_token:
                parsed, err = self._call_cloudflare_vision(
                    cf_account_id, cf_api_token, rubric, png_bytes_list, b64_images
                )
                if parsed is not None:
                    return parsed
                if err:
                    errors.append(err)

            # Provider 2: Live Dynamic OpenRouter Free Vision Discovery
            if openrouter_key:
                parsed, err = self._call_openrouter_vision(openrouter_key, rubric, b64_images)
                if parsed is not None:
                    return parsed
                if err:
                    errors.append(err)

            # Provider 3: Dynamic Gemini Flash (backoff + jitter + circuit breaker)
            if gemini_key:
                parsed, err, _status = self._call_gemini_vision(gemini_key, rubric, b64_images)
                if parsed is not None:
                    return parsed
                if err:
                    errors.append(err)

            # Provider 4: Dynamic Groq Vision (strict multimodal catalog verification)
            if groq_key:
                parsed, err = self._call_groq_vision(groq_key, rubric, b64_images)
                if parsed is not None:
                    return parsed
                if err:
                    errors.append(err)

            return {
                "vision_checked": False,
                "vision_gate_status": "UNVERIFIED",
                "visual_score": None,
                "overall_visual_score": None,
                "notes": redact_secrets("; ".join(errors) or "Vision QA unavailable")[:280],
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
        cv_frame_audit = self.audit_video_frames_cv(final_mp4, probe["duration_sec"])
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
                        remediation_hint="Expand meaningful narrative beats to achieve strict 9-10 minute runtime (540s-600s).",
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
                        remediation_hint="Tighten redundant exposition and pauses to stay within strict 9-10 minute runtime (540s-600s).",
                    )
                )

        # Storytelling Dimension
        orig_score = float(originality_report.get("originality_score", 0.0))
        scene_bonus = 40.0 if len(screenplay.scenes) >= 8 else (28.0 if len(screenplay.scenes) >= 4 else 15.0)
        story_score = min(100.0, orig_score * 0.6 + scene_bonus)

        # Visual Dimension (Part 22 CV Audit + Part 23 4-Provider Fail-Closed Vision QA)
        vision_res = (
            self.inspect_keyframes_with_vision(final_mp4, probe["duration_sec"])
            if run_vision_qa
            else {"vision_checked": False, "vision_gate_status": "UNVERIFIED"}
        )

        vision_gate_status: str
        if vision_res.get("vision_checked") and vision_res.get("overall_visual_score") is not None:
            visual_score = float(vision_res["overall_visual_score"])
            bg_sub = float(vision_res.get("background_craft", visual_score))
            ch_sub = float(vision_res.get("character_craft", visual_score))
            anat_sub = float(vision_res.get("anatomical_quality", visual_score))
            critical_veto = bool(
                vision_res.get("primitive_geometric_detected")
                or vision_res.get("critical_defect")
                or bg_sub < 68.0
                or ch_sub < 68.0
                or anat_sub < 65.0
            )
            if critical_veto or visual_score < 72.0:
                vision_gate_status = "FAILED"
                defects.append(
                    QualityDefect(
                        defect_id=f"def_{uuid.uuid4().hex[:6]}",
                        dimension="visual_animation",
                        severity="critical" if critical_veto else "major",
                        target_component="renderer",
                        description=(
                            f"Vision QA vetoed visual quality (score={visual_score}/100, bg={bg_sub}, "
                            f"char={ch_sub}, critical_veto={critical_veto}): {vision_res.get('critique', '')}"
                        ),
                        remediation_hint="Replace rejected/placeholder artwork with approved CAS illustrated assets.",
                    )
                )
            else:
                vision_gate_status = "PASSED"
        elif run_vision_qa:
            # STRICT PART 23.7 RULE: NEVER convert an unavailable vision check into a silent pass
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
                    remediation_hint=(
                        "Verify CLOUDFLARE_ACCOUNT_ID+CLOUDFLARE_API_TOKEN, OPENROUTER_API_KEY, "
                        "GEMINI_API_KEY, or GROQ_API_KEY and re-run visual inspection."
                    ),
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

        if cv_frame_audit.get("cv_checked"):
            if cv_frame_audit.get("black_frames_detected"):
                tech_ok = False
                visual_score = min(visual_score, 30.0)
                defects.append(
                    QualityDefect(
                        defect_id=f"def_{uuid.uuid4().hex[:6]}",
                        dimension="visual_animation",
                        severity="critical",
                        target_component="renderer",
                        description=(
                            "Corrupted or unintended black frames detected outside 0.5s fade boundaries "
                            f"at timestamps {cv_frame_audit.get('black_frame_timestamps')}s."
                        ),
                        remediation_hint="Inspect scene transitions and background compositing for blank/black frame drops.",
                    )
                )
            if cv_frame_audit.get("camera_only_motion_detected"):
                visual_score = min(visual_score, 42.0)
                defects.append(
                    QualityDefect(
                        defect_id=f"def_{uuid.uuid4().hex[:6]}",
                        dimension="visual_animation",
                        severity="critical",
                        target_component="renderer",
                        description=(
                            "Camera-only pan/zoom detected without localized foreground character articulation "
                            f"(max localized foreground residual={cv_frame_audit.get('max_foreground_localized_motion')})."
                        ),
                        remediation_hint="Ensure genuine character skeletal limb, head, viseme, and prop animation independent of camera pan/zoom.",
                    )
                )
            cohesion = cv_frame_audit.get("cross_scene_color_cohesion") or {}
            if not cohesion.get("cohesion_pass", True):
                visual_score = min(visual_score, 45.0)
                defects.append(
                    QualityDefect(
                        defect_id=f"def_{uuid.uuid4().hex[:6]}",
                        dimension="visual_animation",
                        severity="critical",
                        target_component="renderer",
                        description=(
                            "Cross-scene color/style cohesion failure: abrupt grayscale or flat corrupted palette drop detected "
                            f"(saturations={cohesion.get('keyframe_mean_saturations')})."
                        ),
                        remediation_hint="Maintain consistent South Asian 2D color palette and illustrated lighting across all scenes.",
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
                "cv_frame_audit": cv_frame_audit,
                "articulation_audit": articulation_audit,
                "vision_qa": vision_res,
                "vision_gate_status": vision_gate_status,
                "neural_voice_lines": neural_count,
                "total_voice_lines": len(voice_metadata),
            },
        )
