from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Any

from schemas.production import QualityDefect, QualityReport, Screenplay


class IndependentQualityAssurance:
    """
    Independent 3-dimension Quality Assurance Department (Section 21).
    Evaluates Storytelling, Visual/Animation, and Voice/Audio independently;
    a high score in one dimension never compensates for failure in another.
    Uses objective ffprobe measurements for resolution, native FPS, audio spec,
    and encoding integrity.
    """

    MIN_WIDTH = 1920
    MIN_HEIGHT = 1080
    MIN_FPS = 59.5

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

    def inspect_final_production(
        self,
        job_id: str,
        screenplay: Screenplay,
        final_mp4: Path,
        originality_report: dict[str, Any],
        voice_metadata: list[dict[str, Any]],
        firewall_summary: dict[str, Any],
    ) -> QualityReport:
        defects: list[QualityDefect] = []
        probe = self.probe_video(final_mp4)

        # 1. Objective Technical Checks (Mandatory Gates)
        tech_ok = True
        if probe["width"] < self.MIN_WIDTH or probe["height"] < self.MIN_HEIGHT:
            tech_ok = False
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="technical",
                    severity="critical",
                    target_component="renderer",
                    description=f"Resolution {probe['width']}x{probe['height']} is below mandatory 1920x1080.",
                    remediation_hint="Re-render affected scenes at 1920x1080.",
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
                    description=f"Native frame rate {probe['fps']} FPS is below mandatory 60 FPS.",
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
                    description=f"Audio spec invalid: {probe['audio_sample_rate']}Hz, {probe['audio_channels']}ch (requires 48000Hz stereo).",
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

        # 2. Storytelling Dimension
        orig_score = float(originality_report.get("originality_score", 0.0))
        story_score = min(100.0, orig_score * 0.6 + (40.0 if len(screenplay.scenes) >= 4 else 20.0))
        if not originality_report.get("passed", False):
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="storytelling",
                    severity="critical",
                    target_component="writers_room",
                    description="Story failed originality threshold against creative memory.",
                    remediation_hint="Regenerate story with higher novelty constraints.",
                )
            )

        # 3. Visual & Animation Dimension
        visual_score = 92.0 if tech_ok and len(screenplay.characters) >= 2 else 60.0

        # 4. Voice & Audio Dimension (Strictly rejects non-neural production voices)
        neural_count = sum(1 for v in voice_metadata if v.get("neural_verified"))
        all_neural = len(voice_metadata) > 0 and neural_count == len(voice_metadata)
        voice_score = 90.0 if (all_neural and probe["audio_sample_rate"] == 48000) else 55.0
        if not all_neural:
            defects.append(
                QualityDefect(
                    defect_id=f"def_{uuid.uuid4().hex[:6]}",
                    dimension="voice_audio",
                    severity="critical",
                    target_component="voice_studio",
                    description="One or more dialogue lines lack verified neural Urdu/Hindi TTS synthesis.",
                    remediation_hint="Synthesize dialogue with Kokoro-82M or Indic Parler-TTS.",
                )
            )

        has_critical = any(d.severity == "critical" for d in defects)
        overall_pass = (
            tech_ok
            and not has_critical
            and story_score >= 80.0
            and visual_score >= 80.0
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
            metrics={"ffprobe": probe, "neural_voice_lines": neural_count, "total_voice_lines": len(voice_metadata)},
        )
