from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from schemas.production import Screenplay


def _fmt_srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


class VideoEditorAndPackager:
    """
    Professional shot assembly, SRT subtitle generation, and Section 28
    Final Video Delivery Package builder.
    """

    def assemble_final_mp4(self, scene_mp4s: list[Path], final_mp4: Path) -> Path:
        if not scene_mp4s:
            raise ValueError("Cannot assemble Final_Video.mp4 with zero rendered scenes.")
        final_mp4.parent.mkdir(parents=True, exist_ok=True)
        concat_list = final_mp4.with_suffix(".concat.txt")
        lines = [f"file '{p.resolve().as_posix()}'" for p in scene_mp4s]
        concat_list.write_text("\n".join(lines), encoding="utf-8")

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0",
                "-i", str(concat_list),
                "-c", "copy",
                "-movflags", "+faststart",
                str(final_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        concat_list.unlink(missing_ok=True)
        return final_mp4

    def write_delivery_package(
        self,
        out_dir: Path,
        screenplay: Screenplay,
        quality_report: dict[str, Any],
        originality_report: dict[str, Any],
        resource_report: dict[str, Any],
    ) -> dict[str, str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}

        # Original Story & Dialogue Script
        story_lines = [f"# {screenplay.title}\n", f"Moral: {screenplay.moral}\n", screenplay.synopsis, "\n"]
        dialogue_lines = []
        srt_ur: list[str] = []
        srt_hi: list[str] = []
        cursor = 0.0
        srt_idx = 1

        for scene in screenplay.scenes:
            story_lines.append(f"\n## Scene {scene.scene_number}: {scene.location}")
            local_t = cursor + 0.4
            for ln in scene.dialogue:
                story_lines.append(f"{ln.speaker_name}: {ln.text_roman}")
                dialogue_lines.append(f"[{scene.scene_id}] {ln.speaker_name} ({ln.emotion.value}): {ln.text_roman}")
                dur = ln.duration_sec or 2.5
                t0 = _fmt_srt_time(local_t)
                t1 = _fmt_srt_time(local_t + dur)
                srt_ur.append(f"{srt_idx}\n{t0} --> {t1}\n{ln.text_urdu or ln.text_roman}\n")
                srt_hi.append(f"{srt_idx}\n{t0} --> {t1}\n{ln.text_hindi or ln.text_roman}\n")
                srt_idx += 1
                local_t += dur + ln.pause_after_sec
            cursor += scene.shot_duration_sec

        def _save(name: str, content: str) -> None:
            p = out_dir / name
            p.write_text(content, encoding="utf-8")
            files[name] = str(p)

        _save("Original_Story.txt", "\n".join(story_lines))
        _save("Dialogue_Script.txt", "\n".join(dialogue_lines))
        _save("Screenplay.json", screenplay.model_dump_json(indent=2))
        _save("Storyboard.json", json.dumps([s.model_dump(mode="json") for s in screenplay.scenes], indent=2))
        _save("Character_Bible.json", json.dumps([c.model_dump(mode="json") for c in screenplay.characters], indent=2))
        _save("Subtitles_Urdu.srt", "\n".join(srt_ur))
        _save("Subtitles_Hindi.srt", "\n".join(srt_hi))
        _save("YouTube_Title.txt", f"{screenplay.title} | Urdu Hindi Moral Cartoon Story | SAN Storyland")
        _save(
            "YouTube_Description.txt",
            f"{screenplay.title}\n\n{screenplay.synopsis}\n\nMoral: {screenplay.moral}\n\n"
            "Produced autonomously by SAN Storyland Autonomous Animation Intelligence OS V9.1.",
        )
        _save("YouTube_Tags.txt", "urdu cartoon, hindi moral story, village cartoon, autodraft style, animated story")
        _save("Quality_Report.json", json.dumps(quality_report, indent=2))
        _save("Originality_Report.json", json.dumps(originality_report, indent=2))
        _save(
            "Licence_Report.json",
            json.dumps(
                {
                    "source_license": "Apache-2.0",
                    "animation_assets": "Original procedural 2D vector characters & environments",
                    "tts_license": "Apache-2.0 (Kokoro-82M / Indic Parler-TTS)",
                    "music_license": "Original procedural composition (100% royalty-free)",
                    "third_party_copyrighted_assets": 0,
                },
                indent=2,
            ),
        )
        _save("Resource_Report.json", json.dumps(resource_report, indent=2))
        _save(
            "Production_Report.json",
            json.dumps(
                {
                    "job_id": screenplay.job_id,
                    "title": screenplay.title,
                    "scene_count": len(screenplay.scenes),
                    "word_count": screenplay.word_count,
                    "estimated_duration_sec": screenplay.estimated_duration_sec,
                    "youtube_auto_publish": False,
                },
                indent=2,
            ),
        )
        return files
