from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cairo

from engines.camera.director import VirtualAnimationDirector
from engines.characters.studio import TraditionalCharacterStudio
from engines.environment.studio import SouthAsianEnvironmentStudio
from engines.food.engine import FoodAnimationEngine
from engines.rigging.skeleton import SkeletalAnimationEngine
from schemas.production import CharacterAppearance, SceneSpec, VisemeFrame


class Native60FPSVectorRenderer:
    """
    Native 1920x1080 @ 60/90/120 FPS traditional 2D vector animation renderer (Section 17 & 20).
    Renders every frame natively from skeletal rigs, facial visemes, living environments,
    and food animation — NEVER duplicates low-FPS frames.
    Supports content-addressed scene caching for incremental re-rendering.
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.env_studio = SouthAsianEnvironmentStudio()
        self.char_studio = TraditionalCharacterStudio()
        self.food_engine = FoodAnimationEngine()
        self.rig_engine = SkeletalAnimationEngine()
        self.camera = VirtualAnimationDirector()
        self.cache_dir = cache_dir

    @staticmethod
    def scene_cache_key(scene: SceneSpec, width: int, height: int, fps: int) -> str:
        payload = json.dumps(
            {"scene": scene.model_dump(mode="json"), "w": width, "h": height, "fps": fps},
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def render_scene(
        self,
        scene: SceneSpec,
        characters_by_id: dict[str, CharacterAppearance],
        viseme_timeline: list[VisemeFrame],
        master_audio_wav: Path,
        out_mp4: Path,
        width: int = 1920,
        height: int = 1080,
        fps: int = 60,
    ) -> dict[str, object]:
        if width < 1920 or height < 1080:
            raise ValueError("Resolution below 1920x1080 is strictly prohibited (Section 17).")
        if fps < 60:
            raise ValueError("Native frame rate below 60 FPS is strictly prohibited (Section 17).")

        cache_key = self.scene_cache_key(scene, width, height, fps)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cached = self.cache_dir / f"{scene.scene_id}_{cache_key}.mp4"
            if cached.exists() and cached.stat().st_size > 10_000:
                out_mp4.write_bytes(cached.read_bytes())
                return {"scene_id": scene.scene_id, "cache_hit": True, "path": str(out_mp4)}

        total_frames = max(fps * 2, int(round(scene.shot_duration_sec * fps)))

        # Index viseme frames by video frame index for O(1) lookup
        viseme_by_frame: dict[int, VisemeFrame] = {}
        for vf in viseme_timeline:
            f_idx = int(round(vf.time_sec * fps))
            viseme_by_frame[f_idx] = vf

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgra",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-i", str(master_audio_wav),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-r", str(fps),
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "48000",
            "-ac", "2",
            "-shortest",
            "-movflags", "+faststart",
            str(out_mp4),
        ]

        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        ctx = cairo.Context(surface)

        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None

        try:
            for f_idx in range(total_frames):
                t = f_idx / float(fps)
                progress = f_idx / float(max(1, total_frames - 1))
                active_vf = viseme_by_frame.get(f_idx)
                active_speaker = active_vf.speaker_id if active_vf else None
                speaker_x = (
                    scene.character_positions.get(active_speaker, (0.5, 0.78))[0]
                    if active_speaker
                    else None
                )

                cam = self.camera.evaluate(scene.camera_angle, progress, speaker_x)

                ctx.save()
                # Apply purposeful camera transform around frame center
                ctx.translate(width * 0.5, height * 0.5)
                ctx.scale(cam.zoom, cam.zoom)
                ctx.translate(-width * (0.5 + cam.pan_x), -height * (0.5 + cam.pan_y))

                # 1. Layered South Asian Illustrated Environment + Living Weather
                self.env_studio.draw_environment(
                    ctx, width, height, scene.environment_preset, scene.time_of_day, scene.weather, t
                )

                # 2. Dedicated Food & Cooking Animation Props
                for food_spec in scene.food_actions:
                    self.food_engine.draw_food_action(
                        ctx, food_spec, width * 0.64, height * 0.71, t, scale=1.05
                    )

                # 3. Animated 2D Skeletal Characters with IK & Strict Speaker-Locked Lip-Sync
                for c_idx, cid in enumerate(scene.characters):
                    char = characters_by_id.get(cid)
                    if not char:
                        continue
                    pos_x_norm, pos_y_norm = scene.character_positions.get(cid, (0.5, 0.78))
                    is_speaking = active_speaker == cid
                    vis = active_vf.viseme if (is_speaking and active_vf) else "REST"
                    jaw = active_vf.jaw_open if (is_speaking and active_vf) else 0.0
                    emo = scene.character_emotions.get(cid)
                    emo_str = emo.value if emo else "neutral"
                    action_str = scene.character_actions.get(cid, "talk_open")
                    facing = 1 if pos_x_norm <= 0.5 else -1

                    pose = self.rig_engine.evaluate_pose(
                        time_sec=t,
                        action=action_str,
                        emotion=emo_str,
                        is_speaking=is_speaking,
                        viseme=vis,
                        jaw_open=jaw,
                        facing=facing,
                        scale=1.15,
                        phase_offset=c_idx * 0.7,
                    )
                    self.char_studio.draw_character(
                        ctx, char, pose, width * pos_x_norm, height * (pos_y_norm - 0.12), base_scale=1.15
                    )

                ctx.restore()
                surface.flush()
                proc.stdin.write(surface.get_data())

            proc.stdin.close()
            stderr = proc.stderr.read() if proc.stderr else b""
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg scene encode failed: {stderr.decode('utf-8', errors='ignore')[-500:]}")
        finally:
            if proc.poll() is None:
                proc.kill()

        if self.cache_dir:
            cached = self.cache_dir / f"{scene.scene_id}_{cache_key}.mp4"
            cached.write_bytes(out_mp4.read_bytes())

        return {
            "scene_id": scene.scene_id,
            "cache_hit": False,
            "frames_rendered": total_frames,
            "fps": fps,
            "resolution": f"{width}x{height}",
            "path": str(out_mp4),
        }
