from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cairo

from engines.camera.director import VirtualAnimationDirector
from engines.characters.illustrated_character import IllustratedCharacterStudio
from engines.characters.studio import TraditionalCharacterStudio
from engines.compositing.compositor import SceneVisualCompositor
from engines.environment.illustrated_bg import IllustratedBackgroundGenerator
from engines.environment.studio import SouthAsianEnvironmentStudio
from engines.food.engine import FoodAnimationEngine
from engines.rigging.skeleton import SkeletalAnimationEngine
from schemas.production import CharacterAppearance, SceneSpec, VisemeFrame
from security.financial_firewall.firewall import ZeroCostFinancialFirewall


class Native60FPSVectorRenderer:
    """
    Native 1920x1080 @ 60/90/120 FPS traditional 2D hybrid illustrated + skeletal renderer.
    - Generates & caches high-detail 1920x1080 traditional South Asian illustrated backgrounds
      (via Cloudflare Workers AI FLUX.1-schnell, Apache-2.0, zero card) ONCE per scene
      for ~5-8x faster frame composition and genuine Autodraft-inspired storybook visuals.
    - Pre-generates & caches each character's FLUX-illustrated RGBA sprite ONCE per scene
      (falling back cleanly to TraditionalCharacterStudio when offline/in unit tests).
    - Integrates SceneVisualCompositor for perspective-aware depth scaling, ground contact
      and directional cast shadows, and unified scene lighting/color grading on every 60 FPS frame.
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        firewall: ZeroCostFinancialFirewall | None = None,
    ) -> None:
        self.env_studio = SouthAsianEnvironmentStudio()
        self.bg_gen = IllustratedBackgroundGenerator(firewall=firewall, cache_dir=cache_dir)
        self.char_studio = TraditionalCharacterStudio()
        self.illustrated_char_studio = IllustratedCharacterStudio(
            firewall=firewall, cache_dir=cache_dir
        )
        self.compositor = SceneVisualCompositor()
        self.food_engine = FoodAnimationEngine()
        self.rig_engine = SkeletalAnimationEngine()
        self.camera = VirtualAnimationDirector()
        self.cache_dir = cache_dir

    @staticmethod
    def scene_cache_key(scene: SceneSpec, width: int, height: int, fps: int) -> str:
        payload = json.dumps(
            {
                "scene": scene.model_dump(mode="json"),
                "w": width,
                "h": height,
                "fps": fps,
                "v": "9.1.3",
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def _prepare_static_bg_surface(
        self, scene: SceneSpec, width: int, height: int, job_id: str | None = None
    ) -> tuple[cairo.ImageSurface, bool]:
        """Returns (static 1920x1080 Cairo surface, is_ai_illustrated_bg)."""
        png = self.bg_gen.get_or_generate_background_png(
            location=scene.location,
            preset=scene.environment_preset,
            time_of_day=scene.time_of_day,
            weather=scene.weather,
            width=width,
            height=height,
            job_id=job_id,
        )
        if png is not None:
            return self.bg_gen.load_png_to_cairo_surface(png), True

        # Static fallback cached surface (rendered ONCE instead of 60x/sec)
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        bg_ctx = cairo.Context(surf)
        self.env_studio.draw_environment(
            bg_ctx, width, height, scene.environment_preset, scene.time_of_day, "clear", 0.0
        )
        return surf, False

    @staticmethod
    def _build_dialogue_windows(scene: SceneSpec) -> list[tuple[float, float, int, str]]:
        """
        Precomputes `(start_sec, end_sec, dialogue_idx, emotion_str)` windows
        for dynamic multi-shot cinematic camera evaluation.
        """
        if not scene.dialogue:
            return []
        windows: list[tuple[float, float, int, str]] = []
        cursor = 0.4
        fallback_slot = max(1.0, (scene.shot_duration_sec - 0.8) / float(len(scene.dialogue)))
        for idx, line in enumerate(scene.dialogue):
            dur = float(line.duration_sec) if line.duration_sec is not None else max(
                0.5, fallback_slot - float(line.pause_after_sec)
            )
            end_sec = cursor + dur + float(line.pause_after_sec)
            emo_val = line.emotion.value if hasattr(line.emotion, "value") else str(line.emotion)
            windows.append((cursor, end_sec, idx, emo_val))
            cursor = end_sec
        return windows

    @staticmethod
    def _resolve_active_dialogue(
        t_sec: float,
        windows: list[tuple[float, float, int, str]],
        fallback_emotion: str = "neutral",
    ) -> tuple[int, str]:
        for start_sec, end_sec, idx, emo_val in windows:
            if start_sec <= t_sec < end_sec:
                return idx, emo_val
        if windows and t_sec >= windows[-1][1]:
            return windows[-1][2], windows[-1][3]
        return 0, fallback_emotion

    def _evaluate_camera(
        self,
        scene: SceneSpec,
        progress: float,
        speaker_x: float | None,
        dialogue_idx: int,
        emotion: str,
        time_sec: float,
    ):
        eval_cinematic = getattr(self.camera, "evaluate_cinematic_shot", None)
        if callable(eval_cinematic):
            try:
                return eval_cinematic(
                    shot_type=scene.camera_angle,
                    scene_progress=progress,
                    speaker_x_norm=speaker_x,
                    dialogue_index=dialogue_idx,
                    emotion=emotion,
                    time_sec=time_sec,
                )
            except TypeError:
                pass
        return self.camera.evaluate(scene.camera_angle, progress, speaker_x)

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
        job_id: str | None = None,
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
                return {
                    "scene_id": scene.scene_id,
                    "cache_hit": True,
                    "used_illustrated_bg": False,
                    "used_illustrated_characters": False,
                    "path": str(out_mp4),
                }

        # 1. Pre-render/cache static 1920x1080 illustrated background ONCE per scene
        #    and analyze its ambient lighting & directional light vector.
        bg_surface, used_illustrated_bg = self._prepare_static_bg_surface(
            scene, width, height, job_id
        )
        self.compositor.analyze_background(bg_surface)

        # 2. Pre-generate/cache each character's FLUX-illustrated RGBA sprite ONCE per scene.
        illustrated_char_flags: dict[str, bool] = {}
        for cid in scene.characters:
            char = characters_by_id.get(cid)
            if not char:
                continue
            _, is_illustrated = self.illustrated_char_studio.prepare_character(char, job_id=job_id)
            illustrated_char_flags[cid] = is_illustrated
        used_illustrated_characters = any(illustrated_char_flags.values())

        # Sort characters back-to-front by ground-plane y_norm for proper depth ordering
        depth_sorted_chars: list[tuple[int, str]] = sorted(
            enumerate(scene.characters),
            key=lambda item: scene.character_positions.get(item[1], (0.5, 0.78))[1],
        )

        dialogue_windows = self._build_dialogue_windows(scene)
        total_frames = max(fps * 2, int(round(scene.shot_duration_sec * fps)))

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

        draw_char_fn = getattr(
            self.illustrated_char_studio,
            "draw_illustrated_character",
            self.illustrated_char_studio.draw_character,
        )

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
                speaker_emo = (
                    scene.character_emotions[active_speaker].value
                    if active_speaker and active_speaker in scene.character_emotions
                    else "neutral"
                )
                active_dialogue_idx, active_emotion = self._resolve_active_dialogue(
                    t, dialogue_windows, fallback_emotion=speaker_emo
                )

                cam = self._evaluate_camera(
                    scene=scene,
                    progress=progress,
                    speaker_x=speaker_x,
                    dialogue_idx=active_dialogue_idx,
                    emotion=active_emotion,
                    time_sec=t,
                )

                ctx.save()
                ctx.translate(width * 0.5, height * 0.5)
                ctx.scale(cam.zoom, cam.zoom)
                ctx.translate(-width * (0.5 + cam.pan_x), -height * (0.5 + cam.pan_y))

                # 1. Blit cached 1920x1080 illustrated background (<1ms!)
                ctx.set_source_surface(bg_surface, 0, 0)
                ctx.paint()

                # 2. Dedicated Food & Cooking Animation Props
                for food_spec in scene.food_actions:
                    self.food_engine.draw_food_action(
                        ctx, food_spec, width * 0.64, height * 0.72, t, scale=1.08
                    )

                # 3. Depth-sorted Illustrated 2.5D Characters with Contact/Cast Shadows & Speaker-Locked Lip-Sync
                for c_idx, cid in depth_sorted_chars:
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

                    persp_scale = self.compositor.compute_perspective_scale(
                        pos_y_norm, base_scale=1.18
                    )
                    total_scale = persp_scale * char.height_scale
                    feet_x = width * pos_x_norm
                    feet_y = height * pos_y_norm
                    anchor_y = feet_y - 180.0 * total_scale

                    # Ground contact & directional cast shadow anchored strictly at feet
                    self.compositor.draw_contact_and_cast_shadow(
                        ctx,
                        feet_x,
                        feet_y,
                        scale=total_scale,
                        time_of_day=scene.time_of_day,
                    )

                    pose = self.rig_engine.evaluate_pose(
                        time_sec=t,
                        action=action_str,
                        emotion=emo_str,
                        is_speaking=is_speaking,
                        viseme=vis,
                        jaw_open=jaw,
                        facing=facing,
                        scale=persp_scale,
                        phase_offset=c_idx * 0.7,
                    )

                    draw_char_fn(
                        ctx,
                        char,
                        pose,
                        feet_x,
                        anchor_y,
                        base_scale=persp_scale,
                        action=action_str,
                        emotion=emo_str,
                        is_speaking=is_speaking,
                        time_sec=t,
                        progress=progress,
                        job_id=job_id,
                    )

                # 4. Foreground living weather overlay (winter fog, rain, snow)
                self.env_studio._draw_weather(ctx, width, height, scene.weather, t)

                # 5. Unified scene lighting & color-grading pass across background + characters
                self.compositor.apply_lighting_integration(
                    ctx,
                    width,
                    height,
                    time_of_day=scene.time_of_day,
                    weather=scene.weather,
                )

                ctx.restore()
                surface.flush()
                proc.stdin.write(surface.get_data())

            proc.stdin.close()
            stderr = proc.stderr.read() if proc.stderr else b""
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg scene encode failed: {stderr.decode('utf-8', errors='ignore')[-500:]}"
                )
        finally:
            if proc.poll() is None:
                proc.kill()

        if self.cache_dir:
            cached = self.cache_dir / f"{scene.scene_id}_{cache_key}.mp4"
            cached.write_bytes(out_mp4.read_bytes())

        return {
            "scene_id": scene.scene_id,
            "cache_hit": False,
            "used_illustrated_bg": used_illustrated_bg,
            "used_illustrated_characters": used_illustrated_characters,
            "frames_rendered": total_frames,
            "fps": fps,
            "resolution": f"{width}x{height}",
            "path": str(out_mp4),
        }
