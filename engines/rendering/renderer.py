from __future__ import annotations

import hashlib
import inspect
import json
import math
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cairo

from engines.camera.director import VirtualAnimationDirector
from engines.characters.illustrated_character import IllustratedCharacterStudio
from engines.characters.studio import TraditionalCharacterStudio
from engines.compositing.compositor import SceneVisualCompositor
from engines.environment.illustrated_bg import IllustratedBackgroundGenerator
from engines.environment.studio import SouthAsianEnvironmentStudio
from engines.food.engine import FoodAnimationEngine
from engines.food.prop_interaction import InteractivePropEngine
from engines.rigging.skeleton import CharacterPoseState, SkeletalAnimationEngine
from schemas.production import CharacterAppearance, SceneSpec, VisemeFrame
from security.financial_firewall.firewall import ZeroCostFinancialFirewall


def _read_telemetry_field(telemetry: Any, key: str) -> float | None:
    if telemetry is None:
        return None
    val = telemetry.get(key) if isinstance(telemetry, dict) else getattr(telemetry, key, None)
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


class _AngleRangeTracker:
    """Tracks min/max excursion for a single joint angle across a rendered scene."""

    __slots__ = ("min_val", "max_val", "count")

    def __init__(self) -> None:
        self.min_val: float = math.inf
        self.max_val: float = -math.inf
        self.count: int = 0

    def record(self, value: float | None) -> None:
        if value is None or not math.isfinite(value):
            return
        if value < self.min_val:
            self.min_val = value
        if value > self.max_val:
            self.max_val = value
        self.count += 1

    @property
    def span(self) -> float:
        if self.count == 0:
            return 0.0
        return round(self.max_val - self.min_val, 2)


class Native60FPSVectorRenderer:
    """
    Native 1920x1080 @ 60/90/120 FPS traditional 2D hybrid illustrated + articulated puppet renderer.
    - Generates & caches high-detail 1920x1080 traditional South Asian illustrated backgrounds
      (via Cloudflare Workers AI FLUX.1-schnell, Apache-2.0, zero card) ONCE per scene
      for ~5-8x faster frame composition and genuine Autodraft-inspired storybook visuals.
    - Integrates IllustratedCharacterStudio (backed by ArticulatedPuppetRenderer) for real
      joint-level articulation, head/arm/leg telemetry, and speaker-locked 12-viseme lip-sync.
    - Integrates InteractivePropEngine to physically attach cel-shaded South Asian hand-held
      props (brass kettle, clay kulhad, wooden spoon, 3-tier brass tiffin, coin pouch) directly
      to each character's live articulated hand coordinates.
    - Integrates SceneVisualCompositor for grounded perspective depth scaling, contact and
      directional cast shadows, and unified scene lighting/color grading on every 60 FPS frame.
    - Integrates VirtualAnimationDirector for dynamic multi-shot intra-scene cinematic cutting.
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
        self.prop_engine = InteractivePropEngine()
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
                "v": "9.1.5",
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def _prepare_static_bg_surface(
        self,
        scene: SceneSpec,
        width: int,
        height: int,
        job_id: str | None = None,
        *,
        allow_internal_placeholder: bool = False,
    ) -> tuple[cairo.ImageSurface, bool]:
        """
        Returns `(static 1920x1080 Cairo surface, is_ai_illustrated_bg)`.
        Step 5 Design-by-Contract Enforcement: When `allow_internal_placeholder=False`
        (default for all production jobs), refuses primitive geometric fallback!
        """
        from schemas.contracts import AssetQualityStatus

        env_contract = self.bg_gen.prepare_environment_contract(
            scene,
            width=width,
            height=height,
            job_id=job_id,
            allow_internal_placeholder=allow_internal_placeholder,
        )
        if env_contract.quality_status == AssetQualityStatus.REJECTED:
            raise PermissionError(
                f"EnvironmentAssetContract Violation: Scene '{scene.scene_id}' environment is REJECTED "
                f"({env_contract.rejection_reason}) and cannot be rendered."
            )
        if (
            env_contract.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
            and env_contract.local_cache_path
            and Path(env_contract.local_cache_path).exists()
        ):
            return self.bg_gen.load_png_to_cairo_surface(Path(env_contract.local_cache_path)), True

        if not allow_internal_placeholder:
            raise PermissionError(
                f"EnvironmentAssetContract Violation: Final renderer refused scene '{scene.scene_id}' "
                f"containing unauthorized placeholder or unavailable environment asset "
                f"({env_contract.quality_status.value}: {env_contract.rejection_reason})."
            )

        # Internal engineering test placeholder surface ONLY when allow_internal_placeholder=True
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
        active_speaker: str | None,
        speaker_x: float | None,
        dialogue_idx: int,
        emotion: str,
        time_sec: float,
    ):
        eval_cinematic = getattr(self.camera, "evaluate_cinematic_shot", None)
        if callable(eval_cinematic):
            try:
                return eval_cinematic(
                    scene_shot_type=scene.camera_angle,
                    time_sec=time_sec,
                    scene_duration=scene.shot_duration_sec,
                    active_speaker_id=active_speaker,
                    speaker_x_norm=speaker_x,
                    dialogue_index=dialogue_idx,
                    emotion=emotion,
                    has_food_action=bool(scene.food_actions),
                )
            except TypeError:
                pass
        return self.camera.evaluate(scene.camera_angle, progress, speaker_x)

    @staticmethod
    def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        if kwarg in sig.parameters:
            return True
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

    @staticmethod
    def _fallback_hand_coords(
        feet_x: float,
        anchor_y: float,
        facing: int,
        total_scale: float,
        pose: CharacterPoseState,
    ) -> tuple[float, float]:
        """Estimates articulated right-hand world coordinates when rig telemetry is absent."""
        arm_rad = math.radians(getattr(pose, "right_arm_angle", 20.0))
        dir_x = 1.0 if facing >= 0 else -1.0
        shoulder_x = feet_x + dir_x * 22.0 * total_scale
        shoulder_y = anchor_y - 36.0 * total_scale
        arm_len = 86.0 * total_scale
        hand_x = shoulder_x + dir_x * math.cos(arm_rad) * arm_len
        hand_y = shoulder_y + math.sin(arm_rad) * arm_len
        return hand_x, hand_y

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
        *,
        allow_internal_placeholder: bool = False,
    ) -> dict[str, object]:
        if width < 1920 or height < 1080:
            raise ValueError("Resolution below 1920x1080 is strictly prohibited (Section 17).")
        if fps < 60:
            raise ValueError("Native frame rate below 60 FPS is strictly prohibited (Section 17).")

        cache_key = self.scene_cache_key(scene, width, height, fps)
        if self.cache_dir and allow_internal_placeholder:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cached = self.cache_dir / f"{scene.scene_id}_{cache_key}.mp4"
            if cached.exists() and cached.stat().st_size > 10_000:
                out_mp4.write_bytes(cached.read_bytes())
                return {
                    "scene_id": scene.scene_id,
                    "cache_hit": True,
                    "used_illustrated_bg": False,
                    "used_illustrated_characters": False,
                    "articulation_telemetry": {
                        "head_deg_range": 0.0,
                        "r_arm_deg_range": 0.0,
                        "l_arm_deg_range": 0.0,
                        "leg_stride_deg_range": 0.0,
                        "prop_attached_frames": 0,
                        "active_shot_types_used": [],
                    },
                    "path": str(out_mp4),
                }

        from schemas.contracts import AssetQualityStatus

        # 1. Pre-render/cache static 1920x1080 illustrated background ONCE per scene
        #    Enforces Step 5 contract refusal of unauthorized placeholders!
        t_render_start = time.monotonic()
        bg_surface, used_illustrated_bg = self._prepare_static_bg_surface(
            scene, width, height, job_id, allow_internal_placeholder=allow_internal_placeholder
        )
        self.compositor.analyze_background(bg_surface)
        lighting_overlay_surface = self.compositor.build_static_lighting_overlay(
            width, height, time_of_day=scene.time_of_day, weather=scene.weather
        )

        # 2. Pre-generate/validate each character's contract & 14-part articulated sprite ONCE per scene.
        illustrated_char_flags: dict[str, bool] = {}
        for cid in scene.characters:
            char = characters_by_id.get(cid)
            if not char:
                if not allow_internal_placeholder:
                    raise PermissionError(
                        f"CharacterAssetContract Violation: Scene '{scene.scene_id}' references missing character '{cid}'."
                    )
                continue
            c_contract = self.illustrated_char_studio.prepare_character_contract(
                char,
                job_id=job_id,
                allow_internal_placeholder=allow_internal_placeholder,
            )
            if c_contract.quality_status == AssetQualityStatus.REJECTED:
                raise PermissionError(
                    f"CharacterAssetContract Violation: Final renderer refused scene '{scene.scene_id}' "
                    f"due to REJECTED character '{cid}' ({c_contract.rejection_reason})."
                )
            if (
                not allow_internal_placeholder
                and c_contract.quality_status != AssetQualityStatus.PROFESSIONAL_APPROVED
            ):
                raise PermissionError(
                    f"CharacterAssetContract Violation: Final renderer refused scene '{scene.scene_id}' "
                    f"containing unauthorized placeholder or unavailable character '{cid}' "
                    f"({c_contract.quality_status.value}: {c_contract.rejection_reason})."
                )
            illustrated_char_flags[cid] = (
                c_contract.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
            )
        used_illustrated_characters = bool(illustrated_char_flags) and all(
            illustrated_char_flags.values()
        )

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
            "-preset", "superfast",
            "-tune", "animation",
            "-crf", "19",
            "-threads", "2",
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

        # Double-buffered async writer overlaps Cairo rasterization with FFmpeg libx264 encoding
        frame_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=2)
        writer_errors: list[BaseException] = []

        def _ffmpeg_writer() -> None:
            try:
                while True:
                    chunk = frame_queue.get()
                    if chunk is None:
                        break
                    proc.stdin.write(chunk)
            except BaseException as exc:  # pragma: no cover
                writer_errors.append(exc)

        writer_thread = threading.Thread(target=_ffmpeg_writer, daemon=True)
        writer_thread.start()

        draw_char_fn = self.illustrated_char_studio.draw_character
        draw_accepts_facing = self._callable_accepts_kwarg(draw_char_fn, "facing")
        draw_accepts_placeholder = self._callable_accepts_kwarg(
            draw_char_fn, "allow_internal_placeholder"
        )
        get_telemetry_fn = getattr(
            self.illustrated_char_studio, "get_last_joint_telemetry", None
        )

        head_tracker = _AngleRangeTracker()
        r_arm_tracker = _AngleRangeTracker()
        l_arm_tracker = _AngleRangeTracker()
        leg_stride_tracker = _AngleRangeTracker()
        prop_attached_frames = 0
        active_shot_types_used: set[str] = set()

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
                    active_speaker=active_speaker,
                    speaker_x=speaker_x,
                    dialogue_idx=active_dialogue_idx,
                    emotion=active_emotion,
                    time_sec=t,
                )
                shot_attr = getattr(cam, "active_shot_type", scene.camera_angle)
                shot_label = (
                    shot_attr.value if hasattr(shot_attr, "value") else str(shot_attr)
                )
                active_shot_types_used.add(shot_label)

                ctx.save()
                ctx.translate(width * 0.5, height * 0.5)
                ctx.scale(cam.zoom, cam.zoom)
                ctx.translate(-width * (0.5 + cam.pan_x), -height * (0.5 + cam.pan_y))

                # 1. Blit cached 1920x1080 illustrated background (<1ms!)
                ctx.set_source_surface(bg_surface, 0, 0)
                ctx.get_source().set_filter(
                    cairo.FILTER_FAST if abs(cam.zoom - 1.0) < 1e-4 else cairo.FILTER_BILINEAR
                )
                ctx.paint()

                # 2. Dedicated Food & Cooking Animation Props (stove/patila environment anchor)
                for food_spec in scene.food_actions:
                    self.food_engine.draw_food_action(
                        ctx, food_spec, width * 0.64, height * 0.72, t, scale=1.02
                    )

                # 3. Depth-sorted Articulated Puppet Characters, Contact Shadows & Hand-Held Props
                for c_idx, cid in depth_sorted_chars:
                    char = characters_by_id.get(cid)
                    if not char:
                        continue
                    pos_x_norm, pos_y_norm = scene.character_positions.get(cid, (0.5, 0.78))
                    grounded_y_norm = max(0.62, min(0.94, float(pos_y_norm)))
                    is_speaking = active_speaker == cid
                    vis = active_vf.viseme if (is_speaking and active_vf) else "REST"
                    jaw = active_vf.jaw_open if (is_speaking and active_vf) else 0.0
                    emo = scene.character_emotions.get(cid)
                    emo_str = emo.value if emo else "neutral"
                    action_str = scene.character_actions.get(cid, "talk_open")
                    if (
                        0 <= active_dialogue_idx < len(scene.dialogue)
                        and scene.dialogue[active_dialogue_idx].speaker_id == cid
                        and scene.dialogue[active_dialogue_idx].gesture
                        and scene.dialogue[active_dialogue_idx].gesture != "narration"
                    ):
                        action_str = scene.dialogue[active_dialogue_idx].gesture
                    elif not is_speaking and active_speaker is not None:
                        # Step 10: Active listening reaction when another character is speaking
                        if action_str in ("talk_open", "narration"):
                            action_str = "listen_nod"
                    facing = 1 if pos_x_norm <= 0.5 else -1

                    # Natural grounded perspective scaling (never oversized)
                    persp_scale = max(
                        0.68,
                        min(
                            1.16,
                            self.compositor.compute_perspective_scale(
                                grounded_y_norm, base_scale=0.98
                            ),
                        ),
                    )
                    total_scale = max(0.62, min(1.22, persp_scale * char.height_scale))
                    feet_x = width * pos_x_norm
                    feet_y = height * grounded_y_norm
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

                    draw_kwargs: dict[str, Any] = {
                        "base_scale": persp_scale,
                        "action": action_str,
                        "emotion": emo_str,
                        "is_speaking": is_speaking,
                        "time_sec": t,
                        "progress": progress,
                        "job_id": job_id,
                    }
                    if draw_accepts_placeholder:
                        draw_kwargs["allow_internal_placeholder"] = allow_internal_placeholder
                    if draw_accepts_facing:
                        draw_kwargs["facing"] = facing

                    draw_char_fn(
                        ctx,
                        char,
                        pose,
                        feet_x,
                        anchor_y,
                        **draw_kwargs,
                    )

                    # Read live articulated puppet joint telemetry & hand world coordinates
                    telemetry = get_telemetry_fn() if callable(get_telemetry_fn) else None
                    head_deg = _read_telemetry_field(telemetry, "head_deg")
                    r_arm_deg = _read_telemetry_field(telemetry, "r_arm_deg")
                    l_arm_deg = _read_telemetry_field(telemetry, "l_arm_deg")
                    leg_stride_deg = _read_telemetry_field(telemetry, "leg_stride_deg")
                    r_hand_x = _read_telemetry_field(telemetry, "r_hand_x")
                    r_hand_y = _read_telemetry_field(telemetry, "r_hand_y")
                    if (r_hand_x is None or r_hand_y is None) and isinstance(telemetry, dict):
                        rh_w = telemetry.get("r_hand_world")
                        if isinstance(rh_w, (tuple, list)) and len(rh_w) >= 2:
                            r_hand_x, r_hand_y = float(rh_w[0]), float(rh_w[1])

                    if head_deg is None:
                        head_deg = float(getattr(pose, "head_tilt_deg", 0.0))
                    if r_arm_deg is None:
                        r_arm_deg = float(getattr(pose, "right_arm_angle", 0.0))
                    if l_arm_deg is None:
                        l_arm_deg = float(getattr(pose, "left_arm_angle", 0.0))
                    if leg_stride_deg is None:
                        leg_stride_deg = float(getattr(pose, "walk_phase", 0.0)) * 25.0

                    head_tracker.record(head_deg)
                    r_arm_tracker.record(r_arm_deg)
                    l_arm_tracker.record(l_arm_deg)
                    leg_stride_tracker.record(leg_stride_deg)

                    # 5-phase physical prop interaction (REACH -> GRASP -> ACTIVATE -> PLACE -> RELEASE)
                    prop_name = self.prop_engine.select_prop_for_action(
                        action_str, scene.food_actions, actor_id=cid
                    )
                    if prop_name is not None:
                        if r_hand_x is None or r_hand_y is None:
                            r_hand_x, r_hand_y = self._fallback_hand_coords(
                                feet_x, anchor_y, facing, total_scale, pose
                            )
                        if self.prop_engine.draw_attached_prop(
                            ctx,
                            prop_name,
                            r_hand_x,
                            r_hand_y,
                            facing=facing,
                            t=t,
                            scale=total_scale,
                            phase_progress=progress,
                            resting_surface_y=feet_y - 72.0 * total_scale,
                        ):
                            prop_attached_frames += 1

                # 4. Foreground living weather overlay (winter fog, rain, snow)
                self.env_studio._draw_weather(ctx, width, height, scene.weather, t)

                # 5. Unified scene lighting & color-grading pass (pre-cached 1080p overlay blit <0.4ms!)
                ctx.set_source_surface(lighting_overlay_surface, 0, 0)
                ctx.get_source().set_filter(cairo.FILTER_FAST)
                ctx.paint()

                ctx.restore()
                surface.flush()
                if writer_errors:
                    raise RuntimeError(f"FFmpeg async writer failed: {writer_errors[0]}")
                frame_queue.put(bytes(surface.get_data()))

            frame_queue.put(None)
            writer_thread.join(timeout=120.0)
            if writer_errors:
                raise RuntimeError(f"FFmpeg async writer failed: {writer_errors[0]}")
            proc.stdin.close()
            stderr = proc.stderr.read() if proc.stderr else b""
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg scene encode failed: {stderr.decode('utf-8', errors='ignore')[-500:]}"
                )
        finally:
            try:
                frame_queue.put_nowait(None)
            except Exception:
                pass
            if writer_thread.is_alive():
                writer_thread.join(timeout=5.0)
            if proc.poll() is None:
                proc.kill()

        render_wall_sec = round(max(1e-4, time.monotonic() - t_render_start), 3)
        fps_achieved = round(total_frames / render_wall_sec, 2)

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
            "render_wall_sec": render_wall_sec,
            "fps_achieved": fps_achieved,
            "double_buffered_ffmpeg": True,
            "static_lighting_overlay_cached": True,
            "articulation_telemetry": {
                "head_deg_range": head_tracker.span,
                "r_arm_deg_range": r_arm_tracker.span,
                "l_arm_deg_range": l_arm_tracker.span,
                "leg_stride_deg_range": leg_stride_tracker.span,
                "prop_attached_frames": prop_attached_frames,
                "active_shot_types_used": sorted(active_shot_types_used),
            },
            "path": str(out_mp4),
        }
