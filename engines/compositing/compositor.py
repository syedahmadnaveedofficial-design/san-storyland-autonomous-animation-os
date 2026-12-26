from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cairo
import numpy as np
from PIL import Image


@dataclass
class SceneLightingProfile:
    """Extracted scene lighting signature used to unify characters with backgrounds."""

    ambient_rgb: Tuple[float, float, float] = (0.72, 0.65, 0.56)
    luminance: float = 0.65
    warmth: float = 0.16  # -1.0 (cool) to +1.0 (warm)
    shadow_rgb: Tuple[float, float, float] = (0.09, 0.06, 0.04)
    rim_rgb: Tuple[float, float, float] = (1.0, 0.88, 0.68)
    light_dir_x: float = 0.35  # -1.0 (light from left) to +1.0 (light from right)


class SceneVisualCompositor:
    """
    Cinematic 2D compositing engine that visually integrates illustrated characters
    into illustrated backgrounds so they share one cohesive light, ground plane,
    and atmospheric palette (never floating stickers).
    """

    def __init__(self) -> None:
        self.current_profile: SceneLightingProfile = SceneLightingProfile()

    def analyze_background(
        self,
        bg_source: cairo.ImageSurface | Path | str,
    ) -> SceneLightingProfile:
        """
        Analyzes the scene's 1920x1080 illustrated background ONCE per scene
        (from a `cairo.ImageSurface` or PNG path) to extract ambient RGB color
        temperature, perceived luminance, shadow tint, and dominant light direction.
        """
        rgb_small: np.ndarray | None = None

        if isinstance(bg_source, cairo.ImageSurface):
            bg_source.flush()
            w = bg_source.get_width()
            h = bg_source.get_height()
            stride = bg_source.get_stride()
            if w > 0 and h > 0 and stride >= w * 4:
                raw = np.frombuffer(bg_source.get_data(), dtype=np.uint8)
                buf = raw.reshape((h, stride // 4, 4))[:, :w, :]
                step_y = max(1, h // 72)
                step_x = max(1, w // 128)
                sub = buf[::step_y, ::step_x, :]
                # Cairo FORMAT_ARGB32 on little-endian is BGRA
                rgb_small = sub[:, :, [2, 1, 0]].astype(np.float32) / 255.0
        else:
            p = Path(bg_source)
            if p.exists():
                with Image.open(p) as img:
                    thumb = img.convert("RGB").resize((128, 72), Image.Resampling.BILINEAR)
                    rgb_small = np.asarray(thumb, dtype=np.float32) / 255.0

        if rgb_small is None or rgb_small.size == 0:
            self.current_profile = SceneLightingProfile()
            return self.current_profile

        mean_r = float(rgb_small[:, :, 0].mean())
        mean_g = float(rgb_small[:, :, 1].mean())
        mean_b = float(rgb_small[:, :, 2].mean())

        lum = 0.2126 * mean_r + 0.7152 * mean_g + 0.0722 * mean_b
        warmth = max(-1.0, min(1.0, (mean_r - mean_b) * 2.2))

        # Estimate dominant horizontal light direction from upper 55% sky/lighting band
        upper = rgb_small[: max(1, int(rgb_small.shape[0] * 0.55)), :, :]
        upper_lum = (
            0.2126 * upper[:, :, 0] + 0.7152 * upper[:, :, 1] + 0.0722 * upper[:, :, 2]
        )
        mid_x = max(1, upper_lum.shape[1] // 2)
        left_lum = float(upper_lum[:, :mid_x].mean())
        right_lum = float(upper_lum[:, mid_x:].mean())
        raw_dir = (right_lum - left_lum) * 4.0
        light_dir_x = max(-0.85, min(0.85, raw_dir))
        if abs(light_dir_x) < 0.12:
            light_dir_x = 0.35 if warmth >= 0.0 else -0.35

        # Cool shadows in warm sunlight, deep indigo-umber shadows at night
        shadow_rgb = (
            max(0.02, min(0.20, mean_r * 0.12 + 0.02)),
            max(0.02, min(0.18, mean_g * 0.11 + 0.015)),
            max(0.03, min(0.24, mean_b * 0.16 + 0.03)),
        )
        rim_rgb = (
            min(1.0, 0.78 + max(0.0, warmth) * 0.22),
            min(1.0, 0.74 + max(0.0, warmth) * 0.14),
            min(1.0, 0.72 + max(0.0, -warmth) * 0.26),
        )

        self.current_profile = SceneLightingProfile(
            ambient_rgb=(mean_r, mean_g, mean_b),
            luminance=lum,
            warmth=warmth,
            shadow_rgb=shadow_rgb,
            rim_rgb=rim_rgb,
            light_dir_x=light_dir_x,
        )
        return self.current_profile

    def draw_contact_and_cast_shadow(
        self,
        ctx: cairo.Context,
        x: float,
        y: float,
        scale: float = 1.0,
        light_dir_x: float | None = None,
        time_of_day: str = "morning",
    ) -> None:
        """
        Draws a two-layer grounded shadow anchored strictly at the character's feet
        `(x, y)`:
          1. Directional cast shadow leaning away from the key light source.
          2. Tight, soft elliptical ground contact shadow directly under the shoes.
        """
        ldir = self.current_profile.light_dir_x if light_dir_x is None else light_dir_x
        sr, sg, sb = self.current_profile.shadow_rgb

        tod = (time_of_day or "morning").lower()
        # Shadow stretch & opacity tuned by time of day
        tod_params = {
            "dawn": (1.55, 0.34, 0.44),
            "morning": (1.25, 0.36, 0.48),
            "afternoon": (0.95, 0.38, 0.52),
            "evening": (1.65, 0.36, 0.46),
            "night": (1.10, 0.28, 0.42),
        }
        cast_stretch, cast_alpha, contact_alpha = tod_params.get(tod, (1.20, 0.35, 0.48))

        # 1. Directional cast shadow projecting away from light_dir_x
        cast_dx = -ldir * 56.0 * scale * cast_stretch
        cast_rx = (76.0 + abs(ldir) * 44.0 * cast_stretch) * scale
        cast_ry = 18.0 * scale

        ctx.save()
        ctx.translate(x + cast_dx * 0.55, y + 3.0 * scale)
        ctx.scale(1.0, cast_ry / max(1.0, cast_rx))
        cast_pat = cairo.RadialGradient(0.0, 0.0, cast_rx * 0.10, 0.0, 0.0, cast_rx)
        cast_pat.add_color_stop_rgba(0.0, sr, sg, sb, cast_alpha)
        cast_pat.add_color_stop_rgba(0.65, sr, sg, sb, cast_alpha * 0.48)
        cast_pat.add_color_stop_rgba(1.0, sr, sg, sb, 0.0)
        ctx.set_source(cast_pat)
        ctx.arc(0.0, 0.0, cast_rx, 0.0, math.tau)
        ctx.fill()
        ctx.restore()

        # 2. Tight ground contact shadow directly beneath the feet
        contact_rx = 64.0 * scale
        contact_ry = 14.5 * scale
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(1.0, contact_ry / max(1.0, contact_rx))
        contact_pat = cairo.RadialGradient(0.0, 0.0, contact_rx * 0.08, 0.0, 0.0, contact_rx)
        contact_pat.add_color_stop_rgba(0.0, sr * 0.65, sg * 0.65, sb * 0.65, contact_alpha)
        contact_pat.add_color_stop_rgba(0.55, sr, sg, sb, contact_alpha * 0.45)
        contact_pat.add_color_stop_rgba(1.0, sr, sg, sb, 0.0)
        ctx.set_source(contact_pat)
        ctx.arc(0.0, 0.0, contact_rx, 0.0, math.tau)
        ctx.fill()
        ctx.restore()

    def build_static_lighting_overlay(
        self,
        width: int,
        height: int,
        time_of_day: str = "morning",
        weather: str = "clear",
    ) -> cairo.ImageSurface:
        """
        Pre-renders the static scene-level lighting & color-grading pass ONCE per scene
        into a transparent ARGB32 surface so per-frame compositing is a single <0.4ms
        Cairo surface blit instead of re-rasterizing full-HD gradients 34,200 times.
        """
        overlay = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        octx = cairo.Context(overlay)
        self.apply_lighting_integration(
            octx,
            width,
            height,
            time_of_day=time_of_day,
            weather=weather,
        )
        overlay.flush()
        return overlay

    def apply_lighting_integration(
        self,
        ctx: cairo.Context,
        width: int,
        height: int,
        time_of_day: str = "morning",
        weather: str = "clear",
    ) -> None:
        """
        Applies subtle unified scene-specific color grading and atmospheric depth
        across BOTH the illustrated background and foreground characters so they
        share one cohesive cinematic storybook palette.
        """
        tod = (time_of_day or "morning").lower()
        wx = (weather or "clear").lower()
        prof = self.current_profile
        light_x = width * (0.82 if prof.light_dir_x >= 0.0 else 0.18)

        ctx.save()

        # 1. Time-of-day unified directional light wash / rim glow
        if tod == "dawn":
            grad = cairo.LinearGradient(light_x, 0.0, width - light_x, height)
            grad.add_color_stop_rgba(0.0, 1.0, 0.78, 0.50, 0.14)
            grad.add_color_stop_rgba(0.55, 0.96, 0.72, 0.56, 0.05)
            grad.add_color_stop_rgba(1.0, 0.24, 0.28, 0.48, 0.10)
            ctx.set_source(grad)
            ctx.rectangle(0, 0, width, height)
            ctx.fill()
        elif tod == "morning":
            grad = cairo.LinearGradient(light_x, 0.0, width * 0.5, height)
            grad.add_color_stop_rgba(0.0, 1.0, 0.93, 0.76, 0.10)
            grad.add_color_stop_rgba(0.65, 1.0, 0.90, 0.72, 0.03)
            grad.add_color_stop_rgba(1.0, 0.18, 0.14, 0.10, 0.04)
            ctx.set_source(grad)
            ctx.rectangle(0, 0, width, height)
            ctx.fill()
        elif tod == "afternoon":
            grad = cairo.LinearGradient(0.0, 0.0, 0.0, height)
            grad.add_color_stop_rgba(0.0, 1.0, 0.88, 0.64, 0.08)
            grad.add_color_stop_rgba(0.7, 0.98, 0.84, 0.60, 0.03)
            grad.add_color_stop_rgba(1.0, 0.30, 0.18, 0.08, 0.06)
            ctx.set_source(grad)
            ctx.rectangle(0, 0, width, height)
            ctx.fill()
        elif tod == "evening":
            grad = cairo.LinearGradient(light_x, height * 0.15, width - light_x, height)
            grad.add_color_stop_rgba(0.0, 1.0, 0.56, 0.24, 0.16)
            grad.add_color_stop_rgba(0.55, 0.88, 0.46, 0.32, 0.07)
            grad.add_color_stop_rgba(1.0, 0.16, 0.12, 0.32, 0.14)
            ctx.set_source(grad)
            ctx.rectangle(0, 0, width, height)
            ctx.fill()
        elif tod == "night":
            # Cool deep indigo night integration
            ctx.set_source_rgba(0.07, 0.10, 0.24, 0.18)
            ctx.rectangle(0, 0, width, height)
            ctx.fill()
            # Warm golden village lantern glow pool in foreground
            lantern = cairo.RadialGradient(
                width * 0.52,
                height * 0.64,
                width * 0.04,
                width * 0.52,
                height * 0.64,
                width * 0.44,
            )
            lantern.add_color_stop_rgba(0.0, 1.0, 0.74, 0.34, 0.16)
            lantern.add_color_stop_rgba(0.55, 0.96, 0.60, 0.24, 0.06)
            lantern.add_color_stop_rgba(1.0, 0.08, 0.10, 0.22, 0.0)
            ctx.set_source(lantern)
            ctx.rectangle(0, 0, width, height)
            ctx.fill()

        # 2. Weather atmospheric depth & palette unification
        if wx == "winter_fog":
            fog = cairo.LinearGradient(0.0, height * 0.35, 0.0, height)
            fog.add_color_stop_rgba(0.0, 0.82, 0.88, 0.95, 0.04)
            fog.add_color_stop_rgba(0.65, 0.84, 0.89, 0.94, 0.11)
            fog.add_color_stop_rgba(1.0, 0.86, 0.90, 0.95, 0.16)
            ctx.set_source(fog)
            ctx.rectangle(0, 0, width, height)
            ctx.fill()
        elif wx == "rain":
            ctx.set_source_rgba(0.18, 0.26, 0.38, 0.10)
            ctx.rectangle(0, 0, width, height)
            ctx.fill()
        elif wx == "snow":
            ctx.set_source_rgba(0.84, 0.91, 0.98, 0.08)
            ctx.rectangle(0, 0, width, height)
            ctx.fill()
        elif wx == "warm_sun":
            sun = cairo.RadialGradient(
                light_x, height * 0.12, width * 0.03, light_x, height * 0.12, width * 0.65
            )
            sun.add_color_stop_rgba(0.0, 1.0, 0.92, 0.66, 0.15)
            sun.add_color_stop_rgba(1.0, 1.0, 0.86, 0.56, 0.0)
            ctx.set_source(sun)
            ctx.rectangle(0, 0, width, height)
            ctx.fill()

        # 3. Subtle ambient scene color lock (ties character & background tones together)
        ar, ag, ab = prof.ambient_rgb
        ctx.set_source_rgba(ar, ag, ab, 0.045)
        ctx.rectangle(0, 0, width, height)
        ctx.fill()

        # 4. Gentle cinematic framing vignette
        vig = cairo.RadialGradient(
            width * 0.5,
            height * 0.5,
            width * 0.34,
            width * 0.5,
            height * 0.5,
            width * 0.68,
        )
        vig.add_color_stop_rgba(0.0, 0.0, 0.0, 0.0, 0.0)
        vig.add_color_stop_rgba(1.0, 0.06, 0.04, 0.03, 0.18 if tod != "night" else 0.28)
        ctx.set_source(vig)
        ctx.rectangle(0, 0, width, height)
        ctx.fill()

        ctx.restore()

    @staticmethod
    def compute_perspective_scale(y_norm: float, base_scale: float = 1.0) -> float:
        """
        Scales characters naturally by ground-plane vertical depth (`y_norm` in [0, 1]).
        Reference mid-ground is `y_norm = 0.78` (factor 1.0); farther up the ground
        plane scales smaller, closer to foreground scales larger.
        """
        clamped_y = max(0.45, min(0.98, float(y_norm)))
        depth_factor = max(0.55, min(1.35, 1.0 + (clamped_y - 0.78) * 1.40))
        return base_scale * depth_factor
