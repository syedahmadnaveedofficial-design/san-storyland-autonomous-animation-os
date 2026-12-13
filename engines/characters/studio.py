from __future__ import annotations

import math
from typing import Tuple

import cairo

from engines.rigging.skeleton import CharacterPoseState
from schemas.production import CharacterAppearance


def hex_to_rgb(hex_color: str) -> Tuple[float, float, float]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0.85, 0.63, 0.47)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def darken(rgb: Tuple[float, float, float], factor: float = 0.78) -> Tuple[float, float, float]:
    return (rgb[0] * factor, rgb[1] * factor, rgb[2] * factor)


class TraditionalCharacterStudio:
    """
    Autodraft-inspired traditional South Asian 2D cartoon character renderer (Section 9).
    Uses crisp vector ink outlines, warm cel-shading, consistent character identity,
    traditional South Asian clothing (kurta/shalwar, shawl, dupatta, waistcoat, cap),
    and 12-viseme expressive facial animation.
    """

    INK = (0.14, 0.10, 0.08)

    def draw_character(
        self,
        ctx: cairo.Context,
        char: CharacterAppearance,
        pose: CharacterPoseState,
        anchor_x: float,
        anchor_y: float,
        base_scale: float = 1.0,
    ) -> None:
        s = base_scale * char.height_scale
        skin = hex_to_rgb(char.skin_tone_hex)
        primary = hex_to_rgb(char.outfit_primary_hex)
        secondary = hex_to_rgb(char.outfit_secondary_hex)
        hair = hex_to_rgb(char.hair_hex)

        ctx.save()
        ctx.translate(anchor_x, anchor_y)

        # Ground contact shadow (prevents floating character look)
        ctx.save()
        ctx.translate(0, 178 * s)
        ctx.scale(1.0, 0.24)
        ctx.arc(0, 0, 62 * s, 0, math.tau)
        ctx.set_source_rgba(0.08, 0.06, 0.04, 0.28)
        ctx.fill()
        ctx.restore()

        j = pose.joints

        # 1. Back Arm
        self._draw_limb(ctx, j["l_shoulder"], j["l_elbow"], j["l_hand"], primary, skin, 17 * s)

        # 2. Legs & Traditional Shalwar + Peshawari/Khussa Shoes
        for hip_k, knee_k, foot_k in (("l_hip", "l_knee", "l_foot"), ("r_hip", "r_knee", "r_foot")):
            self._draw_leg(ctx, j[hip_k], j[knee_k], j[foot_k], darken(primary, 0.85), s, pose.facing)

        # 3. Torso / Kurta / Kameez with cel-shaded fold
        ctx.save()
        ctx.rotate(pose.torso_tilt)
        bw = char.body_width_scale
        ctx.move_to(-38 * s * bw, -82 * s + pose.breathing_offset)
        ctx.line_to(38 * s * bw, -82 * s + pose.breathing_offset)
        ctx.line_to(48 * s * bw, 62 * s + pose.breathing_offset)
        ctx.quadratic_curve_to(0, 74 * s + pose.breathing_offset, -48 * s * bw, 62 * s + pose.breathing_offset)
        ctx.close_path()
        ctx.set_source_rgb(*primary)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(3.2 * s)
        ctx.stroke()

        # Decorative neckline placket / waistcoat / shawl
        if "waistcoat" in char.clothing_style:
            ctx.rectangle(-34 * s * bw, -80 * s + pose.breathing_offset, 68 * s * bw, 92 * s)
            ctx.set_source_rgb(*darken(primary, 0.65))
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.4 * s)
            ctx.stroke()
        else:
            # Traditional embroidered kurta collar
            ctx.move_to(0, -82 * s + pose.breathing_offset)
            ctx.line_to(0, -34 * s + pose.breathing_offset)
            ctx.set_source_rgb(*secondary)
            ctx.set_line_width(6.0 * s)
            ctx.stroke()

        if "shawl" in char.clothing_style or "dupatta" in char.clothing_style:
            ctx.move_to(-40 * s * bw, -78 * s + pose.breathing_offset)
            ctx.quadratic_curve_to(
                -10 * s + pose.shawl_sway,
                -22 * s + pose.breathing_offset,
                38 * s * bw + pose.shawl_sway * 0.5,
                22 * s + pose.breathing_offset,
            )
            ctx.set_source_rgb(*secondary)
            ctx.set_line_width(18.0 * s)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.2 * s)
            ctx.stroke()
        ctx.restore()

        # 4. Head + Expressive Face + Hair/Turban/Dupatta
        self._draw_head(ctx, char, pose, skin, hair, secondary, s)

        # 5. Front Arm (drawn over torso for natural 2D cartoon layering)
        self._draw_limb(ctx, j["r_shoulder"], j["r_elbow"], j["r_hand"], primary, skin, 17 * s)

        ctx.restore()

    def _draw_limb(
        self,
        ctx: cairo.Context,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        sleeve_rgb: Tuple[float, float, float],
        skin_rgb: Tuple[float, float, float],
        width: float,
    ) -> None:
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        # Ink outline
        ctx.move_to(*p0)
        ctx.line_to(*p1)
        ctx.line_to(*p2)
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(width + 6.0)
        ctx.stroke()
        # Sleeve fill
        ctx.move_to(*p0)
        ctx.line_to(*p1)
        ctx.line_to(*p2)
        ctx.set_source_rgb(*sleeve_rgb)
        ctx.set_line_width(width)
        ctx.stroke()
        # Cartoon hand
        ctx.arc(p2[0], p2[1], width * 0.65, 0, math.tau)
        ctx.set_source_rgb(*skin_rgb)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.6)
        ctx.stroke()

    def _draw_leg(
        self,
        ctx: cairo.Context,
        hip: Tuple[float, float],
        knee: Tuple[float, float],
        foot: Tuple[float, float],
        pants_rgb: Tuple[float, float, float],
        s: float,
        facing: int,
    ) -> None:
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.move_to(*hip)
        ctx.line_to(*knee)
        ctx.line_to(*foot)
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(28 * s)
        ctx.stroke()

        ctx.move_to(*hip)
        ctx.line_to(*knee)
        ctx.line_to(*foot)
        ctx.set_source_rgb(*pants_rgb)
        ctx.set_line_width(22 * s)
        ctx.stroke()

        # Traditional leather sandal / khussa shoe
        ctx.save()
        ctx.translate(foot[0] + 8 * s * facing, foot[1] + 4 * s)
        ctx.scale(1.6, 0.7)
        ctx.arc(0, 0, 14 * s, 0, math.tau)
        ctx.set_source_rgb(0.32, 0.18, 0.10)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.5 * s)
        ctx.stroke()
        ctx.restore()

    def _draw_head(
        self,
        ctx: cairo.Context,
        char: CharacterAppearance,
        pose: CharacterPoseState,
        skin: Tuple[float, float, float],
        hair: Tuple[float, float, float],
        accent: Tuple[float, float, float],
        s: float,
    ) -> None:
        ctx.save()
        ctx.translate(0, -132 * s + pose.breathing_offset)
        ctx.rotate(pose.head_tilt)
        f = pose.facing

        # Neck
        ctx.rectangle(-12 * s, 32 * s, 24 * s, 24 * s)
        ctx.set_source_rgb(*darken(skin, 0.92))
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.5 * s)
        ctx.stroke()

        # Head oval (warm cartoon proportions)
        ctx.save()
        ctx.scale(0.95, 1.05)
        ctx.arc(0, 0, 46 * s, 0, math.tau)
        ctx.set_source_rgb(*skin)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(3.4 * s)
        ctx.stroke()
        ctx.restore()

        # Warm rosy cheek tint
        ctx.arc(18 * s * f, 10 * s, 9 * s, 0, math.tau)
        ctx.set_source_rgba(0.88, 0.42, 0.36, 0.22)
        ctx.fill()

        # Hair / Cap / Elder grey hair / Dupatta head covering
        hair_rgb = (0.72, 0.72, 0.75) if char.age_group == "elder" else hair
        ctx.arc(0, -10 * s, 46 * s, math.pi * 1.02, math.pi * 1.98)
        ctx.close_path()
        ctx.set_source_rgb(*hair_rgb)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(3.0 * s)
        ctx.stroke()

        if "cap" in char.clothing_style:
            ctx.arc(0, -24 * s, 42 * s, math.pi, math.tau)
            ctx.close_path()
            ctx.set_source_rgb(*accent)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.8 * s)
            ctx.stroke()

        # Expressive Cartoon Eyes with blinking
        for ex in (-14 * s * f + 6 * s * f, 18 * s * f + 6 * s * f):
            ey = -6 * s
            if pose.blink_amount > 0.6:
                ctx.move_to(ex - 8 * s, ey)
                ctx.line_to(ex + 8 * s, ey)
                ctx.set_source_rgb(*self.INK)
                ctx.set_line_width(3.0 * s)
                ctx.stroke()
            else:
                ctx.save()
                ctx.translate(ex, ey)
                ctx.scale(1.0, max(0.2, 1.0 - pose.blink_amount))
                ctx.arc(0, 0, 9.5 * s, 0, math.tau)
                ctx.set_source_rgb(1.0, 1.0, 1.0)
                ctx.fill_preserve()
                ctx.set_source_rgb(*self.INK)
                ctx.set_line_width(2.2 * s)
                ctx.stroke()
                # Pupil + catchlight
                ctx.arc(2.5 * s * f, 0, 4.5 * s, 0, math.tau)
                ctx.set_source_rgb(0.10, 0.08, 0.06)
                ctx.fill()
                ctx.arc(4.0 * s * f, -2.0 * s, 1.7 * s, 0, math.tau)
                ctx.set_source_rgb(1.0, 1.0, 1.0)
                ctx.fill()
                ctx.restore()

            # Expressive Eyebrow
            brow_y = ey - (14.5 + pose.eyebrow_lift * 5.0) * s
            tilt = -pose.eyebrow_lift * 3.0 * s
            ctx.move_to(ex - 9 * s, brow_y + tilt)
            ctx.line_to(ex + 9 * s, brow_y - tilt)
            ctx.set_source_rgb(*hair_rgb)
            ctx.set_line_width(3.6 * s)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.stroke()

        # Nose
        ctx.move_to(8 * s * f, -2 * s)
        ctx.quadratic_curve_to(16 * s * f, 6 * s, 7 * s * f, 10 * s)
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.4 * s)
        ctx.stroke()

        # Moustache for elder/adult male characters
        if char.gender in ("elder_male", "male"):
            ctx.move_to(6 * s * f, 15 * s)
            ctx.quadratic_curve_to(-8 * s * f, 13 * s, -16 * s * f, 20 * s)
            ctx.move_to(6 * s * f, 15 * s)
            ctx.quadratic_curve_to(20 * s * f, 13 * s, 26 * s * f, 19 * s)
            ctx.set_source_rgb(*hair_rgb)
            ctx.set_line_width(5.2 * s)
            ctx.stroke()

        # 12-Viseme Lip-Synced Mouth
        self._draw_mouth(ctx, 6 * s * f, 24 * s, pose.viseme, pose.jaw_open, pose.smile_amount, s)

        ctx.restore()

    def _draw_mouth(
        self,
        ctx: cairo.Context,
        mx: float,
        my: float,
        viseme: str,
        jaw_open: float,
        smile: float,
        s: float,
    ) -> None:
        ctx.save()
        ctx.translate(mx, my)
        if viseme == "REST" or jaw_open < 0.08:
            ctx.move_to(-12 * s, 0)
            ctx.quadratic_curve_to(0, smile * 10 * s, 12 * s, 0)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.8 * s)
            ctx.stroke()
        elif viseme in ("OO", "OH"):
            rx = 7.5 * s
            ry = max(6.0, 12.0 * jaw_open) * s
            ctx.scale(rx, ry)
            ctx.arc(0, 0, 1.0, 0, math.tau)
            ctx.set_source_rgb(0.42, 0.12, 0.14)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.5 / max(rx, ry) * s)
            ctx.stroke()
        else:
            w = (14.0 if viseme in ("AA", "EE") else 11.0) * s
            h = max(4.0, 14.0 * jaw_open) * s
            ctx.move_to(-w, -h * 0.25)
            ctx.quadratic_curve_to(0, -h * 0.4, w, -h * 0.25)
            ctx.quadratic_curve_to(0, h * 1.15, -w, -h * 0.25)
            ctx.close_path()
            ctx.set_source_rgb(0.48, 0.13, 0.15)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.4 * s)
            ctx.stroke()
            # Tongue highlight
            ctx.arc(0, h * 0.45, w * 0.35, math.pi, math.tau)
            ctx.set_source_rgb(0.84, 0.38, 0.40)
            ctx.fill()
        ctx.restore()
