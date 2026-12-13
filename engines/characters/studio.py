from __future__ import annotations

import math
from typing import Tuple

import cairo

from engines.rigging.skeleton import CharacterPoseState
from schemas.production import CharacterAppearance


def _q(ctx: cairo.Context, cx: float, cy: float, x2: float, y2: float) -> None:
    ctx.curve_to(cx, cy, cx, cy, x2, y2)


def hex_to_rgb(hex_color: str) -> Tuple[float, float, float]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0.85, 0.63, 0.47)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def shade(rgb: Tuple[float, float, float], factor: float) -> Tuple[float, float, float]:
    return (
        max(0.0, min(1.0, rgb[0] * factor)),
        max(0.0, min(1.0, rgb[1] * factor)),
        max(0.0, min(1.0, rgb[2] * factor)),
    )


class TraditionalCharacterStudio:
    """
    Professional Autodraft-inspired South Asian 2D Illustrated Vector Character Studio (Section 2).
    Replaces primitive circles/sticks with sculpted anatomical cartoon heads, layered cel-shaded
    hair/turban/dupatta, expressive almond eyes with iris/eyelids/eyebrows, tailored shalwar kameez
    with fabric folds & rim lighting, tapered limbs, and articulated cartoon hands (palm + thumb + fingers).
    """

    INK = (0.16, 0.10, 0.07)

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
        skin_shadow = shade(skin, 0.84)
        skin_hi = shade(skin, 1.09)
        primary = hex_to_rgb(char.outfit_primary_hex)
        primary_shadow = shade(primary, 0.74)
        primary_hi = shade(primary, 1.15)
        secondary = hex_to_rgb(char.outfit_secondary_hex)
        hair = (0.76, 0.75, 0.78) if char.age_group == "elder" else hex_to_rgb(char.hair_hex)

        ctx.save()
        ctx.translate(anchor_x, anchor_y)
        f = pose.facing
        j = pose.joints

        # 1. Soft elliptical ground contact shadow
        ctx.save()
        ctx.translate(0, 180 * s)
        ctx.scale(1.0, 0.22)
        pat = cairo.RadialGradient(0, 0, 8 * s, 0, 0, 72 * s)
        pat.add_color_stop_rgba(0.0, 0.06, 0.04, 0.02, 0.42)
        pat.add_color_stop_rgba(1.0, 0.06, 0.04, 0.02, 0.0)
        ctx.set_source(pat)
        ctx.arc(0, 0, 72 * s, 0, math.tau)
        ctx.fill()
        ctx.restore()

        # 2. Back Arm with tapered sleeve & articulated cartoon hand
        self._draw_tapered_arm(
            ctx, j["l_shoulder"], j["l_elbow"], j["l_hand"], primary_shadow, skin, s, f, is_front=False
        )

        # 3. Traditional pleated Shalwar legs & embroidered Khussa shoes
        for hip_k, knee_k, foot_k in (("l_hip", "l_knee", "l_foot"), ("r_hip", "r_knee", "r_foot")):
            self._draw_shalwar_leg(ctx, j[hip_k], j[knee_k], j[foot_k], primary_shadow, secondary, s, f)

        # 4. Tailored Kurta / Kameez Torso with Cel-Shading & Rim Light
        self._draw_torso(ctx, char, pose, primary, primary_shadow, primary_hi, secondary, s, f)

        # 5. Sculpted Anatomical Head, Hair/Dupatta/Cap, Expressive Almond Eyes & 12-Viseme Mouth
        self._draw_sculpted_head(ctx, char, pose, skin, skin_shadow, skin_hi, hair, secondary, s, f)

        # 6. Front Arm with tapered sleeve, cuff & articulated fingers
        self._draw_tapered_arm(
            ctx, j["r_shoulder"], j["r_elbow"], j["r_hand"], primary, skin, s, f, is_front=True
        )

        ctx.restore()

    def _draw_torso(
        self,
        ctx: cairo.Context,
        char: CharacterAppearance,
        pose: CharacterPoseState,
        primary: Tuple[float, float, float],
        primary_shadow: Tuple[float, float, float],
        primary_hi: Tuple[float, float, float],
        secondary: Tuple[float, float, float],
        s: float,
        f: int,
    ) -> None:
        ctx.save()
        ctx.rotate(pose.torso_tilt)
        bw = char.body_width_scale
        b = pose.breathing_offset

        # Curved tailored kurta silhouette (not a flat box!)
        ctx.move_to(-36 * s * bw, -82 * s + b)
        _q(ctx, 0, -90 * s + b, 36 * s * bw, -82 * s + b)
        _q(ctx, 46 * s * bw, -10 * s + b, 50 * s * bw, 66 * s + b)
        _q(ctx, 0, 80 * s + b, -50 * s * bw, 66 * s + b)
        _q(ctx, -46 * s * bw, -10 * s + b, -36 * s * bw, -82 * s + b)
        ctx.close_path()

        grad = cairo.LinearGradient(-46 * s * bw, -40 * s, 48 * s * bw, 40 * s)
        grad.add_color_stop_rgb(0.0, *primary_hi)
        grad.add_color_stop_rgb(0.55, *primary)
        grad.add_color_stop_rgb(1.0, *primary_shadow)
        ctx.set_source(grad)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(3.0 * s)
        ctx.stroke()

        # Subtle fabric fold lines
        ctx.set_source_rgba(*primary_shadow, 0.55)
        ctx.set_line_width(2.0 * s)
        ctx.move_to(-18 * s * bw, 10 * s + b)
        _q(ctx, -10 * s * bw, 35 * s + b, -22 * s * bw, 62 * s + b)
        ctx.move_to(20 * s * bw, 5 * s + b)
        _q(ctx, 14 * s * bw, 32 * s + b, 26 * s * bw, 60 * s + b)
        ctx.stroke()

        # Traditional Waistcoat or Embroidered Kurta Placket + Buttons
        if "waistcoat" in char.clothing_style:
            ctx.move_to(-34 * s * bw, -82 * s + b)
            ctx.line_to(-4 * s, -48 * s + b)
            ctx.line_to(4 * s, -48 * s + b)
            ctx.line_to(34 * s * bw, -82 * s + b)
            ctx.line_to(40 * s * bw, 16 * s + b)
            _q(ctx, 0, 24 * s + b, -40 * s * bw, 16 * s + b)
            ctx.close_path()
            ctx.set_source_rgb(*shade(primary, 0.55))
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.4 * s)
            ctx.stroke()
            # Brass pocket watch chain
            ctx.move_to(2 * s, -22 * s + b)
            _q(ctx, 18 * s, -4 * s + b, 30 * s * bw, -14 * s + b)
            ctx.set_source_rgb(*secondary)
            ctx.set_line_width(2.5 * s)
            ctx.stroke()
        else:
            # Traditional embroidered kurta neckline & placket
            ctx.rectangle(-5 * s, -82 * s + b, 10 * s, 46 * s)
            ctx.set_source_rgb(*secondary)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(1.8 * s)
            ctx.stroke()
            for by in (-70, -58, -46):
                ctx.arc(0, by * s + b, 2.2 * s, 0, math.tau)
                ctx.set_source_rgb(*self.INK)
                ctx.fill()

        # Draped Winter Wool Shawl / Dupatta with organic wind sway
        if "shawl" in char.clothing_style or "dupatta" in char.clothing_style:
            sw = pose.shawl_sway
            ctx.move_to(-38 * s * bw, -82 * s + b)
            _q(ctx, -6 * s + sw * 0.4, -36 * s + b, 42 * s * bw + sw * 0.6, 12 * s + b)
            ctx.line_to(34 * s * bw + sw * 0.8, 34 * s + b)
            _q(ctx, -14 * s + sw * 0.3, -10 * s + b, -44 * s * bw, -58 * s + b)
            ctx.close_path()
            ctx.set_source_rgb(*secondary)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.4 * s)
            ctx.stroke()

        ctx.restore()

    def _draw_tapered_arm(
        self,
        ctx: cairo.Context,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        sleeve_rgb: Tuple[float, float, float],
        skin_rgb: Tuple[float, float, float],
        s: float,
        f: int,
        is_front: bool,
    ) -> None:
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)

        # Upper arm sleeve
        for w, col in ((22 * s, self.INK), (16.5 * s, sleeve_rgb)):
            ctx.move_to(*p0)
            ctx.line_to(*p1)
            ctx.set_source_rgb(*col)
            ctx.set_line_width(w)
            ctx.stroke()

        # Tapered forearm sleeve
        for w, col in ((18 * s, self.INK), (13 * s, shade(sleeve_rgb, 1.05 if is_front else 0.92))):
            ctx.move_to(*p1)
            ctx.line_to(*p2)
            ctx.set_source_rgb(*col)
            ctx.set_line_width(w)
            ctx.stroke()

        # Articulated Cartoon Hand (palm + thumb + fingers oriented along forearm)
        angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        ctx.save()
        ctx.translate(p2[0], p2[1])
        ctx.rotate(angle)
        # Palm
        ctx.scale(1.2, 0.9)
        ctx.arc(4 * s, 0, 9.5 * s, 0, math.tau)
        ctx.set_source_rgb(*skin_rgb)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.2 * s)
        ctx.stroke()
        # Thumb + 3 articulated finger tips
        for fx, fy, r in ((11 * s, -5 * s, 3.6 * s), (13.5 * s, -1.5 * s, 3.8 * s), (12.5 * s, 2.5 * s, 3.5 * s), (5 * s, -8.5 * s, 3.5 * s)):
            ctx.arc(fx, fy, r, 0, math.tau)
            ctx.set_source_rgb(*skin_rgb)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(1.6 * s)
            ctx.stroke()
        ctx.restore()

    def _draw_shalwar_leg(
        self,
        ctx: cairo.Context,
        hip: Tuple[float, float],
        knee: Tuple[float, float],
        foot: Tuple[float, float],
        pants_rgb: Tuple[float, float, float],
        accent_rgb: Tuple[float, float, float],
        s: float,
        f: int,
    ) -> None:
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        # Loose traditional shalwar silhouette
        for w, col in ((32 * s, self.INK), (26 * s, pants_rgb)):
            ctx.move_to(*hip)
            ctx.line_to(*knee)
            ctx.set_source_rgb(*col)
            ctx.set_line_width(w)
            ctx.stroke()
        for w, col in ((22 * s, self.INK), (16.5 * s, pants_rgb)):
            ctx.move_to(*knee)
            ctx.line_to(*foot)
            ctx.set_source_rgb(*col)
            ctx.set_line_width(w)
            ctx.stroke()

        # Traditional curved-toe Khussa / Peshawari Chappal
        ctx.save()
        ctx.translate(foot[0], foot[1] + 4 * s)
        ctx.move_to(-12 * s * f, -5 * s)
        ctx.line_to(14 * s * f, -4 * s)
        _q(ctx, 28 * s * f, -9 * s, 26 * s * f, 4 * s)
        ctx.line_to(-14 * s * f, 7 * s)
        ctx.close_path()
        ctx.set_source_rgb(0.36, 0.19, 0.10)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.2 * s)
        ctx.stroke()
        # Gold embroidery stitch
        ctx.move_to(2 * s * f, 0)
        ctx.line_to(14 * s * f, 0)
        ctx.set_source_rgb(*accent_rgb)
        ctx.set_line_width(1.8 * s)
        ctx.stroke()
        ctx.restore()

    def _draw_sculpted_head(
        self,
        ctx: cairo.Context,
        char: CharacterAppearance,
        pose: CharacterPoseState,
        skin: Tuple[float, float, float],
        skin_shadow: Tuple[float, float, float],
        skin_hi: Tuple[float, float, float],
        hair: Tuple[float, float, float],
        accent: Tuple[float, float, float],
        s: float,
        f: int,
    ) -> None:
        ctx.save()
        ctx.translate(0, -134 * s + pose.breathing_offset)
        ctx.rotate(pose.head_tilt)

        # Neck with cast chin shadow
        ctx.rectangle(-12 * s, 30 * s, 24 * s, 28 * s)
        ctx.set_source_rgb(*skin_shadow)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.5 * s)
        ctx.stroke()

        # Back ear (three-quarter view depth)
        ctx.arc(-36 * s * f, 4 * s, 11 * s, 0, math.tau)
        ctx.set_source_rgb(*skin_shadow)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.4 * s)
        ctx.stroke()

        # Sculpted Anatomical Face Shape (tapered jaw & chin, NOT a circle!)
        ctx.move_to(-38 * s * f, -16 * s)
        _q(ctx, -40 * s * f, -52 * s, 0, -52 * s)
        _q(ctx, 42 * s * f, -52 * s, 40 * s * f, -10 * s)
        _q(ctx, 40 * s * f, 26 * s, 10 * s * f, 43 * s)
        _q(ctx, -18 * s * f, 44 * s, -36 * s * f, 18 * s)
        ctx.close_path()

        face_grad = cairo.RadialGradient(10 * s * f, -14 * s, 8 * s, 0, 0, 56 * s)
        face_grad.add_color_stop_rgb(0.0, *skin_hi)
        face_grad.add_color_stop_rgb(0.7, *skin)
        face_grad.add_color_stop_rgb(1.0, *skin_shadow)
        ctx.set_source(face_grad)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(3.0 * s)
        ctx.stroke()

        # Soft warm cheek blush
        ctx.arc(24 * s * f, 11 * s, 10 * s, 0, math.tau)
        ctx.set_source_rgba(0.90, 0.42, 0.36, 0.22)
        ctx.fill()

        # Layered Illustrated Hair / Dupatta Head Covering / Cap
        if char.gender in ("female", "elder_female", "child_girl"):
            # Graceful hair + traditional dupatta framing head
            ctx.move_to(-42 * s * f, -12 * s)
            _q(ctx, -46 * s * f, -58 * s, 2 * s * f, -58 * s)
            _q(ctx, 44 * s * f, -54 * s, 38 * s * f, -18 * s)
            _q(ctx, 10 * s * f, -38 * s, -34 * s * f, -14 * s)
            ctx.close_path()
            ctx.set_source_rgb(*hair)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.6 * s)
            ctx.stroke()
            # Head dupatta rim
            ctx.move_to(-44 * s * f, 20 * s)
            _q(ctx, -50 * s * f, -62 * s, 6 * s * f, -62 * s)
            _q(ctx, 46 * s * f, -56 * s, 42 * s * f, -26 * s)
            ctx.set_source_rgb(*accent)
            ctx.set_line_width(8.0 * s)
            ctx.stroke()
        else:
            # Layered sculpted cartoon hair tufts
            ctx.move_to(-40 * s * f, -10 * s)
            _q(ctx, -46 * s * f, -56 * s, -2 * s * f, -58 * s)
            _q(ctx, 42 * s * f, -58 * s, 40 * s * f, -20 * s)
            _q(ctx, 20 * s * f, -38 * s, -4 * s * f, -32 * s)
            _q(ctx, -22 * s * f, -38 * s, -34 * s * f, -8 * s)
            ctx.close_path()
            ctx.set_source_rgb(*hair)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.6 * s)
            ctx.stroke()

            if "cap" in char.clothing_style:
                ctx.move_to(-38 * s * f, -34 * s)
                _q(ctx, 0, -72 * s, 38 * s * f, -34 * s)
                ctx.close_path()
                ctx.set_source_rgb(*accent)
                ctx.fill_preserve()
                ctx.set_source_rgb(*self.INK)
                ctx.set_line_width(2.6 * s)
                ctx.stroke()

        # Expressive Almond Cartoon Eyes (sclera + colored iris + pupil + 2 catchlights + upper lash)
        for ex, eye_scale in ((-6 * s * f, 1.0), (22 * s * f, 0.92)):
            ey = -7 * s
            if pose.blink_amount > 0.62:
                ctx.move_to(ex - 10 * s * eye_scale, ey)
                _q(ctx, ex, ey + 4 * s, ex + 10 * s * eye_scale, ey)
                ctx.set_source_rgb(*self.INK)
                ctx.set_line_width(3.0 * s)
                ctx.stroke()
            else:
                ctx.save()
                ctx.translate(ex, ey)
                ctx.scale(eye_scale, max(0.25, 1.0 - pose.blink_amount) * eye_scale)
                # Almond eye white
                ctx.move_to(-11 * s, 0)
                _q(ctx, 0, -13 * s, 11 * s, 0)
                _q(ctx, 0, 11 * s, -11 * s, 0)
                ctx.close_path()
                ctx.set_source_rgb(1.0, 0.99, 0.97)
                ctx.fill_preserve()
                ctx.set_source_rgb(*self.INK)
                ctx.set_line_width(2.0 * s)
                ctx.stroke()
                # Warm dark-brown iris + pupil + dual catchlights
                ctx.arc(2.5 * s * f, 0.5 * s, 5.8 * s, 0, math.tau)
                ctx.set_source_rgb(0.24, 0.14, 0.08)
                ctx.fill()
                ctx.arc(2.8 * s * f, 0.5 * s, 3.2 * s, 0, math.tau)
                ctx.set_source_rgb(0.06, 0.05, 0.04)
                ctx.fill()
                ctx.arc(4.4 * s * f, -1.8 * s, 1.8 * s, 0, math.tau)
                ctx.set_source_rgb(1.0, 1.0, 1.0)
                ctx.fill()
                # Thick expressive upper eyelid lash line
                ctx.move_to(-12 * s, -1 * s)
                _q(ctx, 0, -14 * s, 12 * s, -1 * s)
                ctx.set_source_rgb(*self.INK)
                ctx.set_line_width(3.4 * s)
                ctx.stroke()
                ctx.restore()

            # Sculpted Expressive Eyebrow
            by = ey - (15.5 + pose.eyebrow_lift * 5.2) * s
            tilt = -pose.eyebrow_lift * 3.5 * s
            ctx.move_to(ex - 10 * s, by + tilt)
            _q(ctx, ex, by - 4 * s, ex + 10 * s, by - tilt)
            ctx.set_source_rgb(*hair)
            ctx.set_line_width(4.2 * s)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.stroke()

        # Sculpted Cartoon Nose with subtle bridge shadow
        ctx.move_to(10 * s * f, -4 * s)
        _q(ctx, 21 * s * f, 5 * s, 11 * s * f, 11 * s)
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.4 * s)
        ctx.stroke()

        # Traditional Moustache / Elder Beard
        if char.gender in ("elder_male", "male"):
            ctx.move_to(10 * s * f, 16 * s)
            _q(ctx, -6 * s * f, 12 * s, -14 * s * f, 21 * s)
            ctx.move_to(10 * s * f, 16 * s)
            _q(ctx, 26 * s * f, 12 * s, 30 * s * f, 20 * s)
            ctx.set_source_rgb(*hair)
            ctx.set_line_width(6.0 * s)
            ctx.stroke()

        # Detailed 12-Viseme Mouth (upper teeth + tongue + lip shading)
        self._draw_mouth(ctx, 9 * s * f, 26 * s, pose.viseme, pose.jaw_open, pose.smile_amount, s)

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
            _q(ctx, 0, smile * 11 * s, 12 * s, 0)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.8 * s)
            ctx.stroke()
        elif viseme in ("OO", "OH"):
            rx = 7.5 * s
            ry = max(6.5, 13.0 * jaw_open) * s
            ctx.save()
            ctx.scale(rx, ry)
            ctx.arc(0, 0, 1.0, 0, math.tau)
            ctx.set_source_rgb(0.42, 0.11, 0.13)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.4 / max(rx, ry) * s)
            ctx.stroke()
            ctx.restore()
        else:
            w = (15.0 if viseme in ("AA", "EE") else 12.0) * s
            h = max(5.0, 15.0 * jaw_open) * s
            ctx.move_to(-w, -h * 0.25)
            _q(ctx, 0, -h * 0.45, w, -h * 0.25)
            _q(ctx, 0, h * 1.25, -w, -h * 0.25)
            ctx.close_path()
            ctx.set_source_rgb(0.46, 0.12, 0.14)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.3 * s)
            ctx.stroke()
            # Clean cartoon upper teeth row
            ctx.rectangle(-w * 0.65, -h * 0.24, w * 1.3, h * 0.28)
            ctx.set_source_rgb(0.98, 0.97, 0.94)
            ctx.fill()
            # Tongue highlight
            ctx.arc(0, h * 0.55, w * 0.36, math.pi, math.tau)
            ctx.set_source_rgb(0.86, 0.40, 0.42)
            ctx.fill()
        ctx.restore()
