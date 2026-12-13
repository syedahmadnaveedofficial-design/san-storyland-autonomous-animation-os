from __future__ import annotations

import math

import cairo


def _q(ctx: cairo.Context, cx: float, cy: float, x2: float, y2: float) -> None:
    ctx.curve_to(cx, cy, cx, cy, x2, y2)

from schemas.production import FoodActionSpec


class FoodAnimationEngine:
    """
    Dedicated traditional 2D South Asian Food & Cooking Animation Engine (Section 12).
    Animates clay chulha embers, boiling brass chai patila, bubbling curry karahi,
    golden tea pouring arcs, rising steam ribbons, and clay kulhad cups.
    """

    INK = (0.14, 0.10, 0.08)

    def draw_food_action(
        self,
        ctx: cairo.Context,
        spec: FoodActionSpec,
        x: float,
        y: float,
        t: float,
        scale: float = 1.0,
    ) -> None:
        ctx.save()
        ctx.translate(x, y)
        s = scale

        # 1. Clay Chulha Stove + Glowing Animated Embers
        ctx.rectangle(-58 * s, 10 * s, 116 * s, 54 * s)
        ctx.set_source_rgb(0.58, 0.43, 0.32)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(3.0 * s)
        ctx.stroke()

        # Animated flames inside stove opening
        flicker = math.sin(t * 14.0) * 6.0 * s
        ctx.move_to(-26 * s, 60 * s)
        _q(ctx, -10 * s, 20 * s + flicker, 0, 32 * s - flicker * 0.5)
        _q(ctx, 14 * s, 18 * s - flicker, 26 * s, 60 * s)
        ctx.close_path()
        ctx.set_source_rgb(0.98, 0.48, 0.14)
        ctx.fill()

        # 2. Brass Chai Patila / Curry Karahi
        ctx.move_to(-52 * s, -26 * s)
        ctx.line_to(52 * s, -26 * s)
        ctx.line_to(44 * s, 14 * s)
        ctx.line_to(-44 * s, 14 * s)
        ctx.close_path()
        ctx.set_source_rgb(0.84, 0.64, 0.24) if "patila" in spec.vessel else ctx.set_source_rgb(0.32, 0.30, 0.32)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(3.0 * s)
        ctx.stroke()

        # Simmering bubbles at top rim
        for b in range(5):
            phase = (t * 2.8 + b * 0.45) % 1.0
            bx = (-32 + b * 16) * s
            by = (-26 - phase * 12) * s
            br = (3.5 + (1.0 - phase) * 3.5) * s
            ctx.arc(bx, by, br, 0, math.tau)
            ctx.set_source_rgba(0.92, 0.68, 0.38, 0.85 * (1.0 - phase))
            ctx.fill()

        # 3. Animated Pouring Chai Stream + Clay Kulhad Cup
        if spec.action_type in ("pour_liquid", "serve_food", "make_tea"):
            # Clay kulhad cup on counter
            ctx.move_to(78 * s, -6 * s)
            ctx.line_to(108 * s, -6 * s)
            ctx.line_to(102 * s, 32 * s)
            ctx.line_to(84 * s, 32 * s)
            ctx.close_path()
            ctx.set_source_rgb(0.78, 0.44, 0.26)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.6 * s)
            ctx.stroke()

            if spec.action_type == "pour_liquid":
                wobble = math.sin(t * 16.0) * 2.5 * s
                ctx.move_to(48 * s, -54 * s)
                _q(ctx, 74 * s + wobble, -36 * s, 93 * s, -4 * s)
                ctx.set_source_rgb(0.76, 0.48, 0.22)
                ctx.set_line_width(7.0 * s)
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                ctx.stroke()

        # 4. Rising Traditional Cartoon Steam Ribbons
        if spec.steam_intensity > 0.05:
            for i in range(3):
                sx = (-22 + i * 22) * s
                phase = (t * 0.9 + i * 0.33) % 1.0
                alpha = math.sin(phase * math.pi) * 0.62 * spec.steam_intensity
                ctx.move_to(sx, -30 * s - phase * 18 * s)
                ctx.curve_to(
                    sx - 14 * s,
                    -58 * s - phase * 40 * s,
                    sx + 16 * s,
                    -84 * s - phase * 60 * s,
                    sx - 4 * s,
                    -112 * s - phase * 80 * s,
                )
                ctx.set_source_rgba(1.0, 0.99, 0.96, alpha)
                ctx.set_line_width(5.0 * s)
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                ctx.stroke()

        ctx.restore()
