from __future__ import annotations

import math

import cairo


def _q(ctx: cairo.Context, cx: float, cy: float, x2: float, y2: float) -> None:
    ctx.curve_to(cx, cy, cx, cy, x2, y2)


class SouthAsianEnvironmentStudio:
    """
    Traditional illustrated 2D South Asian environment studio (Section 11).
    Renders separated background, middle-ground, and foreground layers with
    living environmental animation (clouds, drifting winter fog, swaying trees,
    flying birds, warm hanging lanterns, rain/snow).
    """

    INK = (0.16, 0.12, 0.09)

    SKY_PALETTES = {
        "dawn": ((0.96, 0.72, 0.56), (0.99, 0.90, 0.76)),
        "morning": ((0.58, 0.80, 0.94), (0.92, 0.96, 0.99)),
        "afternoon": ((0.44, 0.73, 0.92), (0.96, 0.92, 0.80)),
        "evening": ((0.85, 0.45, 0.34), (0.98, 0.78, 0.48)),
        "night": ((0.08, 0.11, 0.22), (0.16, 0.22, 0.36)),
    }

    def draw_environment(
        self,
        ctx: cairo.Context,
        width: int,
        height: int,
        preset: str,
        time_of_day: str,
        weather: str,
        t: float,
    ) -> None:
        # 1. Sky Gradient (Background Layer)
        top_c, bot_c = self.SKY_PALETTES.get(time_of_day, self.SKY_PALETTES["morning"])
        grad = cairo.LinearGradient(0, 0, 0, height * 0.72)
        grad.add_color_stop_rgb(0.0, *top_c)
        grad.add_color_stop_rgb(1.0, *bot_c)
        ctx.set_source(grad)
        ctx.rectangle(0, 0, width, height)
        ctx.fill()

        # Soft Sun / Moon
        sun_y = height * (0.26 if time_of_day in ("dawn", "evening") else 0.18)
        ctx.arc(width * 0.78, sun_y, 58, 0, math.tau)
        ctx.set_source_rgba(1.0, 0.95, 0.78, 0.85)
        ctx.fill()

        # 2. Animated Drifting Clouds
        for i in range(4):
            cx = ((i * 540 + t * (14 + i * 3)) % (width + 360)) - 180
            cy = 110 + (i % 2) * 55
            self._draw_cloud(ctx, cx, cy, 1.0 + (i % 2) * 0.25)

        # 3. Distant Green Hills / Village Horizon
        ctx.move_to(0, height * 0.68)
        ctx.curve_to(width * 0.25, height * 0.56, width * 0.55, height * 0.64, width, height * 0.58)
        ctx.line_to(width, height)
        ctx.line_to(0, height)
        ctx.close_path()
        ctx.set_source_rgb(0.45, 0.58, 0.42)
        ctx.fill()

        # 4. Middle-Ground South Asian Architecture (Village Houses, Chai Stall, Bazaar)
        self._draw_village_structures(ctx, width, height, preset, t)

        # 5. Swaying Neem/Banyan Tree
        self._draw_swaying_tree(ctx, width * 0.12, height * 0.74, t)

        # 6. Warm Dirt/Brick Courtyard Ground
        ground_grad = cairo.LinearGradient(0, height * 0.72, 0, height)
        ground_grad.add_color_stop_rgb(0.0, 0.76, 0.64, 0.48)
        ground_grad.add_color_stop_rgb(1.0, 0.62, 0.49, 0.36)
        ctx.set_source(ground_grad)
        ctx.rectangle(0, height * 0.72, width, height * 0.28)
        ctx.fill()
        ctx.move_to(0, height * 0.72)
        ctx.line_to(width, height * 0.72)
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(3.0)
        ctx.stroke()

        # 7. Flying Birds in Distance
        for b in range(3):
            bx = ((width * 0.2 + b * 110 + t * 48) % (width + 200)) - 100
            by = 190 + b * 24 + math.sin(t * 5 + b) * 6
            wing = math.sin(t * 10 + b) * 7
            ctx.move_to(bx - 14, by - wing)
            _q(ctx, bx - 6, by - 8, bx, by)
            _q(ctx, bx + 6, by - 8, bx + 14, by - wing)
            ctx.set_source_rgb(0.22, 0.18, 0.16)
            ctx.set_line_width(2.4)
            ctx.stroke()

        # 8. Living Weather Overlay (Winter Fog, Rain, Snow)
        self._draw_weather(ctx, width, height, weather, t)

    def _draw_cloud(self, ctx: cairo.Context, x: float, y: float, s: float) -> None:
        ctx.set_source_rgba(1.0, 0.99, 0.96, 0.78)
        for ox, oy, r in ((-45, 8, 30), (0, -8, 42), (48, 6, 32), (18, 12, 34)):
            ctx.arc(x + ox * s, y + oy * s, r * s, 0, math.tau)
        ctx.fill()

    def _draw_village_structures(
        self, ctx: cairo.Context, width: int, height: int, preset: str, t: float
    ) -> None:
        base_y = height * 0.72
        # Mud-plaster village houses with wooden arched doors
        houses = [
            (width * 0.18, 250, 210, (0.87, 0.76, 0.60)),
            (width * 0.42, 290, 240, (0.91, 0.80, 0.64)),
            (width * 0.68, 270, 225, (0.85, 0.73, 0.57)),
        ]
        for hx, hw, hh, col in houses:
            ctx.rectangle(hx, base_y - hh, hw, hh)
            ctx.set_source_rgb(*col)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(3.0)
            ctx.stroke()

            # Terracotta eaves / roof trim
            ctx.rectangle(hx - 10, base_y - hh - 18, hw + 20, 22)
            ctx.set_source_rgb(0.68, 0.34, 0.22)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.stroke()

            # Arched wooden door
            dx = hx + hw * 0.38
            ctx.rectangle(dx, base_y - 110, 62, 110)
            ctx.set_source_rgb(0.42, 0.25, 0.14)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.stroke()

        # Chai Stall Awning & Flickering Lantern if chai_stall or bazaar
        if "chai" in preset or "bazaar" in preset:
            sx = width * 0.56
            sy = base_y - 255
            # Striped red/cream awning
            for i in range(6):
                ctx.rectangle(sx + i * 52, sy, 52, 42)
                ctx.set_source_rgb(0.78, 0.24, 0.20) if i % 2 == 0 else ctx.set_source_rgb(0.97, 0.91, 0.76)
                ctx.fill_preserve()
                ctx.set_source_rgb(*self.INK)
                ctx.set_line_width(2.0)
                ctx.stroke()
            # Wooden stall counter
            ctx.rectangle(sx + 10, base_y - 96, 290, 96)
            ctx.set_source_rgb(0.54, 0.33, 0.18)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(3.0)
            ctx.stroke()
            # Flickering hanging warm lantern
            flicker = 0.28 + 0.10 * math.sin(t * 11.0)
            lx, ly = sx + 265, sy + 72
            ctx.arc(lx, ly, 44, 0, math.tau)
            ctx.set_source_rgba(1.0, 0.80, 0.28, flicker)
            ctx.fill()
            ctx.arc(lx, ly, 12, 0, math.tau)
            ctx.set_source_rgb(1.0, 0.90, 0.45)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.0)
            ctx.stroke()

    def _draw_swaying_tree(self, ctx: cairo.Context, x: float, y: float, t: float) -> None:
        sway = math.sin(t * 1.6) * 10.0
        # Trunk
        ctx.move_to(x - 24, y)
        _q(ctx, x - 10, y - 130, x + sway * 0.4, y - 240)
        ctx.line_to(x + 28 + sway * 0.4, y - 240)
        _q(ctx, x + 18, y - 130, x + 26, y)
        ctx.close_path()
        ctx.set_source_rgb(0.38, 0.25, 0.15)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(3.0)
        ctx.stroke()
        # Layered leafy canopy
        for ox, oy, r, col in (
            (-48, -260, 74, (0.22, 0.48, 0.24)),
            (46, -255, 70, (0.24, 0.52, 0.26)),
            (0, -315, 86, (0.28, 0.58, 0.28)),
        ):
            ctx.arc(x + ox + sway, y + oy, r, 0, math.tau)
            ctx.set_source_rgb(*col)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(3.0)
            ctx.stroke()

    def _draw_weather(
        self, ctx: cairo.Context, width: int, height: int, weather: str, t: float
    ) -> None:
        if weather == "winter_fog":
            for i in range(3):
                fx = ((i * 700 + t * (28 + i * 8)) % (width + 600)) - 300
                fy = height * (0.62 + i * 0.08)
                ctx.save()
                ctx.translate(fx, fy)
                ctx.scale(4.2, 0.65)
                ctx.arc(0, 0, 95, 0, math.tau)
                ctx.set_source_rgba(0.95, 0.97, 1.0, 0.16)
                ctx.fill()
                ctx.restore()
        elif weather == "rain":
            ctx.set_source_rgba(0.78, 0.88, 0.98, 0.55)
            ctx.set_line_width(2.0)
            for i in range(65):
                rx = ((i * 97 + t * 240) % width)
                ry = ((i * 131 + t * 680) % height)
                ctx.move_to(rx, ry)
                ctx.line_to(rx - 10, ry + 26)
            ctx.stroke()
        elif weather == "snow":
            ctx.set_source_rgba(1.0, 1.0, 1.0, 0.85)
            for i in range(55):
                sx = (i * 113 + math.sin(t * 1.5 + i) * 35) % width
                sy = (i * 89 + t * 90) % height
                ctx.arc(sx, sy, 3.5 + (i % 3), 0, math.tau)
                ctx.fill()
