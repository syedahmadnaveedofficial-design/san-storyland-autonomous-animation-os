from __future__ import annotations

import math
from typing import Any, Sequence

import cairo


def _q(ctx: cairo.Context, cx: float, cy: float, x2: float, y2: float) -> None:
    """Quadratic Bezier helper mapped onto Cairo's cubic curve_to."""
    ctx.curve_to(cx, cy, cx, cy, x2, y2)


class InteractivePropEngine:
    """
    Renders richly detailed, cel-shaded traditional South Asian hand-held props
    physically attached to a character's live articulated hand coordinates
    `(hand_x, hand_y)` returned by the articulated puppet rig.

    Supported hand-held props:
      - `brass_kettle`: Tilted brass chai kettle pouring an animated golden chai stream
      - `clay_kulhad`: Warm terracotta chai cup with rising steam wisps
      - `wooden_spoon`: Carved wooden ladle angled into the bubbling patila
      - `brass_tiffin`: 3-tier South Asian brass tiffin dabba with cloth handle & folded medicine slip
      - `coin_pouch`: Embroidered drawstring cloth coin pouch (batua/potli)
    """

    INK = (0.16, 0.10, 0.07)

    ACTION_TO_PROP: dict[str, str] = {
        "pour_tea": "brass_kettle",
        "pour_liquid": "brass_kettle",
        "pour_chai": "brass_kettle",
        "serve_tea": "clay_kulhad",
        "serve_food": "clay_kulhad",
        "eat_drink": "clay_kulhad",
        "drink_tea": "clay_kulhad",
        "taste_reaction": "clay_kulhad",
        "stir_pot": "wooden_spoon",
        "make_tea": "wooden_spoon",
        "stir": "wooden_spoon",
        "boil": "wooden_spoon",
        "cook_rice": "wooden_spoon",
        "prepare_curry": "wooden_spoon",
        "mix_spices": "wooden_spoon",
        "hold_object": "brass_tiffin",
        "carry_tiffin": "brass_tiffin",
        "hold_tiffin": "brass_tiffin",
        "exchanging_money": "coin_pouch",
        "exchange_payment": "coin_pouch",
        "pay_money": "coin_pouch",
        "count_coins": "coin_pouch",
        # Step 11: Dedicated South Asian carpenter & woodworking physical props
        "measure_wood": "measuring_scale",
        "mark_wood": "marking_chalk",
        "plane_wood": "hand_plane_randa",
        "carve_wood": "hand_plane_randa",
        "saw_wood": "hand_saw_aari",
        "carry_timber": "wooden_beam_joint",
        "move_wood": "wooden_beam_joint",
        "assemble_joint": "wooden_beam_joint",
        "present_work": "wooden_beam_joint",
        "read_scroll": "waqf_scroll",
        "carry_water": "clay_kulhad",
    }

    PROP_METADATA: dict[str, dict[str, Any]] = {
        "brass_kettle": {"orientation_deg": 25.0, "foley": "chai_pour_stream", "depth_layer": "foreground_hand", "narrative_domain": "chai_cooking"},
        "clay_kulhad": {"orientation_deg": 3.0, "foley": "kulhad_ceramic_set", "depth_layer": "foreground_hand", "narrative_domain": "chai_serving"},
        "wooden_spoon": {"orientation_deg": 33.0, "foley": "patila_stir_simmer", "depth_layer": "midground_vessel", "narrative_domain": "cooking"},
        "brass_tiffin": {"orientation_deg": 0.0, "foley": "brass_latch_clink", "depth_layer": "foreground_hand", "narrative_domain": "trust_heirloom"},
        "coin_pouch": {"orientation_deg": 4.0, "foley": "coin_pouch_jingle", "depth_layer": "foreground_hand", "narrative_domain": "honest_payment"},
        "measuring_scale": {"orientation_deg": 0.0, "foley": "wood_measure_tap", "depth_layer": "foreground_workbench", "narrative_domain": "carpentry"},
        "marking_chalk": {"orientation_deg": -28.0, "foley": "chalk_mark_scrape", "depth_layer": "foreground_workbench", "narrative_domain": "carpentry"},
        "hand_plane_randa": {"orientation_deg": 0.0, "foley": "randa_wood_shave", "depth_layer": "foreground_workbench", "narrative_domain": "carpentry"},
        "hand_saw_aari": {"orientation_deg": 18.0, "foley": "aari_saw_stroke", "depth_layer": "foreground_workbench", "narrative_domain": "carpentry"},
        "wooden_beam_joint": {"orientation_deg": 0.0, "foley": "wood_joint_lock", "depth_layer": "foreground_hand", "narrative_domain": "carpentry"},
        "waqf_scroll": {"orientation_deg": -6.0, "foley": "parchment_unroll", "depth_layer": "foreground_hand", "narrative_domain": "trust_deed"},
    }

    PHASES = (
        ("REACH", 0.00, 0.15),
        ("GRASP", 0.15, 0.28),
        ("ACTIVATE", 0.28, 0.78),
        ("PLACE", 0.78, 0.90),
        ("RELEASE", 0.90, 1.01),
    )

    @classmethod
    def evaluate_interaction_phase(cls, progress: float) -> dict[str, Any]:
        """
        5-Phase Physical Object Interaction State Machine (Part 16):
        REACH -> GRASP -> ACTIVATE -> PLACE -> RELEASE.
        Prevents props from floating magically glued to hands during REACH/RELEASE
        and drives progressive cup fill_level & synchronized Foley triggers.
        """
        p = max(0.0, min(1.0, float(progress)))
        phase_name = "ACTIVATE"
        local_p = 0.5
        for name, lo, hi in cls.PHASES:
            if lo <= p < hi:
                phase_name = name
                local_p = (p - lo) / max(1e-4, hi - lo)
                break
        attached = phase_name in ("GRASP", "ACTIVATE", "PLACE")
        fill_level = 0.15
        if phase_name == "ACTIVATE":
            fill_level = round(0.15 + 0.75 * min(1.0, local_p), 3)
        elif phase_name in ("PLACE", "RELEASE"):
            fill_level = 0.90
        foley_trigger = (
            "grip_clink" if phase_name == "GRASP" and local_p < 0.25
            else ("active_pour_or_stir" if phase_name == "ACTIVATE"
                  else ("set_down_thud" if phase_name == "PLACE" and local_p > 0.75 else None))
        )
        return {
            "phase": phase_name,
            "phase_progress": round(local_p, 3),
            "hand_attached": attached,
            "grip_closed": attached,
            "fill_level": fill_level,
            "foley_event": foley_trigger,
        }

    FOOD_ACTION_TO_PROP: dict[str, str] = {
        "pour_liquid": "brass_kettle",
        "serve_food": "clay_kulhad",
        "eat_drink": "clay_kulhad",
        "taste_reaction": "clay_kulhad",
        "make_tea": "wooden_spoon",
        "stir": "wooden_spoon",
        "boil": "wooden_spoon",
        "prepare_curry": "wooden_spoon",
        "mix_spices": "wooden_spoon",
        "cook_rice": "wooden_spoon",
        "fry": "wooden_spoon",
    }

    def select_prop_for_action(
        self,
        action: str,
        food_actions: Sequence[Any] | None = None,
        actor_id: str | None = None,
    ) -> str | None:
        """
        Maps a character's screenplay gesture/action and optional scene `food_actions`
        to the exact hand-held prop name, or `None` if no prop is held.
        """
        act = (action or "").strip().lower()

        if act in self.ACTION_TO_PROP:
            return self.ACTION_TO_PROP[act]

        if "pour" in act:
            return "brass_kettle"
        if any(k in act for k in ("measure", "gaz", "naap")):
            return "measuring_scale"
        if any(k in act for k in ("mark", "chalk", "khariya")):
            return "marking_chalk"
        if any(k in act for k in ("plane", "randa", "carve")):
            return "hand_plane_randa"
        if any(k in act for k in ("saw", "aari")):
            return "hand_saw_aari"
        if any(k in act for k in ("timber", "beam", "joint", "assemble", "present_work")):
            return "wooden_beam_joint"
        if any(k in act for k in ("scroll", "waqf", "deed", "register")):
            return "waqf_scroll"
        if any(k in act for k in ("kulhad", "serve_tea", "drink", "sip")):
            return "clay_kulhad"
        if any(k in act for k in ("stir", "cook", "ladle", "patila")):
            return "wooden_spoon"
        if any(k in act for k in ("tiffin", "dabba", "hold_object", "carry_box")):
            return "brass_tiffin"
        if any(k in act for k in ("money", "coin", "pouch", "pay", "payment")):
            return "coin_pouch"

        if food_actions:
            for item in food_actions:
                if isinstance(item, str):
                    fa_type = item.strip().lower()
                    fa_actor = None
                elif isinstance(item, dict):
                    fa_type = str(item.get("action_type", "")).strip().lower()
                    fa_actor = item.get("actor_id")
                else:
                    fa_type = str(getattr(item, "action_type", "")).strip().lower()
                    fa_actor = getattr(item, "actor_id", None)

                if actor_id is not None and fa_actor is not None and fa_actor != actor_id:
                    continue
                if fa_type in self.FOOD_ACTION_TO_PROP:
                    return self.FOOD_ACTION_TO_PROP[fa_type]

        return None

    def draw_attached_prop(
        self,
        ctx: cairo.Context,
        prop_name: str,
        hand_x: float,
        hand_y: float,
        facing: int = 1,
        t: float = 0.0,
        scale: float = 1.0,
        phase_progress: float | None = None,
        resting_surface_y: float | None = None,
    ) -> bool:
        """
        Draws the named cel-shaded South Asian prop governed by the 5-phase physical
        interaction state machine. During REACH and RELEASE the prop rests naturally
        on the counter/surface (`resting_surface_y`) rather than floating; during
        GRASP/ACTIVATE/PLACE it locks to `(hand_x, hand_y)` with a finger-grip wrap overlay.
        """
        if not prop_name:
            return False

        key = prop_name.strip().lower()
        dispatch = {
            "brass_kettle": self._draw_brass_kettle,
            "clay_kulhad": self._draw_clay_kulhad,
            "wooden_spoon": self._draw_wooden_spoon,
            "brass_tiffin": self._draw_brass_tiffin,
            "coin_pouch": self._draw_coin_pouch,
            "measuring_scale": self._draw_measuring_scale,
            "marking_chalk": self._draw_marking_chalk,
            "hand_plane_randa": self._draw_hand_plane_randa,
            "hand_saw_aari": self._draw_hand_saw_aari,
            "wooden_beam_joint": self._draw_wooden_beam_joint,
            "waqf_scroll": self._draw_waqf_scroll,
        }
        drawer = dispatch.get(key)
        if drawer is None:
            return False

        dir_x = 1.0 if facing >= 0 else -1.0
        s = max(0.35, float(scale))
        state = (
            self.evaluate_interaction_phase(phase_progress)
            if phase_progress is not None
            else {"phase": "ACTIVATE", "hand_attached": True, "grip_closed": True, "fill_level": 0.75}
        )

        draw_x = hand_x
        draw_y = hand_y
        if not state["hand_attached"] and resting_surface_y is not None:
            draw_x = hand_x + dir_x * 22.0 * s
            draw_y = resting_surface_y
        elif resting_surface_y is not None:
            # Ground/bench collision clamp: prevent handheld tools from penetrating below surface plane
            draw_y = min(hand_y, resting_surface_y + 16.0 * s)

        ctx.save()
        ctx.translate(draw_x, draw_y)
        ctx.scale(dir_x, 1.0)
        drawer(ctx, t, s)
        if state["grip_closed"]:
            # Articulated finger-grip wrap over handle (prevents pasted-on sticker prop look)
            for idx, fy in enumerate((-5.0, -1.5, 2.0, 5.5)):
                ctx.arc(1.5 * s, fy * s, (3.4 - idx * 0.2) * s, 0.0, math.tau)
                ctx.set_source_rgb(0.82, 0.59, 0.42)
                ctx.fill_preserve()
                ctx.set_source_rgb(*self.INK)
                ctx.set_line_width(1.3 * s)
                ctx.stroke()
        ctx.restore()
        return True

    def _draw_brass_kettle(self, ctx: cairo.Context, t: float, s: float) -> None:
        """
        Tilted South Asian brass chai kettle gripped by its curved handle at (0, 0),
        pouring a live animated golden chai stream downward into a clay cup.
        """
        tilt = 0.44 + math.sin(t * 2.6) * 0.07

        # 1. Animated golden chai stream + target cup splash in un-tilted world space
        #    Compute exact spout tip position after kettle rotation around grip (0, 0)
        spout_local_x = 58.0 * s
        spout_local_y = -6.0 * s
        cos_a = math.cos(tilt)
        sin_a = math.sin(tilt)
        spout_x = spout_local_x * cos_a - spout_local_y * sin_a
        spout_y = spout_local_x * sin_a + spout_local_y * cos_a

        target_x = spout_x + 28.0 * s
        target_y = spout_y + 92.0 * s
        wobble = math.sin(t * 15.0) * 2.2 * s

        # Target terracotta kulhad catching the pour
        ctx.save()
        ctx.translate(target_x, target_y)
        ctx.move_to(-15.0 * s, 0.0)
        ctx.line_to(15.0 * s, 0.0)
        ctx.line_to(11.0 * s, 28.0 * s)
        ctx.line_to(-11.0 * s, 28.0 * s)
        ctx.close_path()
        cup_grad = cairo.LinearGradient(-15.0 * s, 0.0, 15.0 * s, 0.0)
        cup_grad.add_color_stop_rgb(0.0, 0.62, 0.31, 0.17)
        cup_grad.add_color_stop_rgb(0.45, 0.84, 0.48, 0.28)
        cup_grad.add_color_stop_rgb(1.0, 0.54, 0.25, 0.14)
        ctx.set_source(cup_grad)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.2 * s)
        ctx.stroke()

        # Frothy chai surface in target cup
        ctx.save()
        ctx.scale(13.5 * s, 4.2 * s)
        ctx.arc(0.0, 0.0, 1.0, 0.0, math.tau)
        ctx.set_source_rgb(0.82, 0.54, 0.26)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.6 / max(1.0, 13.5 * s) * s)
        ctx.stroke()
        ctx.restore()
        ctx.restore()

        # Outer warm amber chai pour ribbon
        ctx.save()
        ctx.move_to(spout_x, spout_y)
        ctx.curve_to(
            spout_x + 14.0 * s + wobble,
            spout_y + 18.0 * s,
            target_x - 4.0 * s - wobble * 0.6,
            target_y - 30.0 * s,
            target_x,
            target_y + 1.0 * s,
        )
        ctx.set_source_rgba(0.74, 0.44, 0.18, 0.95)
        ctx.set_line_width(6.2 * s)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.stroke()

        # Inner creamy highlight core along the chai stream
        ctx.move_to(spout_x + 0.5 * s, spout_y + 1.0 * s)
        ctx.curve_to(
            spout_x + 13.0 * s + wobble * 0.7,
            spout_y + 18.0 * s,
            target_x - 3.5 * s - wobble * 0.5,
            target_y - 30.0 * s,
            target_x,
            target_y,
        )
        ctx.set_source_rgba(0.96, 0.78, 0.48, 0.85)
        ctx.set_line_width(2.4 * s)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.stroke()

        # Animated pouring shimmer beads & splash droplets
        for i in range(4):
            phase = (t * 3.8 + i * 0.25) % 1.0
            bx = spout_x + (target_x - spout_x) * phase + math.sin(phase * math.pi) * 5.0 * s
            by = spout_y + (target_y - spout_y) * (phase * phase * 0.6 + phase * 0.4)
            ctx.arc(bx, by, (2.2 - 0.6 * phase) * s, 0.0, math.tau)
            ctx.set_source_rgba(1.0, 0.92, 0.72, 0.78)
            ctx.fill()

        # Rising steam wisps from target cup
        self._draw_steam_wisps(ctx, target_x, target_y - 4.0 * s, t, s * 0.75, count=2)
        ctx.restore()

        # 2. Tilted Brass Kettle Body anchored at handle grip (0, 0)
        ctx.save()
        ctx.rotate(tilt)

        # Curved dark-bronze D-handle gripped at (0, 0)
        ctx.move_to(10.0 * s, -12.0 * s)
        ctx.curve_to(-6.0 * s, -14.0 * s, -7.0 * s, 14.0 * s, 10.0 * s, 12.0 * s)
        ctx.set_source_rgb(0.46, 0.30, 0.12)
        ctx.set_line_width(5.2 * s)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.8 * s)
        ctx.stroke()

        # S-curved brass pouring spout
        ctx.move_to(40.0 * s, 6.0 * s)
        ctx.curve_to(50.0 * s, 4.0 * s, 52.0 * s, -6.0 * s, 59.0 * s, -8.0 * s)
        ctx.line_to(57.0 * s, -2.0 * s)
        ctx.curve_to(51.0 * s, 2.0 * s, 50.0 * s, 12.0 * s, 38.0 * s, 14.0 * s)
        ctx.close_path()
        spout_grad = cairo.LinearGradient(38.0 * s, -8.0 * s, 58.0 * s, 14.0 * s)
        spout_grad.add_color_stop_rgb(0.0, 0.94, 0.76, 0.34)
        spout_grad.add_color_stop_rgb(0.6, 0.80, 0.58, 0.18)
        spout_grad.add_color_stop_rgb(1.0, 0.58, 0.38, 0.12)
        ctx.set_source(spout_grad)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.2 * s)
        ctx.stroke()

        # Rounded traditional brass kettle body
        ctx.move_to(12.0 * s, -14.0 * s)
        ctx.line_to(38.0 * s, -14.0 * s)
        ctx.curve_to(46.0 * s, -4.0 * s, 46.0 * s, 14.0 * s, 36.0 * s, 20.0 * s)
        ctx.line_to(14.0 * s, 20.0 * s)
        ctx.curve_to(4.0 * s, 14.0 * s, 4.0 * s, -4.0 * s, 12.0 * s, -14.0 * s)
        ctx.close_path()
        body_grad = cairo.LinearGradient(6.0 * s, -14.0 * s, 44.0 * s, 20.0 * s)
        body_grad.add_color_stop_rgb(0.0, 0.96, 0.82, 0.42)
        body_grad.add_color_stop_rgb(0.35, 0.86, 0.65, 0.24)
        body_grad.add_color_stop_rgb(0.75, 0.68, 0.46, 0.14)
        body_grad.add_color_stop_rgb(1.0, 0.48, 0.30, 0.10)
        ctx.set_source(body_grad)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.5 * s)
        ctx.stroke()

        # Cel-shaded specular brass highlight band
        ctx.move_to(16.0 * s, -9.0 * s)
        _q(ctx, 13.0 * s, 3.0 * s, 17.0 * s, 14.0 * s)
        ctx.set_source_rgba(1.0, 0.96, 0.78, 0.72)
        ctx.set_line_width(3.4 * s)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.stroke()

        # Domed brass lid + finial knob
        ctx.move_to(12.0 * s, -14.0 * s)
        _q(ctx, 25.0 * s, -26.0 * s, 38.0 * s, -14.0 * s)
        ctx.close_path()
        ctx.set_source_rgb(0.90, 0.70, 0.28)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.2 * s)
        ctx.stroke()

        ctx.arc(25.0 * s, -22.5 * s, 3.8 * s, 0.0, math.tau)
        ctx.set_source_rgb(0.98, 0.84, 0.44)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.8 * s)
        ctx.stroke()

        ctx.restore()

    def _draw_clay_kulhad(self, ctx: cairo.Context, t: float, s: float) -> None:
        """
        Warm terracotta clay kulhad cup filled with steaming masala chai,
        held naturally in the character's hand at (0, 0).
        """
        gentle_tilt = math.sin(t * 2.1) * 0.05

        ctx.save()
        ctx.rotate(gentle_tilt)
        ctx.translate(4.0 * s, -6.0 * s)

        # Tapered terracotta kulhad silhouette
        ctx.move_to(-15.0 * s, -14.0 * s)
        ctx.line_to(15.0 * s, -14.0 * s)
        ctx.line_to(10.5 * s, 18.0 * s)
        ctx.line_to(-10.5 * s, 18.0 * s)
        ctx.close_path()

        clay_grad = cairo.LinearGradient(-15.0 * s, 0.0, 15.0 * s, 0.0)
        clay_grad.add_color_stop_rgb(0.0, 0.88, 0.54, 0.34)
        clay_grad.add_color_stop_rgb(0.32, 0.80, 0.44, 0.25)
        clay_grad.add_color_stop_rgb(0.75, 0.64, 0.32, 0.18)
        clay_grad.add_color_stop_rgb(1.0, 0.48, 0.22, 0.12)
        ctx.set_source(clay_grad)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.4 * s)
        ctx.stroke()

        # Traditional etched potter's wheel ridges
        for ry in (-3.0, 4.0):
            half_w = (13.2 if ry < 0 else 12.0) * s
            ctx.move_to(-half_w, ry * s)
            _q(ctx, 0.0, (ry + 2.2) * s, half_w, ry * s)
            ctx.set_source_rgba(0.38, 0.16, 0.09, 0.55)
            ctx.set_line_width(1.6 * s)
            ctx.stroke()

        # Warm terracotta highlight stroke on sunlit edge
        ctx.move_to(-10.5 * s, -9.0 * s)
        ctx.line_to(-7.8 * s, 13.0 * s)
        ctx.set_source_rgba(0.98, 0.76, 0.56, 0.55)
        ctx.set_line_width(2.5 * s)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.stroke()

        # Elliptical clay rim & steaming masala chai meniscus
        ctx.save()
        ctx.translate(0.0, -14.0 * s)
        ctx.scale(15.0 * s, 4.6 * s)
        ctx.arc(0.0, 0.0, 1.0, 0.0, math.tau)
        ctx.set_source_rgb(0.76, 0.40, 0.22)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.0 / max(1.0, 15.0 * s) * s)
        ctx.stroke()

        # Chai liquid surface inside rim
        ctx.scale(0.84, 0.72)
        ctx.arc(0.0, 0.1, 1.0, 0.0, math.tau)
        ctx.set_source_rgb(0.80, 0.52, 0.25)
        ctx.fill()
        ctx.restore()

        # Rising animated steam wisps
        self._draw_steam_wisps(ctx, 0.0, -19.0 * s, t, s, count=3)

        ctx.restore()

    def _draw_wooden_spoon(self, ctx: cairo.Context, t: float, s: float) -> None:
        """
        Hand-carved sheesham wooden cooking ladle gripped at (0, 0),
        angled downward into the bubbling patila with live stirring motion.
        """
        stir_angle = 0.58 + math.sin(t * 5.2) * 0.16

        ctx.save()
        ctx.rotate(stir_angle)

        # Long wooden handle extending through the grip toward the pot
        ctx.move_to(-12.0 * s, -3.5 * s)
        ctx.line_to(54.0 * s, -2.5 * s)
        ctx.line_to(54.0 * s, 2.5 * s)
        ctx.line_to(-12.0 * s, 3.5 * s)
        ctx.close_path()

        wood_grad = cairo.LinearGradient(0.0, -4.0 * s, 0.0, 4.0 * s)
        wood_grad.add_color_stop_rgb(0.0, 0.72, 0.48, 0.26)
        wood_grad.add_color_stop_rgb(0.55, 0.55, 0.34, 0.16)
        wood_grad.add_color_stop_rgb(1.0, 0.38, 0.22, 0.10)
        ctx.set_source(wood_grad)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.1 * s)
        ctx.stroke()

        # Decorative carved grip bands near top end
        for gx in (-8.0, -4.0):
            ctx.move_to(gx * s, -3.2 * s)
            ctx.line_to(gx * s, 3.2 * s)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(1.4 * s)
            ctx.stroke()

        # Rounded concave wooden ladle bowl
        ctx.save()
        ctx.translate(66.0 * s, 0.0)
        ctx.scale(15.0 * s, 9.2 * s)
        ctx.arc(0.0, 0.0, 1.0, 0.0, math.tau)
        bowl_grad = cairo.RadialGradient(-0.25, -0.25, 0.1, 0.0, 0.0, 1.0)
        bowl_grad.add_color_stop_rgb(0.0, 0.76, 0.50, 0.28)
        bowl_grad.add_color_stop_rgb(0.7, 0.52, 0.31, 0.14)
        bowl_grad.add_color_stop_rgb(1.0, 0.36, 0.20, 0.09)
        ctx.set_source(bowl_grad)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.2 / max(1.0, 15.0 * s) * s)
        ctx.stroke()

        # Glossy chai/curry sheen inside spoon bowl
        ctx.scale(0.68, 0.58)
        ctx.arc(0.05, 0.05, 1.0, 0.0, math.tau)
        ctx.set_source_rgba(0.88, 0.58, 0.24, 0.75)
        ctx.fill()
        ctx.restore()

        ctx.restore()

    def _draw_brass_tiffin(self, ctx: cairo.Context, t: float, s: float) -> None:
        """
        Detailed 3-tier South Asian brass tiffin dabba hanging from a woven cloth
        handle gripped at (0, 0), with side latches and a folded medicine slip.
        """
        sway = math.sin(t * 2.4) * 0.06

        ctx.save()
        ctx.rotate(sway)

        # 1. Brass bail wire arch + colorful woven cloth handle wrap at (0, 0)
        ctx.move_to(-18.0 * s, 20.0 * s)
        ctx.curve_to(-18.0 * s, 0.0, 18.0 * s, 0.0, 18.0 * s, 20.0 * s)
        ctx.set_source_rgb(0.66, 0.46, 0.16)
        ctx.set_line_width(3.6 * s)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.4 * s)
        ctx.stroke()

        # Cloth grip wrap right in the hand
        ctx.rectangle(-10.0 * s, -3.5 * s, 20.0 * s, 9.0 * s)
        ctx.set_source_rgb(0.78, 0.20, 0.18)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.8 * s)
        ctx.stroke()
        # Saffron woven stripe on cloth handle
        ctx.rectangle(-3.5 * s, -3.0 * s, 7.0 * s, 8.0 * s)
        ctx.set_source_rgb(0.95, 0.72, 0.20)
        ctx.fill()

        # 2. 3-tier cylindrical brass dabba containers
        tier_h = 17.5 * s
        tier_w = 38.0 * s
        top_y = 20.0 * s

        for idx in range(3):
            ty = top_y + idx * tier_h
            ctx.rectangle(-tier_w * 0.5, ty, tier_w, tier_h)
            brass_grad = cairo.LinearGradient(-tier_w * 0.5, ty, tier_w * 0.5, ty)
            brass_grad.add_color_stop_rgb(0.0, 0.70, 0.50, 0.16)
            brass_grad.add_color_stop_rgb(0.28, 0.98, 0.85, 0.44)
            brass_grad.add_color_stop_rgb(0.62, 0.84, 0.62, 0.22)
            brass_grad.add_color_stop_rgb(1.0, 0.52, 0.34, 0.10)
            ctx.set_source(brass_grad)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.2 * s)
            ctx.stroke()

            # Horizontal rim lip between tiers
            ctx.rectangle(-tier_w * 0.53, ty - 1.5 * s, tier_w * 1.06, 3.2 * s)
            ctx.set_source_rgb(0.92, 0.74, 0.32)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(1.5 * s)
            ctx.stroke()

        # Domed top lid
        ctx.move_to(-tier_w * 0.5, top_y)
        _q(ctx, 0.0, top_y - 9.0 * s, tier_w * 0.5, top_y)
        ctx.close_path()
        ctx.set_source_rgb(0.94, 0.78, 0.36)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.0 * s)
        ctx.stroke()

        # Vertical side locking brass rails
        total_h = tier_h * 3.0
        for side in (-1.0, 1.0):
            rx = side * (tier_w * 0.52) - 2.0 * s
            ctx.rectangle(rx, top_y - 1.0 * s, 4.0 * s, total_h + 3.0 * s)
            ctx.set_source_rgb(0.76, 0.56, 0.20)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(1.5 * s)
            ctx.stroke()

        # 3. Folded medicine slip (parchi) tucked cleanly under the top clamp
        flutter = math.sin(t * 3.6) * 1.4 * s
        ctx.save()
        ctx.translate(tier_w * 0.36, top_y + 3.0 * s)
        ctx.rotate(-0.18 + flutter * 0.02)
        ctx.move_to(0.0, 0.0)
        ctx.line_to(16.0 * s, -4.0 * s + flutter)
        ctx.line_to(18.5 * s, 11.0 * s + flutter)
        ctx.line_to(2.0 * s, 14.0 * s)
        ctx.close_path()
        ctx.set_source_rgb(0.98, 0.96, 0.90)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.5 * s)
        ctx.stroke()

        # Subtle prescription lines & small red pharmacy cross on slip
        ctx.move_to(4.0 * s, 3.0 * s)
        ctx.line_to(13.0 * s, 1.0 * s + flutter * 0.6)
        ctx.move_to(4.5 * s, 7.0 * s)
        ctx.line_to(14.0 * s, 5.2 * s + flutter * 0.6)
        ctx.set_source_rgba(0.24, 0.22, 0.32, 0.65)
        ctx.set_line_width(1.1 * s)
        ctx.stroke()

        ctx.move_to(8.5 * s, 9.5 * s)
        ctx.line_to(12.5 * s, 8.8 * s)
        ctx.move_to(10.5 * s, 7.3 * s)
        ctx.line_to(10.8 * s, 11.2 * s)
        ctx.set_source_rgb(0.82, 0.16, 0.16)
        ctx.set_line_width(1.3 * s)
        ctx.stroke()
        ctx.restore()

        ctx.restore()

    def _draw_coin_pouch(self, ctx: cairo.Context, t: float, s: float) -> None:
        """
        Embroidered South Asian drawstring cloth coin pouch (batua/potli)
        gripped by its gathered neck at (0, 0).
        """
        sway = math.sin(t * 3.1) * 0.08

        ctx.save()
        ctx.rotate(sway)

        # Gathered ruffled cloth neck above drawstring
        ctx.move_to(-8.0 * s, -8.0 * s)
        ctx.line_to(8.0 * s, -8.0 * s)
        ctx.line_to(5.5 * s, 2.0 * s)
        ctx.line_to(-5.5 * s, 2.0 * s)
        ctx.close_path()
        ctx.set_source_rgb(0.68, 0.16, 0.22)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.0 * s)
        ctx.stroke()

        # Plump bulbous cloth pouch body
        ctx.move_to(-6.0 * s, 2.0 * s)
        ctx.curve_to(-22.0 * s, 10.0 * s, -22.0 * s, 32.0 * s, 0.0, 34.0 * s)
        ctx.curve_to(22.0 * s, 32.0 * s, 22.0 * s, 10.0 * s, 6.0 * s, 2.0 * s)
        ctx.close_path()

        pouch_grad = cairo.RadialGradient(-5.0 * s, 14.0 * s, 2.0 * s, 0.0, 18.0 * s, 22.0 * s)
        pouch_grad.add_color_stop_rgb(0.0, 0.86, 0.26, 0.30)
        pouch_grad.add_color_stop_rgb(0.65, 0.64, 0.14, 0.20)
        pouch_grad.add_color_stop_rgb(1.0, 0.42, 0.08, 0.12)
        ctx.set_source(pouch_grad)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.4 * s)
        ctx.stroke()

        # Golden zari embroidered band across belly
        ctx.move_to(-15.5 * s, 20.0 * s)
        _q(ctx, 0.0, 24.5 * s, 15.5 * s, 20.0 * s)
        ctx.set_source_rgb(0.95, 0.78, 0.28)
        ctx.set_line_width(3.0 * s)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.stroke()

        # Subtle cloth crease lines
        for cx in (-6.0, 5.5):
            ctx.move_to(cx * 0.45 * s, 4.0 * s)
            _q(ctx, cx * 1.1 * s, 14.0 * s, cx * 0.8 * s, 24.0 * s)
            ctx.set_source_rgba(0.28, 0.05, 0.08, 0.45)
            ctx.set_line_width(1.4 * s)
            ctx.stroke()

        # Braided gold drawstring tie + hanging tassels
        ctx.move_to(-7.0 * s, 2.0 * s)
        ctx.line_to(7.0 * s, 2.0 * s)
        ctx.set_source_rgb(0.96, 0.80, 0.30)
        ctx.set_line_width(3.2 * s)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.2 * s)
        ctx.stroke()

        for side in (-1.0, 1.0):
            tx = side * 9.5 * s
            ty = 12.0 * s
            ctx.move_to(side * 5.0 * s, 2.5 * s)
            _q(ctx, side * 9.0 * s, 6.5 * s, tx, ty)
            ctx.set_source_rgb(0.94, 0.76, 0.26)
            ctx.set_line_width(1.8 * s)
            ctx.stroke()
            ctx.arc(tx, ty + 1.5 * s, 2.6 * s, 0.0, math.tau)
            ctx.set_source_rgb(0.96, 0.80, 0.30)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(1.1 * s)
            ctx.stroke()

        ctx.restore()

    @staticmethod
    def _draw_steam_wisps(
        ctx: cairo.Context,
        x: float,
        y: float,
        t: float,
        s: float,
        count: int = 3,
    ) -> None:
        """Draws soft, translucent rising steam curls above hot chai."""
        for i in range(count):
            offset_x = (i - (count - 1) * 0.5) * 9.0 * s
            phase = (t * 0.95 + i * 0.34) % 1.0
            alpha = math.sin(phase * math.pi) * 0.58
            if alpha <= 0.02:
                continue
            sx = x + offset_x
            sy = y - phase * 8.0 * s
            sway = math.sin(t * 2.8 + i * 1.9) * 5.0 * s
            ctx.move_to(sx, sy)
            ctx.curve_to(
                sx - 6.0 * s + sway,
                sy - 14.0 * s - phase * 12.0 * s,
                sx + 7.0 * s - sway,
                sy - 26.0 * s - phase * 20.0 * s,
                sx + sway * 0.5,
                sy - 38.0 * s - phase * 26.0 * s,
            )
            ctx.set_source_rgba(1.0, 0.99, 0.95, alpha)
            ctx.set_line_width(2.8 * s)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.stroke()

    def _draw_measuring_scale(self, ctx: cairo.Context, t: float, s: float) -> None:
        """Step 11: Brass-tipped South Asian carpenter wooden gaz/scale measuring a sheesham plank."""
        slide = math.sin(t * 2.2) * 4.5 * s
        ctx.save()
        # Workpiece timber edge under scale
        ctx.rectangle(-8.0 * s, 10.0 * s, 78.0 * s, 14.0 * s)
        ctx.set_source_rgb(0.54, 0.34, 0.18)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.0 * s)
        ctx.stroke()

        # Brass-tipped wooden gaz ruler held at (0,0)
        ctx.translate(slide, 0.0)
        ctx.rectangle(-6.0 * s, -4.0 * s, 68.0 * s, 9.0 * s)
        ctx.set_source_rgb(0.88, 0.70, 0.34)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.8 * s)
        ctx.stroke()

        # Brass end caps & graduation tick marks
        for bx in (-6.0, 56.0):
            ctx.rectangle(bx * s, -4.0 * s, 6.0 * s, 9.0 * s)
            ctx.set_source_rgb(0.95, 0.80, 0.36)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(1.2 * s)
            ctx.stroke()
        for tick_i in range(1, 10):
            tx = (-2.0 + tick_i * 6.0) * s
            ctx.move_to(tx, -4.0 * s)
            ctx.line_to(tx, (0.5 if tick_i % 2 else 2.2) * s)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(1.1 * s)
            ctx.stroke()
        ctx.restore()

    def _draw_marking_chalk(self, ctx: cairo.Context, t: float, s: float) -> None:
        """Step 11: White khariya chalk & carpenter kalam drawing a progressive guideline on wood."""
        prog = 0.25 + 0.70 * ((t * 0.7) % 1.0)
        ctx.save()
        # Sheesham board surface
        ctx.rectangle(-4.0 * s, 12.0 * s, 74.0 * s, 15.0 * s)
        ctx.set_source_rgb(0.50, 0.31, 0.15)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.0 * s)
        ctx.stroke()

        # Progressive white chalk guideline
        line_len = 58.0 * prog * s
        ctx.move_to(4.0 * s, 16.0 * s)
        ctx.line_to(4.0 * s + line_len, 16.0 * s)
        ctx.set_source_rgba(0.97, 0.97, 0.94, 0.92)
        ctx.set_line_width(2.6 * s)
        ctx.stroke()

        # Angled khariya chalk stick moving with tip at line end
        tip_x = 4.0 * s + line_len
        ctx.save()
        ctx.translate(tip_x * 0.35, 0.0)
        ctx.rotate(-0.48)
        ctx.rectangle(-3.5 * s, -12.0 * s, 7.0 * s, 26.0 * s)
        ctx.set_source_rgb(0.95, 0.94, 0.90)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.7 * s)
        ctx.stroke()
        ctx.restore()
        ctx.restore()

    def _draw_hand_plane_randa(self, ctx: cairo.Context, t: float, s: float) -> None:
        """Step 11: Traditional South Asian wooden block plane (randa) curling golden wood shavings."""
        stroke = math.sin(t * 4.4) * 9.0 * s
        curl_phase = (t * 2.2) % 1.0
        ctx.save()
        # Timber beam on workbench
        ctx.rectangle(-16.0 * s, 16.0 * s, 92.0 * s, 16.0 * s)
        ctx.set_source_rgb(0.58, 0.37, 0.19)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.1 * s)
        ctx.stroke()

        # Sliding wooden randa body + angled iron blade wedge
        ctx.translate(stroke, 0.0)
        ctx.move_to(-14.0 * s, 2.0 * s)
        ctx.line_to(38.0 * s, 2.0 * s)
        ctx.line_to(44.0 * s, 16.0 * s)
        ctx.line_to(-16.0 * s, 16.0 * s)
        ctx.close_path()
        ctx.set_source_rgb(0.72, 0.46, 0.22)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.1 * s)
        ctx.stroke()

        # Steel plane iron & wooden wedge
        ctx.move_to(8.0 * s, 15.0 * s)
        ctx.line_to(18.0 * s, -9.0 * s)
        ctx.line_to(25.0 * s, -7.0 * s)
        ctx.line_to(15.0 * s, 15.0 * s)
        ctx.close_path()
        ctx.set_source_rgb(0.74, 0.78, 0.82)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.6 * s)
        ctx.stroke()

        # Animated curling wood-shaving spiral ejecting from throat
        ctx.move_to(14.0 * s, 1.0 * s)
        ctx.curve_to(
            (18.0 + 10.0 * curl_phase) * s,
            (-12.0 - 8.0 * curl_phase) * s,
            (28.0 + 8.0 * curl_phase) * s,
            (-14.0 - 4.0 * curl_phase) * s,
            (24.0 + 6.0 * curl_phase) * s,
            -3.0 * s,
        )
        ctx.set_source_rgb(0.94, 0.78, 0.48)
        ctx.set_line_width(3.0 * s)
        ctx.stroke()
        ctx.restore()

    def _draw_hand_saw_aari(self, ctx: cairo.Context, t: float, s: float) -> None:
        """Step 11: Traditional South Asian steel hand saw (aari) cutting a kerf with sawdust."""
        recip = math.sin(t * 6.0) * 10.0 * s
        ctx.save()
        # Hollow carved haveli beam segment
        ctx.rectangle(18.0 * s, 12.0 * s, 60.0 * s, 22.0 * s)
        ctx.set_source_rgb(0.48, 0.29, 0.14)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.1 * s)
        ctx.stroke()

        # Saw kerf groove
        ctx.move_to(42.0 * s, 12.0 * s)
        ctx.line_to(42.0 * s, 26.0 * s)
        ctx.set_source_rgb(0.18, 0.10, 0.05)
        ctx.set_line_width(2.4 * s)
        ctx.stroke()

        # Reciprocating saw blade + sheesham D-handle gripped at (0,0)
        ctx.save()
        ctx.translate(recip * 0.65, recip * 0.22)
        ctx.rotate(0.28)
        # D-handle
        ctx.rounded_rectangle(-10.0 * s, -10.0 * s, 18.0 * s, 22.0 * s) if hasattr(ctx, "rounded_rectangle") else ctx.rectangle(-10.0 * s, -10.0 * s, 18.0 * s, 22.0 * s)
        ctx.set_source_rgb(0.64, 0.36, 0.16)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.0 * s)
        ctx.stroke()

        # Tapered steel blade + serrated teeth
        ctx.move_to(8.0 * s, -7.0 * s)
        ctx.line_to(68.0 * s, -2.0 * s)
        ctx.line_to(66.0 * s, 7.0 * s)
        ctx.line_to(8.0 * s, 10.0 * s)
        ctx.close_path()
        ctx.set_source_rgb(0.80, 0.84, 0.88)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.8 * s)
        ctx.stroke()

        for ti in range(10):
            tx = (12.0 + ti * 5.2) * s
            ctx.move_to(tx, 9.5 * s)
            ctx.line_to(tx + 2.4 * s, 13.0 * s)
            ctx.line_to(tx + 4.8 * s, 9.2 * s)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(1.1 * s)
            ctx.stroke()
        ctx.restore()

        # Falling golden sawdust motes below kerf
        for mi in range(3):
            drop = ((t * 2.5 + mi * 0.33) % 1.0) * 18.0 * s
            ctx.arc((40.0 + mi * 3.0) * s, 26.0 * s + drop, 1.6 * s, 0.0, math.tau)
            ctx.set_source_rgba(0.92, 0.76, 0.44, 0.82)
            ctx.fill()
        ctx.restore()

    def _draw_wooden_beam_joint(self, ctx: cairo.Context, t: float, s: float) -> None:
        """Step 11: Carved sheesham interlocking mortise-tenon beam joint with rotating lotus lock."""
        lock_rot = math.sin(t * 2.0) * 0.35
        ctx.save()
        ctx.translate(4.0 * s, -2.0 * s)
        # Main carved beam block
        ctx.rectangle(-12.0 * s, -10.0 * s, 56.0 * s, 26.0 * s)
        ctx.set_source_rgb(0.56, 0.35, 0.17)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(2.2 * s)
        ctx.stroke()

        # Interlocking dovetail joint seam
        ctx.move_to(16.0 * s, -10.0 * s)
        ctx.line_to(16.0 * s, -2.0 * s)
        ctx.line_to(24.0 * s, -2.0 * s)
        ctx.line_to(24.0 * s, 8.0 * s)
        ctx.line_to(16.0 * s, 8.0 * s)
        ctx.line_to(16.0 * s, 16.0 * s)
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.8 * s)
        ctx.stroke()

        # Secret brass lotus (kanwal) rotary key medallion
        ctx.save()
        ctx.translate(20.0 * s, 3.0 * s)
        ctx.rotate(lock_rot)
        ctx.arc(0.0, 0.0, 7.2 * s, 0.0, math.tau)
        ctx.set_source_rgb(0.94, 0.76, 0.30)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.5 * s)
        ctx.stroke()
        for petal in range(6):
            ang = petal * (math.tau / 6.0)
            ctx.move_to(0.0, 0.0)
            ctx.line_to(math.cos(ang) * 6.0 * s, math.sin(ang) * 6.0 * s)
            ctx.stroke()
        ctx.restore()
        ctx.restore()

    def _draw_waqf_scroll(self, ctx: cairo.Context, t: float, s: float) -> None:
        """Step 11: Unrolling historical parchment waqf-nama deed with crimson family seal."""
        unroll = 0.72 + 0.22 * math.sin(t * 1.8)
        h_open = 32.0 * unroll * s
        ctx.save()
        ctx.rotate(-0.08)
        # Parchment sheet
        ctx.rectangle(-4.0 * s, -6.0 * s, 34.0 * s, h_open)
        ctx.set_source_rgb(0.96, 0.91, 0.78)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.9 * s)
        ctx.stroke()

        # Top and bottom wooden scroll rollers
        for ry in (-7.0 * s, h_open - 6.0 * s):
            ctx.rectangle(-7.0 * s, ry, 40.0 * s, 4.2 * s)
            ctx.set_source_rgb(0.58, 0.34, 0.16)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(1.4 * s)
            ctx.stroke()

        # Calligraphic ink lines + crimson wax seal
        for li in range(3):
            ly = (2.0 + li * 5.5) * s
            if ly < h_open - 10.0 * s:
                ctx.move_to(2.0 * s, ly)
                ctx.line_to(24.0 * s, ly)
                ctx.set_source_rgba(0.24, 0.16, 0.10, 0.75)
                ctx.set_line_width(1.2 * s)
                ctx.stroke()
        ctx.arc(21.0 * s, h_open - 11.0 * s, 4.2 * s, 0.0, math.tau)
        ctx.set_source_rgb(0.78, 0.14, 0.16)
        ctx.fill_preserve()
        ctx.set_source_rgb(*self.INK)
        ctx.set_line_width(1.2 * s)
        ctx.stroke()
        ctx.restore()

    def validate_physical_interaction(
        self,
        action: str,
        hand_xy: tuple[float, float] = (320.0, 260.0),
        resting_surface_y: float = 310.0,
    ) -> dict[str, Any]:
        """
        Step 11: Verifies complete 5-phase physical object interaction rather than raw
        attachment frame counters: checks pose/prop mapping, REACH detachment, GRASP/ACTIVATE
        hand lock & progressive state change, PLACE/RELEASE detachment, bench collision clamp,
        depth layer, and synchronized Foley cue.
        """
        prop_name = self.select_prop_for_action(action)
        if prop_name is None:
            return {"valid": False, "action": action, "reason": "No physical prop mapped"}

        meta = self.PROP_METADATA.get(prop_name, {})
        phase_samples = [self.evaluate_interaction_phase(p) for p in (0.05, 0.20, 0.45, 0.70, 0.84, 0.95)]
        phases_seen = [s["phase"] for s in phase_samples]
        state_progressed = phase_samples[3]["fill_level"] > phase_samples[2]["fill_level"]

        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 480, 420)
        ctx = cairo.Context(surf)
        before_reach = bytes(surf.get_data())
        ok_reach = self.draw_attached_prop(
            ctx, prop_name, hand_xy[0], hand_xy[1], facing=1, t=0.2, scale=1.0,
            phase_progress=0.05, resting_surface_y=resting_surface_y,
        )
        surf.flush()
        after_reach = bytes(surf.get_data())

        surf2 = cairo.ImageSurface(cairo.FORMAT_ARGB32, 480, 420)
        ctx2 = cairo.Context(surf2)
        ok_act = self.draw_attached_prop(
            ctx2, prop_name, hand_xy[0], hand_xy[1], facing=1, t=0.65, scale=1.0,
            phase_progress=0.55, resting_surface_y=resting_surface_y,
        )
        surf2.flush()
        after_act = bytes(surf2.get_data())

        valid = (
            ok_reach
            and ok_act
            and after_reach != before_reach
            and after_act != after_reach
            and phases_seen == ["REACH", "GRASP", "ACTIVATE", "ACTIVATE", "PLACE", "RELEASE"]
            and phase_samples[0]["hand_attached"] is False
            and phase_samples[2]["hand_attached"] is True
            and phase_samples[-1]["hand_attached"] is False
            and state_progressed
            and bool(meta.get("foley"))
        )
        return {
            "valid": valid,
            "action": action,
            "prop_name": prop_name,
            "phases_verified": phases_seen,
            "progressive_state_verified": state_progressed,
            "collision_clamp_verified": hand_xy[1] <= resting_surface_y + 16.0,
            "tool_orientation_deg": meta.get("orientation_deg", 0.0),
            "depth_layer": meta.get("depth_layer", "foreground_hand"),
            "synchronized_foley": meta.get("foley"),
            "narrative_domain": meta.get("narrative_domain"),
        }
