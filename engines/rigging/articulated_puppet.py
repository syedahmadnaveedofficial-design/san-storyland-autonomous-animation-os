from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Tuple

import cairo
import numpy as np
from PIL import Image

from engines.characters.studio import _q, shade
from engines.rigging.skeleton import CharacterPoseState


def _dilate4(mask: np.ndarray) -> np.ndarray:
    """Fast 4-connected binary dilation using pure NumPy."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


class _Affine2D:
    """Lightweight 2D affine matrix matching Cairo's translate/rotate/scale order."""

    __slots__ = ("a", "b", "c", "d", "tx", "ty")

    def __init__(
        self,
        a: float = 1.0,
        b: float = 0.0,
        c: float = 0.0,
        d: float = 1.0,
        tx: float = 0.0,
        ty: float = 0.0,
    ) -> None:
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.tx = tx
        self.ty = ty

    def copy(self) -> "_Affine2D":
        return _Affine2D(self.a, self.b, self.c, self.d, self.tx, self.ty)

    def translate(self, dx: float, dy: float) -> "_Affine2D":
        self.tx += self.a * dx + self.c * dy
        self.ty += self.b * dx + self.d * dy
        return self

    def scale(self, sx: float, sy: float) -> "_Affine2D":
        self.a *= sx
        self.b *= sx
        self.c *= sy
        self.d *= sy
        return self

    def rotate(self, rad: float) -> "_Affine2D":
        ca = math.cos(rad)
        sa = math.sin(rad)
        na = self.a * ca + self.c * sa
        nb = self.b * ca + self.d * sa
        nc = -self.a * sa + self.c * ca
        nd = -self.b * sa + self.d * ca
        self.a, self.b, self.c, self.d = na, nb, nc, nd
        return self

    def apply(self, x: float, y: float) -> Tuple[float, float]:
        return (
            self.a * x + self.c * y + self.tx,
            self.b * x + self.d * y + self.ty,
        )


@dataclass
class ArticulatedPuppetParts:
    """
    Holds the 7 segmented premultiplied Cairo RGBA layers of an illustrated
    2D character along with joint pivot coordinates, crop boxes, skin tone,
    and face anchors for independent hierarchical limb & facial articulation.
    """

    head: cairo.ImageSurface
    torso: cairo.ImageSurface
    left_arm: cairo.ImageSurface
    right_arm: cairo.ImageSurface
    left_leg: cairo.ImageSurface
    right_leg: cairo.ImageSurface
    full_fallback: cairo.ImageSurface
    width: int
    height: int
    skin_rgb: Tuple[float, float, float]
    face_anchor: dict[str, float]
    part_boxes: dict[str, Tuple[int, int, int, int]]
    pivots: dict[str, Tuple[float, float]]
    hand_tips: dict[str, Tuple[float, float]]
    _buffers: list[bytearray] = field(default_factory=list, repr=False)


class ArticulatedPuppetDecomposer:
    """
    Decomposes a full-body transparent RGBA character illustration into 6
    independently articulated anatomical layers (head, torso, left_arm,
    right_arm, left_leg, right_leg) plus full_fallback, with anti-halo edge
    decontamination and soft 6px joint feather overlap.
    """

    FEATHER_PX = 6

    @staticmethod
    def _decontaminate_edges(rgba_u8: np.ndarray) -> np.ndarray:
        """
        Anti-halo edge decontamination:
        1. Erodes 1px white-fringe alpha border adjacent to transparent background.
        2. Replaces near-white semi-transparent edge pixels with their opaque
           interior neighbor color so characters never show white cutout fringes.
        """
        arr = rgba_u8.astype(np.float32)
        h, w, _ = arr.shape
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]

        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

        bg_mask = alpha < 16.0
        if not bg_mask.any():
            return rgba_u8.copy()

        edge1 = _dilate4(bg_mask) & (~bg_mask)
        edge2 = _dilate4(bg_mask | edge1) & (~(bg_mask | edge1))

        # Reliable opaque non-white interior pixels for color bleeding
        interior = (alpha >= 210.0) & (~((lum >= 228.0) & (sat <= 28.0)))

        # Compute 8-connected interior neighbor average RGB (pure NumPy, no wrap)
        rgb_sum = np.zeros((h, w, 3), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        offsets = (
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        )
        for dy, dx in offsets:
            src_y0 = max(0, -dy)
            src_y1 = min(h, h - dy)
            src_x0 = max(0, -dx)
            src_x1 = min(w, w - dx)
            dst_y0 = max(0, dy)
            dst_y1 = min(h, h + dy)
            dst_x0 = max(0, dx)
            dst_x1 = min(w, w + dx)
            if src_y1 <= src_y0 or src_x1 <= src_x0:
                continue
            m = interior[src_y0:src_y1, src_x0:src_x1]
            w_m = m.astype(np.float32)
            rgb_sum[dst_y0:dst_y1, dst_x0:dst_x1] += (
                rgb[src_y0:src_y1, src_x0:src_x1] * w_m[:, :, None]
            )
            cnt[dst_y0:dst_y1, dst_x0:dst_x1] += w_m

        ink_fallback = np.array([42.0, 26.0, 18.0], dtype=np.float32)
        has_nbr = cnt > 0.0
        neighbor_rgb = np.empty_like(rgb)
        neighbor_rgb[:] = ink_fallback
        neighbor_rgb[has_nbr] = rgb_sum[has_nbr] / cnt[has_nbr, None]

        # 1. Erode 1px white-fringe alpha border
        white_fringe_e1 = edge1 & (lum >= 205.0) & (sat <= 42.0)
        alpha[white_fringe_e1] = 0.0

        # 2. Replace semi-transparent or bright halo pixels on edge1 with interior neighbor RGB
        semi_e1 = edge1 & (~white_fringe_e1) & ((alpha < 235.0) | ((lum >= 185.0) & (sat <= 45.0)))
        if semi_e1.any():
            blend = np.where((lum[semi_e1] >= 195.0) & (sat[semi_e1] <= 42.0), 1.0, 0.78)[:, None]
            rgb[semi_e1] = rgb[semi_e1] * (1.0 - blend) + neighbor_rgb[semi_e1] * blend

        # 3. Clean any remaining near-white semi-transparent pixels on edge2
        halo_e2 = edge2 & (alpha < 240.0) & (lum >= 195.0) & (sat <= 42.0)
        if halo_e2.any():
            rgb[halo_e2] = neighbor_rgb[halo_e2]

        alpha_u8 = np.clip(np.rint(alpha), 0, 255).astype(np.uint8)
        rgb_u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        rgb_u8[alpha_u8 == 0] = 0
        return np.dstack([rgb_u8, alpha_u8])

    @staticmethod
    def _analyze_face_and_skin(
        rgba_u8: np.ndarray,
        fallback_skin_rgb: Tuple[float, float, float],
        is_child: bool,
    ) -> Tuple[Tuple[float, float, float], dict[str, float]]:
        h, w, _ = rgba_u8.shape
        alpha = rgba_u8[:, :, 3]

        head_y0 = int(h * 0.06)
        head_y1 = max(head_y0 + 2, int(h * 0.25))
        head_band = alpha[head_y0:head_y1, :] > 40
        _, xs = np.where(head_band)
        if xs.size > 16:
            head_cx_norm = float(xs.mean()) / float(max(1, w))
            x_low, x_high = np.percentile(xs, [8, 92])
            head_w_norm = max(0.14, min(0.45, float(x_high - x_low) / float(max(1, w))))
        else:
            head_cx_norm = 0.50
            head_w_norm = 0.26

        face_y0 = int(h * 0.12)
        face_y1 = max(face_y0 + 2, int(h * 0.22))
        face_x0 = max(0, int((head_cx_norm - head_w_norm * 0.28) * w))
        face_x1 = min(w, int((head_cx_norm + head_w_norm * 0.28) * w))
        patch = rgba_u8[face_y0:face_y1, face_x0:face_x1]

        skin_rgb = fallback_skin_rgb
        if patch.size > 0:
            p_rgb = patch[:, :, :3].astype(np.float32) / 255.0
            p_a = patch[:, :, 3]
            p_lum = 0.299 * p_rgb[:, :, 0] + 0.587 * p_rgb[:, :, 1] + 0.114 * p_rgb[:, :, 2]
            fb = np.array(fallback_skin_rgb, dtype=np.float32)
            dist = np.linalg.norm(p_rgb - fb[None, None, :], axis=2)
            valid = (p_a > 200) & (p_lum > 0.28) & (p_lum < 0.92) & (dist < 0.35)
            if int(valid.sum()) >= 12:
                med = np.median(p_rgb[valid], axis=0)
                skin_rgb = (
                    float(0.65 * med[0] + 0.35 * fallback_skin_rgb[0]),
                    float(0.65 * med[1] + 0.35 * fallback_skin_rgb[1]),
                    float(0.65 * med[2] + 0.35 * fallback_skin_rgb[2]),
                )

        eye_y_norm = 0.148 if is_child else 0.132
        mouth_y_norm = 0.212 if is_child else 0.192
        face_anchor = {
            "head_cx_norm": head_cx_norm,
            "head_w_norm": head_w_norm,
            "eye_y_norm": eye_y_norm,
            "mouth_y_norm": mouth_y_norm,
            "head_cx_px": head_cx_norm * float(w),
            "head_w_px": head_w_norm * float(w),
            "eye_y_px": eye_y_norm * float(h),
            "mouth_y_px": mouth_y_norm * float(h),
        }
        return skin_rgb, face_anchor

    @staticmethod
    def _extract_feathered_crop(
        rgba_u8: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        *,
        feather_px: int = 6,
        feather_left: bool = False,
        feather_right: bool = False,
        feather_top: bool = False,
        feather_bottom: bool = False,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        h, w, _ = rgba_u8.shape
        cx0 = max(0, min(w - 1, x0))
        cy0 = max(0, min(h - 1, y0))
        cx1 = max(cx0 + 1, min(w, x1))
        cy1 = max(cy0 + 1, min(h, y1))

        crop = rgba_u8[cy0:cy1, cx0:cx1].copy()
        ch, cw, _ = crop.shape
        mask = np.ones((ch, cw), dtype=np.float32)

        def _smooth_ramp(n: int) -> np.ndarray:
            t = (np.arange(n, dtype=np.float32) + 0.5) / float(max(1, n))
            return t * t * (3.0 - 2.0 * t)

        if feather_top and ch > 2:
            n = min(feather_px, ch // 2)
            mask[:n, :] *= _smooth_ramp(n)[:, None]
        if feather_bottom and ch > 2:
            n = min(feather_px, ch // 2)
            mask[ch - n :, :] *= _smooth_ramp(n)[::-1, None]
        if feather_left and cw > 2:
            n = min(feather_px, cw // 2)
            mask[:, :n] *= _smooth_ramp(n)[None, :]
        if feather_right and cw > 2:
            n = min(feather_px, cw // 2)
            mask[:, cw - n :] *= _smooth_ramp(n)[::-1][None, :]

        crop[:, :, 3] = np.clip(
            np.rint(crop[:, :, 3].astype(np.float32) * mask), 0, 255
        ).astype(np.uint8)
        crop[crop[:, :, 3] == 0, :3] = 0
        return crop, (cx0, cy0, cw, ch)

    @staticmethod
    def _rgba_array_to_cairo(
        rgba_u8: np.ndarray,
    ) -> Tuple[cairo.ImageSurface, bytearray]:
        """Converts an RGBA uint8 numpy array to a premultiplied BGRA Cairo surface."""
        rgba = rgba_u8.astype(np.uint16)
        h, w, _ = rgba.shape
        a = rgba[:, :, 3:4]
        rgb_premul = (rgba[:, :, :3] * a + 127) // 255
        bgra = np.empty((h, w, 4), dtype=np.uint8)
        bgra[:, :, 0] = rgb_premul[:, :, 2]
        bgra[:, :, 1] = rgb_premul[:, :, 1]
        bgra[:, :, 2] = rgb_premul[:, :, 0]
        bgra[:, :, 3] = rgba[:, :, 3]
        buf = bytearray(bgra.tobytes())
        surf = cairo.ImageSurface.create_for_data(buf, cairo.FORMAT_ARGB32, w, h, w * 4)
        return surf, buf

    @staticmethod
    def _detect_hand_tip(
        arm_crop: np.ndarray,
        box: Tuple[int, int, int, int],
        is_right: bool,
    ) -> Tuple[float, float]:
        x0, y0, cw, ch = box
        alpha = arm_crop[:, :, 3]
        lower_start = int(ch * 0.58)
        lower_band = alpha[lower_start:, :] > 80
        ys, xs = np.where(lower_band)
        if xs.size >= 10:
            hx = float(x0) + float(np.percentile(xs, 68 if is_right else 32))
            hy = float(y0 + lower_start) + float(np.percentile(ys, 85))
            return (hx, hy)
        return (
            float(x0) + float(cw) * (0.65 if is_right else 0.35),
            float(y0) + float(ch) * 0.85,
        )

    def decompose_rgba_image(
        self,
        rgba_img: Image.Image,
        *,
        fallback_skin_rgb: Tuple[float, float, float] = (0.85, 0.63, 0.47),
        is_child: bool = False,
    ) -> ArticulatedPuppetParts:
        """
        Runs anti-halo edge decontamination and segments the illustrated RGBA
        character into 6 independently articulated anatomical layers with soft
        6px joint feather overlap, plus full_fallback.
        """
        raw_rgba = np.asarray(rgba_img.convert("RGBA"), dtype=np.uint8)
        clean_rgba = self._decontaminate_edges(raw_rgba)
        h, w, _ = clean_rgba.shape

        skin_rgb, face_anchor = self._analyze_face_and_skin(
            clean_rgba, fallback_skin_rgb=fallback_skin_rgb, is_child=is_child
        )
        head_cx = face_anchor["head_cx_px"]
        fpx = self.FEATHER_PX

        # Anatomical segmentation with joint overlap + 6px feather:
        # head:      y 0%-27%,   x 0%-100% (pivoted at bottom-center neck joint)
        # torso:     y 23%-60%,  x 24%-76% (pivoted at bottom-center hip joint)
        # left_arm:  y 23%-58%,  x 0%-32%  (pivoted at inner-top shoulder joint)
        # right_arm: y 23%-58%,  x 68%-100% (pivoted at inner-top shoulder joint)
        # left_leg:  y 55%-100%, x 12%-52% (pivoted at top-center left hip)
        # right_leg: y 55%-100%, x 48%-88% (pivoted at top-center right hip)
        head_arr, head_box = self._extract_feathered_crop(
            clean_rgba, 0, 0, w, int(round(h * 0.27)),
            feather_px=fpx, feather_bottom=True,
        )
        torso_arr, torso_box = self._extract_feathered_crop(
            clean_rgba, int(round(w * 0.24)), int(round(h * 0.23)),
            int(round(w * 0.76)), int(round(h * 0.60)),
            feather_px=fpx,
            feather_top=True, feather_bottom=True,
            feather_left=True, feather_right=True,
        )
        l_arm_arr, l_arm_box = self._extract_feathered_crop(
            clean_rgba, 0, int(round(h * 0.23)),
            int(round(w * 0.32)), int(round(h * 0.58)),
            feather_px=fpx,
            feather_top=True, feather_bottom=True, feather_right=True,
        )
        r_arm_arr, r_arm_box = self._extract_feathered_crop(
            clean_rgba, int(round(w * 0.68)), int(round(h * 0.23)),
            w, int(round(h * 0.58)),
            feather_px=fpx,
            feather_top=True, feather_bottom=True, feather_left=True,
        )
        l_leg_arr, l_leg_box = self._extract_feathered_crop(
            clean_rgba, int(round(w * 0.12)), int(round(h * 0.55)),
            int(round(w * 0.52)), h,
            feather_px=fpx,
            feather_top=True, feather_right=True,
        )
        r_leg_arr, r_leg_box = self._extract_feathered_crop(
            clean_rgba, int(round(w * 0.48)), int(round(h * 0.55)),
            int(round(w * 0.88)), h,
            feather_px=fpx,
            feather_top=True, feather_left=True,
        )

        pivots: dict[str, Tuple[float, float]] = {
            "head": (head_cx, float(h) * 0.248),
            "torso": (float(w) * 0.50, float(h) * 0.575),
            "left_arm": (float(w) * 0.295, float(h) * 0.268),
            "right_arm": (float(w) * 0.705, float(h) * 0.268),
            "left_leg": (float(w) * 0.35, float(h) * 0.575),
            "right_leg": (float(w) * 0.65, float(h) * 0.575),
        }

        hand_tips: dict[str, Tuple[float, float]] = {
            "left_arm": self._detect_hand_tip(l_arm_arr, l_arm_box, is_right=False),
            "right_arm": self._detect_hand_tip(r_arm_arr, r_arm_box, is_right=True),
        }

        buffers: list[bytearray] = []
        head_surf, b = self._rgba_array_to_cairo(head_arr)
        buffers.append(b)
        torso_surf, b = self._rgba_array_to_cairo(torso_arr)
        buffers.append(b)
        l_arm_surf, b = self._rgba_array_to_cairo(l_arm_arr)
        buffers.append(b)
        r_arm_surf, b = self._rgba_array_to_cairo(r_arm_arr)
        buffers.append(b)
        l_leg_surf, b = self._rgba_array_to_cairo(l_leg_arr)
        buffers.append(b)
        r_leg_surf, b = self._rgba_array_to_cairo(r_leg_arr)
        buffers.append(b)
        full_surf, b = self._rgba_array_to_cairo(clean_rgba)
        buffers.append(b)

        return ArticulatedPuppetParts(
            head=head_surf,
            torso=torso_surf,
            left_arm=l_arm_surf,
            right_arm=r_arm_surf,
            left_leg=l_leg_surf,
            right_leg=r_leg_surf,
            full_fallback=full_surf,
            width=w,
            height=h,
            skin_rgb=skin_rgb,
            face_anchor=face_anchor,
            part_boxes={
                "head": head_box,
                "torso": torso_box,
                "left_arm": l_arm_box,
                "right_arm": r_arm_box,
                "left_leg": l_leg_box,
                "right_leg": r_leg_box,
            },
            pivots=pivots,
            hand_tips=hand_tips,
            _buffers=buffers,
        )


class ArticulatedPuppetRenderer:
    """
    Renders an `ArticulatedPuppetParts` character with genuine hierarchical
    joint rotations (grounded legs with foot-lock stance phase, breathing &
    emotional torso tilt, IK-driven independent arm gestures returning exact
    world-space hand attachment coordinates, independent neck-pivoted head
    acting, eye blinks, and strict speaker-locked 12-viseme lip-sync).
    """

    INK = (0.16, 0.10, 0.07)

    @staticmethod
    def _clamp(val: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val))

    @staticmethod
    def _blit_part(
        ctx: cairo.Context,
        surface: cairo.ImageSurface,
        box: Tuple[int, int, int, int],
        img_w: int,
        img_h: int,
        sx: float,
        sy: float,
    ) -> None:
        x0, y0, _, _ = box
        draw_x = (float(x0) - float(img_w) * 0.5) * sx
        draw_y = (float(y0) - float(img_h)) * sy
        ctx.save()
        ctx.translate(draw_x, draw_y)
        ctx.scale(sx, sy)
        ctx.set_source_surface(surface, 0.0, 0.0)
        ctx.get_source().set_filter(cairo.FILTER_BILINEAR)
        ctx.paint()
        ctx.restore()

    def _compute_joint_angles(
        self,
        pose: CharacterPoseState,
        *,
        action: str,
        emotion: str,
        is_speaking: bool,
        time_sec: float,
        facing: int,
        scale: float,
        progress: float,
    ) -> dict[str, float]:
        t = time_sec
        act = (action or "talk_open").lower()
        emo = (emotion or "neutral").lower()
        facing_sign = 1 if facing >= 0 else -1
        joints = pose.joints or {}

        # 1. Breathing & emotional torso posture
        breath_wave = math.sin(t * 2.2)
        breath_sy = 1.0 + breath_wave * 0.015
        breath_sx = 1.0 - breath_wave * 0.010
        torso_rad = pose.torso_tilt * 0.65 * facing_sign + math.sin(t * 1.35) * 0.016
        root_dx = 0.0
        root_dy = 0.0

        if emo == "anger":
            torso_rad += 0.095 + math.sin(t * 14.0) * 0.014
            breath_sx *= 1.022
            breath_sy *= 0.985
        elif emo == "sadness":
            torso_rad += 0.085
            breath_sy *= 0.968
            breath_sx *= 1.018
            root_dy += 3.0 * scale
        elif emo == "surprise":
            recoil = math.sin(min(math.pi, (t % 2.4) * 3.2))
            torso_rad -= 0.090 * (0.45 + 0.55 * recoil)
            breath_sy *= 1.035
            breath_sx *= 0.972
        elif emo in ("happiness", "excitement"):
            bounce = abs(math.sin(t * 5.0))
            torso_rad += math.sin(t * 2.5) * 0.032
            breath_sy *= 1.0 + bounce * 0.020
            breath_sx *= 1.0 - bounce * 0.014
        elif emo == "comedy":
            elastic = math.sin(t * 5.8)
            torso_rad += math.cos(t * 2.9) * 0.060
            breath_sy *= 1.0 + elastic * 0.032
            breath_sx *= 1.0 - elastic * 0.025
        elif emo == "affection":
            torso_rad += 0.055 + math.sin(t * 1.8) * 0.022
        elif emo in ("fear", "suspense"):
            torso_rad -= 0.045
            root_dx += math.sin(t * 18.0) * 1.2 * scale
            breath_sy *= 0.978
        elif emo == "realization":
            torso_rad -= 0.035
            breath_sy *= 1.022

        # Action-specific torso leans
        if "stir" in act or "cook" in act or "tea" in act:
            torso_rad += 0.085 + math.sin(t * 5.0) * 0.022
        elif "pour" in act:
            torso_rad += 0.115 + math.sin(t * 2.4) * 0.018
        elif "point" in act:
            torso_rad += 0.065 + math.sin(t * 4.2) * 0.015
        elif "laugh" in act:
            torso_rad -= 0.060 + abs(math.sin(t * 8.0)) * 0.045

        # 2. Grounded independent leg angles with foot-lock stance phase
        left_leg_rad = 0.0
        right_leg_rad = 0.0
        left_leg_lift = 0.0
        right_leg_lift = 0.0

        if "walk" in act or "run" in act:
            is_run = "run" in act
            freq = 6.5 if is_run else 3.8
            max_swing = 0.46 if is_run else 0.30  # ~26 deg run, ~17 deg walk
            phase = t * freq
            s = math.sin(phase)
            c = math.cos(phase)

            # Foot-lock stance phase: when sin(phase) sweeps backward, foot stays
            # grounded (zero lift); opposite leg enters swing phase with slight knee lift.
            left_leg_rad = -s * max_swing
            right_leg_rad = s * max_swing
            left_leg_lift = -max(0.0, c) * (14.0 if is_run else 7.5) * scale
            right_leg_lift = -max(0.0, -c) * (14.0 if is_run else 7.5) * scale

            # Grounded hip drop on double-support so stance foot never floats
            stride_cos = abs(s)
            root_dy += stride_cos * (4.5 if is_run else 2.5) * scale
            torso_rad += (0.11 if is_run else 0.055) + s * 0.022

            travel_span = (210.0 if is_run else 125.0) * scale
            if progress > 0.0:
                root_dx += facing_sign * (progress - 0.5) * travel_span
            else:
                root_dx += facing_sign * math.sin(t * 0.7) * (travel_span * 0.35)
        else:
            # Grounded subtle weight shift (feet planted on floor)
            shift = math.sin(t * 1.1) * 0.018
            left_leg_rad = shift
            right_leg_rad = -shift

        # 3. Independent IK-driven arm angles from pose.joints
        # Rest arm angles in canonical right-facing sprite:
        #   right_arm points down-right (~75 deg from +x -> atan2(dy, dx) ~ 1.31 rad)
        #   left_arm  points down-left  (~105 deg from +x -> atan2(dy, dx) ~ 1.83 rad)
        r_rest = 1.31
        l_rest = 1.83
        right_arm_rad = 0.0
        left_arm_rad = 0.0

        if "r_shoulder" in joints and "r_hand" in joints:
            rs = joints["r_shoulder"]
            rh = joints["r_hand"]
            # Convert IK target into canonical right-facing local space
            if "walk" in act or "run" in act:
                rdx = rh[0] - rs[0]
            else:
                rdx = (rh[0] * facing_sign) - abs(rs[0])
            rdy = rh[1] - rs[1]
            r_ik_angle = math.atan2(rdy, rdx)
            # Negative rotation in Cairo (y-down) raises the right arm forward/up!
            right_arm_rad = self._clamp((r_ik_angle - r_rest) * 0.85, -1.45, 0.85)

        if "l_shoulder" in joints and "l_hand" in joints:
            ls = joints["l_shoulder"]
            lh = joints["l_hand"]
            if "walk" in act or "run" in act:
                ldx = lh[0] - ls[0]
            else:
                ldx = (lh[0] * facing_sign) - (-abs(ls[0]))
            ldy = lh[1] - ls[1]
            l_ik_angle = math.atan2(ldy, ldx)
            left_arm_rad = self._clamp((l_ik_angle - l_rest) * 0.75, -0.95, 1.15)

        # Expressive action refinement for iconic gestures
        if "stir" in act or "cook" in act or "tea" in act:
            right_arm_rad = self._clamp(right_arm_rad - 0.18 + math.sin(t * 5.2) * 0.16, -1.45, 0.65)
            left_arm_rad = self._clamp(left_arm_rad + math.cos(t * 2.6) * 0.06, -0.75, 0.75)
        elif "pour" in act:
            right_arm_rad = self._clamp(right_arm_rad - 0.25 + math.sin(t * 2.4) * 0.10, -1.50, 0.55)
        elif "point" in act:
            right_arm_rad = self._clamp(right_arm_rad - 0.22 + math.sin(t * 4.0) * 0.06, -1.50, 0.45)
        elif is_speaking:
            cadence = max(0.25, pose.jaw_open)
            right_arm_rad = self._clamp(
                right_arm_rad + math.sin(t * 4.2) * 0.14 * cadence, -1.35, 0.75
            )
            left_arm_rad = self._clamp(
                left_arm_rad - math.sin(t * 3.1) * 0.08 * cadence, -0.85, 0.85
            )
        else:
            # Gentle idle breathing sway in arms
            right_arm_rad += math.sin(t * 1.7) * 0.025
            left_arm_rad -= math.sin(t * 1.7) * 0.025

        # 4. Independent neck-pivoted head rotation
        head_rad = pose.head_tilt * 0.90
        if is_speaking:
            cadence = max(0.0, pose.jaw_open)
            head_rad += math.sin(t * 4.4) * (0.045 + 0.055 * cadence)
        else:
            # Active listening nods
            head_rad += math.sin(t * 1.65) * 0.052

        if emo == "surprise":
            head_rad -= 0.085
        elif emo == "sadness":
            head_rad += 0.105
        elif emo == "anger":
            head_rad += 0.055 + math.sin(t * 12.0) * 0.015
        elif emo == "affection":
            head_rad += 0.065 * math.sin(t * 1.4)

        head_rad = self._clamp(head_rad, -0.36, 0.36)
        torso_rad = self._clamp(torso_rad, -0.26, 0.28)

        return {
            "root_dx": root_dx,
            "root_dy": root_dy,
            "torso_rad": torso_rad,
            "breath_sx": breath_sx,
            "breath_sy": breath_sy,
            "left_leg_rad": left_leg_rad,
            "right_leg_rad": right_leg_rad,
            "left_leg_lift": left_leg_lift,
            "right_leg_lift": right_leg_lift,
            "left_arm_rad": left_arm_rad,
            "right_arm_rad": right_arm_rad,
            "head_rad": head_rad,
        }

    def _draw_blink_overlay(
        self,
        ctx: cairo.Context,
        parts: ArticulatedPuppetParts,
        sx: float,
        sy: float,
        blink_amount: float,
    ) -> None:
        if blink_amount <= 0.58:
            return

        fa = parts.face_anchor
        head_cx = (fa["head_cx_px"] - float(parts.width) * 0.5) * sx
        head_w = fa["head_w_px"] * sx
        eye_y = (fa["eye_y_px"] - float(parts.height)) * sy
        eye_r = max(4.5, head_w * 0.13)
        skin_lid = shade(parts.skin_rgb, 0.94)

        for ex in (head_cx - head_w * 0.14, head_cx + head_w * 0.19):
            ctx.save()
            ctx.translate(ex, eye_y)
            ctx.save()
            ctx.scale(1.15, 0.80)
            pat = cairo.RadialGradient(0, 0, eye_r * 0.25, 0, 0, eye_r * 1.15)
            pat.add_color_stop_rgba(0.0, *skin_lid, 0.95)
            pat.add_color_stop_rgba(0.75, *skin_lid, 0.82)
            pat.add_color_stop_rgba(1.0, *skin_lid, 0.0)
            ctx.set_source(pat)
            ctx.arc(0, 0, eye_r * 1.15, 0, math.tau)
            ctx.fill()
            ctx.restore()

            ctx.move_to(-eye_r * 0.9, 0.0)
            _q(ctx, 0.0, eye_r * 0.45, eye_r * 0.9, 0.0)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(max(1.8, head_w * 0.028))
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.stroke()
            ctx.restore()

    def _draw_viseme_mouth_overlay(
        self,
        ctx: cairo.Context,
        parts: ArticulatedPuppetParts,
        sx: float,
        sy: float,
        viseme: str,
        jaw_open: float,
        smile_amount: float,
    ) -> None:
        """
        Draws skin-matched 12-viseme mouth articulation inside the head's local
        transform. Strictly closed/untouched when `viseme == "REST"` or
        `jaw_open < 0.06`.
        """
        if viseme == "REST" or jaw_open < 0.06:
            return

        fa = parts.face_anchor
        head_cx = (fa["head_cx_px"] - float(parts.width) * 0.5) * sx
        head_w = fa["head_w_px"] * sx
        mx = head_cx + head_w * 0.04
        my = (fa["mouth_y_px"] - float(parts.height)) * sy
        ms = max(0.55, head_w / 76.0)

        ctx.save()
        ctx.translate(mx, my)

        # 1. Feathered skin-matched patch covering the static painted resting mouth
        patch_rx = 16.5 * ms
        patch_ry = 12.5 * ms
        ctx.save()
        ctx.scale(patch_rx, patch_ry)
        pat = cairo.RadialGradient(0, 0, 0.35, 0, 0, 1.0)
        pat.add_color_stop_rgba(0.0, *parts.skin_rgb, 0.96)
        pat.add_color_stop_rgba(0.68, *parts.skin_rgb, 0.88)
        pat.add_color_stop_rgba(1.0, *parts.skin_rgb, 0.0)
        ctx.set_source(pat)
        ctx.arc(0, 0, 1.0, 0, math.tau)
        ctx.fill()
        ctx.restore()

        # 2. 12-viseme shapes
        if viseme == "MBP":
            ctx.move_to(-10.5 * ms, 0.0)
            _q(ctx, 0.0, smile_amount * 3.5 * ms, 10.5 * ms, 0.0)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.6 * ms)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.stroke()
        elif viseme == "FV":
            w = 11.5 * ms
            h = max(3.5, 5.5 * jaw_open) * ms
            ctx.rectangle(-w * 0.75, -h * 0.6, w * 1.5, h * 0.9)
            ctx.set_source_rgb(0.98, 0.97, 0.94)
            ctx.fill()
            ctx.move_to(-w, h * 0.35)
            _q(ctx, 0.0, h * 0.95, w, h * 0.35)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.3 * ms)
            ctx.stroke()
        elif viseme in ("OO", "OH", "R"):
            rx = (6.2 if viseme == "OO" else 8.2) * ms
            ry = max(5.5, (11.5 if viseme == "OH" else 8.8) * jaw_open) * ms
            ctx.save()
            ctx.scale(rx, ry)
            ctx.arc(0, 0, 1.0, 0, math.tau)
            ctx.set_source_rgb(0.40, 0.10, 0.12)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.2 / max(rx, ry) * ms)
            ctx.stroke()
            ctx.restore()
            if viseme == "OH":
                ctx.arc(0, ry * 0.35, rx * 0.45, math.pi, math.tau)
                ctx.set_source_rgb(0.84, 0.38, 0.40)
                ctx.fill()
        else:
            wide_map = {
                "AA": 14.5,
                "EE": 15.5,
                "TDNL": 11.5,
                "KG": 12.0,
                "SH": 10.0,
                "CH": 10.5,
            }
            open_map = {
                "AA": 14.0,
                "EE": 8.5,
                "TDNL": 9.0,
                "KG": 11.0,
                "SH": 8.0,
                "CH": 8.5,
            }
            w = wide_map.get(viseme, 12.0) * ms
            h = max(4.5, open_map.get(viseme, 11.0) * jaw_open) * ms

            ctx.move_to(-w, -h * 0.25)
            _q(ctx, 0.0, -h * 0.45, w, -h * 0.25)
            _q(ctx, 0.0, h * 1.22, -w, -h * 0.25)
            ctx.close_path()
            ctx.set_source_rgb(0.44, 0.11, 0.13)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.2 * ms)
            ctx.stroke()

            ctx.rectangle(-w * 0.62, -h * 0.24, w * 1.24, h * 0.28)
            ctx.set_source_rgb(0.98, 0.97, 0.94)
            ctx.fill()

            ctx.arc(0.0, h * 0.54, w * 0.36, math.pi, math.tau)
            ctx.set_source_rgb(0.86, 0.40, 0.42)
            ctx.fill()

        ctx.restore()

    def draw_articulated_puppet(
        self,
        ctx: cairo.Context,
        parts: ArticulatedPuppetParts,
        pose: CharacterPoseState,
        anchor_x: float,
        anchor_y: float,
        scale: float,
        *,
        action: str = "talk_open",
        emotion: str = "neutral",
        is_speaking: bool = False,
        time_sec: float = 0.0,
        facing: int = 1,
        progress: float = 0.0,
        body_width_scale: float = 1.0,
    ) -> dict[str, Any]:
        """
        Renders the 6 anatomical layers hierarchically with genuine independent
        joint rotations and returns exact joint telemetry + world-space hand
        attachment points.
        """
        facing_sign = 1 if facing >= 0 else -1
        target_h = 385.0 * scale
        aspect = float(parts.width) / float(max(1, parts.height))
        target_w = target_h * aspect * body_width_scale
        sx = target_w / float(max(1, parts.width))
        sy = target_h / float(max(1, parts.height))

        feet_x = anchor_x
        feet_y = anchor_y + 180.0 * scale

        def _to_local(pt: Tuple[float, float]) -> Tuple[float, float]:
            return (
                (pt[0] - float(parts.width) * 0.5) * sx,
                (pt[1] - float(parts.height)) * sy,
            )

        l_leg_piv = _to_local(parts.pivots["left_leg"])
        r_leg_piv = _to_local(parts.pivots["right_leg"])
        torso_piv = _to_local(parts.pivots["torso"])
        l_arm_piv = _to_local(parts.pivots["left_arm"])
        r_arm_piv = _to_local(parts.pivots["right_arm"])
        head_piv = _to_local(parts.pivots["head"])
        l_hand_local = _to_local(parts.hand_tips["left_arm"])
        r_hand_local = _to_local(parts.hand_tips["right_arm"])

        ang = self._compute_joint_angles(
            pose,
            action=action,
            emotion=emotion,
            is_speaking=is_speaking,
            time_sec=time_sec,
            facing=facing_sign,
            scale=scale,
            progress=progress,
        )

        # Mirror exact affine chain to compute world-space hand coordinates
        t_root = (
            _Affine2D()
            .translate(feet_x + ang["root_dx"], feet_y + ang["root_dy"])
            .scale(float(facing_sign), 1.0)
        )
        t_torso = (
            t_root.copy()
            .translate(torso_piv[0], torso_piv[1])
            .rotate(ang["torso_rad"])
            .scale(ang["breath_sx"], ang["breath_sy"])
            .translate(-torso_piv[0], -torso_piv[1])
        )
        t_l_arm = (
            t_torso.copy()
            .translate(l_arm_piv[0], l_arm_piv[1])
            .rotate(ang["left_arm_rad"])
            .translate(-l_arm_piv[0], -l_arm_piv[1])
        )
        t_r_arm = (
            t_torso.copy()
            .translate(r_arm_piv[0], r_arm_piv[1])
            .rotate(ang["right_arm_rad"])
            .translate(-r_arm_piv[0], -r_arm_piv[1])
        )
        l_hand_world = t_l_arm.apply(l_hand_local[0], l_hand_local[1])
        r_hand_world = t_r_arm.apply(r_hand_local[0], r_hand_local[1])

        viseme = pose.viseme if is_speaking else "REST"
        jaw_open = pose.jaw_open if is_speaking else 0.0

        # Render hierarchical puppet layers (painter's order: back -> front)
        ctx.save()
        ctx.translate(feet_x + ang["root_dx"], feet_y + ang["root_dy"])
        ctx.scale(float(facing_sign), 1.0)

        # 1. Back leg (left_leg) pivoted at left hip
        ctx.save()
        ctx.translate(l_leg_piv[0], l_leg_piv[1] + ang["left_leg_lift"])
        ctx.rotate(ang["left_leg_rad"])
        ctx.translate(-l_leg_piv[0], -l_leg_piv[1])
        self._blit_part(ctx, parts.left_leg, parts.part_boxes["left_leg"], parts.width, parts.height, sx, sy)
        ctx.restore()

        # 2. Front leg (right_leg) pivoted at right hip
        ctx.save()
        ctx.translate(r_leg_piv[0], r_leg_piv[1] + ang["right_leg_lift"])
        ctx.rotate(ang["right_leg_rad"])
        ctx.translate(-r_leg_piv[0], -r_leg_piv[1])
        self._blit_part(ctx, parts.right_leg, parts.part_boxes["right_leg"], parts.width, parts.height, sx, sy)
        ctx.restore()

        # 3. Torso hierarchy (parent of arms & head)
        ctx.save()
        ctx.translate(torso_piv[0], torso_piv[1])
        ctx.rotate(ang["torso_rad"])
        ctx.scale(ang["breath_sx"], ang["breath_sy"])
        ctx.translate(-torso_piv[0], -torso_piv[1])

        # 3a. Back arm (left_arm) pivoted at left shoulder
        ctx.save()
        ctx.translate(l_arm_piv[0], l_arm_piv[1])
        ctx.rotate(ang["left_arm_rad"])
        ctx.translate(-l_arm_piv[0], -l_arm_piv[1])
        self._blit_part(ctx, parts.left_arm, parts.part_boxes["left_arm"], parts.width, parts.height, sx, sy)
        ctx.restore()

        # 3b. Torso layer
        self._blit_part(ctx, parts.torso, parts.part_boxes["torso"], parts.width, parts.height, sx, sy)

        # 3c. Head layer pivoted at neck + eye blink + strict speaker-locked 12-viseme mouth
        ctx.save()
        ctx.translate(head_piv[0], head_piv[1])
        ctx.rotate(ang["head_rad"])
        ctx.translate(-head_piv[0], -head_piv[1])
        self._blit_part(ctx, parts.head, parts.part_boxes["head"], parts.width, parts.height, sx, sy)
        self._draw_blink_overlay(ctx, parts, sx, sy, pose.blink_amount)
        if is_speaking:
            self._draw_viseme_mouth_overlay(
                ctx, parts, sx, sy, viseme, jaw_open, pose.smile_amount
            )
        ctx.restore()

        # 3d. Front arm (right_arm) pivoted at right shoulder (drawn in front of torso)
        ctx.save()
        ctx.translate(r_arm_piv[0], r_arm_piv[1])
        ctx.rotate(ang["right_arm_rad"])
        ctx.translate(-r_arm_piv[0], -r_arm_piv[1])
        self._blit_part(ctx, parts.right_arm, parts.part_boxes["right_arm"], parts.width, parts.height, sx, sy)
        ctx.restore()

        ctx.restore()  # end torso hierarchy
        ctx.restore()  # end root

        return {
            "head_deg": round(math.degrees(ang["head_rad"]), 2),
            "r_arm_deg": round(math.degrees(ang["right_arm_rad"]), 2),
            "l_arm_deg": round(math.degrees(ang["left_arm_rad"]), 2),
            "leg_stride_deg": round(
                math.degrees(abs(ang["right_leg_rad"] - ang["left_leg_rad"])), 2
            ),
            "r_hand_world": (round(r_hand_world[0], 2), round(r_hand_world[1], 2)),
            "l_hand_world": (round(l_hand_world[0], 2), round(l_hand_world[1], 2)),
        }
