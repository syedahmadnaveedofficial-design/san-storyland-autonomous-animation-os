from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Tuple

import cairo
import numpy as np
from PIL import Image

from engines.characters.studio import _q, shade
from engines.rigging.skeleton import (
    CharacterPoseState,
    ease_in_out_cubic,
    solve_two_bone_ik,
)


def _dilate4(mask: np.ndarray) -> np.ndarray:
    """Fast 4-connected binary dilation using pure NumPy."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _smooth_1d(vec: np.ndarray, radius: int = 2) -> np.ndarray:
    """Edge-padded 1D triangular smoothing filter using pure NumPy."""
    if vec.size <= 2 or radius <= 0:
        return vec.astype(np.float32, copy=True)
    weights = np.arange(1, radius + 2, dtype=np.float32)
    kernel = np.concatenate([weights, weights[-2::-1]])
    kernel /= float(kernel.sum())
    padded = np.pad(vec.astype(np.float32), (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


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
    Holds the 14-segment contour-aware hierarchical premultiplied Cairo RGBA layers
    of an illustrated 2D character (while preserving backward-compatible composite
    layers `head`, `torso`, `left_arm`, `right_arm`, `left_leg`, `right_leg`, and
    `full_fallback`), along with detected anatomical landmarks, joint pivot
    coordinates, capsule joint-cap metadata, skin/hair tones, and facial rig anchors.
    """

    # Backward-compatible primary composite layers (exact positional order preserved)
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

    # V9.1 14-bone contour-aware articulated sub-limb surfaces with joint-cap discs
    neck: cairo.ImageSurface | None = None
    upper_torso: cairo.ImageSurface | None = None
    pelvis: cairo.ImageSurface | None = None
    l_upper_arm: cairo.ImageSurface | None = None
    l_forearm: cairo.ImageSurface | None = None
    l_hand: cairo.ImageSurface | None = None
    r_upper_arm: cairo.ImageSurface | None = None
    r_forearm: cairo.ImageSurface | None = None
    r_hand: cairo.ImageSurface | None = None
    l_thigh: cairo.ImageSurface | None = None
    l_shin: cairo.ImageSurface | None = None
    l_foot: cairo.ImageSurface | None = None
    r_thigh: cairo.ImageSurface | None = None
    r_shin: cairo.ImageSurface | None = None
    r_foot: cairo.ImageSurface | None = None

    landmarks: dict[str, float] = field(default_factory=dict)
    joint_caps: dict[str, dict[str, Any]] = field(default_factory=dict)
    hair_rgb: Tuple[float, float, float] = (0.14, 0.11, 0.09)
    part_count: int = 14


class ArticulatedPuppetDecomposer:
    """
    Contour-Aware Anatomical Landmark Segmenter & Hidden-Joint Capsule Reconstructor.

    Analyzes the clean RGBA character silhouette (`alpha > 32`) row-by-row and
    column-by-column to detect real anatomical landmarks (`neck_y`, `shoulder_y`,
    `armpit_left_x`, `armpit_right_x`, `pelvis_y`, `crotch_x`, `crotch_y`,
    `elbow_y`, `wrist_y`, `knee_y`, `ankle_y`), segments the character into 14
    articulated hierarchical skeletal layers (plus backward-compatible composite
    surfaces), and synthesizes soft elliptical color-matched joint-cap discs at
    every internal hinge cut so deep 75° elbow or 45° knee bends never expose
    gaps or sharp rectangular corners.
    """

    FEATHER_PX = 6
    PART_COUNT = 14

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

        interior = (alpha >= 210.0) & (~((lum >= 228.0) & (sat <= 28.0)))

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

        white_fringe_e1 = edge1 & (lum >= 205.0) & (sat <= 42.0)
        alpha[white_fringe_e1] = 0.0

        semi_e1 = (
            edge1
            & (~white_fringe_e1)
            & ((alpha < 235.0) | ((lum >= 185.0) & (sat <= 45.0)))
        )
        if semi_e1.any():
            blend = np.where(
                (lum[semi_e1] >= 195.0) & (sat[semi_e1] <= 42.0), 1.0, 0.78
            )[:, None]
            rgb[semi_e1] = rgb[semi_e1] * (1.0 - blend) + neighbor_rgb[semi_e1] * blend

        halo_e2 = edge2 & (alpha < 240.0) & (lum >= 195.0) & (sat <= 42.0)
        if halo_e2.any():
            rgb[halo_e2] = neighbor_rgb[halo_e2]

        alpha_u8 = np.clip(np.rint(alpha), 0, 255).astype(np.uint8)
        rgb_u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        rgb_u8[alpha_u8 == 0] = 0
        return np.dstack([rgb_u8, alpha_u8])

    @staticmethod
    def _detect_anatomical_landmarks(
        clean_rgba: np.ndarray,
        *,
        is_child: bool = False,
        skin_rgb: Tuple[float, float, float] = (0.85, 0.63, 0.47),
    ) -> Tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
        """
        Analyzes the clean RGBA silhouette (`alpha > 32`) row-by-row and
        column-by-column to detect real anatomical landmarks and curved
        lateral contour seams (`seam_left_x`, `seam_right_x`, `leg_split_x`).
        """
        h, w, _ = clean_rgba.shape
        alpha = clean_rgba[:, :, 3]
        fg = alpha > 32
        ys, xs = np.where(fg)

        if xs.size >= 32:
            fg_x0 = int(xs.min())
            fg_x1 = min(w, int(xs.max()) + 1)
            fg_y0 = int(ys.min())
            fg_y1 = min(h, int(ys.max()) + 1)
        else:
            fg_x0, fg_y0, fg_x1, fg_y1 = 0, 0, w, h

        fg_w = max(8.0, float(fg_x1 - fg_x0))
        fg_h = max(16.0, float(fg_y1 - fg_y0))

        # 1. Row-by-row silhouette width profile for neck constriction & shoulder flare
        row_span = np.zeros(h, dtype=np.float32)
        row_cnt = fg.sum(axis=1).astype(np.float32)
        x_idx = np.arange(w, dtype=np.int32)
        for y in range(fg_y0, fg_y1):
            row_m = fg[y]
            if row_m.any():
                rx = x_idx[row_m]
                row_span[y] = float(rx[-1] - rx[0] + 1)
        row_profile = _smooth_1d(0.65 * row_span + 0.35 * row_cnt, radius=3)

        ny_lo = max(0, min(h - 2, int(round(fg_y0 + (0.19 if is_child else 0.16) * fg_h))))
        ny_hi = max(ny_lo + 1, min(h - 1, int(round(fg_y0 + (0.30 if is_child else 0.265) * fg_h))))
        valid_neck_rows = [y for y in range(ny_lo, ny_hi + 1) if row_cnt[y] > 2]
        if valid_neck_rows:
            neck_y = float(min(valid_neck_rows, key=lambda r: float(row_profile[r])))
        else:
            neck_y = float(fg_y0 + (0.245 if is_child else 0.220) * fg_h)
        neck_y = max(
            float(fg_y0 + 0.16 * fg_h),
            min(float(fg_y0 + 0.295 * fg_h), neck_y),
        )

        sy_lo = max(0, min(h - 2, int(round(neck_y + 0.014 * fg_h))))
        sy_hi = max(sy_lo + 1, min(h - 1, int(round(neck_y + 0.075 * fg_h))))
        if sy_hi > sy_lo:
            upper_slice = row_profile[sy_lo : sy_hi + 1]
            peak_w = float(upper_slice.max())
            neck_w = float(row_profile[int(round(neck_y))])
            thresh_w = neck_w + 0.68 * max(1.0, peak_w - neck_w)
            reached = np.where(upper_slice >= thresh_w)[0]
            if reached.size > 0:
                shoulder_y = float(sy_lo + int(reached[0]))
            else:
                shoulder_y = float(neck_y + 0.032 * fg_h)
        else:
            shoulder_y = float(neck_y + 0.032 * fg_h)
        shoulder_y = max(
            neck_y + 2.0,
            min(float(fg_y0 + 0.34 * fg_h), shoulder_y),
        )

        # 2. Column-by-column vertical alpha valleys + ink outline seams for armpits
        mid_band_y0 = max(0, int(round(fg_y0 + 0.08 * fg_h)))
        mid_band_y1 = max(mid_band_y0 + 1, min(h, int(round(fg_y0 + 0.48 * fg_h))))
        _, m_xs = np.where(fg[mid_band_y0:mid_band_y1, :])
        if m_xs.size >= 16:
            torso_cx = float(np.median(m_xs))
        else:
            torso_cx = float(fg_x0) + 0.5 * fg_w
        torso_cx = max(
            float(fg_x0) + 0.34 * fg_w,
            min(float(fg_x0) + 0.66 * fg_w, torso_cx),
        )

        rgb_f = clean_rgba[:, :, :3].astype(np.float32)
        lum_full = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
        ink_full = fg & (lum_full < 92.0)

        ay0 = max(0, min(h - 2, int(round(shoulder_y + 0.025 * fg_h))))
        ay1 = max(ay0 + 1, min(h, int(round(fg_y0 + 0.50 * fg_h))))
        col_alpha = fg[ay0:ay1, :].mean(axis=0).astype(np.float32)
        col_ink = ink_full[ay0:ay1, :].mean(axis=0).astype(np.float32)
        valley_cost = _smooth_1d(col_alpha - 0.48 * col_ink, radius=2)

        lx_lo = max(0, min(w - 2, int(round(fg_x0 + 0.14 * fg_w))))
        lx_hi = max(lx_lo + 1, min(w - 1, int(round(torso_cx - 0.11 * fg_w))))
        if lx_hi > lx_lo:
            armpit_left_x = float(lx_lo + int(np.argmin(valley_cost[lx_lo:lx_hi])))
        else:
            armpit_left_x = float(fg_x0) + 0.28 * fg_w

        rx_lo = max(0, min(w - 2, int(round(torso_cx + 0.11 * fg_w))))
        rx_hi = max(rx_lo + 1, min(w, int(round(fg_x1 - 0.14 * fg_w))))
        if rx_hi > rx_lo:
            armpit_right_x = float(rx_lo + int(np.argmin(valley_cost[rx_lo:rx_hi])))
        else:
            armpit_right_x = float(fg_x0) + 0.72 * fg_w

        min_torso_span = max(6.0, 0.22 * fg_w)
        if armpit_right_x - armpit_left_x < min_torso_span:
            half = 0.5 * min_torso_span
            armpit_left_x = max(float(fg_x0) + 0.16 * fg_w, torso_cx - half)
            armpit_right_x = min(float(fg_x1) - 0.16 * fg_w, torso_cx + half)

        # Trace row-wise curved armpit contour seams
        seam_left_x = np.full(h, armpit_left_x, dtype=np.float32)
        seam_right_x = np.full(h, armpit_right_x, dtype=np.float32)
        drift_max = max(2, int(round(0.055 * fg_w)))
        trace_y0 = max(0, int(round(shoulder_y)))
        trace_y1 = min(h, int(round(fg_y0 + 0.64 * fg_h)))
        for y in range(trace_y0, trace_y1):
            sl0 = max(0, int(round(armpit_left_x)) - drift_max)
            sl1 = min(int(round(torso_cx)) - 2, int(round(armpit_left_x)) + drift_max + 1)
            if sl1 > sl0:
                row_cost = (
                    fg[y, sl0:sl1].astype(np.float32)
                    - 0.55 * ink_full[y, sl0:sl1].astype(np.float32)
                    + 0.15
                    * np.abs(np.arange(sl0, sl1, dtype=np.float32) - armpit_left_x)
                    / float(max(1, drift_max))
                )
                seam_left_x[y] = float(sl0 + int(np.argmin(row_cost)))

            sr0 = max(int(round(torso_cx)) + 2, int(round(armpit_right_x)) - drift_max)
            sr1 = min(w, int(round(armpit_right_x)) + drift_max + 1)
            if sr1 > sr0:
                row_cost_r = (
                    fg[y, sr0:sr1].astype(np.float32)
                    - 0.55 * ink_full[y, sr0:sr1].astype(np.float32)
                    + 0.15
                    * np.abs(np.arange(sr0, sr1, dtype=np.float32) - armpit_right_x)
                    / float(max(1, drift_max))
                )
                seam_right_x[y] = float(sr0 + int(np.argmin(row_cost_r)))

        seam_left_x = _smooth_1d(seam_left_x, radius=5)
        seam_right_x = _smooth_1d(seam_right_x, radius=5)

        # 3. Pelvis & bottom-up crotch split between left and right legs
        py_lo = max(0, min(h - 2, int(round(fg_y0 + 0.47 * fg_h))))
        py_hi = max(py_lo + 1, min(h - 1, int(round(fg_y0 + 0.55 * fg_h))))
        torso_col_l = max(0, int(round(armpit_left_x)))
        torso_col_r = min(w, max(torso_col_l + 2, int(round(armpit_right_x))))
        torso_widths = fg[py_lo : py_hi + 1, torso_col_l:torso_col_r].sum(axis=1)
        if torso_widths.size > 0 and int(torso_widths.max()) > 0:
            pelvis_y = float(py_lo + int(np.argmin(_smooth_1d(torso_widths.astype(np.float32), 2))))
        else:
            pelvis_y = float(fg_y0 + 0.515 * fg_h)
        pelvis_y = max(
            float(fg_y0 + 0.47 * fg_h),
            min(float(fg_y0 + 0.555 * fg_h), pelvis_y),
        )

        cx_lo = max(0, min(w - 2, int(round(torso_cx - 0.16 * fg_w))))
        cx_hi = max(cx_lo + 2, min(w, int(round(torso_cx + 0.16 * fg_w))))
        scan_bot = min(h - 1, int(round(fg_y1 - 0.05 * fg_h)))
        scan_top = max(0, int(round(fg_y0 + 0.52 * fg_h)))

        split_xs: list[float] = []
        split_ys: list[int] = []
        row_split_map: dict[int, float] = {}
        for y in range(scan_bot, scan_top - 1, -1):
            band = fg[y, cx_lo:cx_hi]
            if not (~band).any():
                continue
            gap_indices = np.where(~band)[0] + cx_lo
            valid_gaps = [
                int(gx)
                for gx in gap_indices
                if fg[y, :gx].any() and fg[y, gx + 1 :].any()
            ]
            if valid_gaps:
                gx_med = float(np.median(valid_gaps))
                split_xs.append(gx_med)
                split_ys.append(y)
                row_split_map[y] = gx_med

        if len(split_xs) >= 3:
            crotch_x = float(np.median(split_xs))
            crotch_y = float(min(split_ys))
        else:
            leg_band_y0 = max(0, min(h - 2, int(round(fg_y0 + 0.60 * fg_h))))
            leg_band_y1 = max(leg_band_y0 + 1, min(h, int(round(fg_y1 - 0.04 * fg_h))))
            leg_col_cost = _smooth_1d(
                fg[leg_band_y0:leg_band_y1, cx_lo:cx_hi].mean(axis=0).astype(np.float32)
                - 0.60 * ink_full[leg_band_y0:leg_band_y1, cx_lo:cx_hi].mean(axis=0).astype(np.float32),
                radius=2,
            )
            crotch_x = float(cx_lo + int(np.argmin(leg_col_cost))) if leg_col_cost.size > 0 else torso_cx
            crotch_y = float(fg_y0 + 0.585 * fg_h)

        crotch_x = max(
            torso_cx - 0.13 * fg_w,
            min(torso_cx + 0.13 * fg_w, crotch_x),
        )
        crotch_y = max(
            pelvis_y + 0.025 * fg_h,
            min(float(fg_y0 + 0.70 * fg_h), crotch_y),
        )

        leg_split_x = np.full(h, crotch_x, dtype=np.float32)
        for y, gx in row_split_map.items():
            leg_split_x[y] = float(max(crotch_x - 0.10 * fg_w, min(crotch_x + 0.10 * fg_w, gx)))
        leg_split_x = _smooth_1d(leg_split_x, radius=5)

        # 4. Arm landmarks (elbow_y, wrist_y) & Leg landmarks (knee_y, ankle_y)
        yy_grid, xx_grid = np.ogrid[:h, :w]
        l_arm_region = (
            fg
            & (yy_grid >= int(round(shoulder_y)))
            & (yy_grid <= int(round(fg_y0 + 0.68 * fg_h)))
            & (xx_grid <= seam_left_x[:, None])
        )
        r_arm_region = (
            fg
            & (yy_grid >= int(round(shoulder_y)))
            & (yy_grid <= int(round(fg_y0 + 0.68 * fg_h)))
            & (xx_grid >= seam_right_x[:, None])
        )

        def _arm_bottom(mask_arm: np.ndarray) -> float:
            ays, _ = np.where(mask_arm)
            if ays.size >= 12:
                bot = float(np.percentile(ays, 97))
                return max(
                    float(shoulder_y + 0.20 * fg_h),
                    min(float(fg_y0 + 0.67 * fg_h), bot),
                )
            return float(fg_y0 + 0.575 * fg_h)

        l_arm_bot_y = _arm_bottom(l_arm_region)
        r_arm_bot_y = _arm_bottom(r_arm_region)
        avg_arm_bot_y = 0.5 * (l_arm_bot_y + r_arm_bot_y)

        skin_vec = np.array(skin_rgb, dtype=np.float32) * 255.0

        def _detect_elbow_and_wrist(mask_arm: np.ndarray, arm_bot: float) -> Tuple[float, float]:
            arm_span = max(12.0, arm_bot - shoulder_y)
            arm_widths = _smooth_1d(mask_arm.sum(axis=1).astype(np.float32), radius=2)

            ey_lo = max(0, min(h - 2, int(round(shoulder_y + 0.41 * arm_span))))
            ey_hi = max(ey_lo + 1, min(h - 1, int(round(shoulder_y + 0.54 * arm_span))))
            valid_e = [y for y in range(ey_lo, ey_hi + 1) if arm_widths[y] > 1.0]
            if valid_e:
                ey = float(min(valid_e, key=lambda r: float(arm_widths[r])))
            else:
                ey = float(shoulder_y + 0.475 * arm_span)

            wy_lo = max(0, min(h - 2, int(round(shoulder_y + 0.71 * arm_span))))
            wy_hi = max(wy_lo + 1, min(h - 1, int(round(shoulder_y + 0.85 * arm_span))))
            best_wy = float(shoulder_y + 0.785 * arm_span)
            best_score = 1e9
            for y in range(wy_lo, wy_hi + 1):
                if arm_widths[y] <= 1.0:
                    continue
                cols = mask_arm[y]
                if not cols.any():
                    continue
                px_rgb = rgb_f[y, cols]
                skin_dist = float(np.linalg.norm(px_rgb.mean(axis=0) - skin_vec))
                score = float(arm_widths[y]) + 0.035 * skin_dist
                if score < best_score:
                    best_score = score
                    best_wy = float(y)
            wy = max(ey + 4.0, best_wy)
            return ey, wy

        l_elbow_y, l_wrist_y = _detect_elbow_and_wrist(l_arm_region, l_arm_bot_y)
        r_elbow_y, r_wrist_y = _detect_elbow_and_wrist(r_arm_region, r_arm_bot_y)
        elbow_y = 0.5 * (l_elbow_y + r_elbow_y)
        wrist_y = 0.5 * (l_wrist_y + r_wrist_y)

        leg_top = pelvis_y
        leg_span = max(16.0, float(fg_y1) - leg_top)
        leg_fg = fg & (yy_grid >= int(round(leg_top)))
        l_leg_widths = _smooth_1d((leg_fg & (xx_grid <= leg_split_x[:, None])).sum(axis=1).astype(np.float32), 2)
        r_leg_widths = _smooth_1d((leg_fg & (xx_grid >= leg_split_x[:, None])).sum(axis=1).astype(np.float32), 2)
        mean_leg_w = 0.5 * (l_leg_widths + r_leg_widths)

        ky_lo = max(0, min(h - 2, int(round(leg_top + 0.45 * leg_span))))
        ky_hi = max(ky_lo + 1, min(h - 1, int(round(leg_top + 0.56 * leg_span))))
        valid_k = [y for y in range(ky_lo, ky_hi + 1) if mean_leg_w[y] > 1.5]
        if valid_k:
            knee_y = float(min(valid_k, key=lambda r: float(mean_leg_w[r])))
        else:
            knee_y = float(leg_top + 0.505 * leg_span)

        aky_lo = max(0, min(h - 2, int(round(leg_top + 0.80 * leg_span))))
        aky_hi = max(aky_lo + 1, min(h - 1, int(round(leg_top + 0.91 * leg_span))))
        valid_ak = [y for y in range(aky_lo, aky_hi + 1) if mean_leg_w[y] > 1.5]
        if valid_ak:
            ankle_y = float(min(valid_ak, key=lambda r: float(mean_leg_w[r])))
        else:
            ankle_y = float(leg_top + 0.865 * leg_span)
        ankle_y = max(knee_y + 6.0, min(float(fg_y1) - 3.0, ankle_y))

        landmarks: dict[str, float] = {
            "fg_x0": float(fg_x0),
            "fg_y0": float(fg_y0),
            "fg_x1": float(fg_x1),
            "fg_y1": float(fg_y1),
            "torso_cx": round(torso_cx, 2),
            "neck_y": round(neck_y, 2),
            "shoulder_y": round(shoulder_y, 2),
            "armpit_left_x": round(armpit_left_x, 2),
            "armpit_right_x": round(armpit_right_x, 2),
            "pelvis_y": round(pelvis_y, 2),
            "crotch_x": round(crotch_x, 2),
            "crotch_y": round(crotch_y, 2),
            "elbow_y": round(elbow_y, 2),
            "l_elbow_y": round(l_elbow_y, 2),
            "r_elbow_y": round(r_elbow_y, 2),
            "wrist_y": round(wrist_y, 2),
            "l_wrist_y": round(l_wrist_y, 2),
            "r_wrist_y": round(r_wrist_y, 2),
            "l_arm_bot_y": round(l_arm_bot_y, 2),
            "r_arm_bot_y": round(r_arm_bot_y, 2),
            "arm_bot_y": round(avg_arm_bot_y, 2),
            "knee_y": round(knee_y, 2),
            "ankle_y": round(ankle_y, 2),
            "sole_y": float(fg_y1),
        }
        return landmarks, seam_left_x, seam_right_x, leg_split_x

    @staticmethod
    def _analyze_face_and_skin(
        rgba_u8: np.ndarray,
        fallback_skin_rgb: Tuple[float, float, float],
        is_child: bool,
    ) -> Tuple[Tuple[float, float, float], dict[str, float]]:
        h, w, _ = rgba_u8.shape
        alpha = rgba_u8[:, :, 3]
        fg = alpha > 32
        ys, xs_all = np.where(fg)
        fg_y0 = int(ys.min()) if ys.size >= 16 else int(h * 0.04)
        fg_y1 = int(ys.max()) + 1 if ys.size >= 16 else h
        fg_h = max(16, fg_y1 - fg_y0)

        head_y0 = max(0, int(fg_y0 + fg_h * 0.02))
        head_y1 = max(head_y0 + 2, min(h, int(fg_y0 + fg_h * (0.25 if is_child else 0.22))))
        head_band = alpha[head_y0:head_y1, :] > 40
        _, xs = np.where(head_band)
        if xs.size > 16:
            head_cx_norm = float(xs.mean()) / float(max(1, w))
            x_low, x_high = np.percentile(xs, [8, 92])
            head_w_norm = max(0.14, min(0.45, float(x_high - x_low) / float(max(1, w))))
        else:
            head_cx_norm = 0.50
            head_w_norm = 0.26

        face_y0 = max(0, int(fg_y0 + fg_h * 0.08))
        face_y1 = max(face_y0 + 2, min(h, int(fg_y0 + fg_h * (0.21 if is_child else 0.19))))
        face_x0 = max(0, int((head_cx_norm - head_w_norm * 0.28) * w))
        face_x1 = min(w, max(face_x0 + 2, int((head_cx_norm + head_w_norm * 0.28) * w)))
        patch = rgba_u8[face_y0:face_y1, face_x0:face_x1]

        skin_rgb = fallback_skin_rgb
        if patch.size > 0:
            p_rgb = patch[:, :, :3].astype(np.float32) / 255.0
            p_a = patch[:, :, 3]
            p_lum = (
                0.299 * p_rgb[:, :, 0]
                + 0.587 * p_rgb[:, :, 1]
                + 0.114 * p_rgb[:, :, 2]
            )
            fb = np.array(fallback_skin_rgb, dtype=np.float32)
            dist = np.linalg.norm(p_rgb - fb[None, None, :], axis=2)
            valid = (p_a > 200) & (p_lum > 0.24) & (p_lum < 0.93) & (dist < 0.38)
            if int(valid.sum()) >= 12:
                med = np.median(p_rgb[valid], axis=0)
                skin_rgb = (
                    float(0.65 * med[0] + 0.35 * fallback_skin_rgb[0]),
                    float(0.65 * med[1] + 0.35 * fallback_skin_rgb[1]),
                    float(0.65 * med[2] + 0.35 * fallback_skin_rgb[2]),
                )

        eye_rel = 0.132 if is_child else 0.118
        mouth_rel = 0.194 if is_child else 0.174
        eye_y_px = float(fg_y0) + eye_rel * float(fg_h)
        mouth_y_px = float(fg_y0) + mouth_rel * float(fg_h)

        # Refine eye_y_px from actual dark pupil/lash scanlines inside upper face
        eye_scan_y0 = max(0, int(round(fg_y0 + 0.085 * fg_h)))
        eye_scan_y1 = max(eye_scan_y0 + 2, min(h, int(round(fg_y0 + 0.165 * fg_h))))
        eye_patch = rgba_u8[eye_scan_y0:eye_scan_y1, face_x0:face_x1]
        if eye_patch.size > 0:
            ep_rgb = eye_patch[:, :, :3].astype(np.float32)
            ep_lum = 0.299 * ep_rgb[:, :, 0] + 0.587 * ep_rgb[:, :, 1] + 0.114 * ep_rgb[:, :, 2]
            dark_mask = (eye_patch[:, :, 3] > 200) & (ep_lum < 72.0)
            dys, _ = np.where(dark_mask)
            if dys.size >= 8:
                detected_eye_y = float(eye_scan_y0) + float(np.median(dys))
                if abs(detected_eye_y - eye_y_px) <= 0.032 * float(fg_h):
                    eye_y_px = 0.55 * detected_eye_y + 0.45 * eye_y_px
                    mouth_y_px = max(eye_y_px + 0.042 * float(fg_h), mouth_y_px)

        eye_y_norm = eye_y_px / float(max(1, h))
        mouth_y_norm = mouth_y_px / float(max(1, h))
        face_anchor = {
            "head_cx_norm": head_cx_norm,
            "head_w_norm": head_w_norm,
            "eye_y_norm": eye_y_norm,
            "mouth_y_norm": mouth_y_norm,
            "head_cx_px": head_cx_norm * float(w),
            "head_w_px": head_w_norm * float(w),
            "eye_y_px": eye_y_px,
            "mouth_y_px": mouth_y_px,
            "brow_y_px": max(0.0, eye_y_px - 0.026 * float(fg_h)),
        }
        return skin_rgb, face_anchor

    @staticmethod
    def _sample_hair_rgb(
        clean_rgba: np.ndarray,
        fg_y0: int,
        fg_h: float,
        head_cx_px: float,
        head_w_px: float,
    ) -> Tuple[float, float, float]:
        h, w, _ = clean_rgba.shape
        hy0 = max(0, int(round(fg_y0 + 0.01 * fg_h)))
        hy1 = max(hy0 + 2, min(h, int(round(fg_y0 + 0.085 * fg_h))))
        hx0 = max(0, int(round(head_cx_px - head_w_px * 0.42)))
        hx1 = min(w, max(hx0 + 2, int(round(head_cx_px + head_w_px * 0.42))))
        patch = clean_rgba[hy0:hy1, hx0:hx1]
        if patch.size > 0:
            valid = patch[:, :, 3] > 200
            if int(valid.sum()) >= 10:
                med = np.median(patch[:, :, :3][valid].astype(np.float32) / 255.0, axis=0)
                return (float(med[0]), float(med[1]), float(med[2]))
        return (0.15, 0.11, 0.09)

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
    def _measure_joint_capsule(
        clean_rgba: np.ndarray,
        region_mask: np.ndarray,
        joint_y: float,
        fallback_x: float,
        fallback_rx: float,
        fallback_rgb: Tuple[float, float, float],
    ) -> dict[str, Any]:
        """
        Measures local silhouette span & samples interior non-outline garment/skin
        pixels around `joint_y` to parameterize an elliptical color-matched joint-cap disc.
        """
        h, w, _ = clean_rgba.shape
        region_mask = np.broadcast_to(region_mask, (h, w))
        jy = int(round(joint_y))
        by0 = max(0, jy - 4)
        by1 = min(h, jy + 5)

        fg_band = (clean_rgba[by0:by1, :, 3] > 48) & (region_mask[by0:by1, :] > 0.35)
        _, bxs = np.where(fg_band)
        if bxs.size >= 4:
            x_lo = float(np.percentile(bxs, 4))
            x_hi = float(np.percentile(bxs, 96))
            jx = 0.5 * (x_lo + x_hi)
            rx = max(3.5, min(float(w) * 0.28, 0.48 * max(4.0, x_hi - x_lo)))
        else:
            jx = fallback_x
            rx = max(3.5, fallback_rx)

        ry = max(3.5, min(18.0, rx * 0.78))

        sy0 = max(0, int(round(joint_y - max(4.0, ry * 0.85))))
        sy1 = min(h, int(round(joint_y + max(5.0, ry * 0.85))))
        sx0 = max(0, int(round(jx - rx * 0.80)))
        sx1 = min(w, max(sx0 + 2, int(round(jx + rx * 0.80))))

        patch = clean_rgba[sy0:sy1, sx0:sx1]
        pmask = region_mask[sy0:sy1, sx0:sx1] > 0.45
        cap_rgb_u8 = np.array(
            [
                int(round(fallback_rgb[0] * 255.0)),
                int(round(fallback_rgb[1] * 255.0)),
                int(round(fallback_rgb[2] * 255.0)),
            ],
            dtype=np.float32,
        )
        if patch.size > 0:
            p_rgb = patch[:, :, :3].astype(np.float32)
            p_lum = 0.299 * p_rgb[:, :, 0] + 0.587 * p_rgb[:, :, 1] + 0.114 * p_rgb[:, :, 2]
            interior = (patch[:, :, 3] >= 185) & pmask & (p_lum > 46.0)
            if int(interior.sum()) >= 6:
                cap_rgb_u8 = np.median(p_rgb[interior], axis=0)
            else:
                opaque = (patch[:, :, 3] >= 150) & pmask
                if int(opaque.sum()) >= 4:
                    cap_rgb_u8 = np.median(p_rgb[opaque], axis=0)

        return {
            "x": float(jx),
            "y": float(joint_y),
            "rx": float(rx),
            "ry": float(ry),
            "rgb_u8": cap_rgb_u8,
            "rgb": (
                float(cap_rgb_u8[0]) / 255.0,
                float(cap_rgb_u8[1]) / 255.0,
                float(cap_rgb_u8[2]) / 255.0,
            ),
        }

    @staticmethod
    def _extract_capsule_segment(
        clean_rgba: np.ndarray,
        lateral_mask: np.ndarray,
        y_min: float,
        y_max: float,
        *,
        top_cap: dict[str, Any] | None = None,
        bottom_cap: dict[str, Any] | None = None,
        pad_px: int = 4,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Extracts a contour-masked anatomical segment and synthesizes soft
        elliptical color-matched joint-cap discs at `top_cap` / `bottom_cap`
        while rounding off rectangular cut corners so deep hinge rotations
        never reveal gaps or sharp box edges.
        """
        h, w, _ = clean_rgba.shape
        lateral_mask = np.broadcast_to(lateral_mask, (h, w))
        top_ext = float(top_cap["ry"]) if top_cap is not None else 0.0
        bot_ext = float(bottom_cap["ry"]) if bottom_cap is not None else 0.0

        active_cols = np.where(lateral_mask.max(axis=0) > 0.02)[0]
        if active_cols.size > 0:
            x0 = int(active_cols[0]) - pad_px
            x1 = int(active_cols[-1]) + 1 + pad_px
        else:
            x0, x1 = 0, w

        if top_cap is not None:
            x0 = min(x0, int(math.floor(top_cap["x"] - top_cap["rx"] - 2)))
            x1 = max(x1, int(math.ceil(top_cap["x"] + top_cap["rx"] + 2)))
        if bottom_cap is not None:
            x0 = min(x0, int(math.floor(bottom_cap["x"] - bottom_cap["rx"] - 2)))
            x1 = max(x1, int(math.ceil(bottom_cap["x"] + bottom_cap["rx"] + 2)))

        y0 = int(math.floor(y_min - top_ext - pad_px))
        y1 = int(math.ceil(y_max + bot_ext + pad_px))

        cx0 = max(0, min(w - 1, x0))
        cy0 = max(0, min(h - 1, y0))
        cx1 = max(cx0 + 1, min(w, x1))
        cy1 = max(cy0 + 1, min(h, y1))

        crop_rgb = clean_rgba[cy0:cy1, cx0:cx1, :3].astype(np.float32).copy()
        crop_a = clean_rgba[cy0:cy1, cx0:cx1, 3].astype(np.float32).copy()
        lat = lateral_mask[cy0:cy1, cx0:cx1].astype(np.float32)

        ch, cw = crop_a.shape
        yy = (np.arange(ch, dtype=np.float32) + float(cy0))[:, None]
        xx = (np.arange(cw, dtype=np.float32) + float(cx0))[None, :]

        # Base vertical ownership inside [y_min, y_max]
        vert_mask = ((yy >= float(y_min)) & (yy <= float(y_max))).astype(np.float32)
        seg_alpha = crop_a * lat * vert_mask

        # Reconstruct proximal (top) elliptical joint-cap disc & trim sharp corners
        if top_cap is not None:
            jx = float(top_cap["x"])
            jy = float(top_cap["y"])
            rx = max(2.5, float(top_cap["rx"]))
            ry = max(2.5, float(top_cap["ry"]))
            cap_col = top_cap["rgb_u8"]

            nx = (xx - jx) / rx
            ny = (yy - jy) / ry
            dist = np.sqrt(nx * nx + ny * ny)

            # Trim outer rectangular corners near top cut above jy + 0.35*ry
            corner_zone = (yy < jy + 0.35 * ry) & (np.abs(xx - jx) > rx * 1.04)
            seg_alpha = np.where(corner_zone, seg_alpha * np.clip((yy - jy) / (0.35 * ry), 0.0, 1.0), seg_alpha)

            # Synthesize smooth color-matched semi-elliptical capsule disc centered at (jx, jy)
            disc_t = np.clip((1.0 - dist) / 0.24, 0.0, 1.0)
            disc_smooth = disc_t * disc_t * (3.0 - 2.0 * disc_t)
            in_cap = (dist <= 1.0) & (yy <= jy + 0.45 * ry)
            if in_cap.any():
                shade_grad = 1.0 - 0.10 * np.clip(nx, -1.0, 1.0)
                synth_rgb = np.clip(
                    cap_col[None, None, :] * shade_grad[:, :, None], 0.0, 255.0
                )
                synth_a = 255.0 * disc_smooth * np.clip(lat + 0.35, 0.0, 1.0)
                # Keep original painted texture where already opaque inside shaft; fill cap smoothly
                orig_weight = np.clip(seg_alpha / 245.0, 0.0, 1.0)
                need_fill = in_cap & (synth_a > seg_alpha)
                blend_w = orig_weight[:, :, None]
                crop_rgb = np.where(
                    in_cap[:, :, None],
                    crop_rgb * blend_w + synth_rgb * (1.0 - blend_w),
                    crop_rgb,
                )
                seg_alpha = np.where(need_fill, synth_a, seg_alpha)

        # Reconstruct distal (bottom) elliptical joint-cap disc & trim sharp corners
        if bottom_cap is not None:
            jx = float(bottom_cap["x"])
            jy = float(bottom_cap["y"])
            rx = max(2.5, float(bottom_cap["rx"]))
            ry = max(2.5, float(bottom_cap["ry"]))
            cap_col = bottom_cap["rgb_u8"]

            nx = (xx - jx) / rx
            ny = (yy - jy) / ry
            dist = np.sqrt(nx * nx + ny * ny)

            corner_zone = (yy > jy - 0.35 * ry) & (np.abs(xx - jx) > rx * 1.04)
            seg_alpha = np.where(corner_zone, seg_alpha * np.clip((jy - yy) / (0.35 * ry), 0.0, 1.0), seg_alpha)

            disc_t = np.clip((1.0 - dist) / 0.24, 0.0, 1.0)
            disc_smooth = disc_t * disc_t * (3.0 - 2.0 * disc_t)
            in_cap = (dist <= 1.0) & (yy >= jy - 0.45 * ry)
            if in_cap.any():
                shade_grad = 1.0 - 0.10 * np.clip(nx, -1.0, 1.0)
                synth_rgb = np.clip(
                    cap_col[None, None, :] * shade_grad[:, :, None], 0.0, 255.0
                )
                synth_a = 255.0 * disc_smooth * np.clip(lat + 0.35, 0.0, 1.0)
                orig_weight = np.clip(seg_alpha / 245.0, 0.0, 1.0)
                need_fill = in_cap & (synth_a > seg_alpha)
                blend_w = orig_weight[:, :, None]
                crop_rgb = np.where(
                    in_cap[:, :, None],
                    crop_rgb * blend_w + synth_rgb * (1.0 - blend_w),
                    crop_rgb,
                )
                seg_alpha = np.where(need_fill, synth_a, seg_alpha)

        out = np.empty((ch, cw, 4), dtype=np.uint8)
        a_u8 = np.clip(np.rint(seg_alpha), 0, 255).astype(np.uint8)
        rgb_u8 = np.clip(np.rint(crop_rgb), 0, 255).astype(np.uint8)
        rgb_u8[a_u8 == 0] = 0
        out[:, :, :3] = rgb_u8
        out[:, :, 3] = a_u8
        return out, (cx0, cy0, cw, ch)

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
        lower_start = int(ch * 0.50)
        lower_band = alpha[lower_start:, :] > 80
        ys, xs = np.where(lower_band)
        if xs.size >= 8:
            hx = float(x0) + float(np.percentile(xs, 68 if is_right else 32))
            hy = float(y0 + lower_start) + float(np.percentile(ys, 82))
            return (hx, hy)
        return (
            float(x0) + float(cw) * (0.65 if is_right else 0.35),
            float(y0) + float(ch) * 0.82,
        )

    def decompose_rgba_image(
        self,
        rgba_img: Image.Image,
        *,
        fallback_skin_rgb: Tuple[float, float, float] = (0.85, 0.63, 0.47),
        is_child: bool = False,
    ) -> ArticulatedPuppetParts:
        """
        Runs anti-halo edge decontamination, detects real anatomical silhouette
        landmarks, and segments the illustrated RGBA character into 14 hierarchical
        contour-masked skeletal parts with elliptical color-matched joint-cap
        reconstruction (plus backward-compatible composite parts and `full_fallback`).
        """
        raw_rgba = np.asarray(rgba_img.convert("RGBA"), dtype=np.uint8)
        clean_rgba = self._decontaminate_edges(raw_rgba)
        h, w, _ = clean_rgba.shape

        skin_rgb, face_anchor = self._analyze_face_and_skin(
            clean_rgba, fallback_skin_rgb=fallback_skin_rgb, is_child=is_child
        )
        landmarks, seam_left_x, seam_right_x, leg_split_x = self._detect_anatomical_landmarks(
            clean_rgba, is_child=is_child, skin_rgb=skin_rgb
        )
        hair_rgb = self._sample_hair_rgb(
            clean_rgba,
            int(landmarks["fg_y0"]),
            max(16.0, landmarks["fg_y1"] - landmarks["fg_y0"]),
            face_anchor["head_cx_px"],
            face_anchor["head_w_px"],
        )

        fg_x0 = landmarks["fg_x0"]
        fg_x1 = landmarks["fg_x1"]
        fg_w = max(8.0, fg_x1 - fg_x0)
        neck_y = landmarks["neck_y"]
        shoulder_y = landmarks["shoulder_y"]
        pelvis_y = landmarks["pelvis_y"]
        crotch_x = landmarks["crotch_x"]
        crotch_y = landmarks["crotch_y"]
        l_elbow_y = landmarks["l_elbow_y"]
        r_elbow_y = landmarks["r_elbow_y"]
        l_wrist_y = landmarks["l_wrist_y"]
        r_wrist_y = landmarks["r_wrist_y"]
        l_arm_bot_y = landmarks["l_arm_bot_y"]
        r_arm_bot_y = landmarks["r_arm_bot_y"]
        knee_y = landmarks["knee_y"]
        ankle_y = landmarks["ankle_y"]
        head_cx = face_anchor["head_cx_px"]

        # Build smooth 2D lateral contour ownership masks over (h, w)
        yy = np.arange(h, dtype=np.float32)[:, None]
        xx = np.arange(w, dtype=np.float32)[None, :]
        seam_feather = max(2.5, min(6.0, 0.018 * fg_w))

        def _smooth_step(edge0: float | np.ndarray, edge1: float | np.ndarray, val: np.ndarray) -> np.ndarray:
            t = np.clip((val - edge0) / np.maximum(1e-3, edge1 - edge0), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        sl = seam_left_x[:, None]
        sr = seam_right_x[:, None]
        ls = leg_split_x[:, None]

        # Left arm owns pixels left of curved armpit seam `sl` up to `l_arm_bot_y`
        l_arm_lat = (1.0 - _smooth_step(sl - seam_feather * 0.5, sl + seam_feather, xx)) * (
            1.0 - _smooth_step(l_arm_bot_y, l_arm_bot_y + 6.0, yy)
        )
        # Right arm owns pixels right of curved armpit seam `sr` up to `r_arm_bot_y`
        r_arm_lat = _smooth_step(sr - seam_feather, sr + seam_feather * 0.5, xx) * (
            1.0 - _smooth_step(r_arm_bot_y, r_arm_bot_y + 6.0, yy)
        )
        # Central torso excludes lateral arm masks below shoulder_y
        below_shoulder = _smooth_step(shoulder_y - 3.0, shoulder_y + 2.0, yy)
        torso_lat = np.clip(1.0 - below_shoulder * (l_arm_lat + r_arm_lat), 0.0, 1.0)

        # Head & neck lateral masks
        head_lat = np.clip(1.0 - _smooth_step(shoulder_y - 1.0, shoulder_y + 4.0, yy) * (l_arm_lat + r_arm_lat), 0.0, 1.0)
        neck_half_w = max(8.0, 0.24 * face_anchor["head_w_px"])
        neck_lat = (
            _smooth_step(head_cx - neck_half_w * 1.45, head_cx - neck_half_w * 0.9, xx)
            * (1.0 - _smooth_step(head_cx + neck_half_w * 0.9, head_cx + neck_half_w * 1.45, xx))
        )

        # Left and right leg lateral masks (split along `leg_split_x`, excluding hanging arms)
        l_leg_lat = (1.0 - _smooth_step(ls - seam_feather * 0.6, ls + seam_feather * 0.8, xx)) * np.clip(
            1.0 - l_arm_lat * (1.0 - _smooth_step(pelvis_y - 4.0, pelvis_y + 8.0, yy)),
            0.0,
            1.0,
        )
        r_leg_lat = _smooth_step(ls - seam_feather * 0.8, ls + seam_feather * 0.6, xx) * np.clip(
            1.0 - r_arm_lat * (1.0 - _smooth_step(pelvis_y - 4.0, pelvis_y + 8.0, yy)),
            0.0,
            1.0,
        )

        # Measure capsule joint-cap discs at every internal hinge cut
        garment_fb = skin_rgb
        cap_neck_top = self._measure_joint_capsule(
            clean_rgba, neck_lat, neck_y, head_cx, neck_half_w * 0.75, skin_rgb
        )
        cap_neck_base = self._measure_joint_capsule(
            clean_rgba, neck_lat, shoulder_y, head_cx, neck_half_w * 0.85, skin_rgb
        )
        cap_waist = self._measure_joint_capsule(
            clean_rgba, torso_lat, pelvis_y, landmarks["torso_cx"], 0.20 * fg_w, garment_fb
        )

        l_arm_cx_fb = max(4.0, 0.5 * (fg_x0 + landmarks["armpit_left_x"]))
        r_arm_cx_fb = min(float(w) - 4.0, 0.5 * (landmarks["armpit_right_x"] + fg_x1))
        arm_rx_fb = max(4.5, 0.065 * fg_w)

        cap_l_shoulder = self._measure_joint_capsule(
            clean_rgba, l_arm_lat, shoulder_y + 2.0, l_arm_cx_fb, arm_rx_fb, garment_fb
        )
        cap_l_elbow = self._measure_joint_capsule(
            clean_rgba, l_arm_lat, l_elbow_y, l_arm_cx_fb, arm_rx_fb * 0.88, garment_fb
        )
        cap_l_wrist = self._measure_joint_capsule(
            clean_rgba, l_arm_lat, l_wrist_y, l_arm_cx_fb, arm_rx_fb * 0.72, skin_rgb
        )

        cap_r_shoulder = self._measure_joint_capsule(
            clean_rgba, r_arm_lat, shoulder_y + 2.0, r_arm_cx_fb, arm_rx_fb, garment_fb
        )
        cap_r_elbow = self._measure_joint_capsule(
            clean_rgba, r_arm_lat, r_elbow_y, r_arm_cx_fb, arm_rx_fb * 0.88, garment_fb
        )
        cap_r_wrist = self._measure_joint_capsule(
            clean_rgba, r_arm_lat, r_wrist_y, r_arm_cx_fb, arm_rx_fb * 0.72, skin_rgb
        )

        hip_y = 0.5 * (pelvis_y + crotch_y)
        l_leg_cx_fb = 0.5 * (landmarks["armpit_left_x"] + crotch_x)
        r_leg_cx_fb = 0.5 * (crotch_x + landmarks["armpit_right_x"])
        leg_rx_fb = max(5.5, 0.09 * fg_w)

        cap_l_hip = self._measure_joint_capsule(
            clean_rgba, l_leg_lat, hip_y, l_leg_cx_fb, leg_rx_fb, garment_fb
        )
        cap_l_knee = self._measure_joint_capsule(
            clean_rgba, l_leg_lat, knee_y, l_leg_cx_fb, leg_rx_fb * 0.85, garment_fb
        )
        cap_l_ankle = self._measure_joint_capsule(
            clean_rgba, l_leg_lat, ankle_y, l_leg_cx_fb, leg_rx_fb * 0.65, skin_rgb
        )

        cap_r_hip = self._measure_joint_capsule(
            clean_rgba, r_leg_lat, hip_y, r_leg_cx_fb, leg_rx_fb, garment_fb
        )
        cap_r_knee = self._measure_joint_capsule(
            clean_rgba, r_leg_lat, knee_y, r_leg_cx_fb, leg_rx_fb * 0.85, garment_fb
        )
        cap_r_ankle = self._measure_joint_capsule(
            clean_rgba, r_leg_lat, ankle_y, r_leg_cx_fb, leg_rx_fb * 0.65, skin_rgb
        )

        # Extract 14-bone sub-limb surfaces with elliptical joint-cap reconstruction
        head_arr, head_box = self._extract_capsule_segment(
            clean_rgba, head_lat, 0.0, neck_y + 2.0, bottom_cap=cap_neck_top
        )
        neck_arr, neck_box = self._extract_capsule_segment(
            clean_rgba, neck_lat, neck_y, shoulder_y + 2.0,
            top_cap=cap_neck_top, bottom_cap=cap_neck_base,
        )
        u_torso_arr, u_torso_box = self._extract_capsule_segment(
            clean_rgba, torso_lat, shoulder_y - 1.0, pelvis_y + 2.0,
            top_cap=cap_neck_base, bottom_cap=cap_waist,
        )
        pelvis_arr, pelvis_box = self._extract_capsule_segment(
            clean_rgba, torso_lat, pelvis_y - 2.0, crotch_y + 6.0,
            top_cap=cap_waist,
        )

        l_uarm_arr, l_uarm_box = self._extract_capsule_segment(
            clean_rgba, l_arm_lat, shoulder_y - 1.0, l_elbow_y,
            top_cap=cap_l_shoulder, bottom_cap=cap_l_elbow,
        )
        l_farm_arr, l_farm_box = self._extract_capsule_segment(
            clean_rgba, l_arm_lat, l_elbow_y, l_wrist_y,
            top_cap=cap_l_elbow, bottom_cap=cap_l_wrist,
        )
        l_hand_arr, l_hand_box = self._extract_capsule_segment(
            clean_rgba, l_arm_lat, l_wrist_y, l_arm_bot_y + 4.0,
            top_cap=cap_l_wrist,
        )

        r_uarm_arr, r_uarm_box = self._extract_capsule_segment(
            clean_rgba, r_arm_lat, shoulder_y - 1.0, r_elbow_y,
            top_cap=cap_r_shoulder, bottom_cap=cap_r_elbow,
        )
        r_farm_arr, r_farm_box = self._extract_capsule_segment(
            clean_rgba, r_arm_lat, r_elbow_y, r_wrist_y,
            top_cap=cap_r_elbow, bottom_cap=cap_r_wrist,
        )
        r_hand_arr, r_hand_box = self._extract_capsule_segment(
            clean_rgba, r_arm_lat, r_wrist_y, r_arm_bot_y + 4.0,
            top_cap=cap_r_wrist,
        )

        l_thigh_arr, l_thigh_box = self._extract_capsule_segment(
            clean_rgba, l_leg_lat, hip_y - 2.0, knee_y,
            top_cap=cap_l_hip, bottom_cap=cap_l_knee,
        )
        l_shin_arr, l_shin_box = self._extract_capsule_segment(
            clean_rgba, l_leg_lat, knee_y, ankle_y,
            top_cap=cap_l_knee, bottom_cap=cap_l_ankle,
        )
        l_foot_arr, l_foot_box = self._extract_capsule_segment(
            clean_rgba, l_leg_lat, ankle_y, float(h),
            top_cap=cap_l_ankle,
        )

        r_thigh_arr, r_thigh_box = self._extract_capsule_segment(
            clean_rgba, r_leg_lat, hip_y - 2.0, knee_y,
            top_cap=cap_r_hip, bottom_cap=cap_r_knee,
        )
        r_shin_arr, r_shin_box = self._extract_capsule_segment(
            clean_rgba, r_leg_lat, knee_y, ankle_y,
            top_cap=cap_r_knee, bottom_cap=cap_r_ankle,
        )
        r_foot_arr, r_foot_box = self._extract_capsule_segment(
            clean_rgba, r_leg_lat, ankle_y, float(h),
            top_cap=cap_r_ankle,
        )

        # Backward-compatible contour-masked composite limb & torso surfaces
        torso_arr, torso_box = self._extract_capsule_segment(
            clean_rgba, torso_lat, shoulder_y - 2.0, crotch_y + 4.0,
            top_cap=cap_neck_base,
        )
        l_arm_arr, l_arm_box = self._extract_capsule_segment(
            clean_rgba, l_arm_lat, shoulder_y - 1.0, l_arm_bot_y + 4.0,
            top_cap=cap_l_shoulder,
        )
        r_arm_arr, r_arm_box = self._extract_capsule_segment(
            clean_rgba, r_arm_lat, shoulder_y - 1.0, r_arm_bot_y + 4.0,
            top_cap=cap_r_shoulder,
        )
        l_leg_arr, l_leg_box = self._extract_capsule_segment(
            clean_rgba, l_leg_lat, hip_y - 2.0, float(h),
            top_cap=cap_l_hip,
        )
        r_leg_arr, r_leg_box = self._extract_capsule_segment(
            clean_rgba, r_leg_lat, hip_y - 2.0, float(h),
            top_cap=cap_r_hip,
        )

        # Ensure natural pre-bend alignment on IK mid-joints so rest-pose 2-bone IK
        # has zero pop and bends knees forward (+X) and elbows inward/downward (+1).
        l_hip_pt = (cap_l_hip["x"], hip_y)
        l_ankle_pt = (cap_l_ankle["x"], ankle_y)
        l_knee_t = (knee_y - hip_y) / max(1.0, ankle_y - hip_y)
        l_knee_chord_x = l_hip_pt[0] + l_knee_t * (l_ankle_pt[0] - l_hip_pt[0])
        l_knee_pt = (max(l_knee_chord_x + 1.5, cap_l_knee["x"]), knee_y)

        r_hip_pt = (cap_r_hip["x"], hip_y)
        r_ankle_pt = (cap_r_ankle["x"], ankle_y)
        r_knee_t = (knee_y - hip_y) / max(1.0, ankle_y - hip_y)
        r_knee_chord_x = r_hip_pt[0] + r_knee_t * (r_ankle_pt[0] - r_hip_pt[0])
        r_knee_pt = (max(r_knee_chord_x + 1.5, cap_r_knee["x"]), knee_y)

        l_sh_pt = (min(landmarks["armpit_left_x"], cap_l_shoulder["x"] + 2.0), shoulder_y + 3.0)
        l_wr_pt = (cap_l_wrist["x"], l_wrist_y)
        l_el_t = (l_elbow_y - l_sh_pt[1]) / max(1.0, l_wrist_y - l_sh_pt[1])
        l_el_chord_x = l_sh_pt[0] + l_el_t * (l_wr_pt[0] - l_sh_pt[0])
        l_el_pt = (min(l_el_chord_x - 1.5, cap_l_elbow["x"]), l_elbow_y)

        r_sh_pt = (max(landmarks["armpit_right_x"], cap_r_shoulder["x"] - 2.0), shoulder_y + 3.0)
        r_wr_pt = (cap_r_wrist["x"], r_wrist_y)
        r_el_t = (r_elbow_y - r_sh_pt[1]) / max(1.0, r_wrist_y - r_sh_pt[1])
        r_el_chord_x = r_sh_pt[0] + r_el_t * (r_wr_pt[0] - r_sh_pt[0])
        r_el_pt = (min(r_el_chord_x - 1.5, cap_r_elbow["x"]), r_elbow_y)

        pivots: dict[str, Tuple[float, float]] = {
            # Legacy keys
            "head": (cap_neck_top["x"], neck_y),
            "torso": (cap_waist["x"], pelvis_y),
            "left_arm": l_sh_pt,
            "right_arm": r_sh_pt,
            "left_leg": l_hip_pt,
            "right_leg": r_hip_pt,
            # V9.1 14-bone sub-limb pivots
            "neck": (cap_neck_base["x"], shoulder_y),
            "upper_torso": (cap_waist["x"], pelvis_y),
            "pelvis": (cap_waist["x"], hip_y),
            "l_upper_arm": l_sh_pt,
            "l_forearm": l_el_pt,
            "l_hand": l_wr_pt,
            "r_upper_arm": r_sh_pt,
            "r_forearm": r_el_pt,
            "r_hand": r_wr_pt,
            "l_thigh": l_hip_pt,
            "l_shin": l_knee_pt,
            "l_foot": l_ankle_pt,
            "r_thigh": r_hip_pt,
            "r_shin": r_knee_pt,
            "r_foot": r_ankle_pt,
        }

        l_tip = self._detect_hand_tip(l_hand_arr, l_hand_box, is_right=False)
        r_tip = self._detect_hand_tip(r_hand_arr, r_hand_box, is_right=True)
        hand_tips: dict[str, Tuple[float, float]] = {
            "left_arm": l_tip,
            "right_arm": r_tip,
            "l_hand": l_tip,
            "r_hand": r_tip,
        }

        buffers: list[bytearray] = []

        def _make_surf(arr: np.ndarray) -> cairo.ImageSurface:
            s, b = self._rgba_array_to_cairo(arr)
            buffers.append(b)
            return s

        head_surf = _make_surf(head_arr)
        torso_surf = _make_surf(torso_arr)
        l_arm_surf = _make_surf(l_arm_arr)
        r_arm_surf = _make_surf(r_arm_arr)
        l_leg_surf = _make_surf(l_leg_arr)
        r_leg_surf = _make_surf(r_leg_arr)
        full_surf = _make_surf(clean_rgba)

        neck_surf = _make_surf(neck_arr)
        u_torso_surf = _make_surf(u_torso_arr)
        pelvis_surf = _make_surf(pelvis_arr)
        l_uarm_surf = _make_surf(l_uarm_arr)
        l_farm_surf = _make_surf(l_farm_arr)
        l_hand_surf = _make_surf(l_hand_arr)
        r_uarm_surf = _make_surf(r_uarm_arr)
        r_farm_surf = _make_surf(r_farm_arr)
        r_hand_surf = _make_surf(r_hand_arr)
        l_thigh_surf = _make_surf(l_thigh_arr)
        l_shin_surf = _make_surf(l_shin_arr)
        l_foot_surf = _make_surf(l_foot_arr)
        r_thigh_surf = _make_surf(r_thigh_arr)
        r_shin_surf = _make_surf(r_shin_arr)
        r_foot_surf = _make_surf(r_foot_arr)

        joint_caps: dict[str, dict[str, Any]] = {
            "neck_top": {k: v for k, v in cap_neck_top.items() if k != "rgb_u8"},
            "neck_base": {k: v for k, v in cap_neck_base.items() if k != "rgb_u8"},
            "waist": {k: v for k, v in cap_waist.items() if k != "rgb_u8"},
            "l_shoulder": {k: v for k, v in cap_l_shoulder.items() if k != "rgb_u8"},
            "l_elbow": {k: v for k, v in cap_l_elbow.items() if k != "rgb_u8"},
            "l_wrist": {k: v for k, v in cap_l_wrist.items() if k != "rgb_u8"},
            "r_shoulder": {k: v for k, v in cap_r_shoulder.items() if k != "rgb_u8"},
            "r_elbow": {k: v for k, v in cap_r_elbow.items() if k != "rgb_u8"},
            "r_wrist": {k: v for k, v in cap_r_wrist.items() if k != "rgb_u8"},
            "l_hip": {k: v for k, v in cap_l_hip.items() if k != "rgb_u8"},
            "l_knee": {k: v for k, v in cap_l_knee.items() if k != "rgb_u8"},
            "l_ankle": {k: v for k, v in cap_l_ankle.items() if k != "rgb_u8"},
            "r_hip": {k: v for k, v in cap_r_hip.items() if k != "rgb_u8"},
            "r_knee": {k: v for k, v in cap_r_knee.items() if k != "rgb_u8"},
            "r_ankle": {k: v for k, v in cap_r_ankle.items() if k != "rgb_u8"},
        }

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
                "neck": neck_box,
                "upper_torso": u_torso_box,
                "pelvis": pelvis_box,
                "l_upper_arm": l_uarm_box,
                "l_forearm": l_farm_box,
                "l_hand": l_hand_box,
                "r_upper_arm": r_uarm_box,
                "r_forearm": r_farm_box,
                "r_hand": r_hand_box,
                "l_thigh": l_thigh_box,
                "l_shin": l_shin_box,
                "l_foot": l_foot_box,
                "r_thigh": r_thigh_box,
                "r_shin": r_shin_box,
                "r_foot": r_foot_box,
            },
            pivots=pivots,
            hand_tips=hand_tips,
            _buffers=buffers,
            neck=neck_surf,
            upper_torso=u_torso_surf,
            pelvis=pelvis_surf,
            l_upper_arm=l_uarm_surf,
            l_forearm=l_farm_surf,
            l_hand=l_hand_surf,
            r_upper_arm=r_uarm_surf,
            r_forearm=r_farm_surf,
            r_hand=r_hand_surf,
            l_thigh=l_thigh_surf,
            l_shin=l_shin_surf,
            l_foot=l_foot_surf,
            r_thigh=r_thigh_surf,
            r_shin=r_shin_surf,
            r_foot=r_foot_surf,
            landmarks=landmarks,
            joint_caps=joint_caps,
            hair_rgb=hair_rgb,
            part_count=self.PART_COUNT,
        )


class ArticulatedPuppetRenderer:
    """
    14-Bone Hierarchical Forward/Inverse Kinematics & 12-Principle Acting Renderer.

    Features:
      - Analytical 2-bone IK (`solve_two_bone_ik`) on arms & legs with anatomical
        constraints (elbows bend naturally inward/forward, knees bend backward,
        wrists orient toward interaction targets, ankles plant flat on ground).
      - Strict Ground-Plane Foot Locking (`< 1.0 px` drift on `y_ground` during
        standing/talking/cooking, and locked stance foot + smooth swing knee/ankle
        arc during `walk`/`run`).
      - 12 Principles of Animation curves: anticipation wind-up before gestures
        (`point`, `pour`, `stir`, `reach`, `pick_up`), slow-in/slow-out cubic
        easing, volume-preserving breathing squash & stretch, follow-through &
        overlapping secondary motion, and character-specific phase offsets.
      - Dedicated 17-emotion / 12-expression facial rig with independent eye gaze,
        upper/lower eyelid blink & squint, arched asymmetric eyebrows, jaw drop,
        and coarticulated speaker-locked 12-viseme lip-sync.
    """

    INK = (0.16, 0.10, 0.07)

    # (brow_l_lift, brow_r_lift, brow_tilt, upper_lid, lower_squint, smile, gaze_x, gaze_y, blush)
    EXPRESSION_PRESETS: dict[str, Tuple[float, float, float, float, float, float, float, float, float]] = {
        "neutral": (0.0, 0.0, 0.0, 0.0, 0.0, 0.12, 0.22, 0.0, 0.08),
        "happiness": (0.35, 0.35, 0.12, -0.05, 0.38, 0.88, 0.25, -0.04, 0.26),
        "sadness": (0.28, 0.28, -0.68, 0.36, 0.08, -0.65, 0.14, 0.32, 0.05),
        "anger": (-0.75, -0.75, 0.82, 0.28, 0.34, -0.56, 0.32, 0.05, 0.16),
        "fear": (0.78, 0.78, -0.58, -0.32, 0.12, -0.42, 0.18, -0.08, 0.02),
        "surprise": (0.94, 0.94, 0.05, -0.38, 0.0, 0.10, 0.24, -0.10, 0.14),
        "confusion": (-0.42, 0.68, 0.35, 0.14, 0.22, -0.18, -0.22, -0.12, 0.06),
        "disappointment": (0.16, 0.16, -0.55, 0.44, 0.10, -0.52, 0.08, 0.38, 0.04),
        "excitement": (0.68, 0.68, 0.18, -0.24, 0.30, 0.96, 0.30, -0.08, 0.30),
        "suspicion": (-0.48, -0.18, 0.46, 0.38, 0.48, -0.22, 0.46, 0.04, 0.04),
        "relief": (0.24, 0.24, -0.32, 0.34, 0.24, 0.54, 0.16, 0.14, 0.18),
        "concern": (0.38, 0.38, -0.62, 0.10, 0.14, -0.30, 0.26, 0.12, 0.08),
        "comedy": (-0.25, 0.78, 0.24, -0.16, 0.32, 0.86, 0.34, -0.06, 0.24),
        "affection": (0.24, 0.24, -0.18, 0.18, 0.36, 0.74, 0.26, 0.06, 0.32),
        "seriousness": (-0.36, -0.36, 0.42, 0.16, 0.18, -0.12, 0.28, 0.0, 0.04),
        "realization": (0.76, 0.76, -0.12, -0.28, 0.05, 0.26, 0.28, -0.12, 0.14),
        "suspense": (-0.30, -0.30, 0.38, -0.14, 0.28, -0.20, 0.38, 0.04, 0.03),
    }

    @staticmethod
    def _clamp(val: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val))

    @staticmethod
    def _character_phase_seed(parts: ArticulatedPuppetParts) -> float:
        """
        Deterministic per-character phase offset in [0.0, 1.0) derived from
        intrinsic character traits so two characters never bounce in robotic sync.
        """
        sig = (
            f"{parts.width}x{parts.height}|"
            f"{parts.skin_rgb[0]:.3f},{parts.skin_rgb[1]:.3f},{parts.skin_rgb[2]:.3f}|"
            f"{parts.face_anchor.get('head_cx_norm', 0.5):.3f}"
        )
        digest = hashlib.md5(sig.encode("utf-8")).digest()
        return float(int.from_bytes(digest[:2], "big")) / 65535.0

    @staticmethod
    def _eased_wave(phase: float) -> float:
        """
        12-Principle slow-in / slow-out harmonic wave in [-1, 1]: lingers softly
        near extremes instead of mechanical constant-acceleration sine motion.
        """
        u = (phase / math.tau) % 1.0
        if u < 0.5:
            e = ease_in_out_cubic(u * 2.0)
            return -1.0 + 2.0 * e
        e = ease_in_out_cubic((u - 0.5) * 2.0)
        return 1.0 - 2.0 * e

    @staticmethod
    def _gesture_anticipation_envelope(time_sec: float, progress: float) -> Tuple[float, float]:
        """
        Computes (anticipation_windup, follow_through_overshoot) for active
        gestures (`point`, `pour`, `stir`, `reach`, `pick_up`).
        - Wind-up: smooth counter-motion pull-back in the opening 0.26s.
        - Action + overshoot settle: cubic slow-in/slow-out drive into the hold.
        """
        t_ref = max(0.0, time_sec if time_sec > 0.0 else progress * 2.4)
        if t_ref < 0.22:
            u = ease_in_out_cubic(t_ref / 0.22)
            return (-math.sin(u * math.pi), 0.0)
        if t_ref < 0.58:
            u = ease_in_out_cubic((t_ref - 0.22) / 0.36)
            overshoot = math.sin(u * math.pi) * 0.18
            return (0.0, u + overshoot)
        settle = math.exp(-(t_ref - 0.58) * 3.5) * math.sin((t_ref - 0.58) * 9.0) * 0.06
        return (0.0, 1.0 + settle)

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
        char_seed: float = 0.0,
    ) -> dict[str, float]:
        act = (action or "talk_open").lower()
        emo = (emotion or "neutral").lower()
        facing_sign = 1 if facing >= 0 else -1
        joints = pose.joints or {}

        # Asymmetric character-specific phase & natural tempo variation
        phase_bias = char_seed * math.tau
        tempo = 0.92 + 0.16 * char_seed
        t = time_sec * tempo
        t_lag_spine = max(0.0, time_sec - 0.11) * tempo
        t_lag_head = max(0.0, time_sec - 0.21) * tempo
        t_lag_wrist = max(0.0, time_sec - 0.26) * tempo

        # 1. Volume-preserving breathing, pelvis crouch & emotional spine posture
        breath_wave = math.sin(t * 2.15 + phase_bias)
        breath_sy = 1.0 + breath_wave * 0.015
        breath_sx = 1.0 - breath_wave * 0.010

        pelvis_rad = self._eased_wave(t * 1.15 + phase_bias) * 0.012
        torso_rad = (
            pose.torso_tilt * 0.62 * facing_sign
            + self._eased_wave(t_lag_spine * 1.35 + phase_bias) * 0.018
        )
        root_dx = 0.0
        # `hip_crouch_dy >= 0` bends knees slightly via 2-bone IK while keeping feet riveted to y_ground!
        hip_crouch_dy = (0.8 + 0.5 * (1.0 - breath_wave)) * scale
        hip_shift_dx = self._eased_wave(t * 1.05 + phase_bias) * 2.2 * scale

        if emo == "anger":
            torso_rad += 0.092 + math.sin(t * 13.5) * 0.012
            breath_sx *= 1.022
            breath_sy *= 0.985
            hip_crouch_dy += 2.2 * scale
        elif emo in ("sadness", "disappointment"):
            torso_rad += 0.088
            pelvis_rad += 0.025
            breath_sy *= 0.970
            breath_sx *= 1.016
            hip_crouch_dy += 3.8 * scale
        elif emo == "surprise":
            recoil = math.sin(min(math.pi, ((time_sec + char_seed) % 2.4) * 3.2))
            torso_rad -= 0.088 * (0.45 + 0.55 * recoil)
            breath_sy *= 1.032
            breath_sx *= 0.974
            hip_crouch_dy = max(0.3 * scale, hip_crouch_dy - 0.4 * scale)
        elif emo in ("happiness", "excitement"):
            bounce = abs(math.sin(t * 4.6 + phase_bias))
            torso_rad += self._eased_wave(t * 2.4 + phase_bias) * 0.030
            breath_sy *= 1.0 + bounce * 0.020
            breath_sx *= 1.0 - bounce * 0.014
            hip_crouch_dy += (1.0 - bounce) * 2.4 * scale
        elif emo == "comedy":
            elastic = math.sin(t * 5.4 + phase_bias)
            torso_rad += math.cos(t * 2.7 + phase_bias) * 0.055
            breath_sy *= 1.0 + elastic * 0.030
            breath_sx *= 1.0 - elastic * 0.022
            hip_crouch_dy += abs(elastic) * 2.6 * scale
        elif emo in ("affection", "relief"):
            torso_rad += 0.052 + math.sin(t * 1.7 + phase_bias) * 0.020
            hip_crouch_dy += 1.2 * scale
        elif emo in ("fear", "suspense"):
            torso_rad -= 0.048
            hip_shift_dx += math.sin(t * 17.0) * 1.1 * scale
            breath_sy *= 0.980
            hip_crouch_dy += 3.2 * scale
        elif emo in ("confusion", "suspicion", "concern"):
            torso_rad += 0.032 * math.sin(t * 1.5 + phase_bias)
            hip_crouch_dy += 1.5 * scale
        elif emo == "realization":
            torso_rad -= 0.038
            breath_sy *= 1.022

        # Anticipation wind-up + follow-through for active interaction gestures
        is_gesture = any(
            k in act
            for k in ("point", "pour", "stir", "cook", "tea", "reach", "pick_up", "pickup", "serve", "hold")
        )
        windup, drive = (
            self._gesture_anticipation_envelope(time_sec, progress)
            if is_gesture
            else (0.0, 1.0)
        )

        if "stir" in act or "cook" in act or "tea" in act:
            torso_rad += 0.075 * drive + 0.035 * windup + math.sin(t_lag_spine * 5.0) * 0.020
            hip_crouch_dy += 2.0 * scale
        elif "pour" in act:
            torso_rad += 0.105 * drive + 0.040 * windup + math.sin(t_lag_spine * 2.4) * 0.016
            hip_crouch_dy += 1.8 * scale
        elif "point" in act:
            torso_rad += 0.062 * drive + 0.045 * windup
        elif "reach" in act or "pick_up" in act or "pickup" in act:
            torso_rad += 0.115 * drive + 0.045 * windup
            hip_crouch_dy += (3.5 * drive) * scale
        elif "laugh" in act:
            torso_rad -= 0.055 + abs(math.sin(t * 7.8)) * 0.042
            hip_crouch_dy += abs(math.sin(t * 7.8)) * 2.8 * scale

        # 2. Locomotion parameters (strict stance foot-lock + swing arc)
        is_locomotion = "walk" in act or "run" in act
        left_leg_rad = 0.0
        right_leg_rad = 0.0
        left_leg_lift = 0.0
        right_leg_lift = 0.0
        walk_phase = 0.0
        stride_px = 0.0
        swing_lift_px = 0.0

        if is_locomotion:
            is_run = "run" in act
            freq = (6.4 if is_run else 3.7) * tempo
            walk_phase = time_sec * freq + phase_bias * 0.35
            s = math.sin(walk_phase)
            c = math.cos(walk_phase)

            max_swing = 0.44 if is_run else 0.28
            left_leg_rad = -s * max_swing
            right_leg_rad = s * max_swing
            swing_lift_px = (22.0 if is_run else 13.0) * scale
            stride_px = (34.0 if is_run else 22.0) * scale
            left_leg_lift = -max(0.0, c) * swing_lift_px
            right_leg_lift = -max(0.0, -c) * swing_lift_px

            # Natural double-support hip drop keeps stance leg comfortably within reach
            hip_crouch_dy = (3.0 + abs(s) * (5.0 if is_run else 3.2)) * scale
            hip_shift_dx = s * 2.5 * scale
            pelvis_rad = s * 0.032
            torso_rad += (0.105 if is_run else 0.052) + math.sin(walk_phase - 0.25) * 0.022

            travel_span = (210.0 if is_run else 125.0) * scale
            if progress > 0.0:
                root_dx += facing_sign * (progress - 0.5) * travel_span
            else:
                root_dx += facing_sign * math.sin(time_sec * 0.7) * (travel_span * 0.35)
        else:
            shift = self._eased_wave(t * 1.05 + phase_bias) * 0.016
            left_leg_rad = shift
            right_leg_rad = -shift

        # 3. Legacy + target arm angles with anticipation, slow-in/out & follow-through
        r_rest = 1.31
        l_rest = 1.83
        right_arm_rad = 0.0
        left_arm_rad = 0.0

        if "r_shoulder" in joints and "r_hand" in joints:
            rs = joints["r_shoulder"]
            rh = joints["r_hand"]
            rdx = (rh[0] - rs[0]) if is_locomotion else ((rh[0] * facing_sign) - abs(rs[0]))
            rdy = rh[1] - rs[1]
            r_ik_angle = math.atan2(rdy, rdx)
            right_arm_rad = self._clamp((r_ik_angle - r_rest) * 0.85, -1.55, 0.85)

        if "l_shoulder" in joints and "l_hand" in joints:
            ls = joints["l_shoulder"]
            lh = joints["l_hand"]
            ldx = (lh[0] - ls[0]) if is_locomotion else ((lh[0] * facing_sign) - (-abs(ls[0])))
            ldy = lh[1] - ls[1]
            l_ik_angle = math.atan2(ldy, ldx)
            left_arm_rad = self._clamp((l_ik_angle - l_rest) * 0.75, -1.05, 1.15)

        r_elbow_extra = 0.18
        l_elbow_extra = 0.14
        r_wrist_rad = math.sin(t_lag_wrist * 2.6 + phase_bias) * 0.06
        l_wrist_rad = -math.sin(t_lag_wrist * 2.3 + phase_bias) * 0.05

        if "stir" in act or "cook" in act or "tea" in act:
            right_arm_rad = self._clamp(
                (right_arm_rad - 0.22) * drive - 0.22 * windup + math.sin(t * 5.2) * 0.16,
                -1.50,
                0.65,
            )
            r_elbow_extra = 0.58 + math.cos(t * 5.2) * 0.16
            r_wrist_rad = math.sin(t_lag_wrist * 5.2) * 0.20
            left_arm_rad = self._clamp(left_arm_rad + math.cos(t * 2.6) * 0.06, -0.75, 0.75)
            l_elbow_extra = 0.28
        elif "pour" in act:
            right_arm_rad = self._clamp(
                (right_arm_rad - 0.30) * drive - 0.26 * windup + math.sin(t * 2.4) * 0.09,
                -1.55,
                0.55,
            )
            r_elbow_extra = 0.52 * drive + 0.12
            r_wrist_rad = 0.28 * drive + math.sin(t_lag_wrist * 2.4) * 0.08
            l_elbow_extra = 0.34
        elif "point" in act:
            right_arm_rad = self._clamp(
                (right_arm_rad - 0.28) * drive - 0.30 * windup + math.sin(t * 3.8) * 0.05,
                -1.55,
                0.45,
            )
            # Pointing extends elbow cleanly after slight wind-up bend
            r_elbow_extra = max(0.06, 0.45 * max(0.0, -windup) + 0.10)
            r_wrist_rad = -0.10 * drive
        elif "reach" in act or "pick_up" in act or "pickup" in act:
            right_arm_rad = self._clamp(
                (right_arm_rad - 0.42) * drive - 0.28 * windup, -1.60, 0.50
            )
            r_elbow_extra = 0.38 * (1.0 - 0.55 * min(1.0, drive)) + 0.12
            r_wrist_rad = 0.16 * drive
        elif is_locomotion:
            s_arm = math.sin(walk_phase)
            right_arm_rad = self._clamp(s_arm * 0.34, -1.10, 0.85)
            left_arm_rad = self._clamp(-s_arm * 0.32, -0.95, 0.95)
            r_elbow_extra = 0.26 + max(0.0, -s_arm) * 0.28
            l_elbow_extra = 0.26 + max(0.0, s_arm) * 0.28
            r_wrist_rad = math.sin(walk_phase - 0.35) * 0.10
            l_wrist_rad = -math.sin(walk_phase - 0.35) * 0.10
        elif is_speaking:
            cadence = max(0.25, pose.jaw_open)
            beat = self._eased_wave(t * 4.0 + phase_bias)
            right_arm_rad = self._clamp(
                right_arm_rad + beat * 0.15 * cadence, -1.35, 0.75
            )
            left_arm_rad = self._clamp(
                left_arm_rad - self._eased_wave(t * 3.0 + phase_bias + 0.8) * 0.09 * cadence,
                -0.85,
                0.85,
            )
            r_elbow_extra = 0.34 + 0.20 * cadence * (0.5 + 0.5 * beat)
            l_elbow_extra = 0.24 + 0.12 * cadence
            r_wrist_rad = math.sin(t_lag_wrist * 4.0 + phase_bias) * 0.14 * cadence
        else:
            sway = math.sin(t * 1.65 + phase_bias)
            right_arm_rad += sway * 0.026
            left_arm_rad -= sway * 0.026
            r_elbow_extra = 0.16 + 0.03 * sway
            l_elbow_extra = 0.15 - 0.03 * sway

        # 4. Overlapping neck & head follow-through rotation
        neck_rad = pose.head_tilt * 0.32 + self._eased_wave(t_lag_spine * 1.6 + phase_bias) * 0.022
        head_rad = pose.head_tilt * 0.62
        if is_speaking:
            cadence = max(0.0, pose.jaw_open)
            head_rad += self._eased_wave(t_lag_head * 4.2 + phase_bias) * (0.042 + 0.052 * cadence)
        else:
            head_rad += self._eased_wave(t_lag_head * 1.55 + phase_bias) * 0.048

        if emo == "surprise":
            head_rad -= 0.080
            neck_rad -= 0.030
        elif emo in ("sadness", "disappointment"):
            head_rad += 0.095
            neck_rad += 0.040
        elif emo == "anger":
            head_rad += 0.050 + math.sin(t * 12.0) * 0.014
        elif emo in ("affection", "concern"):
            head_rad += 0.060 * math.sin(t_lag_head * 1.4 + phase_bias)
        elif emo == "confusion":
            head_rad -= 0.075

        neck_rad = self._clamp(neck_rad, -0.18, 0.18)
        head_rad = self._clamp(head_rad, -0.32, 0.32)
        torso_rad = self._clamp(torso_rad, -0.26, 0.28)
        pelvis_rad = self._clamp(pelvis_rad, -0.12, 0.14)

        return {
            "root_dx": root_dx,
            "root_dy": 0.0,  # Strict ground-plane lock; crouch goes through 2-bone hip_crouch_dy!
            "hip_shift_dx": hip_shift_dx,
            "hip_crouch_dy": max(0.2 * scale, hip_crouch_dy),
            "pelvis_rad": pelvis_rad,
            "torso_rad": torso_rad,
            "neck_rad": neck_rad,
            "head_rad": head_rad,
            "breath_sx": breath_sx,
            "breath_sy": breath_sy,
            "left_leg_rad": left_leg_rad,
            "right_leg_rad": right_leg_rad,
            "left_leg_lift": left_leg_lift,
            "right_leg_lift": right_leg_lift,
            "left_arm_rad": left_arm_rad,
            "right_arm_rad": right_arm_rad,
            "r_elbow_extra": r_elbow_extra,
            "l_elbow_extra": l_elbow_extra,
            "r_wrist_rad": self._clamp(r_wrist_rad, -0.48, 0.52),
            "l_wrist_rad": self._clamp(l_wrist_rad, -0.45, 0.48),
            "is_locomotion": 1.0 if is_locomotion else 0.0,
            "walk_phase": walk_phase,
            "stride_px": stride_px,
            "swing_lift_px": swing_lift_px,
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
            pat.add_color_stop_rgba(0.75, *skin_lid, 0.84)
            pat.add_color_stop_rgba(1.0, *skin_lid, 0.0)
            ctx.set_source(pat)
            ctx.arc(0, 0, eye_r * 1.15, 0, math.tau)
            ctx.fill()
            ctx.restore()

            ctx.move_to(-eye_r * 0.92, 0.0)
            _q(ctx, 0.0, eye_r * 0.46, eye_r * 0.92, 0.0)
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
        Draws skin-matched coarticulated 12-viseme mouth + subtle jaw-drop shadow
        inside the head's local transform. Strictly closed/untouched when
        `viseme == "REST"` or `jaw_open < 0.06`.
        """
        if viseme == "REST" or jaw_open < 0.06:
            return

        fa = parts.face_anchor
        head_cx = (fa["head_cx_px"] - float(parts.width) * 0.5) * sx
        head_w = fa["head_w_px"] * sx
        mx = head_cx + head_w * 0.04
        my = (fa["mouth_y_px"] - float(parts.height)) * sy
        ms = max(0.55, head_w / 76.0)
        jaw_drop_px = max(0.0, min(1.0, jaw_open)) * 3.4 * ms
        skin_shadow = shade(parts.skin_rgb, 0.82)

        ctx.save()
        ctx.translate(mx, my + jaw_drop_px * 0.35)

        # 1. Feathered skin-matched patch + subtle lower-chin jaw shadow drop
        patch_rx = 16.8 * ms
        patch_ry = (12.6 + jaw_open * 3.0) * ms
        ctx.save()
        ctx.scale(patch_rx, patch_ry)
        pat = cairo.RadialGradient(0, 0, 0.34, 0, 0, 1.0)
        pat.add_color_stop_rgba(0.0, *parts.skin_rgb, 0.97)
        pat.add_color_stop_rgba(0.68, *parts.skin_rgb, 0.89)
        pat.add_color_stop_rgba(1.0, *parts.skin_rgb, 0.0)
        ctx.set_source(pat)
        ctx.arc(0, 0, 1.0, 0, math.tau)
        ctx.fill()
        ctx.restore()

        if jaw_open >= 0.22:
            ctx.save()
            ctx.translate(0.0, (7.5 + jaw_open * 5.2) * ms)
            ctx.scale(10.0 * ms, 3.2 * ms)
            ctx.arc(0.0, 0.0, 1.0, 0.0, math.tau)
            ctx.set_source_rgba(*skin_shadow, 0.38 * min(1.0, jaw_open))
            ctx.fill()
            ctx.restore()

        # 2. Coarticulated 12-viseme anatomical cartoon shapes
        if viseme == "MBP":
            ctx.move_to(-10.8 * ms, 0.0)
            _q(ctx, 0.0, smile_amount * 3.6 * ms, 10.8 * ms, 0.0)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.6 * ms)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.stroke()
            # Pressed lower-lip shadow crease
            ctx.move_to(-6.2 * ms, 2.8 * ms)
            _q(ctx, 0.0, 4.2 * ms, 6.2 * ms, 2.8 * ms)
            ctx.set_source_rgba(*skin_shadow, 0.55)
            ctx.set_line_width(1.5 * ms)
            ctx.stroke()
        elif viseme == "FV":
            w = 11.6 * ms
            h = max(3.6, 5.8 * jaw_open) * ms
            ctx.move_to(-w, -h * 0.25)
            _q(ctx, 0.0, -h * 0.55, w, -h * 0.25)
            _q(ctx, 0.0, h * 0.85, -w, -h * 0.25)
            ctx.close_path()
            ctx.set_source_rgb(0.38, 0.09, 0.11)
            ctx.fill()
            # Upper teeth resting on tucked lower lip
            ctx.rectangle(-w * 0.72, -h * 0.35, w * 1.44, h * 0.62)
            ctx.set_source_rgb(0.98, 0.97, 0.94)
            ctx.fill()
            ctx.move_to(-w, h * 0.28)
            _q(ctx, 0.0, h * 0.88, w, h * 0.28)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.3 * ms)
            ctx.stroke()
        elif viseme in ("OO", "OH", "R"):
            rx = (6.0 if viseme == "OO" else (8.4 if viseme == "OH" else 7.2)) * ms
            ry = max(5.2, (11.8 if viseme == "OH" else 8.6) * jaw_open) * ms
            ctx.save()
            ctx.scale(rx, ry)
            ctx.arc(0, 0, 1.0, 0, math.tau)
            ctx.set_source_rgb(0.38, 0.09, 0.11)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.2 / max(rx, ry) * ms)
            ctx.stroke()
            ctx.restore()
            if viseme in ("OH", "R"):
                ctx.rectangle(-rx * 0.48, -ry * 0.78, rx * 0.96, ry * 0.30)
                ctx.set_source_rgb(0.98, 0.97, 0.94)
                ctx.fill()
                ctx.arc(0, ry * 0.36, rx * 0.46, math.pi, math.tau)
                ctx.set_source_rgb(0.85, 0.39, 0.41)
                ctx.fill()
        else:
            wide_map = {
                "AA": 14.6,
                "EE": 15.8,
                "TDNL": 11.8,
                "KG": 12.4,
                "SH": 10.2,
                "CH": 10.6,
            }
            open_map = {
                "AA": 14.2,
                "EE": 8.6,
                "TDNL": 9.2,
                "KG": 11.2,
                "SH": 8.2,
                "CH": 8.6,
            }
            w = wide_map.get(viseme, 12.0) * ms
            h = max(4.4, open_map.get(viseme, 11.0) * jaw_open) * ms
            corner_y = -h * 0.25 - smile_amount * 1.8 * ms

            ctx.move_to(-w, corner_y)
            _q(ctx, 0.0, -h * 0.48, w, corner_y)
            _q(ctx, 0.0, h * 1.24, -w, corner_y)
            ctx.close_path()
            ctx.set_source_rgb(0.42, 0.10, 0.12)
            ctx.fill_preserve()
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.2 * ms)
            ctx.stroke()

            # Clean upper teeth band
            teeth_h = h * (0.36 if viseme in ("EE", "SH", "CH") else 0.28)
            ctx.rectangle(-w * 0.64, -h * 0.26, w * 1.28, teeth_h)
            ctx.set_source_rgb(0.98, 0.97, 0.94)
            ctx.fill()

            # Coarticulated tongue tip (raised for TDNL, broad for AA/KG)
            tongue_y = h * (0.28 if viseme == "TDNL" else 0.54)
            ctx.arc(0.0, tongue_y, w * 0.38, math.pi, math.tau)
            ctx.set_source_rgb(0.86, 0.40, 0.42)
            ctx.fill()

        ctx.restore()

    def _draw_facial_rig_overlay(
        self,
        ctx: cairo.Context,
        parts: ArticulatedPuppetParts,
        pose: CharacterPoseState,
        sx: float,
        sy: float,
        *,
        emotion: str,
        action: str,
        is_speaking: bool,
        time_sec: float,
        char_seed: float = 0.0,
    ) -> None:
        """
        Dedicated 17-emotion facial acting rig:
          1. Expressive arched asymmetric eyebrows matched to sampled hair color.
          2. Independent eye gaze direction (tracking active prop or conversation
             partner with natural micro-saccades) + upper/lower eyelid squint & blink.
          3. Subtle emotional cheek blush & closed-mouth emotional expression when
             silent, or coarticulated 12-viseme lip-sync when speaking.
        """
        emo_key = (emotion or "neutral").strip().lower()
        preset = self.EXPRESSION_PRESETS.get(emo_key, self.EXPRESSION_PRESETS["neutral"])
        brow_l, brow_r, brow_tilt, upper_lid, lower_squint, emo_smile, gx, gy, blush = preset

        # Blend pose overrides smoothly
        brow_l = self._clamp(0.75 * brow_l + 0.25 * pose.eyebrow_lift, -1.0, 1.0)
        brow_r = self._clamp(0.75 * brow_r + 0.25 * pose.eyebrow_lift, -1.0, 1.0)
        smile = self._clamp(0.70 * emo_smile + 0.30 * pose.smile_amount, -1.0, 1.0)

        act = (action or "").lower()
        if any(k in act for k in ("stir", "cook", "tea", "pour", "hold", "eat", "drink", "pick_up", "reach")):
            # Look forward and slightly downward toward active hand/prop
            gx = 0.34
            gy = 0.28
        else:
            # Natural micro-saccade gaze shifts during dialogue & active listening
            saccade = math.sin(time_sec * 1.35 + char_seed * math.tau)
            gx = self._clamp(gx + 0.08 * saccade, -0.48, 0.52)
            gy = self._clamp(gy + 0.04 * math.cos(time_sec * 0.95 + char_seed * 4.1), -0.35, 0.42)

        fa = parts.face_anchor
        head_cx = (fa["head_cx_px"] - float(parts.width) * 0.5) * sx
        head_w = fa["head_w_px"] * sx
        eye_y = (fa["eye_y_px"] - float(parts.height)) * sy
        eye_r = max(4.2, head_w * 0.125)
        ms = max(0.55, head_w / 76.0)
        skin_lid = shade(parts.skin_rgb, 0.93)
        skin_shadow = shade(parts.skin_rgb, 0.80)
        brow_rgb = parts.hair_rgb

        eye_specs = (
            (head_cx - head_w * 0.145, 0.96, brow_l, -1.0),
            (head_cx + head_w * 0.185, 1.00, brow_r, 1.0),
        )

        # 1. Eyes: blink OR independent iris/pupil gaze + upper/lower eyelid acting
        if pose.blink_amount > 0.58:
            self._draw_blink_overlay(ctx, parts, sx, sy, pose.blink_amount)
        elif emo_key != "neutral" or pose.blink_amount > 0.12 or abs(gx) > 0.26 or abs(gy) > 0.12:
            lid_close = self._clamp(max(0.0, upper_lid) + pose.blink_amount * 0.65, 0.0, 0.72)
            open_scale_y = self._clamp(1.0 - upper_lid * 0.35 - pose.blink_amount * 0.55, 0.38, 1.26)
            for ex, e_scale, _, _ in eye_specs:
                er = eye_r * e_scale
                ctx.save()
                ctx.translate(ex, eye_y)

                # Soft skin base so redirected iris gaze never ghosts over static pupil
                ctx.save()
                ctx.scale(er * 1.18, er * 0.92)
                base_pat = cairo.RadialGradient(0, 0, 0.2, 0, 0, 1.0)
                base_pat.add_color_stop_rgba(0.0, *skin_lid, 0.92)
                base_pat.add_color_stop_rgba(0.78, *skin_lid, 0.75)
                base_pat.add_color_stop_rgba(1.0, *skin_lid, 0.0)
                ctx.set_source(base_pat)
                ctx.arc(0, 0, 1.0, 0, math.tau)
                ctx.fill()
                ctx.restore()

                # Almond eye white clipped for clean iris gaze & lid curtains
                ctx.save()
                ctx.scale(1.0, open_scale_y)
                ctx.move_to(-er * 0.92, 0.0)
                _q(ctx, 0.0, -er * 0.88, er * 0.92, 0.0)
                _q(ctx, 0.0, er * 0.78, -er * 0.92, 0.0)
                ctx.close_path()
                ctx.set_source_rgb(1.0, 0.99, 0.97)
                ctx.fill_preserve()
                ctx.clip()

                iris_x = gx * er * 0.44
                iris_y = gy * er * 0.36
                ctx.arc(iris_x, iris_y, er * 0.48, 0, math.tau)
                ctx.set_source_rgb(0.25, 0.14, 0.08)
                ctx.fill()
                ctx.arc(iris_x + er * 0.03, iris_y, er * 0.26, 0, math.tau)
                ctx.set_source_rgb(0.05, 0.04, 0.04)
                ctx.fill()
                # Dual lively catchlights
                ctx.arc(iris_x + er * 0.15, iris_y - er * 0.16, er * 0.13, 0, math.tau)
                ctx.set_source_rgb(1.0, 1.0, 1.0)
                ctx.fill()
                ctx.arc(iris_x - er * 0.12, iris_y + er * 0.14, er * 0.06, 0, math.tau)
                ctx.set_source_rgba(1.0, 1.0, 1.0, 0.80)
                ctx.fill()

                # Upper eyelid droop / anger hood
                if lid_close > 0.06:
                    lid_y = -er * 0.88 + lid_close * er * 1.15
                    ctx.rectangle(-er * 1.1, -er * 1.0, er * 2.2, max(0.0, lid_y + er * 1.0))
                    ctx.set_source_rgb(*skin_lid)
                    ctx.fill()

                # Lower eyelid smile crinkle / suspicion squint
                if lower_squint > 0.06:
                    sq_h = lower_squint * er * 0.72
                    ctx.move_to(-er * 1.05, er * 0.85)
                    ctx.line_to(-er * 1.05, er * 0.75 - sq_h)
                    _q(ctx, 0.0, er * 0.42 - sq_h, er * 1.05, er * 0.75 - sq_h)
                    ctx.line_to(er * 1.05, er * 0.85)
                    ctx.close_path()
                    ctx.set_source_rgb(*parts.skin_rgb)
                    ctx.fill()

                ctx.restore()  # remove almond clip

                # Crisp upper eyelash line
                ctx.save()
                ctx.scale(1.0, open_scale_y)
                lash_y = -er * 0.04 + lid_close * er * 0.34
                ctx.move_to(-er * 0.95, lash_y)
                _q(ctx, 0.0, -er * 0.88 + lid_close * er * 0.62, er * 0.95, lash_y)
                ctx.set_source_rgb(*self.INK)
                ctx.set_line_width(max(1.7, er * 0.22))
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                ctx.stroke()
                ctx.restore()

                ctx.restore()

        # 2. Expressive arched asymmetric eyebrows
        if emo_key != "neutral" or abs(pose.eyebrow_lift) > 0.08:
            for ex, e_scale, b_lift, side_sign in eye_specs:
                er = eye_r * e_scale
                base_by = eye_y - er * 1.22
                # Feathered brow-bone skin cover over painted neutral brow
                ctx.save()
                ctx.translate(ex, base_by)
                ctx.scale(er * 1.15, er * 0.52)
                b_pat = cairo.RadialGradient(0, 0, 0.2, 0, 0, 1.0)
                b_pat.add_color_stop_rgba(0.0, *parts.skin_rgb, 0.86)
                b_pat.add_color_stop_rgba(1.0, *parts.skin_rgb, 0.0)
                ctx.set_source(b_pat)
                ctx.arc(0, 0, 1.0, 0, math.tau)
                ctx.fill()
                ctx.restore()

                by = base_by - b_lift * er * 0.46
                inner_dy = brow_tilt * er * 0.38 * (-side_sign)
                arch_dy = -er * (0.28 + max(0.0, b_lift) * 0.26)
                ctx.move_to(ex - er * 0.88, by - inner_dy)
                _q(ctx, ex, by + arch_dy, ex + er * 0.88, by + inner_dy)
                ctx.set_source_rgb(*brow_rgb)
                ctx.set_line_width(max(2.0, er * 0.30))
                ctx.set_line_cap(cairo.LINE_CAP_ROUND)
                ctx.stroke()

        # 3. Warm emotional cheek blush
        if blush >= 0.16:
            ctx.save()
            ctx.translate(head_cx + head_w * 0.22, eye_y + eye_r * 1.15)
            ctx.scale(eye_r * 0.95, eye_r * 0.58)
            bl_pat = cairo.RadialGradient(0, 0, 0.1, 0, 0, 1.0)
            bl_pat.add_color_stop_rgba(0.0, 0.92, 0.40, 0.35, min(0.36, blush))
            bl_pat.add_color_stop_rgba(1.0, 0.92, 0.40, 0.35, 0.0)
            ctx.set_source(bl_pat)
            ctx.arc(0, 0, 1.0, 0, math.tau)
            ctx.fill()
            ctx.restore()

        # 4. Speaker-locked 12-viseme mouth OR strictly closed emotional lip curve
        if is_speaking and pose.viseme != "REST" and pose.jaw_open >= 0.06:
            self._draw_viseme_mouth_overlay(
                ctx, parts, sx, sy, pose.viseme, pose.jaw_open, smile
            )
        elif emo_key in ("sadness", "anger", "disappointment", "fear", "concern"):
            # Strictly closed downturn frown line when silent in negative emotions
            mx = head_cx + head_w * 0.04
            my = (fa["mouth_y_px"] - float(parts.height)) * sy
            ctx.save()
            ctx.translate(mx, my)
            ctx.save()
            ctx.scale(13.5 * ms, 7.5 * ms)
            m_pat = cairo.RadialGradient(0, 0, 0.25, 0, 0, 1.0)
            m_pat.add_color_stop_rgba(0.0, *parts.skin_rgb, 0.92)
            m_pat.add_color_stop_rgba(1.0, *parts.skin_rgb, 0.0)
            ctx.set_source(m_pat)
            ctx.arc(0, 0, 1.0, 0, math.tau)
            ctx.fill()
            ctx.restore()

            ctx.move_to(-8.8 * ms, 1.6 * ms)
            _q(ctx, 0.0, smile * 6.5 * ms, 8.8 * ms, 1.6 * ms)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.2 * ms)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.stroke()
            ctx.move_to(-4.2 * ms, 3.8 * ms)
            _q(ctx, 0.0, 2.8 * ms, 4.2 * ms, 3.8 * ms)
            ctx.set_source_rgba(*skin_shadow, 0.45)
            ctx.set_line_width(1.3 * ms)
            ctx.stroke()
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
        Renders the 14-bone hierarchical contour-aware character puppet using
        analytical 2-bone IK (`solve_two_bone_ik`), strict ground-plane foot
        locking (`< 1.0 px` drift), 12-principle animation curves, and the
        17-emotion / 12-viseme facial rig, returning complete joint telemetry.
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

        char_seed = self._character_phase_seed(parts)
        ang = self._compute_joint_angles(
            pose,
            action=action,
            emotion=emotion,
            is_speaking=is_speaking,
            time_sec=time_sec,
            facing=facing_sign,
            scale=scale,
            progress=progress,
            char_seed=char_seed,
        )

        has_14_rig = (
            parts.upper_torso is not None
            and parts.pelvis is not None
            and parts.neck is not None
            and parts.l_upper_arm is not None
            and parts.l_forearm is not None
            and parts.l_hand is not None
            and parts.r_upper_arm is not None
            and parts.r_forearm is not None
            and parts.r_hand is not None
            and parts.l_thigh is not None
            and parts.l_shin is not None
            and parts.l_foot is not None
            and parts.r_thigh is not None
            and parts.r_shin is not None
            and parts.r_foot is not None
        )

        if not has_14_rig:
            return self._draw_legacy_6_part_puppet(
                ctx, parts, pose, feet_x, feet_y, sx, sy, facing_sign, ang,
                emotion=emotion, action=action, is_speaking=is_speaking,
                time_sec=time_sec, char_seed=char_seed,
            )

        # Extract rest-pose pivots in root-local scaled coordinates (feet_y == 0.0)
        pelvis_rest = _to_local(parts.pivots["pelvis"])
        spine_rest = _to_local(parts.pivots["upper_torso"])
        neck_rest = _to_local(parts.pivots["neck"])
        head_rest = _to_local(parts.pivots["head"])

        l_hip_rest = _to_local(parts.pivots["l_thigh"])
        l_knee_rest = _to_local(parts.pivots["l_shin"])
        l_ankle_rest = _to_local(parts.pivots["l_foot"])

        r_hip_rest = _to_local(parts.pivots["r_thigh"])
        r_knee_rest = _to_local(parts.pivots["r_shin"])
        r_ankle_rest = _to_local(parts.pivots["r_foot"])

        l_sh_rest = _to_local(parts.pivots["l_upper_arm"])
        l_el_rest = _to_local(parts.pivots["l_forearm"])
        l_wr_rest = _to_local(parts.pivots["l_hand"])

        r_sh_rest = _to_local(parts.pivots["r_upper_arm"])
        r_el_rest = _to_local(parts.pivots["r_forearm"])
        r_wr_rest = _to_local(parts.pivots["r_hand"])

        l_hand_local = _to_local(parts.hand_tips.get("l_hand", parts.hand_tips["left_arm"]))
        r_hand_local = _to_local(parts.hand_tips.get("r_hand", parts.hand_tips["right_arm"]))

        # Pelvis & Spine rigid forward kinematics
        hip_dx = ang["hip_shift_dx"]
        hip_dy = ang["hip_crouch_dy"]
        pelvis_rad = ang["pelvis_rad"]
        torso_rad = ang["torso_rad"]

        t_root = (
            _Affine2D()
            .translate(feet_x + ang["root_dx"], feet_y)
            .scale(float(facing_sign), 1.0)
        )
        t_pelvis = (
            _Affine2D()
            .translate(pelvis_rest[0] + hip_dx, pelvis_rest[1] + hip_dy)
            .rotate(pelvis_rad)
            .translate(-pelvis_rest[0], -pelvis_rest[1])
        )
        l_hip_pos = t_pelvis.apply(*l_hip_rest)
        r_hip_pos = t_pelvis.apply(*r_hip_rest)

        # Solve 2-Bone Analytical Leg IK with Strict Ground-Plane Foot Locking
        is_loco = ang["is_locomotion"] > 0.5
        if is_loco:
            wp = ang["walk_phase"]
            s_w = math.sin(wp)
            c_w = math.cos(wp)
            stride = ang["stride_px"]
            lift = ang["swing_lift_px"]
            # Stance foot stays strictly at rest ground Y (`c <= 0`), swing foot arcs smoothly
            l_swing = max(0.0, c_w)
            r_swing = max(0.0, -c_w)
            l_ankle_target = (l_ankle_rest[0] - s_w * stride, l_ankle_rest[1] - l_swing * lift)
            r_ankle_target = (r_ankle_rest[0] + s_w * stride, r_ankle_rest[1] - r_swing * lift)
            l_is_stance = l_swing <= 1e-4
            r_is_stance = r_swing <= 1e-4
        else:
            # Standing / talking / cooking: BOTH ankles locked to exact rest ground points
            l_ankle_target = l_ankle_rest
            r_ankle_target = r_ankle_rest
            l_is_stance = True
            r_is_stance = True

        def _solve_leg_chain(
            hip_pos: Tuple[float, float],
            hip_r: Tuple[float, float],
            knee_r: Tuple[float, float],
            ankle_r: Tuple[float, float],
            ankle_tgt: Tuple[float, float],
            is_stance: bool,
        ) -> Tuple[float, float, float, Tuple[float, float]]:
            len1 = max(4.0, math.hypot(knee_r[0] - hip_r[0], knee_r[1] - hip_r[1]))
            len2 = max(4.0, math.hypot(ankle_r[0] - knee_r[0], ankle_r[1] - knee_r[1]))
            a1_rest = math.atan2(knee_r[1] - hip_r[1], knee_r[0] - hip_r[0])
            a2_rest = math.atan2(ankle_r[1] - knee_r[1], ankle_r[0] - knee_r[0])

            # Clamp hip vertical offset if needed so stance ankle is strictly reachable
            dx_t = ankle_tgt[0] - hip_pos[0]
            dy_t = ankle_tgt[1] - hip_pos[1]
            max_r = (len1 + len2) * 0.994
            dist_t = math.hypot(dx_t, dy_t)
            adj_hip = hip_pos
            if is_stance and dist_t > max_r and abs(dx_t) < max_r:
                req_dy = math.sqrt(max(1.0, max_r * max_r - dx_t * dx_t))
                adj_hip = (hip_pos[0], ankle_tgt[1] - req_dy)

            # bend_direction=-1.0 bends knee forward (+X) and folds shin backward (-X)
            knee_ik, ankle_ik = solve_two_bone_ik(
                adj_hip, ankle_tgt, len1, len2, bend_direction=-1.0
            )
            d_thigh = self._clamp(
                math.atan2(knee_ik[1] - adj_hip[1], knee_ik[0] - adj_hip[0]) - a1_rest,
                -0.85,
                0.85,
            )
            d_shin = math.atan2(ankle_ik[1] - knee_ik[1], ankle_ik[0] - knee_ik[0]) - a2_rest
            d_knee = self._clamp(d_shin - d_thigh, -0.04, 1.95)
            d_shin_clamped = d_thigh + d_knee

            if is_stance:
                # Plant foot sole strictly flat (0.0 rad world pitch) on y_ground
                d_ankle = -d_shin_clamped
            else:
                # Natural swing-phase ankle dorsiflexion/toe-point arc
                d_ankle = self._clamp(-0.55 * d_shin_clamped + 0.14, -0.52, 0.52)
            return d_thigh, d_knee, d_ankle, adj_hip

        l_thigh_rad, l_knee_rad, l_ankle_rad, l_hip_adj = _solve_leg_chain(
            l_hip_pos, l_hip_rest, l_knee_rest, l_ankle_rest, l_ankle_target, l_is_stance
        )
        r_thigh_rad, r_knee_rad, r_ankle_rad, r_hip_adj = _solve_leg_chain(
            r_hip_pos, r_hip_rest, r_knee_rest, r_ankle_rest, r_ankle_target, r_is_stance
        )

        # Solve 2-Bone Analytical Arm IK in upper_torso's local coordinate frame
        def _solve_arm_chain(
            sh_r: Tuple[float, float],
            el_r: Tuple[float, float],
            wr_r: Tuple[float, float],
            target_shoulder_delta: float,
            elbow_flex: float,
        ) -> Tuple[float, float]:
            len1 = max(4.0, math.hypot(el_r[0] - sh_r[0], el_r[1] - sh_r[1]))
            len2 = max(4.0, math.hypot(wr_r[0] - el_r[0], wr_r[1] - el_r[1]))
            a1_rest = math.atan2(el_r[1] - sh_r[1], el_r[0] - sh_r[0])
            a2_rest = math.atan2(wr_r[1] - el_r[1], wr_r[0] - el_r[0])
            rest_chord = math.hypot(wr_r[0] - sh_r[0], wr_r[1] - sh_r[1])
            rest_aim = math.atan2(wr_r[1] - sh_r[1], wr_r[0] - sh_r[0])

            # Shorten chord smoothly with `elbow_flex` to drive genuine 2-bone IK elbow bend
            flex_clamped = self._clamp(elbow_flex, 0.02, 1.35)
            reach_ratio = self._clamp(math.cos(flex_clamped * 0.62), 0.48, 0.992)
            target_dist = min((len1 + len2) * 0.985, max(abs(len1 - len2) + 2.0, rest_chord * reach_ratio))
            aim_angle = rest_aim + target_shoulder_delta
            wr_target = (
                sh_r[0] + target_dist * math.cos(aim_angle),
                sh_r[1] + target_dist * math.sin(aim_angle),
            )

            # bend_direction=+1.0 keeps elbow hanging naturally down/back while forearm bends inward/up!
            el_ik, wr_ik = solve_two_bone_ik(
                sh_r, wr_target, len1, len2, bend_direction=1.0
            )
            d_uarm = self._clamp(
                math.atan2(el_ik[1] - sh_r[1], el_ik[0] - sh_r[0]) - a1_rest,
                -1.75,
                1.20,
            )
            d_farm = math.atan2(wr_ik[1] - el_ik[1], wr_ik[0] - el_ik[0]) - a2_rest
            # Anatomical elbow constraint: forearm bends forward/upward (-2.15..0.12 rad in +Y-down)
            d_elbow = self._clamp(d_farm - d_uarm, -2.15, 0.15)
            return d_uarm, d_elbow

        l_uarm_rad, l_elbow_rad = _solve_arm_chain(
            l_sh_rest, l_el_rest, l_wr_rest, ang["left_arm_rad"], ang["l_elbow_extra"]
        )
        r_uarm_rad, r_elbow_rad = _solve_arm_chain(
            r_sh_rest, r_el_rest, r_wr_rest, ang["right_arm_rad"], ang["r_elbow_extra"]
        )
        l_wrist_rad = ang["l_wrist_rad"]
        r_wrist_rad = ang["r_wrist_rad"]

        # Exact _Affine2D forward kinematics for world hand tips & ground foot-lock telemetry
        t_pelvis_world = (
            t_root.copy()
            .translate(pelvis_rest[0] + hip_dx, pelvis_rest[1] + hip_dy)
            .rotate(pelvis_rad)
            .translate(-pelvis_rest[0], -pelvis_rest[1])
        )
        t_spine_world = (
            t_pelvis_world.copy()
            .translate(spine_rest[0], spine_rest[1])
            .rotate(torso_rad)
            .translate(-spine_rest[0], -spine_rest[1])
        )

        def _arm_hand_world(
            sh_r: Tuple[float, float],
            el_r: Tuple[float, float],
            wr_r: Tuple[float, float],
            u_rad: float,
            e_rad: float,
            w_rad: float,
            tip_local: Tuple[float, float],
        ) -> Tuple[float, float]:
            m = (
                t_spine_world.copy()
                .translate(sh_r[0], sh_r[1])
                .rotate(u_rad)
                .translate(-sh_r[0], -sh_r[1])
                .translate(el_r[0], el_r[1])
                .rotate(e_rad)
                .translate(-el_r[0], -el_r[1])
                .translate(wr_r[0], wr_r[1])
                .rotate(w_rad)
                .translate(-wr_r[0], -wr_r[1])
            )
            return m.apply(tip_local[0], tip_local[1])

        l_hand_world = _arm_hand_world(
            l_sh_rest, l_el_rest, l_wr_rest, l_uarm_rad, l_elbow_rad, l_wrist_rad, l_hand_local
        )
        r_hand_world = _arm_hand_world(
            r_sh_rest, r_el_rest, r_wr_rest, r_uarm_rad, r_elbow_rad, r_wrist_rad, r_hand_local
        )

        # Verify exact stance foot sole world Y drift relative to locked rest ground contact
        def _foot_sole_world_y(
            hip_adj: Tuple[float, float],
            hip_r: Tuple[float, float],
            knee_r: Tuple[float, float],
            ankle_r: Tuple[float, float],
            th_rad: float,
            kn_rad: float,
            ak_rad: float,
        ) -> float:
            m = (
                t_root.copy()
                .translate(hip_adj[0], hip_adj[1])
                .rotate(th_rad)
                .translate(-hip_r[0], -hip_r[1])
                .translate(knee_r[0], knee_r[1])
                .rotate(kn_rad)
                .translate(-knee_r[0], -knee_r[1])
                .translate(ankle_r[0], ankle_r[1])
                .rotate(ak_rad)
                .translate(-ankle_r[0], -ankle_r[1])
            )
            _, wy = m.apply(ankle_r[0], 0.0)
            return wy

        slips: list[float] = []
        if l_is_stance:
            l_wy = _foot_sole_world_y(
                l_hip_adj, l_hip_rest, l_knee_rest, l_ankle_rest,
                l_thigh_rad, l_knee_rad, l_ankle_rad,
            )
            slips.append(abs(l_wy - feet_y))
        if r_is_stance:
            r_wy = _foot_sole_world_y(
                r_hip_adj, r_hip_rest, r_knee_rest, r_ankle_rest,
                r_thigh_rad, r_knee_rad, r_ankle_rad,
            )
            slips.append(abs(r_wy - feet_y))
        stance_foot_slip_px = min(slips) if slips else 0.0

        # Render 14-bone hierarchical puppet in painter's depth order (back -> front)
        w_img, h_img = parts.width, parts.height
        boxes = parts.part_boxes

        ctx.save()
        ctx.translate(feet_x + ang["root_dx"], feet_y)
        ctx.scale(float(facing_sign), 1.0)

        # 1. Back Leg chain: l_thigh -> l_shin -> l_foot
        ctx.save()
        ctx.translate(l_hip_adj[0], l_hip_adj[1])
        ctx.rotate(l_thigh_rad)
        ctx.translate(-l_hip_rest[0], -l_hip_rest[1])
        self._blit_part(ctx, parts.l_thigh, boxes["l_thigh"], w_img, h_img, sx, sy)

        ctx.save()
        ctx.translate(l_knee_rest[0], l_knee_rest[1])
        ctx.rotate(l_knee_rad)
        ctx.translate(-l_knee_rest[0], -l_knee_rest[1])
        self._blit_part(ctx, parts.l_shin, boxes["l_shin"], w_img, h_img, sx, sy)

        ctx.save()
        ctx.translate(l_ankle_rest[0], l_ankle_rest[1])
        ctx.rotate(l_ankle_rad)
        ctx.translate(-l_ankle_rest[0], -l_ankle_rest[1])
        self._blit_part(ctx, parts.l_foot, boxes["l_foot"], w_img, h_img, sx, sy)
        ctx.restore()  # end l_foot
        ctx.restore()  # end l_shin
        ctx.restore()  # end l_thigh

        # 2. Front Leg chain: r_thigh -> r_shin -> r_foot
        ctx.save()
        ctx.translate(r_hip_adj[0], r_hip_adj[1])
        ctx.rotate(r_thigh_rad)
        ctx.translate(-r_hip_rest[0], -r_hip_rest[1])
        self._blit_part(ctx, parts.r_thigh, boxes["r_thigh"], w_img, h_img, sx, sy)

        ctx.save()
        ctx.translate(r_knee_rest[0], r_knee_rest[1])
        ctx.rotate(r_knee_rad)
        ctx.translate(-r_knee_rest[0], -r_knee_rest[1])
        self._blit_part(ctx, parts.r_shin, boxes["r_shin"], w_img, h_img, sx, sy)

        ctx.save()
        ctx.translate(r_ankle_rest[0], r_ankle_rest[1])
        ctx.rotate(r_ankle_rad)
        ctx.translate(-r_ankle_rest[0], -r_ankle_rest[1])
        self._blit_part(ctx, parts.r_foot, boxes["r_foot"], w_img, h_img, sx, sy)
        ctx.restore()  # end r_foot
        ctx.restore()  # end r_shin
        ctx.restore()  # end r_thigh

        # 3. Pelvis & Upper Body hierarchy
        ctx.save()
        ctx.translate(pelvis_rest[0] + hip_dx, pelvis_rest[1] + hip_dy)
        ctx.rotate(pelvis_rad)
        ctx.translate(-pelvis_rest[0], -pelvis_rest[1])

        # Spine / Upper Torso coordinate frame (rigid transform for arms & head)
        ctx.save()
        ctx.translate(spine_rest[0], spine_rest[1])
        ctx.rotate(torso_rad)
        ctx.translate(-spine_rest[0], -spine_rest[1])

        # 3a. Back Arm chain (drawn behind pelvis/torso): l_upper_arm -> l_forearm -> l_hand
        ctx.save()
        ctx.translate(l_sh_rest[0], l_sh_rest[1])
        ctx.rotate(l_uarm_rad)
        ctx.translate(-l_sh_rest[0], -l_sh_rest[1])
        self._blit_part(ctx, parts.l_upper_arm, boxes["l_upper_arm"], w_img, h_img, sx, sy)

        ctx.save()
        ctx.translate(l_el_rest[0], l_el_rest[1])
        ctx.rotate(l_elbow_rad)
        ctx.translate(-l_el_rest[0], -l_el_rest[1])
        self._blit_part(ctx, parts.l_forearm, boxes["l_forearm"], w_img, h_img, sx, sy)

        ctx.save()
        ctx.translate(l_wr_rest[0], l_wr_rest[1])
        ctx.rotate(l_wrist_rad)
        ctx.translate(-l_wr_rest[0], -l_wr_rest[1])
        self._blit_part(ctx, parts.l_hand, boxes["l_hand"], w_img, h_img, sx, sy)
        ctx.restore()  # end l_hand
        ctx.restore()  # end l_forearm
        ctx.restore()  # end l_upper_arm

        ctx.restore()  # temporarily exit spine to draw pelvis hem under upper_torso

        # 3b. Pelvis / lower kurta skirt overlapping hip joints cleanly
        self._blit_part(ctx, parts.pelvis, boxes["pelvis"], w_img, h_img, sx, sy)

        # Re-enter Spine / Upper Torso for chest, neck, head, and front arm
        ctx.save()
        ctx.translate(spine_rest[0], spine_rest[1])
        ctx.rotate(torso_rad)
        ctx.translate(-spine_rest[0], -spine_rest[1])

        # 3c. Upper Torso with volume-preserving breathing squash & stretch
        ctx.save()
        ctx.translate(spine_rest[0], spine_rest[1])
        ctx.scale(ang["breath_sx"], ang["breath_sy"])
        ctx.translate(-spine_rest[0], -spine_rest[1])
        self._blit_part(ctx, parts.upper_torso, boxes["upper_torso"], w_img, h_img, sx, sy)
        ctx.restore()

        # 3d. Neck -> Head + Dedicated 17-Emotion / 12-Viseme Facial Rig
        ctx.save()
        ctx.translate(neck_rest[0], neck_rest[1])
        ctx.rotate(ang["neck_rad"])
        ctx.translate(-neck_rest[0], -neck_rest[1])
        self._blit_part(ctx, parts.neck, boxes["neck"], w_img, h_img, sx, sy)

        ctx.save()
        ctx.translate(head_rest[0], head_rest[1])
        ctx.rotate(ang["head_rad"])
        ctx.translate(-head_rest[0], -head_rest[1])
        self._blit_part(ctx, parts.head, boxes["head"], w_img, h_img, sx, sy)
        self._draw_facial_rig_overlay(
            ctx,
            parts,
            pose,
            sx,
            sy,
            emotion=emotion,
            action=action,
            is_speaking=is_speaking,
            time_sec=time_sec,
            char_seed=char_seed,
        )
        ctx.restore()  # end head
        ctx.restore()  # end neck

        # 3e. Front Arm chain (drawn in front of torso): r_upper_arm -> r_forearm -> r_hand
        ctx.save()
        ctx.translate(r_sh_rest[0], r_sh_rest[1])
        ctx.rotate(r_uarm_rad)
        ctx.translate(-r_sh_rest[0], -r_sh_rest[1])
        self._blit_part(ctx, parts.r_upper_arm, boxes["r_upper_arm"], w_img, h_img, sx, sy)

        ctx.save()
        ctx.translate(r_el_rest[0], r_el_rest[1])
        ctx.rotate(r_elbow_rad)
        ctx.translate(-r_el_rest[0], -r_el_rest[1])
        self._blit_part(ctx, parts.r_forearm, boxes["r_forearm"], w_img, h_img, sx, sy)

        ctx.save()
        ctx.translate(r_wr_rest[0], r_wr_rest[1])
        ctx.rotate(r_wrist_rad)
        ctx.translate(-r_wr_rest[0], -r_wr_rest[1])
        self._blit_part(ctx, parts.r_hand, boxes["r_hand"], w_img, h_img, sx, sy)
        ctx.restore()  # end r_hand
        ctx.restore()  # end r_forearm
        ctx.restore()  # end r_upper_arm

        ctx.restore()  # end spine
        ctx.restore()  # end pelvis
        ctx.restore()  # end root

        total_head_deg = round(math.degrees(ang["neck_rad"] + ang["head_rad"]), 2)
        r_arm_deg = round(math.degrees(r_uarm_rad + 0.45 * r_elbow_rad), 2)
        l_arm_deg = round(math.degrees(l_uarm_rad + 0.45 * l_elbow_rad), 2)
        leg_stride_deg = round(math.degrees(abs(r_thigh_rad - l_thigh_rad)), 2)

        return {
            "head_deg": total_head_deg,
            "r_arm_deg": r_arm_deg,
            "l_arm_deg": l_arm_deg,
            "r_elbow_deg": round(math.degrees(abs(r_elbow_rad)), 2),
            "l_elbow_deg": round(math.degrees(abs(l_elbow_rad)), 2),
            "r_knee_deg": round(math.degrees(max(0.0, r_knee_rad)), 2),
            "l_knee_deg": round(math.degrees(max(0.0, l_knee_rad)), 2),
            "leg_stride_deg": leg_stride_deg,
            "r_hand_world": (round(r_hand_world[0], 2), round(r_hand_world[1], 2)),
            "l_hand_world": (round(l_hand_world[0], 2), round(l_hand_world[1], 2)),
            "r_hand_x": round(r_hand_world[0], 2),
            "r_hand_y": round(r_hand_world[1], 2),
            "l_hand_x": round(l_hand_world[0], 2),
            "l_hand_y": round(l_hand_world[1], 2),
            "stance_foot_slip_px": round(stance_foot_slip_px, 4),
            "part_count": 14,
        }

    def _draw_legacy_6_part_puppet(
        self,
        ctx: cairo.Context,
        parts: ArticulatedPuppetParts,
        pose: CharacterPoseState,
        feet_x: float,
        feet_y: float,
        sx: float,
        sy: float,
        facing_sign: int,
        ang: dict[str, float],
        *,
        emotion: str,
        action: str,
        is_speaking: bool,
        time_sec: float,
        char_seed: float,
    ) -> dict[str, Any]:
        """Backward-compatible fallback if a caller manually constructed 6-part ArticulatedPuppetParts."""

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

        t_root = (
            _Affine2D()
            .translate(feet_x + ang["root_dx"], feet_y)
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

        ctx.save()
        ctx.translate(feet_x + ang["root_dx"], feet_y)
        ctx.scale(float(facing_sign), 1.0)

        ctx.save()
        ctx.translate(l_leg_piv[0], l_leg_piv[1] + ang["left_leg_lift"])
        ctx.rotate(ang["left_leg_rad"])
        ctx.translate(-l_leg_piv[0], -l_leg_piv[1])
        self._blit_part(ctx, parts.left_leg, parts.part_boxes["left_leg"], parts.width, parts.height, sx, sy)
        ctx.restore()

        ctx.save()
        ctx.translate(r_leg_piv[0], r_leg_piv[1] + ang["right_leg_lift"])
        ctx.rotate(ang["right_leg_rad"])
        ctx.translate(-r_leg_piv[0], -r_leg_piv[1])
        self._blit_part(ctx, parts.right_leg, parts.part_boxes["right_leg"], parts.width, parts.height, sx, sy)
        ctx.restore()

        ctx.save()
        ctx.translate(torso_piv[0], torso_piv[1])
        ctx.rotate(ang["torso_rad"])
        ctx.scale(ang["breath_sx"], ang["breath_sy"])
        ctx.translate(-torso_piv[0], -torso_piv[1])

        ctx.save()
        ctx.translate(l_arm_piv[0], l_arm_piv[1])
        ctx.rotate(ang["left_arm_rad"])
        ctx.translate(-l_arm_piv[0], -l_arm_piv[1])
        self._blit_part(ctx, parts.left_arm, parts.part_boxes["left_arm"], parts.width, parts.height, sx, sy)
        ctx.restore()

        self._blit_part(ctx, parts.torso, parts.part_boxes["torso"], parts.width, parts.height, sx, sy)

        ctx.save()
        ctx.translate(head_piv[0], head_piv[1])
        ctx.rotate(ang["head_rad"])
        ctx.translate(-head_piv[0], -head_piv[1])
        self._blit_part(ctx, parts.head, parts.part_boxes["head"], parts.width, parts.height, sx, sy)
        self._draw_facial_rig_overlay(
            ctx, parts, pose, sx, sy,
            emotion=emotion, action=action, is_speaking=is_speaking,
            time_sec=time_sec, char_seed=char_seed,
        )
        ctx.restore()

        ctx.save()
        ctx.translate(r_arm_piv[0], r_arm_piv[1])
        ctx.rotate(ang["right_arm_rad"])
        ctx.translate(-r_arm_piv[0], -r_arm_piv[1])
        self._blit_part(ctx, parts.right_arm, parts.part_boxes["right_arm"], parts.width, parts.height, sx, sy)
        ctx.restore()

        ctx.restore()
        ctx.restore()

        return {
            "head_deg": round(math.degrees(ang["head_rad"]), 2),
            "r_arm_deg": round(math.degrees(ang["right_arm_rad"]), 2),
            "l_arm_deg": round(math.degrees(ang["left_arm_rad"]), 2),
            "r_elbow_deg": 0.0,
            "l_elbow_deg": 0.0,
            "r_knee_deg": 0.0,
            "l_knee_deg": 0.0,
            "leg_stride_deg": round(
                math.degrees(abs(ang["right_leg_rad"] - ang["left_leg_rad"])), 2
            ),
            "r_hand_world": (round(r_hand_world[0], 2), round(r_hand_world[1], 2)),
            "l_hand_world": (round(l_hand_world[0], 2), round(l_hand_world[1], 2)),
            "r_hand_x": round(r_hand_world[0], 2),
            "r_hand_y": round(r_hand_world[1], 2),
            "l_hand_x": round(l_hand_world[0], 2),
            "l_hand_y": round(l_hand_world[1], 2),
            "stance_foot_slip_px": 0.0,
            "part_count": 6,
        }
