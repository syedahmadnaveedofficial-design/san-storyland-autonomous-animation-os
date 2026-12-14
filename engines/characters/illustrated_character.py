from __future__ import annotations

import base64
import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple

import cairo
import httpx
import numpy as np
from PIL import Image

from engines.characters.studio import TraditionalCharacterStudio, hex_to_rgb
from engines.rigging.articulated_puppet import (
    ArticulatedPuppetDecomposer,
    ArticulatedPuppetParts,
    ArticulatedPuppetRenderer,
)
from engines.rigging.skeleton import CharacterPoseState
from schemas.production import CharacterAppearance, FinancialAuthorizationRequest
from security.financial_firewall.firewall import ZeroCostFinancialFirewall
from security.secret_management.redactor import get_secret


@dataclass
class _SpriteMetadata:
    width: int
    height: int
    head_cx_norm: float
    head_w_norm: float
    eye_y_norm: float
    mouth_y_norm: float
    skin_rgb: Tuple[float, float, float]


def _dilate4(mask: np.ndarray) -> np.ndarray:
    """Fast 4-connected binary dilation using pure NumPy."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


class IllustratedCharacterStudio:
    """
    Generates, extracts, caches, decomposes, and hierarchically puppet-animates
    Autodraft-inspired traditional South Asian 2D hand-illustrated characters
    using Cloudflare Workers AI `@cf/black-forest-labs/flux-1-schnell`.

    Every prepared FLUX illustration is automatically decomposed into 6
    independently articulated anatomical layers (`head`, `torso`, `left_arm`,
    `right_arm`, `left_leg`, `right_leg`) plus `full_fallback` via
    `ArticulatedPuppetDecomposer` and rendered through
    `ArticulatedPuppetRenderer` with real independent joint rotations,
    grounded foot-lock stride cycles, IK-driven hand gestures returning exact
    world-space prop attachment coordinates, strict speaker-locked 12-viseme
    lip-sync, canonical height normalization, and deterministic cross-scene
    character identity hashing.

    Falls back cleanly to `TraditionalCharacterStudio` only when Cloudflare
    Workers AI is unavailable.
    """

    INK = (0.16, 0.10, 0.07)

    CANONICAL_HEIGHT_SCALE = {
        "child": 0.74,
        "elder": 0.96,
        "adult": 1.00,
    }

    STYLE_LOCK = (
        "Single full-body traditional 2D hand-drawn South Asian cartoon character standing centered "
        "from head to feet on a completely solid pure white (#FFFFFF) background, "
        "classic Indian and Pakistani animated moral storybook illustration style (Autodraft style), "
        "crisp warm dark-brown ink outlines, rich cel-shaded gouache painting, expressive almond eyes, "
        "warm natural smile with closed resting mouth, three-quarter front view facing right, "
        "full shoes clearly visible at bottom, NO text, NO watermark, NO extra people, "
        "NO shadows on background, NO props on floor, NO background clutter, "
        "NOT photorealistic, NOT 3D CGI"
    )

    def __init__(
        self,
        firewall: ZeroCostFinancialFirewall | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.firewall = firewall
        self.cache_dir = cache_dir or Path("/tmp/storyland_char_cache")
        self.cf_account = get_secret("CLOUDFLARE_ACCOUNT_ID")
        self.cf_token = get_secret("CLOUDFLARE_API_TOKEN")
        self.fallback_studio = TraditionalCharacterStudio()
        self.decomposer = ArticulatedPuppetDecomposer()
        self.puppet_renderer = ArticulatedPuppetRenderer()

        self._surface_cache: dict[str, cairo.ImageSurface] = {}
        self._parts_cache: dict[str, ArticulatedPuppetParts] = {}
        self._meta_cache: dict[str, _SpriteMetadata] = {}
        self._failed_keys: set[str] = set()
        self._surface_buffers: dict[str, bytearray] = {}

        self.last_joint_telemetry: dict[str, Any] = {}
        self._character_telemetry: dict[str, dict[str, Any]] = {}

    @classmethod
    def canonical_height_scale(cls, char: CharacterAppearance) -> float:
        """
        Enforces canonical height normalization across all scenes:
        child = 0.74, elder = 0.96, adult = 1.00.
        """
        if char.age_group == "child" or char.gender in ("child_boy", "child_girl"):
            return cls.CANONICAL_HEIGHT_SCALE["child"]
        if char.age_group == "elder" or char.gender in ("elder_male", "elder_female"):
            return cls.CANONICAL_HEIGHT_SCALE["elder"]
        return cls.CANONICAL_HEIGHT_SCALE["adult"]

    @staticmethod
    def _character_cache_key(char: CharacterAppearance) -> str:
        """
        Deterministic character identity hash (`character_id + archetype +
        clothing_style`) so characters remain 100% consistent across all scenes
        even if minor prompt/color metadata varies.
        """
        cid = (char.character_id or "").strip().lower()
        archetype = (char.archetype or "").strip().lower()
        clothing = (char.clothing_style or "").strip().lower()
        sig = f"{cid}|{archetype}|{clothing}|v9.1"
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]

    def get_last_joint_telemetry(self, character_id: str | None = None) -> dict[str, Any]:
        """
        Returns the latest joint telemetry dict (`head_deg`, `r_arm_deg`,
        `l_arm_deg`, `leg_stride_deg`, `r_hand_world`, `l_hand_world`) for prop
        attachment and QA verification.
        """
        if character_id is not None and character_id in self._character_telemetry:
            return dict(self._character_telemetry[character_id])
        return dict(self.last_joint_telemetry)

    def get_puppet_parts(
        self,
        char: CharacterAppearance,
        job_id: str | None = None,
    ) -> ArticulatedPuppetParts | None:
        """Returns the decomposed `ArticulatedPuppetParts` for a character, preparing if needed."""
        self.prepare_character(char, job_id=job_id)
        return self._parts_cache.get(self._character_cache_key(char))

    def _build_character_prompt(self, char: CharacterAppearance) -> str:
        gender_desc = {
            "male": "South Asian adult man",
            "female": "South Asian adult woman",
            "child_boy": "young South Asian village boy",
            "child_girl": "young South Asian village girl",
            "elder_male": "kindly elderly South Asian grandfather with white beard and moustache",
            "elder_female": "warm elderly South Asian grandmother with silver hair and draped dupatta",
        }.get(char.gender, "South Asian character")

        age_desc = {
            "child": "around 8-10 years old, cheerful youthful proportions",
            "young_adult": "in their 20s, lively expressive face",
            "middle_aged": "in their 40s, warm experienced expression",
            "elder": "in their 60s-70s, gentle wise expression",
        }.get(char.age_group, "")

        clothing = char.clothing_style.replace("_", " ")
        return (
            f"{gender_desc}, {age_desc}, archetype: {char.archetype}. "
            f"Wearing traditional South Asian {clothing} in primary color {char.outfit_primary_hex} "
            f"with accent trim {char.outfit_secondary_hex}, skin tone {char.skin_tone_hex}, "
            f"hair color {char.hair_hex}. {self.STYLE_LOCK}."
        )

    @staticmethod
    def extract_transparent_rgba(img: Image.Image) -> Image.Image | None:
        """
        Clean border flood-fill + luminance/saturation chroma alpha extraction
        followed by anti-halo edge decontamination. Removes the solid white
        backdrop from the outer edges inward without eating into white clothing
        enclosed inside dark-brown ink outlines.
        """
        rgb_img = img.convert("RGB")
        max_dim = 768
        if max(rgb_img.size) > max_dim:
            rgb_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        arr = np.asarray(rgb_img, dtype=np.float32)
        h, w, _ = arr.shape
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        lum = 0.299 * r + 0.587 * g + 0.114 * b
        sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

        is_bg_candidate = (lum >= 228.0) & (sat <= 30.0)

        seed = np.zeros((h, w), dtype=bool)
        seed[0, :] = is_bg_candidate[0, :]
        seed[-1, :] = is_bg_candidate[-1, :]
        seed[:, 0] = is_bg_candidate[:, 0]
        seed[:, -1] = is_bg_candidate[:, -1]

        bg_mask = seed.copy()
        frontier = seed.copy()
        while frontier.any():
            expanded = _dilate4(frontier)
            frontier = expanded & is_bg_candidate & (~bg_mask)
            bg_mask |= frontier

        alpha = np.full((h, w), 255.0, dtype=np.float32)
        alpha[bg_mask] = 0.0

        edge1 = _dilate4(bg_mask) & (~bg_mask)
        edge2 = _dilate4(bg_mask | edge1) & (~(bg_mask | edge1))

        if edge1.any():
            e1_lum = lum[edge1]
            e1_sat = sat[edge1]
            whiteness = np.clip((e1_lum - 175.0) / 67.0, 0.0, 1.0) * np.clip(
                1.0 - e1_sat / 48.0, 0.0, 1.0
            )
            alpha[edge1] = 255.0 * (1.0 - whiteness)
            decontam = np.clip(whiteness * 0.45, 0.0, 0.45)[:, None]
            ink_rgb = np.array([42.0, 26.0, 18.0], dtype=np.float32)
            arr[edge1] = arr[edge1] * (1.0 - decontam) + ink_rgb * decontam

        if edge2.any():
            e2_lum = lum[edge2]
            e2_sat = sat[edge2]
            whiteness2 = np.clip((e2_lum - 218.0) / 34.0, 0.0, 1.0) * np.clip(
                1.0 - e2_sat / 26.0, 0.0, 1.0
            )
            alpha[edge2] = 255.0 * (1.0 - 0.65 * whiteness2)

        alpha_u8 = np.clip(np.rint(alpha), 0, 255).astype(np.uint8)
        fg_mask = alpha_u8 > 20
        fg_ratio = float(fg_mask.sum()) / float(max(1, h * w))
        if fg_ratio < 0.02:
            return None

        rgb_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        rgb_u8[alpha_u8 == 0] = 0
        rgba = np.dstack([rgb_u8, alpha_u8])
        rgba = ArticulatedPuppetDecomposer._decontaminate_edges(rgba)

        fg_mask = rgba[:, :, 3] > 20
        if not fg_mask.any():
            return None

        ys, xs = np.where(fg_mask)
        pad = 8
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + pad + 1)
        cropped = rgba[y0:y1, x0:x1]
        return Image.fromarray(cropped, mode="RGBA")

    def get_or_generate_character_png(
        self,
        char: CharacterAppearance,
        job_id: str | None = None,
    ) -> Path | None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key = self._character_cache_key(char)
        out_png = self.cache_dir / f"char_{key}.png"
        if out_png.exists() and out_png.stat().st_size > 4_000:
            return out_png

        if key in self._failed_keys:
            return None

        if not self.cf_account or not self.cf_token:
            self._failed_keys.add(key)
            return None

        if self.firewall is not None:
            decision = self.firewall.authorize(
                FinancialAuthorizationRequest(
                    job_id=job_id,
                    provider="cloudflare_workers_ai",
                    operation="flux_character_illustration",
                    units=150.0,
                    unit_type="neurons_per_day",
                    estimated_cost_pkr=0.0,
                    contains_private_data=False,
                )
            )
            if not decision.allowed:
                self._failed_keys.add(key)
                return None

        prompt = self._build_character_prompt(char)
        url = (
            f"https://api.cloudflare.com/client/v4/accounts/{self.cf_account}"
            "/ai/run/@cf/black-forest-labs/flux-1-schnell"
        )
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {self.cf_token}",
                        "Content-Type": "application/json",
                    },
                    json={"prompt": prompt, "steps": 4},
                )
                if resp.status_code != 200:
                    self._failed_keys.add(key)
                    return None
                ctype = resp.headers.get("content-type", "")
                if "application/json" in ctype:
                    b64 = resp.json().get("result", {}).get("image")
                    if not b64:
                        self._failed_keys.add(key)
                        return None
                    img_bytes = base64.b64decode(b64)
                else:
                    img_bytes = resp.content

            raw_img = Image.open(io.BytesIO(img_bytes))
            rgba_sprite = self.extract_transparent_rgba(raw_img)
            if rgba_sprite is None:
                self._failed_keys.add(key)
                return None

            rgba_sprite.save(out_png, format="PNG")
            if self.firewall is not None:
                self.firewall.reconcile("cloudflare_workers_ai", 150.0, 150.0, job_id=job_id)
            return out_png
        except Exception:
            self._failed_keys.add(key)
            return None

    def prepare_character(
        self,
        char: CharacterAppearance,
        job_id: str | None = None,
    ) -> tuple[cairo.ImageSurface | None, bool]:
        """
        Pre-generates/loads the character's RGBA PNG, automatically decomposes
        it into the 6 articulated `ArticulatedPuppetParts` layers + fallback,
        and caches them once per deterministic character identity.
        Returns `(surface, used_illustrated_character)`.
        """
        key = self._character_cache_key(char)
        if key in self._surface_cache and key in self._parts_cache:
            return self._surface_cache[key], True

        png_path = self.get_or_generate_character_png(char, job_id=job_id)
        if png_path is None:
            return None, False

        try:
            rgba_img = Image.open(png_path).convert("RGBA")
            is_child = char.age_group == "child" or char.gender in ("child_boy", "child_girl")
            parts = self.decomposer.decompose_rgba_image(
                rgba_img,
                fallback_skin_rgb=hex_to_rgb(char.skin_tone_hex),
                is_child=is_child,
            )
            fa = parts.face_anchor
            meta = _SpriteMetadata(
                width=parts.width,
                height=parts.height,
                head_cx_norm=fa["head_cx_norm"],
                head_w_norm=fa["head_w_norm"],
                eye_y_norm=fa["eye_y_norm"],
                mouth_y_norm=fa["mouth_y_norm"],
                skin_rgb=parts.skin_rgb,
            )
            self._parts_cache[key] = parts
            self._surface_cache[key] = parts.full_fallback
            self._meta_cache[key] = meta
            return parts.full_fallback, True
        except Exception:
            self._failed_keys.add(key)
            return None, False

    @staticmethod
    def _fallback_telemetry(
        pose: CharacterPoseState,
        anchor_x: float,
        anchor_y: float,
        scale: float,
    ) -> dict[str, Any]:
        joints = pose.joints or {}
        rh = joints.get("r_hand", (54.0 * scale, 18.0 * scale))
        lh = joints.get("l_hand", (-54.0 * scale, 18.0 * scale))
        rs = joints.get("r_shoulder", (34.0 * scale, -72.0 * scale))
        ls = joints.get("l_shoulder", (-34.0 * scale, -72.0 * scale))
        r_ang = math.degrees(math.atan2(rh[1] - rs[1], rh[0] - rs[0]) - 1.31)
        l_ang = math.degrees(math.atan2(lh[1] - ls[1], lh[0] - ls[0]) - 1.83)
        return {
            "head_deg": round(math.degrees(pose.head_tilt), 2),
            "r_arm_deg": round(r_ang, 2),
            "l_arm_deg": round(l_ang, 2),
            "leg_stride_deg": 0.0,
            "r_hand_world": (round(anchor_x + rh[0], 2), round(anchor_y + rh[1], 2)),
            "l_hand_world": (round(anchor_x + lh[0], 2), round(anchor_y + lh[1], 2)),
        }

    def draw_character(
        self,
        ctx: cairo.Context,
        char: CharacterAppearance,
        pose: CharacterPoseState,
        anchor_x: float,
        anchor_y: float,
        base_scale: float = 1.0,
        *,
        action: str = "talk_open",
        emotion: str = "neutral",
        is_speaking: bool | None = None,
        time_sec: float | None = None,
        progress: float = 0.0,
        job_id: str | None = None,
    ) -> bool:
        """
        Renders the character via hierarchical articulated 2D puppet animation
        (independent head, torso, left/right arms, and left/right legs) with
        canonical height normalization, strict speaker-locked 12-viseme
        lip-sync, eye blinks, and live joint telemetry for prop attachment & QA.

        Falls back to `TraditionalCharacterStudio` only if Cloudflare Workers AI
        is unavailable.

        Returns `used_illustrated_character` (`True` if illustrated puppet was used).
        """
        canonical_h = self.canonical_height_scale(char)
        s = base_scale * canonical_h

        surf, used_illustrated = self.prepare_character(char, job_id=job_id)
        key = self._character_cache_key(char)
        parts = self._parts_cache.get(key)

        if not used_illustrated or surf is None or parts is None:
            norm_base = s / max(1e-3, char.height_scale)
            self.fallback_studio.draw_character(
                ctx, char, pose, anchor_x, anchor_y, base_scale=norm_base
            )
            telemetry = self._fallback_telemetry(pose, anchor_x, anchor_y, s)
            self.last_joint_telemetry = telemetry
            self._character_telemetry[char.character_id] = telemetry
            return False

        t = pose.time_sec if time_sec is None else time_sec
        speaking = (
            (pose.viseme != "REST" and pose.jaw_open >= 0.06)
            if is_speaking is None
            else is_speaking
        )
        facing = 1 if pose.facing >= 0 else -1

        telemetry = self.puppet_renderer.draw_articulated_puppet(
            ctx,
            parts,
            pose,
            anchor_x,
            anchor_y,
            s,
            action=action,
            emotion=emotion,
            is_speaking=speaking,
            time_sec=t,
            facing=facing,
            progress=progress,
            body_width_scale=char.body_width_scale,
        )
        self.last_joint_telemetry = telemetry
        self._character_telemetry[char.character_id] = telemetry
        return True
