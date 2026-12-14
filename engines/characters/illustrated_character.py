from __future__ import annotations

import base64
import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cairo
import httpx
import numpy as np
from PIL import Image

from engines.characters.studio import TraditionalCharacterStudio, _q, hex_to_rgb, shade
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
    Generates, extracts, caches, and puppet-animates Autodraft-inspired traditional
    South Asian 2D hand-illustrated character sprites (transparent RGBA PNG ->
    premultiplied Cairo FORMAT_ARGB32 ImageSurface) using Cloudflare Workers AI
    `@cf/black-forest-labs/flux-1-schnell`.

    Supports expressive 2.5D puppet acting (breathing squash-and-stretch, walk/run
    stride bounce & stage travel, emotional gesture leans with anticipation and
    follow-through, facing flip, synchronized skin-matched 12-viseme lip-sync
    strictly locked to the active speaker, and subtle eye blinking).
    Falls back cleanly to `TraditionalCharacterStudio` only when Cloudflare Workers AI
    is unavailable.
    """

    INK = (0.16, 0.10, 0.07)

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
        self._surface_cache: dict[str, cairo.ImageSurface] = {}
        self._meta_cache: dict[str, _SpriteMetadata] = {}
        self._failed_keys: set[str] = set()
        self._surface_buffers: dict[str, bytearray] = {}

    @staticmethod
    def _character_cache_key(char: CharacterAppearance) -> str:
        sig = (
            f"{char.character_id}|{char.gender}|{char.age_group}|{char.archetype}|"
            f"{char.clothing_style}|{char.skin_tone_hex}|{char.outfit_primary_hex}|"
            f"{char.outfit_secondary_hex}|{char.hair_hex}|v9.1"
        )
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]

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
        Clean border flood-fill + luminance/saturation chroma alpha extraction.
        Removes the solid white backdrop from the outer edges inward with feathered
        anti-aliased boundaries, without eating into white clothing enclosed inside
        dark-brown ink outlines.
        """
        rgb_img = img.convert("RGB")
        # Normalize to a crisp working height for fast, consistent flood-fill & <1ms blitting
        max_dim = 768
        if max(rgb_img.size) > max_dim:
            rgb_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        arr = np.asarray(rgb_img, dtype=np.float32)
        h, w, _ = arr.shape
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        lum = 0.299 * r + 0.587 * g + 0.114 * b
        sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

        # Candidate exterior white / near-white studio backdrop pixels
        is_bg_candidate = (lum >= 228.0) & (sat <= 30.0)

        # Seed strictly from the 4 outer image borders so enclosed white clothes stay intact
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

        # Feathered anti-aliased fringe removal along the 2px exterior boundary
        edge1 = _dilate4(bg_mask) & (~bg_mask)
        edge2 = _dilate4(bg_mask | edge1) & (~(bg_mask | edge1))

        if edge1.any():
            e1_lum = lum[edge1]
            e1_sat = sat[edge1]
            whiteness = np.clip((e1_lum - 175.0) / 67.0, 0.0, 1.0) * np.clip(
                1.0 - e1_sat / 48.0, 0.0, 1.0
            )
            alpha[edge1] = 255.0 * (1.0 - whiteness)
            # Subtle white-halo decontamination on semi-transparent fringe pixels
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

        # Zero RGB in fully transparent background pixels for clean compression & premultiplication
        rgb_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        rgb_u8[alpha_u8 == 0] = 0
        rgba = np.dstack([rgb_u8, alpha_u8])

        # Tight crop around character silhouette with small padding
        ys, xs = np.where(fg_mask)
        pad = 8
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + pad + 1)
        cropped = rgba[y0:y1, x0:x1]
        return Image.fromarray(cropped, mode="RGBA")

    @staticmethod
    def _analyze_sprite_metadata(
        rgba_img: Image.Image,
        char: CharacterAppearance,
    ) -> _SpriteMetadata:
        """
        Inspects the cropped RGBA sprite silhouette once to locate head center,
        eye/mouth anchors, and skin tone for seamless animated lip-sync & blinks.
        """
        arr = np.asarray(rgba_img, dtype=np.uint8)
        h, w, _ = arr.shape
        alpha = arr[:, :, 3]

        # Head occupies roughly top 6%..25% of full-body cartoon sprite
        head_y0 = int(h * 0.06)
        head_y1 = max(head_y0 + 2, int(h * 0.25))
        head_band = alpha[head_y0:head_y1, :] > 40
        ys, xs = np.where(head_band)
        if xs.size > 16:
            head_cx_norm = float(xs.mean()) / float(max(1, w))
            x_low, x_high = np.percentile(xs, [8, 92])
            head_w_norm = max(0.14, min(0.45, float(x_high - x_low) / float(max(1, w))))
        else:
            head_cx_norm = 0.50
            head_w_norm = 0.26

        fallback_skin = hex_to_rgb(char.skin_tone_hex)
        # Sample skin color in central face band (avoiding hair/eyes/ink)
        face_y0 = int(h * 0.12)
        face_y1 = max(face_y0 + 2, int(h * 0.22))
        face_x0 = max(0, int((head_cx_norm - head_w_norm * 0.28) * w))
        face_x1 = min(w, int((head_cx_norm + head_w_norm * 0.28) * w))
        patch = arr[face_y0:face_y1, face_x0:face_x1]

        skin_rgb = fallback_skin
        if patch.size > 0:
            p_rgb = patch[:, :, :3].astype(np.float32) / 255.0
            p_a = patch[:, :, 3]
            p_lum = 0.299 * p_rgb[:, :, 0] + 0.587 * p_rgb[:, :, 1] + 0.114 * p_rgb[:, :, 2]
            fb = np.array(fallback_skin, dtype=np.float32)
            dist = np.linalg.norm(p_rgb - fb[None, None, :], axis=2)
            valid = (p_a > 200) & (p_lum > 0.28) & (p_lum < 0.92) & (dist < 0.35)
            if int(valid.sum()) >= 12:
                med = np.median(p_rgb[valid], axis=0)
                skin_rgb = (
                    float(0.65 * med[0] + 0.35 * fallback_skin[0]),
                    float(0.65 * med[1] + 0.35 * fallback_skin[1]),
                    float(0.65 * med[2] + 0.35 * fallback_skin[2]),
                )

        # Child characters have slightly larger head proportion than adults
        eye_y = 0.148 if char.age_group == "child" else 0.132
        mouth_y = 0.212 if char.age_group == "child" else 0.192

        return _SpriteMetadata(
            width=w,
            height=h,
            head_cx_norm=head_cx_norm,
            head_w_norm=head_w_norm,
            eye_y_norm=eye_y,
            mouth_y_norm=mouth_y,
            skin_rgb=skin_rgb,
        )

    def _pil_rgba_to_cairo_surface(
        self, cache_key: str, rgba_img: Image.Image
    ) -> cairo.ImageSurface:
        """
        Converts a Pillow RGBA image into a premultiplied BGRA Cairo FORMAT_ARGB32
        ImageSurface for <1ms per-frame blitting.
        """
        rgba = np.asarray(rgba_img.convert("RGBA"), dtype=np.uint16)
        h, w, _ = rgba.shape
        a = rgba[:, :, 3:4]
        rgb_premul = (rgba[:, :, :3] * a + 127) // 255
        bgra = np.empty((h, w, 4), dtype=np.uint8)
        bgra[:, :, 0] = rgb_premul[:, :, 2]
        bgra[:, :, 1] = rgb_premul[:, :, 1]
        bgra[:, :, 2] = rgb_premul[:, :, 0]
        bgra[:, :, 3] = rgba[:, :, 3]

        buf = bytearray(bgra.tobytes())
        self._surface_buffers[cache_key] = buf
        return cairo.ImageSurface.create_for_data(buf, cairo.FORMAT_ARGB32, w, h, w * 4)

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
        Pre-generates/loads and caches the character's RGBA Cairo surface once per
        character. Returns `(surface, used_illustrated_character)`.
        """
        key = self._character_cache_key(char)
        if key in self._surface_cache:
            return self._surface_cache[key], True

        png_path = self.get_or_generate_character_png(char, job_id=job_id)
        if png_path is None:
            return None, False

        try:
            rgba_img = Image.open(png_path).convert("RGBA")
            meta = self._analyze_sprite_metadata(rgba_img, char)
            surf = self._pil_rgba_to_cairo_surface(key, rgba_img)
            self._surface_cache[key] = surf
            self._meta_cache[key] = meta
            return surf, True
        except Exception:
            self._failed_keys.add(key)
            return None, False

    def _compute_puppet_transform(
        self,
        t: float,
        action: str,
        emotion: str,
        is_speaking: bool,
        jaw_open: float,
        facing: int,
        scale: float,
        progress: float,
    ) -> tuple[float, float, float, float, float]:
        """
        Computes expressive 2.5D puppet acting parameters anchored at the feet:
        returns `(offset_x, offset_y, lean_rad, scale_x, scale_y)`.
        """
        act = (action or "talk_open").lower()
        emo = (emotion or "neutral").lower()

        # 1. Organic volume-preserving breathing squash-and-stretch
        breath_wave = math.sin(t * 2.2)
        scale_y = 1.0 + breath_wave * 0.014
        scale_x = 1.0 - breath_wave * 0.011
        lean_rad = math.sin(t * 1.35) * 0.018
        offset_x = 0.0
        offset_y = 0.0

        # 2. Emotional posture, anticipation & follow-through
        if emo == "anger":
            lean_rad += 0.065 * facing + math.sin(t * 14.0) * 0.012
            scale_x *= 1.02 + math.sin(t * 8.0) * 0.012
            scale_y *= 0.985
        elif emo in ("happiness", "excitement"):
            bounce = abs(math.sin(t * 5.2))
            offset_y -= bounce * 6.5 * scale
            scale_y *= 1.0 + bounce * 0.025
            scale_x *= 1.0 - bounce * 0.018
            lean_rad += math.sin(t * 2.6) * 0.032
        elif emo == "comedy":
            elastic = math.sin(t * 6.0)
            scale_y *= 1.0 + elastic * 0.045
            scale_x *= 1.0 - elastic * 0.038
            lean_rad += math.cos(t * 3.0) * 0.055
            offset_y -= max(0.0, elastic) * 7.0 * scale
        elif emo == "surprise":
            recoil = math.sin(min(math.pi, (t % 2.4) * 3.2))
            lean_rad -= 0.055 * facing * (0.4 + 0.6 * recoil)
            scale_y *= 1.038
            scale_x *= 0.968
            offset_y -= recoil * 5.0 * scale
        elif emo == "sadness":
            lean_rad += 0.045 * facing
            scale_y *= 0.962
            scale_x *= 1.022
            offset_y += 3.5 * scale
        elif emo == "affection":
            lean_rad += 0.042 * facing + math.sin(t * 1.8) * 0.025
            scale_y *= 1.008
        elif emo in ("suspense", "fear"):
            shiver = math.sin(t * 18.0) * 1.4 * scale
            offset_x += shiver
            scale_y *= 0.972
            scale_x *= 1.018
            lean_rad -= 0.03 * facing
        elif emo == "realization":
            perk = 0.5 + 0.5 * math.sin(t * 3.5)
            scale_y *= 1.025 + perk * 0.015
            scale_x *= 0.982
            lean_rad -= 0.025 * facing

        # 3. Action-driven locomotion & acting gestures
        if "walk" in act or "run" in act:
            is_run = "run" in act
            freq = 7.2 if is_run else 4.2
            step_bounce = abs(math.sin(t * freq))
            offset_y -= step_bounce * (22.0 if is_run else 11.0) * scale
            stride_sq = math.cos(t * freq * 2.0)
            scale_y *= 1.0 + stride_sq * (0.032 if is_run else 0.018)
            scale_x *= 1.0 - stride_sq * (0.025 if is_run else 0.014)
            lean_rad += (0.095 if is_run else 0.045) * facing + math.sin(t * freq) * 0.028
            travel_span = (220.0 if is_run else 130.0) * scale
            if progress > 0.0:
                offset_x += facing * (progress - 0.5) * travel_span
            else:
                offset_x += facing * math.sin(t * 0.7) * (travel_span * 0.4)
        elif "point" in act:
            pulse = math.sin(t * 4.5)
            lean_rad += (0.075 + pulse * 0.02) * facing
            scale_x *= 1.015
            offset_x += facing * (6.0 + pulse * 3.5) * scale
        elif "stir" in act or "cook" in act or "tea" in act:
            lean_rad += 0.055 * facing + math.sin(t * 5.0) * 0.028
            offset_x += math.cos(t * 5.0) * 5.5 * scale
            offset_y += math.sin(t * 5.0) * 2.5 * scale
        elif "pour" in act:
            lean_rad += (0.088 + math.sin(t * 2.4) * 0.018) * facing
            offset_y += 2.5 * scale
        elif "hold" in act:
            lean_rad += math.sin(t * 1.9) * 0.022
            scale_y *= 0.992
            scale_x *= 1.010
        elif "laugh" in act:
            laugh_b = abs(math.sin(t * 8.2))
            offset_y -= laugh_b * 9.0 * scale
            scale_y *= 1.0 + laugh_b * 0.038
            scale_x *= 1.0 - laugh_b * 0.028
            lean_rad -= (0.04 + laugh_b * 0.045) * facing

        # 4. Active speaking emphasis (gentle head/torso cadence synchronized to jaw)
        if is_speaking:
            cadence = max(0.0, jaw_open)
            offset_y -= abs(math.sin(t * 7.4)) * 3.2 * scale * (0.35 + 0.65 * cadence)
            scale_y *= 1.0 + 0.018 * cadence
            scale_x *= 1.0 - 0.010 * cadence
            lean_rad += math.sin(t * 3.8) * 0.022 * facing

        return offset_x, offset_y, lean_rad, scale_x, scale_y

    def _draw_blink_overlay(
        self,
        ctx: cairo.Context,
        meta: _SpriteMetadata,
        draw_w: float,
        draw_h: float,
        blink_amount: float,
    ) -> None:
        if blink_amount <= 0.58:
            return

        eye_y = -draw_h * (1.0 - meta.eye_y_norm)
        head_cx = (meta.head_cx_norm - 0.5) * draw_w
        head_w = meta.head_w_norm * draw_w
        eye_r = max(4.5, head_w * 0.13)
        skin_lid = shade(meta.skin_rgb, 0.94)

        for ex in (head_cx - head_w * 0.14, head_cx + head_w * 0.19):
            ctx.save()
            ctx.translate(ex, eye_y)
            # Soft skin eyelid cover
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

            # Closed lash arc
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
        meta: _SpriteMetadata,
        draw_w: float,
        draw_h: float,
        viseme: str,
        jaw_open: float,
        smile_amount: float,
    ) -> None:
        """
        Draws a skin-matched animated 12-viseme mouth overlay anchored to the
        sprite's face region ONLY when actively speaking. Strictly closed/untouched
        when `viseme == "REST"` or `jaw_open < 0.06`.
        """
        if viseme == "REST" or jaw_open < 0.06:
            return

        head_cx = (meta.head_cx_norm - 0.5) * draw_w
        head_w = meta.head_w_norm * draw_w
        mx = head_cx + head_w * 0.04
        my = -draw_h * (1.0 - meta.mouth_y_norm)
        ms = max(0.55, head_w / 76.0)

        ctx.save()
        ctx.translate(mx, my)

        # 1. Feathered skin-matched patch over the static painted resting mouth
        patch_rx = 16.5 * ms
        patch_ry = 12.5 * ms
        ctx.save()
        ctx.scale(patch_rx, patch_ry)
        pat = cairo.RadialGradient(0, 0, 0.35, 0, 0, 1.0)
        pat.add_color_stop_rgba(0.0, *meta.skin_rgb, 0.96)
        pat.add_color_stop_rgba(0.68, *meta.skin_rgb, 0.88)
        pat.add_color_stop_rgba(1.0, *meta.skin_rgb, 0.0)
        ctx.set_source(pat)
        ctx.arc(0, 0, 1.0, 0, math.tau)
        ctx.fill()
        ctx.restore()

        # 2. 12-viseme mouth articulation
        if viseme == "MBP":
            # Pressed closed bilabial lips
            ctx.move_to(-10.5 * ms, 0.0)
            _q(ctx, 0.0, smile_amount * 3.5 * ms, 10.5 * ms, 0.0)
            ctx.set_source_rgb(*self.INK)
            ctx.set_line_width(2.6 * ms)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.stroke()
        elif viseme == "FV":
            # Upper teeth resting on lower lip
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
            # AA, EE, TDNL, KG, SH, CH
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

            # Upper teeth row
            ctx.rectangle(-w * 0.62, -h * 0.24, w * 1.24, h * 0.28)
            ctx.set_source_rgb(0.98, 0.97, 0.94)
            ctx.fill()

            # Tongue highlight
            ctx.arc(0.0, h * 0.54, w * 0.36, math.pi, math.tau)
            ctx.set_source_rgb(0.86, 0.40, 0.42)
            ctx.fill()

        ctx.restore()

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
        Renders the character using the cached illustrated RGBA sprite with expressive
        2.5D puppet acting, synchronized 12-viseme lip-sync, and eye blinks.
        Falls back to `TraditionalCharacterStudio` only if Cloudflare Workers AI is
        unavailable.

        Returns `used_illustrated_character` (`True` if illustrated sprite was used).
        """
        surf, used_illustrated = self.prepare_character(char, job_id=job_id)
        if not used_illustrated or surf is None:
            self.fallback_studio.draw_character(
                ctx, char, pose, anchor_x, anchor_y, base_scale=base_scale
            )
            return False

        key = self._character_cache_key(char)
        meta = self._meta_cache[key]

        s = base_scale * char.height_scale
        t = pose.time_sec if time_sec is None else time_sec
        speaking = (
            (pose.viseme != "REST" and pose.jaw_open >= 0.06)
            if is_speaking is None
            else is_speaking
        )
        viseme = pose.viseme if speaking else "REST"
        jaw_open = pose.jaw_open if speaking else 0.0
        facing = 1 if pose.facing >= 0 else -1

        # Target height aligns feet cleanly at `anchor_y + 180 * s` (matching TraditionalCharacterStudio)
        target_h = 385.0 * s
        aspect = float(meta.width) / float(max(1, meta.height))
        target_w = target_h * aspect * char.body_width_scale

        feet_x = anchor_x
        feet_y = anchor_y + 180.0 * s

        dx, dy, lean_rad, pup_sx, pup_sy = self._compute_puppet_transform(
            t=t,
            action=action,
            emotion=emotion,
            is_speaking=speaking,
            jaw_open=jaw_open,
            facing=facing,
            scale=s,
            progress=progress,
        )

        ctx.save()
        # Pivot strictly at the character's feet on the ground plane
        ctx.translate(feet_x + dx, feet_y + dy)
        ctx.rotate(lean_rad)
        ctx.scale(facing * pup_sx, pup_sy)

        # Blit cached premultiplied ARGB32 sprite (<1ms)
        ctx.save()
        ctx.translate(-target_w * 0.5, -target_h)
        ctx.scale(target_w / float(meta.width), target_h / float(meta.height))
        ctx.set_source_surface(surf, 0.0, 0.0)
        ctx.get_source().set_filter(cairo.FILTER_BILINEAR)
        ctx.paint()
        ctx.restore()

        # Subtle animated eye-blink & synchronized 12-viseme mouth overlay
        self._draw_blink_overlay(ctx, meta, target_w, target_h, pose.blink_amount)
        if speaking:
            self._draw_viseme_mouth_overlay(
                ctx, meta, target_w, target_h, viseme, jaw_open, pose.smile_amount
            )

        ctx.restore()
        return True
