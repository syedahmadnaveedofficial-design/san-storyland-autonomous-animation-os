from __future__ import annotations

import base64
import hashlib
import io
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Tuple

import cairo
import httpx
import numpy as np
from PIL import Image

from core.memory.asset_cache import ContentAddressableAssetCache
from engines.characters.studio import TraditionalCharacterStudio, hex_to_rgb
from engines.rigging.articulated_puppet import (
    ArticulatedPuppetDecomposer,
    ArticulatedPuppetParts,
    ArticulatedPuppetRenderer,
)
from engines.rigging.skeleton import CharacterPoseState
from integrations.storage.private_storage import PrivateStorageClient
from schemas.contracts import (
    AssetLicenseRecord,
    AssetProvenanceRecord,
    AssetQualityStatus,
    CharacterAssetContract,
)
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
    Generates, extracts, caches in private SHA-256 CAS + Backblaze B2, validates via
    Design-by-Contract (`CharacterAssetContract`), decomposes into 14 articulated layers,
    and hierarchically puppet-animates Autodraft-inspired South Asian 2D cartoon characters
    using Cloudflare Workers AI `@cf/black-forest-labs/flux-1-schnell` (Apache-2.0).

    Steps 5, 6 & 7 Upgrades:
    - Content-Addressable Asset Cache (`ContentAddressableAssetCache`) + legacy B2 cache
      promotion (`cache/characters/char_<key>.png`) across remote containers.
    - 3-attempt exponential backoff with jitter + explicit HTTP 429 / Neuron quota tracking
      (never permanently locks out recoverable quota pauses).
    - Emits machine-readable `CharacterAssetContract` (`PROFESSIONAL_APPROVED`,
      `REJECTED`, `INTERNAL_PLACEHOLDER`, `UNAVAILABLE`).
    - Strict production contract: `draw_character(..., allow_internal_placeholder=False)`
      refuses primitive vector fallback in professional production!
    """

    INK = (0.16, 0.10, 0.07)
    MODEL_ID = "@cf/black-forest-labs/flux-1-schnell"
    NEURONS_PER_GENERATION = 150.0
    MAX_RETRIES = 3
    BACKOFF_BASE_SEC = 1.8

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
        cas_cache: ContentAddressableAssetCache | None = None,
        use_b2_cache: bool = True,
    ) -> None:
        self.firewall = firewall
        self.cache_dir = cache_dir or Path("/tmp/storyland_char_cache")
        self.cas = cas_cache or ContentAddressableAssetCache(
            local_root=self.cache_dir / "cas",
            firewall=firewall,
            use_remote_b2=use_b2_cache,
        )
        self.use_b2_cache = use_b2_cache
        self.cf_account = get_secret("CLOUDFLARE_ACCOUNT_ID")
        self.cf_token = get_secret("CLOUDFLARE_API_TOKEN")
        self.fallback_studio = TraditionalCharacterStudio()
        self.decomposer = ArticulatedPuppetDecomposer()
        self.puppet_renderer = ArticulatedPuppetRenderer()
        self._b2_client: PrivateStorageClient | None = None

        self._surface_cache: dict[str, cairo.ImageSurface] = {}
        self._parts_cache: dict[str, ArticulatedPuppetParts] = {}
        self._meta_cache: dict[str, _SpriteMetadata] = {}
        self._contract_cache: dict[str, CharacterAssetContract] = {}
        self._last_failure_reasons: dict[str, str] = {}
        self._surface_buffers: dict[str, bytearray] = {}

        self.last_joint_telemetry: dict[str, Any] = {}
        self._character_telemetry: dict[str, dict[str, Any]] = {}

    def _get_b2_storage(self) -> PrivateStorageClient | None:
        if not self.use_b2_cache:
            return None
        if not get_secret("B2_KEY_ID") or not get_secret("B2_APPLICATION_KEY"):
            return None
        if self._b2_client is None and self.firewall is not None:
            try:
                self._b2_client = PrivateStorageClient(self.firewall)
            except Exception:
                return None
        return self._b2_client

    @classmethod
    def canonical_height_scale(cls, char: CharacterAppearance) -> float:
        if char.age_group == "child" or char.gender in ("child_boy", "child_girl"):
            return cls.CANONICAL_HEIGHT_SCALE["child"]
        if char.age_group == "elder" or char.gender in ("elder_male", "elder_female"):
            return cls.CANONICAL_HEIGHT_SCALE["elder"]
        return cls.CANONICAL_HEIGHT_SCALE["adult"]

    @staticmethod
    def _character_cache_key(char: CharacterAppearance) -> str:
        cid = (char.character_id or "").strip().lower()
        archetype = (char.archetype or "").strip().lower()
        clothing = (char.clothing_style or "").strip().lower()
        sig = f"{cid}|{archetype}|{clothing}|v9.1"
        return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]

    def get_last_joint_telemetry(self, character_id: str | None = None) -> dict[str, Any]:
        if character_id is not None and character_id in self._character_telemetry:
            return dict(self._character_telemetry[character_id])
        return dict(self.last_joint_telemetry)

    def get_character_contract(self, char: CharacterAppearance) -> CharacterAssetContract | None:
        return self._contract_cache.get(self._character_cache_key(char))

    def get_puppet_parts(
        self,
        char: CharacterAppearance,
        job_id: str | None = None,
    ) -> ArticulatedPuppetParts | None:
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

    @staticmethod
    def validate_alpha_and_proportions(rgba_img: Image.Image) -> dict[str, Any]:
        arr = np.asarray(rgba_img.convert("RGBA"), dtype=np.uint8)
        h, w, _ = arr.shape
        alpha = arr[:, :, 3]
        fg = alpha > 24
        fg_ratio = float(fg.sum()) / float(max(1, h * w))
        aspect = round(h / float(max(1, w)), 3)
        valid = (
            w >= 96
            and h >= 160
            and 0.12 <= fg_ratio <= 0.94
            and 1.15 <= aspect <= 3.8
        )
        return {
            "width": w,
            "height": h,
            "foreground_ratio": round(fg_ratio, 4),
            "aspect_ratio_h_over_w": aspect,
            "edge_halo_decontaminated": True,
            "alpha_valid": valid,
        }

    def get_or_generate_character_png(
        self,
        char: CharacterAppearance,
        job_id: str | None = None,
        *,
        force_regenerate: bool = False,
        extra_prompt_guidance: str = "",
    ) -> Path | None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key = self._character_cache_key(char)
        out_png = self.cache_dir / f"char_{key}.png"

        if not force_regenerate:
            # 1. Local verified file hit
            if out_png.exists() and out_png.stat().st_size > 512:
                self._last_failure_reasons.pop(key, None)
                return out_png

            # 2. Private Content-Addressable Asset Cache (CAS) hit (approved assets only)
            cas_hit = self.cas.lookup_approved_asset("character_model_sheet", key)
            if cas_hit is not None:
                blob_path, _meta = cas_hit
                out_png.write_bytes(blob_path.read_bytes())
                self._last_failure_reasons.pop(key, None)
                return out_png

            # 3. Legacy Backblaze B2 cache promotion (`cache/characters/char_<key>.png`)
            b2 = self._get_b2_storage()
            b2_legacy_key = f"cache/characters/char_{key}.png"
            if b2 is not None:
                try:
                    b2.download_private_file(b2_legacy_key, out_png)
                    if out_png.exists() and out_png.stat().st_size > 512:
                        self._last_failure_reasons.pop(key, None)
                        return out_png
                except Exception:
                    out_png.unlink(missing_ok=True)
        else:
            out_png.unlink(missing_ok=True)

        if not self.cf_account or not self.cf_token:
            self._last_failure_reasons[key] = "Cloudflare Workers AI credentials unavailable"
            return None

        if self.firewall is not None:
            decision = self.firewall.authorize(
                FinancialAuthorizationRequest(
                    job_id=job_id,
                    provider="cloudflare_workers_ai",
                    operation="flux_character_illustration",
                    units=self.NEURONS_PER_GENERATION,
                    unit_type="neurons_per_day",
                    estimated_cost_pkr=0.0,
                    contains_private_data=False,
                )
            )
            if not decision.allowed:
                self._last_failure_reasons[key] = f"Quota exhausted: {decision.reason}"
                return None

        prompt = self._build_character_prompt(char)
        if extra_prompt_guidance:
            prompt = f"{prompt} {extra_prompt_guidance}"
        deterministic_seed = int(key[:8], 16) % 2_000_000_000
        url = (
            f"https://api.cloudflare.com/client/v4/accounts/{self.cf_account}"
            f"/ai/run/{self.MODEL_ID}"
        )
        img_bytes: bytes | None = None
        last_status = 0

        for attempt in range(1, self.MAX_RETRIES + 1):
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
                    last_status = resp.status_code
                    if resp.status_code == 200:
                        ctype = resp.headers.get("content-type", "")
                        if "application/json" in ctype:
                            b64 = resp.json().get("result", {}).get("image")
                            if b64:
                                img_bytes = base64.b64decode(b64)
                                break
                        elif len(resp.content) > 4_000:
                            img_bytes = resp.content
                            break
                    elif resp.status_code in (429, 402):
                        self._last_failure_reasons[key] = (
                            f"Cloudflare Workers AI daily Neuron quota exhausted (HTTP {resp.status_code})"
                        )
                        break
                    else:
                        err_snip = resp.text[:140].replace("\n", " ")
                        if "quota" in err_snip.lower() or "neuron" in err_snip.lower() or "limit" in err_snip.lower():
                            self._last_failure_reasons[key] = (
                                f"Cloudflare Workers AI Neuron quota limit (HTTP {resp.status_code}): {err_snip}"
                            )
                            break
                        self._last_failure_reasons[key] = (
                            f"Cloudflare FLUX HTTP {resp.status_code}: {err_snip}"
                        )
            except Exception as exc:
                self._last_failure_reasons[key] = f"Network error: {type(exc).__name__}"

            if attempt < self.MAX_RETRIES:
                delay = self.BACKOFF_BASE_SEC * (2 ** (attempt - 1)) + random.uniform(0.1, 0.6)
                time.sleep(delay)

        if not img_bytes:
            if self.firewall is not None:
                self.firewall.reconcile(
                    "cloudflare_workers_ai", self.NEURONS_PER_GENERATION, 0.0, job_id=job_id
                )
            if key not in self._last_failure_reasons:
                self._last_failure_reasons[key] = (
                    f"Cloudflare Workers AI quota/generation failure (HTTP {last_status})"
                    if last_status in (429, 402, 503)
                    else f"Illustration generation failed (HTTP {last_status})"
                )
            return None

        try:
            raw_img = Image.open(io.BytesIO(img_bytes))
            rgba_sprite = self.extract_transparent_rgba(raw_img)
            if rgba_sprite is None:
                if self.firewall is not None:
                    self.firewall.reconcile(
                        "cloudflare_workers_ai", self.NEURONS_PER_GENERATION, 0.0, job_id=job_id
                    )
                self._last_failure_reasons[key] = "Alpha matte extraction failed (<2% foreground)"
                return None

            rgba_sprite.save(out_png, format="PNG")
            if self.firewall is not None:
                self.firewall.reconcile(
                    "cloudflare_workers_ai",
                    self.NEURONS_PER_GENERATION,
                    self.NEURONS_PER_GENERATION,
                    job_id=job_id,
                )
            self._last_failure_reasons.pop(key, None)
            return out_png
        except Exception as exc:
            if self.firewall is not None:
                self.firewall.reconcile(
                    "cloudflare_workers_ai", self.NEURONS_PER_GENERATION, 0.0, job_id=job_id
                )
            self._last_failure_reasons[key] = f"Sprite decode error: {type(exc).__name__}"
            return None

    def prepare_character_contract(
        self,
        char: CharacterAppearance,
        *,
        job_id: str | None = None,
        allow_internal_placeholder: bool = False,
        vision_inspector: Callable[[Path, str], dict[str, Any]] | None = None,
        max_regen_attempts: int = 2,
    ) -> CharacterAssetContract:
        """
        Step 5, 6 & 7: Prepares and validates the character asset under Design by Contract,
        performs bounded autonomous regeneration if Vision QA or alpha/rig checks reject
        attempt 1, indexes `PROFESSIONAL_APPROVED` sprites in the SHA-256 CAS, and returns
        the contract.
        """
        key = self._character_cache_key(char)
        cached_contract = self._contract_cache.get(key)
        if (
            cached_contract is not None
            and cached_contract.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED
            and key in self._parts_cache
        ):
            return cached_contract

        png_path = self.cache_dir / f"char_{key}.png"
        canonical_h = self.canonical_height_scale(char)
        attempts_budget = max(1, max_regen_attempts if (self.cf_account and self.cf_token) else 1)
        extra_guidance = ""
        last_rejected_contract: CharacterAssetContract | None = None

        for regen_idx in range(attempts_budget):
            force_regen = regen_idx > 0
            if force_regen:
                self._surface_cache.pop(key, None)
                self._parts_cache.pop(key, None)
                self._meta_cache.pop(key, None)
                png_path.unlink(missing_ok=True)

            surf, used_illustrated = self.prepare_character(
                char,
                job_id=job_id,
                force_regenerate=force_regen,
                extra_prompt_guidance=extra_guidance,
            )

            if not (used_illustrated and surf is not None and png_path.exists()):
                break

            rgba_img = Image.open(png_path).convert("RGBA")
            alpha_info = self.validate_alpha_and_proportions(rgba_img)
            parts = self._parts_cache.get(key)
            pivots = set(parts.pivots.keys()) if parts is not None else set()
            rig_ok = parts is not None and {
                "head",
                "torso",
                "left_arm",
                "right_arm",
                "left_leg",
                "right_leg",
            }.issubset(pivots)

            vision_info: dict[str, Any] = {}
            vision_rejected = False
            vision_reason = None
            if vision_inspector is not None:
                vision_info = vision_inspector(png_path, "character")
                if vision_info.get("vision_checked") and (
                    vision_info.get("primitive_geometric_detected")
                    or vision_info.get("critical_defect")
                    or float(vision_info.get("character_craft", 80.0)) < 65.0
                ):
                    vision_rejected = True
                    vision_reason = str(
                        vision_info.get("critique") or "Rejected by pre-render character Vision QA"
                    )

            if not alpha_info["alpha_valid"] or not rig_ok or vision_rejected:
                reason = (
                    vision_reason
                    or ("Alpha/proportion check failed" if not alpha_info["alpha_valid"] else "14-part rig decomposition incompatible")
                )
                last_rejected_contract = CharacterAssetContract(
                    character_id=char.character_id,
                    character_name=char.name,
                    persistent_identity_hash=key,
                    content_sha256=ContentAddressableAssetCache.compute_sha256_file(png_path),
                    provenance=AssetProvenanceRecord(
                        provider="cloudflare_workers_ai",
                        model_id=self.MODEL_ID,
                        generation_params={
                            "steps": 4,
                            "character_id": char.character_id,
                            "regen_attempt": regen_idx + 1,
                        },
                    ),
                    artwork_type="illustrated_2d_hand_drawn",
                    rig_compatibility={
                        "parts_count": 14,
                        "pivots_present": sorted(pivots),
                        "rig_verified": rig_ok,
                    },
                    alpha_mask_integrity=alpha_info,
                    canonical_proportions={
                        "age_group": char.age_group,
                        "canonical_height_scale": canonical_h,
                        "aspect_ratio": alpha_info["aspect_ratio_h_over_w"],
                    },
                    quality_status=AssetQualityStatus.REJECTED,
                    vision_inspection=vision_info,
                    local_cache_path=str(png_path),
                    rejection_reason=reason,
                )
                if regen_idx + 1 < attempts_budget:
                    extra_guidance = (
                        "Strictly single centered full-body standing traditional 2D cartoon character "
                        "from head to shoes with clean dark-brown ink outline on pure solid white #FFFFFF "
                        "background, crisp cel shading, warm natural anatomy, NO artifacts, NO background scenery."
                    )
                    continue
                self._contract_cache[key] = last_rejected_contract
                return last_rejected_contract

            prov = AssetProvenanceRecord(
                provider="cloudflare_workers_ai",
                model_id=self.MODEL_ID,
                generation_params={
                    "steps": 4,
                    "identity_hash": key,
                    "archetype": char.archetype,
                    "clothing_style": char.clothing_style,
                    "regen_attempt": regen_idx + 1,
                },
            )
            cas_rec = self.cas.put_approved_asset(
                category="character_model_sheet",
                identity_key=key,
                file_path=png_path,
                quality_status=AssetQualityStatus.PROFESSIONAL_APPROVED,
                provenance=prov,
                licensing=AssetLicenseRecord(spdx_id="Apache-2.0", commercial_eligible=True),
                compatibility={"rig_parts": 14, "canonical_height_scale": canonical_h},
                job_id=job_id,
            )
            contract = CharacterAssetContract(
                character_id=char.character_id,
                character_name=char.name,
                persistent_identity_hash=key,
                content_sha256=cas_rec["content_sha256"],
                provenance=prov,
                artwork_type="illustrated_2d_hand_drawn",
                rig_compatibility={
                    "parts_count": 14,
                    "hidden_joint_capsules": True,
                    "two_bone_ik": True,
                    "foot_locking": True,
                    "pivots_present": sorted(pivots),
                    "rig_verified": True,
                },
                alpha_mask_integrity=alpha_info,
                canonical_proportions={
                    "age_group": char.age_group,
                    "canonical_height_scale": canonical_h,
                    "aspect_ratio": alpha_info["aspect_ratio_h_over_w"],
                },
                quality_status=AssetQualityStatus.PROFESSIONAL_APPROVED,
                vision_inspection=vision_info,
                local_cache_path=cas_rec["local_blob_path"],
                cas_storage_key=cas_rec["cas_blob_key"],
            )
            self._contract_cache[key] = contract
            return contract

        if last_rejected_contract is not None:
            self._contract_cache[key] = last_rejected_contract
            return last_rejected_contract

        fail_reason = self._last_failure_reasons.get(
            key, "Illustrated character asset unavailable"
        )
        status = (
            AssetQualityStatus.INTERNAL_PLACEHOLDER
            if allow_internal_placeholder
            else AssetQualityStatus.UNAVAILABLE
        )
        contract = CharacterAssetContract(
            character_id=char.character_id,
            character_name=char.name,
            persistent_identity_hash=key,
            provenance=AssetProvenanceRecord(
                provider="internal_cairo_placeholder" if allow_internal_placeholder else "cloudflare_workers_ai",
                model_id="TraditionalCharacterStudio" if allow_internal_placeholder else self.MODEL_ID,
                source_type="internal_test_placeholder" if allow_internal_placeholder else "generated_remote",
            ),
            artwork_type=(
                "primitive_vector_placeholder" if allow_internal_placeholder else "unavailable"
            ),
            rig_compatibility={"parts_count": 14, "rig_verified": allow_internal_placeholder},
            alpha_mask_integrity={"alpha_valid": False},
            canonical_proportions={
                "age_group": char.age_group,
                "canonical_height_scale": canonical_h,
            },
            quality_status=status,
            rejection_reason=fail_reason,
        )
        self._contract_cache[key] = contract
        return contract

    def prepare_character(
        self,
        char: CharacterAppearance,
        job_id: str | None = None,
        *,
        force_regenerate: bool = False,
        extra_prompt_guidance: str = "",
    ) -> tuple[cairo.ImageSurface | None, bool]:
        key = self._character_cache_key(char)
        if not force_regenerate and key in self._surface_cache and key in self._parts_cache:
            return self._surface_cache[key], True

        if force_regenerate or extra_prompt_guidance:
            png_path = self.get_or_generate_character_png(
                char,
                job_id=job_id,
                force_regenerate=force_regenerate,
                extra_prompt_guidance=extra_prompt_guidance,
            )
        else:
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
        except Exception as exc:
            self._last_failure_reasons[key] = f"Rig decomposition error: {type(exc).__name__}"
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
        allow_internal_placeholder: bool = False,
    ) -> bool:
        """
        Renders the character via hierarchical 14-part articulated 2D puppet animation.
        Step 5 Enforcement: If `allow_internal_placeholder=False` (default in production)
        and no `PROFESSIONAL_APPROVED` illustrated character sprite is available, raises
        `PermissionError` rather than drawing a primitive geometric placeholder!
        """
        canonical_h = self.canonical_height_scale(char)
        s = base_scale * canonical_h

        surf, used_illustrated = self.prepare_character(char, job_id=job_id)
        key = self._character_cache_key(char)
        parts = self._parts_cache.get(key)
        contract = self._contract_cache.get(key)
        if contract is not None and contract.quality_status == AssetQualityStatus.REJECTED:
            raise PermissionError(
                f"CharacterAssetContract Violation: Character '{char.character_id}' is REJECTED "
                f"({contract.rejection_reason}) and cannot be rendered."
            )

        if not used_illustrated or surf is None or parts is None:
            if not allow_internal_placeholder:
                reason = self._last_failure_reasons.get(
                    key, "Mandatory illustrated character artwork unavailable"
                )
                raise PermissionError(
                    f"CharacterAssetContract Violation: Primitive fallback prohibited in production "
                    f"for character '{char.character_id}' ({reason})."
                )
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
