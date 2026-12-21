from __future__ import annotations

import base64
import hashlib
import io
import random
import time
from pathlib import Path
from typing import Any, Callable

import cairo
import httpx
import numpy as np
from PIL import Image

from core.memory.asset_cache import ContentAddressableAssetCache
from integrations.storage.private_storage import PrivateStorageClient
from schemas.contracts import (
    AssetLicenseRecord,
    AssetProvenanceRecord,
    AssetQualityStatus,
    EnvironmentAssetContract,
)
from schemas.production import FinancialAuthorizationRequest, SceneSpec
from security.financial_firewall.firewall import ZeroCostFinancialFirewall
from security.secret_management.redactor import get_secret


class IllustratedBackgroundGenerator:
    """
    Generates, validates under Design by Contract (`EnvironmentAssetContract`), and caches
    studio-grade traditional 2D South Asian hand-illustrated cartoon backgrounds (1920x1080)
    using Cloudflare Workers AI FLUX.1-schnell (Apache-2.0, zero card, hard-capped free tier).

    Steps 5, 6 & 7 Upgrades:
    - Private SHA-256 Content-Addressable Asset Cache (`ContentAddressableAssetCache`) +
      legacy Backblaze B2 cache (`cache/backgrounds/bg_<key>.png`) reuse.
    - Explicit quota-exhaustion detection (HTTP 429 / firewall Neuron block) returning
      `AssetQualityStatus.UNAVAILABLE` for durable resumption rather than silent primitive fallback.
    - Emits `EnvironmentAssetContract` with ground-plane, layer, lighting, and perspective metadata.
    """

    MODEL_ID = "@cf/black-forest-labs/flux-1-schnell"
    NEURONS_PER_GENERATION = 150.0

    STYLE_LOCK = (
        "Traditional 2D hand-drawn South Asian cartoon background illustration in the style of "
        "classic Indian and Pakistani animated moral storybooks (Autodraft style), clean warm dark-brown "
        "ink outlines, rich cel-shaded watercolor gouache painterly textures, warm inviting color palette, "
        "detailed architecture and props, clear walkable foreground ground plane, atmospheric depth, "
        "NO characters, NO people, NO text, NOT photorealistic, NOT 3D CGI, NOT futuristic, wide 16:9 composition"
    )

    PRESET_PROMPTS = {
        "winter_village_chai_stall": (
            "Cozy Pakistani/Indian village roadside wooden chai stall on a misty winter dawn, "
            "red-and-cream striped cloth awning, clay chulha stove, shelves with glass jars and clay kulhad cups, "
            "mud-plaster village houses with carved wooden doors in background, neem tree, soft golden sunrise through winter fog"
        ),
        "south_asian_village_bazaar": (
            "Bustling traditional South Asian village bazaar lane in morning light, mud and brick shops "
            "with colorful cloth awnings, spice baskets, hanging brass lanterns, terracotta pots, wooden benches, "
            "banyan tree, distant village rooftops"
        ),
        "village_courtyard_warm": (
            "Warm traditional South Asian mud-plaster house courtyard (aangan) in afternoon sunlight, "
            "woven charpai cot, marigold garlands, clay water matka pots, brick archway, leafy neem tree casting soft shadows"
        ),
        "village_kitchen_interior": (
            "Warm rustic South Asian village kitchen interior, clay chulha hearth, brass patila and copper pots "
            "on wooden shelves, spice boxes, hanging garlic and chilies, warm morning sunlight streaming through small arched window"
        ),
        "village_farm_fields": (
            "Lush green mustard and wheat agricultural fields in rural Punjab/North India at golden hour, "
            "dirt footpath, brick well and tube-well hut, distant hills, warm glowing sky"
        ),
        "village_night_lane": (
            "Quiet traditional South Asian village lane at night, warm glowing oil lanterns outside mud-brick homes, "
            "crescent moon in deep indigo starry sky, soft atmospheric mist"
        ),
        "carpenter_workshop": (
            "Traditional South Asian village woodworker and carpenter workshop courtyard, carved wooden doors and charpai frames, "
            "wooden workbench with hand tools and wood shavings, warm terracotta roof tiles, sunlit dust motes"
        ),
        "village_school_courtyard": (
            "Charming traditional South Asian rural primary school veranda and courtyard, whitewashed brick arches, "
            "blackboard on easel, neem tree shade, colorful painted wall borders, morning sunlight"
        ),
        "sweet_shop_halwai": (
            "Traditional South Asian village halwai sweet shop storefront, brass trays of golden jalebi and laddoo, "
            "large iron karahi on brick stove, decorative marigold toran, warm festive lighting"
        ),
        "riverbank_ghat": (
            "Serene South Asian village riverbank stone ghat steps at sunrise, wooden rowboat tied to post, "
            "banyan tree overhanging calm golden water, distant green hills and birds"
        ),
        "mango_orchard_forest": (
            "Lush traditional South Asian mango orchard and woodland path, dappled golden sunlight filtering through "
            "dense green canopy, hanging ripe mangoes, stone boundary wall, wildflowers"
        ),
        "mountain_terrace_village": (
            "Scenic northern Pakistani/Indian hillside village with stone-and-timber houses, terraced green fields, "
            "wooden bridge over clear stream, snow-dusted distant peaks under crisp blue sky"
        ),
        "landlord_haveli_courtyard": (
            "Grand traditional South Asian brick-and-sandstone haveli courtyard, carved wooden pillars, brass urns, "
            "archways, fountain basin, dramatic warm afternoon shadows"
        ),
        "rainy_monsoon_street": (
            "Atmospheric South Asian village street during gentle monsoon rain, wet glistening brick lane reflecting "
            "warm shop lantern light, green banana leaves, tin and terracotta eaves"
        ),
    }

    MAX_RETRIES = 3
    BACKOFF_BASE_SEC = 2.0

    def __init__(
        self,
        firewall: ZeroCostFinancialFirewall | None = None,
        cache_dir: Path | None = None,
        cas_cache: ContentAddressableAssetCache | None = None,
        use_b2_cache: bool = True,
    ) -> None:
        self.firewall = firewall
        self.cache_dir = cache_dir or Path("/tmp/storyland_bg_cache")
        self.cas = cas_cache or ContentAddressableAssetCache(
            local_root=self.cache_dir / "cas",
            firewall=firewall,
            use_remote_b2=use_b2_cache,
        )
        self.cf_account = get_secret("CLOUDFLARE_ACCOUNT_ID")
        self.cf_token = get_secret("CLOUDFLARE_API_TOKEN")
        self.use_b2_cache = use_b2_cache
        self._b2_client: PrivateStorageClient | None = None
        self._contract_cache: dict[str, EnvironmentAssetContract] = {}
        self._last_failure_reasons: dict[str, str] = {}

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

    @staticmethod
    def compute_environment_key(
        preset: str,
        location: str,
        time_of_day: str,
        weather: str,
        width: int = 1920,
        height: int = 1080,
    ) -> str:
        canonical_loc = (
            preset.strip().lower()
            if preset in IllustratedBackgroundGenerator.PRESET_PROMPTS
            else f"{preset}|{location}".strip().lower()
        )
        return hashlib.sha256(
            f"v9.1.5|{canonical_loc}|{time_of_day}|{weather}|{width}x{height}".encode("utf-8")
        ).hexdigest()[:16]

    @staticmethod
    def analyze_environment_image(png_path: Path, time_of_day: str, weather: str) -> dict[str, Any]:
        img = Image.open(png_path).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        h, w, _ = arr.shape
        luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        luma_std = float(np.std(luma))
        mean_luma = float(np.mean(luma))
        warmth = float(np.mean(arr[:, :, 0] - arr[:, :, 2]))
        left_l = float(np.mean(luma[:, : max(1, w // 2)]))
        right_l = float(np.mean(luma[:, max(1, w // 2) :]))
        light_dir_x = round(right_l - left_l, 4)
        valid = w >= 1280 and h >= 720 and luma_std >= 0.04 and 0.03 <= mean_luma <= 0.96
        return {
            "valid": valid,
            "width": w,
            "height": h,
            "luma_std": round(luma_std, 4),
            "ambient_luminance": round(mean_luma, 4),
            "warmth": round(warmth, 4),
            "light_dir_x": light_dir_x,
            "time_of_day": time_of_day,
            "weather": weather,
        }

    def get_or_generate_background_png(
        self,
        location: str,
        preset: str,
        time_of_day: str,
        weather: str,
        width: int = 1920,
        height: int = 1080,
        job_id: str | None = None,
        *,
        force_regenerate: bool = False,
        extra_prompt_guidance: str = "",
    ) -> Path | None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key = self.compute_environment_key(preset, location, time_of_day, weather, width, height)
        out_png = self.cache_dir / f"bg_{key}.png"
        if not force_regenerate:
            if out_png.exists() and out_png.stat().st_size > 4_000:
                self._last_failure_reasons.pop(key, None)
                return out_png

            # 1. Check Content-Addressable Asset Cache (CAS)
            cas_hit = self.cas.lookup_approved_asset("environment_layer", key)
            if cas_hit is not None:
                blob_path, _meta = cas_hit
                out_png.write_bytes(blob_path.read_bytes())
                self._last_failure_reasons.pop(key, None)
                return out_png

            # 2. Check cross-container persistent Backblaze B2 cache
            b2 = self._get_b2_storage()
            b2_key = f"cache/backgrounds/bg_{key}.png"
            if b2 is not None:
                try:
                    b2.download_private_file(b2_key, out_png)
                    if out_png.exists() and out_png.stat().st_size > 4_000:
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
                    operation="flux_background_illustration",
                    units=self.NEURONS_PER_GENERATION,
                    unit_type="neurons_per_day",
                    estimated_cost_pkr=0.0,
                    contains_private_data=False,
                )
            )
            if not decision.allowed:
                self._last_failure_reasons[key] = f"Quota exhausted: {decision.reason}"
                return None

        scene_desc = self.PRESET_PROMPTS.get(
            preset,
            f"Traditional South Asian rural scene of {location}, authentic Pakistani/Indian architecture and props",
        )
        deterministic_seed = int(key[:8], 16) % 2_000_000_000
        prompt = (
            f"{scene_desc}. Time of day: {time_of_day}. Weather: {weather.replace('_', ' ')}. "
            f"{self.STYLE_LOCK}."
        )
        if extra_prompt_guidance:
            prompt = f"{prompt} {extra_prompt_guidance}"
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.cf_account}/ai/run/{self.MODEL_ID}"

        img_bytes: bytes | None = None
        last_status = 0
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                with httpx.Client(timeout=65.0) as client:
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
                        elif len(resp.content) > 10_000:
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
                delay = self.BACKOFF_BASE_SEC * (2 ** (attempt - 1)) + random.uniform(0.15, 0.85)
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
                    else f"Background generation failed (HTTP {last_status})"
                )
            return None

        try:
            img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
            img = img.resize((width, height), Image.Resampling.LANCZOS)
            img.save(out_png, format="PNG")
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
            self._last_failure_reasons[key] = f"Background decode error: {type(exc).__name__}"
            return None

    def prepare_environment_contract(
        self,
        scene: SceneSpec,
        *,
        width: int = 1920,
        height: int = 1080,
        job_id: str | None = None,
        allow_internal_placeholder: bool = False,
        vision_inspector: Callable[[Path, str], dict[str, Any]] | None = None,
        max_regen_attempts: int = 2,
    ) -> EnvironmentAssetContract:
        """
        Steps 5, 6 & 7: Prepares, validates under Design by Contract, performs bounded
        autonomous regeneration on Vision QA rejection, and indexes approved environments
        into the private SHA-256 CAS.
        """
        key = self.compute_environment_key(
            scene.environment_preset, scene.location, scene.time_of_day, scene.weather, width, height
        )
        cached = self._contract_cache.get(key)
        if cached is not None and cached.quality_status == AssetQualityStatus.PROFESSIONAL_APPROVED:
            return cached

        ground_meta = {
            "walkable_y_min_norm": 0.62,
            "walkable_y_max_norm": 0.94,
            "horizon_y_norm": 0.56,
        }
        persp_meta = {"far_scale": 0.68, "mid_scale": 0.98, "near_scale": 1.16}
        attempts_budget = max(1, max_regen_attempts if (self.cf_account and self.cf_token) else 1)
        extra_guidance = ""
        last_rejected_contract: EnvironmentAssetContract | None = None

        for regen_idx in range(attempts_budget):
            force_regen = regen_idx > 0
            if force_regen or extra_guidance:
                png_path = self.get_or_generate_background_png(
                    location=scene.location,
                    preset=scene.environment_preset,
                    time_of_day=scene.time_of_day,
                    weather=scene.weather,
                    width=width,
                    height=height,
                    job_id=job_id,
                    force_regenerate=force_regen,
                    extra_prompt_guidance=extra_guidance,
                )
            else:
                png_path = self.get_or_generate_background_png(
                    location=scene.location,
                    preset=scene.environment_preset,
                    time_of_day=scene.time_of_day,
                    weather=scene.weather,
                    width=width,
                    height=height,
                    job_id=job_id,
                )

            if not (png_path is not None and png_path.exists()):
                break

            analysis = self.analyze_environment_image(png_path, scene.time_of_day, scene.weather)
            vision_info: dict[str, Any] = {}
            vision_rejected = False
            vision_reason = None
            if vision_inspector is not None:
                vision_info = vision_inspector(png_path, "environment")
                if vision_info.get("vision_checked") and (
                    vision_info.get("primitive_geometric_detected")
                    or vision_info.get("critical_defect")
                    or float(vision_info.get("background_craft", 80.0)) < 65.0
                ):
                    vision_rejected = True
                    vision_reason = str(
                        vision_info.get("critique") or "Rejected by pre-render environment Vision QA"
                    )

            if not analysis["valid"] or vision_rejected:
                last_rejected_contract = EnvironmentAssetContract(
                    location_id=scene.location,
                    preset=scene.environment_preset,
                    persistent_location_hash=key,
                    content_sha256=ContentAddressableAssetCache.compute_sha256_file(png_path),
                    provenance=AssetProvenanceRecord(
                        provider="cloudflare_workers_ai",
                        model_id=self.MODEL_ID,
                        generation_params={
                            "preset": scene.environment_preset,
                            "steps": 4,
                            "regen_attempt": regen_idx + 1,
                        },
                    ),
                    artwork_type="illustrated_2d_layered",
                    ground_plane_metadata=ground_meta,
                    layer_metadata={"resolution": f"{width}x{height}", "valid": analysis["valid"]},
                    lighting_metadata=analysis,
                    perspective_metadata=persp_meta,
                    quality_status=AssetQualityStatus.REJECTED,
                    vision_inspection=vision_info,
                    local_cache_path=str(png_path),
                    rejection_reason=vision_reason or "Flat or invalid environment image contrast",
                )
                if regen_idx + 1 < attempts_budget:
                    extra_guidance = (
                        "Richly detailed wide 16:9 traditional 2D hand-painted South Asian storybook "
                        "scenery with crisp dark-brown ink outlines, warm cel-shaded gouache colors, "
                        "clear walkable foreground ground plane, ZERO characters, ZERO people, ZERO text."
                    )
                    continue
                self._contract_cache[key] = last_rejected_contract
                return last_rejected_contract

            prov = AssetProvenanceRecord(
                provider="cloudflare_workers_ai",
                model_id=self.MODEL_ID,
                generation_params={
                    "preset": scene.environment_preset,
                    "time_of_day": scene.time_of_day,
                    "weather": scene.weather,
                    "resolution": f"{width}x{height}",
                    "regen_attempt": regen_idx + 1,
                },
            )
            cas_rec = self.cas.put_approved_asset(
                category="environment_layer",
                identity_key=key,
                file_path=png_path,
                quality_status=AssetQualityStatus.PROFESSIONAL_APPROVED,
                provenance=prov,
                licensing=AssetLicenseRecord(spdx_id="Apache-2.0", commercial_eligible=True),
                compatibility={"resolution": f"{width}x{height}", "preset": scene.environment_preset},
                job_id=job_id,
            )
            contract = EnvironmentAssetContract(
                location_id=scene.location,
                preset=scene.environment_preset,
                persistent_location_hash=key,
                content_sha256=cas_rec["content_sha256"],
                provenance=prov,
                artwork_type="illustrated_2d_layered",
                ground_plane_metadata=ground_meta,
                layer_metadata={
                    "resolution": f"{width}x{height}",
                    "has_sky_midground_foreground": True,
                    "weather_overlay_supported": True,
                },
                lighting_metadata=analysis,
                perspective_metadata=persp_meta,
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
            key, "Illustrated environment asset unavailable"
        )
        status = (
            AssetQualityStatus.INTERNAL_PLACEHOLDER
            if allow_internal_placeholder
            else AssetQualityStatus.UNAVAILABLE
        )
        contract = EnvironmentAssetContract(
            location_id=scene.location,
            preset=scene.environment_preset,
            persistent_location_hash=key,
            provenance=AssetProvenanceRecord(
                provider="internal_cairo_placeholder" if allow_internal_placeholder else "cloudflare_workers_ai",
                model_id="SouthAsianEnvironmentStudio" if allow_internal_placeholder else self.MODEL_ID,
                source_type="internal_test_placeholder" if allow_internal_placeholder else "generated_remote",
            ),
            artwork_type=(
                "primitive_vector_placeholder" if allow_internal_placeholder else "unavailable"
            ),
            ground_plane_metadata=ground_meta,
            layer_metadata={"resolution": f"{width}x{height}", "placeholder": True},
            lighting_metadata={"time_of_day": scene.time_of_day, "weather": scene.weather},
            perspective_metadata=persp_meta,
            quality_status=status,
            rejection_reason=fail_reason,
        )
        self._contract_cache[key] = contract
        return contract

    @staticmethod
    def load_png_to_cairo_surface(png_path: Path) -> cairo.ImageSurface:
        return cairo.ImageSurface.create_from_png(str(png_path))
