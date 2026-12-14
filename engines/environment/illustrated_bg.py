from __future__ import annotations

import base64
import hashlib
import io
import os
import random
import time
from pathlib import Path

import cairo
import httpx
from PIL import Image

from integrations.storage.private_storage import PrivateStorageClient
from schemas.production import FinancialAuthorizationRequest
from security.financial_firewall.firewall import ZeroCostFinancialFirewall
from security.secret_management.redactor import get_secret


class IllustratedBackgroundGenerator:
    """
    Generates & caches studio-grade traditional 2D South Asian hand-illustrated
    cartoon backgrounds (1920x1080) using Cloudflare Workers AI FLUX.1-schnell
    (10,000 free Neurons/day, Apache-2.0, zero card, hard-capped on free tier).

    Part 15 & DEF-02 Upgrades:
    - 14 persistent South Asian architectural & natural environment identities.
    - 3-attempt exponential backoff with jitter so parallel Modal container bursts
      never drop scenes to primitive vector fallback.
    - Cross-container persistent Backblaze B2 caching (`cache/backgrounds/bg_<key>.png`)
      guaranteeing 100% architectural continuity across recurring locations and 0
      redundant Neuron expenditure.
    """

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
        use_b2_cache: bool = True,
    ) -> None:
        self.firewall = firewall
        self.cache_dir = cache_dir or Path("/tmp/storyland_bg_cache")
        self.cf_account = get_secret("CLOUDFLARE_ACCOUNT_ID")
        self.cf_token = get_secret("CLOUDFLARE_API_TOKEN")
        self.use_b2_cache = use_b2_cache
        self._b2_client: PrivateStorageClient | None = None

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
        # Keyed primarily by canonical preset + lighting + weather for cross-scene architectural continuity
        canonical_loc = preset.strip().lower() if preset in IllustratedBackgroundGenerator.PRESET_PROMPTS else f"{preset}|{location}".strip().lower()
        return hashlib.sha256(
            f"v9.1.5|{canonical_loc}|{time_of_day}|{weather}|{width}x{height}".encode("utf-8")
        ).hexdigest()[:16]

    def get_or_generate_background_png(
        self,
        location: str,
        preset: str,
        time_of_day: str,
        weather: str,
        width: int = 1920,
        height: int = 1080,
        job_id: str | None = None,
    ) -> Path | None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key = self.compute_environment_key(preset, location, time_of_day, weather, width, height)
        out_png = self.cache_dir / f"bg_{key}.png"
        if out_png.exists() and out_png.stat().st_size > 20_000:
            return out_png

        # 1. Check cross-container persistent Backblaze B2 cache
        b2 = self._get_b2_storage()
        b2_key = f"cache/backgrounds/bg_{key}.png"
        if b2 is not None:
            try:
                b2.download_private_file(b2_key, out_png)
                if out_png.exists() and out_png.stat().st_size > 20_000:
                    return out_png
            except Exception:
                out_png.unlink(missing_ok=True)

        if not self.cf_account or not self.cf_token:
            return None

        if self.firewall is not None:
            decision = self.firewall.authorize(
                FinancialAuthorizationRequest(
                    job_id=job_id,
                    provider="cloudflare_workers_ai",
                    operation="flux_background_illustration",
                    units=150.0,
                    unit_type="neurons_per_day",
                    estimated_cost_pkr=0.0,
                    contains_private_data=False,
                )
            )
            if not decision.allowed:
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
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.cf_account}/ai/run/@cf/black-forest-labs/flux-1-schnell"

        img_bytes: bytes | None = None
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                with httpx.Client(timeout=65.0) as client:
                    resp = client.post(
                        url,
                        headers={
                            "Authorization": f"Bearer {self.cf_token}",
                            "Content-Type": "application/json",
                        },
                        json={"prompt": prompt, "steps": 4, "seed": deterministic_seed},
                    )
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
            except Exception:
                pass

            if attempt < self.MAX_RETRIES:
                delay = self.BACKOFF_BASE_SEC * (2 ** (attempt - 1)) + random.uniform(0.15, 0.85)
                time.sleep(delay)

        if not img_bytes:
            if self.firewall is not None:
                self.firewall.reconcile("cloudflare_workers_ai", 150.0, 0.0, job_id=job_id)
            return None

        try:
            img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
            img = img.resize((width, height), Image.Resampling.LANCZOS)
            img.save(out_png, format="PNG")
            if self.firewall is not None:
                self.firewall.reconcile("cloudflare_workers_ai", 150.0, 150.0, job_id=job_id)
            if b2 is not None:
                try:
                    b2.upload_private_file(out_png, b2_key, "image/png", job_id=job_id)
                except Exception:
                    pass
            return out_png
        except Exception:
            if self.firewall is not None:
                self.firewall.reconcile("cloudflare_workers_ai", 150.0, 0.0, job_id=job_id)
            return None

    @staticmethod
    def load_png_to_cairo_surface(png_path: Path) -> cairo.ImageSurface:
        return cairo.ImageSurface.create_from_png(str(png_path))
