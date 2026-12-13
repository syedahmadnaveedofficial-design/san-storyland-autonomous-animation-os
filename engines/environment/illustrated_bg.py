from __future__ import annotations

import base64
import hashlib
import io
import os
from pathlib import Path

import cairo
import httpx
from PIL import Image

from schemas.production import FinancialAuthorizationRequest
from security.financial_firewall.firewall import ZeroCostFinancialFirewall
from security.secret_management.redactor import get_secret


class IllustratedBackgroundGenerator:
    """
    Generates & caches genuine studio-grade traditional 2D South Asian hand-illustrated
    cartoon backgrounds (1920x1080) using Cloudflare Workers AI FLUX.1-schnell
    (10,000 free Neurons/day, Apache-2.0, zero card, hard-capped on free tier).
    Static background surfaces are cached per unique location + lighting + weather
    to cut per-frame render time by ~5-8x while delivering storybook visual quality.
    """

    STYLE_LOCK = (
        "Traditional 2D hand-drawn South Asian cartoon background illustration in the style of "
        "classic Indian and Pakistani animated moral storybooks (Autodraft style), clean warm dark-brown "
        "ink outlines, rich cel-shaded watercolor gouache painterly textures, warm inviting color palette, "
        "detailed architecture and props, atmospheric depth, NO characters, NO people, NO text, "
        "NOT photorealistic, NOT 3D CGI, NOT futuristic, wide 16:9 composition"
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
            "dirt footpath, tube-well brick hut, distant hills, warm glowing sky"
        ),
        "village_night_lane": (
            "Quiet traditional South Asian village lane at night, warm glowing oil lanterns outside mud-brick homes, "
            "crescent moon in deep indigo starry sky, soft atmospheric mist"
        ),
    }

    def __init__(
        self,
        firewall: ZeroCostFinancialFirewall | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.firewall = firewall
        self.cache_dir = cache_dir or Path("/tmp/storyland_bg_cache")
        self.cf_account = get_secret("CLOUDFLARE_ACCOUNT_ID")
        self.cf_token = get_secret("CLOUDFLARE_API_TOKEN")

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
        key = hashlib.sha256(
            f"{location}|{preset}|{time_of_day}|{weather}|{width}x{height}".encode("utf-8")
        ).hexdigest()[:16]
        out_png = self.cache_dir / f"bg_{key}.png"
        if out_png.exists() and out_png.stat().st_size > 20_000:
            return out_png

        if not self.cf_account or not self.cf_token:
            return None

        if self.firewall is not None:
            decision = self.firewall.authorize(
                FinancialAuthorizationRequest(
                    job_id=job_id,
                    provider="cloudflare_workers_ai",
                    operation="flux_background_illustration",
                    units=150.0,  # ~150 neurons for 4-step FLUX.1-schnell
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
        prompt = (
            f"{scene_desc}. Time of day: {time_of_day}. Weather: {weather.replace('_', ' ')}. "
            f"{self.STYLE_LOCK}."
        )
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.cf_account}/ai/run/@cf/black-forest-labs/flux-1-schnell"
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
                    return None
                ctype = resp.headers.get("content-type", "")
                if "application/json" in ctype:
                    b64 = resp.json().get("result", {}).get("image")
                    if not b64:
                        return None
                    img_bytes = base64.b64decode(b64)
                else:
                    img_bytes = resp.content

            img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
            img = img.resize((width, height), Image.Resampling.LANCZOS)
            img.save(out_png, format="PNG")
            if self.firewall is not None:
                self.firewall.reconcile("cloudflare_workers_ai", 150.0, 150.0, job_id=job_id)
            return out_png
        except Exception:
            return None

    @staticmethod
    def load_png_to_cairo_surface(png_path: Path) -> cairo.ImageSurface:
        return cairo.ImageSurface.create_from_png(str(png_path))
