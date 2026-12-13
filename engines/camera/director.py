from __future__ import annotations

from dataclasses import dataclass

from engines.rigging.skeleton import ease_in_out_cubic
from schemas.production import CameraShotType


@dataclass
class CameraTransform:
    zoom: float
    pan_x: float
    pan_y: float


class VirtualAnimationDirector:
    """
    Purposeful traditional cartoon camera composition (Section 13).
    Avoids random Ken-Burns zooming or artificial cinematic shake; every shot
    serves storytelling, eye-line matching, and clear character staging.
    """

    SHOT_PRESETS = {
        CameraShotType.ESTABLISHING: (1.00, 0.0, 0.0),
        CameraShotType.WIDE: (1.03, 0.0, 0.0),
        CameraShotType.TWO_SHOT: (1.10, 0.0, 0.02),
        CameraShotType.MEDIUM: (1.16, 0.0, 0.04),
        CameraShotType.OVER_THE_SHOULDER: (1.22, 0.03, 0.05),
        CameraShotType.CLOSE_UP: (1.34, 0.0, 0.09),
        CameraShotType.REACTION: (1.30, 0.0, 0.08),
        CameraShotType.INSERT: (1.28, 0.06, 0.06),
        CameraShotType.GROUP_SHOT: (1.05, 0.0, 0.01),
        CameraShotType.TRACKING: (1.12, 0.0, 0.03),
    }

    def evaluate(
        self,
        shot_type: CameraShotType,
        scene_progress: float,
        speaker_x_norm: float | None = None,
    ) -> CameraTransform:
        base_zoom, base_px, base_py = self.SHOT_PRESETS.get(shot_type, (1.10, 0.0, 0.02))
        eased = ease_in_out_cubic(scene_progress)

        # Gentle purposeful framing toward active speaker (never jerky)
        target_px = base_px
        if speaker_x_norm is not None and shot_type in (
            CameraShotType.CLOSE_UP,
            CameraShotType.REACTION,
            CameraShotType.MEDIUM,
        ):
            target_px = (speaker_x_norm - 0.5) * 0.28

        if shot_type == CameraShotType.ESTABLISHING:
            zoom = base_zoom + 0.025 * eased
            pan_x = (eased - 0.5) * 0.03
        elif shot_type == CameraShotType.TRACKING:
            zoom = base_zoom
            pan_x = (eased - 0.5) * 0.08
        else:
            zoom = base_zoom
            pan_x = target_px * min(1.0, eased * 2.5)

        return CameraTransform(zoom=round(zoom, 4), pan_x=round(pan_x, 4), pan_y=base_py)
