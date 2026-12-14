from __future__ import annotations

from dataclasses import dataclass

from engines.rigging.skeleton import ease_in_out_cubic
from schemas.production import CameraShotType, EmotionType


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class CameraTransform:
    zoom: float
    pan_x: float
    pan_y: float
    active_shot_type: CameraShotType = CameraShotType.MEDIUM
    vignette_strength: float = 0.14


class VirtualAnimationDirector:
    """
    Purposeful traditional cartoon camera composition (Section 13 / Workstream 11).
    Supports both single-shot evaluation and dynamic intra-scene multi-shot cinematic
    cutting synchronized to dialogue turns, emotions, and cooking action beats.
    Avoids static wide-shot defaults and jittery Ken-Burns slideshow zooming.
    """

    SHOT_PRESETS: dict[CameraShotType, tuple[float, float, float]] = {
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

    INTENSE_EMOTIONS = frozenset({"anger", "surprise", "realization", "sadness", "suspense", "fear"})
    PEAK_CLOSEUP_EMOTIONS = frozenset({"anger", "surprise", "realization", "fear"})
    COMEDY_EMOTIONS = frozenset({"comedy", "happiness", "excitement"})

    def evaluate(
        self,
        shot_type: CameraShotType,
        scene_progress: float,
        speaker_x_norm: float | None = None,
    ) -> CameraTransform:
        base_zoom, base_px, base_py = self.SHOT_PRESETS.get(shot_type, (1.10, 0.0, 0.02))
        eased = ease_in_out_cubic(_clamp(scene_progress, 0.0, 1.0))

        # Gentle purposeful framing toward active speaker (never jerky)
        target_px = base_px
        if speaker_x_norm is not None and shot_type in (
            CameraShotType.CLOSE_UP,
            CameraShotType.REACTION,
            CameraShotType.MEDIUM,
        ):
            target_px = _clamp((speaker_x_norm - 0.5) * 0.28, -0.16, 0.16)

        if shot_type == CameraShotType.ESTABLISHING:
            zoom = base_zoom + 0.018 * eased
            pan_x = (eased - 0.5) * 0.025
        elif shot_type == CameraShotType.TRACKING:
            zoom = base_zoom
            pan_x = (eased - 0.5) * 0.07
        else:
            zoom = base_zoom
            pan_x = target_px * min(1.0, eased * 2.5)

        vignette = 0.18 if shot_type in (CameraShotType.CLOSE_UP, CameraShotType.REACTION, CameraShotType.INSERT) else 0.12
        return CameraTransform(
            zoom=round(zoom, 4),
            pan_x=round(pan_x, 4),
            pan_y=base_py,
            active_shot_type=shot_type,
            vignette_strength=round(vignette, 3),
        )

    def evaluate_cinematic_shot(
        self,
        scene_shot_type: CameraShotType | str,
        time_sec: float,
        scene_duration: float,
        active_speaker_id: str | None = None,
        speaker_x_norm: float | None = None,
        dialogue_index: int = 0,
        emotion: EmotionType | str | None = None,
        has_food_action: bool = False,
    ) -> CameraTransform:
        """
        Dynamic intra-scene multi-shot cinematic cutting (Workstream 11).
        Breaks each 45-55s scene into 3-5 purposeful shots synchronized to dialogue
        turns, active speaker framing, emotion shifts, and cooking action beats.
        """
        resolved_scene_shot = self._normalize_shot_type(scene_shot_type)
        emotion_key = self._normalize_emotion(emotion)
        safe_duration = max(0.1, float(scene_duration))
        progress = _clamp(float(time_sec) / safe_duration, 0.0, 1.0)
        beat_idx = max(0, int(dialogue_index))

        active_shot = self._select_intra_scene_shot(
            scene_shot_type=resolved_scene_shot,
            progress=progress,
            active_speaker_id=active_speaker_id,
            dialogue_index=beat_idx,
            emotion_key=emotion_key,
            has_food_action=has_food_action,
        )

        base_zoom, base_px, base_py = self.SHOT_PRESETS.get(active_shot, (1.16, 0.0, 0.04))
        eased = ease_in_out_cubic(progress)

        # Stable cinematic framing locked per shot cut (no jittery Ken-Burns zooming)
        zoom = base_zoom
        pan_x = base_px
        pan_y = base_py

        if active_shot == CameraShotType.ESTABLISHING:
            zoom = base_zoom + 0.015 * eased
            pan_x = (eased - 0.5) * 0.025
        elif active_shot == CameraShotType.TRACKING:
            zoom = base_zoom
            pan_x = (eased - 0.5) * 0.06
        elif active_shot == CameraShotType.INSERT:
            # Frame directly on the brass chai patila / village stove action area
            zoom = base_zoom
            pan_x = 0.06
            pan_y = 0.06
        elif active_shot in (CameraShotType.CLOSE_UP, CameraShotType.REACTION):
            if speaker_x_norm is not None:
                pan_x = _clamp((speaker_x_norm - 0.5) * 0.34, -0.18, 0.18)
        elif active_shot == CameraShotType.MEDIUM:
            if speaker_x_norm is not None:
                pan_x = _clamp((speaker_x_norm - 0.5) * 0.24, -0.14, 0.14)
        elif active_shot == CameraShotType.OVER_THE_SHOULDER:
            if speaker_x_norm is not None:
                offset = 0.035 if speaker_x_norm < 0.5 else -0.035
                pan_x = _clamp((speaker_x_norm - 0.5) * 0.20 + offset, -0.15, 0.15)
        elif active_shot == CameraShotType.TWO_SHOT:
            if speaker_x_norm is not None:
                pan_x = _clamp((speaker_x_norm - 0.5) * 0.08, -0.05, 0.05)

        vignette = self._compute_vignette(active_shot, emotion_key)
        return CameraTransform(
            zoom=round(zoom, 4),
            pan_x=round(pan_x, 4),
            pan_y=round(pan_y, 4),
            active_shot_type=active_shot,
            vignette_strength=round(vignette, 3),
        )

    def _select_intra_scene_shot(
        self,
        scene_shot_type: CameraShotType,
        progress: float,
        active_speaker_id: str | None,
        dialogue_index: int,
        emotion_key: str,
        has_food_action: bool,
    ) -> CameraShotType:
        # 1. Opening beat: establish geography or two-shot staging (never hold static wide all scene)
        if dialogue_index == 0 and progress < 0.20:
            if scene_shot_type == CameraShotType.INSERT:
                return CameraShotType.INSERT
            if scene_shot_type in (CameraShotType.ESTABLISHING, CameraShotType.WIDE, CameraShotType.TRACKING):
                return CameraShotType.ESTABLISHING
            return CameraShotType.TWO_SHOT

        # 2. Food / cooking action beat: cut to insert framing on brass chai patila / stove
        if (
            (scene_shot_type == CameraShotType.INSERT and (dialogue_index % 3 == 1 or 0.20 <= progress <= 0.36))
            or (has_food_action and dialogue_index % 3 == 1 and 0.18 <= progress <= 0.42)
        ):
            return CameraShotType.INSERT

        # 3. Narration / no active character on screen: purposeful establishing / tracking / two-shot
        if active_speaker_id is None:
            if progress >= 0.80:
                return CameraShotType.ESTABLISHING
            if scene_shot_type == CameraShotType.TRACKING:
                return CameraShotType.TRACKING
            return CameraShotType.TWO_SHOT

        # 4. Emotional / intense dialogue: cut to close-up or medium on active speaker
        if emotion_key in self.INTENSE_EMOTIONS:
            if emotion_key in self.PEAK_CLOSEUP_EMOTIONS or dialogue_index % 2 == 1:
                return CameraShotType.CLOSE_UP
            return CameraShotType.MEDIUM

        # 5. Comedy / banter beat: alternate over-the-shoulder, two-shot, and reaction cuts
        if emotion_key in self.COMEDY_EMOTIONS:
            comedy_cycle = (
                CameraShotType.OVER_THE_SHOULDER,
                CameraShotType.TWO_SHOT,
                CameraShotType.REACTION,
            )
            return comedy_cycle[dialogue_index % len(comedy_cycle)]

        # 6. Standard dramatic dialogue rhythm (3-5 distinct shots per scene, never static wide)
        rhythm_cycle = (
            CameraShotType.TWO_SHOT,
            CameraShotType.MEDIUM,
            CameraShotType.OVER_THE_SHOULDER,
            CameraShotType.CLOSE_UP,
            CameraShotType.REACTION,
        )
        # Advance by dialogue turn; also ensure long single beats still vary cleanly by scene quarter
        shot_slot = dialogue_index if dialogue_index > 0 else int(progress * 4)
        return rhythm_cycle[shot_slot % len(rhythm_cycle)]

    @staticmethod
    def _compute_vignette(shot_type: CameraShotType, emotion_key: str) -> float:
        base = 0.13
        if emotion_key in ("suspense", "fear", "sadness"):
            base = 0.26
        elif emotion_key in ("anger", "realization", "surprise"):
            base = 0.22
        elif emotion_key in ("affection", "seriousness"):
            base = 0.16
        elif emotion_key in ("comedy", "happiness", "excitement"):
            base = 0.11

        if shot_type in (CameraShotType.CLOSE_UP, CameraShotType.REACTION):
            base += 0.06
        elif shot_type == CameraShotType.INSERT:
            base += 0.04
        elif shot_type == CameraShotType.ESTABLISHING:
            base -= 0.02

        return _clamp(base, 0.08, 0.36)

    @staticmethod
    def _normalize_shot_type(shot_type: CameraShotType | str) -> CameraShotType:
        if isinstance(shot_type, CameraShotType):
            return shot_type
        try:
            return CameraShotType(str(shot_type).strip().lower())
        except ValueError:
            return CameraShotType.MEDIUM

    @staticmethod
    def _normalize_emotion(emotion: EmotionType | str | None) -> str:
        if emotion is None:
            return "neutral"
        if isinstance(emotion, EmotionType):
            return emotion.value
        return str(emotion).strip().lower() or "neutral"
