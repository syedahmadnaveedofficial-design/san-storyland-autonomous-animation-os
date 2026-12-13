from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


class ProductionState(str, Enum):
    QUEUED = "QUEUED"
    RESOURCE_CHECK = "RESOURCE_CHECK"
    STORY_CONCEPT_GENERATION = "STORY_CONCEPT_GENERATION"
    STORY_WRITING = "STORY_WRITING"
    STORY_QUALITY_REVIEW = "STORY_QUALITY_REVIEW"
    SCREENPLAY_GENERATION = "SCREENPLAY_GENERATION"
    STORYBOARD_GENERATION = "STORYBOARD_GENERATION"
    CHARACTER_PREPARATION = "CHARACTER_PREPARATION"
    ENVIRONMENT_PREPARATION = "ENVIRONMENT_PREPARATION"
    VOICE_GENERATION = "VOICE_GENERATION"
    LIP_SYNC_GENERATION = "LIP_SYNC_GENERATION"
    ANIMATION_PRODUCTION = "ANIMATION_PRODUCTION"
    REMOTE_RENDERING = "REMOTE_RENDERING"
    POST_PRODUCTION = "POST_PRODUCTION"
    QUALITY_INSPECTION = "QUALITY_INSPECTION"
    AUTONOMOUS_REPAIR = "AUTONOMOUS_REPAIR"
    FINAL_MASTERING = "FINAL_MASTERING"
    READY_FOR_DELIVERY = "READY_FOR_DELIVERY"
    DELIVERED = "DELIVERED"
    PAUSED_RESOURCE_LIMIT = "PAUSED_RESOURCE_LIMIT"
    PAUSED_QUALITY_FAILURE = "PAUSED_QUALITY_FAILURE"
    PAUSED_AUTHORIZATION_REQUIRED = "PAUSED_AUTHORIZATION_REQUIRED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class LanguageCode(str, Enum):
    URDU = "urdu"
    HINDI = "hindi"
    HINDUSTANI = "hindustani"
    DUAL_URDU_HINDI = "dual"


class EmotionType(str, Enum):
    NEUTRAL = "neutral"
    HAPPINESS = "happiness"
    SADNESS = "sadness"
    ANGER = "anger"
    FEAR = "fear"
    SURPRISE = "surprise"
    SUSPENSE = "suspense"
    AFFECTION = "affection"
    SERIOUSNESS = "seriousness"
    COMEDY = "comedy"
    EXCITEMENT = "excitement"
    REALIZATION = "realization"


class CameraShotType(str, Enum):
    ESTABLISHING = "establishing"
    WIDE = "wide"
    MEDIUM = "medium"
    CLOSE_UP = "close_up"
    REACTION = "reaction"
    INSERT = "insert"
    OVER_THE_SHOULDER = "over_the_shoulder"
    TWO_SHOT = "two_shot"
    GROUP_SHOT = "group_shot"
    TRACKING = "tracking"


class JobCreateRequest(BaseModel):
    topic: str = Field(..., min_length=4, max_length=600)
    language: LanguageCode = LanguageCode.URDU
    genre: str | None = None
    target_duration_sec: int = Field(default=570, ge=30, le=900)
    target_fps: Literal[60, 90, 120] = 60
    width: int = Field(default=1920, ge=1920)
    height: int = Field(default=1080, ge=1080)

    @field_validator("topic")
    @classmethod
    def clean_topic(cls, v: str) -> str:
        cleaned = " ".join(v.strip().split())
        if len(cleaned) < 4:
            raise ValueError("Topic or moral must contain at least 4 characters.")
        return cleaned


class StoryConcept(BaseModel):
    concept_id: str
    title: str
    genre: str
    hook: str
    protagonist: str
    conflict: str
    turning_point: str
    climax: str
    moral: str
    originality_score: float = Field(ge=0.0, le=100.0)
    entertainment_score: float = Field(ge=0.0, le=100.0)
    emotional_score: float = Field(ge=0.0, le=100.0)
    visual_potential_score: float = Field(ge=0.0, le=100.0)
    feasibility_score: float = Field(ge=0.0, le=100.0)

    @property
    def composite_score(self) -> float:
        return round(
            0.25 * self.originality_score
            + 0.25 * self.entertainment_score
            + 0.20 * self.emotional_score
            + 0.15 * self.visual_potential_score
            + 0.15 * self.feasibility_score,
            2,
        )


class CharacterAppearance(BaseModel):
    character_id: str
    name: str
    role: str
    gender: Literal["male", "female", "child_boy", "child_girl", "elder_male", "elder_female"]
    age_group: Literal["child", "young_adult", "middle_aged", "elder"]
    archetype: str
    clothing_style: str
    skin_tone_hex: str = "#D9A077"
    outfit_primary_hex: str = "#2F5D8A"
    outfit_secondary_hex: str = "#E6B85C"
    hair_hex: str = "#1F1B18"
    height_scale: float = Field(default=1.0, ge=0.65, le=1.25)
    body_width_scale: float = Field(default=1.0, ge=0.75, le=1.35)
    walk_style: str = "steady"
    voice_profile_id: str


class DialogueLine(BaseModel):
    line_id: str
    speaker_id: str
    speaker_name: str
    is_narration: bool = False
    text_roman: str
    text_urdu: str = ""
    text_hindi: str = ""
    emotion: EmotionType = EmotionType.NEUTRAL
    speaking_rate: float = Field(default=1.0, ge=0.75, le=1.3)
    pause_after_sec: float = Field(default=0.35, ge=0.1, le=2.5)
    gesture: str = "talk_open"
    facial_expression: str = "neutral"
    audio_path: str | None = None
    duration_sec: float | None = None


class FoodActionSpec(BaseModel):
    action_type: Literal[
        "cut_vegetables",
        "wash_ingredients",
        "mix_spices",
        "fry",
        "boil",
        "stir",
        "cook_rice",
        "prepare_curry",
        "make_tea",
        "prepare_bread",
        "serve_food",
        "pour_liquid",
        "eat_drink",
        "steam_bubble",
        "taste_reaction",
    ]
    actor_id: str
    vessel: str = "patila"
    ingredient: str = "chai"
    stage_index: int = Field(default=0, ge=0)
    steam_intensity: float = Field(default=0.7, ge=0.0, le=1.0)
    sfx_cue: str = "simmer"


class SceneSpec(BaseModel):
    scene_id: str
    scene_number: int
    location: str
    environment_preset: str
    time_of_day: Literal["dawn", "morning", "afternoon", "evening", "night"] = "morning"
    weather: Literal["clear", "winter_fog", "rain", "snow", "breeze", "warm_sun"] = "clear"
    characters: list[str]
    character_positions: dict[str, tuple[float, float]] = Field(default_factory=dict)
    character_emotions: dict[str, EmotionType] = Field(default_factory=dict)
    character_actions: dict[str, str] = Field(default_factory=dict)
    dialogue: list[DialogueLine] = Field(default_factory=list)
    food_actions: list[FoodActionSpec] = Field(default_factory=list)
    camera_angle: CameraShotType = CameraShotType.MEDIUM
    camera_target_id: str | None = None
    shot_duration_sec: float = Field(default=12.0, ge=2.0, le=180.0)
    sound_effects: list[str] = Field(default_factory=list)
    music_mood: str = "warm_village_flute"
    transition_in: Literal["cut", "fade_in", "cross_dissolve", "wipe_soft"] = "cut"
    transition_out: Literal["cut", "fade_out", "cross_dissolve"] = "cut"
    continuity_notes: str = ""


class Screenplay(BaseModel):
    screenplay_id: str
    job_id: str
    title: str
    language: LanguageCode
    genre: str
    moral: str
    synopsis: str
    characters: list[CharacterAppearance]
    scenes: list[SceneSpec]
    estimated_duration_sec: float
    word_count: int
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class VisemeFrame(BaseModel):
    time_sec: float
    viseme: Literal["REST", "AA", "EE", "OO", "MBP", "FV", "TDNL", "KG", "SH", "CH", "R", "OH"]
    jaw_open: float = Field(ge=0.0, le=1.0)
    speaker_id: str


class QualityDefect(BaseModel):
    defect_id: str
    dimension: Literal["storytelling", "visual_animation", "voice_audio", "technical", "security"]
    severity: Literal["critical", "major", "minor"]
    target_component: str
    scene_id: str | None = None
    description: str
    remediation_hint: str


class QualityReport(BaseModel):
    report_id: str
    job_id: str
    stage: str
    storytelling_score: float = Field(ge=0.0, le=100.0)
    visual_animation_score: float = Field(ge=0.0, le=100.0)
    voice_audio_score: float = Field(ge=0.0, le=100.0)
    technical_pass: bool
    overall_pass: bool
    defects: list[QualityDefect] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class FinancialAuthorizationRequest(BaseModel):
    job_id: str | None = None
    provider: str
    operation: str
    units: float = Field(ge=0.0)
    unit_type: str
    estimated_cost_pkr: float = 0.0
    is_local_compute: bool = False
    requires_payment_method: bool = False
    has_uncontrolled_overage: bool = False
    contains_private_data: bool = False


class FinancialAuthorizationDecision(BaseModel):
    allowed: bool
    reason: str
    provider: str
    operation: str
    estimated_cost_pkr: float
    remaining_free_quota: float | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
