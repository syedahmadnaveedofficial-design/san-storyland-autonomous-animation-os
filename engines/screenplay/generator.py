from __future__ import annotations

import uuid
from typing import Any

from schemas.production import (
    CameraShotType,
    CharacterAppearance,
    DialogueLine,
    EmotionType,
    FoodActionSpec,
    LanguageCode,
    SceneSpec,
    Screenplay,
)


class ScreenplayAndStoryboardEngine:
    """
    Converts an approved Writers' Room story into a validated, deterministic
    animation-ready Screenplay & Storyboard specification (Section 8).
    """

    VOICE_DEFAULTS = {
        "elder_male": "ur_hi_elder_warm_01",
        "elder_female": "ur_hi_elder_female_01",
        "male": "ur_hi_adult_male_01",
        "female": "ur_hi_adult_female_01",
        "child_boy": "ur_hi_child_boy_01",
        "child_girl": "ur_hi_child_girl_01",
    }

    def generate(
        self,
        job_id: str,
        story_data: dict[str, Any],
        language: LanguageCode,
        genre: str,
    ) -> Screenplay:
        characters: list[CharacterAppearance] = []
        name_to_id: dict[str, str] = {}

        for idx, raw_c in enumerate(story_data.get("characters", []), start=1):
            cid = f"char_{idx:03d}_{raw_c['name'].lower().replace(' ', '_')[:16]}"
            gender = raw_c.get("gender", "male")
            if gender not in self.VOICE_DEFAULTS:
                gender = "male"
            char = CharacterAppearance(
                character_id=cid,
                name=raw_c["name"],
                role=raw_c.get("role", "supporting"),
                gender=gender,
                age_group=raw_c.get("age_group", "middle_aged"),
                archetype=raw_c.get("archetype", "villager"),
                clothing_style=raw_c.get("clothing_style", "shalwar_kameez"),
                skin_tone_hex=raw_c.get("skin_tone_hex", "#D9A077"),
                outfit_primary_hex=raw_c.get("outfit_primary_hex", "#2F5D8A"),
                outfit_secondary_hex=raw_c.get("outfit_secondary_hex", "#E6B85C"),
                walk_style=raw_c.get("walk_style", "steady"),
                voice_profile_id=self.VOICE_DEFAULTS[gender],
            )
            characters.append(char)
            name_to_id[char.name.lower()] = cid

        scenes: list[SceneSpec] = []
        total_duration = 0.0
        total_words = 0

        for s_idx, act in enumerate(story_data.get("acts", []), start=1):
            scene_id = f"sc_{s_idx:03d}"
            dialogues: list[DialogueLine] = []
            present_ids: list[str] = []
            char_emotions: dict[str, EmotionType] = {}
            char_actions: dict[str, str] = {}
            scene_dur = 1.5

            for l_idx, d in enumerate(act.get("dialogue", []), start=1):
                spk_name = d.get("speaker", "Narrator")
                is_narr = bool(d.get("is_narration", spk_name.lower() == "narrator"))
                spk_id = "narrator" if is_narr else name_to_id.get(spk_name.lower(), characters[0].character_id if characters else "char_001")
                if not is_narr and spk_id not in present_ids:
                    present_ids.append(spk_id)

                try:
                    emo = EmotionType(d.get("emotion", "neutral"))
                except ValueError:
                    emo = EmotionType.NEUTRAL

                text_roman = d.get("text_roman", "").strip()
                words = max(1, len(text_roman.split()))
                total_words += words
                est_line_dur = round(max(1.8, words / 2.35), 2)
                pause = float(d.get("pause_after_sec", 0.4))
                scene_dur += est_line_dur + pause

                if not is_narr:
                    char_emotions[spk_id] = emo
                    char_actions[spk_id] = d.get("gesture", "talk_open")

                dialogues.append(
                    DialogueLine(
                        line_id=f"{scene_id}_ln_{l_idx:03d}",
                        speaker_id=spk_id,
                        speaker_name=spk_name,
                        is_narration=is_narr,
                        text_roman=text_roman,
                        text_urdu=d.get("text_urdu", ""),
                        text_hindi=d.get("text_hindi", ""),
                        emotion=emo,
                        pause_after_sec=min(2.5, max(0.1, pause)),
                        gesture=d.get("gesture", "talk_open"),
                        facial_expression=emo.value,
                        duration_sec=est_line_dur,
                    )
                )

            if not present_ids and characters:
                present_ids = [c.character_id for c in characters[:2]]

            # Deterministic stage blocking (180-degree eye-line safe)
            positions: dict[str, tuple[float, float]] = {}
            count = max(1, len(present_ids))
            for idx, cid in enumerate(present_ids):
                x_norm = 0.28 + (0.44 * idx / max(1, count - 1)) if count > 1 else 0.50
                positions[cid] = (round(x_norm, 3), 0.78)

            food_actions: list[FoodActionSpec] = []
            if act.get("food_action"):
                fa = act["food_action"]
                valid_fa = {
                    "cut_vegetables", "wash_ingredients", "mix_spices", "fry", "boil",
                    "stir", "cook_rice", "prepare_curry", "make_tea", "prepare_bread",
                    "serve_food", "pour_liquid", "eat_drink", "steam_bubble", "taste_reaction",
                }
                if fa in valid_fa:
                    food_actions.append(
                        FoodActionSpec(
                            action_type=fa,
                            actor_id=present_ids[0],
                            vessel="brass_patila" if fa in ("make_tea", "boil", "pour_liquid") else "karahi",
                            ingredient="elaichi_chai" if fa in ("make_tea", "pour_liquid") else "village_meal",
                            stage_index=s_idx - 1,
                            sfx_cue="tea_pour" if fa == "pour_liquid" else "simmer",
                        )
                    )

            try:
                cam = CameraShotType(act.get("camera_angle", "medium"))
            except ValueError:
                cam = CameraShotType.MEDIUM

            scenes.append(
                SceneSpec(
                    scene_id=scene_id,
                    scene_number=s_idx,
                    location=act.get("location", "South Asian Village"),
                    environment_preset=act.get("environment_preset", "winter_village_chai_stall"),
                    time_of_day=act.get("time_of_day", "morning"),
                    weather=act.get("weather", "winter_fog"),
                    characters=present_ids,
                    character_positions=positions,
                    character_emotions=char_emotions,
                    character_actions=char_actions,
                    dialogue=dialogues,
                    food_actions=food_actions,
                    camera_angle=cam,
                    camera_target_id=present_ids[0] if present_ids else None,
                    shot_duration_sec=round(max(4.0, scene_dur), 2),
                    sound_effects=["village_ambience"] + ([f.sfx_cue for f in food_actions]),
                    music_mood=act.get("music_mood", "warm_village_flute"),
                    transition_in="fade_in" if s_idx == 1 else "cross_dissolve",
                    transition_out="fade_out" if s_idx == len(story_data.get("acts", [])) else "cut",
                    continuity_notes=f"Maintain costume & prop continuity from scene {max(1, s_idx - 1)}.",
                )
            )
            total_duration += scenes[-1].shot_duration_sec

        return Screenplay(
            screenplay_id=f"sp_{uuid.uuid4().hex[:10]}",
            job_id=job_id,
            title=story_data.get("title", "Untitled Story"),
            language=language,
            genre=genre,
            moral=story_data.get("moral", ""),
            synopsis=story_data.get("synopsis", ""),
            characters=characters,
            scenes=scenes,
            estimated_duration_sec=round(total_duration, 2),
            word_count=total_words,
        )
