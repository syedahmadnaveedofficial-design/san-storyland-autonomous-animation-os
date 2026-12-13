from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class CreativeMemoryStore:
    """
    Persistent private creative memory (Section 7).
    Tracks past story synopses, plot fingerprints, morals, recurring characters,
    voice profiles, environments, and quality lessons — never committed to public GitHub.
    """

    stories: list[dict[str, Any]] = field(default_factory=list)
    characters: dict[str, dict[str, Any]] = field(default_factory=dict)
    environments: dict[str, dict[str, Any]] = field(default_factory=dict)
    quality_lessons: list[str] = field(default_factory=list)

    def record_story(
        self,
        story_id: str,
        title: str,
        topic: str,
        moral: str,
        genre: str,
        synopsis: str,
        full_text: str,
    ) -> str:
        concept_hash = hashlib.sha256(
            f"{title.lower().strip()}|{synopsis.lower().strip()}".encode("utf-8")
        ).hexdigest()[:16]
        self.stories.append(
            {
                "story_id": story_id,
                "title": title,
                "topic": topic,
                "moral": moral,
                "genre": genre,
                "synopsis": synopsis,
                "concept_hash": concept_hash,
                "excerpt": full_text[:1200],
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        return concept_hash

    def register_character(self, character_dict: dict[str, Any]) -> None:
        cid = character_dict["character_id"]
        self.characters[cid] = character_dict

    def add_quality_lesson(self, lesson: str) -> None:
        if lesson and lesson not in self.quality_lessons:
            self.quality_lessons.append(lesson)
            self.quality_lessons = self.quality_lessons[-50:]

    def get_recent_synopses(self, limit: int = 20) -> list[str]:
        return [s["synopsis"] for s in self.stories[-limit:]]

    def to_json_bytes(self) -> bytes:
        payload = {
            "stories": self.stories,
            "characters": self.characters,
            "environments": self.environments,
            "quality_lessons": self.quality_lessons,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> "CreativeMemoryStore":
        data = json.loads(raw.decode("utf-8"))
        return cls(
            stories=data.get("stories", []),
            characters=data.get("characters", {}),
            environments=data.get("environments", {}),
            quality_lessons=data.get("quality_lessons", []),
        )
