from __future__ import annotations

import re
from typing import Iterable


class OriginalityInspector:
    """
    Verifies story originality against private creative memory using normalized
    word shingle (4-gram) Jaccard similarity and structural cliché checks.
    """

    CLICHE_PHRASES = (
        "ek dafa ka zikar hai",
        "once upon a time in a faraway land",
        "aur is tarah sab khushi khushi rehne lage",
        "moral of the story is always be honest",
    )

    def __init__(self, max_allowed_similarity: float = 0.22) -> None:
        self.max_allowed_similarity = max_allowed_similarity

    @staticmethod
    def _shingles(text: str, n: int = 4) -> set[tuple[str, ...]]:
        tokens = re.findall(r"[a-zA-Z0-9\u0600-\u06FF\u0900-\u097F]+", text.lower())
        if len(tokens) < n:
            return {tuple(tokens)} if tokens else set()
        return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}

    def inspect(self, candidate_text: str, prior_texts: Iterable[str]) -> dict[str, object]:
        cand = self._shingles(candidate_text)
        max_sim = 0.0
        for prior in prior_texts:
            p_set = self._shingles(prior)
            if not cand or not p_set:
                continue
            union = cand | p_set
            sim = len(cand & p_set) / len(union) if union else 0.0
            if sim > max_sim:
                max_sim = sim

        lower = candidate_text.lower()
        cliches_found = [c for c in self.CLICHE_PHRASES if c in lower]
        originality_score = round(max(0.0, 100.0 * (1.0 - max_sim) - len(cliches_found) * 6.0), 2)
        passed = max_sim <= self.max_allowed_similarity and originality_score >= 78.0
        return {
            "passed": passed,
            "originality_score": originality_score,
            "max_similarity": round(max_sim, 4),
            "cliches_found": cliches_found,
        }
