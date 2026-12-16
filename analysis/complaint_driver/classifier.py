from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from .text_context import sentence_windows


DIMENSIONS = ("reactivity", "sensory", "functional", "packaging", "value")


@dataclass(frozen=True)
class Evidence:
    dimension: str
    sentence_index: int
    matched_sentence: str
    context_sentence: str
    matched_phrase: str
    matched_pattern_id: str
    rule_strength: str


@dataclass(frozen=True)
class ExclusionEvidence:
    dimension: str
    sentence_index: int
    matched_sentence: str
    context_sentence: str
    matched_phrase: str
    matched_pattern_id: str


@dataclass
class ReviewClassification:
    complaint_target_flag: int
    flags: dict[str, int]
    evidence: list[Evidence]
    exclusions: list[ExclusionEvidence]

    def as_record(self) -> dict[str, object]:
        record = {
            f"{dimension}_flag": int(self.flags[dimension])
            for dimension in DIMENSIONS
        }
        record.update(
            complaint_target_flag=int(self.complaint_target_flag),
            multi_label_count=sum(self.flags.values()),
            no_driver_matched=int(not any(self.flags.values())),
        )
        return record

    def evidence_records(self) -> list[dict[str, object]]:
        records = [
            {**asdict(item), "evidence_type": "positive"}
            for item in self.evidence
        ]
        records.extend(
            {
                **asdict(item),
                "rule_strength": "exclusion",
                "evidence_type": "exclusion",
            }
            for item in self.exclusions
        )
        return records


def _matches(entries: list[dict[str, Any]], text: str):
    for entry in entries:
        match = re.search(entry["pattern"], text, flags=re.IGNORECASE)
        if match:
            yield entry, match.group(0)


class ComplaintClassifier:
    def __init__(self, lexicon: dict[str, Any]):
        self.lexicon = lexicon

    def classify(self, text: str) -> ReviewClassification:
        evidence: list[Evidence] = []
        exclusions: list[ExclusionEvidence] = []
        flags = {dimension: 0 for dimension in DIMENSIONS}
        evidence_keys: set[tuple[object, ...]] = set()
        exclusion_keys: set[tuple[object, ...]] = set()

        for window in sentence_windows(text):
            context = " ".join(
                part
                for part in (window.previous, window.sentence, window.following)
                if part
            )
            for dimension in DIMENSIONS:
                config = self.lexicon["dimensions"][dimension]
                exclusion_matches = list(
                    _matches(config.get("exclusion_patterns", []), context)
                )
                if exclusion_matches:
                    for entry, phrase in exclusion_matches:
                        key = (dimension, window.index, entry["id"], phrase.lower())
                        if key in exclusion_keys:
                            continue
                        exclusion_keys.add(key)
                        exclusions.append(
                            ExclusionEvidence(
                                dimension=dimension,
                                sentence_index=window.index,
                                matched_sentence=window.sentence,
                                context_sentence=context,
                                matched_phrase=phrase,
                                matched_pattern_id=entry["id"],
                            )
                        )
                    continue

                selected = [
                    ("strong", entry, phrase)
                    for entry, phrase in _matches(
                        config.get("strong_patterns", []), window.sentence
                    )
                ]
                selected.extend(
                    ("conditional", entry, phrase)
                    for entry, phrase in _matches(
                        config.get("conditional_patterns", []), context
                    )
                )
                for strength, entry, phrase in selected:
                    key = (dimension, window.index, entry["id"], phrase.lower())
                    if key in evidence_keys:
                        continue
                    evidence_keys.add(key)
                    flags[dimension] = 1
                    evidence.append(
                        Evidence(
                            dimension=dimension,
                            sentence_index=window.index,
                            matched_sentence=window.sentence,
                            context_sentence=context,
                            matched_phrase=phrase,
                            matched_pattern_id=entry["id"],
                            rule_strength=strength,
                        )
                    )

        return ReviewClassification(
            complaint_target_flag=int(any(flags.values())),
            flags=flags,
            evidence=evidence,
            exclusions=exclusions,
        )
