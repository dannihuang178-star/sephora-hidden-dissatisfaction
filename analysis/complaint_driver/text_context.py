from __future__ import annotations

import html
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SentenceWindow:
    index: int
    sentence: str
    previous: str
    following: str


def sentence_windows(text: str) -> list[SentenceWindow]:
    cleaned = html.unescape(str(text or ""))
    cleaned = re.sub(r"<br\s*/?>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []
    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DECIMAL>", cleaned)
    parts = [
        part.replace("<DECIMAL>", ".").strip()
        for part in re.split(r"(?<=[.!?])\s+", protected)
        if part.strip()
    ]
    return [
        SentenceWindow(
            index=index,
            sentence=sentence,
            previous=parts[index - 1] if index else "",
            following=parts[index + 1] if index + 1 < len(parts) else "",
        )
        for index, sentence in enumerate(parts)
    ]
