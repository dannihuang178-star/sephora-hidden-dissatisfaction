from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class LexiconError(ValueError):
    """Raised when a lexicon cannot be used safely."""


REQUIRED_DIMENSIONS = {
    "reactivity",
    "sensory",
    "functional",
    "packaging",
    "value",
}
PATTERN_GROUPS = (
    "strong_patterns",
    "conditional_patterns",
    "exclusion_patterns",
)
REQUIRED_PATTERN_FIELDS = {"id", "pattern", "source", "rationale"}


def _read_payload(source: Path | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    path = Path(source)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LexiconError(f"cannot load lexicon {path}: {exc}") from exc


def _validate_pattern(dimension: str, group: str, entry: dict[str, Any]) -> None:
    missing = REQUIRED_PATTERN_FIELDS - set(entry)
    if missing:
        raise LexiconError(
            f"{dimension}.{group}.{entry.get('id', '<unknown>')} missing {sorted(missing)}"
        )
    try:
        re.compile(entry["pattern"], flags=re.IGNORECASE)
    except re.error as exc:
        raise LexiconError(
            f"invalid regex in {dimension}.{group}.{entry['id']}: {exc}"
        ) from exc


def load_lexicon(source: Path | str | dict[str, Any]) -> dict[str, Any]:
    payload = _read_payload(source)
    if not payload.get("lexicon_version"):
        raise LexiconError("lexicon_version is required")
    dimensions = payload.get("dimensions")
    if not isinstance(dimensions, dict):
        raise LexiconError("dimensions must be an object")
    missing = REQUIRED_DIMENSIONS - set(dimensions)
    extra = set(dimensions) - REQUIRED_DIMENSIONS
    if missing or extra:
        raise LexiconError(
            f"dimensions mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
        )
    for dimension, config in dimensions.items():
        if not isinstance(config, dict):
            raise LexiconError(f"{dimension} config must be an object")
        for group in PATTERN_GROUPS:
            entries = config.get(group, [])
            if not isinstance(entries, list):
                raise LexiconError(f"{dimension}.{group} must be a list")
            for entry in entries:
                if not isinstance(entry, dict):
                    raise LexiconError(f"{dimension}.{group} entries must be objects")
                _validate_pattern(dimension, group, entry)
    return payload
