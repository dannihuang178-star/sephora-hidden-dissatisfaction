from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .classifier import ComplaintClassifier, DIMENSIONS


DEDUP_KEY = ["author_id", "submission_time", "review_text", "rating"]
SOURCE_COLUMNS = [
    "author_id",
    "rating",
    "is_recommended",
    "helpfulness",
    "submission_time",
    "review_text",
    "review_title",
    "skin_type",
    "product_id",
    "product_name",
    "brand_name",
    "price_usd",
]
EVIDENCE_COLUMNS = [
    "review_key",
    "dimension",
    "sentence_index",
    "matched_sentence",
    "context_sentence",
    "matched_phrase",
    "matched_pattern_id",
    "rule_strength",
    "evidence_type",
]


def stable_deduplicate(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["author_id"] = prepared["author_id"].astype("string")
    prepared["product_id"] = prepared["product_id"].astype("string")
    return prepared.drop_duplicates(DEDUP_KEY, keep="first").reset_index(drop=True)


def select_vader_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    """Mirror the preliminary analysis: deduplicate first, then select flags."""
    deduplicated = stable_deduplicate(frame)
    valid_text = deduplicated["analysis_text"].ne("") if "analysis_text" in deduplicated else True
    return deduplicated.loc[
        valid_text
        & deduplicated["rating"].ge(4)
        & deduplicated["vader_compound"].lt(-0.05)
    ].reset_index(drop=True)


def _hash_values(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    key_text = frame[columns].fillna("").astype(str).agg("\x1f".join, axis=1)
    return key_text.map(
        lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]
    )


def add_review_key(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    for column in DEDUP_KEY:
        if column not in prepared:
            prepared[column] = ""
    prepared["author_id"] = prepared["author_id"].astype("string")
    prepared["review_key"] = _hash_values(prepared, DEDUP_KEY)
    return prepared


def add_content_key(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    if "analysis_text" not in prepared:
        title = prepared.get("review_title", pd.Series("", index=prepared.index))
        body = prepared.get("review_text", pd.Series("", index=prepared.index))
        prepared["analysis_text"] = (
            title.fillna("").astype(str).str.strip()
            + ". "
            + body.fillna("").astype(str).str.strip()
        ).str.strip(". ")
    prepared["content_key"] = _hash_values(
        prepared.assign(rating=prepared.get("rating", "")),
        ["analysis_text", "rating"],
    )
    return prepared


def load_vader_candidates(
    archive_dir: Path,
    *,
    expected_count: int | None = 22_097,
    chunk_size: int = 25_000,
) -> pd.DataFrame:
    files = sorted(glob.glob(str(archive_dir / "reviews_*.csv")))
    if not files:
        raise FileNotFoundError(f"no review shards found in {archive_dir}")
    analyzer = SentimentIntensityAnalyzer()
    frames: list[pd.DataFrame] = []
    for file_path in files:
        for chunk in pd.read_csv(
            file_path,
            usecols=SOURCE_COLUMNS,
            chunksize=chunk_size,
            dtype={"author_id": "string", "product_id": "string"},
        ):
            title = chunk["review_title"].fillna("").astype(str).str.strip()
            body = chunk["review_text"].fillna("").astype(str).str.strip()
            chunk["analysis_text"] = (title + ". " + body).str.strip(". ")
            eligible = chunk["rating"].ge(4) & chunk["analysis_text"].ne("")
            eligible_chunk = chunk.loc[eligible].copy()
            eligible_chunk["vader_compound"] = [
                analyzer.polarity_scores(text)["compound"]
                for text in eligible_chunk["analysis_text"]
            ]
            frames.append(eligible_chunk)
    scored_high_rating = pd.concat(frames, ignore_index=True)
    candidates = select_vader_candidates(scored_high_rating)
    candidates = add_review_key(candidates)
    candidates = add_content_key(candidates)
    if expected_count is not None and len(candidates) != expected_count:
        raise ValueError(
            f"candidate count mismatch: expected {expected_count:,}, observed {len(candidates):,}"
        )
    if not candidates["review_key"].is_unique:
        raise ValueError("review_key must be unique")
    return candidates


def classify_frame(
    frame: pd.DataFrame,
    classifier: ComplaintClassifier,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_records: list[dict[str, object]] = []
    evidence_records: list[dict[str, object]] = []
    for row in frame.to_dict(orient="records"):
        result = classifier.classify(str(row.get("analysis_text", "") or ""))
        candidate_records.append({**row, **result.as_record()})
        for evidence in result.evidence_records():
            evidence_records.append({"review_key": row["review_key"], **evidence})
    candidates = pd.DataFrame(candidate_records)
    evidence = pd.DataFrame(evidence_records, columns=EVIDENCE_COLUMNS)
    for dimension in DIMENSIONS:
        flagged = set(
            candidates.loc[candidates[f"{dimension}_flag"].eq(1), "review_key"]
        )
        evidenced = set(
            evidence.loc[
                evidence["dimension"].eq(dimension)
                & evidence["evidence_type"].eq("positive"),
                "review_key",
            ]
        )
        if flagged != evidenced:
            raise ValueError(f"evidence reconciliation failed for {dimension}")
    return candidates, evidence


def _price_band(series: pd.Series) -> pd.Series:
    return pd.cut(
        pd.to_numeric(series, errors="coerce"),
        bins=[float("-inf"), 20, 40, 75, float("inf")],
        labels=["<=20", "20-40", "40-75", ">75"],
        include_lowest=True,
    ).astype("string").fillna("Unknown")


def coverage_summary(
    candidates: pd.DataFrame,
    lexicon_version: str,
) -> pd.DataFrame:
    prepared = candidates.copy()
    prepared["skin_type"] = prepared.get("skin_type", "Unknown").fillna("Unknown")
    prepared["brand_name"] = prepared.get("brand_name", "Unknown").fillna("Unknown")
    prepared["price_band"] = _price_band(prepared.get("price_usd", pd.Series(index=prepared.index)))
    rows: list[dict[str, object]] = []

    def append_group(summary_type: str, segment_name: str, segment_value: str, group: pd.DataFrame):
        for dimension in ("complaint_target", *DIMENSIONS):
            flag = "complaint_target_flag" if dimension == "complaint_target" else f"{dimension}_flag"
            flagged = int(group[flag].sum())
            total = len(group)
            rows.append({
                "summary_type": summary_type,
                "segment_name": segment_name,
                "segment_value": segment_value,
                "dimension": dimension,
                "candidate_reviews": total,
                "flagged_reviews": flagged,
                "coverage_rate": flagged / total if total else None,
                "lexicon_version": lexicon_version,
            })

    append_group("overall", "overall", "all", prepared)
    for column in ("skin_type", "brand_name", "price_band"):
        for value, group in prepared.groupby(column, dropna=False):
            append_group(column, column, str(value), group)
    return pd.DataFrame(rows)
