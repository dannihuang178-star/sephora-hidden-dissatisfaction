from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from complaint_driver.classifier import ComplaintClassifier, DIMENSIONS
from complaint_driver.evaluation import evaluate_frame
from complaint_driver.io_pipeline import (
    add_content_key,
    classify_frame,
    coverage_summary,
    load_vader_candidates,
)
from complaint_driver.lexicon import load_lexicon


HERE = Path(__file__).resolve().parent
WORKSPACE_ROOT = HERE.parent
ARCHIVE = WORKSPACE_ROOT / "data" / "raw"  # Kaggle CSVs, see data/README.md
LEXICON_PATH = HERE / "complaint_driver_lexicon_v1.json"
ANNOTATION_PATH = (
    HERE
    / "vader_preliminary_outputs"
    / "hidden_dissatisfaction_manual_annotation_200.csv"
)
OUTPUT_DIR = HERE / "complaint_driver_outputs"
CANDIDATE_OUTPUT = OUTPUT_DIR / "complaint_driver_candidates_v1.csv"
EVIDENCE_OUTPUT = OUTPUT_DIR / "complaint_driver_evidence_v1.csv"
COVERAGE_OUTPUT = OUTPUT_DIR / "complaint_driver_coverage_v1.csv"
DEVELOPMENT_METRICS_OUTPUT = (
    OUTPUT_DIR / "complaint_driver_development_metrics_v1.json"
)
DEVELOPMENT_ERRORS_OUTPUT = OUTPUT_DIR / "complaint_driver_development_errors_v1.csv"
HOLDOUT_OUTPUT = OUTPUT_DIR / "complaint_driver_holdout_sample_v1.csv"


def _classifier() -> ComplaintClassifier:
    return ComplaintClassifier(load_lexicon(LEXICON_PATH))


def development_predictions(
    development: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    actual = add_content_key(development.copy())
    actual["review_key"] = actual["content_key"]
    predicted, evidence = classify_frame(actual, _classifier())
    prediction_columns = [
        "sample_id",
        "review_key",
        "content_key",
        "complaint_target_flag",
        *[f"{dimension}_flag" for dimension in DIMENSIONS],
        "multi_label_count",
        "no_driver_matched",
    ]
    return actual, predicted[prediction_columns], evidence


def prepare_holdout_frame(
    candidates: pd.DataFrame,
    *,
    development_content_keys: set[str],
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    eligible = candidates.loc[
        ~candidates["content_key"].isin(development_content_keys)
    ].copy()
    if len(eligible) < sample_size:
        raise ValueError(
            f"holdout request {sample_size} exceeds eligible rows {len(eligible)}"
        )
    sampled = eligible.sample(n=sample_size, random_state=seed).copy()
    for dimension in DIMENSIONS:
        sampled.rename(
            columns={f"{dimension}_flag": f"predicted_{dimension}_flag"},
            inplace=True,
        )
        sampled[f"{dimension}_flag"] = pd.Series(
            pd.NA, index=sampled.index, dtype="Int64"
        )
    sampled.rename(
        columns={"complaint_target_flag": "predicted_complaint_target_flag"},
        inplace=True,
    )
    sampled["manual_label"] = pd.Series(
        pd.NA, index=sampled.index, dtype="Int64"
    )
    sampled["manual_reason"] = ""
    sampled["review_status"] = "unlabelled"
    sampled["holdout_seed"] = seed
    return sampled.reset_index(drop=True)


def run_development() -> dict[str, object]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    development = pd.read_csv(ANNOTATION_PATH)
    actual, predicted, evidence = development_predictions(development)
    metrics = evaluate_frame(actual, predicted, dataset_role="development")
    lexicon = load_lexicon(LEXICON_PATH)
    metrics["lexicon_version"] = lexicon["lexicon_version"]
    DEVELOPMENT_METRICS_OUTPUT.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    joined = actual.merge(
        predicted,
        on=["sample_id", "review_key", "content_key"],
        suffixes=("_actual", "_predicted"),
    )
    mismatch = joined["manual_label"].astype(int).ne(
        joined["complaint_target_flag"].astype(int)
    )
    for dimension in DIMENSIONS:
        mismatch |= joined[f"{dimension}_flag_actual"].astype(int).ne(
            joined[f"{dimension}_flag_predicted"].astype(int)
        )
    errors = joined.loc[mismatch].copy()
    error_evidence = (
        evidence.loc[evidence["evidence_type"].eq("positive")]
        .groupby("review_key")["matched_pattern_id"]
        .agg(lambda values: " | ".join(sorted(set(values))))
        .rename("matched_pattern_ids")
    )
    errors = errors.merge(error_evidence, on="review_key", how="left")
    errors.to_csv(DEVELOPMENT_ERRORS_OUTPUT, index=False)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def run_full() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lexicon = load_lexicon(LEXICON_PATH)
    candidates = load_vader_candidates(ARCHIVE, expected_count=22_097)
    classified, evidence = classify_frame(candidates, _classifier())
    classified["lexicon_version"] = lexicon["lexicon_version"]
    coverage = coverage_summary(classified, lexicon["lexicon_version"])
    classified.to_csv(CANDIDATE_OUTPUT, index=False)
    evidence.to_csv(EVIDENCE_OUTPUT, index=False)
    coverage.to_csv(COVERAGE_OUTPUT, index=False)
    print(
        json.dumps(
            {
                "candidate_rows": len(classified),
                "evidence_rows": len(evidence),
                "complaint_target_rows": int(
                    classified["complaint_target_flag"].sum()
                ),
                "lexicon_version": lexicon["lexicon_version"],
            },
            indent=2,
        )
    )
    return classified, evidence, coverage


def prepare_holdout(sample_size: int, seed: int) -> pd.DataFrame:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not CANDIDATE_OUTPUT.exists():
        candidates, _, _ = run_full()
    else:
        candidates = pd.read_csv(
            CANDIDATE_OUTPUT,
            dtype={"review_key": "string", "content_key": "string"},
        )
    development = add_content_key(pd.read_csv(ANNOTATION_PATH))
    holdout = prepare_holdout_frame(
        candidates,
        development_content_keys=set(development["content_key"].astype(str)),
        sample_size=sample_size,
        seed=seed,
    )
    holdout.to_csv(HOLDOUT_OUTPUT, index=False)
    print(f"Wrote {len(holdout)} holdout rows to {HOLDOUT_OUTPUT}")
    return holdout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("development")
    subparsers.add_parser("full")
    holdout = subparsers.add_parser("prepare-holdout")
    holdout.add_argument("--sample-size", type=int, default=200)
    holdout.add_argument("--seed", type=int, default=20260803)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "development":
        run_development()
    elif args.mode == "full":
        run_full()
    else:
        prepare_holdout(args.sample_size, args.seed)


if __name__ == "__main__":
    main()
