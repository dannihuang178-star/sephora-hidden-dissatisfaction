from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "raw"  # place the Kaggle CSVs here (see data/README.md)
OUTPUT = Path(__file__).resolve().parent / "vader_preliminary_outputs"
CHUNK_SIZE = 25_000
TEXT_COLUMNS = ["review_title", "review_text"]
USE_COLUMNS = [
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


def safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(ARCHIVE / "reviews_*.csv")))
    if not files:
        raise FileNotFoundError(f"No review shards found under {ARCHIVE}")

    analyzer = SentimentIntensityAnalyzer()
    frames: list[pd.DataFrame] = []
    file_rows: dict[str, int] = {}

    for file_path in files:
        shard_rows = 0
        for chunk in pd.read_csv(
            file_path,
            usecols=USE_COLUMNS,
            chunksize=CHUNK_SIZE,
            dtype={"author_id": "string", "product_id": "string"},
        ):
            shard_rows += len(chunk)
            title = chunk["review_title"].fillna("").astype(str).str.strip()
            body = chunk["review_text"].fillna("").astype(str).str.strip()
            combined = (title + ". " + body).str.strip(". ")

            chunk["analysis_text"] = combined
            chunk["review_length"] = combined.str.len()
            chunk["vader_compound"] = [
                analyzer.polarity_scores(text)["compound"] if text else pd.NA
                for text in combined
            ]
            chunk["hidden_dissatisfaction"] = (
                chunk["rating"].ge(4) & chunk["vader_compound"].lt(-0.05)
            )
            frames.append(chunk)
        file_rows[Path(file_path).name] = shard_rows
        print(f"Scored {Path(file_path).name}: {shard_rows:,} rows", flush=True)

    data = pd.concat(frames, ignore_index=True)
    total_rows = len(data)
    valid_text = data["analysis_text"].ne("")
    valid_rating = data["rating"].isin([1, 2, 3, 4, 5])
    analysable = valid_text & valid_rating & data["vader_compound"].notna()
    high_rating = analysable & data["rating"].ge(4)
    hidden = analysable & data["hidden_dissatisfaction"]
    recommendation_known = data["is_recommended"].isin([0, 1])

    duplicate_key = [
        "author_id",
        "product_id",
        "submission_time",
        "review_text",
        "rating",
    ]
    exact_duplicate_rows = int(data.duplicated(subset=duplicate_key, keep=False).sum())
    extra_duplicate_rows = int(data.duplicated(subset=duplicate_key, keep="first").sum())

    cross_product_duplicate_key = [
        "author_id",
        "submission_time",
        "review_text",
        "rating",
    ]
    cross_product_duplicate_rows = int(
        data.duplicated(subset=cross_product_duplicate_key, keep=False).sum()
    )
    cross_product_extra_rows = int(
        data.duplicated(subset=cross_product_duplicate_key, keep="first").sum()
    )
    unique_review_data = data.drop_duplicates(
        subset=cross_product_duplicate_key, keep="first"
    ).copy()
    unique_valid_text = unique_review_data["analysis_text"].ne("")
    unique_valid_rating = unique_review_data["rating"].isin([1, 2, 3, 4, 5])
    unique_analysable = (
        unique_valid_text
        & unique_valid_rating
        & unique_review_data["vader_compound"].notna()
    )
    unique_high_rating = unique_analysable & unique_review_data["rating"].ge(4)
    unique_hidden = unique_analysable & unique_review_data["hidden_dissatisfaction"]

    summary = {
        "source_files": file_rows,
        "definition": "rating >= 4 AND VADER compound < -0.05",
        "text_input": "review_title + review_text",
        "total_rows": total_rows,
        "valid_nonempty_text_rows": int(valid_text.sum()),
        "valid_rating_rows": int(valid_rating.sum()),
        "analysable_rows": int(analysable.sum()),
        "high_rating_analysable_rows": int(high_rating.sum()),
        "hidden_dissatisfaction_rows": int(hidden.sum()),
        "hidden_rate_all_analysable": safe_rate(int(hidden.sum()), int(analysable.sum())),
        "hidden_rate_within_high_rating": safe_rate(int(hidden.sum()), int(high_rating.sum())),
        "deduplicated_unique_review_rows": len(unique_review_data),
        "deduplicated_analysable_rows": int(unique_analysable.sum()),
        "deduplicated_high_rating_rows": int(unique_high_rating.sum()),
        "deduplicated_hidden_dissatisfaction_rows": int(unique_hidden.sum()),
        "deduplicated_hidden_rate_all_analysable": safe_rate(
            int(unique_hidden.sum()), int(unique_analysable.sum())
        ),
        "deduplicated_hidden_rate_within_high_rating": safe_rate(
            int(unique_hidden.sum()), int(unique_high_rating.sum())
        ),
        "is_recommended_known_rows": int(recommendation_known.sum()),
        "is_recommended_missing_or_invalid_rows": int((~recommendation_known).sum()),
        "exact_duplicate_rows_including_first": exact_duplicate_rows,
        "extra_duplicate_rows_after_first": extra_duplicate_rows,
        "cross_product_duplicate_rows_including_first": cross_product_duplicate_rows,
        "cross_product_extra_rows_after_first": cross_product_extra_rows,
    }

    rating_summary = (
        unique_review_data.loc[unique_analysable]
        .groupby("rating", dropna=False)
        .agg(
            reviews=("rating", "size"),
            negative_vader=("vader_compound", lambda s: int((s < -0.05).sum())),
            median_vader=("vader_compound", "median"),
            mean_vader=("vader_compound", "mean"),
        )
        .reset_index()
    )
    rating_summary["negative_vader_rate"] = (
        rating_summary["negative_vader"] / rating_summary["reviews"]
    )

    recommendation_summary = (
        unique_review_data.loc[
            unique_analysable & unique_review_data["is_recommended"].isin([0, 1])
        ]
        .assign(
            recommendation_label=lambda x: x["is_recommended"].map(
                {0.0: "Not recommended", 1.0: "Recommended"}
            )
        )
        .groupby("recommendation_label", dropna=False)
        .agg(
            reviews=("rating", "size"),
            high_rating_reviews=("rating", lambda s: int((s >= 4).sum())),
            hidden_dissatisfaction=("hidden_dissatisfaction", "sum"),
        )
        .reset_index()
    )
    recommendation_summary["hidden_rate"] = (
        recommendation_summary["hidden_dissatisfaction"]
        / recommendation_summary["reviews"]
    )
    recommendation_summary["hidden_rate_within_high_rating"] = (
        recommendation_summary["hidden_dissatisfaction"]
        / recommendation_summary["high_rating_reviews"]
    )

    def segment_summary(column: str, minimum_reviews: int = 100) -> pd.DataFrame:
        subset = unique_review_data.loc[unique_analysable].copy()
        subset[column] = subset[column].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
        result = (
            subset.groupby(column, dropna=False)
            .agg(
                reviews=("rating", "size"),
                high_rating_reviews=("rating", lambda s: int((s >= 4).sum())),
                hidden_dissatisfaction=("hidden_dissatisfaction", "sum"),
            )
            .reset_index()
        )
        result["hidden_rate_all"] = result["hidden_dissatisfaction"] / result["reviews"]
        result["hidden_rate_high_rating"] = (
            result["hidden_dissatisfaction"] / result["high_rating_reviews"].replace(0, pd.NA)
        )
        return result.loc[result["reviews"] >= minimum_reviews].sort_values(
            ["hidden_rate_high_rating", "hidden_dissatisfaction"], ascending=False
        )

    skin_summary = segment_summary("skin_type", minimum_reviews=100)
    brand_summary = segment_summary("brand_name", minimum_reviews=1_000)
    product_summary = segment_summary("product_name", minimum_reviews=500)

    sample_columns = [
        "rating",
        "vader_compound",
        "is_recommended",
        "skin_type",
        "brand_name",
        "product_name",
        "review_title",
        "review_text",
    ]
    hidden_sample = unique_review_data.loc[unique_hidden, sample_columns].sample(
        n=min(200, int(unique_hidden.sum())), random_state=42
    )

    with (OUTPUT / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    rating_summary.to_csv(OUTPUT / "by_rating.csv", index=False)
    recommendation_summary.to_csv(OUTPUT / "by_recommendation.csv", index=False)
    skin_summary.to_csv(OUTPUT / "by_skin_type.csv", index=False)
    brand_summary.to_csv(OUTPUT / "by_brand_min_1000.csv", index=False)
    product_summary.to_csv(OUTPUT / "by_product_min_500.csv", index=False)
    hidden_sample.to_csv(OUTPUT / "hidden_dissatisfaction_sample_200.csv", index=False)

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
