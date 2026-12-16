from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
INPUT_PATH = HERE / "complaint_driver_outputs" / "complaint_driver_candidates_v1_1.csv"
OUTPUT_DIR = HERE / "rq2_outputs"
CHART_DIR = OUTPUT_DIR / "charts"

DIMENSIONS = ["reactivity", "sensory", "functional", "packaging", "value"]
DISPLAY = {
    "reactivity": "Reactivity",
    "sensory": "Sensory",
    "functional": "Functional",
    "packaging": "Packaging",
    "value": "Value",
    "complaint_target": "Any complaint driver",
}
PRICE_BINS = [-np.inf, 20, 40, 75, np.inf]
PRICE_LABELS = ["<=20", "20-40", "40-75", ">75"]
BLUE = "#356A8A"
GOLD = "#C4923B"
INK = "#263238"
GRID = "#D9DEE2"


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return (float("nan"), float("nan"))
    proportion = successes / total
    denominator = 1 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return centre - margin, centre + margin


def load_data() -> pd.DataFrame:
    data = pd.read_csv(INPUT_PATH, dtype={"review_key": "string", "content_key": "string"})
    expected = {
        "review_key", "content_key", "complaint_target_flag", "multi_label_count",
        "skin_type", "price_usd", "brand_name", "product_name", "product_id",
        "is_recommended", *(f"{dimension}_flag" for dimension in DIMENSIONS),
    }
    missing = expected.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(data) != 22_097:
        raise ValueError(f"Expected 22,097 candidates, found {len(data):,}")
    if data["review_key"].duplicated().any() or data["content_key"].duplicated().any():
        raise ValueError("Candidate data must contain one unique review per row")
    if not data["lexicon_version"].eq("v1.1").all():
        raise ValueError("RQ2 input must use only frozen lexicon version v1.1")
    flag_columns = ["complaint_target_flag", *(f"{dimension}_flag" for dimension in DIMENSIONS)]
    for column in flag_columns:
        if not data[column].isin([0, 1]).all():
            raise ValueError(f"{column} must be binary")
    recomputed_target = data[[f"{dimension}_flag" for dimension in DIMENSIONS]].max(axis=1)
    if not recomputed_target.equals(data["complaint_target_flag"]):
        raise ValueError("Complaint-target flag does not reconcile to dimension flags")
    data["skin_type_analysis"] = data["skin_type"].fillna("Unknown")
    data["price_band"] = pd.cut(
        data["price_usd"], bins=PRICE_BINS, labels=PRICE_LABELS, include_lowest=True
    ).astype("string").fillna("Unknown")
    data["recommendation_group"] = data["is_recommended"].map({0.0: "Not recommended", 1.0: "Recommended"}).fillna("Unknown")
    return data


def dimension_distribution(data: pd.DataFrame) -> pd.DataFrame:
    evidence_total = int(data["complaint_target_flag"].sum())
    rows = []
    for dimension in DIMENSIONS:
        count = int(data[f"{dimension}_flag"].sum())
        rows.append({
            "dimension": DISPLAY[dimension],
            "flagged_reviews": count,
            "share_of_1969_evidence_cases": count / evidence_total,
            "coverage_of_22097_candidates": count / len(data),
        })
    return pd.DataFrame(rows).sort_values("flagged_reviews", ascending=False).reset_index(drop=True)


def multilabel_outputs(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    evidence = data.loc[data["complaint_target_flag"].eq(1)].copy()
    distribution = (
        evidence["multi_label_count"].value_counts().sort_index().rename_axis("driver_count")
        .reset_index(name="reviews")
    )
    distribution["share_of_evidence_cases"] = distribution["reviews"] / len(evidence)

    matrix = pd.DataFrame(index=[DISPLAY[d] for d in DIMENSIONS], columns=[DISPLAY[d] for d in DIMENSIONS], dtype=int)
    for left in DIMENSIONS:
        for right in DIMENSIONS:
            matrix.loc[DISPLAY[left], DISPLAY[right]] = int(
                (evidence[f"{left}_flag"].eq(1) & evidence[f"{right}_flag"].eq(1)).sum()
            )
    matrix.index.name = "dimension"

    pair_rows = []
    for left, right in combinations(DIMENSIONS, 2):
        left_count = int(evidence[f"{left}_flag"].sum())
        right_count = int(evidence[f"{right}_flag"].sum())
        overlap = int((evidence[f"{left}_flag"].eq(1) & evidence[f"{right}_flag"].eq(1)).sum())
        union = left_count + right_count - overlap
        pair_rows.append({
            "dimension_1": DISPLAY[left],
            "dimension_2": DISPLAY[right],
            "cooccurring_reviews": overlap,
            "share_of_evidence_cases": overlap / len(evidence),
            "jaccard_index": overlap / union if union else np.nan,
        })
    pairs = pd.DataFrame(pair_rows).sort_values("cooccurring_reviews", ascending=False).reset_index(drop=True)
    return distribution, matrix, pairs


def segment_rates(data: pd.DataFrame, column: str, order: list[str] | None = None) -> pd.DataFrame:
    rows = []
    grouped = data.groupby(column, dropna=False, observed=True)
    evidence_total = int(data["complaint_target_flag"].sum())
    for segment, group in grouped:
        segment_evidence = int(group["complaint_target_flag"].sum())
        for dimension in ["complaint_target", *DIMENSIONS]:
            flag = "complaint_target_flag" if dimension == "complaint_target" else f"{dimension}_flag"
            count = int(group[flag].sum())
            low, high = wilson_interval(count, len(group))
            rows.append({
                "segment": str(segment),
                "dimension": DISPLAY[dimension],
                "candidate_reviews": len(group),
                "segment_evidence_reviews": segment_evidence,
                "flagged_reviews": count,
                "candidate_coverage_rate": count / len(group),
                "candidate_coverage_ci_low": low,
                "candidate_coverage_ci_high": high,
                "within_segment_evidence_share": count / segment_evidence if segment_evidence else np.nan,
                "share_of_all_evidence_cases": count / evidence_total,
            })
    result = pd.DataFrame(rows)
    if order:
        result["segment"] = pd.Categorical(result["segment"], categories=order, ordered=True)
        result = result.sort_values(["segment", "dimension"]).reset_index(drop=True)
        result["segment"] = result["segment"].astype("string")
    return result


def recommendation_analysis(data: pd.DataFrame) -> pd.DataFrame:
    known = data.loc[data["recommendation_group"].ne("Unknown")].copy()
    output = segment_rates(known, "recommendation_group", ["Not recommended", "Recommended"])
    not_recommended = known.loc[known["recommendation_group"].eq("Not recommended")]
    recommended = known.loc[known["recommendation_group"].eq("Recommended")]
    comparisons = []
    for dimension in ["complaint_target", *DIMENSIONS]:
        flag = "complaint_target_flag" if dimension == "complaint_target" else f"{dimension}_flag"
        events_not = int(not_recommended[flag].sum())
        events_yes = int(recommended[flag].sum())
        risk_not = not_recommended[flag].mean()
        risk_yes = recommended[flag].mean()
        risk_ratio = risk_not / risk_yes if risk_yes else np.nan
        if events_not and events_yes:
            log_se = math.sqrt(
                1 / events_not - 1 / len(not_recommended)
                + 1 / events_yes - 1 / len(recommended)
            )
            risk_ratio_low = math.exp(math.log(risk_ratio) - 1.959963984540054 * log_se)
            risk_ratio_high = math.exp(math.log(risk_ratio) + 1.959963984540054 * log_se)
        else:
            risk_ratio_low = np.nan
            risk_ratio_high = np.nan
        comparisons.append({
            "dimension": DISPLAY[dimension],
            "not_recommended_rate": risk_not,
            "recommended_rate": risk_yes,
            "percentage_point_difference": risk_not - risk_yes,
            "risk_ratio": risk_ratio,
            "risk_ratio_ci_low": risk_ratio_low,
            "risk_ratio_ci_high": risk_ratio_high,
            "known_recommendation_reviews": len(known),
            "missing_recommendation_reviews": int(data["is_recommended"].isna().sum()),
        })
    comparison_frame = pd.DataFrame(comparisons)
    return output.merge(comparison_frame, on="dimension", how="left")


def entity_summary(data: pd.DataFrame, keys: list[str], minimum_candidates: int, minimum_evidence: int) -> pd.DataFrame:
    grouped = data.groupby(keys, dropna=False).agg(
        candidate_reviews=("review_key", "size"),
        evidence_reviews=("complaint_target_flag", "sum"),
        reactivity=("reactivity_flag", "sum"),
        sensory=("sensory_flag", "sum"),
        functional=("functional_flag", "sum"),
        packaging=("packaging_flag", "sum"),
        value=("value_flag", "sum"),
    ).reset_index()
    grouped["evidence_coverage_rate"] = grouped["evidence_reviews"] / grouped["candidate_reviews"]
    grouped["eligible_for_rate_ranking"] = (
        grouped["candidate_reviews"].ge(minimum_candidates)
        & grouped["evidence_reviews"].ge(minimum_evidence)
    )
    return grouped


def save_charts(
    distribution: pd.DataFrame,
    cooccurrence: pd.DataFrame,
    skin: pd.DataFrame,
    price: pd.DataFrame,
    recommendation: pd.DataFrame,
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": INK, "text.color": INK})

    plot_data = distribution.sort_values("flagged_reviews")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(plot_data["dimension"], plot_data["flagged_reviews"], color=BLUE, edgecolor=INK, linewidth=0.7)
    ax.bar_label(bars, labels=[f"{v:,}  ({s:.1%})" for v, s in zip(plot_data["flagged_reviews"], plot_data["share_of_1969_evidence_cases"])], padding=4)
    ax.set_title("Complaint-driver evidence by dimension", loc="left", weight="bold")
    ax.set_xlabel("Flagged reviews; percentage labels use 1,969 evidence cases")
    ax.set_xlim(0, plot_data["flagged_reviews"].max() * 1.25)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "rq2_dimension_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 6.1))
    image = ax.imshow(cooccurrence.values.astype(float), cmap="Blues")
    ax.set_xticks(range(len(cooccurrence.columns)), cooccurrence.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(cooccurrence.index)), cooccurrence.index)
    for row in range(len(cooccurrence.index)):
        for column in range(len(cooccurrence.columns)):
            value = int(cooccurrence.iloc[row, column])
            ax.text(column, row, f"{value:,}", ha="center", va="center", color="white" if value > 280 else INK)
    ax.set_title("Complaint-driver co-occurrence matrix", loc="left", weight="bold")
    fig.colorbar(image, ax=ax, shrink=0.75, label="Reviews")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "rq2_cooccurrence_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    def heatmap(table: pd.DataFrame, name: str, title: str, segments: list[str]) -> None:
        subset = table.loc[table["dimension"].isin([DISPLAY[d] for d in DIMENSIONS])].copy()
        pivot = subset.pivot(index="segment", columns="dimension", values="candidate_coverage_rate")
        pivot = pivot.reindex(index=segments, columns=[DISPLAY[d] for d in DIMENSIONS])
        fig, ax = plt.subplots(figsize=(8.5, max(3.7, len(segments) * 0.7 + 1.4)))
        image = ax.imshow(pivot.values * 100, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        for row in range(len(pivot.index)):
            for column in range(len(pivot.columns)):
                value = pivot.iloc[row, column] * 100
                ax.text(column, row, f"{value:.1f}%", ha="center", va="center", color=INK)
        ax.set_title(title, loc="left", weight="bold")
        fig.colorbar(image, ax=ax, shrink=0.75, label="Coverage of VADER candidates (%)")
        fig.tight_layout()
        fig.savefig(CHART_DIR / name, dpi=180, bbox_inches="tight")
        plt.close(fig)

    heatmap(skin, "rq2_skin_type_dimension_rates.png", "Dimension coverage by skin type", ["combination", "dry", "normal", "oily", "Unknown"])
    heatmap(price, "rq2_price_band_dimension_rates.png", "Dimension coverage by price band", PRICE_LABELS)

    subset = recommendation.loc[recommendation["dimension"].isin([DISPLAY[d] for d in DIMENSIONS])].copy()
    pivot = subset.pivot(index="dimension", columns="segment", values="candidate_coverage_rate").reindex([DISPLAY[d] for d in DIMENSIONS])
    x = np.arange(len(pivot.index))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    left = ax.bar(x - width / 2, pivot["Not recommended"] * 100, width, label="Not recommended", color=GOLD, edgecolor=INK, linewidth=0.6)
    right = ax.bar(x + width / 2, pivot["Recommended"] * 100, width, label="Recommended", color=BLUE, edgecolor=INK, linewidth=0.6)
    ax.bar_label(left, fmt="%.1f%%", padding=2, fontsize=8)
    ax.bar_label(right, fmt="%.1f%%", padding=2, fontsize=8)
    ax.set_xticks(x, pivot.index)
    ax.set_ylabel("Coverage among reviews with known recommendation (%)")
    ax.set_title("Complaint-driver evidence by recommendation status", loc="left", weight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "rq2_recommendation_dimension_rates.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    CHART_DIR.mkdir(exist_ok=True)
    data = load_data()
    evidence = data.loc[data["complaint_target_flag"].eq(1)]

    distribution = dimension_distribution(data)
    multilabel, cooccurrence, pairs = multilabel_outputs(data)
    skin = segment_rates(data, "skin_type_analysis", ["combination", "dry", "normal", "oily", "Unknown"])
    price = segment_rates(data, "price_band", PRICE_LABELS)
    recommendation = recommendation_analysis(data)
    brands = entity_summary(data, ["brand_name"], minimum_candidates=100, minimum_evidence=10)
    products = entity_summary(data, ["product_id", "product_name", "brand_name"], minimum_candidates=30, minimum_evidence=5)

    outputs = {
        "rq2_dimension_distribution.csv": distribution,
        "rq2_multilabel_distribution.csv": multilabel,
        "rq2_cooccurrence_matrix.csv": cooccurrence.reset_index(),
        "rq2_cooccurrence_pairs.csv": pairs,
        "rq2_skin_type_rates.csv": skin,
        "rq2_price_band_rates.csv": price,
        "rq2_recommendation_rates.csv": recommendation,
        "rq2_brand_summary.csv": brands,
        "rq2_product_summary.csv": products,
        "rq2_brand_top_evidence.csv": brands.sort_values(["evidence_reviews", "candidate_reviews"], ascending=False).head(20),
        "rq2_brand_high_coverage.csv": brands.loc[brands["eligible_for_rate_ranking"]].sort_values("evidence_coverage_rate", ascending=False).head(20),
        "rq2_product_top_evidence.csv": products.sort_values(["evidence_reviews", "candidate_reviews"], ascending=False).head(20),
        "rq2_product_high_coverage.csv": products.loc[products["eligible_for_rate_ranking"]].sort_values("evidence_coverage_rate", ascending=False).head(20),
    }
    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    target_not = recommendation.loc[
        recommendation["segment"].eq("Not recommended") & recommendation["dimension"].eq("Any complaint driver")
    ].iloc[0]
    summary = {
        "source": str(INPUT_PATH.relative_to(HERE)),
        "lexicon_version": "v1.1-frozen",
        "candidate_reviews": len(data),
        "evidence_reviews": len(evidence),
        "evidence_coverage_rate": len(evidence) / len(data),
        "driver_occurrences": int(data[[f"{dimension}_flag" for dimension in DIMENSIONS]].sum().sum()),
        "multi_label_reviews": int(evidence["multi_label_count"].gt(1).sum()),
        "dimension_counts": {row["dimension"]: int(row["flagged_reviews"]) for _, row in distribution.iterrows()},
        "known_recommendation_reviews": int(data["is_recommended"].notna().sum()),
        "missing_recommendation_reviews": int(data["is_recommended"].isna().sum()),
        "not_recommended_target_coverage": float(target_not["candidate_coverage_rate"]),
        "target_risk_ratio_not_vs_recommended": float(target_not["risk_ratio"]),
        "skin_type_missing_reviews": int(data["skin_type"].isna().sum()),
        "price_missing_reviews": int(data["price_usd"].isna().sum()),
        "brand_rate_ranking_threshold": {"candidate_reviews": 100, "evidence_reviews": 10},
        "product_rate_ranking_threshold": {"candidate_reviews": 30, "evidence_reviews": 5},
        "interpretation_boundary": "Detected evidence distribution, not hidden-dissatisfaction prevalence.",
    }
    (OUTPUT_DIR / "rq2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_charts(distribution, cooccurrence, skin, price, recommendation)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
