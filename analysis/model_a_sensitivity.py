from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import model_a_nonrecommendation as base


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "model_a_outputs"
CHARTS = OUTPUT / "charts"
MODELS = OUTPUT / "models"


def make_logistic(brand_min: int, product_min: int, include_rating: bool = True, include_drivers: bool = True, c: float = 1.0) -> Pipeline:
    numeric = [
        "rating", "vader_compound", "log_price_usd", "log_review_length_words", "helpfulness", *base.DRIVER_COLUMNS
    ]
    if not include_rating:
        numeric.remove("rating")
    if not include_drivers:
        numeric = [column for column in numeric if column not in base.DRIVER_COLUMNS]
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, base.CATEGORICAL_COLUMNS),
    ], sparse_threshold=0.3, verbose_feature_names_out=True)
    preprocess = Pipeline([
        ("feature_builder", base.ModelAFeatureBuilder(brand_min_count=brand_min, product_min_count=product_min)),
        ("columns", columns),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("model", LogisticRegression(class_weight="balanced", C=c, max_iter=3000, solver="liblinear")),
    ])


def evaluate_specification(name: str, model: Pipeline, X_train, y_train, X_test, y_test, cv) -> tuple[dict, Pipeline]:
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    threshold = base.optimal_f1_threshold(y_train, oof)
    model.fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]
    prediction = probability >= threshold
    return {
        "specification": name,
        "brand_min_train": model.named_steps["preprocess"].named_steps["feature_builder"].brand_min_count,
        "product_min_train": model.named_steps["preprocess"].named_steps["feature_builder"].product_min_count,
        "include_rating": "numeric__rating" in set(model.named_steps["preprocess"].named_steps["columns"].get_feature_names_out()),
        "include_complaint_flags": any(name.endswith("_flag") for name in model.named_steps["preprocess"].named_steps["columns"].get_feature_names_out()),
        "C": model.named_steps["model"].C,
        "threshold": threshold,
        "pr_auc": average_precision_score(y_test, probability),
        "roc_auc": roc_auc_score(y_test, probability),
        "precision": float(np.sum(prediction & y_test.to_numpy()) / max(np.sum(prediction), 1)),
        "recall": float(np.sum(prediction & y_test.to_numpy()) / y_test.sum()),
        "predicted_positive_rate": float(np.mean(prediction)),
    }, model


def linear_shap_importance(model: Pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    preprocess = model.named_steps["preprocess"]
    transformed_train = preprocess.transform(X_train)
    transformed_test = preprocess.transform(X_test)
    train_mean = np.asarray(transformed_train.mean(axis=0)).ravel()
    test_dense = transformed_test.toarray() if hasattr(transformed_test, "toarray") else np.asarray(transformed_test)
    contributions = (test_dense - train_mean) * model.named_steps["model"].coef_[0]
    feature_names = preprocess.named_steps["columns"].get_feature_names_out()
    return base.grouped_shap_importance(contributions, feature_names)


def main() -> None:
    print("[Sensitivity] loading frozen sample", flush=True)
    X, y, _ = base.load_model_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=base.TEST_SIZE, stratify=y, random_state=base.RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=base.RANDOM_STATE)
    specifications = [
        ("Main logistic (50/30)", make_logistic(50, 30)),
        ("Lower category thresholds (25/15)", make_logistic(25, 15)),
        ("Higher category thresholds (100/50)", make_logistic(100, 50)),
        ("Without rating", make_logistic(50, 30, include_rating=False)),
        ("Stronger regularization (C=0.1)", make_logistic(50, 30, c=0.1)),
        ("Weaker regularization (C=10)", make_logistic(50, 30, c=10.0)),
        ("Without complaint flags", make_logistic(50, 30, include_drivers=False)),
    ]
    rows = []
    fitted_main = None
    for name, model in specifications:
        print(f"[Sensitivity] {name}", flush=True)
        row, fitted = evaluate_specification(name, model, X_train, y_train, X_test, y_test, cv)
        rows.append(row)
        if name.startswith("Main logistic"):
            fitted_main = fitted

    results = pd.DataFrame(rows)
    main_pr = results.loc[results["specification"].eq("Main logistic (50/30)"), "pr_auc"].iloc[0]
    results["pr_auc_difference_from_main"] = results["pr_auc"] - main_pr
    results.to_csv(OUTPUT / "model_a_sensitivity_results.csv", index=False)

    grouped, raw = linear_shap_importance(fitted_main, X_train, X_test)
    grouped.to_csv(OUTPUT / "model_a_logistic_grouped_shap_importance.csv", index=False)
    raw.to_csv(OUTPUT / "model_a_logistic_transformed_feature_shap_importance.csv", index=False)
    joblib.dump(fitted_main, MODELS / "model_a_logistic_regression.joblib")

    plot = results.sort_values("pr_auc")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(plot["specification"], plot["pr_auc"], color=base.BLUE, edgecolor=base.INK, linewidth=0.6)
    ax.axvline(y_test.mean(), color=base.INK, linestyle="--", linewidth=1, label=f"Prevalence = {y_test.mean():.3f}")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set(title="Model A logistic sensitivity checks", xlabel="Holdout PR-AUC")
    ax.grid(axis="x", color=base.GRID, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(CHARTS / "model_a_sensitivity_pr_auc.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    shap_plot = grouped.head(14).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    bars = ax.barh(shap_plot["feature_group"], shap_plot["mean_abs_shap"], color=base.ORANGE, edgecolor=base.INK, linewidth=0.6)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set(title="Main Logistic Regression grouped SHAP", xlabel="Mean absolute linear SHAP contribution")
    ax.grid(axis="x", color=base.GRID, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(CHARTS / "model_a_logistic_grouped_shap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "main_model": "Class-weighted Logistic Regression",
        "comparison_model": "Class-weighted Decision Tree",
        "fixed_holdout": True,
        "random_state": base.RANDOM_STATE,
        "sensitivity_specifications": rows,
        "top_logistic_grouped_shap": grouped.head(14).to_dict(orient="records"),
        "interpretation_boundary": "Sensitivity checks use the frozen split and are robustness diagnostics, not a second tuning stage.",
    }
    (OUTPUT / "model_a_sensitivity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(results.to_string(index=False), flush=True)
    print(grouped.head(14).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
