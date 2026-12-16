from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


HERE = Path(__file__).resolve().parent
INPUT_PATH = HERE / "complaint_driver_outputs" / "complaint_driver_candidates_v1_1.csv"
OUTPUT_DIR = HERE / "model_a_outputs"
CHART_DIR = OUTPUT_DIR / "charts"
MODEL_DIR = OUTPUT_DIR / "models"

RANDOM_STATE = 20260804
TEST_SIZE = 0.20
BRAND_MIN_TRAIN = 50
PRODUCT_MIN_TRAIN = 30
CV_N_JOBS = 1  # macOS workspace sandbox does not permit joblib process semaphores.
DIMENSIONS = ["reactivity", "sensory", "functional", "packaging", "value"]
DRIVER_COLUMNS = [f"{dimension}_flag" for dimension in DIMENSIONS]
RAW_FEATURE_COLUMNS = [
    "rating",
    "vader_compound",
    "skin_type",
    "price_usd",
    "brand_name",
    "product_id",
    "product_name",
    "review_text",
    "review_title",
    "helpfulness",
    *DRIVER_COLUMNS,
]

BLUE = "#356A8A"
GOLD = "#C4923B"
ORANGE = "#D97833"
INK = "#263238"
GRID = "#D9DEE2"


class ModelAFeatureBuilder(BaseEstimator, TransformerMixin):
    """Fit training-only category thresholds and construct Model A features."""

    def __init__(self, brand_min_count: int = BRAND_MIN_TRAIN, product_min_count: int = PRODUCT_MIN_TRAIN):
        self.brand_min_count = brand_min_count
        self.product_min_count = product_min_count

    def fit(self, X: pd.DataFrame, y=None):
        brand_counts = X["brand_name"].fillna("Unknown").astype(str).value_counts()
        product_counts = X["product_id"].fillna("Unknown").astype(str).value_counts()
        self.frequent_brands_ = set(brand_counts.loc[brand_counts.ge(self.brand_min_count)].index)
        self.frequent_products_ = set(product_counts.loc[product_counts.ge(self.product_min_count)].index)
        self.brand_training_counts_ = brand_counts.to_dict()
        self.product_training_counts_ = product_counts.to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "frequent_brands_"):
            raise ValueError("ModelAFeatureBuilder must be fitted before transform")
        frame = X.copy()
        brand = frame["brand_name"].fillna("Unknown").astype(str)
        product = frame["product_id"].fillna("Unknown").astype(str)
        frame["brand_grouped"] = brand.where(brand.isin(self.frequent_brands_), "Other_brand")
        frame["product_grouped"] = product.where(product.isin(self.frequent_products_), "Other_product")
        frame["skin_type_grouped"] = frame["skin_type"].fillna("Unknown").astype(str)
        frame["log_price_usd"] = np.log1p(pd.to_numeric(frame["price_usd"], errors="coerce").clip(lower=0))
        review_text = frame["review_text"].fillna("").astype(str)
        review_title = frame["review_title"].fillna("").astype(str)
        combined = (review_title.str.strip() + " " + review_text.str.strip()).str.strip()
        frame["review_length_words"] = combined.str.findall(r"\b\w+\b").str.len().astype(float)
        frame["log_review_length_words"] = np.log1p(frame["review_length_words"])
        return frame


NUMERIC_COLUMNS = [
    "rating",
    "vader_compound",
    "log_price_usd",
    "log_review_length_words",
    "helpfulness",
    *DRIVER_COLUMNS,
]
CATEGORICAL_COLUMNS = ["skin_type_grouped", "brand_grouped", "product_grouped"]


def load_model_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    data = pd.read_csv(INPUT_PATH, dtype={"review_key": "string", "content_key": "string", "product_id": "string"})
    if len(data) != 22_097 or data["review_key"].duplicated().any() or data["content_key"].duplicated().any():
        raise ValueError("Frozen candidate input does not have the expected 22,097-review unique grain")
    if not data["lexicon_version"].eq("v1.1").all():
        raise ValueError("Model A requires the frozen v1.1 complaint flags")
    model_data = data.loc[data["is_recommended"].notna()].copy()
    if not model_data["is_recommended"].isin([0.0, 1.0]).all():
        raise ValueError("is_recommended must be binary when present")
    outcome = model_data["is_recommended"].eq(0).astype(int).rename("non_recommendation")
    features = model_data[RAW_FEATURE_COLUMNS].copy()
    return features, outcome, data


def make_preprocessor(scale_numeric: bool) -> Pipeline:
    numeric_steps = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    column_transformer = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=True,
    )
    return Pipeline([
        ("feature_builder", ModelAFeatureBuilder()),
        ("columns", column_transformer),
    ])


def make_pipeline(model, scale_numeric: bool = False) -> Pipeline:
    return Pipeline([
        ("preprocess", make_preprocessor(scale_numeric=scale_numeric)),
        ("model", model),
    ])


def optimal_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    if len(thresholds) == 0:
        return 0.5
    return float(thresholds[int(np.nanargmax(f1))])


def bootstrap_interval(y_true: np.ndarray, probabilities: np.ndarray, metric, iterations: int = 500) -> tuple[float, float]:
    random = np.random.default_rng(RANDOM_STATE)
    values = []
    indices = np.arange(len(y_true))
    for _ in range(iterations):
        sample = random.choice(indices, size=len(indices), replace=True)
        sampled_y = y_true[sample]
        if np.unique(sampled_y).size < 2:
            continue
        values.append(metric(sampled_y, probabilities[sample]))
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def evaluate_model(name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float) -> tuple[dict, pd.DataFrame]:
    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()
    pr_auc = average_precision_score(y_test, probability)
    roc_auc = roc_auc_score(y_test, probability)
    pr_low, pr_high = bootstrap_interval(y_test.to_numpy(), probability, average_precision_score)
    roc_low, roc_high = bootstrap_interval(y_test.to_numpy(), probability, roc_auc_score)
    metrics = {
        "model": name,
        "test_rows": len(y_test),
        "test_positives": int(y_test.sum()),
        "prevalence": float(y_test.mean()),
        "threshold": threshold,
        "pr_auc": pr_auc,
        "pr_auc_ci_low": pr_low,
        "pr_auc_ci_high": pr_high,
        "roc_auc": roc_auc,
        "roc_auc_ci_low": roc_low,
        "roc_auc_ci_high": roc_high,
        "precision": precision_score(y_test, prediction, zero_division=0),
        "recall": recall_score(y_test, prediction, zero_division=0),
        "f1": f1_score(y_test, prediction, zero_division=0),
        "brier_score": brier_score_loss(y_test, probability),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    predictions = pd.DataFrame({
        "actual_non_recommendation": y_test.to_numpy(),
        "predicted_probability": probability,
        "predicted_class": prediction,
    }, index=y_test.index)
    return metrics, predictions


def selection_bias_summary(all_data: pd.DataFrame) -> pd.DataFrame:
    data = all_data.copy()
    data["recommendation_observed"] = np.where(data["is_recommended"].notna(), "Included", "Excluded_missing_outcome")
    data["review_length_words"] = (
        data["review_title"].fillna("").astype(str).str.cat(data["review_text"].fillna("").astype(str), sep=" ")
        .str.findall(r"\b\w+\b").str.len()
    )
    rows = []
    for group_name, group in data.groupby("recommendation_observed"):
        rows.append({
            "sample": group_name,
            "reviews": len(group),
            "share_of_candidates": len(group) / len(data),
            "rating_mean": group["rating"].mean(),
            "vader_compound_mean": group["vader_compound"].mean(),
            "price_median": group["price_usd"].median(),
            "review_length_median": group["review_length_words"].median(),
            "helpfulness_missing_rate": group["helpfulness"].isna().mean(),
            "skin_type_missing_rate": group["skin_type"].isna().mean(),
            "complaint_evidence_rate": group["complaint_target_flag"].mean(),
        })
    return pd.DataFrame(rows)


def transformed_feature_names(fitted_pipeline: Pipeline) -> np.ndarray:
    columns = fitted_pipeline.named_steps["preprocess"].named_steps["columns"]
    return columns.get_feature_names_out()


def positive_class_shap_values(fitted_pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preprocessor = fitted_pipeline.named_steps["preprocess"]
    model = fitted_pipeline.named_steps["model"]
    transformed = preprocessor.transform(X)
    if hasattr(transformed, "toarray"):
        transformed_dense = transformed.toarray()
    else:
        transformed_dense = np.asarray(transformed)
    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(transformed_dense))
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    elif shap_values.ndim == 2:
        pass
    elif isinstance(shap_values, list):
        shap_values = np.asarray(shap_values[1])
    else:
        raise ValueError(f"Unexpected SHAP value shape: {shap_values.shape}")
    return shap_values, transformed_dense, transformed_feature_names(fitted_pipeline)


def grouped_shap_importance(shap_values: np.ndarray, feature_names: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    def group_name(feature: str) -> str:
        clean = feature.replace("numeric__", "").replace("categorical__", "")
        for dimension in DIMENSIONS:
            if clean == f"{dimension}_flag":
                return dimension.title()
        if clean.startswith("brand_grouped_"):
            return "Brand"
        if clean.startswith("product_grouped_"):
            return "Product"
        if clean.startswith("skin_type_grouped_"):
            return "Skin type"
        if clean.startswith("missingindicator_"):
            return "Missingness indicators"
        return {
            "rating": "Rating",
            "vader_compound": "VADER compound",
            "log_price_usd": "Price (log)",
            "log_review_length_words": "Review length (log)",
            "helpfulness": "Helpfulness",
        }.get(clean, clean)

    raw = pd.DataFrame({
        "transformed_feature": feature_names,
        "mean_abs_shap": np.mean(np.abs(shap_values), axis=0),
        "mean_signed_shap": np.mean(shap_values, axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    raw["feature_group"] = raw["transformed_feature"].map(group_name)
    groups = np.asarray([group_name(feature) for feature in feature_names])
    grouped_rows = []
    for group in pd.unique(groups):
        group_contribution = shap_values[:, groups == group].sum(axis=1)
        grouped_rows.append({
            "feature_group": group,
            "mean_abs_shap": float(np.mean(np.abs(group_contribution))),
            "mean_signed_shap": float(np.mean(group_contribution)),
            "transformed_features": int(np.sum(groups == group)),
        })
    grouped = pd.DataFrame(grouped_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return grouped, raw


def save_charts(metrics: pd.DataFrame, predictions: dict[str, pd.DataFrame], grouped_shap: pd.DataFrame, raw_shap: pd.DataFrame, tree_pipeline: Pipeline) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": INK, "text.color": INK})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, frame in predictions.items():
        precision, recall, _ = precision_recall_curve(frame["actual_non_recommendation"], frame["predicted_probability"])
        axes[0].plot(recall, precision, label=f"{name} (AP={average_precision_score(frame['actual_non_recommendation'], frame['predicted_probability']):.3f})")
        fpr, tpr, _ = roc_curve(frame["actual_non_recommendation"], frame["predicted_probability"])
        axes[1].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(frame['actual_non_recommendation'], frame['predicted_probability']):.3f})")
    prevalence = next(iter(predictions.values()))["actual_non_recommendation"].mean()
    axes[0].axhline(prevalence, color=INK, linestyle="--", linewidth=1, label=f"Prevalence={prevalence:.3f}")
    axes[0].set(title="Precision–recall curves", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axes[1].plot([0, 1], [0, 1], color=INK, linestyle="--", linewidth=1)
    axes[1].set(title="ROC curves", xlabel="False-positive rate", ylabel="True-positive rate", xlim=(0, 1), ylim=(0, 1))
    for ax in axes:
        ax.grid(color=GRID, linewidth=0.6)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "model_a_performance_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    plot_data = grouped_shap.head(15).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    bars = ax.barh(plot_data["feature_group"], plot_data["mean_abs_shap"], color=BLUE, edgecolor=INK, linewidth=0.6)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set_title("Model A grouped SHAP importance", loc="left", weight="bold")
    ax.set_xlabel("Mean absolute SHAP value on test set")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "model_a_grouped_shap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    driver_names = [dimension.title() for dimension in DIMENSIONS]
    drivers = grouped_shap.loc[grouped_shap["feature_group"].isin(driver_names)].sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.barh(drivers["feature_group"], drivers["mean_abs_shap"], color=GOLD, edgecolor=INK, linewidth=0.6)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set_title("Complaint-driver SHAP importance", loc="left", weight="bold")
    ax.set_xlabel("Mean absolute SHAP value on test set")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "model_a_driver_shap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    model = tree_pipeline.named_steps["model"]
    feature_names = transformed_feature_names(tree_pipeline)
    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(model, feature_names=feature_names, class_names=["Recommended", "Not recommended"], filled=True, rounded=True, max_depth=3, fontsize=7, ax=ax)
    ax.set_title("Model A decision tree (first four levels)", weight="bold")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "model_a_tree_top_levels.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    CHART_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    print("[Model A] loading data", flush=True)
    X, y, all_data = load_model_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    split = pd.DataFrame({
        "row_index": X.index,
        "split": np.where(X.index.isin(X_test.index), "test", "train"),
        "non_recommendation": y,
    })
    split.to_csv(OUTPUT_DIR / "model_a_split_assignments.csv", index=False)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("[Model A] fitting dummy baseline", flush=True)
    dummy = make_pipeline(DummyClassifier(strategy="prior"))
    dummy.fit(X_train, y_train)
    dummy_threshold = 0.5

    print("[Model A] fitting main logistic regression and OOF threshold", flush=True)
    logistic = make_pipeline(LogisticRegression(class_weight="balanced", max_iter=3000, solver="liblinear"), scale_numeric=True)
    logistic.fit(X_train, y_train)
    logistic_oof = cross_val_predict(clone(logistic), X_train, y_train, cv=cv, method="predict_proba", n_jobs=CV_N_JOBS)[:, 1]
    logistic_threshold = optimal_f1_threshold(y_train, logistic_oof)

    print("[Model A] tuning decision tree", flush=True)
    tree = make_pipeline(
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    )
    grid = {
        "model__max_depth": [3, 4, 6, 8],
        "model__min_samples_leaf": [25, 50],
    }
    search = GridSearchCV(tree, grid, scoring="average_precision", cv=cv, n_jobs=CV_N_JOBS, refit=True, return_train_score=True)
    search.fit(X_train, y_train)
    best_tree = search.best_estimator_
    tree_oof = cross_val_predict(clone(best_tree), X_train, y_train, cv=cv, method="predict_proba", n_jobs=CV_N_JOBS)[:, 1]
    tree_threshold = optimal_f1_threshold(y_train, tree_oof)

    print("[Model A] evaluating holdout", flush=True)
    metric_rows = []
    prediction_outputs = {}
    for name, fitted, threshold in [
        ("Dummy prior", dummy, dummy_threshold),
        ("Logistic Regression (main)", logistic, logistic_threshold),
        ("Decision Tree (comparison)", best_tree, tree_threshold),
    ]:
        metrics, predictions = evaluate_model(name, fitted, X_test, y_test, threshold)
        metric_rows.append(metrics)
        prediction_outputs[name] = predictions
        predictions.assign(row_index=predictions.index).to_csv(
            OUTPUT_DIR / f"model_a_{name.lower().replace(' ', '_')}_test_predictions.csv", index=False
        )

    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(OUTPUT_DIR / "model_a_test_metrics.csv", index=False)
    pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(OUTPUT_DIR / "model_a_tree_cv_results.csv", index=False)

    fitted_builder = best_tree.named_steps["preprocess"].named_steps["feature_builder"]
    encoding_summary = {
        "brand_min_training_reviews": BRAND_MIN_TRAIN,
        "product_min_training_reviews": PRODUCT_MIN_TRAIN,
        "frequent_brand_categories": len(fitted_builder.frequent_brands_),
        "frequent_product_categories": len(fitted_builder.frequent_products_),
        "frequent_brands": sorted(fitted_builder.frequent_brands_),
        "frequent_products": sorted(fitted_builder.frequent_products_),
    }
    (OUTPUT_DIR / "model_a_encoding_summary.json").write_text(json.dumps(encoding_summary, indent=2), encoding="utf-8")

    print("[Model A] computing SHAP", flush=True)
    shap_values, transformed_test, feature_names = positive_class_shap_values(best_tree, X_test)
    grouped_shap, raw_shap = grouped_shap_importance(shap_values, feature_names)
    grouped_shap.to_csv(OUTPUT_DIR / "model_a_grouped_shap_importance.csv", index=False)
    raw_shap.to_csv(OUTPUT_DIR / "model_a_transformed_feature_shap_importance.csv", index=False)

    selection = selection_bias_summary(all_data)
    selection.to_csv(OUTPUT_DIR / "model_a_selection_bias_summary.csv", index=False)

    model = best_tree.named_steps["model"]
    model_summary = {
        "outcome": "is_recommended = 0",
        "candidate_population": len(all_data),
        "model_sample": len(X),
        "excluded_missing_outcome": int(all_data["is_recommended"].isna().sum()),
        "non_recommendation_cases": int(y.sum()),
        "non_recommendation_prevalence": float(y.mean()),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "primary_metric": "average precision (PR-AUC)",
        "threshold_selection": "maximum F1 from out-of-fold training predictions",
        "best_cv_average_precision": float(search.best_score_),
        "bounded_tuning_grid": grid,
        "best_tree_parameters": search.best_params_,
        "tree_depth": int(model.get_depth()),
        "tree_leaves": int(model.get_n_leaves()),
        "tree_nodes": int(model.tree_.node_count),
        "transformed_features": len(feature_names),
        "brand_threshold": BRAND_MIN_TRAIN,
        "product_threshold": PRODUCT_MIN_TRAIN,
        "main_model": "Class-weighted Logistic Regression",
        "comparison_model": "Class-weighted Decision Tree",
        "test_metrics": {row["model"]: row for row in metric_rows},
        "top_tree_grouped_shap": grouped_shap.head(15).to_dict(orient="records"),
        "interpretation_boundary": "Predictive associations within VADER candidates with known recommendation status; not causal effects.",
    }
    (OUTPUT_DIR / "model_a_summary.json").write_text(json.dumps(model_summary, indent=2), encoding="utf-8")
    print("[Model A] saving models and charts", flush=True)
    joblib.dump(best_tree, MODEL_DIR / "model_a_decision_tree_comparison.joblib")
    joblib.dump(logistic, MODEL_DIR / "model_a_logistic_regression.joblib")
    save_charts(metrics_frame, prediction_outputs, grouped_shap, raw_shap, best_tree)
    print(json.dumps(model_summary, indent=2))


if __name__ == "__main__":
    main()
