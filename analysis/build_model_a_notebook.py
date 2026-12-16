from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
NOTEBOOK_PATH = HERE / "Model A Non-recommendation.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


cells = [
    markdown("""# Model A: Predicting Non-recommendation

## tl;dr

- The model sample contains **17,557** VADER candidates with known recommendation status; **561 (3.20%)** are non-recommendations.
- On the untouched 20% holdout, the main Logistic Regression reaches PR-AUC **0.166** and ROC-AUC **0.868**; the comparison Decision Tree reaches PR-AUC **0.131**.
- Rating dominates main-model linear SHAP. Functional is the largest complaint dimension, but it remains much smaller than Rating.
- These are predictive associations within the selected candidate sample, not causal effects or prevalence estimates.
"""),
    markdown("""## Methods

Brand categories require 50 training reviews and products require 30; rarer or unseen levels are grouped into `Other`. Category retention is learned separately inside training folds. The main model is class-weighted Logistic Regression; a class-weighted Decision Tree is retained for comparison. Test labels are not used for category selection, tuning, or threshold selection.
"""),
    code("""from pathlib import Path
import json
import pandas as pd

HERE = Path.cwd()
OUTPUT = HERE / "model_a_outputs"
summary = json.loads((OUTPUT / "model_a_summary.json").read_text())
metrics = pd.read_csv(OUTPUT / "model_a_test_metrics.csv")
shap_grouped = pd.read_csv(OUTPUT / "model_a_grouped_shap_importance.csv")
sensitivity = pd.read_csv(OUTPUT / "model_a_sensitivity_results.csv")
logistic_shap = pd.read_csv(OUTPUT / "model_a_logistic_grouped_shap_importance.csv")
selection = pd.read_csv(OUTPUT / "model_a_selection_bias_summary.csv")
encoding = json.loads((OUTPUT / "model_a_encoding_summary.json").read_text())
print({k: summary[k] for k in ["candidate_population", "model_sample", "excluded_missing_outcome", "non_recommendation_cases", "non_recommendation_prevalence", "train_rows", "test_rows"]})
print("Selected tree:", summary["best_tree_parameters"])
print("Retained categories:", encoding["frequent_brand_categories"], "brands and", encoding["frequent_product_categories"], "products")
"""),
    markdown("""## Holdout performance

![PR and ROC curves](model_a_outputs/charts/model_a_performance_curves.png)

PR-AUC is the primary metric because positive prevalence is only 3.2%. Threshold-dependent metrics use a threshold chosen from out-of-fold training predictions.
"""),
    code("""columns = ["model", "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "precision", "recall", "f1", "brier_score"]
print(metrics[columns].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
"""),
    markdown("""## Main-model global SHAP

![Logistic grouped SHAP](model_a_outputs/charts/model_a_logistic_grouped_shap.png)

The grouped categorical contributions are combined within each review before their mean absolute value is calculated, preventing high-cardinality brand and product groups from being inflated merely by having more dummy columns.

The comparison TreeSHAP remains available as a secondary nonlinear interpretation. Zero TreeSHAP means only that the fitted tree did not select a variable for a split.
"""),
    code("""print(logistic_shap[["feature_group", "mean_abs_shap", "mean_signed_shap", "transformed_features"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
"""),
    markdown("""## Sensitivity checks

![Sensitivity PR-AUC](model_a_outputs/charts/model_a_sensitivity_pr_auc.png)

The fixed main specification is not replaced by the best sensitivity result. These checks test whether the interpretation changes under reasonable alternatives.
"""),
    code("""print(sensitivity[["specification", "pr_auc", "roc_auc", "pr_auc_difference_from_main"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
"""),
    markdown("""## Sample restriction

`is_recommended` is missing for 4,540 candidates. Included and excluded reviews are therefore compared rather than silently treating missing outcomes as recommendation.
"""),
    code("""print(selection.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
"""),
    markdown("""## Takeaways

1. Model A predicts non-recommendation substantially above a prevalence-only baseline.
2. Logistic Regression is the main model; the Decision Tree is a comparison model.
3. Rating absorbs the largest predictive contribution. Removing Rating reduces PR-AUC from 0.166 to 0.106.
4. Removing all complaint flags reduces PR-AUC to 0.135, showing limited but observable collective predictive information.
5. The taxonomy's primary contribution remains content-level diagnosis: it explains what dissatisfaction concerns, while Model A predicts explicit non-recommendation.
"""),
]


def execute_cells(notebook: dict) -> None:
    namespace: dict = {"__name__": "__main__"}
    original_cwd = Path.cwd()
    try:
        os.chdir(HERE)
        count = 0
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            count += 1
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                exec(compile("".join(cell["source"]), f"<notebook-cell-{count}>", "exec"), namespace)
            cell["execution_count"] = count
            output = buffer.getvalue()
            if output:
                cell["outputs"] = [{"name": "stdout", "output_type": "stream", "text": output.splitlines(keepends=True)}]
    finally:
        os.chdir(original_cwd)


notebook = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
execute_cells(notebook)
NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote and executed {NOTEBOOK_PATH}")
