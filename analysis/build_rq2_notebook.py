from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
NOTEBOOK_PATH = HERE / "RQ2 Complaint Driver Distribution Analysis.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


cells = [
    markdown(
        """# RQ2 Complaint Driver Distribution Analysis

## tl;dr

- The frozen `v1.1` classifier identifies **1,969 auditable complaint-evidence reviews** among 22,097 VADER candidates. This is exploratory coverage, not hidden-dissatisfaction prevalence.
- Sensory (562; 28.5% of evidence cases) and Functional (540; 27.4%) are nearly tied, followed by Reactivity (471), Packaging (287), and Value (232).
- Most evidence cases are single-label (1,850; 94.0%). Sensory + Functional is the largest overlap, but it appears in only 38 reviews.
- Among reviews with known recommendation status, complaint evidence appears in 25.3% of non-recommended reviews versus 8.2% of recommended reviews (risk ratio 3.10). This is an association, not a causal effect.
"""
    ),
    markdown(
        """## Context & Methods

### Key assumptions

- Unit of analysis: one deduplicated VADER candidate review.
- Evidence cohort: `complaint_target_flag = 1` under the frozen `v1.1` rules.
- Composition uses 1,969 evidence cases as the denominator; coverage uses the relevant VADER-candidate segment as the denominator.
- Recommendation comparisons exclude 4,540 reviews with missing `is_recommended` rather than treating them as recommended.
- Brand rate rankings require at least 100 candidate reviews and 10 evidence reviews; product rate rankings require at least 30 and 5 respectively.
"""
    ),
    code(
        """from pathlib import Path
import json
import pandas as pd

HERE = Path.cwd()
OUTPUT = HERE / "rq2_outputs"
summary = json.loads((OUTPUT / "rq2_summary.json").read_text())
distribution = pd.read_csv(OUTPUT / "rq2_dimension_distribution.csv")
multilabel = pd.read_csv(OUTPUT / "rq2_multilabel_distribution.csv")
pairs = pd.read_csv(OUTPUT / "rq2_cooccurrence_pairs.csv")
skin = pd.read_csv(OUTPUT / "rq2_skin_type_rates.csv")
price = pd.read_csv(OUTPUT / "rq2_price_band_rates.csv")
recommendation = pd.read_csv(OUTPUT / "rq2_recommendation_rates.csv")
brands = pd.read_csv(OUTPUT / "rq2_brand_summary.csv")
products = pd.read_csv(OUTPUT / "rq2_product_summary.csv")
print(json.dumps(summary, indent=2))
"""
    ),
    markdown("""## Data

The input is the frozen candidate-level `complaint_driver_candidates_v1_1.csv`. The analysis script verifies 22,097 unique `review_key` and `content_key` values, binary flags, target-to-dimension reconciliation, and a uniform `v1.1` lexicon version before producing these outputs.
"""),
    code(
        """print("Dimension distribution")
print(distribution.to_string(index=False, formatters={
    "share_of_1969_evidence_cases": "{:.1%}".format,
    "coverage_of_22097_candidates": "{:.2%}".format,
}))
print("\\nMulti-label distribution")
print(multilabel.to_string(index=False, formatters={"share_of_evidence_cases": "{:.1%}".format}))
"""
    ),
    markdown("""## Results

### Sensory and Functional are nearly tied

![Dimension distribution](rq2_outputs/charts/rq2_dimension_distribution.png)

The percentage labels use the 1,969 evidence cases. Because reviews may receive multiple flags, these shares do not sum to 100%.
"""),
    code(
        """print("Top co-occurring pairs")
print(pairs.head(6).to_string(index=False, formatters={
    "share_of_evidence_cases": "{:.2%}".format,
    "jaccard_index": "{:.3f}".format,
}))
"""
    ),
    markdown("""### Multi-label overlap is present but limited

![Co-occurrence matrix](rq2_outputs/charts/rq2_cooccurrence_matrix.png)

Only 119 evidence cases carry more than one driver. Sensory + Functional is the largest pair (38 cases), supporting a plausible link between application experience and perceived efficacy while showing that most detected complaints remain dimension-specific.
"""),
    code(
        """skin_target = skin[skin["dimension"].eq("Any complaint driver")][
    ["segment", "candidate_reviews", "flagged_reviews", "candidate_coverage_rate", "candidate_coverage_ci_low", "candidate_coverage_ci_high"]
]
price_target = price[price["dimension"].eq("Any complaint driver")][
    ["segment", "candidate_reviews", "flagged_reviews", "candidate_coverage_rate", "candidate_coverage_ci_low", "candidate_coverage_ci_high"]
]
print("Skin-type complaint-evidence coverage")
print(skin_target.to_string(index=False, formatters={
    "candidate_coverage_rate": "{:.1%}".format,
    "candidate_coverage_ci_low": "{:.1%}".format,
    "candidate_coverage_ci_high": "{:.1%}".format,
}))
print("\\nPrice-band complaint-evidence coverage")
print(price_target.to_string(index=False, formatters={
    "candidate_coverage_rate": "{:.1%}".format,
    "candidate_coverage_ci_low": "{:.1%}".format,
    "candidate_coverage_ci_high": "{:.1%}".format,
}))
"""
    ),
    markdown("""### Price shows a clearer gradient than skin type

![Skin-type rates](rq2_outputs/charts/rq2_skin_type_dimension_rates.png)

Known skin types have relatively similar overall complaint-evidence coverage (8.0%–9.4%). Dry skin is highest at 9.4%, but the observed differences are modest and should not be framed as causal skin-type effects.

![Price-band rates](rq2_outputs/charts/rq2_price_band_dimension_rates.png)

Overall evidence coverage rises from 7.8% at USD 20 or below to 11.2% above USD 75. Value evidence rises particularly strongly with price, but price also correlates with brand and product mix, so this remains descriptive.
"""),
    code(
        """comparison = recommendation.drop_duplicates("dimension")[[
    "dimension", "not_recommended_rate", "recommended_rate", "percentage_point_difference", "risk_ratio", "risk_ratio_ci_low", "risk_ratio_ci_high"
]]
print(comparison.to_string(index=False, formatters={
    "not_recommended_rate": "{:.1%}".format,
    "recommended_rate": "{:.1%}".format,
    "percentage_point_difference": "{:+.1%}".format,
    "risk_ratio": "{:.2f}".format,
    "risk_ratio_ci_low": "{:.2f}".format,
    "risk_ratio_ci_high": "{:.2f}".format,
}))
"""
    ),
    markdown("""### Complaint evidence is concentrated among non-recommended reviews

![Recommendation rates](rq2_outputs/charts/rq2_recommendation_dimension_rates.png)

The association is strongest for Value and Functional evidence. The comparison uses only the 17,557 reviews with known recommendation status and does not establish that complaint drivers cause non-recommendation.
"""),
    code(
        """brand_rate = brands[brands["eligible_for_rate_ranking"]].nlargest(10, "evidence_coverage_rate")
brand_volume = brands.nlargest(10, "evidence_reviews")
product_rate = products[products["eligible_for_rate_ranking"]].nlargest(10, "evidence_coverage_rate")
print("Qualified brands with highest evidence coverage")
print(brand_rate[["brand_name", "candidate_reviews", "evidence_reviews", "evidence_coverage_rate"]].to_string(index=False, formatters={"evidence_coverage_rate": "{:.1%}".format}))
print("\\nBrands with largest evidence volume")
print(brand_volume[["brand_name", "candidate_reviews", "evidence_reviews", "evidence_coverage_rate"]].to_string(index=False, formatters={"evidence_coverage_rate": "{:.1%}".format}))
print("\\nQualified products with highest evidence coverage")
print(product_rate[["product_name", "brand_name", "candidate_reviews", "evidence_reviews", "evidence_coverage_rate"]].to_string(index=False, formatters={"evidence_coverage_rate": "{:.1%}".format}))
"""
    ),
    markdown("""## Takeaways

1. Treat the 1,969 records as an auditable evidence asset for RQ2, not as a prevalence estimate.
2. Sensory and Functional form the clearest top tier in detected evidence; Reactivity is substantial but lower.
3. Complaint evidence is about three times as common among non-recommended reviews, providing business validation for the taxonomy.
4. Price segmentation reveals a clearer monotonic pattern than skin type, especially for Value evidence.
5. Brand and product rankings must retain support thresholds and show both volume and rate; neither alone is sufficient.

The next analytical step is Model A, where the five complaint flags can be tested jointly with rating, VADER sentiment, skin type, price, brand/product, and review controls against `is_recommended = 0`.
"""),
]


def execute_cells(notebook: dict) -> None:
    namespace: dict = {"__name__": "__main__"}
    execution_count = 0
    original_cwd = Path.cwd()
    try:
        import os
        os.chdir(HERE)
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            execution_count += 1
            source = "".join(cell["source"])
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                exec(compile(source, f"<notebook-cell-{execution_count}>", "exec"), namespace)
            cell["execution_count"] = execution_count
            output = buffer.getvalue()
            if output:
                cell["outputs"] = [{"name": "stdout", "output_type": "stream", "text": output.splitlines(keepends=True)}]
    finally:
        os.chdir(original_cwd)


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
execute_cells(notebook)
NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote and executed {NOTEBOOK_PATH}")
