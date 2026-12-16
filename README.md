# Hidden Dissatisfaction in Skincare E-Commerce

**Detecting complaint evidence behind high ratings in 970K deduplicated Sephora skincare reviews (1.09M raw)**

Master's thesis project · Strategic Information Systems Management · Department of Computer and Systems Sciences (DSV), Stockholm University · Autumn 2026

📄 *The full thesis is not publicly published. It is available on request.*

> Star ratings compress a multi-dimensional product experience (texture, efficacy, skin reaction, packaging, value) into one number. This project asks what a 4- or 5-star review can still be complaining about, how often that happens, and whether that hidden friction helps predict a customer's explicit refusal to recommend the product.

---

## TL;DR

| Step | What I did | Key result |
|---|---|---|
| **1. Diagnostic screening** | Deduplicated 1,094,411 raw rows to **970,145** analysable reviews; scored them with VADER; flagged `rating ≥ 4 AND compound < −0.05` | **22,097** candidates (**2.8 %** of 797,973 high-rating reviews). A manual audit of 200 found 22.5 % precision, so the flag is a screening rule and not a label. |
| **2. Complaint-driver classifier** | Rule-based, sentence-level, multi-label classifier (complaint-target gate + 5-dimension lexicon), developed, then validated on two blind hold-outs | Hold-out precision **0.69** (95 % CI 0.50–0.83), recall 0.36. Built for precision, not coverage. |
| **3. RQ2: what friction is hidden** | Distribution, co-occurrence and segment rates across Sensory, Functional, Reactivity, Packaging and Value | 1,969 evidence cases; Sensory (29 %) and Functional (27 %) lead. Non-recommenders show **3.1×** the evidence coverage of recommenders (25.3 % vs 8.2 %). |
| **4. RQ3: Model A** | Class-weighted logistic regression (main) vs decision tree vs dummy, predicting `is_recommended = 0`; SHAP attribution; sensitivity analysis | Test PR-AUC **0.166** vs 0.032 baseline (**5.2×** lift), ROC-AUC 0.868. Rating dominates; Functional and Reactivity are the strongest complaint signals. |
| **5. Decision support** | 4-page Power BI dashboard: overview, complaint drivers, product audit queue, method and validity | [`dashboard/`](dashboard/) |

## Figures

| | |
|---|---|
| ![Dimension distribution](figures/rq2_dimension_distribution.png) | ![Recommendation rates](figures/rq2_recommendation_dimension_rates.png) |
| *Detected complaint evidence by dimension* | *Evidence coverage: recommended vs not recommended* |
| ![Co-occurrence](figures/rq2_cooccurrence_matrix.png) | ![Skin type](figures/rq2_skin_type_dimension_rates.png) |
| *Multi-label co-occurrence* | *Coverage by skin type* |
| ![Performance curves](figures/model_a_performance_curves.png) | ![Grouped SHAP](figures/model_a_logistic_grouped_shap.png) |
| *Model A: PR and ROC curves on the held-out test set* | *Model A: grouped SHAP importance (logistic regression)* |

More figures are in [`figures/`](figures/).

## Method overview

```
Kaggle Sephora reviews (1,094,411 raw rows)
        │  deduplicate → 970,145 analysable reviews
        │  VADER on title + text
        ▼
Diagnostic candidates: rating ≥ 4 & compound < −0.05   (22,097, deduplicated)
        │  manual audit n=200 → precision 0.225
        ▼
Complaint-target gate  ──►  5-dimension multi-label lexicon (v1 → v1.1, frozen)
        │  blind hold-out validation (n=200)
        ▼
1,969 complaint-evidence cases ──► RQ2 descriptive analysis (Wilson CIs)
        │
        ▼
Model A: P(non-recommendation | rating, VADER, drivers, skin type, price, brand/product, length, helpfulness)
        │  grouped train/test split, class weighting, SHAP, sensitivity grid
        ▼
Power BI decision-support dashboard
```

Design choices worth noting:

- **Screening is not ground truth.** The rating-sentiment flag is treated as a candidate filter. It is never used as a target label, which keeps target leakage out of Model A.
- **Precision over recall.** The classifier is tuned to be trustworthy when it fires, because its output feeds a product audit queue. Coverage rates are reported as lower bounds, not prevalence.
- **Frozen before validation.** Lexicon v1.1 was frozen before the second blind hold-out, and the errors were analysed in an error taxonomy.
- **Interpretable by design.** Logistic regression is the main model and the decision tree is a comparison. SHAP is read as predictive attribution, not as causal effect.

## Repository layout

```
analysis/
  complaint_driver/              # classifier package: lexicon, sentence context, gate, evaluation, I/O
  complaint_driver_lexicon_v1*.json
  run_preliminary_vader.py       # step 1: VADER screening over the raw review shards
  create_manual_annotation_workfile.py  # step 1b: 200-review manual audit workfile
  run_complaint_driver_pipeline.py      # step 2: classify candidates, dev/hold-out evaluation
  rq2_dimension_analysis.py      # step 3: RQ2 tables and charts
  model_a_nonrecommendation.py   # step 4: Model A training, evaluation, SHAP
  model_a_sensitivity.py         # step 4b: sensitivity grid
  build_*_notebook.py            # regenerate the notebooks below
  tests/                         # unittest suite (82 tests)
notebooks/
  01_rq2_complaint_driver_distribution.ipynb
  02_model_a_non_recommendation.ipynb
results/                         # aggregated outputs only (no review text)
figures/                         # all charts used in the thesis
dashboard/                       # Power BI export (PDF), DAX measures, theme
data/README.md                   # how to obtain the dataset
```

## Reproducing

```bash
pip install -r requirements.txt
# download the dataset into data/raw/ (see data/README.md)
cd analysis
python run_preliminary_vader.py
python run_complaint_driver_pipeline.py
python rq2_dimension_analysis.py
python model_a_nonrecommendation.py
python model_a_sensitivity.py
python -m unittest discover -s tests -t .
```

The notebooks read from `results/`, so they open without the raw data.

## Data

This project uses the public [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) dataset on Kaggle. The raw data, and any intermediate files that contain review text, are **not** redistributed here. See [`data/README.md`](data/README.md).

## Limitations

- The VADER screening rule has low precision (22.5 %), so candidate rates describe the rule's output, not verified dissatisfaction prevalence.
- The lexicon has modest recall (0.36 on the hold-out), so evidence coverage is a conservative lower bound.
- Model A covers only reviews with an observed recommendation status. Associations are not causal effects.

## Author

Danni Huang · MSc in Strategic Information Systems Management, Stockholm University
