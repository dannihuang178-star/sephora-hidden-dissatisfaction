# Data

The raw data is **not** included in this repository.

1. Download the **Sephora Products and Skincare Reviews** dataset from Kaggle:
   https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews
2. Put the CSV files in `data/raw/`:

```
data/raw/
  product_info.csv
  reviews_0-250.csv
  reviews_250-500.csv
  reviews_500-750.csv
  reviews_750-1250.csv
  reviews_1250-end.csv
```

The analysis scripts write their row-level intermediate outputs (which contain review text) to folders under `analysis/`. Those folders are git-ignored. Only aggregated results are committed, in `results/`.
