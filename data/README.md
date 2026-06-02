# Data

This folder contains the raw inputs used by the cleaned nowcasting pipeline.

- `raw/fred_md_vintages/`: FRED-MD monthly vintages. FRED-MD provides the standard macroeconomic benchmark panel and transformation codes used in empirical macro forecasting.
- `raw/google_trends/`: Google Trends category files. Trends values are relative search-interest indexes rather than raw search volumes, so the analysis standardizes keyword series using training-window moments and avoids direct comparisons of raw levels across separately downloaded groups.

The target is one-month-ahead headline CPI inflation constructed from `CPIAUCSL` as monthly log inflation. The CPI level itself is excluded from the predictor set because the target is derived from it.

The pipeline is designed to avoid leakage: imputation, scaling, Google Trends category construction, and PCA are fit on training data only and then applied to the evaluation window.
