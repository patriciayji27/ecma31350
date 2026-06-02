# Cleanup log

This cleaned branch keeps the project organized around the final research question in the report: whether Google Trends adds incremental information for one-month-ahead U.S. headline CPI inflation nowcasting beyond FRED-MD macro predictors.

## Removed from the original ZIP

- macOS metadata: `__MACOSX/` and `.DS_Store` files.
- Duplicate `(1)` PNG/CSV copies from repeated local and Colab exports.
- Obsolete exploratory scripts that were superseded by the CPI-inflation nowcasting pipeline.
- Separate pre-COVID and post-COVID scripts that duplicated most of the same logic. These were consolidated into `src/inflation_nowcasting.py` with `--preset pre_covid` and `--preset post_covid`.
- Uncurated sample-series plots and intermediate Colab artifacts that were not used for the final research narrative.

## Preserved/reorganized

- FRED-MD monthly vintages under `data/raw/fred_md_vintages/`.
- Google Trends category files under `data/raw/google_trends/`.
- Curated fixed-split and rolling-window result tables under `reports/results/`.
- Presentation-ready and diagnostic figures under `reports/figures/`.
- The final report under `reports/ECMA31050_Research_Report.pdf` so the repository writing has a grounded reference.
- The original presentation deck under `presentation/`.

## Writing revisions

The repository README and figure descriptions were rewritten to match the report's actual framing:

- target: one-month-ahead headline CPI inflation, not a generic inflation model;
- benchmark: naive persistence as the binding null;
- central design: information-set ladder from AR to macro-only to macro + Google Trends;
- central result: Google Trends helps in stable/adaptive regimes but fixed pre-COVID training fails post-COVID;
- limitation: results are predictive and regime-dependent, not causal.

## Validation performed

- Removed Python bytecode and cache folders from the deliverable.
- Compiled `src/inflation_nowcasting.py` with `python -m py_compile`.
- Ran pre-COVID and post-COVID smoke tests using `--no_rolling --estimators OLS,RidgeCV`.
- Rebuilt `FILE_INVENTORY.csv` after documentation changes.
- Re-scanned the cleaned repository for duplicate nontrivial files.
