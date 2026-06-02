# Beyond FRED: Does Google Search Add Information for U.S. Inflation Nowcasting?

This repository contains the code, data, result tables, and figures for an ECON 31050 project on whether Google Trends adds predictive information for one-month-ahead U.S. headline CPI inflation nowcasting beyond standard macroeconomic predictors.

The empirical question is intentionally narrow: given the lag in official CPI releases, can search behavior provide useful real-time information that is not already captured by FRED-MD macro variables? The project evaluates that question out of sample, using naive inflation persistence as the main benchmark.

## Research question

We forecast one-month-ahead U.S. headline CPI inflation, defined from the seasonally adjusted CPI-U series `CPIAUCSL` as monthly log inflation. The target is:

```text
pi_t = 100 * (log(P_t) - log(P_{t-1}))
```

The core prediction problem is:

```text
E[pi_{t+1} | X_t]
```

The main comparison is between macro-only information sets and the same macro information sets augmented with Google Trends. The interpretation is incremental: Google Trends is useful only if it improves out-of-sample forecasts relative to the corresponding macro baseline and naive persistence.

## Main finding

The results are regime-dependent.

In the pre-COVID period, models combining macro variables with Google Trends improve substantially on naive persistence. The strongest reported fixed-split result is Random Forest with expanded macro predictors plus Google Trends category indexes: RMSE 0.142 versus 0.193 for naive persistence, corresponding to an out-of-sample R-squared of 0.456.

In the post-COVID fixed-split exercise, models trained only through December 2019 fail to generalize. Naive persistence is the best-performing model in the 2020-2023 evaluation window, with RMSE 0.331. Macro-only and Google-Trends-augmented models perform worse under that fixed split.

Rolling-window and later fixed-split specifications partially restore performance once the training sample includes observations from the relevant inflation regime. In the main post-COVID 60-month rolling-window result, expanded macro plus Google Trends PCA estimated with Elastic Net achieves RMSE 0.295 versus 0.331 for naive persistence.

The conclusion is not that Google Trends always improves inflation nowcasting. The more defensible conclusion is that search data can contain useful real-time information, but its value depends on whether the training window includes the inflation regime being forecast.

## Information sets

The repository follows the information-set ladder used in the report:

| Information set | Contents | Dimension |
|---|---:|---:|
| AR inflation only | `pi_t`, `pi_{t-1}`, `pi_{t-2}`, `pi_{t-3}` | 4 |
| Simple macro | current inflation + consumption, unemployment, industrial production | 4 |
| Expanded macro | current inflation + simple macro + federal funds rate, oil price, housing starts | 7 |
| Expanded macro + GT categories | expanded macro + Google Trends category indexes | 15 |
| Expanded macro + GT PCA | expanded macro + 5 Google Trends principal components | 12 |
| Expanded macro + GT keywords | expanded macro + standardized keyword-level Google Trends series | 71 |

Google Trends features are used in three forms because the search data are noisy and correlated. Category indexes provide interpretable attention measures; PCA factors summarize common search-attention movements; keyword-level specifications preserve granular variation for regularized and nonlinear estimators.

## Estimators and evaluation

The pipeline compares:

- naive persistence: `pi_hat_{t+1} = pi_t`;
- AR(4) inflation-only OLS;
- OLS where the design matrix is low-dimensional and well-conditioned;
- Ridge, Lasso, and Elastic Net with time-series cross-validation;
- Random Forest and Gradient Boosting tree models.

Preprocessing is fit on the training sample only and then applied to the test sample. Linear methods use median imputation and standardization. Tree methods use median imputation without standardization. Google Trends standardization, category construction, and PCA are also estimated using training data only.

The main metrics are RMSE, MAE, and out-of-sample R-squared relative to naive persistence:

```text
R2_OOS = 1 - sum((pi_{t+1} - pi_hat_{t+1})^2) / sum((pi_{t+1} - pi_t)^2)
```

## Repository structure

```text
.
├── src/
│   └── inflation_nowcasting.py          # unified preset-driven modeling pipeline
├── data/
│   └── raw/
│       ├── fred_md_vintages/            # FRED-MD monthly vintages used by the pipeline
│       └── google_trends/               # Google Trends category CSVs
├── reports/
│   ├── ECMA31050_Research_Report.pdf    # final written report used for the repository narrative
│   ├── figures/
│   │   ├── main/                        # figures most relevant for presentation/GitHub
│   │   └── diagnostics/                 # supporting diagnostics and robustness plots
│   └── results/                         # curated model-comparison tables and predictions
├── presentation/
│   └── ECMA_nowcasting_presentation.pptx
├── requirements.txt
└── Makefile
```

## Run

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the main specifications:

```bash
make run-pre
make run-post
```

For a quicker smoke run without rolling-window robustness:

```bash
make run-post-fast
```

Equivalent direct commands:

```bash
python src/inflation_nowcasting.py --preset pre_covid
python src/inflation_nowcasting.py --preset post_covid
python src/inflation_nowcasting.py --preset post_covid --no_rolling --estimators OLS,RidgeCV
```

## Outputs to inspect first

For a compact review of the project, start with:

- `reports/ECMA31050_Research_Report.pdf`
- `reports/results/static_pre_covid/model_comparison_results.csv`
- `reports/results/static_full_sample/model_comparison_results.csv`
- `reports/results/fair_rolling_window/fair_rolling_window_summary_by_model_period.csv`
- `reports/figures/main/cpi_inflation_actual_vs_nowcast.png`
- `reports/figures/main/gt_value_add_pre_covid.png`
- `reports/figures/main/gt_value_add_covid_post_covid.png`
- `reports/figures/main/fair_rolling_top_model_predictions.png`

## Interpretation limits

The analysis is predictive, not structural. Better RMSE or positive out-of-sample R-squared indicates forecasting value, not a causal mechanism. The sample is also small because the data are monthly, especially after splitting the evaluation into pre-COVID and post-COVID windows. Post-COVID results should be interpreted as evidence of regime instability/concept drift rather than as a permanent statement about the value of Google Trends.

The repository keeps the raw data needed to rerun the cleaned pipeline and removes working-folder clutter, duplicated artifacts, and obsolete scripts.
