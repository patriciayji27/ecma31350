# Figure manifest

## Main figures

- `cpi_inflation_actual_vs_nowcast.png`: actual headline CPI inflation against the selected nowcast series.
- `top3_nowcasts_2020_2022.png`: selected model predictions during the high-inflation COVID/post-COVID window.
- `fair_rolling_top_model_predictions.png`: rolling-window actual-versus-predicted comparison after the model is allowed to update through time.
- `gt_group_rmse_pre_covid.png`: Google Trends representation comparison in the stable pre-COVID period.
- `gt_group_rmse_covid_post_covid.png`: Google Trends representation comparison in the COVID/post-COVID period.
- `gt_value_add_pre_covid.png`: incremental RMSE contribution of Google Trends relative to the expanded macro benchmark before COVID.
- `gt_value_add_covid_post_covid.png`: incremental RMSE contribution of Google Trends relative to the expanded macro benchmark after COVID.
- `target_inflation_over_time.png`: one-month-ahead headline CPI inflation target used in the modeling exercise.

## Diagnostics

The `diagnostics/` folder keeps supporting plots for model construction and robustness: missingness, PCA, regularization, feature importance, Diebold-Mariano comparisons, residual behavior, and rolling RMSE. Use these when explaining the empirical design or robustness checks; keep the `main/` figures for the primary GitHub and presentation narrative.
