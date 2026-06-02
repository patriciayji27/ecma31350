#!/usr/bin/env python3
"""
One-month-ahead U.S. headline CPI inflation nowcasting pipeline.

The script compares naive persistence, AR inflation lags, FRED-MD macro
information sets, and Google-Trends-augmented information sets. It is organized
around the paper's incremental question: whether Google search attention adds
out-of-sample predictive information beyond standard macro predictors, and
whether that value changes across pre-COVID and post-COVID regimes.

Examples
--------
python src/inflation_nowcasting.py --preset pre_covid
python src/inflation_nowcasting.py --preset post_covid
python src/inflation_nowcasting.py --preset post_covid --no_rolling
"""


import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# ============================================================
# Utility functions
# ============================================================

def clean_name(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s)
    return s.strip("_")


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def oos_r2(y_true, y_pred, y_benchmark):
    den = np.sum((y_true - y_benchmark) ** 2)
    return np.nan if den == 0 else float(1 - np.sum((y_true - y_pred) ** 2) / den)


# ============================================================
# FRED-MD loading and transformation
# ============================================================

def choose_fred_vintage(fred_dir: Path, max_vintage: str | None = None) -> Path:
    files = sorted(fred_dir.glob("20??-??.csv"))
    if not files:
        raise FileNotFoundError(f"No FRED-MD vintage CSVs found in {fred_dir}")

    if max_vintage is not None:
        eligible = [p for p in files if p.stem <= max_vintage]
        if eligible:
            files = eligible
        else:
            print(f"Warning: no vintages <= {max_vintage}; using latest available instead.")

    return max(files, key=lambda p: p.stem)


def read_fred_md(path: Path):
    raw = pd.read_csv(path)

    if "sasdate" not in raw.columns:
        raise ValueError("Expected a FRED-MD-style file with a 'sasdate' column.")

    transform_codes = raw.iloc[0].drop(labels=["sasdate"]).astype(float).astype(int).to_dict()

    data = raw.iloc[1:].copy()
    data["date"] = pd.to_datetime(data["sasdate"], errors="coerce")
    data = data.drop(columns=["sasdate"])
    data = data.dropna(subset=["date"])

    for c in data.columns:
        if c != "date":
            data[c] = pd.to_numeric(data[c], errors="coerce")

    return data.sort_values("date").reset_index(drop=True), transform_codes


def fred_md_transform(series: pd.Series, code: int) -> pd.Series:
    """Apply official FRED-MD transformation code."""
    x = pd.to_numeric(series, errors="coerce").astype(float)
    x_pos = x.where(x > 0, np.nan)

    if code == 1:
        return x
    if code == 2:
        return x.diff()
    if code == 3:
        return x.diff().diff()
    if code == 4:
        return np.log(x_pos)
    if code == 5:
        return np.log(x_pos).diff()
    if code == 6:
        return np.log(x_pos).diff().diff()
    if code == 7:
        return (x / x.shift(1) - 1).diff()

    raise ValueError(f"Unknown FRED-MD transformation code: {code}")


def build_fred_features(fred_raw, transform_codes, target_cpi, macro_cols, max_pi_lag=3):
    """
    Build forecasting target and macro features.

    Target:
        pi_t = 100 * [log(CPI_t) - log(CPI_{t-1})]
        y_t  = pi_{t+1}

    Features:
        - pi_lag0, pi_lag1, ...
        - selected macro variables transformed by FRED-MD codes
        - full transformed FRED-MD panel for data-rich models
    """
    out = pd.DataFrame({"date": fred_raw["date"]})

    if target_cpi not in fred_raw.columns:
        raise ValueError(f"Target CPI column {target_cpi} not found in FRED-MD vintage.")

    out["pi"] = 100 * np.log(pd.to_numeric(fred_raw[target_cpi], errors="coerce")).diff()
    out["y"] = out["pi"].shift(-1)

    out["pi_lag0"] = out["pi"]
    for lag in range(1, max_pi_lag + 1):
        out[f"pi_lag{lag}"] = out["pi"].shift(lag)

    selected_feature_names = []
    for col in macro_cols:
        if col in transform_codes and col in fred_raw.columns:
            new_col = f"fred_{col}"
            out[new_col] = fred_md_transform(fred_raw[col], int(transform_codes[col]))
            selected_feature_names.append(new_col)

    all_fred_md_features = []
    for col, code in transform_codes.items():
        if col not in fred_raw.columns:
            continue
        if col == target_cpi:
            continue

        new_col = f"fred_{col}"
        if new_col not in out.columns:
            out[new_col] = fred_md_transform(fred_raw[col], int(code))

        if out[new_col].notna().sum() > 20:
            all_fred_md_features.append(new_col)

    return out, selected_feature_names, all_fred_md_features


# ============================================================
# Google Trends loading
# ============================================================

def load_google_trends(gt_dir: Path):
    files = sorted(gt_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No Google Trends CSVs found in {gt_dir}")

    merged = None
    category_map = {}

    for f in files:
        category = clean_name(f.stem)
        df = pd.read_csv(f)

        # First column is assumed to be date/time.
        df = df.rename(columns={df.columns[0]: "date"})
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

        rename = {}
        for col in df.columns:
            if col == "date":
                continue
            new_col = f"gt_{category}__{clean_name(col)}"
            rename[col] = new_col
            category_map[new_col] = category

        df = df.rename(columns=rename)

        for c in df.columns:
            if c != "date":
                df[c] = pd.to_numeric(df[c], errors="coerce")

        merged = df if merged is None else merged.merge(df, on="date", how="outer")

    return merged.sort_values("date").reset_index(drop=True), category_map


def make_category_indices(train_df, test_df, gt_cols, category_map):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    Xtr = scaler.fit_transform(imputer.fit_transform(train_df[gt_cols]))
    Xte = scaler.transform(imputer.transform(test_df[gt_cols]))

    train_z = pd.DataFrame(Xtr, columns=gt_cols, index=train_df.index)
    test_z = pd.DataFrame(Xte, columns=gt_cols, index=test_df.index)

    train_idx = pd.DataFrame(index=train_df.index)
    test_idx = pd.DataFrame(index=test_df.index)

    for cat in sorted(set(category_map[c] for c in gt_cols)):
        cols = [c for c in gt_cols if category_map[c] == cat]
        train_idx[f"gtcat_{cat}"] = train_z[cols].mean(axis=1)
        test_idx[f"gtcat_{cat}"] = test_z[cols].mean(axis=1)

    return train_idx, test_idx


def make_pca_factors(train_df, test_df, gt_cols, n_components=5):
    n_components = min(n_components, len(gt_cols), max(1, len(train_df) - 1))

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    pca = PCA(n_components=n_components, random_state=42)

    Xtr = scaler.fit_transform(imputer.fit_transform(train_df[gt_cols]))
    Xte = scaler.transform(imputer.transform(test_df[gt_cols]))

    train_pc = pd.DataFrame(
        pca.fit_transform(Xtr),
        columns=[f"gtpc_{i+1}" for i in range(n_components)],
        index=train_df.index,
    )
    test_pc = pd.DataFrame(
        pca.transform(Xte),
        columns=train_pc.columns,
        index=test_df.index,
    )

    explained = pd.DataFrame({
        "component": train_pc.columns,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_explained": np.cumsum(pca.explained_variance_ratio_),
    })

    return train_pc, test_pc, explained, pca


# ============================================================
# Modeling
# ============================================================

def make_models(n_train):
    n_splits = min(5, max(2, n_train // 12))
    cv = TimeSeriesSplit(n_splits=n_splits)

    linear_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    tree_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    models = {
        "OLS": Pipeline(linear_steps + [("model", LinearRegression())]),
        "RidgeCV": Pipeline(linear_steps + [("model", RidgeCV(alphas=np.logspace(-4, 4, 60), cv=cv))]),
        "LassoCV": Pipeline(linear_steps + [("model", LassoCV(cv=cv, max_iter=100000, random_state=42))]),
        "ElasticNetCV": Pipeline(linear_steps + [
            ("model", ElasticNetCV(
                l1_ratio=[.1, .25, .5, .75, .9],
                cv=cv,
                max_iter=100000,
                random_state=42,
            ))
        ]),
        "RandomForest": Pipeline(tree_steps + [("model", RandomForestRegressor(
            n_estimators=500,
            max_depth=6,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ))]),
        "GradientBoosting": Pipeline(tree_steps + [("model", GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=.03,
            max_depth=2,
            random_state=42,
        ))]),
    }

    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = Pipeline(tree_steps + [("model", XGBRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=2,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        ))])
    except Exception:
        pass

    return models


def evaluate_model_set(name, X_train, X_test, y_train, y_test, y_naive_test, model_names=None):
    models = make_models(len(y_train))
    if model_names is not None:
        models = {k: v for k, v in models.items() if k in model_names}

    rows = []
    preds = {}
    fitted_models = {}

    for model_name, model in models.items():
        fitted = clone(model)
        fitted.fit(X_train, y_train)
        y_pred = fitted.predict(X_test)

        rows.append({
            "model_group": name,
            "estimator": model_name,
            "n_features": X_train.shape[1],
            "RMSE": rmse(y_test, y_pred),
            "MAE": mean_absolute_error(y_test, y_pred),
            "R2_OOS_vs_naive": oos_r2(y_test, y_pred, y_naive_test),
        })

        key = f"{name} | {model_name}"
        preds[key] = y_pred
        fitted_models[key] = fitted

    return pd.DataFrame(rows), preds, fitted_models


def get_tree_feature_importance(fitted_pipeline, feature_names):
    model = fitted_pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return None
    return (
        pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def plot_best_by_group(best_by_group, output_dir):
    plot_df = best_by_group.sort_values("RMSE")

    plt.figure(figsize=(8, 6))
    plt.barh(plot_df["model_group"], plot_df["RMSE"])
    plt.xlabel("Out-of-sample RMSE")
    plt.title("Best estimator within each predictor group")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_dir / "best_by_group_rmse.png", dpi=300)
    plt.close()


def plot_predictions(pred_plot, title, output_path):
    plt.figure(figsize=(12, 5))
    plt.plot(pred_plot["date"], pred_plot["actual_pi_next_month"], label="Actual", linewidth=2)
    plt.plot(pred_plot["date"], pred_plot["naive_persistence"], label="Naive persistence", alpha=.6)
    plt.plot(pred_plot["date"], pred_plot["best_model"], label="Best non-naive model", alpha=.85)
    plt.axhline(0, linewidth=1)
    plt.title(title)
    plt.ylabel("Monthly CPI inflation, percent log points")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_feature_importance(importance_df, title, output_path, top_n=15):
    top_imp = importance_df.head(top_n).sort_values("importance")

    plt.figure(figsize=(9, 6))
    plt.barh(top_imp["feature"], top_imp["importance"])
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def summarize_period_performance(pred_dict, test_dates, y_test, naive_test, split_date):
    rows = []
    dates = pd.to_datetime(test_dates)

    periods = {
        f"before {split_date}": dates < pd.Timestamp(split_date),
        f"from {split_date}": dates >= pd.Timestamp(split_date),
    }

    for period_name, mask in periods.items():
        if mask.sum() < 3:
            continue

        for model_name, pred in pred_dict.items():
            pred = np.asarray(pred)
            rows.append({
                "period": period_name,
                "model": model_name,
                "n": int(mask.sum()),
                "RMSE": rmse(y_test[mask], pred[mask]),
                "MAE": mean_absolute_error(y_test[mask], pred[mask]),
                "R2_OOS_vs_naive": oos_r2(y_test[mask], pred[mask], naive_test[mask]),
            })

    return pd.DataFrame(rows).sort_values(["period", "RMSE"])



# ============================================================
# Rolling / expanding-window forecasting
# ============================================================

def _fit_one_model_for_rolling(model_name, X_train, X_test, y_train, n_train):
    """
    Fit one selected model for a single rolling forecast step.
    This uses the same modeling choices as the fixed-split exercise.
    """
    models = make_models(n_train)
    if model_name not in models:
        raise ValueError(f"Model {model_name} is not available. Available: {list(models)}")

    fitted = clone(models[model_name])
    fitted.fit(X_train, y_train)
    return float(fitted.predict(X_test)[0])


def _rolling_feature_matrix(
    train_window,
    test_row,
    spec_name,
    pi_lag_features,
    expanded_macro_cols,
    gt_keyword_features,
    gt_category_map,
    n_pca_components,
    full_fred_cols=None,
):
    """
    Construct train/test matrices for one rolling step.

    Important:
    Google Trends category indexes and PCA factors are re-fit inside each
    rolling training window. This avoids using future information.
    """
    if spec_name == "AR inflation only":
        return train_window[pi_lag_features], test_row[pi_lag_features]

    if spec_name == "Expanded macro":
        return train_window[expanded_macro_cols], test_row[expanded_macro_cols]

    if spec_name == "Expanded macro + GT categories":
        train_cat, test_cat = make_category_indices(
            train_window,
            test_row,
            gt_keyword_features,
            gt_category_map,
        )
        return (
            pd.concat([train_window[expanded_macro_cols], train_cat], axis=1),
            pd.concat([test_row[expanded_macro_cols], test_cat], axis=1),
        )

    if spec_name == "Expanded macro + GT PCA":
        train_pc, test_pc, _, _ = make_pca_factors(
            train_window,
            test_row,
            gt_keyword_features,
            n_components=n_pca_components,
        )
        return (
            pd.concat([train_window[expanded_macro_cols], train_pc], axis=1),
            pd.concat([test_row[expanded_macro_cols], test_pc], axis=1),
        )

    if spec_name == "Expanded macro + GT keywords":
        return (
            pd.concat([train_window[expanded_macro_cols], train_window[gt_keyword_features]], axis=1),
            pd.concat([test_row[expanded_macro_cols], test_row[gt_keyword_features]], axis=1),
        )

    if spec_name == "All transformed FRED-MD" and full_fred_cols is not None:
        return train_window[full_fred_cols], test_row[full_fred_cols]

    if spec_name == "All FRED-MD + GT PCA" and full_fred_cols is not None:
        train_pc, test_pc, _, _ = make_pca_factors(
            train_window,
            test_row,
            gt_keyword_features,
            n_components=n_pca_components,
        )
        return (
            pd.concat([train_window[full_fred_cols], train_pc], axis=1),
            pd.concat([test_row[full_fred_cols], test_pc], axis=1),
        )

    if spec_name == "All FRED-MD + GT categories" and full_fred_cols is not None:
        train_cat, test_cat = make_category_indices(
            train_window,
            test_row,
            gt_keyword_features,
            gt_category_map,
        )
        return (
            pd.concat([train_window[full_fred_cols], train_cat], axis=1),
            pd.concat([test_row[full_fred_cols], test_cat], axis=1),
        )

    raise ValueError(f"Unknown rolling feature spec: {spec_name}")


def run_rolling_forecasts(
    model_df,
    test_start,
    pi_lag_features,
    expanded_macro_cols,
    gt_keyword_features,
    gt_category_map,
    n_pca_components,
    output_dir,
    window_type="rolling",
    rolling_window=60,
    min_train=48,
    full_fred_cols=None,
):
    """
    Run rolling or expanding-window one-step-ahead forecasts.

    window_type = "rolling":
        train each forecast on only the most recent `rolling_window` months.

    window_type = "expanding":
        train each forecast on all available history before the forecast date.

    The output answers:
        Can the model adapt when it is re-estimated as new data arrive?
    """
    model_df = model_df.sort_values("date").reset_index(drop=True)
    test_start = pd.Timestamp(test_start)

    # Keep this set intentionally small so the rolling exercise is fast and readable.
    rolling_specs = [
        ("AR inflation only", "OLS"),
        ("Expanded macro", "ElasticNetCV"),
        ("Expanded macro + GT categories", "ElasticNetCV"),
        ("Expanded macro + GT PCA", "ElasticNetCV"),
        ("Expanded macro + GT PCA", "RandomForest"),
    ]

    if full_fred_cols is not None:
        rolling_specs += [
            ("All transformed FRED-MD", "ElasticNetCV"),
            ("All FRED-MD + GT PCA", "ElasticNetCV"),
            ("All FRED-MD + GT PCA", "RandomForest"),
        ]

    pred_rows = []
    forecast_indices = list(model_df.index[model_df["date"] >= test_start])

    for i in forecast_indices:
        test_row = model_df.iloc[[i]].copy()

        if window_type == "expanding":
            train_window = model_df.iloc[:i].copy()
        elif window_type == "rolling":
            start_i = max(0, i - rolling_window)
            train_window = model_df.iloc[start_i:i].copy()
        else:
            raise ValueError("--window_type must be rolling or expanding")

        if len(train_window) < min_train:
            continue

        y_train = train_window["y"].values
        y_actual = float(test_row["y"].iloc[0])
        naive_pred = float(test_row["pi_lag0"].iloc[0])

        pred_rows.append({
            "date": test_row["date"].iloc[0],
            "model": "Naive persistence",
            "model_group": "Naive persistence",
            "estimator": "pi_t",
            "prediction": naive_pred,
            "actual": y_actual,
            "naive_prediction": naive_pred,
            "train_start": train_window["date"].min(),
            "train_end": train_window["date"].max(),
            "n_train": len(train_window),
            "window_type": window_type,
        })

        for spec_name, estimator in rolling_specs:
            try:
                X_train, X_test = _rolling_feature_matrix(
                    train_window=train_window,
                    test_row=test_row,
                    spec_name=spec_name,
                    pi_lag_features=pi_lag_features,
                    expanded_macro_cols=expanded_macro_cols,
                    gt_keyword_features=gt_keyword_features,
                    gt_category_map=gt_category_map,
                    n_pca_components=n_pca_components,
                    full_fred_cols=full_fred_cols,
                )

                pred = _fit_one_model_for_rolling(
                    estimator,
                    X_train.values,
                    X_test.values,
                    y_train,
                    len(train_window),
                )

                pred_rows.append({
                    "date": test_row["date"].iloc[0],
                    "model": f"{spec_name} | {estimator}",
                    "model_group": spec_name,
                    "estimator": estimator,
                    "prediction": pred,
                    "actual": y_actual,
                    "naive_prediction": naive_pred,
                    "train_start": train_window["date"].min(),
                    "train_end": train_window["date"].max(),
                    "n_train": len(train_window),
                    "window_type": window_type,
                })

            except Exception as e:
                pred_rows.append({
                    "date": test_row["date"].iloc[0],
                    "model": f"{spec_name} | {estimator}",
                    "model_group": spec_name,
                    "estimator": estimator,
                    "prediction": np.nan,
                    "actual": y_actual,
                    "naive_prediction": naive_pred,
                    "train_start": train_window["date"].min(),
                    "train_end": train_window["date"].max(),
                    "n_train": len(train_window),
                    "window_type": window_type,
                    "error": str(e),
                })

    rolling_predictions = pd.DataFrame(pred_rows)
    rolling_predictions = rolling_predictions.dropna(subset=["prediction"]).reset_index(drop=True)

    summary_rows = []
    for model_name, g in rolling_predictions.groupby("model"):
        y_true = g["actual"].values
        y_pred = g["prediction"].values
        y_naive = g["naive_prediction"].values
        first = g.iloc[0]

        summary_rows.append({
            "model": model_name,
            "model_group": first["model_group"],
            "estimator": first["estimator"],
            "window_type": first["window_type"],
            "n_forecasts": len(g),
            "RMSE": rmse(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "R2_OOS_vs_naive": oos_r2(y_true, y_pred, y_naive),
        })

    rolling_summary = pd.DataFrame(summary_rows).sort_values("RMSE").reset_index(drop=True)

    suffix = f"{window_type}_window"
    rolling_predictions.to_csv(output_dir / f"{suffix}_predictions.csv", index=False)
    rolling_summary.to_csv(output_dir / f"{suffix}_summary.csv", index=False)

    # Plot rolling summary.
    plot_df = rolling_summary.sort_values("RMSE")
    plt.figure(figsize=(9, 6))
    plt.barh(plot_df["model"], plot_df["RMSE"])
    plt.xlabel("Out-of-sample RMSE")
    plt.title(f"{window_type.title()}-window forecast performance")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_dir / f"{suffix}_rmse_by_model.png", dpi=300)
    plt.close()

    # Plot actual vs top two non-naive rolling models.
    best_non_naive = rolling_summary[rolling_summary["model"] != "Naive persistence"].head(2)["model"].tolist()
    plot_wide = rolling_predictions.pivot_table(
        index="date",
        columns="model",
        values="prediction",
        aggfunc="first",
    ).reset_index()

    actual_map = rolling_predictions.drop_duplicates("date")[["date", "actual"]]
    plot_wide = actual_map.merge(plot_wide, on="date", how="left")

    plt.figure(figsize=(12, 5))
    plt.plot(plot_wide["date"], plot_wide["actual"], label="Actual", linewidth=2)
    if "Naive persistence" in plot_wide.columns:
        plt.plot(plot_wide["date"], plot_wide["Naive persistence"], label="Naive persistence", alpha=.6)
    for model_name in best_non_naive:
        if model_name in plot_wide.columns:
            plt.plot(plot_wide["date"], plot_wide[model_name], label=model_name, alpha=.85)
    plt.axhline(0, linewidth=1)
    plt.title(f"{window_type.title()}-window forecasts: actual vs selected models")
    plt.ylabel("Monthly CPI inflation, percent log points")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"{suffix}_actual_vs_selected_predictions.png", dpi=300)
    plt.close()

    return rolling_summary, rolling_predictions

# ============================================================
# Main pipeline
# ============================================================

def run_pipeline(args):
    base_dir = Path(args.base_dir).expanduser()

    fred_dir = Path(args.fred_dir).expanduser() if args.fred_dir else base_dir / args.fred_folder
    gt_dir = Path(args.gt_dir).expanduser() if args.gt_dir else base_dir / args.gt_folder
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else base_dir / args.output_folder
    output_dir.mkdir(parents=True, exist_ok=True)

    print("BASE_DIR:", base_dir)
    print("FRED_DIR:", fred_dir, "| exists?", fred_dir.exists())
    print("GT_DIR:", gt_dir, "| exists?", gt_dir.exists())
    print("OUTPUT_DIR:", output_dir)

    fred_path = choose_fred_vintage(fred_dir, max_vintage=args.fred_vintage_max)
    print("Using FRED-MD vintage:", fred_path.name)

    fred_raw, transform_codes = read_fred_md(fred_path)

    target_cpi = "CPIAUCSL"

    simple_macro_raw = [
        "DPCERA3M086SBEA",
        "UNRATE",
        "INDPRO",
    ]
    expanded_macro_raw = simple_macro_raw + [
        "FEDFUNDS",
        "OILPRICEx",
        "HOUST",
    ]

    available = set(fred_raw.columns)
    simple_macro_raw = [c for c in simple_macro_raw if c in available]
    expanded_macro_raw = [c for c in expanded_macro_raw if c in available]

    fred_features, expanded_macro_features, all_fred_md_features = build_fred_features(
        fred_raw,
        transform_codes,
        target_cpi,
        expanded_macro_raw,
        max_pi_lag=args.max_pi_lag,
    )

    simple_macro_features = [f"fred_{c}" for c in simple_macro_raw if f"fred_{c}" in fred_features.columns]
    pi_lag_features = [f"pi_lag{i}" for i in range(args.max_pi_lag + 1)]

    gt_raw, gt_category_map = load_google_trends(gt_dir)
    gt_keyword_features = [c for c in gt_raw.columns if c != "date"]

    model_df = fred_features.merge(gt_raw, on="date", how="inner")
    if args.end_date:
        model_df = model_df[model_df["date"] <= pd.Timestamp(args.end_date)].copy()

    model_df = model_df.dropna(subset=["y"] + pi_lag_features).sort_values("date").reset_index(drop=True)

    train_df = model_df[model_df["date"] < pd.Timestamp(args.test_start)].copy()
    test_df = model_df[model_df["date"] >= pd.Timestamp(args.test_start)].copy()
    if args.end_date:
        test_df = test_df[test_df["date"] <= pd.Timestamp(args.end_date)].copy()

    print("Merged model_df shape:", model_df.shape)
    print("Merged date range:", model_df["date"].min(), "to", model_df["date"].max())
    print("Train:", train_df["date"].min(), "to", train_df["date"].max(), "n=", len(train_df))
    print("Test :", test_df["date"].min(), "to", test_df["date"].max(), "n=", len(test_df))

    if len(train_df) < 24:
        raise ValueError("Training set is too short. Check test_start/date coverage.")
    if len(test_df) < 6:
        raise ValueError("Test set is too short. Check test_start/date coverage.")

    train_gt_cat, test_gt_cat = make_category_indices(train_df, test_df, gt_keyword_features, gt_category_map)
    train_gt_pca, test_gt_pca, gt_pca_explained, gt_pca = make_pca_factors(
        train_df,
        test_df,
        gt_keyword_features,
        n_components=args.n_pca_components,
    )

    y_train = train_df["y"].values
    y_test = test_df["y"].values
    naive_test_pred = test_df["pi_lag0"].values

    feature_sets = {}

    feature_sets["AR inflation only"] = (train_df[pi_lag_features], test_df[pi_lag_features])

    simple_macro_cols = ["pi_lag0"] + simple_macro_features
    feature_sets["Simple macro"] = (train_df[simple_macro_cols], test_df[simple_macro_cols])

    expanded_macro_cols = ["pi_lag0"] + expanded_macro_features
    feature_sets["Expanded macro"] = (train_df[expanded_macro_cols], test_df[expanded_macro_cols])

    if args.include_all_fred:
        full_fred_cols = ["pi_lag0"] + [c for c in all_fred_md_features if c in train_df.columns]
        feature_sets["All transformed FRED-MD"] = (train_df[full_fred_cols], test_df[full_fred_cols])
    else:
        full_fred_cols = None

    feature_sets["Expanded macro + GT categories"] = (
        pd.concat([train_df[expanded_macro_cols], train_gt_cat], axis=1),
        pd.concat([test_df[expanded_macro_cols], test_gt_cat], axis=1),
    )
    feature_sets["Expanded macro + GT PCA"] = (
        pd.concat([train_df[expanded_macro_cols], train_gt_pca], axis=1),
        pd.concat([test_df[expanded_macro_cols], test_gt_pca], axis=1),
    )
    feature_sets["Expanded macro + GT keywords"] = (
        pd.concat([train_df[expanded_macro_cols], train_df[gt_keyword_features]], axis=1),
        pd.concat([test_df[expanded_macro_cols], test_df[gt_keyword_features]], axis=1),
    )

    if args.include_all_fred and full_fred_cols is not None:
        feature_sets["All FRED-MD + GT categories"] = (
            pd.concat([train_df[full_fred_cols], train_gt_cat], axis=1),
            pd.concat([test_df[full_fred_cols], test_gt_cat], axis=1),
        )
        feature_sets["All FRED-MD + GT PCA"] = (
            pd.concat([train_df[full_fred_cols], train_gt_pca], axis=1),
            pd.concat([test_df[full_fred_cols], test_gt_pca], axis=1),
        )
        feature_sets["All FRED-MD + GT keywords"] = (
            pd.concat([train_df[full_fred_cols], train_df[gt_keyword_features]], axis=1),
            pd.concat([test_df[full_fred_cols], test_df[gt_keyword_features]], axis=1),
        )

    all_results = []
    all_predictions = {"Naive persistence": naive_test_pred}
    all_fitted_models = {}

    all_results.append(pd.DataFrame([{
        "model_group": "Naive persistence",
        "estimator": "pi_t",
        "n_features": 1,
        "RMSE": rmse(y_test, naive_test_pred),
        "MAE": mean_absolute_error(y_test, naive_test_pred),
        "R2_OOS_vs_naive": 0.0,
    }]))

    for group_name, (X_train, X_test) in feature_sets.items():
        n_features = X_train.shape[1]

        # Skip OLS for high-dimensional/correlated specifications.
        if ("GT keywords" in group_name) or ("All FRED" in group_name) or (n_features > max(10, len(y_train) // 3)):
            model_names = ["RidgeCV", "LassoCV", "ElasticNetCV", "RandomForest", "GradientBoosting", "XGBoost"]
        elif group_name in ["AR inflation only", "Simple macro"]:
            model_names = ["OLS", "RidgeCV", "ElasticNetCV", "RandomForest", "GradientBoosting", "XGBoost"]
        else:
            model_names = ["OLS", "RidgeCV", "LassoCV", "ElasticNetCV", "RandomForest", "GradientBoosting", "XGBoost"]

        if getattr(args, "estimators", None):
            requested_estimators = [x.strip() for x in args.estimators.split(",") if x.strip()]
            model_names = [m for m in model_names if m in requested_estimators]
            if not model_names:
                raise ValueError(
                    f"No valid estimators left for {group_name}. "
                    f"Requested: {requested_estimators}"
                )

        res, preds, fitted = evaluate_model_set(
            group_name,
            X_train,
            X_test,
            y_train,
            y_test,
            naive_test_pred,
            model_names=model_names,
        )

        all_results.append(res)
        all_predictions.update(preds)
        all_fitted_models.update(fitted)

    results = pd.concat(all_results, ignore_index=True).sort_values("RMSE").reset_index(drop=True)
    best_by_group = results.sort_values("RMSE").groupby("model_group", as_index=False).first().sort_values("RMSE")

    # Best non-naive model plot.
    results_no_naive = results[~results["model_group"].str.contains("naive", case=False, na=False)].copy()
    best_row = results_no_naive.iloc[0]
    best_key = f"{best_row['model_group']} | {best_row['estimator']}"

    pred_plot = pd.DataFrame({
        "date": test_df["date"].values,
        "actual_pi_next_month": y_test,
        "naive_persistence": naive_test_pred,
        "best_model": all_predictions.get(best_key, np.nan),
    })

    # Feature importance for best GT tree model.
    importance_tables = {}
    candidate_keys = [
        k for k in all_fitted_models
        if ("GT" in k and ("RandomForest" in k or "GradientBoosting" in k or "XGBoost" in k))
    ]

    for key in candidate_keys:
        group = key.split(" | ")[0]
        X_train, _ = feature_sets[group]
        imp = get_tree_feature_importance(all_fitted_models[key], X_train.columns)
        if imp is not None:
            importance_tables[key] = imp

    if importance_tables:
        gt_tree_results = results[
            results["model_group"].str.contains("GT")
            & results["estimator"].isin(["RandomForest", "GradientBoosting", "XGBoost"])
        ].sort_values("RMSE")

        if len(gt_tree_results) > 0:
            imp_key = f"{gt_tree_results.iloc[0]['model_group']} | {gt_tree_results.iloc[0]['estimator']}"
            if imp_key in importance_tables:
                importance_tables[imp_key].to_csv(output_dir / "top_tree_feature_importance.csv", index=False)
                plot_feature_importance(
                    importance_tables[imp_key],
                    f"Top feature importances: {imp_key}",
                    output_dir / "top_tree_feature_importance.png",
                )

    period_results = pd.DataFrame()
    if args.period_split_date:
        period_results = summarize_period_performance(
            all_predictions,
            test_df["date"].values,
            y_test,
            naive_test_pred,
            split_date=args.period_split_date,
        )

    transform_table = pd.DataFrame({
        "raw_variable": expanded_macro_raw,
        "transformed_feature": [f"fred_{c}" for c in expanded_macro_raw],
        "fred_md_transform_code": [transform_codes[c] for c in expanded_macro_raw],
    })

    # Save data/tables.
    results.to_csv(output_dir / "model_comparison_results.csv", index=False)
    best_by_group.to_csv(output_dir / "best_by_model_group.csv", index=False)
    pred_plot.to_csv(output_dir / "test_predictions_best_model.csv", index=False)
    gt_pca_explained.to_csv(output_dir / "google_trends_pca_explained_variance.csv", index=False)
    transform_table.to_csv(output_dir / "fred_md_transform_codes_used.csv", index=False)
    if not period_results.empty:
        period_results.to_csv(output_dir / "period_results.csv", index=False)

    # Save plots.
    plot_best_by_group(best_by_group, output_dir)
    plot_predictions(
        pred_plot,
        "One-month-ahead CPI inflation: actual vs predictions",
        output_dir / "actual_vs_best_prediction.png",
    )


    # Optional rolling/expanding-window robustness check.
    if args.run_rolling:
        print(f"\nRunning {args.window_type}-window robustness check...")
        rolling_full_fred_cols = full_fred_cols if args.include_all_fred else None
        rolling_summary, rolling_predictions = run_rolling_forecasts(
            model_df=model_df,
            test_start=args.rolling_start if args.rolling_start else args.test_start,
            pi_lag_features=pi_lag_features,
            expanded_macro_cols=expanded_macro_cols,
            gt_keyword_features=gt_keyword_features,
            gt_category_map=gt_category_map,
            n_pca_components=args.n_pca_components,
            output_dir=output_dir,
            window_type=args.window_type,
            rolling_window=args.rolling_window,
            min_train=args.rolling_min_train,
            full_fred_cols=rolling_full_fred_cols,
        )
        print("\nRolling/expanding-window summary:")
        print(rolling_summary.head(10).to_string(index=False))


    print("\nTop 10 results:")
    print(results.head(10).to_string(index=False))
    print("\nBest non-naive model:", best_key)
    print("\nSaved outputs to:", output_dir)



PRESETS = {
    "pre_covid": {
        "description": "Pre-COVID inflation nowcasting with FRED-MD and Google Trends.",
        "fred_folder": "data/raw/fred_md_vintages",
        "gt_folder": "data/raw/google_trends",
        "output_folder": "reports/results/pre_covid_rerun",
        "test_start": "2017-01-01",
        "end_date": "2019-12-31",
        "fred_vintage_max": "2019-12",
        "period_split_date": None,
        "run_rolling": True,
        "window_type": "rolling",
        "rolling_window": 60,
        "rolling_min_train": 48,
        "rolling_start": None,
        "include_all_fred": False,
    },
    "post_covid": {
        "description": "COVID/post-COVID inflation nowcasting with FRED-MD and Google Trends.",
        "fred_folder": "data/raw/fred_md_vintages",
        "gt_folder": "data/raw/google_trends",
        "output_folder": "reports/results/post_covid_rerun",
        "test_start": "2020-01-01",
        "end_date": None,
        "fred_vintage_max": None,
        "period_split_date": "2020-03-01",
        "run_rolling": True,
        "window_type": "rolling",
        "rolling_window": 60,
        "rolling_min_train": 48,
        "rolling_start": None,
        "include_all_fred": True,
    },
}


def _preset_from_cli():
    preset_parser = argparse.ArgumentParser(add_help=False)
    preset_parser.add_argument("--preset", choices=sorted(PRESETS), default="post_covid")
    known, _ = preset_parser.parse_known_args()
    return known.preset


def build_parser(defaults):
    parser = argparse.ArgumentParser(description=defaults["description"])

    parser.add_argument("--preset", choices=sorted(PRESETS), default=_preset_from_cli())
    parser.add_argument("--base_dir", default=".", help="Project root. Defaults to the current directory.")
    parser.add_argument("--fred_dir", default=None, help="Optional explicit FRED-MD vintage directory.")
    parser.add_argument("--gt_dir", default=None, help="Optional explicit Google Trends directory.")
    parser.add_argument("--output_dir", default=None, help="Optional explicit output directory.")

    parser.add_argument("--fred_folder", default=defaults["fred_folder"])
    parser.add_argument("--gt_folder", default=defaults["gt_folder"])
    parser.add_argument("--output_folder", default=defaults["output_folder"])

    parser.add_argument("--test_start", default=defaults["test_start"])
    parser.add_argument("--end_date", default=defaults["end_date"])
    parser.add_argument("--fred_vintage_max", default=defaults["fred_vintage_max"])
    parser.add_argument("--period_split_date", default=defaults["period_split_date"])

    parser.add_argument("--max_pi_lag", type=int, default=3)
    parser.add_argument("--n_pca_components", type=int, default=5)
    parser.add_argument(
        "--estimators",
        default=None,
        help=(
            "Optional comma-separated estimator subset for faster reruns, e.g. "
            "OLS,RidgeCV,ElasticNetCV. Defaults to the full estimator set."
        ),
    )

    fred_group = parser.add_mutually_exclusive_group()
    fred_group.add_argument("--include_all_fred", dest="include_all_fred", action="store_true")
    fred_group.add_argument("--no_include_all_fred", dest="include_all_fred", action="store_false")
    parser.set_defaults(include_all_fred=defaults["include_all_fred"])

    rolling_group = parser.add_mutually_exclusive_group()
    rolling_group.add_argument("--run_rolling", dest="run_rolling", action="store_true")
    rolling_group.add_argument("--no_rolling", dest="run_rolling", action="store_false")
    parser.set_defaults(run_rolling=defaults.get("run_rolling", True))

    parser.add_argument("--window_type", choices=["rolling", "expanding"], default=defaults.get("window_type", "rolling"))
    parser.add_argument("--rolling_window", type=int, default=defaults.get("rolling_window", 60))
    parser.add_argument("--rolling_min_train", type=int, default=defaults.get("rolling_min_train", 48))
    parser.add_argument("--rolling_start", default=defaults.get("rolling_start", None))

    return parser


def main():
    preset_name = _preset_from_cli()
    defaults = PRESETS[preset_name]
    parser = build_parser(defaults)
    args = parser.parse_args()
    # Re-apply selected preset when --preset is passed after default parsing.
    selected_defaults = PRESETS[args.preset]
    if args.preset != preset_name:
        parser = build_parser(selected_defaults)
        args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
