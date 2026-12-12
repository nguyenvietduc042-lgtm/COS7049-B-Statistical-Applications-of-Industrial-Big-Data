"""Chronological splitting, lag feature assembly, and forecasting models."""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from src.preprocessing import build_causal_lag_features


FORECAST_CALENDAR_WEATHER_COLS = [
    "hour", "weekday", "month", "season", "holiday", "workingday",
    "weather", "temp", "atemp", "humidity", "windspeed",
]
FORECAST_LAG_COLS = [
    "lag_1h", "lag_24h", "lag_168h", "rolling_mean_24h", "rolling_mean_168h",
]
FORECAST_FEATURE_COLS = FORECAST_CALENDAR_WEATHER_COLS + FORECAST_LAG_COLS


def get_chronological_splits(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Create disjoint chronological train / validation / test index splits."""
    n = len(df)
    train_end_idx = int(np.floor(n * float(cfg["rq2"]["split"]["train_frac"])))
    val_end_idx = train_end_idx + int(np.floor(n * float(cfg["rq2"]["split"]["val_frac"])))

    train_idx = np.arange(0, train_end_idx)
    val_idx = np.arange(train_end_idx, val_end_idx)
    test_idx = np.arange(val_end_idx, n)

    assert len(train_idx) + len(val_idx) + len(test_idx) == n
    assert df.loc[train_idx, "datetime"].max() < df.loc[val_idx, "datetime"].min()
    assert df.loc[val_idx, "datetime"].max() < df.loc[test_idx, "datetime"].min()

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "train_start": str(df.loc[train_idx[0], "datetime"]),
        "train_end": str(df.loc[train_idx[-1], "datetime"]),
        "val_start": str(df.loc[val_idx[0], "datetime"]),
        "val_end": str(df.loc[val_idx[-1], "datetime"]),
        "test_start": str(df.loc[test_idx[0], "datetime"]),
        "test_end": str(df.loc[test_idx[-1], "datetime"]),
    }


def identify_peak_hours_from_train(df: pd.DataFrame, train_idx: np.ndarray, quantile: float = 0.80) -> List[int]:
    """Select peak demand hours strictly from training-period hourly averages."""
    hr_means = df.iloc[train_idx].groupby("hour")["count"].mean()
    thresh = float(hr_means.quantile(quantile))
    return sorted(hr_means[hr_means >= thresh].index.tolist())


def prepare_forecasting_features(
    df: pd.DataFrame,
    y_train_imputed: np.ndarray,
    splits: Dict[str, Any],
) -> pd.DataFrame:
    """Assemble predictor matrix using imputed training history and rolling one-step past observations."""
    train_idx = splits["train_idx"]
    work_df = df.copy()
    work_df["count_working"] = work_df["count"].to_numpy(dtype=float)
    work_df.loc[train_idx, "count_working"] = y_train_imputed

    lag_df = build_causal_lag_features(work_df, series_col="count_working")
    X_full = pd.concat([work_df[FORECAST_CALENDAR_WEATHER_COLS], lag_df[FORECAST_LAG_COLS]], axis=1)
    X_full.index = pd.DatetimeIndex(work_df["datetime"])

    for forbidden in ("count", "casual", "registered", "count_working"):
        assert forbidden not in X_full.columns, f"Unexpected target column in predictors: {forbidden}"

    return X_full


def run_forecasting_model(
    model_name: str,
    X_full: pd.DataFrame,
    y_train_imputed: np.ndarray,
    y_true_all: np.ndarray,
    splits: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit the specified forecasting model on training data and return test-set predictions."""
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    X_train = X_full.iloc[train_idx].to_numpy(dtype=float)
    y_train = y_train_imputed.astype(float)
    X_val = X_full.iloc[val_idx].to_numpy(dtype=float)
    y_val = y_true_all[val_idx].astype(float)
    X_test = X_full.iloc[test_idx].to_numpy(dtype=float)

    if model_name == "seasonal_naive":
        train_mean = float(np.nanmean(y_train))
        lag168 = X_full.iloc[test_idx]["lag_168h"].to_numpy(dtype=float)
        lag24 = X_full.iloc[test_idx]["lag_24h"].to_numpy(dtype=float)
        preds = np.where(~np.isnan(lag168), lag168, np.where(~np.isnan(lag24), lag24, train_mean))
        params = {"primary_lag": "168h", "fallback_lag": "24h", "final_fallback": "train_mean"}
        return np.clip(preds, 0.0, None), params

    if model_name == "ridge_regression":
        alphas = cfg["rq2"]["ridge"]["alphas"]
        best_alpha = float(alphas[0])
        best_val_mae = float("inf")
        best_pipe = None

        for alpha in alphas:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=float(alpha))),
            ])
            pipe.fit(X_train, y_train)
            val_pred = np.clip(pipe.predict(X_val), 0.0, None)
            val_mae = float(np.mean(np.abs(val_pred - y_val)))
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_alpha = float(alpha)
                best_pipe = pipe

        preds = np.clip(best_pipe.predict(X_test), 0.0, None)
        return preds, {"selected_alpha": best_alpha, "val_mae": round(best_val_mae, 4)}

    if model_name == "random_forest":
        rf_cfg = cfg["rq2"]["random_forest"]
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(
                n_estimators=int(rf_cfg["n_estimators"]),
                max_depth=int(rf_cfg["max_depth"]),
                min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
                random_state=int(rf_cfg["random_state"]),
                n_jobs=int(rf_cfg["n_jobs"]),
            )),
        ])
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0.0, None)
        params = {
            "n_estimators": int(rf_cfg["n_estimators"]),
            "max_depth": int(rf_cfg["max_depth"]),
            "min_samples_leaf": int(rf_cfg["min_samples_leaf"]),
            "random_state": int(rf_cfg["random_state"]),
        }
        return preds, params

    if model_name == "xgboost":
        model_cfg = cfg["rq2"]["xgboost"]
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(
                n_estimators=int(model_cfg["n_estimators"]),
                max_depth=int(model_cfg["max_depth"]),
                learning_rate=float(model_cfg["learning_rate"]),
                objective="reg:squarederror",
                random_state=int(model_cfg["random_state"]),
                n_jobs=int(model_cfg["n_jobs"]),
            )),
        ])
        pipe.fit(X_train, y_train)
        return np.clip(pipe.predict(X_test), 0.0, None), model_cfg.copy()

    if model_name == "sarimax":
        # Regular 1h grid preserves timestamp spacing across missing calendar hours via NaNs
        dates = pd.DatetimeIndex(X_full.index)
        train_end_dt = dates[train_idx].max()
        train_hourly = pd.date_range(dates.min(), train_end_dt, freq="h")
        y_series = pd.Series(np.nan, index=train_hourly)
        y_series.loc[dates[train_idx]] = y_train

        model_cfg = cfg["rq2"]["sarimax"]
        model = SARIMAX(
            y_series,
            order=tuple(model_cfg["order"]),
            seasonal_order=tuple(model_cfg["seasonal_order"]),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False, maxiter=int(model_cfg["maxiter"]))

        post_hourly = pd.date_range(train_end_dt + pd.Timedelta(hours=1), dates.max(), freq="h")
        observed = pd.Series(np.nan, index=post_hourly)
        observed.loc[dates[val_idx]] = y_true_all[val_idx]
        observed.loc[dates[test_idx]] = y_true_all[test_idx]
        updated = fitted.append(observed, refit=False)

        forecasts = updated.get_prediction(
            start=dates[test_idx].min(),
            end=dates[test_idx].max(),
            dynamic=False,
        ).predicted_mean
        preds = forecasts.reindex(dates[test_idx]).to_numpy(dtype=float)
        if not np.isfinite(preds).all():
            raise ValueError("SARIMAX produced missing or non-finite test predictions")
        params = {
            **model_cfg,
            "converged": bool(getattr(fitted, "mle_retvals", {}).get("converged", False)),
        }
        return np.clip(preds, 0.0, None), params

    raise ValueError(f"Unknown forecasting model: {model_name}")
