"""Statistical, temporal, and contextual imputation methods for hourly bike demand."""

from typing import Any, Callable, Dict
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


def _require_observed_target(df_masked: pd.DataFrame) -> None:
    if not df_masked["count"].notna().any():
        raise ValueError("Cannot impute demand: no observed count values are available.")


def _build_hierarchy_fallback(df: pd.DataFrame, y_obs: pd.Series, min_count: int = 3) -> pd.Series:
    """Fallback hierarchy from unmasked data: (hour, weekday) -> (hour, workingday) -> hour -> global mean."""
    valid = y_obs.notna()
    g_mean = float(y_obs[valid].mean()) if valid.any() else 0.0

    tmp = df[["hour", "weekday", "workingday"]].copy()
    tmp["y"] = y_obs.values

    hr_mean = tmp.loc[valid].groupby("hour")["y"].mean()
    hd_mean = tmp.loc[valid].groupby(["hour", "workingday"])["y"].mean()
    hw_stats = tmp.loc[valid].groupby(["hour", "weekday"])["y"].agg(["mean", "count"])
    hw_valid = hw_stats.loc[hw_stats["count"] >= min_count, "mean"]

    fb = df["hour"].map(hr_mean).fillna(g_mean)
    hd_idx = pd.MultiIndex.from_frame(df[["hour", "workingday"]])
    fb = pd.Series(hd_idx.map(hd_mean).values, index=df.index).fillna(fb)
    hw_idx = pd.MultiIndex.from_frame(df[["hour", "weekday"]])
    return pd.Series(hw_idx.map(hw_valid).values, index=df.index).fillna(fb)


def impute_global_mean(df_masked: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    _require_observed_target(df_masked)
    y = df_masked["count"]
    return y.fillna(float(y.mean())).to_numpy(dtype=float)


def impute_global_median(df_masked: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    _require_observed_target(df_masked)
    y = df_masked["count"]
    return y.fillna(float(y.median())).to_numpy(dtype=float)


def impute_hour_mean(df_masked: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    _require_observed_target(df_masked)
    y = df_masked["count"]
    hr_mean = y.groupby(df_masked["hour"]).mean()
    fill_vals = df_masked["hour"].map(hr_mean).fillna(float(y.mean()))
    return y.fillna(fill_vals).to_numpy(dtype=float)


def impute_hour_daytype_mean(df_masked: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    _require_observed_target(df_masked)
    y = df_masked["count"]
    hr_mean = y.groupby(df_masked["hour"]).mean()
    hd_mean = y.groupby([df_masked["hour"], df_masked["workingday"]]).mean()

    fill_vals = df_masked["hour"].map(hr_mean).fillna(float(y.mean()))
    hd_idx = pd.MultiIndex.from_frame(df_masked[["hour", "workingday"]])
    fill_vals = pd.Series(hd_idx.map(hd_mean).values, index=df_masked.index).fillna(fill_vals)
    return y.fillna(fill_vals).to_numpy(dtype=float)


def impute_hour_weekday_mean(df_masked: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    _require_observed_target(df_masked)
    min_count = int(cfg["rq1"].get("hour_weekday_min_count", 3))
    y = df_masked["count"]
    fb = _build_hierarchy_fallback(df_masked, y, min_count=min_count)
    return y.fillna(fb).to_numpy(dtype=float)


def impute_linear_interpolation(df_masked: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Interpolate strictly inside contiguous 1h segments; use group-mean fallback at segment boundaries."""
    _require_observed_target(df_masked)
    min_count = int(cfg["rq1"].get("hour_weekday_min_count", 3))
    fb = _build_hierarchy_fallback(df_masked, df_masked["count"], min_count=min_count)
    interp = df_masked.groupby("segment_id")["count"].transform(
        lambda s: s.interpolate(method="linear", limit_area="inside")
    )
    return interp.fillna(fb).to_numpy(dtype=float)


def impute_forward_fill(df_masked: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Forward-fill within contiguous 1h segments; use group-mean fallback for leading missing values."""
    _require_observed_target(df_masked)
    min_count = int(cfg["rq1"].get("hour_weekday_min_count", 3))
    fb = _build_hierarchy_fallback(df_masked, df_masked["count"], min_count=min_count)
    ff = df_masked.groupby("segment_id")["count"].ffill()
    return ff.fillna(fb).to_numpy(dtype=float)


def impute_seasonal_168h(df_masked: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Exact 168-hour seasonal lag lookup with fallback to 336h lag and group-mean hierarchy."""
    _require_observed_target(df_masked)
    min_count = int(cfg["rq1"].get("hour_weekday_min_count", 3))
    y = df_masked["count"].copy()
    fb = _build_hierarchy_fallback(df_masked, y, min_count=min_count)

    dt_index = pd.DatetimeIndex(df_masked["datetime"])
    full_grid = pd.date_range(dt_index.min(), dt_index.max(), freq="1h")
    s = pd.Series(y.values, index=dt_index).reindex(full_grid)

    lag_168 = pd.Series(s.shift(168).reindex(dt_index).values, index=df_masked.index)
    lag_336 = pd.Series(s.shift(336).reindex(dt_index).values, index=df_masked.index)
    return y.fillna(lag_168).fillna(lag_336).fillna(fb).to_numpy(dtype=float)


def impute_knn_regression(df_masked: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    """Distance-weighted KNN imputation fit strictly on unmasked calendar and weather features."""
    _require_observed_target(df_masked)
    knn_cfg = cfg["rq1"]["knn"]
    feature_cols = list(knn_cfg["feature_cols"])

    y = df_masked["count"].to_numpy(dtype=float).copy()
    obs_mask = ~np.isnan(y)
    miss_mask = np.isnan(y)
    if not miss_mask.any():
        return y

    X = df_masked[feature_cols].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_obs_scaled = scaler.fit_transform(X[obs_mask])
    X_miss_scaled = scaler.transform(X[miss_mask])

    k = min(int(knn_cfg["n_neighbors"]), int(obs_mask.sum()))
    model = KNeighborsRegressor(
        n_neighbors=k,
        weights=str(knn_cfg["weights"]),
        metric=str(knn_cfg["metric"]),
        n_jobs=1,
    )
    model.fit(X_obs_scaled, y[obs_mask])
    y[miss_mask] = np.clip(model.predict(X_miss_scaled), 0.0, None)
    return y


IMPUTER_REGISTRY: Dict[str, Callable[[pd.DataFrame, Dict[str, Any]], np.ndarray]] = {
    "global_mean": impute_global_mean,
    "global_median": impute_global_median,
    "hour_mean": impute_hour_mean,
    "hour_daytype_mean": impute_hour_daytype_mean,
    "hour_weekday_mean": impute_hour_weekday_mean,
    "linear_interpolation": impute_linear_interpolation,
    "forward_fill": impute_forward_fill,
    "seasonal_168h": impute_seasonal_168h,
    "knn_regression": impute_knn_regression,
}
