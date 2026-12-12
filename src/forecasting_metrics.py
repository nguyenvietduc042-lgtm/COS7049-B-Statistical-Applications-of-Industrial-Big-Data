"""Overall and peak-hour evaluation metrics for RQ2 demand forecasting."""

from typing import Dict
import numpy as np
from sklearn.metrics import r2_score


def compute_forecasting_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    is_peak_hour: np.ndarray,
) -> Dict[str, float]:
    """Compute test-period MAE, RMSE, R^2, MBE, and peak-hour error metrics."""
    yt = y_true.astype(float)
    yp = y_pred.astype(float)
    diff = yp - yt

    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    r2 = float(r2_score(yt, yp))
    mbe = float(np.mean(diff))

    if is_peak_hour.any():
        diff_p = yp[is_peak_hour] - yt[is_peak_hour]
        peak_mae = float(np.mean(np.abs(diff_p)))
        peak_rmse = float(np.sqrt(np.mean(diff_p ** 2)))
        peak_mbe = float(np.mean(diff_p))
    else:
        peak_mae = np.nan
        peak_rmse = np.nan
        peak_mbe = np.nan

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mbe": mbe,
        "peak_mae": peak_mae,
        "peak_rmse": peak_rmse,
        "peak_mbe": peak_mbe,
    }
