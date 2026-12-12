"""Reconstruction error and variability preservation metrics for RQ1."""

from typing import Dict
import numpy as np
from scipy.stats import pearsonr


def compute_imputation_metrics(
    y_true: np.ndarray,
    y_imputed_full: np.ndarray,
    eval_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute error metrics on masked positions and SDR / correlation across the full series."""
    yt_m = y_true[eval_mask].astype(float)
    yi_m = y_imputed_full[eval_mask].astype(float)

    diff = yi_m - yt_m
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mbe = float(np.mean(diff))

    y_recon = y_true.astype(float).copy()
    y_recon[eval_mask] = yi_m

    std_true_full = float(np.std(y_true, ddof=1))
    std_recon_full = float(np.std(y_recon, ddof=1))
    sdr = float(std_recon_full / std_true_full) if std_true_full > 0 else np.nan
    std_imputed_masked = float(np.std(yi_m, ddof=1)) if len(yi_m) > 1 else np.nan

    r_masked = (
        float(pearsonr(yt_m, yi_m).statistic)
        if len(yt_m) > 1 and np.std(yt_m) > 0 and np.std(yi_m) > 0
        else np.nan
    )
    r_full = (
        float(pearsonr(y_true, y_recon).statistic)
        if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_recon) > 0
        else np.nan
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "mbe": mbe,
        "sdr": sdr,
        "std_imputed_masked": std_imputed_masked,
        "pearson_r_masked": r_masked,
        "pearson_r_full": r_full,
    }
