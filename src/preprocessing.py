"""Configuration loading, calendar preprocessing, and causal lag construction."""

from pathlib import Path
from typing import Any, Dict, Optional, Union
import pandas as pd
import yaml


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve relative paths against the config directory."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    config_path = Path(config_path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    project_root = config_path.parent
    for key, value in cfg["paths"].items():
        path = Path(value).expanduser()
        cfg["paths"][key] = str((project_root / path).resolve() if not path.is_absolute() else path.resolve())
    return cfg


def ensure_directories(cfg: Dict[str, Any]) -> None:
    """Create result, checkpoint, and log directories required by the pipeline."""
    out = Path(cfg["paths"]["outputs_dir"])
    dirs = [
        out / "data_audit",
        out / "rq1" / "raw_results",
        out / "rq1" / "summary_tables",
        out / "rq1_stress_test" / "raw_results",
        out / "rq1_stress_test" / "summary_tables",
        out / "rq2" / "raw_results",
        out / "rq2" / "summary_tables",
        out / "metadata",
        Path(cfg["paths"]["checkpoints_dir"]),
        Path(cfg["paths"]["logs_dir"]),
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def load_and_prepare_train(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Load train.csv, sort chronologically, derive calendar fields, and label contiguous 1h segments."""
    df = pd.read_csv(cfg["paths"]["train_csv"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["day"] = df["datetime"].dt.day
    df["hour"] = df["datetime"].dt.hour
    df["weekday"] = df["datetime"].dt.weekday
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)

    # Start a new segment whenever consecutive timestamps are not 1 hour apart
    new_seg = (df["datetime"].diff() != pd.Timedelta(hours=1)).fillna(True)
    df["segment_id"] = new_seg.cumsum() - 1
    return df


def build_causal_lag_features(df: pd.DataFrame, series_col: str = "count_working") -> pd.DataFrame:
    """Build exact-timestamp lag and trailing rolling-mean features on a regular 1h grid."""
    dt_index = pd.DatetimeIndex(df["datetime"])
    full_grid = pd.date_range(dt_index.min(), dt_index.max(), freq="1h")
    s = pd.Series(df[series_col].values, index=dt_index).reindex(full_grid)

    s_shift1 = s.shift(1)
    return pd.DataFrame(
        {
            "lag_1h": s_shift1.reindex(dt_index).values,
            "lag_24h": s.shift(24).reindex(dt_index).values,
            "lag_168h": s.shift(168).reindex(dt_index).values,
            "rolling_mean_24h": s_shift1.rolling(24, min_periods=1).mean().reindex(dt_index).values,
            "rolling_mean_168h": s_shift1.rolling(168, min_periods=1).mean().reindex(dt_index).values,
        },
        index=df.index,
    )
