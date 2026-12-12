"""Validation checks for dataset integrity, experiment grid completeness, and summary reconciliation."""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from src.forecasting import FORECAST_FEATURE_COLS, get_chronological_splits
from src.preprocessing import load_and_prepare_train, load_config


def expected_experiment_keys(cfg):
    """Construct expected Cartesian experiment key sets for RQ1, RQ1 stress, and RQ2."""
    seeds = cfg["project"]["seed_list"]
    rq1 = {
        (pattern, float(rate), int(seed), method)
        for pattern in cfg["rq1"]["patterns"]
        for rate in cfg["rq1"]["missing_rates"]
        for seed in seeds
        for method in cfg["rq1"]["methods"]
    }
    stress = {
        (pattern, float(rate), int(seed), method)
        for pattern in cfg["rq1"]["patterns"]
        for rate in cfg["rq1"]["stress_test_rates"]
        for seed in seeds
        for method in cfg["rq1"]["methods"]
    }
    rq2 = {
        (pattern, float(rate), int(seed), imputer, model)
        for pattern in cfg["rq2"]["patterns"]
        for rate in cfg["rq2"]["missing_rates"]
        for seed in seeds
        for imputer in cfg["rq2"]["imputation_methods"]
        for model in cfg["rq2"]["forecasting_models"]
    }
    return {"rq1": rq1, "rq1_stress": stress, "rq2": rq2}


def compare_experiment_keys(df, key_columns, expected_keys):
    """Compare observed experiment keys against expected keys and count duplicates."""
    actual = set(map(tuple, df[list(key_columns)].itertuples(index=False, name=None)))
    duplicate_count = int(df.duplicated(list(key_columns)).sum())
    return {
        "expected": len(expected_keys),
        "actual": len(df),
        "duplicates": duplicate_count,
        "missing": len(expected_keys - actual),
        "unexpected": len(actual - expected_keys),
        "complete": actual == expected_keys and duplicate_count == 0,
    }


def validate_achieved_rates(df, tolerance):
    """Summarize achieved missingness rates and maximum deviation per pattern."""
    checks = []
    for pattern, group in df.groupby("pattern"):
        deviations = group["rate_deviation"].abs()
        checks.append({
            "pattern": pattern,
            "rows_checked": len(group),
            "passed": bool(deviations.le(tolerance).all()),
            "max_abs_deviation": float(deviations.max()),
            "achieved_min": float(group["achieved_missing_rate"].min()),
            "achieved_max": float(group["achieved_missing_rate"].max()),
        })
    return checks


def run_quality_control(config_path: Optional[str] = None) -> pd.DataFrame:
    """Run all result-verification checks and write `experiment_log.csv` and `quality_control_checks.csv`."""
    cfg = load_config(config_path)
    out = Path(cfg["paths"]["outputs_dir"])
    ckpt = Path(cfg["paths"]["checkpoints_dir"])
    meta_dir = out / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare_train(cfg)
    rq1 = pd.read_csv(out / "rq1" / "raw_results" / "rq1_raw_results.csv")
    rq1s = pd.read_csv(out / "rq1_stress_test" / "raw_results" / "rq1_stress_test_raw_results.csv")
    rq2 = pd.read_csv(out / "rq2" / "raw_results" / "rq2_raw_results.csv")
    rq2_ref = pd.read_csv(out / "rq2" / "summary_tables" / "rq2_complete_data_reference.csv")
    audit = pd.read_csv(out / "data_audit" / "dataset_audit.csv")
    ts_audit = pd.read_csv(out / "data_audit" / "timestamp_audit.csv")

    log_frames = [
        rq1.assign(experiment_suite="rq1_primary")[
            ["experiment_suite", "pattern", "target_missing_rate", "achieved_missing_rate", "seed", "method", "runtime_sec", "status", "error"]
        ],
        rq1s.assign(experiment_suite="rq1_stress_test")[
            ["experiment_suite", "pattern", "target_missing_rate", "achieved_missing_rate", "seed", "method", "runtime_sec", "status", "error"]
        ],
        rq2.assign(
            experiment_suite="rq2_forecasting",
            method=rq2["imputation_method"] + "+" + rq2["forecasting_model"],
            runtime_sec=rq2["imputation_runtime_sec"] + rq2["forecasting_runtime_sec"],
        )[["experiment_suite", "pattern", "target_missing_rate", "achieved_missing_rate", "seed", "method", "runtime_sec", "status", "error"]],
    ]
    pd.concat(log_frames, ignore_index=True).to_csv(meta_dir / "experiment_log.csv", index=False)

    checks = []

    def add_check(name: str, passed: bool, details: str) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "details": details})

    add_check("Input dataset loaded", len(df) == 10886 and not audit.empty, f"train.csv rows={len(df)}")
    casual_eq = bool((df["casual"] + df["registered"] == df["count"]).all())
    add_check(
        "Target identity & leakage exclusion",
        casual_eq and "casual" not in FORECAST_FEATURE_COLS and "registered" not in FORECAST_FEATURE_COLS,
        "casual+registered==count across all 10,886 rows; excluded from predictors",
    )
    add_check("Timestamp gaps classified", len(ts_audit) == 65 and df["segment_id"].nunique() == 66, "65 gaps classified; 66 contiguous segments")

    expected = expected_experiment_keys(cfg)
    rq1_keys = compare_experiment_keys(rq1, ["pattern", "target_missing_rate", "seed", "method"], expected["rq1"])
    stress_keys = compare_experiment_keys(rq1s, ["pattern", "target_missing_rate", "seed", "method"], expected["rq1_stress"])
    rq2_keys = compare_experiment_keys(rq2, ["pattern", "target_missing_rate", "seed", "imputation_method", "forecasting_model"], expected["rq2"])
    add_check("RQ1 primary key grid", rq1_keys["complete"] and rq1["status"].eq("success").all(), str(rq1_keys))
    add_check("RQ1 stress key grid", stress_keys["complete"] and rq1s["status"].eq("success").all(), str(stress_keys))
    add_check("RQ2 key grid", rq2_keys["complete"] and rq2["status"].eq("success").all(), str(rq2_keys))

    ref_models = set(cfg["rq2"]["forecasting_models"])
    actual_ref_models = set(rq2_ref["forecasting_model"])
    add_check(
        "RQ2 complete-data references",
        actual_ref_models == ref_models and len(rq2_ref) == len(ref_models) and rq2_ref["status"].eq("success").all(),
        f"expected_models={len(ref_models)}, actual_rows={len(rq2_ref)}",
    )

    splits = get_chronological_splits(df, cfg)
    add_check(
        "Chronological split ordering",
        splits["train_end"] < splits["val_start"] and splits["val_end"] < splits["test_start"],
        f"Train {splits['train_start']}..{splits['train_end']}, Val {splits['val_start']}..{splits['val_end']}, Test {splits['test_start']}..{splits['test_end']}",
    )

    rate_tolerance = float(cfg.get("validation", {}).get("missing_rate_tolerance", 0.02))
    max_dev_rq1 = float(rq1["rate_deviation"].abs().max())
    max_dev_rq2 = float(rq2["rate_deviation"].abs().max())
    add_check(
        "Primary achieved missing rates within tolerance",
        max_dev_rq1 <= rate_tolerance and max_dev_rq2 <= rate_tolerance,
        f"tolerance={rate_tolerance:.3f}; max |deviation|: RQ1={max_dev_rq1:.5f}, RQ2={max_dev_rq2:.5f}",
    )

    stress_checks = validate_achieved_rates(rq1s, rate_tolerance)
    for item in stress_checks:
        add_check(
            f"RQ1 stress achieved rate: {item['pattern']}",
            item["passed"],
            f"rows={item['rows_checked']}; achieved={item['achieved_min']:.3f}-{item['achieved_max']:.3f}; max |deviation|={item['max_abs_deviation']:.3f}; tolerance={rate_tolerance:.3f}",
        )

    raw_gmean_mae = float(rq1[rq1["method"] == "global_mean"]["mae"].mean())
    sum_df = pd.read_csv(out / "rq1" / "summary_tables" / "rq1_summary_by_method.csv")
    sum_gmean_mae = float(sum_df[sum_df["method"] == "global_mean"]["mae_mean"].iloc[0])
    add_check("Raw outputs reconcile with summary tables", bool(np.isclose(raw_gmean_mae, sum_gmean_mae)), f"global_mean MAE raw={raw_gmean_mae:.6f}, summary={sum_gmean_mae:.6f}")

    ckpt_ok = all(
        (ckpt / f).exists()
        for f in ["rq1_checkpoint.parquet", "rq1_stress_checkpoint.parquet", "rq2_checkpoint.parquet", "rq2_complete_ref.parquet"]
    )
    add_check("Parquet checkpoints present", ckpt_ok, "rq1, rq1_stress, rq2, rq2_complete_ref present")

    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(meta_dir / "quality_control_checks.csv", index=False)
    n_pass = int((checks_df["status"] == "PASS").sum())
    print(f"Quality control checks saved to {meta_dir / 'quality_control_checks.csv'} ({n_pass}/{len(checks_df)} PASSED).")
    return checks_df


if __name__ == "__main__":
    run_quality_control()
