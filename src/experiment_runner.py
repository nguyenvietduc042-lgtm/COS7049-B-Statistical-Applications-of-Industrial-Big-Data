"""Experiment runner for RQ1 and RQ2 with Parquet checkpointing and summary aggregation."""

import argparse
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.forecasting import (
    get_chronological_splits,
    identify_peak_hours_from_train,
    prepare_forecasting_features,
    run_forecasting_model,
)
from src.forecasting_metrics import compute_forecasting_metrics
from src.imputation_metrics import compute_imputation_metrics
from src.imputers import IMPUTER_REGISTRY
from src.masking import generate_mask
from src.preprocessing import ensure_directories, load_and_prepare_train, load_config


def _checkpoint_key(row: Dict[str, Any], columns: Tuple[str, ...]) -> tuple:
    values = [row[column] for column in columns]
    values[1] = float(values[1])
    values[2] = int(values[2])
    return tuple(values)


def _successful_keys(df: pd.DataFrame, columns: Tuple[str, ...]) -> set:
    if df.empty:
        return set()
    return {
        _checkpoint_key(row, columns)
        for row in df.loc[df["status"] == "success", columns].to_dict("records")
    }


def _store_result(results: List[Dict[str, Any]], record: Dict[str, Any], columns: Tuple[str, ...]) -> None:
    """Replace an earlier failed attempt for the same key or append a new record."""
    key = _checkpoint_key(record, columns)
    for index, previous in enumerate(results):
        if _checkpoint_key(previous, columns) == key:
            results[index] = record
            return
    results.append(record)


def run_rq1_suite(
    df: pd.DataFrame,
    cfg: Dict[str, Any],
    rates: List[float],
    patterns: List[str],
    seeds: List[int],
    methods: List[str],
    checkpoint_path: Path,
    is_stress: bool = False,
    force: bool = False,
) -> pd.DataFrame:
    """Run RQ1 reconstruction experiments with shared masks per (pattern, rate, seed)."""
    y_true = df["count"].to_numpy(dtype=float)
    df_clean = df.drop(columns=["casual", "registered"]).copy()
    eligible = np.ones(len(df), dtype=bool)
    dataset_version = cfg["project"]["dataset_version"]

    existing_df = pd.DataFrame()
    key_columns = ("pattern", "target_missing_rate", "seed", "method")
    done_keys = set()
    if checkpoint_path.exists() and not force:
        existing_df = pd.read_parquet(checkpoint_path)
        done_keys = _successful_keys(existing_df, key_columns)

    results: List[Dict[str, Any]] = existing_df.to_dict("records") if not existing_df.empty else []
    total = len(patterns) * len(rates) * len(seeds) * len(methods)
    pbar = tqdm(total=total, desc="RQ1 Stress" if is_stress else "RQ1 Primary", unit="run")

    batch_counter = 0
    for pattern in patterns:
        for rate in rates:
            for seed in seeds:
                mask, mask_meta = generate_mask(df_clean, eligible, pattern, rate, seed)
                df_masked = df_clean.copy()
                df_masked.loc[mask, "count"] = np.nan

                for method in methods:
                    key = (pattern, float(rate), int(seed), method)
                    if key in done_keys:
                        pbar.update(1)
                        continue

                    t0 = time.perf_counter()
                    try:
                        y_imp = IMPUTER_REGISTRY[method](df_masked, cfg)
                        runtime_s = time.perf_counter() - t0
                        metrics = compute_imputation_metrics(y_true, y_imp, mask)
                        status = "success"
                        err_msg = ""
                    except Exception as exc:
                        runtime_s = time.perf_counter() - t0
                        metrics = {k: np.nan for k in ["mae", "rmse", "mbe", "sdr", "std_imputed_masked", "pearson_r_masked", "pearson_r_full"]}
                        status = "failed"
                        err_msg = f"{type(exc).__name__}: {exc}"
                        with open(Path(cfg["paths"]["logs_dir"]) / "experiment_errors.log", "a", encoding="utf-8") as lf:
                            lf.write(f"[RQ1] {key} -> {err_msg}\n{traceback.format_exc()}\n")

                    record = {
                        "dataset_version": dataset_version,
                        "is_stress_test": is_stress,
                        "pattern": pattern,
                        "target_missing_rate": float(rate),
                        "achieved_missing_rate": mask_meta["achieved_rate"],
                        "rate_deviation": mask_meta["deviation"],
                        "n_masked": mask_meta["n_masked"],
                        "n_blocks": mask_meta["n_blocks"],
                        "seed": int(seed),
                        "method": method,
                        "runtime_sec": runtime_s,
                        "status": status,
                        "error": err_msg,
                        **metrics,
                    }
                    _store_result(results, record, key_columns)
                    if status == "success":
                        done_keys.add(key)
                    batch_counter += 1
                    pbar.update(1)

                    if batch_counter % 90 == 0:
                        pd.DataFrame(results).to_parquet(checkpoint_path, index=False)

    pbar.close()
    res_df = pd.DataFrame(results)
    res_df.to_parquet(checkpoint_path, index=False)
    return res_df


def run_rq2_suite(
    df: pd.DataFrame,
    cfg: Dict[str, Any],
    rates: List[float],
    patterns: List[str],
    seeds: List[int],
    imp_methods: List[str],
    fc_models: List[str],
    checkpoint_path: Path,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run RQ2 forecasting experiments and complete-data baseline references."""
    splits = get_chronological_splits(df, cfg)
    train_idx = splits["train_idx"]
    test_idx = splits["test_idx"]
    y_true_all = df["count"].to_numpy(dtype=float)
    y_test_true = y_true_all[test_idx]

    peak_hours = identify_peak_hours_from_train(df, train_idx, quantile=float(cfg["rq2"]["peak_hour_quantile"]))
    is_peak_test = df.iloc[test_idx]["hour"].isin(peak_hours).to_numpy()

    y_train_complete = y_true_all[train_idx].copy()
    X_complete = prepare_forecasting_features(df, y_train_complete, splits)
    ref_rows = []
    for fc_model in fc_models:
        t0 = time.perf_counter()
        preds, params = run_forecasting_model(fc_model, X_complete, y_train_complete, y_true_all, splits, cfg)
        rt = time.perf_counter() - t0
        m = compute_forecasting_metrics(y_test_true, preds, is_peak_test)
        ref_rows.append({
            "dataset_version": cfg["project"]["dataset_version"],
            "condition": "complete_data_reference",
            "forecasting_model": fc_model,
            "model_params": str(params),
            "peak_hours": str(peak_hours),
            "train_start": splits["train_start"],
            "train_end": splits["train_end"],
            "val_start": splits["val_start"],
            "val_end": splits["val_end"],
            "test_start": splits["test_start"],
            "test_end": splits["test_end"],
            "runtime_sec": rt,
            "status": "success",
            **m,
        })
    ref_df = pd.DataFrame(ref_rows)

    df_train_clean = df.iloc[train_idx].drop(columns=["casual", "registered"]).copy().reset_index(drop=True)
    eligible_train = np.ones(len(df_train_clean), dtype=bool)

    existing_df = pd.DataFrame()
    key_columns = ("pattern", "target_missing_rate", "seed", "imputation_method", "forecasting_model")
    done_keys = set()
    if checkpoint_path.exists() and not force:
        existing_df = pd.read_parquet(checkpoint_path)
        done_keys = _successful_keys(existing_df, key_columns)

    results: List[Dict[str, Any]] = existing_df.to_dict("records") if not existing_df.empty else []
    total = len(patterns) * len(rates) * len(seeds) * len(imp_methods) * len(fc_models)
    pbar = tqdm(total=total, desc="RQ2 Forecasting", unit="run")
    batch_counter = 0

    for pattern in patterns:
        for rate in rates:
            for seed in seeds:
                mask_train, mask_meta = generate_mask(df_train_clean, eligible_train, pattern, rate, seed)
                df_train_masked = df_train_clean.copy()
                df_train_masked.loc[mask_train, "count"] = np.nan

                for imp_method in imp_methods:
                    if all((pattern, float(rate), int(seed), imp_method, fm) in done_keys for fm in fc_models):
                        pbar.update(len(fc_models))
                        continue

                    t_imp0 = time.perf_counter()
                    imputation_finished = False
                    try:
                        y_train_imp = IMPUTER_REGISTRY[imp_method](df_train_masked, cfg)
                        imp_rt = time.perf_counter() - t_imp0
                        imputation_finished = True
                        X_full = prepare_forecasting_features(df, y_train_imp, splits)
                        imp_error = ""
                    except Exception as exc:
                        if not imputation_finished:
                            imp_rt = time.perf_counter() - t_imp0
                        y_train_imp = None
                        X_full = None
                        imp_error = f"{type(exc).__name__}: {exc}"
                        with open(Path(cfg["paths"]["logs_dir"]) / "experiment_errors.log", "a", encoding="utf-8") as lf:
                            lf.write(f"[RQ2 imputation] {(pattern, rate, seed, imp_method)} -> {imp_error}\n{traceback.format_exc()}\n")

                    for fc_model in fc_models:
                        key = (pattern, float(rate), int(seed), imp_method, fc_model)
                        if key in done_keys:
                            pbar.update(1)
                            continue

                        t_fc0 = time.perf_counter()
                        if imp_error:
                            fc_rt = 0.0
                            params = {}
                            metrics = {k: np.nan for k in ["mae", "rmse", "r2", "mbe", "peak_mae", "peak_rmse", "peak_mbe"]}
                            status = "failed"
                            err_msg = f"Imputation failed: {imp_error}"
                        else:
                            try:
                                preds, params = run_forecasting_model(fc_model, X_full, y_train_imp, y_true_all, splits, cfg)
                                fc_rt = time.perf_counter() - t_fc0
                                metrics = compute_forecasting_metrics(y_test_true, preds, is_peak_test)
                                status = "success"
                                err_msg = ""
                            except Exception as exc:
                                fc_rt = time.perf_counter() - t_fc0
                                params = {}
                                metrics = {k: np.nan for k in ["mae", "rmse", "r2", "mbe", "peak_mae", "peak_rmse", "peak_mbe"]}
                                status = "failed"
                                err_msg = f"{type(exc).__name__}: {exc}"
                                with open(Path(cfg["paths"]["logs_dir"]) / "experiment_errors.log", "a", encoding="utf-8") as lf:
                                    lf.write(f"[RQ2] {key} -> {err_msg}\n{traceback.format_exc()}\n")

                        record = {
                            "dataset_version": cfg["project"]["dataset_version"],
                            "pattern": pattern,
                            "target_missing_rate": float(rate),
                            "achieved_missing_rate": mask_meta["achieved_rate"],
                            "rate_deviation": mask_meta["deviation"],
                            "seed": int(seed),
                            "imputation_method": imp_method,
                            "forecasting_model": fc_model,
                            "model_params": str(params),
                            "imputation_runtime_sec": imp_rt,
                            "forecasting_runtime_sec": fc_rt,
                            "status": status,
                            "error": err_msg,
                            **metrics,
                        }
                        _store_result(results, record, key_columns)
                        if status == "success":
                            done_keys.add(key)
                        batch_counter += 1
                        pbar.update(1)

                        if batch_counter % 45 == 0:
                            pd.DataFrame(results).to_parquet(checkpoint_path, index=False)

    pbar.close()
    res_df = pd.DataFrame(results)
    res_df.to_parquet(checkpoint_path, index=False)
    return res_df, ref_df


def aggregate_and_save_outputs(cfg: Dict[str, Any]) -> None:
    """Export raw CSVs and grouped summary tables from checkpoints."""
    out = Path(cfg["paths"]["outputs_dir"])
    ckpt = Path(cfg["paths"]["checkpoints_dir"])

    rq1_ckpt = ckpt / "rq1_checkpoint.parquet"
    if rq1_ckpt.exists():
        rq1 = pd.read_parquet(rq1_ckpt)
        rq1.to_csv(out / "rq1" / "raw_results" / "rq1_raw_results.csv", index=False)

        agg_spec = {
            "mae": ["mean", "std"],
            "rmse": ["mean", "std"],
            "mbe": ["mean", "std"],
            "sdr": ["mean", "std"],
            "pearson_r_masked": ["mean", "std"],
            "pearson_r_full": ["mean"],
            "runtime_sec": ["mean", "std"],
        }

        def flatten_agg(g_cols: List[str], fname: str, df_in: pd.DataFrame, subdir: Path) -> None:
            s = df_in.groupby(g_cols).agg(agg_spec)
            s.columns = ["_".join(c for c in col if c) for col in s.columns]
            s.reset_index().to_csv(subdir / fname, index=False)

        flatten_agg(["method"], "rq1_summary_by_method.csv", rq1, out / "rq1" / "summary_tables")
        flatten_agg(["method", "target_missing_rate"], "rq1_summary_by_missing_rate.csv", rq1, out / "rq1" / "summary_tables")
        flatten_agg(["method", "pattern"], "rq1_summary_by_pattern.csv", rq1, out / "rq1" / "summary_tables")
        flatten_agg(["pattern", "target_missing_rate", "method"], "rq1_summary_full_grid.csv", rq1, out / "rq1" / "summary_tables")

    rq1_s_ckpt = ckpt / "rq1_stress_checkpoint.parquet"
    if rq1_s_ckpt.exists():
        rq1s = pd.read_parquet(rq1_s_ckpt)
        rq1s.to_csv(out / "rq1_stress_test" / "raw_results" / "rq1_stress_test_raw_results.csv", index=False)
        s_sum = rq1s.groupby(["pattern", "target_missing_rate", "method"]).agg({
            "mae": ["mean", "std"],
            "rmse": ["mean", "std"],
            "mbe": ["mean"],
            "sdr": ["mean"],
            "pearson_r_masked": ["mean"],
            "runtime_sec": ["mean"],
        })
        s_sum.columns = ["_".join(col) for col in s_sum.columns]
        s_sum.reset_index().to_csv(out / "rq1_stress_test" / "summary_tables" / "rq1_stress_test_summary.csv", index=False)

    rq2_ckpt = ckpt / "rq2_checkpoint.parquet"
    rq2_ref_ckpt = ckpt / "rq2_complete_ref.parquet"
    if rq2_ckpt.exists():
        rq2 = pd.read_parquet(rq2_ckpt)
        rq2.to_csv(out / "rq2" / "raw_results" / "rq2_raw_results.csv", index=False)

        if rq2_ref_ckpt.exists():
            ref = pd.read_parquet(rq2_ref_ckpt)
            ref.to_csv(out / "rq2" / "summary_tables" / "rq2_complete_data_reference.csv", index=False)

        rq2_agg = {
            "mae": ["mean", "std"],
            "rmse": ["mean", "std"],
            "r2": ["mean", "std"],
            "mbe": ["mean", "std"],
            "peak_mae": ["mean", "std"],
            "peak_rmse": ["mean"],
            "peak_mbe": ["mean"],
        }

        def flatten_rq2(g_cols: List[str], fname: str) -> None:
            s = rq2.groupby(g_cols).agg(rq2_agg)
            s.columns = ["_".join(col) for col in s.columns]
            s.reset_index().to_csv(out / "rq2" / "summary_tables" / fname, index=False)

        flatten_rq2(["imputation_method"], "rq2_summary_by_method.csv")
        flatten_rq2(["forecasting_model"], "rq2_summary_by_model.csv")
        flatten_rq2(["imputation_method", "forecasting_model", "target_missing_rate"], "rq2_summary_by_missing_rate.csv")
        flatten_rq2(["imputation_method", "forecasting_model", "pattern"], "rq2_summary_by_pattern.csv")
        flatten_rq2(["forecasting_model", "pattern", "target_missing_rate", "imputation_method"], "rq2_summary_full_grid.csv")

        peak_tbl = rq2.groupby(["forecasting_model", "pattern", "target_missing_rate", "imputation_method"])[
            ["mae", "peak_mae", "rmse", "peak_rmse", "mbe", "peak_mbe"]
        ].mean().reset_index()
        peak_tbl["peak_minus_overall_mae"] = peak_tbl["peak_mae"] - peak_tbl["mae"]
        peak_tbl.to_csv(out / "rq2" / "summary_tables" / "rq2_peak_hour_analysis.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RQ1 imputation and RQ2 forecasting experiments.")
    parser.add_argument("--mode", choices=["smoke", "rq1", "rq2", "stats", "all"], required=True)
    parser.add_argument("--force", action="store_true", help="Overwrite existing checkpoints")
    args = parser.parse_args()

    cfg = load_config()
    ensure_directories(cfg)
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])

    if args.mode == "stats":
        aggregate_and_save_outputs(cfg)
        print("Raw results and summary tables updated from checkpoints.")
        return

    df = load_and_prepare_train(cfg)

    if args.mode == "smoke":
        seeds = cfg["rq2"]["smoke_test_subset"]["seeds"]
        rates = cfg["rq2"]["smoke_test_subset"]["missing_rates"]
        run_rq1_suite(
            df, cfg, rates=rates, patterns=cfg["rq1"]["patterns"], seeds=seeds,
            methods=cfg["rq1"]["methods"], checkpoint_path=ckpt_dir / "smoke_rq1.parquet",
            is_stress=False, force=True,
        )
        _, ref_df = run_rq2_suite(
            df, cfg, rates=rates, patterns=cfg["rq2"]["patterns"], seeds=seeds,
            imp_methods=cfg["rq2"]["imputation_methods"], fc_models=cfg["rq2"]["forecasting_models"],
            checkpoint_path=ckpt_dir / "smoke_rq2.parquet", force=True,
        )
        ref_df.to_parquet(ckpt_dir / "smoke_rq2_ref.parquet", index=False)
        print("Smoke test completed.")
        return

    if args.mode in ("rq1", "all"):
        run_rq1_suite(
            df, cfg, rates=cfg["rq1"]["missing_rates"], patterns=cfg["rq1"]["patterns"],
            seeds=cfg["project"]["seed_list"], methods=cfg["rq1"]["methods"],
            checkpoint_path=ckpt_dir / "rq1_checkpoint.parquet", is_stress=False, force=args.force,
        )
        run_rq1_suite(
            df, cfg, rates=cfg["rq1"]["stress_test_rates"], patterns=cfg["rq1"]["patterns"],
            seeds=cfg["project"]["seed_list"], methods=cfg["rq1"]["methods"],
            checkpoint_path=ckpt_dir / "rq1_stress_checkpoint.parquet", is_stress=True, force=args.force,
        )

    if args.mode in ("rq2", "all"):
        _, ref_df = run_rq2_suite(
            df, cfg, rates=cfg["rq2"]["missing_rates"], patterns=cfg["rq2"]["patterns"],
            seeds=cfg["project"]["seed_list"], imp_methods=cfg["rq2"]["imputation_methods"],
            fc_models=cfg["rq2"]["forecasting_models"],
            checkpoint_path=ckpt_dir / "rq2_checkpoint.parquet", force=args.force,
        )
        ref_df.to_parquet(ckpt_dir / "rq2_complete_ref.parquet", index=False)

    if args.mode in ("rq1", "rq2", "all"):
        aggregate_and_save_outputs(cfg)
        print("Raw results and summary tables updated.")


if __name__ == "__main__":
    main()
