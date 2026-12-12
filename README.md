# A Critical Evaluation of Data Imputation Strategies and Their Impact on Bike-Sharing Demand Prediction

**Module:** COS7049-B Statistical Applications of Industrial Big Data — University of Bradford

## 1. Project Overview

Urban bike-sharing demand telemetry is frequently disrupted by sensor outages, communication drops, and maintenance windows. This repository contains the source code, input datasets, resumable Parquet checkpoints, and experimental result tables for an independent, leak-free empirical benchmark evaluating missing-data reconstruction strategies and their downstream impact on hourly bike-sharing demand forecasting.

*(Note: This study is motivated by the research context of bike-sharing demand recovery, but it is an independent empirical study on aggregate city-wide hourly data and does **not** implement or reproduce the DBiker architecture.)*

## 2. Research Objectives and Research Questions

- **RQ1 (Missing-Data Reconstruction):** How do statistical, temporal, seasonal, and contextual machine-learning imputation methods compare when reconstructing missing hourly bike-sharing demand under different missingness patterns and rates?
- **RQ2 (Downstream Demand Forecasting):** How does the choice of training-history imputation strategy affect downstream hourly bike-sharing demand forecasting accuracy and peak-hour robustness across statistical and machine-learning forecasting models?

## 3. Dataset Description

The repository uses the Kaggle Bike Sharing Demand dataset in `data/original/`:

- `data/original/train.csv` (`10,886` hourly rows covering days `1–19` of each month from `2011-01-01 00:00:00` to `2012-12-19 23:00:00`; `0` nulls, `0` duplicates; `66` contiguous 1-hour segments). The target variable is `count`. Because `casual + registered == count` holds for all `10,886` rows, `casual` and `registered` are strictly excluded from all imputation and forecasting predictors.
- `data/original/test.csv` (`6,493` unlabelled rows covering days `20–end` of each month), used by `src/data_audit.py` to separate structural competition splits from the `58` genuinely missing hours (`42` gaps) inside the `days 1–19` training window.
- `data/original/sampleSubmission.csv` (`6,493` rows), verified during dataset auditing.

## 4. Imputation Methods

All nine imputation methods are implemented in `src/imputers.py` (`IMPUTER_REGISTRY`):

1. `global_mean` — Replaces missing values with the mean of observed `count`.
2. `global_median` — Replaces missing values with the median of observed `count`.
3. `hour_mean` — Conditional mean grouped by `hour` (`0–23`), with global mean fallback.
4. `hour_daytype_mean` — Conditional mean grouped by `(hour, workingday)`, with `hour` and global mean fallbacks.
5. `hour_weekday_mean` — Hierarchical group-mean estimator: `(hour, weekday)` (if `count >= 3`) → `(hour, workingday)` → `hour` → global mean.
6. `linear_interpolation` — Segment-aware internal linear interpolation (`limit_area="inside"`) within contiguous `segment_id`s, with hierarchical fallback at segment edges.
7. `forward_fill` — Causal forward fill within contiguous `segment_id`s, with hierarchical fallback for leading segment gaps.
8. `seasonal_168h` — Exact-timestamp weekly lag lookup (`t − 168h`) on a regular 1-hour grid, cascading to `t − 336h` and hierarchical fallback.
9. `knn_regression` — Distance-weighted `KNeighborsRegressor` (`k = min(7, n_obs)`, Euclidean distance, `StandardScaler` fitted strictly on unmasked rows) over 11 calendar/weather features, clipped to `>= 0`.

## 5. Forecasting Models

Five forecasting models are evaluated in `src/forecasting.py`:

1. `seasonal_naive` — Uses `lag_168h` with `lag_24h` and training-mean fallbacks.
2. `ridge_regression` — `SimpleImputer(median)` + `StandardScaler` + `Ridge` with `alpha` selected from `[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]` via validation MAE.
3. `random_forest` — `RandomForestRegressor` (`n_estimators=200`, `max_depth=16`, `min_samples_leaf=5`, `random_state=42`).
4. `xgboost` — `XGBRegressor` (`n_estimators=250`, `max_depth=6`, `learning_rate=0.05`, `random_state=42`, `xgboost==2.1.4`).
5. `sarimax` — Univariate `SARIMAX` (`order=(1,0,0)`, `seasonal_order=(1,0,0,24)`, `maxiter=50`, `statsmodels==0.14.4`) fitted on a regular 1-hour training grid and updated across validation/test without refitting (`append(..., refit=False)` and `get_prediction(..., dynamic=False)`).

## 6. Experimental Design

- **RQ1 Primary & Stress Suites:** All `9` imputers × `3` patterns (`mcar`, `block_6h`, `block_24h`) × `3` rates (`10%`, `30%`, `50%`) × `20` fixed seeds = **`1,620` primary runs**, plus a **`540`-run** `90%` requested-rate stress suite. Shared masks per `(pattern, rate, seed)` ensure fair paired comparisons. Metrics: `MAE`, `RMSE`, `MBE`, `SDR`, masked/full Pearson $r$, and runtime.
- **RQ2 Forecasting Suite:** Chronological `70% / 15% / 15%` split (`7,620` train / `1,632` val / `1,634` test hours) performed **prior** to masking and imputation. Artificial missingness (`mcar`, `block_24h` × `10%`, `30%`, `50%` × `20` seeds) is injected strictly into training history and reconstructed by **five methodologically diverse imputers**: `global_mean`, `hour_weekday_mean`, `linear_interpolation`, `seasonal_168h` (replacing `hour_mean` to avoid group-mean overlap and test the strongest RQ1 reconstructor downstream), and `knn_regression`. Across `5` models, this yields **`3,000` runs** plus **`5` complete-data reference runs**. Evaluation uses fixed-parameter, one-step-ahead test predictions conditioned on actual prior observations (`MAE`, `RMSE`, `R²`, `MBE`, and peak-hour metrics over training-identified peak hours `[8, 16, 17, 18, 19]`).

## 7. Main Findings (Verified Results)

- **RQ1 Reconstruction (`results/rq1/`):** `seasonal_168h` achieves the lowest overall MAE (**57.69 ± 3.93**; RMSE `94.43`, SDR `0.971`), ahead of `hour_daytype_mean` (`70.37`) and `hour_weekday_mean` (`70.77`), and leads under `block_6h` (`58.61`) and `block_24h` (`56.37`). `linear_interpolation` performs best under `mcar` (`48.87` overall MCAR MAE) but degrades to `177.69` MAE on `block_24h`.
- **RQ2 Downstream Forecasting (`results/rq2/`):** On complete data, `xgboost` (`40.54` MAE, $R^2 = 0.8982$) and `random_forest` (`42.79` MAE, $R^2 = 0.8834$) lead `sarimax` (`55.56`), `ridge_regression` (`63.55`), and `seasonal_naive` (`68.93`). Across all `3,000` masked+imputed runs, **`seasonal_168h`** achieves the lowest average forecasting MAE (**56.52 ± 9.59**, $R^2 = 0.8075$, peak MAE `106.81`), outperforming `hour_weekday_mean` (`57.93`), `knn_regression` (`59.89`), `linear_interpolation` (`59.92`), and `global_mean` (`67.51`). Peak-hour MAE is roughly double overall MAE across all five models, with negative peak MBE indicating systematic rush-hour under-prediction.

## 8. Repository Structure

```text
GITHUB_SUBMISSION/
├── README.md
├── config.yaml
├── requirements.txt
├── data/
│   └── original/
│       ├── train.csv
│       ├── test.csv
│       └── sampleSubmission.csv
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── data_audit.py
│   ├── masking.py
│   ├── imputers.py
│   ├── imputation_metrics.py
│   ├── forecasting.py
│   ├── forecasting_metrics.py
│   ├── experiment_runner.py
│   └── quality_control.py
├── tests/
│   └── test_benchmark_integrity.py
├── checkpoints/
│   ├── rq1_checkpoint.parquet
│   ├── rq1_stress_checkpoint.parquet
│   ├── rq2_checkpoint.parquet
│   └── rq2_complete_ref.parquet
└── results/
    ├── data_audit/
    ├── metadata/
    ├── rq1/
    │   ├── raw_results/
    │   └── summary_tables/
    ├── rq1_stress_test/
    │   ├── raw_results/
    │   └── summary_tables/
    └── rq2/
        ├── raw_results/
        └── summary_tables/
```

## 9. Dependencies and Installation

Verified on Python 3.9 (`macOS arm64`) with pinned dependencies in `requirements.txt`. On macOS, `xgboost==2.1.4` requires the OpenMP runtime:

```bash
brew install libomp
```

Create and activate a virtual environment inside `GITHUB_SUBMISSION/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 10. Execution Instructions

Run all commands from `GITHUB_SUBMISSION/`:

```bash
# 1. Run automated unit and integrity tests (11 tests)
PYTHONPATH=. pytest -q

# 2. Run dataset and timestamp gap audit (writes results/data_audit/)
PYTHONPATH=. python -m src.data_audit

# 3. Regenerate all RQ1 and RQ2 summary tables from existing checkpoints
PYTHONPATH=. python -m src.experiment_runner --mode stats

# 4. Run quality-control verification (writes results/metadata/)
PYTHONPATH=. python -m src.quality_control

# 5. Run lightweight smoke test (writes checkpoints/smoke_*.parquet)
PYTHONPATH=. python -m src.experiment_runner --mode smoke

# 6. Run or resume full RQ1 / RQ2 suites (add --force to recompute from scratch)
PYTHONPATH=. python -m src.experiment_runner --mode rq1
PYTHONPATH=. python -m src.experiment_runner --mode rq2
```

## 11. Important Limitations

- **90% stress-test block under-attainment:** Because `generate_mask()` places non-overlapping blocks greedily within the `66` contiguous segments, the nominal `90%` stress suite achieved `90.00%` for `mcar`, `76.5%–78.9%` for `block_6h`, and `69.0%–71.7%` for `block_24h`. These block stress conditions are flagged in `results/metadata/quality_control_checks.csv` and must not be interpreted as uniform `90%` outages.
- **Aggregate city-wide telemetry:** `train.csv` contains city-wide hourly aggregates without station IDs or spatial graph structure.
- **Retrospective RQ1 vs. rolling RQ2:** RQ1 interpolation and group-mean/KNN fits use unmasked observations across the evaluation series; RQ2 uses a rolling one-step-ahead protocol with observed prior validation/test demand rather than forecasting through sustained test-period outages.
- **Single-dataset seed design:** The 20 random seeds sample mask-generation variability on one fixed historical dataset, not 20 independent cities or datasets.

## Additional Results and Future Statistical Analysis

Some supplementary statistical results and related columns may be retained in the repository for reference purposes. These results are outside the scope of the main coursework analysis and are not used to support the conclusions presented in the report. However, they may provide useful information for future investigation, particularly if the project is extended towards practical applications in bike-sharing management. Further work could explore these results to provide additional insight into the reliability and practical significance of the evaluated methods.
