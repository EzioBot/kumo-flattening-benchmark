# Kumo Relational Flattening Benchmark

A benchmark comparing zero-shot **Kumo Relational**, which reads several linked tables (`sdm.RelatedTables`), with **Kumo Tabular**, **LightGBM**, and **XGBoost**, which read one flattened table. The primary completed benchmark runs on RelBench `rel-trial` (`study-outcome`), with the upgraded pipeline configured to extend to `rel-f1` (`driver-dnf`) and `rel-stack` (`user-engagement`).

## Research Question

How much predictive accuracy and probability calibration is lost when multi-table data is flattened into a single table, and at what context size do tuned GBDTs overtake zero-shot Kumo Relational?

**Short answer so far:** Kumo Relational achieves the highest overall AUROC at every context size tested (`500` to `10,000`), so no overtake was observed. The gap also reflects differences in input features and model settings, not flattening alone (see [Fairness Caveats](#fairness-caveats)).

---

## What Changed (Conference-Readiness Upgrade)

This version upgrades the benchmark pipeline from a single-dataset prototype into a clean, reproducible, reviewer-ready setup:

- **RelBench 3.1.0 API Compatibility (`src/data/flatten.py`):** Replaced deprecated `relbench.datasets.get_dataset` / `relbench.tasks.get_task` imports with `relbench.load_dataset(...)` and `dataset.load_task(...)`, writing `train_flat.parquet` and `val_flat.parquet` directly to `data/processed/`.
- **Strict Leak-Free Temporal Flattening (`src/data/flatten.py`):** Added `strict_filter_past(..., allow_equal=False)` to conservatively drop missing (`NaT`) and same-timestamp history records, and explicitly dropped post-outcome columns (`completion_date`, `primary_completion_date`, `last_update_posted_date`, `why_stopped`, `overall_status`).
- **Multi-Dataset & Multi-Seed Orchestration (`configs/benchmark_config.yaml`, `scripts/run_sweep.py`):** Added config-driven orchestration supporting `rel-trial`, `rel-f1`, and `rel-stack` across multiple random seeds (`[42, 43, 44]` in the new sweep; `[42, 123, 2026]` in the completed 12-column log), plus a `--dry-run` mode to preview commands before running.
- **Canonical CSV Logging & Separated Timing (`src/metrics.py`):** Aligned the default log path to `results/logs/benchmark_logs.csv` and separated `sampling_time_sec` (CPU pandas graph building) from `fit_time_sec`, `predict_time_sec`, and `total_infer_time_sec` (GPU/model runtime) for apples-to-apples Pareto comparisons.
- **Matched Estimator & Fan-Out Ablations (`src/kumo_eval/run_tabular.py`, `src/kumo_eval/run_relational.py`):**
  - Added `--num-estimators` to `run_tabular.py` so both matched (`est=1`) and full (`est=8`) Kumo Tabular baselines can be evaluated.
  - Added `--max-neighbors` to `run_relational.py` to sweep neighbor fan-out caps (`{4, 8, 16, 32}`) and quantify truncation effects on `warm_start` entities.
- **Clean CSV Schema Separation & Fixed Plotting (`plot.ipynb`):** Separated the 240 valid 12-column rows (`results/logs/benchmark_logs_12col_clean.csv`) from the 15 appended 21-column smoke-test rows (`results/logs/benchmark_logs_21col_smoke.csv`) so `pd.read_csv()` never crashes and all three publication figures render properly.

---

## Results

All completed benchmark numbers below come from the **240 valid 12-column rows** (`results/logs/benchmark_logs_12col_clean.csv`), averaged over seeds `42`, `123`, and `2026` on the official `val` split (`n=960`).

### 1. Summary (`n_context = 10,000`, mean ± std)

| Model | AUROC ↑ | PR-AUC ↑ | Brier ↓ | ECE ↓ | Fit (s) | Infer (s) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Kumo Relational** | **0.6454 ± 0.0015** | **0.7067 ± 0.0070** | **0.2287 ± 0.0010** | **0.0383 ± 0.0120** | — | 6.60 ± 0.01 | 3,476.6 ± 3.9 |
| Kumo Tabular | 0.6037 ± 0.0015 | 0.6660 ± 0.0018 | 0.2370 ± 0.0004 | 0.0417 ± 0.0006 | — | 27.19 ± 32.92 | 2,686.9 ± 0.0 |
| XGBoost | 0.5837 ± 0.0074 | 0.6421 ± 0.0109 | 0.2407 ± 0.0020 | 0.0501 ± 0.0006 | 0.30 ± 0.10 | 0.003 | 0 (CPU) |
| LightGBM | 0.5757 ± 0.0074 | 0.6325 ± 0.0089 | 0.2466 ± 0.0020 | 0.0768 ± 0.0042 | 0.22 ± 0.11 | 0.005 | 0 (CPU) |

Compared with Kumo Tabular, Kumo Relational is **+0.0417 AUROC**, **+0.0407 PR-AUC**, and **-0.0083 Brier**.

Timing notes:
- **Kumo Relational** time in the 12-column log covers context graph construction, fit, and batched prediction (separated in the new 21-column schema via `sampling_time_sec`).
- **Kumo Tabular** time covers fit and prediction; its mean is inflated by one slow run (seed 42: `65.2 s`; other seeds: `8.6 s` and `7.7 s`).
- **GBDT** fit time covers only the final refit and excludes the 25-trial Optuna search.

### 2. Context Scaling Crossover Curve (AUROC & PR-AUC)

![Context Scaling Crossover Curve](results/figures/fig1_crossover_curve.png)

| Model | `n=500` | `n=1,000` | `n=2,500` | `n=5,000` | `n=10,000` |
|---|---:|---:|---:|---:|---:|
| **Kumo Relational** | **0.5976** | **0.6125** | **0.6263** | **0.6350** | **0.6454** |
| Kumo Tabular | 0.5730 | 0.5818 | 0.5807 | 0.5901 | 0.6037 |
| XGBoost | 0.5491 | 0.5457 | 0.5643 | 0.5595 | 0.5837 |
| LightGBM | 0.5432 | 0.5353 | 0.5592 | 0.5591 | 0.5757 |

Both Kumo models have lower calibration error (ECE) than the GBDTs at every context size, with the largest gap at `500` and `1,000` rows. Between the two Kumo models, Kumo Tabular has the lower ECE at `500`, `1,000`, and `5,000` rows.

### 3. Flattening Loss by Entity Density (`cold_start`, `medium`, `warm_start`)

![Flattening Loss by Entity Density](results/figures/fig2_flattening_loss.png)

An entity's density is its number of linked facility, intervention, condition, and sponsor records (`n_context = 10,000`, AUROC):

| Slice | Kumo Relational | Kumo Tabular | LightGBM | Relational − Tabular | Relational − LightGBM |
|---|---:|---:|---:|---:|---:|
| `cold_start` (≤2 records, `n=27`) | 0.4452 | **0.4868** | 0.4035 | -0.042 | +0.042 |
| `medium` (3–10 records, `n=440`) | **0.6253** | 0.5870 | 0.5363 | +0.038 | +0.089 |
| `warm_start` (>10 records, `n=493`) | **0.6692** | 0.6208 | 0.6081 | +0.048 | +0.061 |

The gap to Kumo Tabular is larger for `warm_start` than for `medium`. The `cold_start` slice has only `27` rows and all three models score below `0.5` there, so no strong conclusion should be drawn from it.

### 4. Compute & Efficiency Pareto Trade-off

![Compute and Efficiency Trade-off](results/figures/fig3_efficiency_pareto.png)

LightGBM and XGBoost run on CPU and predict in milliseconds, though the plotted times exclude hyperparameter search. Kumo Relational achieves the highest AUROC with the highest peak VRAM (`~3.48 GB` at `10,000` rows).

---

## Method

![Evaluation pipeline](results/figures/pipeline_diagram.png)

| | Kumo Relational | Kumo Tabular | LightGBM / XGBoost |
|---|---|---|---|
| Input | Linked RelBench tables | Flattened table | Flattened table |
| Settings | 2 hops, `max_neighbors` sweep `{4, 8, 16, 32}`, `est=1`, query batch `256` | `est=1` (matched) and `est=8` (full), query batch `512`, float16 autocast | 25 Optuna trials, 3-fold CV strictly inside `train`, 300 trees in final refit |

- **Context rows:** `n_context` rows are sampled from `train` with the run's seed.
- **Time filtering:** Linked records dated after the prediction timestamp (and `NaT` history timestamps) are dropped.
- **Graph construction:** `sdm.RelatedTables` is built in pure pandas, so `pyg-lib` is not required.
- **Metrics:** AUROC, PR-AUC, Brier score, and ECE (15 bins) from `src/metrics.py`.

---

## Setup

Tested on Ubuntu 26.04 LTS with an NVIDIA RTX 3060 (12 GB). Python 3.11+ is required.

```bash
git clone [https://github.com/EzioBot/kumo-flattening-benchmark.git](https://github.com/EzioBot/kumo-flattening-benchmark.git)
cd kumo-flattening-benchmark
python3 -m venv .venv
source .venv/bin/activate

pip install torch==2.16.0 --index-url [https://download.pytorch.org/whl/cu132](https://download.pytorch.org/whl/cu132)
pip install structured-data-models==0.4.0 relbench==3.1.0 \
    pandas numpy pyarrow pyyaml tqdm scikit-learn \
    lightgbm xgboost optuna matplotlib jupyter