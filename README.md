# Kumo Relational Flattening Benchmark

A benchmark comparing zero-shot **Kumo Relational**, which reads several linked tables (`sdm.RelatedTables`), with **Kumo Tabular**, **LightGBM**, and **XGBoost**, which read one flattened table. The completed benchmark evaluates RelBench `rel-trial` (`study-outcome`), while the upgraded pipeline is configured to extend to `rel-f1` (`driver-dnf`) and `rel-stack` (`user-engagement`).

## Research Question

How much predictive accuracy and probability calibration is lost when multi-table data is flattened into a single table, and at what context size do tuned GBDTs overtake zero-shot Kumo Relational?

**Short answer:** On `rel-trial` (`study-outcome`), Kumo Relational achieves the highest overall AUROC and PR-AUC at every context size tested (`500` to `10,000`), so no overtake was observed. As context scales from `500` to `10,000`, Kumo Relational widens its AUROC margin over Kumo Tabular from `+0.0246` to `+0.0417` and over XGBoost from `+0.0485` to `+0.0617`. Part of this gap also reflects differences in input features, estimator counts, and fan-out truncation (addressed in the upgraded benchmark scripts; see [Fairness Caveats](#limitations--fairness-caveats)).

## Results

All completed benchmark numbers below come from the **240 valid 12-column rows** (`results/logs/benchmark_logs_12col_clean.csv`), averaged over seeds `42`, `123`, and `2026` on the official temporal `val` split (`n = 960`, as RelBench 3.x hides `test` labels). The 15 appended 21-column smoke-test rows were separated into `results/logs/benchmark_logs_21col_smoke.csv` so all plots and metrics load cleanly.

**Evaluation Protocol Note:** Hyperparameter tuning for GBDTs (3-fold StratifiedKFold CV) is performed **strictly inside `train`**, with zero tuning on `val`.

### 1. Summary (`n_context = 10,000`, mean ± std)

| Model | AUROC ↑ | PR-AUC ↑ | Brier ↓ | ECE ↓ | Fit (s) | Infer (s) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Kumo Relational** | **0.6454 ± 0.0015** | **0.7067 ± 0.0070** | **0.2287 ± 0.0010** | **0.0383 ± 0.0120** | — | 6.60 ± 0.01 | 3,476.6 ± 3.9 |
| Kumo Tabular | 0.6037 ± 0.0015 | 0.6660 ± 0.0018 | 0.2370 ± 0.0004 | 0.0417 ± 0.0006 | — | 27.19 ± 32.92 | 2,686.9 ± 0.0 |
| XGBoost | 0.5837 ± 0.0074 | 0.6421 ± 0.0109 | 0.2407 ± 0.0020 | 0.0501 ± 0.0006 | 0.30 ± 0.10 | 0.003 | 0 (CPU) |
| LightGBM | 0.5757 ± 0.0074 | 0.6325 ± 0.0089 | 0.2466 ± 0.0020 | 0.0768 ± 0.0042 | 0.22 ± 0.11 | 0.005 | 0 (CPU) |

Compared with Kumo Tabular at `n_context = 10,000`, Kumo Relational is **+0.0417 AUROC**, **+0.0407 PR-AUC**, **-0.0083 Brier**, and **-0.0034 ECE**.

**Timing comparability notes:**
- In the 12-column log, **Kumo Relational** time combines CPU pandas graph sampling, fit, and batched prediction. In the upgraded 21-column schema (`src/metrics.py`), `sampling_time_sec` is separated from `fit_time_sec` and `predict_time_sec`.
- **Kumo Tabular** time covers fit and prediction; its mean is inflated by one slow run (seed `42`: `65.2 s`; other seeds: `8.6 s` and `7.7 s`).
- **GBDT** fit time covers only the final refit and excludes the 25-trial Optuna search.

### 2. Context Scaling Crossover Curve (AUROC & PR-AUC)

![Context Scaling Crossover Curve](results/figures/fig1_crossover_curve.png)

Validation AUROC across context sizes (`3` seeds):

| Model | `n=500` | `n=1,000` | `n=2,500` | `n=5,000` | `n=10,000` |
|---|---:|---:|---:|---:|---:|
| **Kumo Relational** | **0.5976** | **0.6125** | **0.6263** | **0.6350** | **0.6454** |
| Kumo Tabular | 0.5730 | 0.5818 | 0.5807 | 0.5901 | 0.6037 |
| XGBoost | 0.5491 | 0.5457 | 0.5643 | 0.5595 | 0.5837 |
| LightGBM | 0.5432 | 0.5353 | 0.5592 | 0.5591 | 0.5757 |

Both Kumo models achieve lower calibration error (ECE) than the GBDTs at every context size, with the largest gap at `500` and `1,000` rows. Between the two Kumo models, Kumo Tabular achieves lower ECE at `500`, `1,000`, and `5,000` rows, while Kumo Relational is slightly lower at `10,000` rows.

### 3. Flattening Loss by Entity Density (`cold_start`, `medium`, `warm_start`)

![Flattening Loss by Entity Density](results/figures/fig2_flattening_loss.png)

Entity density is defined by the number of linked facility, intervention, condition, and sponsor records (`n_context = 10,000`, AUROC):

| Slice | Kumo Relational | Kumo Tabular | LightGBM | Relational − Tabular | Relational − LightGBM |
|---|---:|---:|---:|---:|---:|
| `cold_start` (≤2 records, `n=27`) | 0.4452 | **0.4868** | 0.4035 | -0.042 | +0.042 |
| `medium` (3–10 records, `n=440`) | **0.6253** | 0.5870 | 0.5363 | +0.038 | +0.089 |
| `warm_start` (>10 records, `n=493`) | **0.6692** | 0.6208 | 0.6081 | +0.048 | +0.061 |

The advantage of native relational execution over Kumo Tabular grows monotonically with entity density (`+0.038` on `medium` vs. `+0.048` on `warm_start`). The `cold_start` slice has only `27` rows and all models score below `0.50` there, so no strong conclusion should be drawn from it.

### 4. Compute & Efficiency Pareto Trade-off

![Compute and Efficiency Trade-off](results/figures/fig3_efficiency_pareto.png)

LightGBM and XGBoost run on CPU and predict in milliseconds, though the plotted times exclude hyperparameter search. Kumo Relational achieves the highest overall AUROC (`0.6454`) at the cost of the highest peak VRAM (`3,476.6 MB` at `10,000` rows). At `10,000` rows, Kumo Relational was faster than Kumo Tabular on average (`6.60 s` vs. `27.19 s`, largely due to the seed-42 Kumo Tabular outlier), though at `1,000` rows Kumo Tabular was faster (`1.3 s` vs. `2.7 s`).
## Method

![Evaluation pipeline](results/figures/pipeline_diagram.png)

| | Kumo Relational | Kumo Tabular | LightGBM / XGBoost |
|---|---|---|---|
| Input | Linked RelBench tables | Flattened table | Flattened table |
| Settings | 2 hops, configurable `--max-neighbors` sweep `{4, 8, 16, 32}` (default `16`), 1 estimator, query batch 256 | Matched (`--num-estimators 1`) and full (`--num-estimators 8`) baselines, query batch 512, float16 autocast | 25 Optuna trials, 3-fold StratifiedKFold CV strictly inside `train`, 300 trees in final refit |

- **Context rows:** `n_context` rows are sampled from `train` using the run's seed (`[42, 43, 44]` in `configs/benchmark_config.yaml`; `[42, 123, 2026]` in the completed 12-column log).
- **Strict temporal filtering:** `strict_filter_past(..., allow_equal=False)` in `src/data/flatten.py` conservatively drops missing (`NaT`) and same-timestamp history records to prevent future leakage. Known post-outcome columns (`completion_date`, `primary_completion_date`, `last_update_posted_date`, `why_stopped`, `overall_status`) are explicitly dropped for `rel-trial`.
- **Graph construction:** `sdm.RelatedTables` is built in pure pandas, so `pyg-lib` is not required.
- **Separated timing & logging:** `src/metrics.py` defaults to `results/logs/benchmark_logs.csv` and separates CPU graph-sampling time (`sampling_time_sec`) from GPU model runtime (`fit_time_sec`, `predict_time_sec`, `total_infer_time_sec`) for apples-to-apples Pareto comparisons.
- **Metrics:** AUROC, PR-AUC, Brier score, and ECE (15 bins) for the 12-column log; AUROC, AUPRC, Log Loss, and Macro F1 in the upgraded 21-column schema (`src/metrics.py`).

## Data

- **Primary Source:** [RelBench](https://relbench.stanford.edu/) `rel-trial`, task `study-outcome` (loaded via the **RelBench 3.1.0** API: `relbench.load_dataset(...)` and `dataset.load_task(...)`).
- **Configured Multi-Dataset Sweep:** `configs/benchmark_config.yaml` and `scripts/run_sweep.py` extend support to `rel-f1` (`driver-dnf`) and `rel-stack` (`user-engagement`). Custom 2-hop leak-free flattening is implemented for `rel-trial`, with a generic fallback for the additional datasets.
- **Splits:** For `rel-trial`, `train` has 11,994 rows (largest context size: `10,000`). RelBench 3.x hides `test` labels, so all evaluation uses the official temporal `val` split (`n = 960`), with zero hyperparameter tuning on `val`.
- **Flattened features & storage:** Study phase, enrollment, study type, start year and month, strictly past sponsor trial counts (`sponsor_past_trial_count`), facility/intervention/condition counts, and `density_slice` labels (`cold_start` vs. `warm_start`). Saved as parquet files (`train_flat.parquet`, `val_flat.parquet`) in `data/processed/`.

## Setup

Tested on Ubuntu 26.04 LTS with an NVIDIA RTX 3060 (12 GB). Python 3.11 or later is required. Model weights and RelBench datasets are downloaded automatically from Hugging Face Hub on first run.

```bash
git clone [https://github.com/EzioBot/kumo-flattening-benchmark.git](https://github.com/EzioBot/kumo-flattening-benchmark.git)
cd kumo-flattening-benchmark
python3 -m venv .venv
source .venv/bin/activate

pip install torch==2.16.0 --index-url [https://download.pytorch.org/whl/cu132](https://download.pytorch.org/whl/cu132)
pip install structured-data-models==0.4.0 relbench==3.1.0 \
    pandas numpy pyarrow pyyaml tqdm scikit-learn \
    lightgbm xgboost optuna matplotlib jupyter
## Run

Run all commands from the **repository root** using `python -m` to avoid `ModuleNotFoundError: No module named 'src'`. The benchmark scripts **append** to `results/logs/benchmark_logs.csv`, so move any existing log aside first to avoid duplicate rows or schema mixing.

```bash
# Optional: archive previous log before starting a fresh sweep
mv results/logs/benchmark_logs.csv results/logs/benchmark_logs.previous.csv

# 1. Build leak-free flattened tables and density slices (RelBench 3.1.0+ API)
python -m src.data.flatten --dataset rel-trial --task study-outcome --out-dir data/processed

# 2. GBDT baselines (LightGBM & XGBoost, 3-fold CV strictly inside train)
python -m src.run_gbdt --dataset rel-trial --task study-outcome --seed 42

# 3. Kumo Tabular (matched est=1 and full est=8 baselines)
python -m src.kumo_eval.run_tabular --dataset rel-trial --task study-outcome --num-estimators 1 --seed 42
python -m src.kumo_eval.run_tabular --dataset rel-trial --task study-outcome --num-estimators 8 --seed 42

# 4. Kumo Relational (fan-out ablation, e.g. k=16; sweep {4, 8, 16, 32})
python -m src.kumo_eval.run_relational --dataset rel-trial --task study-outcome --num-estimators 1 --max-neighbors 16 --seed 42

# 5. Generate publication figures from the clean 12-column log
jupyter nbconvert --to notebook --execute --inplace plot.ipynb


## Repository Structure
kumo-flattening-benchmark/
├── configs/
│   └── benchmark_config.yaml          # Multi-dataset (rel-trial, rel-f1, rel-stack), seeds & fan-out sweep config
├── data/
│   └── processed/
│       ├── train_flat.parquet         # Leak-free flattened training table
│       └── val_flat.parquet           # Leak-free flattened validation table
├── results/
│   ├── figures/
│   │   ├── fig1_crossover_curve.pdf   # Context scaling crossover curve (AUROC & PR-AUC)
│   │   ├── fig1_crossover_curve.png
│   │   ├── fig2_flattening_loss.pdf   # Flattening loss by entity density slice
│   │   ├── fig2_flattening_loss.png
│   │   ├── fig3_efficiency_pareto.pdf # Compute & efficiency trade-off (time vs. AUROC & VRAM)
│   │   └── fig3_efficiency_pareto.png
│   └── logs/
│       ├── benchmark_logs.csv             # Canonical 21-column log for new sweep runs
│       ├── benchmark_logs_12col_clean.csv # Cleaned 240 valid 12-column benchmark rows
│       └── benchmark_logs_21col_smoke.csv # Separated 15 appended 21-column smoke-test rows
├── scripts/
│   └── run_sweep.py                   # Automated multi-dataset/multi-seed sweep orchestrator (--dry-run supported)
├── src/
│   ├── __init__.py
│   ├── metrics.py                     # Metrics, VRAM tracking, and separated timing CSV logger
│   ├── run_gbdt.py                    # LightGBM & XGBoost runner (3-fold CV strictly inside train)
│   ├── data/
│   │   └── flatten.py                 # Leak-free temporal flattening (RelBench 3.1.0+ API)
│   └── kumo_eval/
│       ├── run_relational.py          # Kumo Relational runner (separated sampling timing & --max-neighbors)
│       └── run_tabular.py             # Kumo Tabular runner (--num-estimators 1 matched or 8 full)
├── plot.ipynb                         # Fixed plotting notebook reading the 240 valid 12-column rows
└── README.md

## Experiment Log

| Date | Change |
|---|---|
| 2026-12-23 | Added `src/metrics.py` and the `rel-trial` schema setup |
| 2026-12-24 | Pure-pandas `sdm.RelatedTables`, switch to `val` for evaluation, CUDA and stype fixes |
| 2026-12-24 | Aligned predictions across all four models; generated the summary table and figures |
| 2026-12-28 | **Conference-readiness upgrade:** RelBench 3.1.0 API migration (`relbench.load_dataset` / `dataset.load_task`), strict past-only temporal filtering with post-outcome column drops, separated `sampling_time_sec` vs. GPU fit/predict timing, matched estimator (`--num-estimators 1`) and fan-out (`--max-neighbors`) CLI flags, multi-dataset sweep config (`rel-trial`, `rel-f1`, `rel-stack`), and clean separation of 12-col (240 rows) vs. 21-col (15 smoke-test rows) CSV logs |

The original code and results were first committed together in `b5c9e14`.

## Limitations

- **Evaluation split:** All results are evaluated on the official temporal **validation (`val`) split** (`n = 960` for `rel-trial`) because RelBench 3.x hides `test` labels. Hyperparameter tuning (e.g., 3-fold CV for GBDTs) is performed strictly inside `train` with zero tuning on `val`.
- **Single completed dataset:** Completed 3-seed results cover `rel-trial` (`study-outcome`) only. `rel-f1` (`driver-dnf`) and `rel-stack` (`user-engagement`) are configured in `configs/benchmark_config.yaml` and `scripts/run_sweep.py`, but their custom 2-hop leak-free flatteners and full sweeps are not yet finished.
- **Three seeds:** The seeds vary the sampled context rows from `train`, not the 960 evaluation rows, so the ± std values capture context-sampling variance rather than evaluation-set uncertainty.
- **Fan-out truncation in Kumo Relational:** The completed 12-column log caps Kumo Relational at `max_neighbors_per_entity = 16` for 12 GB VRAM stability, whereas flattened tabular aggregations use all past linked records.

### Fairness Caveats

- **Features:** Kumo Relational reads linked tables and text fields that the flattened table reduces to counts or omits; some features (`sponsor_past_trial_count`, `sponsor_past_completion_rate`, `num_unique_intervention_types`) may be constant or empty depending on available source columns in RelBench's `rel-trial` tables.
- **Model settings (estimator mismatch):** In the completed 12-column log, Kumo Tabular uses 8 estimators while Kumo Relational uses 1. The upgraded `src/kumo_eval/run_tabular.py` now supports `--num-estimators 1` for a matched baseline comparison.
- **GBDT refit:** Tuning uses early stopping inside 3-fold CV on `train`, whereas the final model in the original log refits with all 300 trees, which may hurt GBDT accuracy and calibration.
- **Enrollment:** `enrollment` comes from a static snapshot and may include information recorded after the prediction date. All models can see it.
- **Timing boundaries (in 12-col log):** In the original 12-column log, Kumo Relational time combines CPU pandas graph sampling with GPU fit/predict, while GBDT fit time excludes the 25-trial Optuna search. The upgraded 21-column logger in `src/metrics.py` resolves this by isolating `sampling_time_sec`.

## Next Steps

- Swap the real model-training calls into the upgraded runners (`run_relational.py`, `run_tabular.py`, `run_gbdt.py`) and run the full **multi-seed (`42, 43, 44`)**, **matched-estimator (`est=1`)**, and **fan-out (`max_neighbors ∈ {4, 8, 16, 32}`)** sweeps.
- Implement custom 2-hop leak-free flattening for `rel-f1` (`driver-dnf`) and `rel-stack` (`user-engagement`) and run the multi-dataset sweep.
- Refit GBDTs using the optimal tree count chosen during 3-fold CV inside `train` and log total hyperparameter search time alongside final refit time.
- Complete the arXiv preprint submission and expand the benchmark (more datasets, statistical significance tests, complexity bounds) for a Q1/Q2 journal extension.

## License

MIT
