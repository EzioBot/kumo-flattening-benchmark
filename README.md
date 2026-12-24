# Kumo Relational Flattening Benchmark

A benchmark comparing zero-shot **Kumo Relational**, which reads several linked tables (`sdm.RelatedTables`), with **Kumo Tabular**, **LightGBM** and **XGBoost**, which read one flattened table. The task is RelBench `rel-trial` (`study-outcome`).

## Research Question

How much predictive accuracy and probability calibration is lost when multi-table data is flattened into a single table, and at what context size do tuned GBDTs overtake zero-shot Kumo Relational?

**Short answer so far:** Kumo Relational has the highest overall AUROC at every context size tested (500 to 10,000), so no overtake was observed. The gap also reflects differences in input features and model settings, not flattening alone (see [Fairness caveats](#fairness-caveats)).

## Results

All numbers come from `results/logs/benchmark_logs.csv`, averaged over seeds `42`, `123` and `2026`, on the official `val` split (`n=960`).

### 1. Summary (`n_context = 10,000`, mean ± std)

| Model | AUROC ↑ | PR-AUC ↑ | Brier ↓ | ECE ↓ | Fit (s) | Infer (s) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Kumo Relational** | **0.6454 ± 0.0015** | **0.7067 ± 0.0070** | **0.2287 ± 0.0010** | **0.0383 ± 0.0120** | — | 6.60 ± 0.01 | 3,476.6 ± 3.9 |
| Kumo Tabular | 0.6037 ± 0.0015 | 0.6660 ± 0.0018 | 0.2370 ± 0.0004 | 0.0417 ± 0.0006 | — | 27.19 ± 32.92 | 2,686.9 ± 0.0 |
| XGBoost | 0.5837 ± 0.0074 | 0.6421 ± 0.0109 | 0.2407 ± 0.0020 | 0.0501 ± 0.0006 | 0.30 ± 0.10 | 0.003 | 0 (CPU) |
| LightGBM | 0.5757 ± 0.0074 | 0.6325 ± 0.0089 | 0.2466 ± 0.0020 | 0.0768 ± 0.0042 | 0.22 ± 0.11 | 0.005 | 0 (CPU) |

Compared with Kumo Tabular, Kumo Relational is **+0.0417 AUROC**, **+0.0407 PR-AUC** and **-0.0083 Brier**.

Timing is not measured the same way for every model:

- Kumo Relational time covers building the context graph, fit, and batched prediction.
- Kumo Tabular time covers fit and prediction. Its mean is inflated by one slow run (seed 42: 65.2 s; other seeds: 8.6 s and 7.7 s).
- GBDT fit time covers only the final refit. It excludes the 25-trial Optuna search.

### 2. Context size

![AUROC and ECE by context size](results/figures/crossover_auroc_ece.png)

AUROC:

| Model | `n=500` | `n=1,000` | `n=2,500` | `n=5,000` | `n=10,000` |
|---|---:|---:|---:|---:|---:|
| **Kumo Relational** | **0.5976** | **0.6125** | **0.6263** | **0.6350** | **0.6454** |
| Kumo Tabular | 0.5730 | 0.5818 | 0.5807 | 0.5901 | 0.6037 |
| XGBoost | 0.5491 | 0.5457 | 0.5643 | 0.5595 | 0.5837 |
| LightGBM | 0.5432 | 0.5353 | 0.5592 | 0.5591 | 0.5757 |

Both Kumo models have lower calibration error (ECE) than the GBDTs at every context size, with the largest gap at 500 and 1,000 rows. Between the two Kumo models, Kumo Tabular has the lower ECE at 500, 1,000 and 5,000 rows.

### 3. Entity density (`n_context = 10,000`, AUROC)

![AUROC gap by entity density](results/figures/flattening_loss_density.png)

An entity's density is its number of linked facility, intervention, condition and sponsor records.

| Slice | Kumo Relational | Kumo Tabular | LightGBM | Relational − Tabular | Relational − LightGBM |
|---|---:|---:|---:|---:|---:|
| `cold_start` (≤2 records, `n=27`) | 0.4452 | **0.4868** | 0.4035 | -0.042 | +0.042 |
| `medium` (3–10 records, `n=440`) | **0.6253** | 0.5870 | 0.5363 | +0.038 | +0.089 |
| `warm_start` (>10 records, `n=493`) | **0.6692** | 0.6208 | 0.6081 | +0.048 | +0.061 |

The gap to Kumo Tabular is larger for `warm_start` than for `medium`. The gap to LightGBM does not grow the same way. The `cold_start` slice has only 27 rows and all three models score below 0.5 there, so no conclusion should be drawn from it.

### 4. Compute and memory

![Time, AUROC and VRAM](results/figures/efficiency_pareto.png)

LightGBM and XGBoost run on CPU and predict in milliseconds, but the plotted times exclude their hyperparameter search. Kumo Relational has the highest AUROC and also the highest peak VRAM (~3.48 GB at 10,000 rows). It is not always faster than Kumo Tabular: at 1,000 rows it averaged 2.7 s against 1.3 s.

## Method

![Evaluation pipeline](results/figures/pipeline_diagram.png)

| | Kumo Relational | Kumo Tabular | LightGBM / XGBoost |
|---|---|---|---|
| Input | Linked RelBench tables | Flattened table | Flattened table |
| Settings | 2 hops, up to 16 neighbors per entity per table, 1 estimator, query batch 256 | 8 estimators, query batch 512, float16 autocast | 25 Optuna trials, 3-fold CV on the context rows, 300 trees in the final refit |

- **Context rows:** `n_context` rows are sampled from `train` with the run's seed.
- **Time filtering:** linked records dated after the prediction timestamp are dropped. This is enforced in code but not covered by an automated leakage test. The check in `flatten.py` only prints a spot check.
- **Graph construction:** `sdm.RelatedTables` is built in pure pandas, so `pyg-lib` is not needed.
- **Metrics:** AUROC, PR-AUC, Brier score and ECE (15 bins), all from `src/metrics.py`.

## Data

- **Source:** [RelBench](https://relbench.stanford.edu/) `rel-trial`, task `study-outcome`.
- **Splits:** `train` has 11,994 rows, so the largest context size is 10,000. The `test` labels are hidden, so all metrics use `val` (960 rows).
- **Flattened features:** study phase, enrollment, study type, start year and month, and counts of linked records. Saved as parquet in `data_cache/`.

## Setup

Tested on Ubuntu 26.04 LTS with an NVIDIA RTX 3060 (12 GB). Python 3.11 or later is required. Model weights and data are downloaded on first run.

```bash
git clone https://github.com/EzioBot/kumo-flattening-benchmark.git
cd kumo-flattening-benchmark
python3 -m venv .venv
source .venv/bin/activate

pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
pip install structured-data-models==0.4.0 relbench==3.1.0 \
    pandas numpy pyarrow pyyaml tqdm scikit-learn \
    lightgbm xgboost optuna matplotlib jupyter
```

`structured-data-models` is the package imported as `sdm`. Do not use `requirements.txt` yet: it is a system package listing and does not include the benchmark's dependencies.

## Run

Run all commands from the repository root. The benchmark scripts **append** to `results/logs/benchmark_logs.csv`, so move the existing log aside first to avoid duplicate rows.

```bash
mv results/logs/benchmark_logs.csv results/logs/benchmark_logs.previous.csv

# 1. Build the flattened tables and density tags
python src/data/flatten.py

# 2. Kumo Relational
python src/kumo_eval/run_relational.py

# 3. LightGBM and XGBoost
python src/baselines/run_gbdt.py

# 4. Kumo Tabular
python src/kumo_eval/run_tabular.py

# 5. Figures and summary table
jupyter nbconvert --to notebook --execute --inplace notebooks/plots.ipynb
```

`configs/experiment.yaml` is read by `run_relational.py`. It lists a 25,000 context size, which is skipped with a warning because `train` is smaller. `run_gbdt.py` and `run_tabular.py` set their seeds and context sizes at the top of each script.

## Repository Structure

| Path | Contents |
|---|---|
| `src/data/flatten.py` | Flattening and density tags |
| `src/data/load_relbench.py` | Optional dataset sanity checks |
| `src/kumo_eval/run_relational.py` | Kumo Relational runner |
| `src/kumo_eval/run_tabular.py` | Kumo Tabular runner |
| `src/baselines/run_gbdt.py` | LightGBM and XGBoost runner |
| `src/metrics.py` | Metrics, CSV logging, VRAM tracking |
| `configs/experiment.yaml` | Experiment settings |
| `notebooks/plots.ipynb` | Figures and `table1_summary.tex` |
| `results/logs/` | `benchmark_logs.csv` and saved predictions |
| `results/figures/` | Figures and LaTeX table |

## Experiment Log

| Date | Change |
|---|---|
| 2026-12-23 | Added `src/metrics.py` and the `rel-trial` schema setup |
| 2026-12-24 | Pure-pandas `sdm.RelatedTables`, switch to `val` for evaluation, CUDA and stype fixes |
| 2026-12-24 | Aligned predictions across all four models; generated the summary table and figures |

The code and results were first committed together in `b5c9e14`.

## Limitations

- **Evaluation split:** results are on `val` only.
- **Single dataset:** results cover one task and may not carry over to other schemas.
- **Three seeds:** the seeds change the sampled context, not the 960 evaluation rows, so the ± values do not measure evaluation-set uncertainty.

### Fairness caveats

- **Features:** Kumo Relational can read text fields and linked tables that the flattened table reduces to counts or leaves out.
- **Unused features:** based on RelBench's `rel-trial` build script, `sponsor_past_trial_count`, `sponsor_past_completion_rate` and `num_unique_intervention_types` are constant or empty, because the source columns they need do not exist.
- **Model settings:** Kumo Tabular uses 8 estimators and Kumo Relational uses 1.
- **GBDT refit:** tuning uses early stopping, but the final model is refit with all 300 trees. This may hurt GBDT accuracy and calibration.
- **Enrollment:** `enrollment` comes from a static snapshot and may include information recorded after the prediction date. All models can see it.

## Next Steps

- Build richer flattened features and rerun the baselines.
- Match estimator counts and timing boundaries across models.
- Refit GBDTs with the tree count chosen during tuning.
- Test a second, larger RelBench dataset.

## License

MIT