# Kumo Relational Flattening Benchmark: Complete Step-by-Step Execution Guide

**Research Question:** *How much predictive accuracy and calibration is lost when companies flatten multi-table relational databases into single CSVs—and at what data scale does tuned LightGBM/XGBoost overtake zero-shot Kumo Relational?*

**Target Hardware & OS:** Linux (Ubuntu/Debian recommended), NVIDIA RTX 3060 (12GB VRAM)\
**Primary Dataset:** `rel-trial` from **RelBench** (ClinicalTrials.gov relational database)\
**Primary Task:** `study-outcome` (binary classification)\
**Expected Deliverables:**

1. A clean, reproducible, CV-ready GitHub repository with logged benchmarks and figures.
2. Experiment logs and plots ready to be compiled directly into a 6–8 page workshop/conference paper or arXiv preprint.

---

## Phase 0: Pre-Flight & Design Locks

Before writing any code, lock down these experimental rules so your results remain strictly valid for both engineering evaluation and academic peer review:

1. **Three-Way Controlled Comparison:**
   * **Baseline A (Flattened Traditional):** Hand-engineered SQL/Pandas joins & aggregations + tuned **LightGBM** and **XGBoost**.
   * **Baseline B (Flattened Foundation):** **Kumo Tabular** (zero-shot) using the *exact same* flattened feature table as Baseline A.
   * **Proposed/Tested Model C (Native Graph Foundation):** **Kumo Relational** (zero-shot) reading the linked `rel-trial` tables directly via primary/foreign keys.
2. **Fixed Random Seeds:** Use 3 seeds across all runs: `42`, `123`, `2026`.
3. **Context / Training Size Sweep:**
   * `n_context = [500, 1000, 2500, 5000, 10000, 25000]`
   * *(Note: If 25,000 hits VRAM limits on Kumo Relational, step down to `15000` or adjust neighbor-sampling fan-out and document the exact hardware ceiling—that itself is a valuable finding.)*
4. **Entity Density Slices (for ablation):**
   * **Cold-Start:** Entities with `1–2` linked historical records.
   * **Medium:** Entities with `3–10` linked historical records.
   * **Warm-Start:** Entities with `>10` linked historical records.
5. **Leak-Free Temporal Split Rule:** For every target row `(entity_id, prediction_timestamp)`, *no* related record with `timestamp > prediction_timestamp` may ever be included in feature aggregations or graph message passing.

---

## Phase 1: Linux Environment & Repository Setup

### Step 1.1: Create Directory Structure

Run the following commands in your Linux terminal:

```bash
mkdir -p kumo-flattening-benchmark/{configs,src/data,src/baselines,src/kumo_eval,results/logs,results/figures,notebooks,paper}
cd kumo-flattening-benchmark
git init
```

Create empty placeholder files so the layout is clean:

```bash
touch configs/experiment.yaml
touch src/__init__.py src/metrics.py
touch src/data/__init__.py src/data/load_relbench.py src/data/flatten.py
touch src/baselines/__init__.py src/baselines/run_gbdt.py
touch src/kumo_eval/__init__.py src/kumo_eval/run_tabular.py src/kumo_eval/run_relational.py
touch README.md .gitignore requirements.txt
```

### Step 1.2: Set Up Python Virtual Environment & GPU Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install core ML, Kumo, and RelBench packages
pip install structured-data-models relbench lightgbm xgboost optuna scikit-learn pandas pyarrow duckdb pyyaml matplotlib seaborn tqdm
```

Verify your GPU is visible to PyTorch:

```bash
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0), '| VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))"
```

Freeze dependencies into `requirements.txt`:

```bash
pip freeze > requirements.txt
```

### Step 1.3: Configure `.gitignore`

Add the following to `.gitignore` so you never commit large datasets, virtual environments, or model caches:

```text
.venv/
__pycache__/
*.pyc
data_cache/
*.parquet
*.ckpt
*.pt
.ipynb_checkpoints/
```

---

## Phase 2: Configuration & Shared Metrics Module

### Step 2.1: Create `configs/experiment.yaml`

Store all hyperparameters and experimental knobs in one place:

```yaml
dataset:
  name: "relbench/v1/rel-trial"
  task: "study-outcome"
  cache_dir: "./data_cache"

experiment:
  seeds: [42, 123, 2026]
  context_sizes: [500, 1000, 2500, 5000, 10000, 25000]
  max_test_samples: 5000  # Keep test set fixed and identical across all models
  n_calibration_bins: 15

density_bins:
  cold_start_max: 2
  medium_max: 10

gbdt:
  optuna_trials: 25
  early_stopping_rounds: 50

results:
  log_csv: "results/logs/benchmark_logs.csv"
  predictions_dir: "results/logs/preds"
```

### Step 2.2: Build `src/metrics.py`

Implement a standardized evaluation module used by **every** model script so comparisons are apples-to-apples:

1. **`compute_ece(y_true, y_prob, n_bins=15)`**: Expected Calibration Error using equal-width bins in $[0, 1]$:

   $$
   \text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|
   $$
2. **`evaluate_predictions(y_true, y_prob, n_bins=15)`**: Returns a dictionary containing:
   * `auroc` (`sklearn.metrics.roc_auc_score`)
   * `pr_auc` (`sklearn.metrics.average_precision_score`)
   * `brier` (`sklearn.metrics.brier_score_loss`)
   * `ece`
3. **`append_result_log(row_dict, csv_path)`**: Appends one row per `(model, seed, n_context, density_slice)` with columns: `model, seed, n_context, density_slice, n_samples, auroc, pr_auc, brier, ece, fit_time_sec, infer_time_sec, peak_vram_mb`
4. **VRAM Helper:** Always call `torch.cuda.reset_peak_memory_stats()` before inference and record `torch.cuda.max_memory_allocated() / (1024 ** 2)` afterward.

---

## Phase 3: Data Loading & Leak-Free Verification

### Step 3.1: Write `src/data/load_relbench.py`

* Load `relbench/v1/rel-trial` and task `study-outcome`.
* Extract `train_table`, `val_table`, and `test_table`.
* **Mandatory Sanity Checks (print and log these for your paper's Dataset section):**
  * List every table name in `db.table_dict`, its row count, primary key (`pkey_col`), foreign keys (`fkey_col_to_pkey_table`), and time column (`time_col`).
  * Print the label distribution (positive vs. negative class balance) for `train`, `val`, and `test`.
  * Verify strict temporal ordering: `max(train.time) <= min(val.time) <= min(test.time)`.
* Fix a deterministic `test` subset (`max_test_samples` if downsampling for speed) and save its entity IDs so every model evaluates on the **exact same test rows**.

### Step 3.2: Write `src/data/flatten.py` (Traditional Feature Engineering)

Create a realistic, strong tabular representation for `LightGBM`, `XGBoost`, and `Kumo Tabular`. Using **DuckDB** or **Pandas**, build point-in-time aggregations for each target row `(nct_id, prediction_timestamp)` strictly filtering linked rows where `timestamp <= prediction_timestamp`:

* **Direct Study Attributes:** Study phase, enrollment count, study type, allocation, masking, primary purpose, start year/month.
* **Aggregated Related Tables (Count / Mean / Unique):**
  * `num_facilities`, `num_unique_countries`
  * `num_interventions`, `num_unique_intervention_types`
  * `num_conditions`
  * `num_sponsors`, `sponsor_past_trial_count`, `sponsor_past_completion_rate` (computed leak-free using only past trials!)
  * `num_reported_outcomes`
* **Density Tag:** Compute `total_linked_records = num_facilities + num_interventions + num_conditions + num_sponsors` and assign `density_slice`:
  * `cold_start` if `<= 2`
  * `medium` if `3 <= x <= 10`
  * `warm_start` if `> 10`
* Save `train_flat.parquet`, `val_flat.parquet`, and `test_flat.parquet` into `data_cache/`.

> **Important Rigor Step:** Verify manually on 5 random rows that no future timestamp leaked into `train_flat.parquet` or `test_flat.parquet`. Document this verification in your `README.md`.

---

## Phase 4: Implement & Run the Three-Way Benchmark

### Step 4.1: Traditional Baselines (`src/baselines/run_gbdt.py`)

For each `seed` in `[42, 123, 2026]` and each `n_context` in `[500, 1000, 2500, 5000, 10000, 25000]`:

1. Sample `n_context` rows from `train_flat.parquet` using `seed`.
2. Encode categorical columns cleanly (native categorical support in LightGBM/XGBoost or ordinal encoding fit strictly on the sampled training fold).
3. Run **Optuna** hyperparameter tuning (25 trials maximizing validation `AUROC`) for:
   * **LightGBM** (`num_leaves`, `learning_rate`, `min_child_samples`, `subsample`, `colsample_bytree`)
   * **XGBoost** (`max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`)
4. Record:
   * `fit_time_sec` (training time of best model; also log tuning time separately if desired)
   * `infer_time_sec` (prediction time on `test_flat.parquet`)
   * Predicted probabilities saved to `results/logs/preds/`
   * Overall metrics AND sliced metrics (`cold_start`, `medium`, `warm_start`) appended to `benchmark_logs.csv`.

### Step 4.2: Flattened Foundation Model (`src/kumo_eval/run_tabular.py`)

For each `seed` and `n_context`:

1. Load the **exact same** sampled `n_context` rows from `train_flat.parquet` as `x_context, y_context` and `test_flat.parquet` as `x_query`.
2. Initialize `sdm.models.KumoTabular(device="cuda")`.
3. Run zero-shot in-context inference (start with `num_estimators=8` or default, and keep batch sizes comfortable for 12GB VRAM).
4. Record `fit_time_sec = 0.0`, `infer_time_sec`, `peak_vram_mb`, overall metrics, and density-slice metrics into `benchmark_logs.csv`.

### Step 4.3: Native Graph Foundation Model (`src/kumo_eval/run_relational.py`)

For each `seed` and `n_context`:

1. Sample the **exact same** `n_context` target row IDs from `train_table` so context sets match across all three models.
2. Connect the `rel-trial` tables using primary/foreign keys via **Kumo Relational** (`structured-data-models`).
3. **12GB VRAM Management:**
   * Process query rows in mini-batches if needed.
   * Start testing from `n_context=500` upward to verify peak VRAM usage before launching long overnight sweeps.
   * Clear GPU cache (`torch.cuda.empty_cache()`) between runs.
4. Record `fit_time_sec = 0.0`, `infer_time_sec`, `peak_vram_mb`, overall metrics, and density-slice metrics into `benchmark_logs.csv`.

---

## Phase 5: Analysis & Paper-Ready Visualizations

Create `notebooks/plots.ipynb` reading solely from `results/logs/benchmark_logs.csv` to generate high-resolution (`300 DPI`) PNG/PDF figures saved to `results/figures/`:

1. **Figure 1 — The Crossover Curve (`crossover_auroc_ece.pdf`):**
   * Two side-by-side line plots with shaded `±1 std` error bands across the 3 seeds.
   * X-axis: `n_context` (log scale recommended).
   * Left Y-axis: `AUROC` | Right Y-axis: `ECE` (lower is better).
   * Lines: `LightGBM (Flattened)`, `XGBoost (Flattened)`, `Kumo Tabular (Flattened)`, `Kumo Relational (Native Graph)`.
2. **Figure 2 — Flattening Loss by Entity Density (`flattening_loss_density.pdf`):**
   * Grouped bar chart showing **Flattening Loss** (`AUROC(Kumo Relational) − AUROC(Kumo Tabular)` and `AUROC(Kumo Relational) − AUROC(LightGBM)`) split across `Cold-Start`, `Medium`, and `Warm-Start`.
3. **Figure 3 — Compute & Efficiency Pareto Frontier (`efficiency_pareto.pdf`):**
   * Scatter plot of `Total Wall-Clock Time (sec)` vs. `AUROC`, with bubble size representing `peak_vram_mb`.
4. **Table 1 — Master Summary Table (Export to LaTeX):**
   * Mean ± std across 3 seeds at `n_context = 1000`, `5000`, and `max_scale` for all models and metrics.

---

## Phase 6: Finalize the GitHub Repository (CV Ready)

Write a crisp, high-signal `README.md` containing:

1. **Title & One-Sentence Hook:** State the exact research question and your single sharpest empirical finding (e.g., *"At n <= 2,500 labeled rows, zero-shot Kumo Relational beats tuned LightGBM by +X.XX AUROC on cold-start clinical trials..."*).
2. **Quick Results Table & Figure 1** embedded directly at the top so recruiters see the proof within 5 seconds.
3. **Reproducibility Instructions:** Exact 4-command setup to clone, install, flatten, and reproduce all logs.
4. **Hardware & Runtime Notes:** Explicitly state tests ran on Linux + RTX 3060 (12GB VRAM).
5. **Repo Structure Map.**

---

## Phase 7: Turning the Results into a Publishable Paper

Once your CSV logs and figures are locked, drafting a 6–8 page workshop/conference paper becomes straightforward:

1. **Title Idea:** *Quantifying Relational Flattening Loss: An Empirical Crossover Benchmark of Zero-Shot Foundation Models vs. Tuned GBDTs on Clinical Trials*
2. **Recommended Structure:**
   * **Section 1 — Introduction:** The practical enterprise dilemma (manual flattening + GBDT vs. zero-shot relational foundation models) and your 3 key contributions.
   * **Section 2 — Related Work:** RelBench, GBDTs for tabular data, Tabular Foundation Models (TabPFN, Kumo Tabular), and Relational Foundation Models (Kumo Relational).
   * **Section 3 — Experimental Setup:** Dataset (`rel-trial`), leak-free temporal splits, exact flattening protocol, context-size sweep, density slices, and hardware constraints.
   * **Section 4 — Results & Analysis:** Present Figure 1 (Crossover Curve), Figure 2 (Cold-Start vs. Warm-Start Flattening Loss), Calibration (`ECE`/`Brier`), and Compute/VRAM trade-offs.
   * **Section 5 — Limitations & Practical Guidance:** Be transparent about single-domain scope (`rel-trial`), VRAM limits on 12GB GPUs, and give a clear decision rule for practitioners.
   * **Section 6 — Conclusion:** 1 tight paragraph summarizing when to adopt each paradigm.
3. **Publishing Targets:**
   * Upload to **arXiv** first and link the PDF badge directly in your `README.md` and CV.
   * Submit to NeurIPS / ICML / ICLR workshops on **Tabular/Structured Foundation Models**, **Relational Deep Learning**, or **Data-Centric ML**, or an applied healthcare ML workshop.

---

## Quick Checklist Before You Move Between Phases

* \[ \] **Phase 1 Done:** `.venv` active, `torch.cuda.is_available() == True`, folder tree initialized, first git commit pushed.
* \[ \] **Phase 2 Done:** `experiment.yaml` finalized, `src/metrics.py` unit-tested on dummy probabilities.
* \[ \] **Phase 3 Done:** `rel-trial` schema inspected, temporal cutoff verified leak-free, `train/val/test_flat.parquet` saved.
* \[ \] **Phase 4 Done:** All 3 models finished across all seeds & context sizes; `results/logs/benchmark_logs.csv` populated with no NaNs.
* \[ \] **Phase 5 Done:** 3 high-res figures generated + LaTeX summary table exported.
* \[ \] **Phase 6 Done:** Clean `README.md` with results, charts, and reproduction commands pushed to GitHub.
* \[ \] **Phase 7 Done:** Draft paper compiled from results and added to CV / arXiv.