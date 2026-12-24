# Kumo Relational Flattening Benchmark

An empirical benchmark evaluating accuracy, probability calibration, and efficiency loss when flattening relational tables into CSVs compared to zero-shot **Kumo Relational** (`sdm.RelatedTables`), **Kumo Tabular**, **LightGBM**, and **XGBoost** on RelBench `rel-trial` (`study-outcome`).

<!-- ## Status

**Work in progress** (`v1.0` — `rel-trial` baseline complete).

- **Done:** Pure-pandas `sdm.RelatedTables` pipeline (bypassing `pyg-lib` to avoid PyTorch conflicts), leak-free point-in-time CSV flattening (`src/data/flatten.py`), metrics/logging module (`src/metrics.py`), density slicing (`cold_start`, `medium`, `warm_start`), benchmark runs across seeds `42`, `123`, and `2026`, `table1_summary.tex`, and three summary figures.
- **Pending:** Research paper draft finalization, commit-hash tracking in the experiment log, and expansion to a second larger RelBench dataset[cite: p13n-ltm]. -->

## Research Question

When multi-table relational data is flattened into a single CSV table for traditional tabular models (LightGBM, XGBoost) or tabular foundation models (Kumo Tabular), how much **predictive accuracy** and **probability calibration** is lost compared to zero-shot **Kumo Relational** operating directly on the relational schema—and at what **context size / entity density** do tuned GBDTs overtake zero-shot Kumo Relational?

## Results & Graphs

All metrics below are aggregated from `results/benchmark_logs.csv` across 3 random seeds (`42`, `123`, `2026`) on the RelBench `rel-trial` (`study-outcome`) `val` split (`n=960`).

### 1. Summary Table (`n_context = 10,000`, Mean ± Std)

| Model | AUROC ↑ | PR-AUC ↑ | Brier ↓ | ECE ↓ | Fit Time (s) | Infer Time (s) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Kumo Relational (zero-shot)** | **0.6454 ± 0.0015** | **0.7067 ± 0.0070** | **0.2287 ± 0.0010** | **0.0383 ± 0.0120** | 0.00 | 6.60 ± 0.01 | 3,476.6 ± 3.9 |
| Kumo Tabular | 0.6037 ± 0.0015 | 0.6660 ± 0.0018 | 0.2370 ± 0.0004 | 0.0417 ± 0.0006 | 0.00 | 27.19 ± 32.92 | 2,686.9 ± 0.0 |
| XGBoost | 0.5837 ± 0.0074 | 0.6421 ± 0.0109 | 0.2407 ± 0.0020 | 0.0501 ± 0.0006 | 0.30 ± 0.10 | 0.003 | 0.0 |
| LightGBM | 0.5757 ± 0.0074 | 0.6325 ± 0.0089 | 0.2466 ± 0.0020 | 0.0768 ± 0.0042 | 0.22 ± 0.11 | 0.005 | 0.0 |

* **Key takeaway:** At 10,000 context rows, zero-shot **Kumo Relational** outperforms the best flattened tabular baseline (**Kumo Tabular**) by **+0.0417 AUROC**, **+0.0407 PR-AUC**, and **-0.0083 Brier**, while using ~3.48 GB peak VRAM and ~6.6s inference time.

---

### 2. Predictive Accuracy & Calibration Crossover (`crossover_auroc_ece.jpg`)

![Predictive Accuracy and Calibration Error Crossover](results/figures/crossover_auroc_ece.png)

| Model | `n=500` | `n=1,000` | `n=2,500` | `n=5,000` | `n=10,000` |
|---|---:|---:|---:|---:|---:|
| **Kumo Relational** | **0.5976** | **0.6125** | **0.6263** | **0.6350** | **0.6454** |
| Kumo Tabular | 0.5730 | 0.5818 | 0.5807 | 0.5901 | 0.6037 |
| XGBoost | 0.5491 | 0.5457 | 0.5643 | 0.5595 | 0.5837 |
| LightGBM | 0.5432 | 0.5353 | 0.5592 | 0.5591 | 0.5757 |

* **Takeaway:** Zero-shot **Kumo Relational (Native Graph)** leads in AUROC across all tested context sizes (`500` to `10,000`) and scales steadily to `0.6454`. Both Kumo models maintain substantially lower **ECE** (calibration error) than flattened LightGBM and XGBoost, especially at smaller context sizes (`n=500–1,000`).[cite: 2]

---

### 3. Flattening Loss by Entity Density (`flattening_loss_density.png`)

![Flattening Loss by Entity Density](results/figures/flattening_loss_density.png)

| Slice (`n_context = 10,000`) | Kumo Relational AUROC | Kumo Tabular AUROC | LightGBM AUROC | Relational − Kumo Tabular (Δ) | Relational − LightGBM (Δ) |
|---|---:|---:|---:|---:|---:|
| `cold_start` (1–2 records, `n=27`) | 0.4452 | **0.4868** | 0.4035 | **-0.042** | **+0.042** |
| `medium` (3–10 records, `n=440`) | **0.6253** | 0.5870 | 0.5363 | **+0.038** | **+0.089** |
| `warm_start` (>10 records, `n=493`) | **0.6692** | 0.6208 | 0.6081 | **+0.048** | **+0.061** |

* **Takeaway:** Flattening loss grows with relational connectivity. On `medium` and `warm_start` entities, Kumo Relational beats Kumo Tabular by **+0.038** and **+0.048 AUROC** (and LightGBM by **+0.089** and **+0.061**). On `cold_start` entities (1–2 records, small sample `n=27`), Kumo Tabular edges ahead by **0.042 AUROC**.[cite: 4]

---

### 4. Compute & Memory Efficiency Pareto Frontier (`efficiency_pareto.jpg`)

![Compute and Memory Efficiency Pareto Frontier](results/figures/efficiency_pareto.png)

* **Takeaway:** Flattened GBDTs (LightGBM and XGBoost) occupy the fast, CPU-only end of the Pareto frontier (sub-second wall-clock time, `0 MB` VRAM). **Kumo Relational** dominates the high-accuracy end of the frontier, delivering strictly better AUROC than **Kumo Tabular** in less total wall-clock time (`~6.6s` vs. `~27.2s` mean at `n=10,000`), while trading higher peak VRAM (~3.48 GB vs. ~2.69 GB).[cite: 3]


## Key Findings So Far

| # | Finding | Evidence | Status |
|---|---|---|---|
| 1 | Zero-shot **Kumo Relational** outperforms **Kumo Tabular**, **XGBoost**, and **LightGBM** up to 10k context rows (~3.5 GB peak VRAM, ~6.6s runtime on an RTX 3060 12 GB). | `table1_summary.tex`, `figures/fig1_*.png` | Preliminary *(verified on `val`, `n=960`)* |
| 2 | Baseline Kumo Relational achieves **AUROC = 0.6454** and **PR-AUC = 0.7067** on `rel-trial` (`study-outcome`). | `logs/` CSV outputs & `table1_summary.tex` | Verified |
| 3 | Flattening performance and calibration shifts vary across relational density slices (`cold_start`, `medium`, `warm_start`) and context sizes up to `25000`. | `figures/fig2_*.png`, `figures/fig3_*.png` | Preliminary *(pending final numbers paste)* |

## Method / Pipeline

<!-- ```text
RelBench rel-trial (v1)
   ├── Raw Relational Tables ──► Pure-pandas sdm.RelatedTables ──► Zero-shot Kumo Relational
   │
   └── Point-in-Time Flattening (src/data/flatten.py) ──► Single CSV
          ├── Kumo Tabular
          ├── LightGBM (Optuna-tuned)
          └── XGBoost (Optuna-tuned)
                 │
                 ▼
   Shared Evaluator (src/metrics.py): AUROC, PR-AUC, Brier Score, ECE, Peak VRAM, Runtime
                 │
                 ▼
   Sliced Analysis: cold_start | medium | warm_start  ×  Seeds {42, 123, 2026}
``` -->

![Evaluation Pipeline](results/figures/pipeline_diagram.png)

- **Leak-free flattening:** Aggregations respect point-in-time cutoffs so future target information does not leak into CSV features.
- **Dependency-safe relational graph:** `sdm.RelatedTables` is constructed in pure `pandas` instead of `pyg-lib` to avoid PyTorch CUDA conflicts.
- **Fair evaluation:** Predictions from all four model families are aligned to the exact same `val` index (`n=960`) before computing AUROC, PR-AUC, Brier score, and ECE.

## Data

- **Source:** [RelBench](https://relbench.stanford.edu/) `relbench/v1/rel-trial`, task `study-outcome`.
- **Splits:** Because official `test` labels are hidden, all reported metrics are evaluated on the official `val` split (`n=960`).
- **Preprocessing & Slices:** Point-in-time CSV flattening via `src/data/flatten.py`, entity density slicing into `cold_start`, `medium`, and `warm_start`, and context size sweeps up to `25000` rows.

## Experiment Log

| Date | Change | Config | Seed | Result (AUROC / PR-AUC / VRAM) | Commit Hash |
|---|---|---|---|---|---|
| 2026-12-23 | Initial `src/metrics.py` (AUROC, PR-AUC, Brier, ECE, CUDA peak VRAM) & `rel-trial` schema setup | `rel-trial` / `study-outcome` | — | Smoke test passed | `<commit>` |
| 2026-12-24 | Pure-pandas `sdm.RelatedTables`, `val` split fix (`n=960`), `use_cuda` & stype fixes | Context up to `25000`, `relbench` 3.1.0, `sdm` 0.4.0 | 42, 123, 2026 | Kumo Rel: `0.6454` / `0.7067` / `~3.5 GB` (`~6.6s` at 10k rows) | `<commit>` |
| 2026-12-24 | Prediction alignment fix across LightGBM, XGBoost, Kumo Tabular & Kumo Relational; generated `table1_summary.tex` & 3 figures | Density slices: `cold_start`, `medium`, `warm_start` | 42, 123, 2026 | Zero-shot Kumo Relational led up to 10k rows | `<commit>` |

## Repo Structure

- `src/data/` — Point-in-time CSV flattening and density-slice generation (`flatten.py`).
- `src/kumo_eval/` — Kumo Relational (`run_relational.py`) and Kumo Tabular benchmark runners.
- `src/metrics.py` — Unified evaluation metrics (AUROC, PR-AUC, Brier score, ECE), CSV logging, and CUDA peak VRAM tracking.
- `logs/` — Per-run CSV logs and aligned prediction artifacts.
- `figures/` — Generated benchmark plots (calibration, context scaling, density slices).
- `results/` — Aggregated tables including `table1_summary.tex`.

## Setup and Run

### Tested Environment
- **OS & GPU:** Ubuntu 26.04 LTS, NVIDIA RTX 3060 (12 GB VRAM)
- **Core Stack:** `torch==2.16.0+cu132`, `relbench==3.1.0`, `sdm==0.4.0`, `pandas`, `lightgbm`, `xgboost`, `optuna`
- **Note:** `pyg-lib` is intentionally omitted to avoid PyTorch CUDA version conflicts.

### Installation
```bash
git clone [https://github.com/EzioBot/kumo-flattening-benchmark.git](https://github.com/EzioBot/kumo-flattening-benchmark.git)
cd kumo-flattening-benchmark
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Pipeline
```bash
# 1. Generate leak-free flattened CSV and density slices
python src/data/flatten.py

# 2. Run Kumo Relational benchmark
python src/kumo_eval/run_relational.py

# 3. Run tabular baselines (LightGBM, XGBoost, Kumo Tabular)
python src/baselines/run_gbdt.py
```

## Reproduce Findings

| Result / Artifact | Script | Config / Args |
|---|---|---|
| Flattened dataset & `cold_start` / `medium` / `warm_start` slices | `src/data/flatten.py` | `rel-trial`, `study-outcome` |
| Kumo Relational metrics (`AUROC`, `PR-AUC`, `ECE`, `Brier`, VRAM) | `src/kumo_eval/run_relational.py` | Seeds `42, 123, 2026`, context sizes up to `25000` |
| `table1_summary.tex` & 3 benchmark plots | `<plot/summary script path>` | Reads aligned predictions from `logs/` |

## Limitations and Next Steps

### Current Limitations & Open Questions
- **Evaluation split:** Official `test` labels in `rel-trial` are hidden, so results reflect the `val` split (`n=960`).
- **Single dataset:** Findings currently cover `rel-trial` (`study-outcome`) only and may differ on graphs with deeper join paths or higher cardinality.
- **Fairness caveats:** Zero-shot Kumo Relational is compared against GBDTs trained on flattened CSV aggregations; feature engineering richness on the flattened table can shift the crossover point.

### Next Steps
- Add exact commit hashes and per-model summary numbers from `table1_summary.tex`.
- Benchmark on a second, larger RelBench dataset to test whether the crossover point holds.
- Finalize the accompanying research paper and tag the `v1.0` GitHub release.
