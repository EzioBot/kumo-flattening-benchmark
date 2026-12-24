# Kumo Relational Flattening Benchmark

An empirical benchmark evaluating accuracy, probability calibration, and efficiency loss when flattening relational tables into CSVs compared to zero-shot **Kumo Relational** (`sdm.RelatedTables`), **Kumo Tabular**, **LightGBM**, and **XGBoost** on RelBench `rel-trial` (`study-outcome`).

## Status

**Work in progress** (`v1.0` — `rel-trial` baseline complete).

- **Done:** Pure-pandas `sdm.RelatedTables` pipeline (bypassing `pyg-lib` to avoid PyTorch conflicts), leak-free point-in-time CSV flattening (`src/data/flatten.py`), metrics/logging module (`src/metrics.py`), density slicing (`cold_start`, `medium`, `warm_start`), benchmark runs across seeds `42`, `123`, and `2026`, `table1_summary.tex`, and three summary figures.
- **Pending:** Research paper draft finalization, commit-hash tracking in the experiment log, and expansion to a second larger RelBench dataset[cite: p13n-ltm].

## Research Question

When multi-table relational data is flattened into a single CSV table for traditional tabular models (LightGBM, XGBoost) or tabular foundation models (Kumo Tabular), how much **predictive accuracy** and **probability calibration** is lost compared to zero-shot **Kumo Relational** operating directly on the relational schema—and at what **context size / entity density** do tuned GBDTs overtake zero-shot Kumo Relational?

## Key Findings So Far

| # | Finding | Evidence | Status |
|---|---|---|---|
| 1 | Zero-shot **Kumo Relational** outperforms **Kumo Tabular**, **XGBoost**, and **LightGBM** up to 10k context rows (~3.5 GB peak VRAM, ~6.6s runtime on an RTX 3060 12 GB). | `table1_summary.tex`, `figures/fig1_*.png` | Preliminary *(verified on `val`, `n=960`)* |
| 2 | Baseline Kumo Relational achieves **AUROC = 0.6454** and **PR-AUC = 0.7067** on `rel-trial` (`study-outcome`). | `logs/` CSV outputs & `table1_summary.tex` | Verified |
| 3 | Flattening performance and calibration shifts vary across relational density slices (`cold_start`, `medium`, `warm_start`) and context sizes up to `25000`. | `figures/fig2_*.png`, `figures/fig3_*.png` | Preliminary *(pending final numbers paste)* |

## Method / Pipeline

```text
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
```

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
# <add exact script commands if named differently>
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
