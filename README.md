mkdir kumo-flattening-benchmark && cd kumo-flattening-benchmark
python3 -m venv .venv && source .venv/bin/activate

# Install core packages
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install structured-data-models relbench lightgbm xgboost optuna scikit-learn pandas pyarrow matplotlib seaborn


3. **Native Graph Foundation (`src/kumo_eval/run_relational.py`)**
   * Run **Kumo Relational** directly on the linked `rel-trial` tables via primary/foreign keys without manual flattening.
   * **RTX 3060 (12GB VRAM) safeguard:** Control peak VRAM by sweeping context sizes cleanly (`n_context = [500, 1000, 2500, 5000, 10000, 25000]`) rather than loading the entire graph into memory at once. Log `torch.cuda.max_memory_allocated()` on every run.

---

### Phase 4: Slice & Log the Metrics That Make It Publishable
In `src/metrics.py`, save a single row per `(model, seed, n_context, density_slice)` to `results/benchmark_logs.csv`:

* **Accuracy:** `AUROC`, `PR-AUC`
* **Calibration:** `Expected Calibration Error (ECE)` (10–15 bins), `Brier Score`
* **Efficiency:** `wall_clock_time_sec`, `peak_vram_mb`
* **Density Slice:** Tag each test entity as **Cold-Start** (1–2 linked records), **Medium** (3–10), or **Warm-Start** (>10 linked records).

Those CSV logs will automatically generate the two killer figures for your README and paper:
1. **The Crossover Curve:** X-axis = training/context rows (`500` → `25,000+`), Y-axis = `AUROC` & `ECE`, showing three lines (*Flattened LightGBM*, *Flattened Kumo Tabular*, *Native Kumo Relational*).
2. **The Flattening Loss Bar Chart:** Performance gap (`Native Relational − Flattened Tabular`) grouped by *Cold-Start vs. Warm-Start* entities.

---

### Your Immediate Day-1 Checklist
1. Create the folder structure above and install `structured-data-models` + `relbench`.
2. Write `src/data/load_relbench.py` to download `rel-trial`, print every table's row count, primary/foreign keys, and `study-outcome` label balance.
3. Verify your GPU works inside Python (`torch.cuda.is_available() == True`) and run a tiny smoke test (`n_context=300`) with `KumoTabular`.

Once `load_relbench.py` prints the `rel-trial` schema on your machine, paste the table names/columns here if you want help writing the exact `flatten.py` script or the `metrics.py` calibration code.

