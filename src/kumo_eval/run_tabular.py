import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import sdm

# Allow importing src/metrics.py when running directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.metrics import (
    evaluate_predictions,
    append_result_log,
    reset_vram,
    get_peak_vram_mb,
)

# ==========================================================
# SETTINGS
# ==========================================================
SEEDS = [42, 123, 2026]
CONTEXT_SIZES = [500, 1000, 2500, 5000, 10000]  # train_flat has 11,994 rows
NUM_ESTIMATORS = 8
QUERY_BATCH_SIZE = 512  # Keeps peak VRAM comfortable on RTX 3060 (12GB)

TRAIN_PATH = "data_cache/train_flat.parquet"
EVAL_PATH = "data_cache/val_flat.parquet"  # Labeled temporal split (n=960), matches all models

PREDS_DIR = "results/logs/preds"
LOG_CSV = "results/logs/benchmark_logs.csv"

# Columns that should NOT be fed into the model as features
DROP_COLS = ["nct_id", "timestamp", "outcome", "density_slice", "total_linked_records"]


def get_target_col(df):
    """Find the target column name automatically."""
    for candidate in ["outcome", "target", "label"]:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Could not find target column in: {list(df.columns)}")


def get_positive_probs(pred_table, positive_label=1):
    """
    Convert KumoTabular's output TableTensor into a 1D numpy array
    of predicted probabilities for the positive class (label 1).
    """
    pred_df = pred_table.to_pandas()

    for col in [positive_label, str(positive_label), f"{positive_label}.0", True]:
        if col in pred_df.columns:
            return pred_df[col].to_numpy(dtype=np.float64)

    if pred_df.shape[1] == 2:
        return pred_df.iloc[:, 1].to_numpy(dtype=np.float64)

    raise ValueError(f"Could not find positive class column in: {list(pred_df.columns)}")


def log_model_results(
    model_name, seed, n_context, y_true, y_prob, density_slices, infer_time, peak_vram_mb
):
    """Save predictions and append overall + sliced metrics to benchmark_logs.csv."""
    os.makedirs(PREDS_DIR, exist_ok=True)
    pred_path = os.path.join(PREDS_DIR, f"{model_name}_seed{seed}_n{n_context}.npy")
    np.save(pred_path, y_prob)

    slices_to_eval = [("overall", np.ones(len(y_true), dtype=bool))]
    for slice_name in ["cold_start", "medium", "warm_start"]:
        mask = (density_slices == slice_name)
        if mask.sum() > 0 and len(np.unique(y_true[mask])) >= 2:
            slices_to_eval.append((slice_name, mask))

    for slice_name, mask in slices_to_eval:
        scores = evaluate_predictions(y_true[mask], y_prob[mask])
        row = {
            "model": model_name,
            "seed": seed,
            "n_context": n_context,
            "density_slice": slice_name,
            "n_samples": int(mask.sum()),
            "auroc": scores["auroc"],
            "pr_auc": scores["pr_auc"],
            "brier": scores["brier"],
            "ece": scores["ece"],
            "fit_time_sec": 0.0,  # Zero-shot: no gradient training
            "infer_time_sec": round(infer_time, 4),
            "peak_vram_mb": round(peak_vram_mb, 2),
        }
        append_result_log(row, csv_path=LOG_CSV)

        if slice_name == "overall":
            print(
                f"  -> {model_name:14s} | AUROC={scores['auroc']:.4f} | "
                f"PR-AUC={scores['pr_auc']:.4f} | ECE={scores['ece']:.4f} | "
                f"infer={infer_time:.2f}s | VRAM={peak_vram_mb:.1f} MB"
            )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading flattened parquet files ...")
    train_full = pd.read_parquet(TRAIN_PATH)
    eval_df = pd.read_parquet(EVAL_PATH)

    target_col = get_target_col(train_full)
    density_slices = eval_df["density_slice"].values
    y_eval = eval_df[target_col].values.astype(int)

    drop_list = [c for c in DROP_COLS + [target_col] if c in train_full.columns]
    feature_cols = [c for c in train_full.columns if c not in drop_list]

    print(f"Train rows: {len(train_full):,} | Eval (val) rows: {len(eval_df):,} | Features: {len(feature_cols)}")
    print(f"Target column: '{target_col}'")

    print("\nLoading sdm.models.KumoTabular ...")
    model = sdm.models.KumoTabular(device=device)

    for seed in SEEDS:
        for n_context in CONTEXT_SIZES:
            print(f"\n{'=' * 60}")
            print(f"RUN: KumoTabular | seed={seed} | n_context={n_context}")
            print(f"{'=' * 60}")

            train_sample = train_full.sample(n=n_context, random_state=seed)

            ctx_df = train_sample[feature_cols + [target_col]].copy().reset_index(drop=True)
            qry_df = eval_df[feature_cols].copy().reset_index(drop=True)

            stypes = sdm.infer_stypes(ctx_df, overrides={target_col: "categorical"})
            feat_stypes = {k: v for k, v in stypes.items() if k != target_col}

            ctx_table = sdm.TableTensor.from_pandas(df=ctx_df, stypes=stypes, device=device)
            x_context = ctx_table.drop_columns(target_col)
            y_context = ctx_table[:, target_col]

            reset_vram()
            t0 = time.perf_counter()

            all_probs = []
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                model.fit(x=x_context, y=y_context, num_estimators=NUM_ESTIMATORS)
                try:
                    for start in range(0, len(qry_df), QUERY_BATCH_SIZE):
                        end = start + QUERY_BATCH_SIZE
                        batch_df = qry_df.iloc[start:end]
                        x_batch = sdm.TableTensor.from_pandas(
                            df=batch_df, stypes=feat_stypes, device=device
                        )
                        batch_out = model.predict(x_batch)
                        all_probs.append(get_positive_probs(batch_out, positive_label=1))
                finally:
                    model.clear()

            infer_time = time.perf_counter() - t0
            peak_vram_mb = get_peak_vram_mb()

            y_prob = np.concatenate(all_probs)
            log_model_results(
                model_name="kumo_tabular",
                seed=seed,
                n_context=n_context,
                y_true=y_eval,
                y_prob=y_prob,
                density_slices=density_slices,
                infer_time=infer_time,
                peak_vram_mb=peak_vram_mb,
            )

            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"\nAll KumoTabular runs finished! Results saved to {LOG_CSV}")


if __name__ == "__main__":
    main()
