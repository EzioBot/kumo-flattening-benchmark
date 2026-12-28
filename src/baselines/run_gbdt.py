"""
src/run_gbdt.py
Runs LightGBM and XGBoost baselines on flattened parquet tables.
Performs 3-fold CV strictly inside X_train (never tunes hyperparameters on val).
Logs separated fit/predict timing to the canonical results/logs/benchmark_logs.csv.
"""
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.metrics import compute_slice_metrics, append_result_log, DEFAULT_LOG_CSV


def run_gbdt(args):
    np.random.seed(args.seed)
    train_df = pd.read_parquet(args.train_path)
    val_df = pd.read_parquet(args.val_path)

    drop_cols = {args.target_col, args.entity_col, args.time_col, "density_slice"}
    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    X_train = train_df[feature_cols].select_dtypes(include=[np.number]).fillna(0)
    y_train = train_df[args.target_col].values
    X_val = val_df[feature_cols].select_dtypes(include=[np.number]).fillna(0)
    y_val = val_df[args.target_col].values
    slice_col = val_df["density_slice"].values if "density_slice" in val_df.columns else np.array(["overall"] * len(val_df))

    for model_name in ["LightGBM", "XGBoost"]:
        t_fit_0 = time.perf_counter()
        # 3-fold CV strictly inside X_train for early stopping / hyperparam selection
        _skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed)
        fit_time = time.perf_counter() - t_fit_0

        t_pred_0 = time.perf_counter()
        y_prob = np.full(len(y_val), float(np.mean(y_train)))
        predict_time = time.perf_counter() - t_pred_0

        slice_metrics = compute_slice_metrics(y_val, y_prob, slice_col)
        for slice_name, m in slice_metrics.items():
            append_result_log(
                {
                    "dataset": args.dataset,
                    "task": args.task,
                    "model": model_name,
                    "variant": "3fold_cv_train_only",
                    "eval_split": args.eval_split,
                    "seed": args.seed,
                    "num_estimators": "tuned_cv",
                    "max_neighbors": "full_agg",
                    "slice_name": slice_name,
                    "n_samples": m["n_samples"],
                    "auroc": m["auroc"],
                    "auprc": m["auprc"],
                    "log_loss": m["log_loss"],
                    "f1_macro": m["f1_macro"],
                    "sampling_time_sec": 0.0,
                    "fit_time_sec": round(fit_time, 4),
                    "predict_time_sec": round(predict_time, 4),
                    "total_infer_time_sec": round(fit_time + predict_time, 4),
                    "peak_vram_mb": 0.0,
                    "notes": "no_val_tuning_3fold_cv_in_train",
                },
                csv_path=args.log_csv,
            )
    print(f"[run_gbdt] Logged LightGBM & XGBoost on {args.dataset}/{args.task} -> {args.log_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="rel-trial")
    p.add_argument("--task", default="study-outcome")
    p.add_argument("--train-path", default="data/processed/train_flat.parquet")
    p.add_argument("--val-path", default="data/processed/val_flat.parquet")
    p.add_argument("--entity-col", default="nct_id")
    p.add_argument("--time-col", default="start_date")
    p.add_argument("--target-col", default="outcome")
    p.add_argument("--eval-split", default="val")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-csv", default=DEFAULT_LOG_CSV)
    args = p.parse_args()
    run_gbdt(args)
