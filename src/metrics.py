"""
src/metrics.py
Standardized metric computation and CSV logging for the Kumo Flattening Benchmark.
Fixes CSV path mismatch: defaults to "results/logs/benchmark_logs.csv".
Tracks separated graph-sampling time vs. GPU fit/predict time for apples-to-apples Pareto comparisons.
"""
import os
import csv
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, f1_score

DEFAULT_LOG_CSV = "results/logs/benchmark_logs.csv"

LOG_FIELDS = [
    "timestamp",
    "dataset",
    "task",
    "model",
    "variant",
    "eval_split",
    "seed",
    "num_estimators",
    "max_neighbors",
    "slice_name",
    "n_samples",
    "auroc",
    "auprc",
    "log_loss",
    "f1_macro",
    "sampling_time_sec",
    "fit_time_sec",
    "predict_time_sec",
    "total_infer_time_sec",
    "peak_vram_mb",
    "notes",
]


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute standard binary classification metrics safely."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob).astype(float), 1e-7, 1 - 1e-7)
    y_pred = (y_prob >= threshold).astype(int)

    out = {
        "auroc": float("nan"),
        "auprc": float("nan"),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    return out


def compute_slice_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_col: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    """Compute metrics overall and broken down by entity density slice (e.g., cold_start vs warm_start)."""
    results = {"overall": {"n_samples": int(len(y_true)), **compute_binary_metrics(y_true, y_prob)}}
    for val in sorted(np.unique(slice_col)):
        mask = slice_col == val
        if mask.sum() > 0:
            results[str(val)] = {
                "n_samples": int(mask.sum()),
                **compute_binary_metrics(y_true[mask], y_prob[mask]),
            }
    return results


def append_result_log(
    row: Dict[str, Any],
    csv_path: str = DEFAULT_LOG_CSV,
) -> None:
    """Append a single benchmark result row to the canonical CSV log."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    file_exists = os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0

    record = {k: row.get(k, "") for k in LOG_FIELDS}
    if not record["timestamp"]:
        record["timestamp"] = datetime.utcnow().isoformat(timespec="seconds")

    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)
