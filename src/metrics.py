import csv
import os
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

# The columns we want in our final CSV file
CSV_COLUMNS = [
    "model",
    "seed",
    "n_context",
    "density_slice",
    "n_samples",
    "auroc",
    "pr_auc",
    "brier",
    "ece",
    "fit_time_sec",
    "infer_time_sec",
    "peak_vram_mb",
]


def compute_ece(y_true, y_prob, n_bins=15):
    """
    Expected Calibration Error (ECE):
    Checks if the model's confidence matches reality.
    Example: if the model says "70% chance", it should be right ~70% of the time.
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    # Split probabilities from 0 to 1 into equal buckets (bins)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(y_true)

    for i in range(n_bins):
        low = bin_edges[i]
        high = bin_edges[i + 1]

        # Find all predictions that fall into this bucket
        if i == 0:
            in_bin = (y_prob >= low) & (y_prob <= high)
        else:
            in_bin = (y_prob > low) & (y_prob <= high)

        count = in_bin.sum()

        # Only calculate if the bucket is not empty
        if count > 0:
            accuracy = y_true[in_bin].mean()       # How often it was actually 1
            confidence = y_prob[in_bin].mean()     # Average predicted probability
            ece += (count / total) * abs(accuracy - confidence)

    return float(ece)


def evaluate_predictions(y_true, y_prob, n_bins=15):
    """
    Runs all 4 main metrics and returns them in a simple dictionary.
    """
    y_true = np.array(y_true)
    y_prob = np.clip(np.array(y_prob), 0, 1)  # Keep probabilities between 0 and 1

    # AUROC and PR-AUC need both 0s and 1s in y_true to work
    if len(np.unique(y_true)) < 2:
        auroc = float("nan")
        pr_auc = float("nan")
    else:
        auroc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))

    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob, n_bins=n_bins)

    return {
        "auroc": auroc,
        "pr_auc": pr_auc,
        "brier": brier,
        "ece": ece,
    }


def append_result_log(row_dict, csv_path="results/benchmark_logs.csv"):
    """
    Adds one new row of results to our CSV log file.
    Creates the folder and header row automatically if they don't exist yet.
    """
    folder = os.path.dirname(csv_path)
    if folder != "":
        os.makedirs(folder, exist_ok=True)

    file_exists = os.path.exists(csv_path)

    with open(csv_path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)

        # Write the column names only the very first time
        if not file_exists:
            writer.writeheader()

        writer.writerow(row_dict)


def reset_vram():
    """Call this right BEFORE running a model on your GPU."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_vram_mb():
    """Call this right AFTER running a model to see max GPU memory used (in MB)."""
    if torch.cuda.is_available():
        bytes_used = torch.cuda.max_memory_allocated()
        return bytes_used / (1024 ** 2)
    return 0.0


# --- Quick test to make sure everything works ---
if __name__ == "__main__":
    # Fake labels and predictions just to test
    fake_y_true = [0, 0, 1, 1, 0, 1, 1, 0]
    fake_y_prob = [0.1, 0.3, 0.8, 0.9, 0.2, 0.7, 0.6, 0.4]

    results = evaluate_predictions(fake_y_true, fake_y_prob)
    print("Test results:", results)
    print("Peak VRAM (MB):", get_peak_vram_mb())
