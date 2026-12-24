import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import optuna
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

# Allow importing src/metrics.py when running directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.metrics import evaluate_predictions, append_result_log

# Silence verbose Optuna logs so terminal output stays clean
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ==========================================================
# SETTINGS
# ==========================================================
SEEDS = [42, 123, 2026]
CONTEXT_SIZES = [500, 1000, 2500, 5000, 10000]  # train_flat has 11,994 rows
N_TRIALS = 25

TRAIN_PATH = "data_cache/train_flat.parquet"
VAL_PATH = "data_cache/val_flat.parquet"

PREDS_DIR = "results/logs/preds"
LOG_CSV = "results/logs/benchmark_logs.csv"

# Columns that should NOT be used as input features
DROP_COLS = ["nct_id", "timestamp", "outcome", "density_slice", "total_linked_records"]


def get_target_col(df):
    """Find the target column name automatically."""
    for candidate in ["outcome", "target", "label"]:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Could not find target column in: {list(df.columns)}")


def prepare_features(train_df, eval_df, target_col):
    """
    Separate features (X) and target (y), and encode text/categorical columns
    using OrdinalEncoder fit STRICTLY on the sampled training rows.
    """
    drop_list = [c for c in DROP_COLS + [target_col] if c in train_df.columns]
    feature_cols = [c for c in train_df.columns if c not in drop_list]

    X_train = train_df[feature_cols].copy()
    X_eval = eval_df[feature_cols].copy()

    y_train = train_df[target_col].values.astype(int)
    y_eval = eval_df[target_col].values.astype(int)

    cat_cols = X_train.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    if len(cat_cols) > 0:
        for col in cat_cols:
            X_train[col] = X_train[col].astype(str).fillna("MISSING")
            X_eval[col] = X_eval[col].astype(str).fillna("MISSING")

        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train[cat_cols] = encoder.fit_transform(X_train[cat_cols])
        X_eval[cat_cols] = encoder.transform(X_eval[cat_cols])

    return X_train, y_train, X_eval, y_eval


def tune_and_train_lightgbm(X_train, y_train, seed, n_trials=25):
    """Tune LightGBM via 3-fold CV inside X_train (no peeking at eval_df), then refit."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def objective(trial):
        params = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "random_state": seed,
            "n_estimators": 300,
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
        scores = []
        for tr_idx, va_idx in cv.split(X_train, y_train):
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train.iloc[tr_idx],
                y_train[tr_idx],
                eval_set=[(X_train.iloc[va_idx], y_train[va_idx])],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            val_preds = model.predict_proba(X_train.iloc[va_idx])[:, 1]
            scores.append(roc_auc_score(y_train[va_idx], val_preds))
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials)

    best_params = {
        **study.best_params,
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        "random_state": seed,
        "n_estimators": 300,
    }
    t0 = time.perf_counter()
    best_model = lgb.LGBMClassifier(**best_params)
    best_model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    return best_model, fit_time


def tune_and_train_xgboost(X_train, y_train, seed, n_trials=25):
    """Tune XGBoost via 3-fold CV inside X_train (no peeking at eval_df), then refit."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def objective(trial):
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "random_state": seed,
            "n_estimators": 300,
            "early_stopping_rounds": 30,
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
        scores = []
        for tr_idx, va_idx in cv.split(X_train, y_train):
            model = xgb.XGBClassifier(**params)
            model.fit(
                X_train.iloc[tr_idx],
                y_train[tr_idx],
                eval_set=[(X_train.iloc[va_idx], y_train[va_idx])],
                verbose=False,
            )
            val_preds = model.predict_proba(X_train.iloc[va_idx])[:, 1]
            scores.append(roc_auc_score(y_train[va_idx], val_preds))
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials)

    best_params = {
        **study.best_params,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "random_state": seed,
        "n_estimators": 300,
    }
    t0 = time.perf_counter()
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(X_train, y_train, verbose=False)
    fit_time = time.perf_counter() - t0
    return best_model, fit_time


def log_model_results(
    model_name, seed, n_context, y_true, y_prob, density_slices, fit_time, infer_time
):
    """Save predictions and log overall + sliced metrics to benchmark_logs.csv."""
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
            "fit_time_sec": round(fit_time, 4),
            "infer_time_sec": round(infer_time, 4),
            "peak_vram_mb": 0.0,
        }
        append_result_log(row, csv_path=LOG_CSV)

        if slice_name == "overall":
            print(
                f"  -> {model_name:8s} | AUROC={scores['auroc']:.4f} | "
                f"PR-AUC={scores['pr_auc']:.4f} | ECE={scores['ece']:.4f} | "
                f"fit={fit_time:.2f}s | infer={infer_time:.4f}s"
            )


def main():
    print("Loading flattened parquet files ...")
    train_full = pd.read_parquet(TRAIN_PATH)
    eval_df = pd.read_parquet(VAL_PATH)  # Labeled temporal split (n=960), same as Kumo Relational

    target_col = get_target_col(train_full)
    density_slices = eval_df["density_slice"].values

    print(f"Train rows: {len(train_full):,} | Eval (val) rows: {len(eval_df):,}")
    print(f"Target column: '{target_col}'")

    for seed in SEEDS:
        for n_context in CONTEXT_SIZES:
            print(f"\n{'=' * 60}")
            print(f"RUN: seed={seed} | n_context={n_context}")
            print(f"{'=' * 60}")

            train_sample = train_full.sample(n=n_context, random_state=seed)
            X_train, y_train, X_eval, y_eval = prepare_features(
                train_sample, eval_df, target_col
            )

            # --- LightGBM ---
            lgb_model, lgb_fit_time = tune_and_train_lightgbm(
                X_train, y_train, seed=seed, n_trials=N_TRIALS
            )
            t0 = time.perf_counter()
            lgb_preds = lgb_model.predict_proba(X_eval)[:, 1]
            lgb_infer_time = time.perf_counter() - t0
            log_model_results(
                "lightgbm", seed, n_context, y_eval, lgb_preds,
                density_slices, lgb_fit_time, lgb_infer_time
            )

            # --- XGBoost ---
            xgb_model, xgb_fit_time = tune_and_train_xgboost(
                X_train, y_train, seed=seed, n_trials=N_TRIALS
            )
            t0 = time.perf_counter()
            xgb_preds = xgb_model.predict_proba(X_eval)[:, 1]
            xgb_infer_time = time.perf_counter() - t0
            log_model_results(
                "xgboost", seed, n_context, y_eval, xgb_preds,
                density_slices, xgb_fit_time, xgb_infer_time
            )

    print(f"\nAll baseline runs finished! Results saved to {LOG_CSV}")


if __name__ == "__main__":
    main()
