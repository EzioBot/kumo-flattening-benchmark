"""
src/data/flatten.py
Complete leak-free temporal feature flattening for RelBench 3.1.0+.
Loads RelBench datasets via relbench.load_dataset / dataset.load_task,
prevents post-outcome & future leakage, assigns cold_start / warm_start
density slices, and writes:
  - data/processed/train_flat.parquet
  - data/processed/val_flat.parquet
"""
import argparse
import os
import numpy as np
import pandas as pd


def strict_filter_past(
    target_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    join_key: str,
    target_time_col: str,
    hist_time_col: str,
    allow_equal: bool = False,
) -> pd.DataFrame:
    """
    Join target entities to historical records while strictly preventing future leakage.
    Conservative default: drops historical rows with NaT timestamps.
    """
    merged = (
        target_df[[join_key, target_time_col]]
        .drop_duplicates()
        .merge(hist_df, on=join_key, how="left", suffixes=("", "_hist"))
    )
    t_target = pd.to_datetime(merged[target_time_col], errors="coerce")
    t_hist = pd.to_datetime(merged[hist_time_col], errors="coerce")

    if allow_equal:
        is_past = t_hist.notna() & t_target.notna() & (t_hist <= t_target)
    else:
        is_past = t_hist.notna() & t_target.notna() & (t_hist < t_target)

    return merged.loc[is_past].copy()


def assign_density_slice(past_counts: pd.Series, cold_threshold: int = 0) -> np.ndarray:
    """Assign each entity to cold_start or warm_start based strictly on past link count."""
    return np.where(past_counts.fillna(0) <= cold_threshold, "cold_start", "warm_start")


def flatten_rel_trial(db, task, split_name: str) -> pd.DataFrame:
    """Build a leak-free flattened table for rel-trial / study-outcome."""
    split_table = task.get_table(split_name)
    df = split_table.df.copy()

    entity_col = "nct_id"
    time_col = "date" if "date" in df.columns else "start_date"

    studies_df = db.table_dict["studies"].df.copy()

    # Drop known post-outcome leakage columns
    leaky_cols = [
        "completion_date",
        "primary_completion_date",
        "last_update_posted_date",
        "why_stopped",
        "overall_status",
    ]
    safe_studies = studies_df.drop(
        columns=[c for c in leaky_cols if c in studies_df.columns], errors="ignore"
    )

    # Merge safe study attributes onto split table
    overlap_cols = [c for c in safe_studies.columns if c in df.columns and c != entity_col]
    safe_studies = safe_studies.drop(columns=overlap_cols, errors="ignore")
    out = df.merge(safe_studies, on=entity_col, how="left")

    # Compute strictly past sponsor trial counts (leak-free 2-hop history)
    if "sponsors_studies" in db.table_dict:
        ss = db.table_dict["sponsors_studies"].df.copy()
        study_times = studies_df[[entity_col, "start_date"]].rename(
            columns={"start_date": "hist_start_date"}
        )
        ss_timed = ss.merge(study_times, on=entity_col, how="left")

        target_sponsors = (
            out[[entity_col, time_col]]
            .drop_duplicates()
            .merge(ss[[entity_col, "sponsor_id"]], on=entity_col, how="left")
        )
        hist = target_sponsors.merge(
            ss_timed[["sponsor_id", entity_col, "hist_start_date"]],
            on="sponsor_id",
            suffixes=("", "_hist"),
        )

        t_cur = pd.to_datetime(hist[time_col], errors="coerce")
        t_hist = pd.to_datetime(hist["hist_start_date"], errors="coerce")
        is_past = (
            t_hist.notna()
            & t_cur.notna()
            & (t_hist < t_cur)
            & (hist[entity_col] != hist[f"{entity_col}_hist"])
        )

        past_counts = (
            hist.loc[is_past]
            .groupby(entity_col)[f"{entity_col}_hist"]
            .nunique()
            .rename("sponsor_past_trial_count")
        )
        out = out.merge(past_counts, on=entity_col, how="left")
        out["sponsor_past_trial_count"] = out["sponsor_past_trial_count"].fillna(0).astype(int)
    else:
        out["sponsor_past_trial_count"] = 0

    # Add facility, intervention, and condition counts if tables exist
    for table_name, col_name in [
        ("facilities_studies", "num_facilities"),
        ("interventions_studies", "num_interventions"),
        ("conditions_studies", "num_conditions"),
    ]:
        if table_name in db.table_dict:
            counts = (
                db.table_dict[table_name]
                .df.groupby(entity_col)
                .size()
                .rename(col_name)
            )
            out = out.merge(counts, on=entity_col, how="left")
            out[col_name] = out[col_name].fillna(0).astype(int)

    out["density_slice"] = assign_density_slice(out["sponsor_past_trial_count"])
    return out


def main():
    parser = argparse.ArgumentParser(description="Leak-free temporal flattening pipeline.")
    parser.add_argument("--dataset", type=str, default="rel-trial")
    parser.add_argument("--task", type=str, default="study-outcome")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # RelBench 3.1.0+ API
    import relbench

    print(f"[flatten] Loading {args.dataset} / {args.task} from RelBench {relbench.__version__}...")
    dataset = relbench.load_dataset(args.dataset)
    task = dataset.load_task(args.task)
    db = dataset.get_db()

    if args.dataset == "rel-trial":
        train_df = flatten_rel_trial(db, task, "train")
        val_df = flatten_rel_trial(db, task, "val")
    else:
        # Generic fallback for other RelBench datasets (rel-f1, rel-stack)
        train_df = task.get_table("train").df.copy()
        val_df = task.get_table("val").df.copy()
        train_df["density_slice"] = "overall"
        val_df["density_slice"] = "overall"

    train_path = os.path.join(args.out_dir, "train_flat.parquet")
    val_path = os.path.join(args.out_dir, "val_flat.parquet")

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    print(f"[flatten] Saved {train_path} -> shape={train_df.shape}")
    print(f"[flatten] Saved {val_path}   -> shape={val_df.shape}")
    if "density_slice" in val_df.columns:
        print(f"[flatten] Val density slices:\n{val_df['density_slice'].value_counts()}")


if __name__ == "__main__":
    main()