import json
import os
import numpy as np
import pandas as pd
import relbench

def load_rel_trial_data(
    dataset_name="relbench/v1/rel-trial",
    task_name="study-outcome",
    max_test_samples=None,
    seed=42,
    save_dir="results",
):
    """
    Loads the RelBench rel-trial dataset and study-outcome task,
    runs sanity checks, and saves a fixed list of test entity IDs.
    """
    print(f"Loading dataset: {dataset_name} ...")
    dataset = relbench.load_dataset(dataset_name)
    db = dataset.get_db()

    print(f"Loading task: {task_name} ...")
    task = dataset.load_task(task_name)

    train_table = task.get_table("train")
    val_table = task.get_table("val")
    test_table = task.get_table("test")

    # ==========================================================
    # SANITY CHECK 1: Database schema (tables, rows, keys, time)
    # ==========================================================
    print("\n" + "=" * 60)
    print("DATABASE SCHEMA")
    print("=" * 60)

    for table_name, table in db.table_dict.items():
        num_rows = len(table.df)
        pkey = table.pkey_col
        fkeys = table.fkey_col_to_pkey_table
        time_col = table.time_col

        print(f"\nTable: {table_name}")
        print(f"  Rows:         {num_rows:,}")
        print(f"  Primary key:  {pkey}")
        print(f"  Foreign keys: {fkeys}")
        print(f"  Time column:  {time_col}")

    # ==========================================================
    # SANITY CHECK 2: Label distribution (train, val, test)
    # ==========================================================
    target_col = task.target_col
    entity_col = task.entity_col
    time_col = task.time_col

    print("\n" + "=" * 60)
    print(f"LABEL DISTRIBUTION (target: '{target_col}')")
    print("=" * 60)

    for split_name, split_table in [
        ("train", train_table),
        ("val", val_table),
        ("test", test_table),
    ]:
        df = split_table.df
        print(f"\nSplit: {split_name} ({len(df):,} rows)")

        # RelBench hides test labels in some tasks, so we check first
        if target_col in df.columns:
            counts = df[target_col].value_counts(dropna=False).sort_index()
            for label, count in counts.items():
                pct = (count / len(df)) * 100
                print(f"  Label {label}: {count:,} ({pct:.2f}%)")
        else:
            print("  (Labels are hidden for this split)")

    # ==========================================================
    # SANITY CHECK 3: Strict temporal ordering
    # ==========================================================
    print("\n" + "=" * 60)
    print("TEMPORAL ORDERING CHECK")
    print("=" * 60)

    train_max = pd.to_datetime(train_table.df[time_col]).max()
    val_min = pd.to_datetime(val_table.df[time_col]).min()
    val_max = pd.to_datetime(val_table.df[time_col]).max()
    test_min = pd.to_datetime(test_table.df[time_col]).min()

    print(f"max(train.time): {train_max}")
    print(f"min(val.time):   {val_min}")
    print(f"max(val.time):   {val_max}")
    print(f"min(test.time):  {test_min}")

    is_ordered = (train_max <= val_min) and (val_min <= test_min)
    if is_ordered:
        print("PASS: Temporal ordering is valid (no future leakage).")
    else:
        print("WARNING: Temporal ordering check failed!")

    # ==========================================================
    # FIX DETERMINISTIC TEST SUBSET & SAVE ENTITY IDs
    # ==========================================================
    test_df = test_table.df
    all_test_ids = test_df[entity_col].tolist()

    if max_test_samples is not None and len(all_test_ids) > max_test_samples:
        rng = np.random.default_rng(seed)
        chosen_ids = rng.choice(
            all_test_ids, size=max_test_samples, replace=False
        ).tolist()
        print(
            f"\nDownsampled test set from {len(all_test_ids):,} "
            f"to {len(chosen_ids):,} entities (seed={seed})."
        )
    else:
        chosen_ids = all_test_ids
        print(f"\nUsing full test set: {len(chosen_ids):,} entities.")

    os.makedirs(save_dir, exist_ok=True)
    ids_path = os.path.join(save_dir, "test_entity_ids.json")
    with open(ids_path, "w") as f:
        json.dump(
            {
                "dataset": dataset_name,
                "task": task_name,
                "entity_col": entity_col,
                "seed": seed,
                "n_test_samples": len(chosen_ids),
                "entity_ids": chosen_ids,
            },
            f,
            indent=2,
        )
    print(f"Saved fixed test entity IDs to: {ids_path}")

    return db, task, train_table, val_table, test_table, chosen_ids


if __name__ == "__main__":
    load_rel_trial_data(
        dataset_name="relbench/v1/rel-trial",
        task_name="study-outcome",
        max_test_samples=None,
        seed=42,
        save_dir="results",
    )
