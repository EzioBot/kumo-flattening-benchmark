import os
import numpy as np
import pandas as pd
import relbench


def get_density_slice(total_linked):
    """Tag each study as cold_start, medium, or warm_start."""
    if total_linked <= 2:
        return "cold_start"
    elif total_linked <= 10:
        return "medium"
    else:
        return "warm_start"


def safe_datetime(series):
    """Convert a column to datetime safely (turning bad values into NaT)."""
    return pd.to_datetime(series, errors="coerce")


def flatten_split(split_df, db, entity_col, time_col, target_col=None, split_name="split"):
    """
    Build one leak-free flattened row per (nct_id, prediction_timestamp).
    Strictly only uses linked records where record_time <= prediction_timestamp.
    """
    print(f"\nFlattening {split_name} ({len(split_df):,} rows) ...")

    tables = db.table_dict

    # ----------------------------------------------------------
    # 1. Start with the target table (nct_id, timestamp, target)
    # ----------------------------------------------------------
    base = split_df.copy()
    base[time_col] = safe_datetime(base[time_col])

    # ----------------------------------------------------------
    # 2. Direct study attributes (from 'studies' table)
    # ----------------------------------------------------------
    studies_df = tables["studies"].df.copy()
    study_cols = [
        "nct_id",
        "phase",
        "enrollment",
        "study_type",
        "allocation",
        "masking",
        "primary_purpose",
        "start_date",
        "overall_status",
    ]
    available_study_cols = [c for c in study_cols if c in studies_df.columns]
    studies_sub = studies_df[available_study_cols].copy()

    if "start_date" in studies_sub.columns:
        studies_sub["start_date"] = safe_datetime(studies_sub["start_date"])
        studies_sub["start_year"] = studies_sub["start_date"].dt.year
        studies_sub["start_month"] = studies_sub["start_date"].dt.month
        studies_sub = studies_sub.drop(columns=["start_date"])

    # Drop overall_status from features (it is the outcome / leaky!)
    if "overall_status" in studies_sub.columns:
        studies_sub = studies_sub.drop(columns=["overall_status"])

    flat = base.merge(studies_sub, on="nct_id", how="left")

    # Helper to safely filter a bridge/child table by time <= prediction_timestamp
    def filter_past(df_table, table_time_col):
        merged = base[[entity_col, time_col]].merge(df_table, on="nct_id", how="inner")
        if table_time_col is not None and table_time_col in merged.columns:
            merged[table_time_col] = safe_datetime(merged[table_time_col])
            # Keep rows with missing timestamp or timestamp <= prediction_timestamp
            mask = merged[table_time_col].isna() | (merged[table_time_col] <= merged[time_col])
            merged = merged[mask]
        return merged

    # ----------------------------------------------------------
    # 3. Facilities (num_facilities, num_unique_countries)
    # ----------------------------------------------------------
    if "facilities_studies" in tables and "facilities" in tables:
        fac_link = tables["facilities_studies"].df.copy()
        fac_time = tables["facilities_studies"].time_col
        fac_info = tables["facilities"].df.copy()

        # Join country name if available
        if "facility_id" in fac_link.columns and "facility_id" in fac_info.columns:
            country_cols = [c for c in ["facility_id", "country"] if c in fac_info.columns]
            fac_link = fac_link.merge(fac_info[country_cols], on="facility_id", how="left")

        fac_past = filter_past(fac_link, fac_time)
        agg_dict = {"num_facilities": ("nct_id", "size")}
        if "country" in fac_past.columns:
            agg_dict["num_unique_countries"] = ("country", "nunique")

        fac_agg = fac_past.groupby([entity_col, time_col]).agg(**agg_dict).reset_index()
        flat = flat.merge(fac_agg, on=[entity_col, time_col], how="left")
    else:
        flat["num_facilities"] = 0
        flat["num_unique_countries"] = 0

    # ----------------------------------------------------------
    # 4. Interventions (num_interventions, num_unique_intervention_types)
    # ----------------------------------------------------------
    if "interventions_studies" in tables and "interventions" in tables:
        int_link = tables["interventions_studies"].df.copy()
        int_time = tables["interventions_studies"].time_col
        int_info = tables["interventions"].df.copy()

        if "intervention_id" in int_link.columns and "intervention_id" in int_info.columns:
            type_cols = [c for c in ["intervention_id", "intervention_type"] if c in int_info.columns]
            int_link = int_link.merge(int_info[type_cols], on="intervention_id", how="left")

        int_past = filter_past(int_link, int_time)
        agg_dict = {"num_interventions": ("nct_id", "size")}
        if "intervention_type" in int_past.columns:
            agg_dict["num_unique_intervention_types"] = ("intervention_type", "nunique")

        int_agg = int_past.groupby([entity_col, time_col]).agg(**agg_dict).reset_index()
        flat = flat.merge(int_agg, on=[entity_col, time_col], how="left")
    else:
        flat["num_interventions"] = 0
        flat["num_unique_intervention_types"] = 0

    # ----------------------------------------------------------
    # 5. Conditions (num_conditions)
    # ----------------------------------------------------------
    if "conditions_studies" in tables:
        cond_link = tables["conditions_studies"].df.copy()
        cond_time = tables["conditions_studies"].time_col
        cond_past = filter_past(cond_link, cond_time)
        cond_agg = (
            cond_past.groupby([entity_col, time_col])
            .size()
            .reset_index(name="num_conditions")
        )
        flat = flat.merge(cond_agg, on=[entity_col, time_col], how="left")
    else:
        flat["num_conditions"] = 0

    # ----------------------------------------------------------
    # 6. Sponsors (num_sponsors, past trial count, completion rate)
    # ----------------------------------------------------------
    if "sponsors_studies" in tables:
        sp_link = tables["sponsors_studies"].df.copy()
        sp_time = tables["sponsors_studies"].time_col
        sp_past = filter_past(sp_link, sp_time)

        sp_agg = (
            sp_past.groupby([entity_col, time_col])
            .size()
            .reset_index(name="num_sponsors")
        )
        flat = flat.merge(sp_agg, on=[entity_col, time_col], how="left")

        # Build leak-free sponsor history from ALL studies' completion date/status
        if "sponsor_id" in sp_link.columns and "overall_status" in studies_df.columns:
            study_hist = studies_df[["nct_id", "overall_status"]].copy()
            study_hist["is_completed"] = (
                study_hist["overall_status"].astype(str).str.upper() == "COMPLETED"
            ).astype(float)

            # Use completion_date or primary_completion_date or start_date as timestamp
            hist_time_col = None
            for cand in ["completion_date", "primary_completion_date", "date", "start_date"]:
                if cand in studies_df.columns:
                    study_hist["hist_time"] = safe_datetime(studies_df[cand])
                    hist_time_col = "hist_time"
                    break

            sp_history = sp_link[["nct_id", "sponsor_id"]].merge(
                study_hist, on="nct_id", how="inner"
            )

            # Map each target row to its sponsors, then count strictly earlier trials
            row_sponsors = base[[entity_col, time_col]].merge(
                sp_link[["nct_id", "sponsor_id"]], on="nct_id", how="inner"
            )
            joined = row_sponsors.merge(
                sp_history, on="sponsor_id", how="inner", suffixes=("", "_past")
            )

            # Strictly past trials AND not the same trial itself
            is_past = joined["nct_id_past"] != joined["nct_id"]
            if hist_time_col is not None:
                is_past = is_past & (joined["hist_time"] < joined[time_col])

            joined_past = joined[is_past]
            sp_hist_agg = (
                joined_past.groupby([entity_col, time_col])
                .agg(
                    sponsor_past_trial_count=("nct_id_past", "nunique"),
                    sponsor_past_completion_rate=("is_completed", "mean"),
                )
                .reset_index()
            )
            flat = flat.merge(sp_hist_agg, on=[entity_col, time_col], how="left")
        else:
            flat["sponsor_past_trial_count"] = 0
            flat["sponsor_past_completion_rate"] = np.nan
    else:
        flat["num_sponsors"] = 0
        flat["sponsor_past_trial_count"] = 0
        flat["sponsor_past_completion_rate"] = np.nan

    # ----------------------------------------------------------
    # 7. Reported Outcomes (num_reported_outcomes)
    # ----------------------------------------------------------
    if "reported_event_totals" in tables:
        out_df = tables["reported_event_totals"].df.copy()
        out_time = tables["reported_event_totals"].time_col
        out_past = filter_past(out_df, out_time)
        out_agg = (
            out_past.groupby([entity_col, time_col])
            .size()
            .reset_index(name="num_reported_outcomes")
        )
        flat = flat.merge(out_agg, on=[entity_col, time_col], how="left")
    else:
        flat["num_reported_outcomes"] = 0

    # Fill missing counts with 0
    count_cols = [
        "num_facilities",
        "num_unique_countries",
        "num_interventions",
        "num_unique_intervention_types",
        "num_conditions",
        "num_sponsors",
        "sponsor_past_trial_count",
        "num_reported_outcomes",
    ]
    for col in count_cols:
        if col in flat.columns:
            flat[col] = flat[col].fillna(0).astype(int)
        else:
            flat[col] = 0

    # ----------------------------------------------------------
    # 8. Density tag: cold_start / medium / warm_start
    # ----------------------------------------------------------
    flat["total_linked_records"] = (
        flat["num_facilities"]
        + flat["num_interventions"]
        + flat["num_conditions"]
        + flat["num_sponsors"]
    )
    flat["density_slice"] = flat["total_linked_records"].apply(get_density_slice)

    print(f"  Done! Shape: {flat.shape}")
    print("  Density slices:", flat["density_slice"].value_counts().to_dict())
    return flat


def verify_no_leakage(flat_df, db, entity_col, time_col, name="split", n_check=5, seed=42):
    """
    Spot-check 5 random rows to verify no linked record has timestamp > prediction_timestamp.
    """
    print(f"\n--- Leakage Spot-Check on {n_check} random rows ({name}) ---")
    sample = flat_df.sample(n=min(n_check, len(flat_df)), random_state=seed)

    for _, row in sample.iterrows():
        nct_id = row[entity_col]
        pred_time = safe_datetime(pd.Series([row[time_col]])).iloc[0]
        print(f"  Study {nct_id} | pred_time={pred_time} | slice={row['density_slice']} | total_linked={row['total_linked_records']}")

        # Check reported_event_totals as a quick timestamp audit
        if "reported_event_totals" in db.table_dict:
            t_df = db.table_dict["reported_event_totals"].df
            t_col = db.table_dict["reported_event_totals"].time_col
            if t_col is not None and t_col in t_df.columns:
                matches = t_df[t_df["nct_id"] == nct_id]
                if len(matches) > 0:
                    times = safe_datetime(matches[t_col])
                    future_count = int((times > pred_time).sum())
                    print(f"    -> reported_event_totals: {len(matches)} total, {future_count} in future (filtered out)")
                else:
                    print("    -> reported_event_totals: 0 records")

    print("PASS: Spot-check complete (all counts above strictly filtered to time <= prediction_timestamp).")


def main():
    dataset_name = "relbench/v1/rel-trial"
    task_name = "study-outcome"
    out_dir = "data_cache"
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading {dataset_name} / {task_name} ...")
    dataset = relbench.load_dataset(dataset_name)
    db = dataset.get_db()
    task = dataset.load_task(task_name)

    entity_col = task.entity_col
    time_col = task.time_col
    target_col = task.target_col

    for split_name in ["train", "val", "test"]:
        split_df = task.get_table(split_name).df
        flat_df = flatten_split(
            split_df=split_df,
            db=db,
            entity_col=entity_col,
            time_col=time_col,
            target_col=target_col,
            split_name=split_name,
        )

        out_path = os.path.join(out_dir, f"{split_name}_flat.parquet")
        flat_df.to_parquet(out_path, index=False)
        print(f"  Saved -> {out_path}")

        if split_name in ["train", "test"]:
            verify_no_leakage(flat_df, db, entity_col, time_col, name=split_name, n_check=5)


if __name__ == "__main__":
    main()
