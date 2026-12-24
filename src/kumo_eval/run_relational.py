"""
Step 4.3: Native Graph Foundation Model (Kumo Relational - zero-shot)
Matched for: torch 2.16.0+cu132 | relbench 3.1.0 | sdm 0.4.0
- Pure-pandas leak-free RelatedTables builder (zero pyg-lib / cugraph dependency)
- Mini-batched query inference tuned for 12GB VRAM (RTX 3060)
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import relbench
import sdm
import torch
import yaml
from tqdm import tqdm

from src.metrics import append_result_log, evaluate_predictions


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str = "configs/experiment.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _floor_datetimes_to_us(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.floor("us")
            if getattr(out[col].dt, "tz", None) is not None:
                out[col] = out[col].dt.tz_convert("UTC").dt.tz_localize(None)
    return out


def _clean_id_cols(df: pd.DataFrame, id_cols: List[str]) -> pd.DataFrame:
    out = df
    for col in out.columns:
        if col in id_cols and pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].astype("Int64")
        elif out[col].dtype == "object" and col not in id_cols:
            out[col] = out[col].astype("string")
    return out


def _move_related_to_device(rt: sdm.RelatedTables, device: str) -> sdm.RelatedTables:
    if hasattr(rt, "to"):
        return rt.to(device)
    return rt.replace_tables({name: tbl.to(device) for name, tbl in rt.tables.items()})


def precompute_table_schemas(
    db,
    sample_rows: int = 2000,
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, List[str]]]:
    """Infer consistent SDM stypes once per table so fit & predict schemas match."""
    table_stypes: Dict[str, Dict[str, str]] = {}
    table_id_cols: Dict[str, List[str]] = {}

    for tname, rb in db.table_dict.items():
        id_cols: List[str] = []
        if rb.pkey_col is not None:
            id_cols.append(rb.pkey_col)
        id_cols.extend(rb.fkey_col_to_pkey_table.keys())

        sample_df = _clean_id_cols(_floor_datetimes_to_us(rb.df.head(sample_rows)), id_cols)

        overrides: Dict[str, str] = {c: "id" for c in id_cols if c in sample_df.columns}
        if rb.time_col is not None and rb.time_col in sample_df.columns:
            overrides[rb.time_col] = "datetime"

        for col in sample_df.columns:
            if col not in overrides and sample_df[col].isna().all():
                overrides[col] = "text" if pd.api.types.is_string_dtype(sample_df[col]) else "numerical"

        stypes = sdm.infer_stypes(sample_df, text="infer", id="infer", overrides=overrides)

        table_stypes[tname] = stypes
        table_id_cols[tname] = id_cols

    return table_stypes, table_id_cols


def to_table_tensor(
    df: pd.DataFrame,
    stypes: Dict[str, str],
    id_cols: List[str],
    device: str = "cpu",
) -> sdm.TableTensor:
    out = _clean_id_cols(_floor_datetimes_to_us(df), id_cols)
    return sdm.TableTensor.from_pandas(out, stypes=stypes, device=device)


def build_task_table(
    df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    target_col: Optional[str] = None,
) -> sdm.TableTensor:
    keep_cols = [entity_col, time_col]
    overrides = {entity_col: "id", time_col: "datetime"}

    out = df.copy()
    if target_col is not None and target_col in out.columns:
        keep_cols.append(target_col)
        out[target_col] = out[target_col].astype(int).astype(str)
        overrides[target_col] = "categorical"

    out = _floor_datetimes_to_us(out[keep_cols])
    return sdm.TableTensor.from_pandas(out, stypes=overrides, device="cpu")


# ---------------------------------------------------------------------------
# Pure-Pandas Leak-Free Temporal Subgraph Builder (no pyg-lib required)
# ---------------------------------------------------------------------------

def sample_related_tables_pandas(
    db,
    table_stypes: Dict[str, Dict[str, str]],
    table_id_cols: Dict[str, List[str]],
    task_df: pd.DataFrame,
    entity_table: str,
    entity_col: str,
    task_time_col: str,
    max_neighbors_per_entity: int = 16,
    seed: int = 42,
) -> sdm.RelatedTables:
    """
    Leak-free RelatedTables builder using only pandas/numpy:
      For each entity in `task_df`, takes its earliest prediction timestamp
      in the batch as the strict cutoff and drops any linked row with
      row_time > cutoff.
    """
    rng = np.random.default_rng(seed)

    cutoff_by_entity = task_df.groupby(entity_col)[task_time_col].min().to_dict()
    entity_ids = set(cutoff_by_entity.keys())

    ent_rb = db.table_dict[entity_table]
    ent_pk = ent_rb.pkey_col

    sdm_tables: Dict[str, sdm.TableTensor] = {}
    relationships: List[Dict[str, str]] = []
    raw_subsets: Dict[str, pd.DataFrame] = {}

    # 1) Entity table (e.g., studies)
    ent_sub = ent_rb.df[ent_rb.df[ent_pk].isin(entity_ids)].copy()
    raw_subsets[entity_table] = ent_sub
    sdm_tables[entity_table] = to_table_tensor(
        ent_sub, table_stypes[entity_table], table_id_cols[entity_table], device="cpu"
    )
    kept_entity_ids = set(ent_sub[ent_pk].dropna())

    # 2) First-hop tables referencing entity_table
    first_hop_tables: List[str] = []
    for tname, rb in db.table_dict.items():
        if tname == entity_table:
            continue

        fk_to_entity = next(
            (fk for fk, tgt in rb.fkey_col_to_pkey_table.items() if tgt == entity_table),
            None,
        )
        if fk_to_entity is None:
            continue

        sub = rb.df[rb.df[fk_to_entity].isin(kept_entity_ids)].copy()

        # Strict leak-free temporal cutoff
        if rb.time_col is not None and len(sub) > 0:
            cutoffs = sub[fk_to_entity].map(cutoff_by_entity)
            sub = sub[sub[rb.time_col].isna() | (sub[rb.time_col] <= cutoffs)]

        # Cap fan-out per entity for 12GB VRAM stability
        if max_neighbors_per_entity and len(sub) > 0:
            if rb.time_col is not None:
                sub = sub.sort_values(rb.time_col, ascending=False)
                sub = sub.groupby(fk_to_entity, sort=False).head(max_neighbors_per_entity)
            else:
                keep_idx: List[int] = []
                for _, group_idx in sub.groupby(fk_to_entity, sort=False).groups.items():
                    idx_arr = np.asarray(group_idx)
                    if len(idx_arr) > max_neighbors_per_entity:
                        idx_arr = rng.choice(idx_arr, size=max_neighbors_per_entity, replace=False)
                    keep_idx.extend(idx_arr.tolist())
                sub = sub.loc[keep_idx]

        if len(sub) == 0:
            sub = rb.df.iloc[:0].copy()

        raw_subsets[tname] = sub
        sdm_tables[tname] = to_table_tensor(
            sub, table_stypes[tname], table_id_cols[tname], device="cpu"
        )
        relationships.append(
            {
                "left_table": tname,
                "left_columns": fk_to_entity,
                "right_table": entity_table,
                "right_columns": ent_pk,
            }
        )
        first_hop_tables.append(tname)

    # 3) Second-hop parent dimension tables referenced by 1-hop bridge tables
    for tname in first_hop_tables:
        bridge_rb = db.table_dict[tname]
        bridge_sub = raw_subsets[tname]
        for fk_col, parent_name in bridge_rb.fkey_col_to_pkey_table.items():
            if parent_name == entity_table:
                continue
            parent_rb = db.table_dict[parent_name]
            parent_pk = parent_rb.pkey_col
            if parent_pk is None:
                continue

            needed_ids = set(bridge_sub[fk_col].dropna()) if len(bridge_sub) > 0 else set()
            if parent_name not in sdm_tables:
                p_sub = parent_rb.df[parent_rb.df[parent_pk].isin(needed_ids)].copy()
                if len(p_sub) == 0:
                    p_sub = parent_rb.df.iloc[:0].copy()
                raw_subsets[parent_name] = p_sub
                sdm_tables[parent_name] = to_table_tensor(
                    p_sub, table_stypes[parent_name], table_id_cols[parent_name], device="cpu"
                )
            elif len(needed_ids) > 0:
                existing_pks = set(raw_subsets[parent_name][parent_pk].dropna())
                missing_ids = needed_ids - existing_pks
                if missing_ids:
                    extra = parent_rb.df[parent_rb.df[parent_pk].isin(missing_ids)].copy()
                    combined = pd.concat([raw_subsets[parent_name], extra], ignore_index=True)
                    raw_subsets[parent_name] = combined
                    sdm_tables[parent_name] = to_table_tensor(
                        combined,
                        table_stypes[parent_name],
                        table_id_cols[parent_name],
                        device="cpu",
                    )

            relationships.append(
                {
                    "left_table": tname,
                    "left_columns": fk_col,
                    "right_table": parent_name,
                    "right_columns": parent_pk,
                }
            )

    return sdm.RelatedTables(
        tables=sdm_tables,
        relationships=relationships,
        task_links=[
            {
                "task_columns": entity_col,
                "table": entity_table,
                "table_columns": ent_pk,
            }
        ],
    )


# ---------------------------------------------------------------------------
# Alignment & Output Parsing
# ---------------------------------------------------------------------------

def align_with_flat_split(
    raw_df: pd.DataFrame,
    flat_path: Path,
    entity_col: str,
    time_col: str,
    target_col: str,
) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[np.ndarray]]:
    """
    Align RelBench task rows with the exact rows, density_slice tags, and
    ground-truth labels (if hidden on raw test table) saved by flatten.py.
    """
    if not flat_path.exists():
        y_vals = raw_df[target_col].to_numpy(dtype=int) if target_col in raw_df.columns else None
        return raw_df.reset_index(drop=True), None, y_vals

    flat_df = pd.read_parquet(flat_path)
    if entity_col in flat_df.columns and time_col in flat_df.columns:
        keys = flat_df[[entity_col, time_col]].copy()
        keys["_orig_pos"] = np.arange(len(keys))
        merged = keys.merge(raw_df, on=[entity_col, time_col], how="inner")
        merged = merged.sort_values("_orig_pos").drop(columns=["_orig_pos"]).reset_index(drop=True)

        aux_cols = [c for c in ("density_slice", target_col, "y_true", "label") if c in flat_df.columns]
        aux_merge = merged[[entity_col, time_col]].merge(
            flat_df[[entity_col, time_col] + aux_cols].drop_duplicates(
                subset=[entity_col, time_col]
            ),
            on=[entity_col, time_col],
            how="left",
        )
        density = (
            aux_merge["density_slice"].reset_index(drop=True)
            if "density_slice" in aux_merge.columns
            else None
        )

        if target_col in merged.columns and merged[target_col].notna().all():
            y_vals = merged[target_col].to_numpy(dtype=int)
        else:
            y_vals = None
            for cand in (target_col, "y_true", "label"):
                if cand in aux_merge.columns and aux_merge[cand].notna().all():
                    y_vals = aux_merge[cand].to_numpy(dtype=int)
                    break

        return merged, density, y_vals

    density = (
        flat_df["density_slice"].reset_index(drop=True)
        if "density_slice" in flat_df.columns and len(flat_df) == len(raw_df)
        else None
    )
    y_vals = raw_df[target_col].to_numpy(dtype=int) if target_col in raw_df.columns else None
    return raw_df.reset_index(drop=True), density, y_vals


def extract_positive_probs(
    pred_tensor: sdm.TableTensor,
    positive_label: str = "1",
) -> np.ndarray:
    proba_df = pred_tensor.to_pandas()
    for candidate in (positive_label, 1, True, "True", "1.0"):
        if candidate in proba_df.columns:
            return proba_df[candidate].to_numpy(dtype=np.float64)
    raise KeyError(
        f"Positive class '{positive_label}' not found in prediction columns: {list(proba_df.columns)}"
    )


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------

def run_relational_benchmark(
    config_path: str = "configs/experiment.yaml",
    context_sizes_override: Optional[List[int]] = None,
    seeds_override: Optional[List[int]] = None,
    max_neighbors: int = 16,
    num_hops: int = 2,
    query_batch_size: int = 256,
    num_estimators: int = 1,
    offload: Optional[str] = None,
    device: str = "cuda",
) -> None:
    cfg = load_config(config_path)

    dataset_name = cfg["dataset"]["name"].split("/")[-1]  # "rel-trial"
    task_name = cfg["dataset"]["task"]                    # "study-outcome"
    cache_dir = Path(cfg["dataset"]["cache_dir"])

    seeds = seeds_override if seeds_override is not None else cfg["experiment"]["seeds"]
    context_sizes = (
        context_sizes_override
        if context_sizes_override is not None
        else cfg["experiment"]["context_sizes"]
    )
    max_test_samples = cfg["experiment"].get("max_test_samples", None)
    n_bins = cfg["experiment"].get("n_calibration_bins", 15)

    log_csv = Path(cfg["results"]["log_csv"])
    preds_dir = Path(cfg["results"]["predictions_dir"])
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading RelBench 3.x dataset='{dataset_name}', task='{task_name}' ...", flush=True)
    dataset = relbench.load_dataset(dataset_name)
    task = dataset.load_task(task_name)
    db = dataset.get_db()

    entity_table = task.entity_table
    entity_col = task.entity_col
    time_col = task.time_col
    target_col = task.target_col

    train_raw = task.get_table("train").df.reset_index(drop=True)
    eval_split = "test"
    test_raw = task.get_table("test").df.reset_index(drop=True)

    train_df, _, _ = align_with_flat_split(
        train_raw, cache_dir / "train_flat.parquet", entity_col, time_col, target_col
    )
    test_df, test_density, y_test = align_with_flat_split(
        test_raw, cache_dir / "test_flat.parquet", entity_col, time_col, target_col
    )

    # RelBench 3.x hides target labels on task.get_table("test");
    # automatically fall back to the labeled validation split if needed.
    if y_test is None:
        print(
            f"[WARN] '{target_col}' labels are hidden on 'test' in RelBench 3.x. "
            "Falling back to labeled 'val' split for evaluation.",
            flush=True,
        )
        eval_split = "val"
        test_raw = task.get_table("val").df.reset_index(drop=True)
        test_df, test_density, y_test = align_with_flat_split(
            test_raw, cache_dir / "val_flat.parquet", entity_col, time_col, target_col
        )

    if y_test is None:
        raise ValueError(f"Could not find ground-truth '{target_col}' labels on either test or val.")

    print(f"[INFO] Evaluating on split='{eval_split}' (n={len(test_df)})", flush=True)

    print("[INFO] Pre-computing consistent table stypes ...", flush=True)
    table_stypes, table_id_cols = precompute_table_schemas(db)

    print(f"[INFO] Loading KumoRelational on device='{device}' ...", flush=True)
    model = sdm.models.KumoRelational(task="classification", device=device)
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    for n_ctx in context_sizes:
        if n_ctx > len(train_df):
            print(f"[WARN] n_context={n_ctx} > len(train_df)={len(train_df)}. Skipping.", flush=True)
            continue

        for seed in seeds:
            print(
                f"\n[RUN] KumoRelational | seed={seed} | n_context={n_ctx} "
                f"| max_neighbors={max_neighbors} | hops={num_hops} "
                f"| num_estimators={num_estimators} | q_bs={query_batch_size} | offload={offload}",
                flush=True,
            )
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            ctx_df = train_df.sample(n=n_ctx, random_state=seed).reset_index(drop=True)
            ctx_task = build_task_table(ctx_df, entity_col, time_col, target_col=target_col)
            x_ctx = ctx_task.drop_columns(target_col)
            y_ctx = ctx_task[:, target_col]

            t_start = time.perf_counter()
            try:
                related_ctx = sample_related_tables_pandas(
                    db=db,
                    table_stypes=table_stypes,
                    table_id_cols=table_id_cols,
                    task_df=ctx_df,
                    entity_table=entity_table,
                    entity_col=entity_col,
                    task_time_col=time_col,
                    max_neighbors_per_entity=max_neighbors,
                    seed=seed,
                )

                fit_kwargs = dict(
                    num_estimators=num_estimators,
                    estimator_batch_size=1,
                    generator=torch.Generator(device=device).manual_seed(seed),
                    num_hops=num_hops,
                )
                if offload is not None:
                    fit_kwargs["offload"] = offload

                with torch.inference_mode():
                    model.fit(
                        x_ctx.to(device),
                        y_ctx.to(device),
                        _move_related_to_device(related_ctx, device),
                        **fit_kwargs,
                    )

                del related_ctx, x_ctx, y_ctx, ctx_task
                gc.collect()

                all_probs: List[np.ndarray] = []
                n_test = len(test_df)
                for start in tqdm(
                    range(0, n_test, query_batch_size),
                    desc=f"Predict (n={n_ctx}, s={seed})",
                    leave=False,
                ):
                    end = min(start + query_batch_size, n_test)
                    q_slice = test_df.iloc[start:end].reset_index(drop=True)
                    q_task = build_task_table(q_slice, entity_col, time_col, target_col=None)

                    related_q = sample_related_tables_pandas(
                        db=db,
                        table_stypes=table_stypes,
                        table_id_cols=table_id_cols,
                        task_df=q_slice,
                        entity_table=entity_table,
                        entity_col=entity_col,
                        task_time_col=time_col,
                        max_neighbors_per_entity=max_neighbors,
                        seed=seed + start,
                    )

                    with torch.inference_mode():
                        preds = model.predict(
                            q_task.to(device),
                            _move_related_to_device(related_q, device),
                        )

                    all_probs.append(extract_positive_probs(preds, positive_label="1"))
                    del q_task, related_q, preds

                infer_time_sec = time.perf_counter() - t_start
                peak_vram_mb = (
                    torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else 0.0
                )
                y_prob = np.concatenate(all_probs, axis=0)

            except torch.cuda.OutOfMemoryError as oom:
                peak_vram_mb = (
                    torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else 0.0
                )
                print(
                    f"[OOM] Hardware ceiling hit at n_context={n_ctx}, seed={seed}, "
                    f"max_neighbors={max_neighbors}, q_bs={query_batch_size}: {oom}",
                    flush=True,
                )
                append_result_log(
                    {
                        "model": "kumo_relational",
                        "seed": seed,
                        "n_context": n_ctx,
                        "density_slice": "OOM",
                        "n_samples": 0,
                        "auroc": np.nan,
                        "pr_auc": np.nan,
                        "brier": np.nan,
                        "ece": np.nan,
                        "fit_time_sec": 0.0,
                        "infer_time_sec": np.nan,
                        "peak_vram_mb": round(peak_vram_mb, 2),
                    },
                    str(log_csv),
                )
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()
                continue

            pred_out = test_df[[entity_col, time_col]].copy()
            pred_out["y_true"] = y_test
            pred_out["y_prob"] = y_prob
            if test_density is not None:
                pred_out["density_slice"] = test_density.values
            pred_out.to_parquet(
                preds_dir / f"kumo_relational_seed{seed}_n{n_ctx}.parquet",
                index=False,
            )

            overall = evaluate_predictions(y_test, y_prob, n_bins=n_bins)
            append_result_log(
                {
                    "model": "kumo_relational",
                    "seed": seed,
                    "n_context": n_ctx,
                    "density_slice": "overall",
                    "n_samples": len(y_test),
                    **overall,
                    "fit_time_sec": 0.0,
                    "infer_time_sec": round(infer_time_sec, 4),
                    "peak_vram_mb": round(peak_vram_mb, 2),
                },
                str(log_csv),
            )
            print(
                f"  -> overall | AUROC={overall['auroc']:.4f} "
                f"| PR-AUC={overall['pr_auc']:.4f} "
                f"| ECE={overall['ece']:.4f} "
                f"| time={infer_time_sec:.1f}s | peak_vram={peak_vram_mb:.0f} MB",
                flush=True,
            )

            if test_density is not None:
                for slice_name in ("cold_start", "medium", "warm_start"):
                    mask = (test_density == slice_name).to_numpy()
                    if mask.sum() == 0 or len(np.unique(y_test[mask])) < 2:
                        continue
                    slice_metrics = evaluate_predictions(
                        y_test[mask], y_prob[mask], n_bins=n_bins
                    )
                    append_result_log(
                        {
                            "model": "kumo_relational",
                            "seed": seed,
                            "n_context": n_ctx,
                            "density_slice": slice_name,
                            "n_samples": int(mask.sum()),
                            **slice_metrics,
                            "fit_time_sec": 0.0,
                            "infer_time_sec": round(infer_time_sec, 4),
                            "peak_vram_mb": round(peak_vram_mb, 2),
                        },
                        str(log_csv),
                    )

            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run zero-shot Kumo Relational benchmark (pure-pandas sampler)."
    )
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--context-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--max-neighbors", type=int, default=16)
    parser.add_argument("--num-hops", type=int, default=2)
    parser.add_argument("--query-batch-size", type=int, default=256)
    parser.add_argument("--num-estimators", type=int, default=1)
    parser.add_argument("--offload", type=str, default=None, choices=[None, "cpu"])
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_relational_benchmark(
        config_path=args.config,
        context_sizes_override=args.context_sizes,
        seeds_override=args.seeds,
        max_neighbors=args.max_neighbors,
        num_hops=args.num_hops,
        query_batch_size=args.query_batch_size,
        num_estimators=args.num_estimators,
        offload=args.offload,
        device=args.device,
    )
