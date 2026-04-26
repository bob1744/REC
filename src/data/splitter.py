from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import ensure_dir

from .schema import FeatureSchema
from .streaming import collect_columns_to_numpy


def analyze_time_columns(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    label_time_col = config["data"]["label_time_col"]
    timestamp_col = config["data"]["timestamp_col"]

    analysis: dict[str, Any] = {
        "label_time_col": label_time_col,
        "timestamp_col": timestamp_col,
        "label_time": {},
        "timestamp": {},
    }

    for col_name, target_key in ((label_time_col, "label_time"), (timestamp_col, "timestamp")):
        if col_name in df.columns:
            series = pd.to_numeric(df[col_name], errors="coerce")
            analysis[target_key] = {
                "exists": True,
                "non_null_ratio": float(series.notna().mean()),
                "min": _safe_number(series.min()),
                "max": _safe_number(series.max()),
                "nunique": int(series.nunique(dropna=True)),
            }
        else:
            analysis[target_key] = {"exists": False, "non_null_ratio": 0.0}

    if label_time_col in df.columns and timestamp_col in df.columns:
        label_series = pd.to_numeric(df[label_time_col], errors="coerce")
        ts_series = pd.to_numeric(df[timestamp_col], errors="coerce")
        mask = label_series.notna() & ts_series.notna()
        if mask.any():
            diff = label_series[mask] - ts_series[mask]
            analysis["pairwise"] = {
                "both_non_null_ratio": float(mask.mean()),
                "label_ge_timestamp_ratio": float((diff >= 0).mean()),
                "mean_diff": float(diff.mean()),
                "median_diff": float(diff.median()),
            }
        else:
            analysis["pairwise"] = {
                "both_non_null_ratio": 0.0,
                "label_ge_timestamp_ratio": 0.0,
            }
    else:
        analysis["pairwise"] = {"both_non_null_ratio": 0.0, "label_ge_timestamp_ratio": 0.0}

    return analysis


def choose_time_column(df: pd.DataFrame, config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    analysis = analyze_time_columns(df, config)
    label_time_col = config["data"]["label_time_col"]
    timestamp_col = config["data"]["timestamp_col"]

    label_score = analysis["label_time"].get("non_null_ratio", 0.0)
    if analysis["pairwise"].get("both_non_null_ratio", 0.0) > 0:
        label_score += 0.1 * analysis["pairwise"].get("label_ge_timestamp_ratio", 0.0)

    timestamp_score = analysis["timestamp"].get("non_null_ratio", 0.0)

    if label_time_col in df.columns and label_score >= timestamp_score and label_score > 0:
        return label_time_col, analysis
    if timestamp_col in df.columns:
        return timestamp_col, analysis
    raise ValueError("Neither label_time nor timestamp is available for time-aware split.")


def time_split(
    df: pd.DataFrame,
    schema: FeatureSchema,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    valid_ratio = float(config["data"]["valid_ratio"])
    time_col, analysis = choose_time_column(df, config)

    candidate_series = pd.to_numeric(df[time_col], errors="coerce")
    fallback_cols = [col for col in schema.time_cols if col in df.columns and col != time_col]

    resolved = candidate_series.copy()
    fallback_used = 0
    for fallback in fallback_cols:
        fallback_series = pd.to_numeric(df[fallback], errors="coerce")
        missing_mask = resolved.isna() & fallback_series.notna()
        fallback_used += int(missing_mask.sum())
        resolved.loc[missing_mask] = fallback_series.loc[missing_mask]

    if resolved.isna().any():
        floor_value = resolved.dropna().min()
        floor_value = 0 if pd.isna(floor_value) else float(floor_value) - 1
        resolved = resolved.fillna(floor_value)

    ordered = df.copy()
    ordered["_resolved_time"] = resolved
    ordered["_original_index"] = range(len(ordered))
    ordered = ordered.sort_values(["_resolved_time", "_original_index"]).reset_index(drop=True)

    valid_size = max(1, int(len(ordered) * valid_ratio))
    if len(ordered) - valid_size < 1:
        valid_size = max(1, len(ordered) - 1)

    train_df = ordered.iloc[:-valid_size].drop(columns=["_original_index"]).reset_index(drop=True)
    valid_df = ordered.iloc[-valid_size:].drop(columns=["_original_index"]).reset_index(drop=True)

    
    split_meta = {
        "selected_time_col": time_col,
        "fallback_fill_count": fallback_used,
        "train_rows": int(len(train_df)),
        "valid_rows": int(len(valid_df)),
        "train_time_min": _safe_number(train_df["_resolved_time"].min()),
        "train_time_max": _safe_number(train_df["_resolved_time"].max()),
        "valid_time_min": _safe_number(valid_df["_resolved_time"].min()),
        "valid_time_max": _safe_number(valid_df["_resolved_time"].max()),
        "time_analysis": analysis,
    }
    return train_df, valid_df, split_meta


def build_split_manifest(
    path: str | Path,
    schema: FeatureSchema,
    config: dict[str, Any],
    artifact_dir: str | Path,
) -> dict[str, Any]:
    time_cols = [column for column in schema.time_cols if column]
    if not time_cols:
        raise ValueError("No time columns configured for split manifest building.")

    batch_rows = int(config["data"].get("scan_batch_rows", 50_000))
    time_arrays = collect_columns_to_numpy(path=path, columns=time_cols, batch_rows=batch_rows)
    time_df = pd.DataFrame(time_arrays)

    valid_ratio = float(config["data"]["valid_ratio"])
    time_col, analysis = choose_time_column(time_df, config)
    candidate_series = pd.to_numeric(time_df[time_col], errors="coerce")
    fallback_cols = [column for column in schema.time_cols if column in time_df.columns and column != time_col]

    resolved = candidate_series.copy()
    fallback_used = 0
    for fallback in fallback_cols:
        fallback_series = pd.to_numeric(time_df[fallback], errors="coerce")
        missing_mask = resolved.isna() & fallback_series.notna()
        fallback_used += int(missing_mask.sum())
        resolved.loc[missing_mask] = fallback_series.loc[missing_mask]

    if resolved.isna().any():
        floor_value = resolved.dropna().min()
        floor_value = 0 if pd.isna(floor_value) else float(floor_value) - 1
        resolved = resolved.fillna(floor_value)

    total_rows = len(resolved)
    valid_size = max(1, int(total_rows * valid_ratio))
    if total_rows - valid_size < 1:
        valid_size = max(1, total_rows - 1)

    original_indices = np.arange(total_rows, dtype=np.int64)
    order = np.lexsort((original_indices, resolved.to_numpy()))
    valid_raw_indices = order[-valid_size:]

    artifact_dir = ensure_dir(artifact_dir)
    stage_by_row = np.zeros(total_rows, dtype=np.uint8)
    stage_by_row[valid_raw_indices] = 1
    stage_by_row_path = artifact_dir / "split_stage_by_row.npy"
    np.save(stage_by_row_path, stage_by_row)

    resolved_np = resolved.to_numpy()
    train_mask = stage_by_row == 0
    valid_mask = stage_by_row == 1
    manifest = {
        "version": 1,
        "selected_time_col": time_col,
        "fallback_fill_count": fallback_used,
        "train_rows": int(train_mask.sum()),
        "valid_rows": int(valid_mask.sum()),
        "num_rows": int(total_rows),
        "train_time_min": _safe_number(resolved_np[train_mask].min()) if train_mask.any() else None,
        "train_time_max": _safe_number(resolved_np[train_mask].max()) if train_mask.any() else None,
        "valid_time_min": _safe_number(resolved_np[valid_mask].min()) if valid_mask.any() else None,
        "valid_time_max": _safe_number(resolved_np[valid_mask].max()) if valid_mask.any() else None,
        "time_analysis": analysis,
        "stage_by_row_path": str(stage_by_row_path.resolve()),
        "stage_codes": {"train": 0, "valid": 1},
    }
    return manifest


def _safe_number(value: Any) -> int | float | None:
    if pd.isna(value):
        return None
    if float(value).is_integer():
        return int(value)
    return float(value)
