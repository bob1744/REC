from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import normalize_float_list, normalize_int_list
from src.data.schema import build_feature_schema
from src.utils.io import ensure_dir, load_config, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and save feature schema artifacts.")
    parser.add_argument("--config", action="append", required=True)
    return parser.parse_args()


def summarize_lengths(lengths: list[int]) -> dict:
    series = pd.Series(lengths) if lengths else pd.Series([0])
    return {
        "min": int(series.min()),
        "max": int(series.max()),
        "mean": float(series.mean()),
        "p95": float(series.quantile(0.95)),
        "null_ratio": float((series == 0).mean()),
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    artifact_dir = ensure_dir(config["paths"]["artifact_dir"])

    table = pq.read_table(config["paths"]["raw_data_path"])
    df = table.to_pandas()
    schema = build_feature_schema(table.schema, config)
    schema.save(artifact_dir / "feature_schema.json")

    preprocess_stats = {
        "scalar_feature_names": [column.name for column in schema.by_group("id") + schema.by_group("user_scalar") + schema.by_group("item_scalar") + schema.by_group("generic_scalar")],
        "list_feature_names": [column.name for column in schema.by_group("user_list") + schema.by_group("item_list") + schema.by_group("generic_list") + schema.by_group("domain_seq")],
        "dense_feature_names": [column.name for column in schema.by_group("user_dense")],
        "list_length_summary": {},
        "dense_length_summary": {},
    }

    for column in schema.by_group("user_list") + schema.by_group("item_list") + schema.by_group("generic_list") + schema.by_group("domain_seq"):
        preprocess_stats["list_length_summary"][column.name] = summarize_lengths(
            [len(normalize_int_list(value)) for value in df[column.name].tolist()]
        )

    for column in schema.by_group("user_dense"):
        preprocess_stats["dense_length_summary"][column.name] = summarize_lengths(
            [len(normalize_float_list(value)) for value in df[column.name].tolist()]
        )

    save_json(preprocess_stats, artifact_dir / "preprocess_stats.json")
    print(f"Saved feature schema to {(artifact_dir / 'feature_schema.json').resolve()}")
    print(f"Saved preprocess stats to {(artifact_dir / 'preprocess_stats.json').resolve()}")


if __name__ == "__main__":
    main()
