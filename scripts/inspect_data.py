from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.schema import build_feature_schema
from src.data.preprocess import infer_binary_label_mapping, normalize_float_list, normalize_int_list
from src.data.splitter import analyze_time_columns
from src.utils.io import ensure_dir, load_config, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the TAAC2026 parquet dataset.")
    parser.add_argument("--config", action="append", required=True, help="YAML config path.")
    parser.add_argument("--output", default="data/artifacts/inspect_report.json")
    return parser.parse_args()


def length_stats(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {"count": 0, "min": 0, "max": 0, "mean": 0.0, "p95": 0.0, "null_ratio": 1.0}
    series = pd.Series(lengths)
    return {
        "count": int(series.shape[0]),
        "min": int(series.min()),
        "max": int(series.max()),
        "mean": float(series.mean()),
        "p95": float(series.quantile(0.95)),
        "null_ratio": float((series == 0).mean()),
    }


def infer_list_group(field_type: pa.DataType) -> str:
    if pa.types.is_list(field_type) or pa.types.is_large_list(field_type):
        value_type = field_type.value_type
        if pa.types.is_integer(value_type):
            return "list_int"
        if pa.types.is_floating(value_type):
            return "list_float"
    return "other"


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    raw_path = config["paths"]["raw_data_path"]

    table = pq.read_table(raw_path)
    df = table.to_pandas()
    schema = build_feature_schema(table.schema, config)

    label_col = config["data"]["label_col"]
    label_distribution = (
        pd.Series(df[label_col]).value_counts(dropna=False).sort_index().to_dict()
        if label_col in df.columns
        else {}
    )
    label_mapping = None
    label_mapping_error = None
    if label_col in df.columns:
        try:
            label_mapping = infer_binary_label_mapping(df[label_col].tolist())
        except ValueError as exc:
            label_mapping_error = str(exc)

    list_feature_stats: dict[str, Any] = {}
    for field in table.schema:
        group = infer_list_group(field.type)
        if group == "list_int":
            lengths = [len(normalize_int_list(value)) for value in df[field.name].tolist()]
            list_feature_stats[field.name] = {"kind": "list_int", **length_stats(lengths)}
        elif group == "list_float":
            lengths = [len(normalize_float_list(value)) for value in df[field.name].tolist()]
            list_feature_stats[field.name] = {"kind": "list_float", **length_stats(lengths)}

    report = {
        "num_rows": int(table.num_rows),
        "num_columns": len(table.schema),
        "schema": schema.to_dict(),
        "label_distribution": {str(key): int(value) for key, value in label_distribution.items()},
        "label_mapping": {str(key): value for key, value in (label_mapping or {}).items()},
        "label_mapping_error": label_mapping_error,
        "time_analysis": analyze_time_columns(df, config),
        "list_feature_stats": list_feature_stats,
    }

    save_json(report, args.output)

    print(json.dumps(
        {
            "num_rows": report["num_rows"],
            "num_columns": report["num_columns"],
            "label_distribution": report["label_distribution"],
            "label_mapping": report["label_mapping"],
            "label_mapping_error": report["label_mapping_error"],
            "time_analysis": report["time_analysis"],
            "artifact_path": str(Path(args.output).resolve()),
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
