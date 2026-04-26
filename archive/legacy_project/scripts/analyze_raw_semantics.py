from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess import infer_binary_label_mapping
from src.data.schema import FeatureSchema, build_feature_schema
from src.utils.io import ensure_dir, load_config, save_json


DEFAULT_STATS_OUTPUT = "data/artifacts/raw_semantic_stats.json"
DEFAULT_REPORT_OUTPUT = "outputs/reports/raw_feature_semantics.md"
MIN_VALUE_SUPPORT = 10
TOP_K = 5
UNIX_TIME_MIN = 1_000_000_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze raw TAAC2026 demo columns and infer evidence-backed semantics."
    )
    parser.add_argument("--config", action="append", required=True, help="YAML config path.")
    parser.add_argument("--stats-output", default=DEFAULT_STATS_OUTPUT)
    parser.add_argument("--report-output", default=DEFAULT_REPORT_OUTPUT)
    return parser.parse_args()


def is_list_type(field_type: pa.DataType) -> bool:
    return pa.types.is_list(field_type) or pa.types.is_large_list(field_type)


def is_float_list_type(field_type: pa.DataType) -> bool:
    return is_list_type(field_type) and pa.types.is_floating(field_type.value_type)


def is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def compact_value(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return round(float(value), 6)
    if isinstance(value, tuple):
        return [compact_value(item) for item in value]
    return str(value)


def quantile(values: list[float | int], p: float) -> float | int | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return compact_number(ordered[low])
    return compact_number(ordered[low] * (high - pos) + ordered[high] * (pos - low))


def compact_number(value: float | int | None) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if float(value).is_integer():
        return int(value)
    return round(float(value), 6)


def pct(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value * 100:.1f}%"


def fmt_num(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        if math.isnan(value):
            return "NA"
        if abs(value) >= 100:
            return f"{value:.1f}"
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def top_values(values: list[Any], k: int = TOP_K) -> list[dict[str, Any]]:
    if not values:
        return []
    total = len(values)
    return [
        {"value": compact_value(value), "count": int(count), "rate": round(count / total, 6)}
        for value, count in Counter(values).most_common(k)
    ]


def numeric_summary(values: list[int | float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": compact_number(min(values)),
        "p01": quantile(values, 0.01),
        "p50": quantile(values, 0.50),
        "p99": quantile(values, 0.99),
        "max": compact_number(max(values)),
        "mean": compact_number(sum(values) / len(values)),
    }


def length_summary(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
            "unique_count": 0,
        }
    return {
        "count": len(lengths),
        "min": min(lengths),
        "p50": quantile(lengths, 0.50),
        "p90": quantile(lengths, 0.90),
        "p95": quantile(lengths, 0.95),
        "p99": quantile(lengths, 0.99),
        "max": max(lengths),
        "mean": compact_number(sum(lengths) / len(lengths)),
        "unique_count": len(set(lengths)),
    }


def missing_label_association(values: list[Any], labels: list[int]) -> dict[str, Any] | None:
    missing_mask = [is_missing(value) for value in values]
    missing_count = sum(missing_mask)
    present_count = len(values) - missing_count
    if missing_count == 0 or present_count == 0:
        return None
    missing_rate = sum(label for label, missing in zip(labels, missing_mask) if missing) / missing_count
    present_rate = sum(label for label, missing in zip(labels, missing_mask) if not missing) / present_count
    return {
        "missing_count": missing_count,
        "present_count": present_count,
        "positive_rate_if_missing": round(missing_rate, 6),
        "positive_rate_if_present": round(present_rate, 6),
        "diff_missing_minus_present": round(missing_rate - present_rate, 6),
    }


def scalar_label_association(values: list[Any], labels: list[int]) -> dict[str, Any] | None:
    present = [value for value in values if not is_missing(value)]
    unique_count = len(set(present))
    if unique_count < 2 or unique_count > 500:
        return None

    base_rate = sum(labels) / len(labels)
    buckets: dict[Any, list[int]] = defaultdict(lambda: [0, 0])
    for value, label in zip(values, labels):
        if is_missing(value):
            continue
        buckets[value][0] += label
        buckets[value][1] += 1

    best: tuple[float, Any, int, float, float] | None = None
    for value, (positive, count) in buckets.items():
        if count < MIN_VALUE_SUPPORT:
            continue
        rate = positive / count
        lift = rate - base_rate
        candidate = (abs(lift), value, count, rate, lift)
        if best is None or candidate > best:
            best = candidate

    if best is None:
        return None
    _, value, count, rate, lift = best
    return {
        "base_positive_rate": round(base_rate, 6),
        "best_value": compact_value(value),
        "best_value_count": count,
        "best_value_positive_rate": round(rate, 6),
        "best_value_lift": round(lift, 6),
        "support_note": f"Only values with count >= {MIN_VALUE_SUPPORT} are considered.",
    }


def list_length_label_association(lengths: list[int | None], labels: list[int]) -> dict[str, Any] | None:
    positive = [length or 0 for length, label in zip(lengths, labels) if label == 1]
    negative = [length or 0 for length, label in zip(lengths, labels) if label == 0]
    if not positive or not negative:
        return None
    positive_mean = sum(positive) / len(positive)
    negative_mean = sum(negative) / len(negative)
    return {
        "positive_mean_length": compact_number(positive_mean),
        "negative_mean_length": compact_number(negative_mean),
        "diff_positive_minus_negative": compact_number(positive_mean - negative_mean),
    }


def monotonic_rates(lists: list[list[Any] | None]) -> dict[str, Any]:
    checked = 0
    nondecreasing = 0
    nonincreasing = 0
    strict_increasing = 0
    strict_decreasing = 0
    for values in lists:
        if values is None or len(values) < 2:
            continue
        checked += 1
        if all(values[i] <= values[i + 1] for i in range(len(values) - 1)):
            nondecreasing += 1
        if all(values[i] >= values[i + 1] for i in range(len(values) - 1)):
            nonincreasing += 1
        if all(values[i] < values[i + 1] for i in range(len(values) - 1)):
            strict_increasing += 1
        if all(values[i] > values[i + 1] for i in range(len(values) - 1)):
            strict_decreasing += 1

    if checked == 0:
        return {
            "checked_rows": 0,
            "nondecreasing_rate": None,
            "nonincreasing_rate": None,
            "strict_increasing_rate": None,
            "strict_decreasing_rate": None,
        }
    return {
        "checked_rows": checked,
        "nondecreasing_rate": round(nondecreasing / checked, 6),
        "nonincreasing_rate": round(nonincreasing / checked, 6),
        "strict_increasing_rate": round(strict_increasing / checked, 6),
        "strict_decreasing_rate": round(strict_decreasing / checked, 6),
    }


def time_like_stats(
    lists: list[list[Any] | None],
    timestamps: list[int],
    label_times: list[int],
) -> dict[str, Any] | None:
    total = 0
    unix_like = 0
    future_vs_timestamp = 0
    future_vs_label_time = 0
    closest_delta: list[int] = []

    for row_idx, values in enumerate(lists):
        if not values:
            continue
        timestamp = timestamps[row_idx]
        label_time = label_times[row_idx]
        for value in values:
            if not isinstance(value, int):
                continue
            total += 1
            if value >= UNIX_TIME_MIN:
                unix_like += 1
                if value > timestamp:
                    future_vs_timestamp += 1
                if value > label_time:
                    future_vs_label_time += 1
                closest_delta.append(min(abs(value - timestamp), abs(value - label_time)))

    if total == 0 or unix_like == 0:
        return None
    return {
        "total_integer_values": total,
        "unix_like_count": unix_like,
        "unix_like_rate": round(unix_like / total, 6),
        "future_vs_timestamp_count": future_vs_timestamp,
        "future_vs_label_time_count": future_vs_label_time,
        "median_abs_delta_to_sample_time": quantile(closest_delta, 0.50),
        "p95_abs_delta_to_sample_time": quantile(closest_delta, 0.95),
    }


def compute_scalar_stats(
    name: str,
    dtype: str,
    values: list[Any],
    labels: list[int],
    row_count: int,
) -> dict[str, Any]:
    present = [value for value in values if not is_missing(value)]
    numeric_values = [value for value in present if isinstance(value, (int, float)) and not isinstance(value, bool)]
    stats: dict[str, Any] = {
        "name": name,
        "dtype": dtype,
        "kind": "scalar",
        "missing_count": row_count - len(present),
        "missing_rate": round((row_count - len(present)) / row_count, 6),
        "unique_count": len(set(present)),
        "top_values": top_values(present),
        "missing_label_association": missing_label_association(values, labels),
        "scalar_label_association": scalar_label_association(values, labels),
    }
    if len(numeric_values) == len(present) and numeric_values:
        stats["numeric_summary"] = numeric_summary(numeric_values)
        stats["zero_count"] = sum(1 for value in numeric_values if value == 0)
        stats["negative_count"] = sum(1 for value in numeric_values if value < 0)
    return stats


def compute_list_stats(
    name: str,
    dtype: str,
    values: list[list[Any] | None],
    labels: list[int],
    row_count: int,
    timestamps: list[int],
    label_times: list[int],
    target_items: list[int],
    is_float_list: bool,
) -> dict[str, Any]:
    lengths = [None if value is None else len(value) for value in values]
    present_lengths = [length for length in lengths if length is not None]
    flattened: list[Any] = []
    for value in values:
        if value:
            flattened.extend(value)

    numeric_values = [
        value
        for value in flattened
        if isinstance(value, (int, float)) and not isinstance(value, bool) and not is_missing(value)
    ]
    stats: dict[str, Any] = {
        "name": name,
        "dtype": dtype,
        "kind": "list_float" if is_float_list else "list_int",
        "missing_count": sum(length is None for length in lengths),
        "missing_rate": round(sum(length is None for length in lengths) / row_count, 6),
        "empty_count": sum(length == 0 for length in present_lengths),
        "length_summary": length_summary(present_lengths),
        "element_count": len(flattened),
        "element_unique_count": len(set(flattened)) if flattened else 0,
        "length_label_association": list_length_label_association(lengths, labels),
        "monotonic_rates": monotonic_rates(values),
        "time_like_stats": time_like_stats(values, timestamps, label_times),
    }
    if numeric_values:
        stats["element_numeric_summary"] = numeric_summary(numeric_values)
        stats["zero_count"] = sum(1 for value in numeric_values if value == 0)
        stats["negative_count"] = sum(1 for value in numeric_values if value < 0)
    if not is_float_list:
        stats["top_values"] = top_values(flattened)
        rows_with_list = 0
        rows_with_target = 0
        for item_id, value in zip(target_items, values):
            if not value:
                continue
            rows_with_list += 1
            if item_id in set(value):
                rows_with_target += 1
        stats["target_item_in_row_rate"] = (
            round(rows_with_target / rows_with_list, 6) if rows_with_list else None
        )
        stats["target_item_in_row_count"] = rows_with_target
    return stats


def parse_trailing_number(name: str) -> int | None:
    suffix = name.rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdigit() else None


def parse_domain_column(name: str) -> tuple[str, int] | None:
    match = re.match(r"domain_([a-z])_seq_(\d+)$", name)
    if not match:
        return None
    return match.group(1), int(match.group(2))


def summarize_domain_alignment(
    columns: list[str],
    column_values: dict[str, list[Any]],
    column_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    domains: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for column in columns:
        parsed = parse_domain_column(column)
        if parsed is None:
            continue
        domain, suffix = parsed
        domains[domain].append((suffix, column))

    result: dict[str, Any] = {}
    for domain, pairs in sorted(domains.items()):
        pairs = sorted(pairs)
        names = [column for _, column in pairs]
        row_count = len(column_values[names[0]]) if names else 0
        length_by_column = {
            column: [None if value is None else len(value) for value in column_values[column]]
            for column in names
        }

        all_nonnull_rows = 0
        same_length_rows = 0
        shared_missing_rows = 0
        first_lengths: list[int] = []
        for row_idx in range(row_count):
            row_lengths = [length_by_column[column][row_idx] for column in names]
            missing_flags = [length is None for length in row_lengths]
            if all(missing_flags) or not any(missing_flags):
                shared_missing_rows += 1
            if all(length is not None for length in row_lengths):
                all_nonnull_rows += 1
                if len(set(row_lengths)) == 1:
                    same_length_rows += 1
                first_lengths.append(row_lengths[0])

        length_signatures: dict[tuple[int | None, ...], list[str]] = defaultdict(list)
        for column in names:
            length_signatures[tuple(length_by_column[column])].append(column)

        time_candidates = [
            column
            for column in names
            if is_domain_time_candidate(column_stats[column])
        ]
        result[domain] = {
            "columns": names,
            "suffixes": [suffix for suffix, _ in pairs],
            "column_count": len(names),
            "shared_missing_rate": round(shared_missing_rows / row_count, 6) if row_count else None,
            "same_length_rate_when_present": (
                round(same_length_rows / all_nonnull_rows, 6) if all_nonnull_rows else None
            ),
            "length_summary": length_summary(first_lengths),
            "length_signature_groups": list(length_signatures.values()),
            "time_candidates": time_candidates,
        }
    return result


def is_domain_time_candidate(stats: dict[str, Any]) -> bool:
    time_stats = stats.get("time_like_stats") or {}
    monotonic = stats.get("monotonic_rates") or {}
    return (
        time_stats.get("unix_like_rate", 0) >= 0.95
        and time_stats.get("future_vs_timestamp_count", 1) == 0
        and time_stats.get("future_vs_label_time_count", 1) == 0
        and monotonic.get("nonincreasing_rate") == 1.0
    )


def summarize_paired_features(
    column_values: dict[str, list[Any]],
    schema: FeatureSchema,
    column_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    int_columns = {
        parse_trailing_number(column.name): column.name
        for column in schema.columns
        if column.name.startswith("user_int_feats_")
    }
    dense_columns = {
        parse_trailing_number(column.name): column.name
        for column in schema.columns
        if column.name.startswith("user_dense_feats_")
    }
    result: dict[str, Any] = {}
    for feature_id in sorted(set(int_columns) & set(dense_columns)):
        int_col = int_columns[feature_id]
        dense_col = dense_columns[feature_id]
        int_values = column_values[int_col]
        dense_values = column_values[dense_col]
        compared = 0
        equal_lengths = 0
        shared_missing = 0
        for int_value, dense_value in zip(int_values, dense_values):
            int_missing = int_value is None
            dense_missing = dense_value is None
            if int_missing == dense_missing:
                shared_missing += 1
            if int_missing or dense_missing:
                continue
            compared += 1
            if len(int_value) == len(dense_value):
                equal_lengths += 1
        dense_summary = column_stats[dense_col].get("element_numeric_summary", {})
        result[str(feature_id)] = {
            "int_col": int_col,
            "dense_col": dense_col,
            "compared_rows": compared,
            "length_equal_rate": round(equal_lengths / compared, 6) if compared else None,
            "shared_missing_rate": round(shared_missing / len(int_values), 6) if int_values else None,
            "int_length_summary": column_stats[int_col].get("length_summary"),
            "dense_length_summary": column_stats[dense_col].get("length_summary"),
            "dense_value_summary": dense_summary,
        }
    return result


def summarize_item_static_features(
    item_ids: list[int],
    column_values: dict[str, list[Any]],
    schema: FeatureSchema,
) -> dict[str, Any]:
    item_feature_names = [
        column.name
        for column in schema.columns
        if column.group in {"item_scalar", "item_list"}
    ]
    result: dict[str, Any] = {}
    for column in item_feature_names:
        by_item: dict[int, list[Any]] = defaultdict(list)
        for item_id, value in zip(item_ids, column_values[column]):
            by_item[item_id].append(tuple(value) if isinstance(value, list) else value)
        repeated = {item_id: values for item_id, values in by_item.items() if len(values) > 1}
        constant = sum(1 for values in repeated.values() if len(set(values)) == 1)
        examples = [
            {"item_id": int(item_id), "values": [compact_value(value) for value in values[:3]]}
            for item_id, values in repeated.items()
            if len(set(values)) > 1
        ][:3]
        result[column] = {
            "repeated_item_count": len(repeated),
            "constant_repeated_item_count": constant,
            "const_rate_on_repeated_items": round(constant / len(repeated), 6) if repeated else None,
            "nonconstant_examples": examples,
        }
    return result


def summarize_missing_patterns(
    column_values: dict[str, list[Any]],
    columns: list[str],
    labels: list[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    row_count = len(labels)
    for column in columns:
        values = column_values[column]
        missing_count = sum(is_missing(value) for value in values)
        if missing_count == 0:
            continue
        association = missing_label_association(values, labels)
        rows.append(
            {
                "column": column,
                "missing_count": missing_count,
                "missing_rate": round(missing_count / row_count, 6),
                "missing_label_association": association,
            }
        )
    rows.sort(key=lambda row: (row["missing_rate"], row["column"]), reverse=True)
    return rows


def infer_semantics(
    column_name: str,
    schema_column_by_name: dict[str, Any],
    column_stats: dict[str, dict[str, Any]],
    domain_alignment: dict[str, Any],
    paired_features: dict[str, Any],
    item_static: dict[str, Any],
) -> tuple[str, str, list[str]]:
    stats = column_stats[column_name]
    schema_column = schema_column_by_name[column_name]
    evidence: list[str] = []

    if column_name == "user_id":
        evidence.append(f"demo 中 unique={stats['unique_count']}，每行一个用户")
        return "样本用户 ID；当前 demo 几乎不能验证用户复访规律", "high", evidence
    if column_name == "item_id":
        evidence.append(f"unique={stats['unique_count']}，存在重复 item 可验证静态属性")
        return "目标/候选 item ID", "high", evidence
    if column_name == "label_type":
        evidence.append("二分类交互类型；现有训练逻辑映射为 {1:0, 2:1}")
        evidence.append("当前业务解释为 1=点击、2=购买/转化")
        return "交互类型标签；1=点击，2=购买/转化，训练中 label_type=2 为正类", "high", evidence
    if column_name == "label_time":
        evidence.append("与 timestamp 的差值全部为正，符合曝光后发生点击/购买的顺序")
        return "点击/购买交互发生时间", "high", evidence
    if column_name == "timestamp":
        evidence.append("总是早于 label_time，符合曝光先于后续交互")
        return "样本曝光时间", "high", evidence

    paired_feature_id = None
    for feature_id, payload in paired_features.items():
        if payload["int_col"] == column_name or payload["dense_col"] == column_name:
            paired_feature_id = feature_id
            evidence.append(
                f"与同编号列逐行长度一致率={pct(payload['length_equal_rate'])}"
            )
            break

    if column_name.startswith("user_dense_feats_"):
        length = stats.get("length_summary", {})
        value_summary = stats.get("element_numeric_summary", {})
        fixed_length = length.get("unique_count") == 1
        centered = (
            value_summary.get("min") is not None
            and value_summary.get("max") is not None
            and value_summary.get("min") < 0
            and value_summary.get("max") > 0
            and abs(float(value_summary.get("mean", 0))) < 0.02
        )
        if column_name in {"user_dense_feats_61", "user_dense_feats_87"} and fixed_length and centered:
            evidence.append(
                f"固定维度={length.get('p50')}，取值近似中心化，min/max={value_summary.get('min')}/{value_summary.get('max')}"
            )
            return "预训练 dense embedding / 用户画像向量", "high", evidence
        if paired_feature_id is not None:
            if column_name in {"user_dense_feats_89", "user_dense_feats_90", "user_dense_feats_91"}:
                evidence.append("固定长度 10，取值中心化，更像逐位画像向量而不是非负权重")
                return "固定 10 位用户画像 dense side vector，与同编号 token 对齐", "high", evidence
            if value_summary.get("min") is not None and value_summary.get("min") >= 0:
                evidence.append("取值为非负大数，不像中心化 embedding")
            return "与同编号 user_int 列对齐的 side 数值/权重列表", "high", evidence
        return "匿名 dense/list<float> 特征；需要结合配对关系再定语义", "medium", evidence

    if column_name.startswith("user_int_feats_"):
        if paired_feature_id is not None:
            length = stats.get("length_summary", {})
            evidence.append(f"列表长度 p50/p95/max={length.get('p50')}/{length.get('p95')}/{length.get('max')}")
            if column_name in {"user_int_feats_89", "user_int_feats_90", "user_int_feats_91"}:
                return "固定 10 位用户画像/分桶 token，与 dense 侧信息逐位对齐", "high", evidence
            return "用户多值 ID 列，与 dense side feature 逐位对齐", "high", evidence
        if stats["kind"].startswith("list"):
            length = stats.get("length_summary", {})
            evidence.append(f"多值列表，长度 p50/p95/max={length.get('p50')}/{length.get('p95')}/{length.get('max')}")
            return "用户多值稀疏属性/历史集合", "medium", evidence
        return infer_scalar_semantics(stats, "用户")

    if column_name.startswith("item_int_feats_"):
        static = item_static.get(column_name, {})
        if static.get("const_rate_on_repeated_items") == 1.0:
            evidence.append("重复 item_id 下该列完全不变")
        if stats["kind"].startswith("list"):
            length = stats.get("length_summary", {})
            evidence.append(f"item 多值列表，长度 p50/p95/max={length.get('p50')}/{length.get('p95')}/{length.get('max')}")
            return "候选 item 静态多值属性列表", "high", evidence
        semantic, confidence, scalar_evidence = infer_scalar_semantics(stats, "候选 item 静态")
        evidence.extend(scalar_evidence)
        return semantic, "high" if static.get("const_rate_on_repeated_items") == 1.0 else confidence, evidence

    parsed_domain = parse_domain_column(column_name)
    if parsed_domain is not None:
        domain, _ = parsed_domain
        alignment = domain_alignment.get(domain, {})
        if column_name in alignment.get("time_candidates", []):
            time_stats = stats.get("time_like_stats", {})
            evidence.append("Unix-like 值，序列内非递增率 100%，且没有晚于样本时间")
            evidence.append(
                f"距样本时间中位差={time_stats.get('median_abs_delta_to_sample_time')} 秒"
            )
            return f"domain {domain.upper()} 历史事件时间戳（倒序）", "high", evidence
        evidence.append(
            f"domain {domain.upper()} 内逐行等长率={pct(alignment.get('same_length_rate_when_present'))}"
        )
        unique_count = stats.get("element_unique_count", 0)
        value_summary = stats.get("element_numeric_summary", {})
        if unique_count <= 5:
            return f"domain {domain.upper()} 事件级低基数状态/标记", "medium", evidence
        if unique_count <= 30:
            return f"domain {domain.upper()} 事件级 action/type/bucket", "medium", evidence
        if value_summary.get("max") is not None and value_summary.get("max") >= 1_000_000:
            return f"domain {domain.upper()} 事件级高基数对象/属性 ID", "medium", evidence
        if unique_count <= 1000:
            return f"domain {domain.upper()} 事件级类别/统计桶", "medium", evidence
        return f"domain {domain.upper()} 事件级高基数稀疏特征", "medium", evidence

    return f"匿名 {schema_column.group} 特征", "low", evidence


def infer_scalar_semantics(stats: dict[str, Any], owner: str) -> tuple[str, str, list[str]]:
    evidence: list[str] = []
    unique_count = stats.get("unique_count", 0)
    missing_rate = stats.get("missing_rate", 0)
    numeric = stats.get("numeric_summary", {})
    evidence.append(f"unique={unique_count}，缺失率={pct(missing_rate)}")
    if numeric:
        evidence.append(f"范围={numeric.get('min')}..{numeric.get('max')}")
    if unique_count <= 2:
        return f"{owner} binary/flag 特征", "medium", evidence
    if unique_count <= 10:
        return f"{owner}低基数 ordinal/bucket 特征", "medium", evidence
    if unique_count <= 100:
        return f"{owner}类别/分桶特征", "medium", evidence
    return f"{owner}高基数类别 ID 特征", "medium", evidence


def attach_semantics(
    schema: FeatureSchema,
    column_stats: dict[str, dict[str, Any]],
    domain_alignment: dict[str, Any],
    paired_features: dict[str, Any],
    item_static: dict[str, Any],
) -> None:
    by_name = {column.name: column for column in schema.columns}
    for column in schema.columns:
        semantic, confidence, evidence = infer_semantics(
            column.name,
            by_name,
            column_stats,
            domain_alignment,
            paired_features,
            item_static,
        )
        column_stats[column.name]["semantic_inference"] = semantic
        column_stats[column.name]["semantic_confidence"] = confidence
        column_stats[column.name]["semantic_evidence"] = evidence


def build_stats(config: dict[str, Any]) -> dict[str, Any]:
    raw_path = config["paths"]["raw_data_path"]
    table = pq.read_table(raw_path)
    schema = build_feature_schema(table.schema, config)
    row_count = table.num_rows
    column_values = {column: table[column].to_pylist() for column in table.column_names}

    label_col = config["data"]["label_col"]
    label_values = column_values[label_col]
    label_mapping = infer_binary_label_mapping(label_values)
    labels = [label_mapping[int(value)] for value in label_values]
    label_distribution = Counter(label_values)
    timestamps = [int(value) for value in column_values[config["data"]["timestamp_col"]]]
    label_times = [int(value) for value in column_values[config["data"]["label_time_col"]]]
    target_items = [int(value) for value in column_values["item_id"]]

    column_stats: dict[str, dict[str, Any]] = {}
    for field in table.schema:
        values = column_values[field.name]
        if is_list_type(field.type):
            column_stats[field.name] = compute_list_stats(
                name=field.name,
                dtype=str(field.type),
                values=values,
                labels=labels,
                row_count=row_count,
                timestamps=timestamps,
                label_times=label_times,
                target_items=target_items,
                is_float_list=is_float_list_type(field.type),
            )
        else:
            column_stats[field.name] = compute_scalar_stats(
                name=field.name,
                dtype=str(field.type),
                values=values,
                labels=labels,
                row_count=row_count,
            )

    domain_columns = [column.name for column in schema.by_group("domain_seq")]
    domain_alignment = summarize_domain_alignment(domain_columns, column_values, column_stats)
    paired_features = summarize_paired_features(column_values, schema, column_stats)
    item_static = summarize_item_static_features(target_items, column_values, schema)
    attach_semantics(schema, column_stats, domain_alignment, paired_features, item_static)

    time_delta = [label_time - timestamp for label_time, timestamp in zip(label_times, timestamps)]
    groups = Counter(column.group for column in schema.columns)
    missing_patterns = summarize_missing_patterns(column_values, table.column_names, labels)
    stats: dict[str, Any] = {
        "dataset": {
            "raw_path": str(raw_path),
            "num_rows": row_count,
            "num_columns": table.num_columns,
            "label_distribution": {str(key): int(value) for key, value in sorted(label_distribution.items())},
            "label_mapping": {str(key): int(value) for key, value in sorted(label_mapping.items())},
            "positive_rate": round(sum(labels) / len(labels), 6),
            "time_delta_label_minus_timestamp": {
                "min": min(time_delta),
                "p25": quantile(time_delta, 0.25),
                "p50": quantile(time_delta, 0.50),
                "p75": quantile(time_delta, 0.75),
                "p95": quantile(time_delta, 0.95),
                "max": max(time_delta),
                "mean": compact_number(sum(time_delta) / len(time_delta)),
                "nonpositive_count": sum(delta <= 0 for delta in time_delta),
            },
        },
        "schema_groups": dict(sorted(groups.items())),
        "columns": column_stats,
        "domain_alignment": domain_alignment,
        "paired_features": paired_features,
        "item_static_features": item_static,
        "missing_patterns": missing_patterns,
    }
    stats["validation"] = build_validation(stats)
    return stats


def build_validation(stats: dict[str, Any]) -> dict[str, Any]:
    domain_rates = {
        domain: payload["same_length_rate_when_present"]
        for domain, payload in stats["domain_alignment"].items()
    }
    item_const_rates = {
        column: payload["const_rate_on_repeated_items"]
        for column, payload in stats["item_static_features"].items()
    }
    domain_time_columns = [
        column
        for payload in stats["domain_alignment"].values()
        for column in payload["time_candidates"]
    ]
    domain_time_no_future = all(
        (stats["columns"][column].get("time_like_stats") or {}).get("future_vs_timestamp_count", 1) == 0
        and (stats["columns"][column].get("time_like_stats") or {}).get("future_vs_label_time_count", 1) == 0
        for column in domain_time_columns
    )
    return {
        "expected_rows_1000": stats["dataset"]["num_rows"] == 1000,
        "expected_columns_120": stats["dataset"]["num_columns"] == 120,
        "expected_label_distribution": stats["dataset"]["label_distribution"] == {"1": 876, "2": 124},
        "all_domain_same_length_rate_is_1": all(rate == 1.0 for rate in domain_rates.values()),
        "all_item_features_static_on_repeated_items": all(rate == 1.0 for rate in item_const_rates.values()),
        "label_time_minus_timestamp_all_positive": stats["dataset"]["time_delta_label_minus_timestamp"]["nonpositive_count"] == 0,
        "domain_time_columns_no_future_values": domain_time_no_future,
        "domain_time_columns": domain_time_columns,
    }


def render_markdown(stats: dict[str, Any], schema: FeatureSchema) -> str:
    lines: list[str] = []
    dataset = stats["dataset"]
    delta = dataset["time_delta_label_minus_timestamp"]
    lines.extend(
        [
            "# 原始数据列语义分析报告",
            "",
            "> 本报告基于当前 parquet 样本的统计证据生成。字段名已匿名化，因此“语义”是证据支持的假设，不是官方字段字典。",
            "",
            "## Dataset Snapshot",
            "",
            f"- Raw path: `{dataset['raw_path']}`",
            f"- Rows / columns: `{dataset['num_rows']}` / `{dataset['num_columns']}`",
            f"- Label distribution: `{dataset['label_distribution']}`",
            f"- Label mapping used by training: `{dataset['label_mapping']}`，正类率 `{pct(dataset['positive_rate'])}`",
            (
                "- `label_time - timestamp`: "
                f"min `{delta['min']}`, p50 `{delta['p50']}`, p95 `{delta['p95']}`, "
                f"max `{delta['max']}`, mean `{delta['mean']}`, non-positive `{delta['nonpositive_count']}`"
            ),
            "",
            "## Meta/Time",
            "",
            "| Column | Statistics | Inference | Confidence |",
            "| --- | --- | --- | --- |",
        ]
    )
    for column in ["user_id", "item_id", "label_type", "label_time", "timestamp"]:
        lines.append(render_column_row(column, stats["columns"][column]))

    lines.extend(
        [
            "",
            "结论：`timestamp` 更像曝光时间，`label_time` 更像点击/购买交互发生时间；demo 中二者差值始终为正，没有发现 `timestamp` 晚于 `label_time` 的行。",
            "",
            "## User Features",
            "",
        ]
    )
    user_columns = [
        column.name
        for column in schema.columns
        if column.group in {"user_scalar", "user_list", "user_dense"}
    ]
    lines.extend(render_group_summary(stats, user_columns))
    lines.extend(
        [
            "",
            "重点观察：",
            "- `user_dense_feats_61` 固定 256 维、`user_dense_feats_87` 固定 320 维，取值中心化，最像预训练 embedding / 用户画像向量。",
            "- `user_int_feats_62~66` 与 `user_dense_feats_62~66` 逐行等长，像 ID list + side 数值特征，而不是普通 dense embedding。",
            "- `user_int_feats_89~91` 与 `user_dense_feats_89~91` 固定长度 10 且逐位对齐，像 10 位画像/分桶 token。",
            "- `user_int_feats_95~109` 中多列缺失率很高，缺失本身应作为信号保留。",
            "",
            "## Item Features",
            "",
        ]
    )
    item_columns = [
        column.name
        for column in schema.columns
        if column.group in {"item_scalar", "item_list"}
    ]
    lines.extend(render_group_summary(stats, item_columns))
    lines.extend(
        [
            "",
            "| Column | Repeated item count | Const rate | Interpretation |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for column in item_columns:
        payload = stats["item_static_features"][column]
        lines.append(
            f"| `{column}` | {payload['repeated_item_count']} | "
            f"{pct(payload['const_rate_on_repeated_items'])} | "
            "重复 item 下完全稳定，支持“候选 item 静态属性”解释 |"
        )
    lines.extend(
        [
            "",
            "结论：所有 `item_int_feats_*` 在重复 `item_id` 下完全不变，因此更像目标 item 的静态属性，而不是用户-物品交叉行为。",
            "",
            "## Domain Sequences",
            "",
            "| Domain | Columns | Length p50/p95/max | Same length rate | Time column candidates | Notes |",
            "| --- | ---: | --- | ---: | --- | --- |",
        ]
    )
    for domain, payload in stats["domain_alignment"].items():
        length = payload["length_summary"]
        lines.append(
            f"| `{domain}` | {payload['column_count']} | "
            f"{length.get('p50')}/{length.get('p95')}/{length.get('max')} | "
            f"{pct(payload['same_length_rate_when_present'])} | "
            f"{', '.join(f'`{col}`' for col in payload['time_candidates']) or 'NA'} | "
            "同一 domain 内各列可按 step 合成事件 token |"
        )
    lines.extend(
        [
            "",
            "结论：四个 domain 的 same-length rate 都是 100%，说明同一 domain 内字段逐 step 对齐。时间列分别是 `domain_a_seq_39`、`domain_b_seq_67`、`domain_c_seq_27`、`domain_d_seq_26`，且序列内均为倒序历史时间，没有发现晚于样本时间的值。",
            "",
            "## Cross-column Rules",
            "",
            "### Paired User Features",
            "",
            "| Feature id | Int column | Dense column | Length equal rate | Dense value clue |",
            "| ---: | --- | --- | ---: | --- |",
        ]
    )
    for feature_id, payload in stats["paired_features"].items():
        value_summary = payload.get("dense_value_summary") or {}
        clue = (
            f"min/p50/max={value_summary.get('min')}/{value_summary.get('p50')}/{value_summary.get('max')}"
            if value_summary
            else "NA"
        )
        lines.append(
            f"| {feature_id} | `{payload['int_col']}` | `{payload['dense_col']}` | "
            f"{pct(payload['length_equal_rate'])} | {clue} |"
        )

    lines.extend(
        [
            "",
            "### High-missing Features",
            "",
            "| Column | Missing rate | Missing-label diff | Recommendation |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for row in stats["missing_patterns"][:20]:
        association = row.get("missing_label_association") or {}
        lines.append(
            f"| `{row['column']}` | {pct(row['missing_rate'])} | "
            f"{fmt_num(association.get('diff_missing_minus_present'))} | "
            "保留 missing indicator / learned missing embedding |"
        )

    lines.extend(
        [
            "",
            "## Semantic Inference Table",
            "",
            "| Column | Group | Dtype | Missing | Key stats | Label clue | Inference | Confidence |",
            "| --- | --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    schema_by_name = {column.name: column for column in schema.columns}
    for column in schema.columns:
        column_stat = stats["columns"][column.name]
        lines.append(
            f"| `{column.name}` | `{schema_by_name[column.name].group}` | `{column_stat['dtype']}` | "
            f"{pct(column_stat['missing_rate'])} | {markdown_escape(compact_key_stats(column_stat))} | "
            f"{markdown_escape(compact_label_clue(column_stat))} | "
            f"{markdown_escape(column_stat['semantic_inference'])} | `{column_stat['semantic_confidence']}` |"
        )

    lines.extend(
        [
            "",
            "## Modeling Recommendations",
            "",
            "### 1. Domain 序列：优先做 step-level event token",
            "",
            "同一 domain 内序列列逐行等长率为 100%，说明一个 step 中的多个字段大概率共同描述同一个历史事件。建模时建议先在 step 内融合字段，再在时间维度上做 DIN / attention / Mamba / Transformer 等序列建模。",
            "",
            "不建议直接把同一 domain 的所有字段打散成无结构 token，因为那会弱化“同一个事件内部字段之间的关系”。更合理的形态是：",
            "",
            "```text",
            "event_t = fusion(timestamp_t, action_t, item/category/stat fields...)",
            "sequence = [event_1, event_2, ..., event_T]",
            "```",
            "",
            "四个 domain 的时间列均为倒序历史时间，因此截断时应明确保留最近事件。当前 demo 的 p95 长度远高于 `max_seq_len=50`，例如 domain D 的 p95 约为 2461，说明只保留 50 个事件会截掉大量历史。这个截断策略可以先作为轻量 baseline，但在完整数据上应复验不同 `max_seq_len`、分 domain 截断和时间窗口截断。",
            "",
            "### 2. `62~66`：不要当普通 embedding，适合 ID token + side value fusion",
            "",
            "`user_int_feats_62~66` 与 `user_dense_feats_62~66` 逐行长度完全一致，且同编号一一对应。这更像“每个 ID 搭配一个 side value”，而不是两组彼此独立的特征。",
            "",
            "```text",
            "user_int_feats_65   = [139, 180, 26, 292, 163]",
            "user_dense_feats_65 = [5.2, 18.7, 103.0, 9.4, 61.8]",
            "```",
            "",
            "更合理的解释是：第 1 个 side value 属于第 1 个 ID，第 2 个 side value 属于第 2 个 ID。模型应在 token 级别绑定二者：",
            "",
            "```text",
            "id_i -> embedding(id_i)",
            "value_i -> log1p(value_i) -> normalize -> numeric_projection(value_i)",
            "token_i = MLP([embedding(id_i), numeric_projection(value_i)])",
            "```",
            "",
            "这里的 numeric projection 是把一个标量 value 通过线性层或小 MLP 变成与 ID embedding 同维度的向量，使模型能融合“是什么 ID”和“这个 ID 的强度/权重/统计值是多少”。由于 `user_dense_feats_62~66` 的值多为非负大数，建议先做 `log1p` 和归一化，再投影，避免大数值直接进入网络造成训练不稳。",
            "",
            "### 3. `89~91`：固定 10 位结构，保留位置语义",
            "",
            "`user_int_feats_89~91` 和 `user_dense_feats_89~91` 都是固定长度 10，并且逐位对齐。这不像普通无序多值类别，更像 10 个固定槽位的画像/分桶结构。第 1 位和第 2 位可能代表不同画像维度，因此不应简单 embedding 后 sum/mean pooling。",
            "",
            "推荐做 position-wise embedding：",
            "",
            "```text",
            "token_j = value_embedding(x_j) + position_embedding(j) + projection(dense_j)",
            "```",
            "",
            "更强一点可以用 position-specific embedding，即每个位置有自己的 embedding 表。也可以把 10 个 token 送入小型 adapter，例如 `concat -> MLP` 或 1 层 self-attention，再输出一个 profile vector。这样模型能学习 10 个固定位置之间的结构关系，而不是把它们当成普通无序类别集合。",
            "",
            "### 4. 高缺失列：不要简单填 0",
            "",
            "多列缺失率很高，例如 `user_int_feats_101/102/103/109/100` 和 `item_int_feats_83~85`。缺失本身可能代表“不适用、未覆盖、未发生某类行为、外部画像缺失”等业务状态；如果直接填 0，模型会把真实 0 和缺失混在一起。",
            "",
            "对 sparse/category 特征，推荐将缺失编码为独立 token：",
            "",
            "```text",
            "normal category -> embedding(category)",
            "missing         -> embedding([MISSING])",
            "unseen/rare     -> embedding([OOV])",
            "```",
            "",
            "对连续数值特征，推荐保留填充值的同时加 missing indicator：",
            "",
            "```text",
            "value_filled = 0",
            "is_missing = 1",
            "```",
            "",
            "报告里若干列的 missing diff 与 label 有弱关联，说明缺失不是完全随机的。demo 只有 1000 行，不能把这个关联当成最终规律，但足以提醒我们：缺失需要显式建模，而不是被普通 0 吞掉。",
            "",
            "### 5. `user_id` 记忆价值有限，item 静态属性更适合做稳定 baseline",
            "",
            "demo 中 `user_id` 的 unique 数等于样本行数，即每个用户只出现一次。模型如果给每个 user_id 学 embedding，容易记住这条样本的 label，而不是学到可迁移规律。验证/测试中新用户会落到 OOV 或未充分训练的 embedding，泛化收益有限。",
            "",
            "相对地，`item_int_feats_*` 在重复 `item_id` 下完全不变，说明这些列更像候选 item 的静态属性，例如类目、品牌、价格/质量分桶或标签集合。item 静态属性能在不同样本间复用，也更容易迁移到相似商品，因此比单独记忆 `user_id` 更适合作为稳定 baseline 信号。",
            "",
            "### 6. Label 关联只作为弱线索",
            "",
            "报告中的 label lift、missing diff 和长度差异只用于发现线索，尤其 item 小样本 value lift 不应被当成泛化规律。完整数据上需要复验：字段语义、缺失机制、domain 事件对齐、候选 item 静态属性 constancy，以及不同截断和 fusion 策略的实际收益。",
            "",
            "## Validation",
            "",
        ]
    )
    for key, value in stats["validation"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    return "\n".join(lines)


def render_group_summary(stats: dict[str, Any], columns: list[str]) -> list[str]:
    lines = [
        "| Column | Missing | Unique / length | Top or range | Inference | Confidence |",
        "| --- | ---: | --- | --- | --- | --- |",
    ]
    for column in columns:
        column_stat = stats["columns"][column]
        lines.append(
            f"| `{column}` | {pct(column_stat['missing_rate'])} | "
            f"{markdown_escape(compact_shape_stats(column_stat))} | "
            f"{markdown_escape(compact_top_or_range(column_stat))} | "
            f"{markdown_escape(column_stat['semantic_inference'])} | "
            f"`{column_stat['semantic_confidence']}` |"
        )
    return lines


def render_column_row(column: str, stats: dict[str, Any]) -> str:
    return (
        f"| `{column}` | {markdown_escape(compact_key_stats(stats))} | "
        f"{markdown_escape(stats['semantic_inference'])} | `{stats['semantic_confidence']}` |"
    )


def compact_shape_stats(stats: dict[str, Any]) -> str:
    if stats["kind"] == "scalar":
        return f"unique={stats['unique_count']}"
    length = stats.get("length_summary", {})
    return f"len p50/p95/max={length.get('p50')}/{length.get('p95')}/{length.get('max')}"


def compact_top_or_range(stats: dict[str, Any]) -> str:
    if stats["kind"] == "scalar":
        numeric = stats.get("numeric_summary")
        if numeric:
            return f"range {numeric.get('min')}..{numeric.get('max')}; top {format_top_values(stats.get('top_values', []), 3)}"
        return f"top {format_top_values(stats.get('top_values', []), 3)}"
    numeric = stats.get("element_numeric_summary")
    if numeric:
        return f"elem range {numeric.get('min')}..{numeric.get('max')}; elem_unique={stats.get('element_unique_count')}"
    return f"elem_unique={stats.get('element_unique_count')}"


def compact_key_stats(stats: dict[str, Any]) -> str:
    base = [f"miss={pct(stats.get('missing_rate'))}"]
    if stats["kind"] == "scalar":
        base.append(f"unique={stats.get('unique_count')}")
        numeric = stats.get("numeric_summary")
        if numeric:
            base.append(f"range={numeric.get('min')}..{numeric.get('max')}")
        top = format_top_values(stats.get("top_values", []), 2)
        if top:
            base.append(f"top={top}")
        return "; ".join(base)

    length = stats.get("length_summary", {})
    base.append(f"len p50/p95/max={length.get('p50')}/{length.get('p95')}/{length.get('max')}")
    base.append(f"elem_unique={stats.get('element_unique_count')}")
    time_stats = stats.get("time_like_stats")
    if time_stats and time_stats.get("unix_like_rate", 0) >= 0.95:
        base.append("unix-like")
    top = format_top_values(stats.get("top_values", []), 2)
    if top:
        base.append(f"top={top}")
    return "; ".join(base)


def compact_label_clue(stats: dict[str, Any]) -> str:
    scalar = stats.get("scalar_label_association")
    if scalar is not None:
        return (
            f"value {scalar['best_value']} lift={fmt_num(scalar['best_value_lift'])} "
            f"(n={scalar['best_value_count']})"
        )

    length_assoc = stats.get("length_label_association")
    if length_assoc is not None:
        return f"len pos-neg={fmt_num(length_assoc['diff_positive_minus_negative'])}"

    missing_assoc = stats.get("missing_label_association")
    if missing_assoc is not None:
        diff = missing_assoc.get("diff_missing_minus_present")
        if diff is not None and abs(diff) >= 0.02:
            return f"missing diff={fmt_num(diff)}"

    return "NA / weak"


def format_top_values(values: list[dict[str, Any]], limit: int = 3) -> str:
    if not values:
        return ""
    return ", ".join(f"{item['value']}:{item['count']}" for item in values[:limit])


def markdown_escape(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    stats = build_stats(config)
    schema = FeatureSchema.from_dict(build_feature_schema(pq.read_schema(config["paths"]["raw_data_path"]), config).to_dict())

    stats_output = Path(args.stats_output)
    report_output = Path(args.report_output)
    save_json(stats, stats_output)
    ensure_dir(report_output.parent)
    report_output.write_text(render_markdown(stats, schema), encoding="utf-8")

    print(
        "\n".join(
            [
                "Raw semantic analysis completed.",
                f"Rows: {stats['dataset']['num_rows']}, columns: {stats['dataset']['num_columns']}",
                f"Stats: {stats_output.resolve()}",
                f"Report: {report_output.resolve()}",
                f"Validation: {stats['validation']}",
            ]
        )
    )


if __name__ == "__main__":
    main()
