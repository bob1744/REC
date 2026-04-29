"""Lightweight training-data profiler for platform logs.

This module intentionally avoids importing torch or the training dataset.
It reads a small prefix of the raw Parquet training split and writes compact
diagnostics through the already-configured root logger.
"""

import glob
import json
import logging
import os
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


_META_COLUMNS = ("label_type", "timestamp", "label_time", "user_id", "item_id")


class NumericSummary:
    """Streaming numeric summary with exact min/max and sampled quantiles."""

    def __init__(self, sample_limit: int = 50000) -> None:
        self.count = 0
        self.total = 0.0
        self.min_value: Optional[float] = None
        self.max_value: Optional[float] = None
        self.samples: List[float] = []
        self.sample_limit = sample_limit

    def update(self, values: Any, finite_only: bool = True) -> None:
        import numpy as np

        arr = np.asarray(values)
        if arr.size == 0:
            return
        arr = arr.reshape(-1)
        if finite_only:
            arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return

        arr = arr.astype(np.float64, copy=False)
        self.count += int(arr.size)
        self.total += float(arr.sum())
        arr_min = float(arr.min())
        arr_max = float(arr.max())
        self.min_value = arr_min if self.min_value is None else min(self.min_value, arr_min)
        self.max_value = arr_max if self.max_value is None else max(self.max_value, arr_max)

        remaining = self.sample_limit - len(self.samples)
        if remaining > 0:
            self.samples.extend(float(x) for x in arr[:remaining])

    def format(self) -> str:
        import numpy as np

        if self.count == 0:
            return "n=0"
        sample = np.asarray(self.samples, dtype=np.float64)
        if sample.size:
            p50 = float(np.percentile(sample, 50))
            p95 = float(np.percentile(sample, 95))
            q = f", p50={_fmt_num(p50)}, p95={_fmt_num(p95)}"
        else:
            q = ""
        mean = self.total / self.count
        return (
            f"n={self.count}, min={_fmt_num(self.min_value)}{q}, "
            f"max={_fmt_num(self.max_value)}, mean={_fmt_num(mean)}"
        )


@dataclass
class FeatureSpec:
    name: str
    kind: str
    vocab_size: Optional[int] = None
    domain: Optional[str] = None


class ColumnProfile:
    """Raw-column quality counters for one scalar or list feature column."""

    def __init__(self, spec: FeatureSpec) -> None:
        self.spec = spec
        self.rows = 0
        self.null_rows = 0
        self.empty_rows = 0
        self.value_count = 0
        self.non_positive_count = 0
        self.oob_high_count = 0
        self.finite_count = 0
        self.nonfinite_count = 0
        self.lengths = NumericSummary(sample_limit=50000)
        self.values = NumericSummary(sample_limit=20000)

    def update(self, arr: Any) -> None:
        import numpy as np

        self.rows += len(arr)
        self.null_rows += int(arr.null_count)

        if _is_list_array(arr):
            lengths = _list_lengths(arr)
            self.empty_rows += int((lengths == 0).sum())
            self.lengths.update(lengths, finite_only=False)
            values = _list_values_to_numpy(arr, self.spec.kind)
        else:
            values = _scalar_to_numpy(arr, self.spec.kind)

        values = np.asarray(values)
        if values.size == 0:
            return
        values = values.reshape(-1)
        self.value_count += int(values.size)

        if self.spec.kind in ("int", "seq_int"):
            self.non_positive_count += int((values <= 0).sum())
            if self.spec.vocab_size and self.spec.vocab_size > 0:
                self.oob_high_count += int((values >= self.spec.vocab_size).sum())
            self.values.update(values, finite_only=False)
        elif self.spec.kind == "dense":
            finite = np.isfinite(values)
            self.finite_count += int(finite.sum())
            self.nonfinite_count += int((~finite).sum())
            self.values.update(values[finite], finite_only=False)

    @property
    def missing_rate(self) -> float:
        return self.null_rows / self.rows if self.rows else 0.0

    @property
    def empty_rate(self) -> float:
        return self.empty_rows / self.rows if self.rows else 0.0

    @property
    def non_positive_rate(self) -> float:
        return self.non_positive_count / self.value_count if self.value_count else 0.0

    @property
    def oob_high_rate(self) -> float:
        return self.oob_high_count / self.value_count if self.value_count else 0.0


class DomainProfile:
    """Sequence-domain length consistency and timestamp checks."""

    def __init__(self, domain: str) -> None:
        self.domain = domain
        self.rows = 0
        self.empty_rows = 0
        self.mismatch_rows = 0
        self.future_ts_rows = 0
        self.future_ts_values = 0
        self.total_ts_values = 0
        self.lengths = NumericSummary(sample_limit=50000)

    def update_lengths(self, lengths_by_col: Sequence[Any]) -> None:
        import numpy as np

        if not lengths_by_col:
            return
        mat = np.vstack([np.asarray(x, dtype=np.int64) for x in lengths_by_col])
        domain_lengths = mat.max(axis=0)
        self.rows += int(domain_lengths.size)
        self.empty_rows += int((domain_lengths == 0).sum())
        self.lengths.update(domain_lengths, finite_only=False)
        if mat.shape[0] > 1:
            self.mismatch_rows += int((mat != mat[0]).any(axis=0).sum())

    def update_future_timestamps(self, ts_arr: Any, timestamps: Any) -> None:
        import numpy as np

        if not _is_list_array(ts_arr):
            return
        offsets = ts_arr.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
        values = ts_arr.values.to_numpy(zero_copy_only=False).astype(np.int64)
        timestamps = np.asarray(timestamps, dtype=np.int64)
        future_rows = 0
        future_values = 0
        total_values = 0
        for i, ts in enumerate(timestamps):
            start = int(offsets[i])
            end = int(offsets[i + 1])
            if end <= start:
                continue
            row_values = values[start:end]
            total_values += int(row_values.size)
            future = int((row_values > ts).sum())
            if future:
                future_rows += 1
                future_values += future
        self.future_ts_rows += future_rows
        self.future_ts_values += future_values
        self.total_ts_values += total_values


def log_train_data_profile(
    data_dir: Optional[str],
    schema_path: Optional[str],
    valid_ratio: float,
    train_ratio: float,
    max_rows: int = 50000,
    max_row_groups: int = 8,
    top_k: int = 20,
) -> None:
    """Log a compact profile of the raw training split.

    Any error is reported as a warning and does not stop training.
    """
    try:
        _log_train_data_profile(
            data_dir=data_dir,
            schema_path=schema_path,
            valid_ratio=valid_ratio,
            train_ratio=train_ratio,
            max_rows=max_rows,
            max_row_groups=max_row_groups,
            top_k=top_k,
        )
    except Exception as exc:  # pragma: no cover - defensive platform guard.
        logging.warning(f"Train data profile skipped: {exc}")
        logging.debug("Train data profile traceback", exc_info=True)


def _log_train_data_profile(
    data_dir: Optional[str],
    schema_path: Optional[str],
    valid_ratio: float,
    train_ratio: float,
    max_rows: int,
    max_row_groups: int,
    top_k: int,
) -> None:
    if not data_dir:
        logging.warning("Train data profile skipped: data_dir is empty")
        return
    parquet_files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    if not parquet_files:
        logging.warning(f"Train data profile skipped: no parquet files in {data_dir}")
        return

    import pyarrow.parquet as pq

    schema = _load_json(schema_path)
    feature_specs, domain_cfg = _build_feature_specs(schema)

    rg_info: List[Tuple[str, int, int]] = []
    for path in parquet_files:
        pf = pq.ParquetFile(path)
        for rg_idx in range(pf.metadata.num_row_groups):
            rg_info.append((path, rg_idx, pf.metadata.row_group(rg_idx).num_rows))

    total_rows = sum(x[2] for x in rg_info)
    total_rgs = len(rg_info)
    n_valid_rgs = max(1, int(total_rgs * valid_ratio)) if total_rgs else 0
    n_train_rgs = total_rgs - n_valid_rgs
    if train_ratio < 1.0:
        n_train_rgs = max(1, int(n_train_rgs * train_ratio))
    train_rg_info = rg_info[:n_train_rgs]
    valid_rows = sum(x[2] for x in rg_info[n_train_rgs:])
    train_rows = sum(x[2] for x in train_rg_info)

    if not train_rg_info:
        logging.warning("Train data profile skipped: training Row Group split is empty")
        return

    scan_rg_info = train_rg_info[:max(1, max_row_groups)]
    wanted_columns = set(_META_COLUMNS)
    wanted_columns.update(feature_specs.keys())

    label_counts: Counter = Counter()
    user_counts: Counter = Counter()
    item_counts: Counter = Counter()
    timestamp_stats = NumericSummary()
    label_time_stats = NumericSummary()
    delta_stats = NumericSummary()
    non_positive_delta = 0
    delta_count = 0
    scanned_rows = 0
    scanned_rgs = 0
    col_profiles = {name: ColumnProfile(spec) for name, spec in feature_specs.items()}
    domain_profiles = {domain: DomainProfile(domain) for domain in domain_cfg.keys()}

    for path, rg_idx, _ in scan_rg_info:
        if scanned_rows >= max_rows:
            break
        pf = pq.ParquetFile(path)
        existing_cols = [c for c in wanted_columns if c in pf.schema_arrow.names]
        batch_size = min(2048, max(1, max_rows - scanned_rows))
        read_any = False
        for batch in pf.iter_batches(
            batch_size=batch_size,
            row_groups=[rg_idx],
            columns=existing_cols,
        ):
            if scanned_rows >= max_rows:
                break
            remaining = max_rows - scanned_rows
            if batch.num_rows > remaining:
                batch = batch.slice(0, remaining)
            if batch.num_rows <= 0:
                continue
            read_any = True
            scanned_rows += batch.num_rows
            _update_batch_profile(
                batch=batch,
                label_counts=label_counts,
                user_counts=user_counts,
                item_counts=item_counts,
                timestamp_stats=timestamp_stats,
                label_time_stats=label_time_stats,
                delta_stats=delta_stats,
                col_profiles=col_profiles,
                domain_profiles=domain_profiles,
                domain_cfg=domain_cfg,
            )
            delta_count, non_positive_delta = _update_delta_counts(
                batch, delta_count, non_positive_delta)
        if read_any:
            scanned_rgs += 1

    lines: List[str] = []
    lines.append("=== Train Data Profile ===")
    lines.append(
        f"Data split: files={len(parquet_files)}, total_rows={total_rows}, "
        f"total_row_groups={total_rgs}, train_row_groups={n_train_rgs}, "
        f"valid_row_groups={total_rgs - n_train_rgs}, train_rows={train_rows}, "
        f"valid_rows={valid_rows}"
    )
    lines.append(
        f"Profile sample: scanned_rows={scanned_rows}, scanned_row_groups={scanned_rgs}, "
        f"max_rows={max_rows}, max_row_groups={max_row_groups}"
    )
    lines.extend(_schema_lines(schema, top_k))
    lines.extend(_label_lines(label_counts, scanned_rows))
    lines.extend(_time_lines(
        timestamp_stats, label_time_stats, delta_stats,
        delta_count, non_positive_delta))
    lines.extend(_id_lines("user_id", user_counts, scanned_rows, top_k))
    lines.extend(_id_lines("item_id", item_counts, scanned_rows, top_k))
    lines.extend(_feature_quality_lines(col_profiles.values(), top_k))
    lines.extend(_sequence_lines(domain_profiles, domain_cfg))
    lines.append("=== End Train Data Profile ===")
    logging.info("\n".join(lines))


def _update_batch_profile(
    batch: Any,
    label_counts: Counter,
    user_counts: Counter,
    item_counts: Counter,
    timestamp_stats: NumericSummary,
    label_time_stats: NumericSummary,
    delta_stats: NumericSummary,
    col_profiles: Dict[str, ColumnProfile],
    domain_profiles: Dict[str, DomainProfile],
    domain_cfg: Dict[str, Dict[str, Any]],
) -> None:
    name_to_idx = {name: i for i, name in enumerate(batch.schema.names)}

    if "label_type" in name_to_idx:
        labels = _scalar_to_numpy(batch.column(name_to_idx["label_type"]), "int")
        label_counts.update(int(x) for x in labels)

    if "timestamp" in name_to_idx:
        ts_arr = batch.column(name_to_idx["timestamp"])
        timestamp_stats.update(_nonnull_scalar_values(ts_arr, "int"), finite_only=False)
    if "label_time" in name_to_idx:
        lt_arr = batch.column(name_to_idx["label_time"])
        label_time_stats.update(_nonnull_scalar_values(lt_arr, "int"), finite_only=False)
    if "timestamp" in name_to_idx and "label_time" in name_to_idx:
        ts_arr = batch.column(name_to_idx["timestamp"])
        lt_arr = batch.column(name_to_idx["label_time"])
        mask = _nonnull_mask(ts_arr) & _nonnull_mask(lt_arr)
        if mask.any():
            ts = _scalar_to_numpy(ts_arr, "int")[mask]
            lt = _scalar_to_numpy(lt_arr, "int")[mask]
            delta_stats.update(lt - ts, finite_only=False)

    _update_id_counter(batch, name_to_idx, "user_id", user_counts)
    _update_id_counter(batch, name_to_idx, "item_id", item_counts)

    for name, profile in col_profiles.items():
        idx = name_to_idx.get(name)
        if idx is not None:
            profile.update(batch.column(idx))

    timestamps = None
    if "timestamp" in name_to_idx:
        timestamps = _scalar_to_numpy(batch.column(name_to_idx["timestamp"]), "int")
    for domain, cfg in domain_cfg.items():
        profile = domain_profiles[domain]
        length_cols = []
        for col_name in cfg["all_columns"]:
            idx = name_to_idx.get(col_name)
            if idx is not None and _is_list_array(batch.column(idx)):
                length_cols.append(_list_lengths(batch.column(idx)))
        profile.update_lengths(length_cols)
        ts_col = cfg.get("ts_column")
        if timestamps is not None and ts_col in name_to_idx:
            profile.update_future_timestamps(batch.column(name_to_idx[ts_col]), timestamps)


def _update_delta_counts(batch: Any, delta_count: int, non_positive_delta: int) -> Tuple[int, int]:
    name_to_idx = {name: i for i, name in enumerate(batch.schema.names)}
    if "timestamp" not in name_to_idx or "label_time" not in name_to_idx:
        return delta_count, non_positive_delta
    ts_arr = batch.column(name_to_idx["timestamp"])
    lt_arr = batch.column(name_to_idx["label_time"])
    mask = _nonnull_mask(ts_arr) & _nonnull_mask(lt_arr)
    if not mask.any():
        return delta_count, non_positive_delta
    ts = _scalar_to_numpy(ts_arr, "int")[mask]
    lt = _scalar_to_numpy(lt_arr, "int")[mask]
    delta = lt - ts
    return delta_count + int(delta.size), non_positive_delta + int((delta <= 0).sum())


def _build_feature_specs(schema: Dict[str, Any]) -> Tuple[Dict[str, FeatureSpec], Dict[str, Dict[str, Any]]]:
    specs: Dict[str, FeatureSpec] = {}
    domain_cfg: Dict[str, Dict[str, Any]] = {}

    for fid, vocab_size, _dim in schema.get("user_int", []):
        name = f"user_int_feats_{fid}"
        specs[name] = FeatureSpec(name=name, kind="int", vocab_size=int(vocab_size))

    for fid, vocab_size, _dim in schema.get("item_int", []):
        name = f"item_int_feats_{fid}"
        specs[name] = FeatureSpec(name=name, kind="int", vocab_size=int(vocab_size))

    for fid, _dim in schema.get("user_dense", []):
        name = f"user_dense_feats_{fid}"
        specs[name] = FeatureSpec(name=name, kind="dense")

    for domain, cfg in schema.get("seq", {}).items():
        prefix = cfg.get("prefix", f"domain_{domain}_seq")
        ts_fid = cfg.get("ts_fid")
        all_columns: List[str] = []
        side_columns: List[str] = []
        ts_column = None
        for fid, vocab_size in cfg.get("features", []):
            name = f"{prefix}_{fid}"
            all_columns.append(name)
            if fid == ts_fid:
                ts_column = name
                specs[name] = FeatureSpec(name=name, kind="seq_time", domain=domain)
            else:
                side_columns.append(name)
                specs[name] = FeatureSpec(
                    name=name, kind="seq_int",
                    vocab_size=int(vocab_size), domain=domain)
        domain_cfg[domain] = {
            "prefix": prefix,
            "all_columns": all_columns,
            "side_columns": side_columns,
            "ts_column": ts_column,
        }

    return specs, domain_cfg


def _load_json(path: Optional[str]) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        logging.warning(f"Train data profile: schema.json not found at {path}")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _schema_lines(schema: Dict[str, Any], top_k: int) -> List[str]:
    if not schema:
        return ["Schema: unavailable"]

    user_int = schema.get("user_int", [])
    item_int = schema.get("item_int", [])
    user_dense = schema.get("user_dense", [])
    seq = schema.get("seq", {})
    user_int_dim = sum(int(x[2]) for x in user_int)
    item_int_dim = sum(int(x[2]) for x in item_int)
    user_dense_dim = sum(int(x[1]) for x in user_dense)
    vocab_entries: List[Tuple[int, str]] = []
    for fid, vocab_size, dim in user_int:
        vocab_entries.append((int(vocab_size), f"user_int_feats_{fid}(dim={dim})"))
    for fid, vocab_size, dim in item_int:
        vocab_entries.append((int(vocab_size), f"item_int_feats_{fid}(dim={dim})"))
    for domain, cfg in seq.items():
        prefix = cfg.get("prefix", domain)
        ts_fid = cfg.get("ts_fid")
        for fid, vocab_size in cfg.get("features", []):
            if fid != ts_fid:
                vocab_entries.append((int(vocab_size), f"{prefix}_{fid}"))
    vocab_entries.sort(reverse=True)
    seq_parts = []
    for domain, cfg in sorted(seq.items()):
        n_features = len(cfg.get("features", []))
        seq_parts.append(
            f"{domain}:cols={n_features},prefix={cfg.get('prefix')},ts_fid={cfg.get('ts_fid')}"
        )
    top_vocab = ", ".join(f"{name}:vocab={v}" for v, name in vocab_entries[:top_k])
    return [
        f"Schema: user_int={len(user_int)} features/{user_int_dim} dim, "
        f"item_int={len(item_int)} features/{item_int_dim} dim, "
        f"user_dense={len(user_dense)} features/{user_dense_dim} dim, "
        f"seq_domains={len(seq)} [{'; '.join(seq_parts)}]",
        f"Top vocab features: {top_vocab or 'none'}",
    ]


def _label_lines(label_counts: Counter, scanned_rows: int) -> List[str]:
    if not label_counts:
        return ["Label: label_type column unavailable"]
    pos = label_counts.get(2, 0)
    dist = ", ".join(f"{k}:{v}" for k, v in sorted(label_counts.items()))
    return [
        f"Label: label_type counts={{{dist}}}, "
        f"positive(label_type==2)={pos}/{scanned_rows} ({_fmt_pct(pos, scanned_rows)})"
    ]


def _time_lines(
    timestamp_stats: NumericSummary,
    label_time_stats: NumericSummary,
    delta_stats: NumericSummary,
    delta_count: int,
    non_positive_delta: int,
) -> List[str]:
    lines = [
        f"Time: timestamp {timestamp_stats.format()}",
        f"Time: label_time {label_time_stats.format()}",
    ]
    if delta_count:
        lines.append(
            f"Time: label_time-timestamp {delta_stats.format()}, "
            f"non_positive={non_positive_delta}/{delta_count} "
            f"({_fmt_pct(non_positive_delta, delta_count)})"
        )
    else:
        lines.append("Time: label_time-timestamp unavailable")
    return lines


def _id_lines(name: str, counts: Counter, scanned_rows: int, top_k: int) -> List[str]:
    if not counts:
        return [f"ID: {name} unavailable"]
    unique = len(counts)
    duplicate_rate = 1.0 - (unique / scanned_rows if scanned_rows else 0.0)
    top = ", ".join(f"{k}:{v}" for k, v in counts.most_common(min(5, top_k)))
    return [
        f"ID: {name} unique={unique}/{scanned_rows}, "
        f"duplicate_rate={duplicate_rate:.2%}, top={top}"
    ]


def _feature_quality_lines(profiles: Iterable[ColumnProfile], top_k: int) -> List[str]:
    rows_profiles = [p for p in profiles if p.rows]
    if not rows_profiles:
        return ["Feature quality: no schema feature columns were scanned"]

    top_k = max(1, top_k)
    missing = sorted(rows_profiles, key=lambda p: (p.missing_rate, p.empty_rate), reverse=True)
    int_profiles = [p for p in rows_profiles if p.spec.kind in ("int", "seq_int")]
    padding = sorted(int_profiles, key=lambda p: p.non_positive_rate, reverse=True)
    oob = [p for p in int_profiles if p.oob_high_count > 0]
    oob.sort(key=lambda p: p.oob_high_count, reverse=True)
    dense = [p for p in rows_profiles if p.spec.kind == "dense"]
    dense.sort(key=lambda p: (p.nonfinite_count, p.missing_rate), reverse=True)

    padding_text = "; ".join(_fmt_non_positive(p) for p in padding[:top_k])
    lines = [
        "Feature missing top: " + "; ".join(_fmt_missing(p) for p in missing[:top_k]),
        "Feature <=0 top: " + (padding_text or "none"),
    ]
    if oob:
        lines.append("Feature >=vocab top: " + "; ".join(_fmt_oob(p) for p in oob[:top_k]))
    else:
        lines.append("Feature >=vocab top: none")
    if dense:
        lines.append("Dense value summary: " + "; ".join(_fmt_dense(p) for p in dense[:min(5, top_k)]))
    return lines


def _sequence_lines(
    domain_profiles: Dict[str, DomainProfile],
    domain_cfg: Dict[str, Dict[str, Any]],
) -> List[str]:
    if not domain_profiles:
        return ["Sequence domains: none in schema"]
    lines = ["Sequence domains:"]
    for domain, profile in sorted(domain_profiles.items()):
        cfg = domain_cfg[domain]
        lines.append(
            f"  {domain}: columns={len(cfg['all_columns'])}, "
            f"side_columns={len(cfg['side_columns'])}, ts_column={cfg.get('ts_column')}, "
            f"len[{profile.lengths.format()}], empty_rows={profile.empty_rows}/{profile.rows} "
            f"({_fmt_pct(profile.empty_rows, profile.rows)}), "
            f"length_mismatch_rows={profile.mismatch_rows}/{profile.rows} "
            f"({_fmt_pct(profile.mismatch_rows, profile.rows)}), "
            f"future_ts_values={profile.future_ts_values}/{profile.total_ts_values}, "
            f"future_ts_rows={profile.future_ts_rows}/{profile.rows}"
        )
    return lines


def _update_id_counter(batch: Any, name_to_idx: Dict[str, int], name: str, counts: Counter) -> None:
    idx = name_to_idx.get(name)
    if idx is None:
        return
    for value in batch.column(idx).to_pylist():
        if value is not None:
            counts.update([value])


def _is_list_array(arr: Any) -> bool:
    return hasattr(arr, "offsets") and hasattr(arr, "values")


def _list_lengths(arr: Any) -> Any:
    import numpy as np

    offsets = arr.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    lengths = np.diff(offsets)
    if arr.null_count:
        null_mask = arr.is_null().to_numpy(zero_copy_only=False)
        lengths[null_mask] = 0
    return lengths


def _list_values_to_numpy(arr: Any, kind: str) -> Any:
    fill_value = 0 if kind in ("int", "seq_int", "seq_time") else float("nan")
    values = arr.values
    if values.null_count:
        values = values.fill_null(fill_value)
    return values.to_numpy(zero_copy_only=False)


def _scalar_to_numpy(arr: Any, kind: str) -> Any:
    fill_value = 0 if kind in ("int", "seq_int", "seq_time") else float("nan")
    if arr.null_count:
        arr = arr.fill_null(fill_value)
    return arr.to_numpy(zero_copy_only=False)


def _nonnull_scalar_values(arr: Any, kind: str) -> Any:
    values = _scalar_to_numpy(arr, kind)
    if not arr.null_count:
        return values
    return values[_nonnull_mask(arr)]


def _nonnull_mask(arr: Any) -> Any:
    import numpy as np

    if not arr.null_count:
        return np.ones(len(arr), dtype=bool)
    return ~arr.is_null().to_numpy(zero_copy_only=False)


def _fmt_missing(profile: ColumnProfile) -> str:
    return (
        f"{profile.spec.name}:miss={profile.missing_rate:.2%},"
        f"empty={profile.empty_rate:.2%}"
    )


def _fmt_non_positive(profile: ColumnProfile) -> str:
    return (
        f"{profile.spec.name}:<=0={profile.non_positive_count}/{profile.value_count}"
        f"({_fmt_pct(profile.non_positive_count, profile.value_count)})"
    )


def _fmt_oob(profile: ColumnProfile) -> str:
    return (
        f"{profile.spec.name}:>=vocab={profile.oob_high_count}/{profile.value_count}"
        f"({_fmt_pct(profile.oob_high_count, profile.value_count)}),"
        f"vocab={profile.spec.vocab_size}"
    )


def _fmt_dense(profile: ColumnProfile) -> str:
    return (
        f"{profile.spec.name}:miss={profile.missing_rate:.2%},"
        f"finite={profile.finite_count}/{profile.value_count}"
        f"({_fmt_pct(profile.finite_count, profile.value_count)}),"
        f"nonfinite={profile.nonfinite_count},values[{profile.values.format()}]"
    )


def _fmt_pct(num: int, den: int) -> str:
    if not den:
        return "0.00%"
    return f"{num / den:.2%}"


def _fmt_num(value: Optional[float]) -> str:
    if value is None:
        return "nan"
    if abs(value) >= 100000 or float(value).is_integer():
        return str(int(value))
    return f"{value:.6g}"
