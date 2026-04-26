from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.utils.io import load_pickle, save_json, save_pickle

from .schema import FeatureSchema


@dataclass
class PreprocessorState:
    scalar_vocabs: dict[str, dict[int, int]]
    list_vocabs: dict[str, dict[int, int]]
    list_feature_lengths: dict[str, int]
    dense_feature_dims: dict[str, int]
    dense_length_stats: dict[str, dict[str, Any]]
    scalar_hash_bucket_sizes: dict[str, int]
    list_hash_bucket_sizes: dict[str, int]
    dense_feature_offsets: dict[str, tuple[int, int]]


class Preprocessor:
    def __init__(self, schema: FeatureSchema, config: dict[str, Any]) -> None:
        self.schema = schema
        self.config = config
        self.scalar_features = [
            column.name
            for column in schema.by_group("id")
            + schema.by_group("user_scalar")
            + schema.by_group("item_scalar")
            + schema.by_group("generic_scalar")
        ]
        self.list_features = [
            column.name
            for column in schema.by_group("user_list")
            + schema.by_group("item_list")
            + schema.by_group("generic_list")
        ]
        self.sequence_features = [column.name for column in schema.by_group("domain_seq")]
        self.dense_features = [column.name for column in schema.by_group("user_dense")]
        self.paired_feature_groups = _build_paired_feature_groups(
            schema=schema,
            list_features=set(self.list_features),
            dense_features=set(self.dense_features),
        )
        self.label_col = config["data"]["label_col"]
        self.scalar_vocab_max_size = int(config["data"].get("scalar_vocab_max_size", 200_000))
        self.list_vocab_max_size = int(
            config["data"].get(
                "list_vocab_max_size",
                config["data"].get("seq_vocab_max_size", 300_000),
            )
        )
        self.seq_vocab_max_size = int(config["data"].get("seq_vocab_max_size", 300_000))
        self.vocab_min_count = int(config["data"].get("vocab_min_count", 1))
        self.hash_bucket_size = int(config["data"].get("hash_bucket_size", 100_000))
        default_strategy = str(config["data"].get("rare_token_strategy", "oov"))
        self.scalar_rare_strategy = str(config["data"].get("scalar_rare_token_strategy", default_strategy))
        self.list_rare_strategy = str(config["data"].get("list_rare_token_strategy", default_strategy))
        self.seq_rare_strategy = str(config["data"].get("seq_rare_token_strategy", default_strategy))
        self.state = PreprocessorState(
            scalar_vocabs={},
            list_vocabs={},
            list_feature_lengths={},
            dense_feature_dims={},
            dense_length_stats={},
            scalar_hash_bucket_sizes={},
            list_hash_bucket_sizes={},
            dense_feature_offsets={},
        )

    def fit(self, df: pd.DataFrame) -> None:
        self.fit_streaming([df])

    def fit_streaming(self, train_batches: Iterable[pd.DataFrame]) -> None:
        scalar_counters = {feature_name: Counter() for feature_name in self.scalar_features}
        list_counters = {
            feature_name: Counter() for feature_name in self.list_features + self.sequence_features
        }
        dense_length_counters = {feature_name: Counter() for feature_name in self.dense_features}
        dense_total_counts = {feature_name: 0 for feature_name in self.dense_features}

        for batch_df in train_batches:
            if batch_df.empty:
                continue
            for feature_name in self.scalar_features:
                if feature_name not in batch_df.columns:
                    continue
                for value in batch_df[feature_name].tolist():
                    token = normalize_scalar_value(value)
                    if token is not None:
                        scalar_counters[feature_name][token] += 1

            for feature_name in self.list_features + self.sequence_features:
                if feature_name not in batch_df.columns:
                    continue
                for value in batch_df[feature_name].tolist():
                    list_counters[feature_name].update(normalize_int_list(value))

            for feature_name in self.dense_features:
                if feature_name not in batch_df.columns:
                    continue
                for value in batch_df[feature_name].tolist():
                    length = len(normalize_float_list(value))
                    dense_total_counts[feature_name] += 1
                    dense_length_counters[feature_name][length] += 1

        for feature_name in self.scalar_features:
            self.state.scalar_vocabs[feature_name] = _build_vocab_from_counter(
                scalar_counters[feature_name],
                min_count=self.vocab_min_count,
                max_size=self.scalar_vocab_max_size,
            )
            self.state.scalar_hash_bucket_sizes[feature_name] = (
                self.hash_bucket_size if self.scalar_rare_strategy == "hash" else 0
            )

        for feature_name in self.list_features:
            self.state.list_vocabs[feature_name] = _build_vocab_from_counter(
                list_counters[feature_name],
                min_count=self.vocab_min_count,
                max_size=self.list_vocab_max_size,
            )
            self.state.list_hash_bucket_sizes[feature_name] = (
                self.hash_bucket_size if self.list_rare_strategy == "hash" else 0
            )
            self.state.list_feature_lengths[feature_name] = int(self.config["data"]["max_list_len"])

        for feature_name in self.sequence_features:
            self.state.list_vocabs[feature_name] = _build_vocab_from_counter(
                list_counters[feature_name],
                min_count=self.vocab_min_count,
                max_size=self.seq_vocab_max_size,
            )
            self.state.list_hash_bucket_sizes[feature_name] = (
                self.hash_bucket_size if self.seq_rare_strategy == "hash" else 0
            )
            self.state.list_feature_lengths[feature_name] = int(self.config["data"]["max_seq_len"])

        dense_offset = 0
        for feature_name in self.dense_features:
            stats = _summarize_length_counter(
                dense_length_counters[feature_name],
                total_count=dense_total_counts[feature_name],
                dense_pad_cap=int(self.config["data"]["dense_pad_cap"]),
            )
            self.state.dense_feature_dims[feature_name] = int(stats["chosen_dim"])
            self.state.dense_length_stats[feature_name] = stats
            start = dense_offset
            dense_offset += int(stats["chosen_dim"])
            self.state.dense_feature_offsets[feature_name] = (start, dense_offset)

    def encode_records_batch(
        self,
        records: list[dict[str, Any]],
        time_col: str,
        row_indices: list[int] | None = None,
        dense_storage_dtype: str = "float16",
    ) -> dict[str, Any]:
        num_rows = len(records)
        list_len = int(self.config["data"]["max_list_len"])
        seq_len = int(self.config["data"]["max_seq_len"])
        total_dense_dim = self.total_dense_dim
        dense_dtype = np.float16 if dense_storage_dtype == "float16" else np.float32

        scalar_array = np.zeros((num_rows, len(self.scalar_features)), dtype=np.int32)
        list_array = np.zeros((num_rows, len(self.list_features), list_len), dtype=np.int32)
        list_mask = np.zeros((num_rows, len(self.list_features), list_len), dtype=bool)
        seq_array = np.zeros((num_rows, len(self.sequence_features), seq_len), dtype=np.int32)
        seq_mask = np.zeros((num_rows, len(self.sequence_features), seq_len), dtype=bool)
        dense_array = np.zeros((num_rows, total_dense_dim), dtype=dense_dtype)
        label_array = np.zeros(num_rows, dtype=np.uint8)
        meta = {
            "user_id": np.zeros(num_rows, dtype=np.int64),
            "item_id": np.zeros(num_rows, dtype=np.int64),
            "time": np.zeros(num_rows, dtype=np.int64),
        }
        if row_indices is not None:
            meta["row_index"] = np.asarray(row_indices, dtype=np.int64)

        for row_idx, row in enumerate(records):
            label_array[row_idx] = int(float(row[self.label_col]))
            meta["user_id"][row_idx] = int(normalize_scalar_value(row.get("user_id")) or 0)
            meta["item_id"][row_idx] = int(normalize_scalar_value(row.get("item_id")) or 0)
            meta["time"][row_idx] = int(normalize_scalar_value(row.get(time_col)) or 0)

            for feature_idx, feature_name in enumerate(self.scalar_features):
                scalar_array[row_idx, feature_idx] = encode_scalar_token(
                    normalize_scalar_value(row.get(feature_name)),
                    vocab=self.state.scalar_vocabs[feature_name],
                    hash_bucket_size=self.state.scalar_hash_bucket_sizes.get(feature_name, 0),
                )

            for feature_idx, feature_name in enumerate(self.list_features):
                encoded, mask = encode_list_tokens(
                    tokens=normalize_int_list(row.get(feature_name)),
                    vocab=self.state.list_vocabs[feature_name],
                    max_len=self.state.list_feature_lengths[feature_name],
                    hash_bucket_size=self.state.list_hash_bucket_sizes.get(feature_name, 0),
                )
                list_array[row_idx, feature_idx, :] = np.asarray(encoded, dtype=np.int32)
                list_mask[row_idx, feature_idx, :] = np.asarray(mask, dtype=bool)

            for feature_idx, feature_name in enumerate(self.sequence_features):
                encoded, mask = encode_list_tokens(
                    tokens=normalize_int_list(row.get(feature_name)),
                    vocab=self.state.list_vocabs[feature_name],
                    max_len=self.state.list_feature_lengths[feature_name],
                    hash_bucket_size=self.state.list_hash_bucket_sizes.get(feature_name, 0),
                )
                seq_array[row_idx, feature_idx, :] = np.asarray(encoded, dtype=np.int32)
                seq_mask[row_idx, feature_idx, :] = np.asarray(mask, dtype=bool)

            for feature_name in self.dense_features:
                start, end = self.state.dense_feature_offsets[feature_name]
                dense_values = np.asarray(
                    pad_or_truncate_float_list(
                        normalize_float_list(row.get(feature_name)),
                        self.state.dense_feature_dims[feature_name],
                    ),
                    dtype=np.float32,
                )
                if dense_dtype == np.float16:
                    dense_values = np.clip(dense_values, -65504.0, 65504.0)
                dense_array[row_idx, start:end] = dense_values.astype(dense_dtype, copy=False)

        return {
            "scalar_int": scalar_array,
            "list_int": list_array,
            "list_mask": list_mask,
            "seq_int": seq_array,
            "seq_mask": seq_mask,
            "dense": dense_array,
            "label": label_array,
            "meta": meta,
        }

    def transform(self, df: pd.DataFrame, time_col: str) -> list[dict[str, Any]]:
        payload = self.encode_records_batch(
            records=df.to_dict(orient="records"),
            time_col=time_col,
            dense_storage_dtype="float32",
        )
        encoded_samples: list[dict[str, Any]] = []
        for row_idx in range(len(df)):
            sample = {
                "scalar_int": {},
                "list_int": {},
                "list_mask": {},
                "dense_list": {},
                "label": float(payload["label"][row_idx]),
                "meta": {
                    "user_id": int(payload["meta"]["user_id"][row_idx]),
                    "item_id": int(payload["meta"]["item_id"][row_idx]),
                    "time": int(payload["meta"]["time"][row_idx]),
                },
            }
            for feature_idx, feature_name in enumerate(self.scalar_features):
                sample["scalar_int"][feature_name] = int(payload["scalar_int"][row_idx, feature_idx])
            for feature_idx, feature_name in enumerate(self.list_features):
                sample["list_int"][feature_name] = payload["list_int"][row_idx, feature_idx, :].tolist()
                sample["list_mask"][feature_name] = payload["list_mask"][row_idx, feature_idx, :].astype(int).tolist()
            for feature_idx, feature_name in enumerate(self.sequence_features):
                sample["list_int"][feature_name] = payload["seq_int"][row_idx, feature_idx, :].tolist()
                sample["list_mask"][feature_name] = payload["seq_mask"][row_idx, feature_idx, :].astype(int).tolist()
            for feature_name in self.dense_features:
                start, end = self.state.dense_feature_offsets[feature_name]
                sample["dense_list"][feature_name] = (
                    payload["dense"][row_idx, start:end].astype(np.float32).tolist()
                )
            encoded_samples.append(sample)
        return encoded_samples
    

    @property
    def total_dense_dim(self) -> int:
        if not self.state.dense_feature_offsets:
            return 0
        return max(end for _, end in self.state.dense_feature_offsets.values())

    def stats_dict(self) -> dict[str, Any]:
        return {
            "scalar_feature_names": self.scalar_features,
            "list_feature_names": self.list_features,
            "sequence_feature_names": self.sequence_features,
            "dense_feature_names": self.dense_features,
            "scalar_vocab_sizes": {
                key: len(vocab) + 2 + self.state.scalar_hash_bucket_sizes.get(key, 0)
                for key, vocab in self.state.scalar_vocabs.items()
            },
            "list_vocab_sizes": {
                key: len(vocab) + 2 + self.state.list_hash_bucket_sizes.get(key, 0)
                for key, vocab in self.state.list_vocabs.items()
            },
            "list_feature_lengths": self.state.list_feature_lengths,
            "dense_feature_dims": self.state.dense_feature_dims,
            "dense_length_stats": self.state.dense_length_stats,
            "scalar_hash_bucket_sizes": self.state.scalar_hash_bucket_sizes,
            "list_hash_bucket_sizes": self.state.list_hash_bucket_sizes,
            "dense_feature_offsets": {
                key: list(value) for key, value in self.state.dense_feature_offsets.items()
            },
            "paired_feature_groups": self.paired_feature_groups,
            "total_dense_dim": self.total_dense_dim,
        }

    def save_artifacts(self, artifact_dir: str | Path) -> None:
        artifact_dir = Path(artifact_dir)
        save_pickle(
            {
                "scalar_vocabs": self.state.scalar_vocabs,
                "list_vocabs": self.state.list_vocabs,
                "list_feature_lengths": self.state.list_feature_lengths,
                "dense_feature_dims": self.state.dense_feature_dims,
                "dense_length_stats": self.state.dense_length_stats,
                "scalar_hash_bucket_sizes": self.state.scalar_hash_bucket_sizes,
                "list_hash_bucket_sizes": self.state.list_hash_bucket_sizes,
                "dense_feature_offsets": self.state.dense_feature_offsets,
            },
            artifact_dir / "categorical_vocab.pkl",
        )
        save_json(self.stats_dict(), artifact_dir / "preprocess_stats.json")

    @classmethod
    def load_from_artifacts(
        cls,
        schema: FeatureSchema,
        config: dict[str, Any],
        artifact_dir: str | Path,
    ) -> "Preprocessor":
        payload = load_pickle(Path(artifact_dir) / "categorical_vocab.pkl")
        instance = cls(schema=schema, config=config)
        instance.state = PreprocessorState(
            scalar_vocabs=payload["scalar_vocabs"],
            list_vocabs=payload["list_vocabs"],
            list_feature_lengths=payload["list_feature_lengths"],
            dense_feature_dims=payload["dense_feature_dims"],
            dense_length_stats=payload["dense_length_stats"],
            scalar_hash_bucket_sizes=payload.get("scalar_hash_bucket_sizes", {}),
            list_hash_bucket_sizes=payload.get("list_hash_bucket_sizes", {}),
            dense_feature_offsets=payload.get("dense_feature_offsets", {}),
        )
        return instance


def infer_binary_label_mapping(values: list[Any]) -> dict[int, int]:
    unique_values = sorted({int(value) for value in values if not pd.isna(value)})
    if len(unique_values) != 2:
        raise ValueError(
            f"Expected exactly 2 distinct label values for binary task, but found: {unique_values}"
        )
    return {unique_values[0]: 0, unique_values[1]: 1}


def apply_label_mapping(df: pd.DataFrame, label_col: str, mapping: dict[int, int]) -> pd.DataFrame:
    mapped = df.copy()
    mapped[label_col] = mapped[label_col].map(mapping)
    if mapped[label_col].isna().any():
        missing_values = sorted(df.loc[mapped[label_col].isna(), label_col].dropna().unique().tolist())
        raise ValueError(f"Found label values not covered by mapping {mapping}: {missing_values}")
    mapped[label_col] = mapped[label_col].astype(float)
    return mapped


def normalize_scalar_value(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if pd.isna(value):
        return None
    return int(value)


def normalize_int_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        output: list[int] = []
        for item in value:
            if item is None or (isinstance(item, float) and math.isnan(item)):
                continue
            output.append(int(item))
        return output
    if pd.isna(value):
        return []
    return [int(value)]


def normalize_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        output: list[float] = []
        for item in value:
            if item is None or (isinstance(item, float) and math.isnan(item)):
                continue
            output.append(float(item))
        return output
    if pd.isna(value):
        return []
    return [float(value)]


def encode_scalar_token(
    token: int | None,
    vocab: dict[int, int],
    hash_bucket_size: int = 0,
) -> int:
    if token is None:
        return 0
    if token in vocab:
        return vocab[token]
    if hash_bucket_size > 0:
        return len(vocab) + 2 + _stable_hash_to_bucket(token, hash_bucket_size)
    return 1


def encode_list_tokens(
    tokens: list[int],
    vocab: dict[int, int],
    max_len: int,
    hash_bucket_size: int = 0,
) -> tuple[list[int], list[int]]:
    truncated = tokens[:max_len]
    encoded = [
        encode_scalar_token(token, vocab=vocab, hash_bucket_size=hash_bucket_size)
        for token in truncated
    ]
    mask = [1] * len(encoded)
    pad_length = max_len - len(encoded)
    if pad_length > 0:
        encoded.extend([0] * pad_length)
        mask.extend([0] * pad_length)
    return encoded, mask


def pad_or_truncate_float_list(values: list[float], max_len: int) -> list[float]:
    clipped = values[:max_len]
    if len(clipped) < max_len:
        clipped.extend([0.0] * (max_len - len(clipped)))
    return clipped


def _build_vocab_from_counter(
    counter: Counter[int],
    min_count: int,
    max_size: int,
) -> dict[int, int]:
    kept = [
        token
        for token, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        if count >= min_count
    ][:max_size]
    return {token: idx + 2 for idx, token in enumerate(kept)}


def _build_paired_feature_groups(
    schema: FeatureSchema,
    list_features: set[str],
    dense_features: set[str],
) -> list[dict[str, Any]]:
    paired_groups: list[dict[str, Any]] = []
    for column in schema.columns:
        if column.paired_feature_id is None or column.name not in list_features:
            continue
        side_feature_name = f"user_dense_feats_{column.paired_feature_id}"
        if side_feature_name not in dense_features:
            continue
        paired_groups.append(
            {
                "pair_id": int(column.paired_feature_id),
                "id_feature_name": column.name,
                "side_feature_name": side_feature_name,
            }
        )
    return paired_groups


def _summarize_length_counter(
    counter: Counter[int],
    total_count: int,
    dense_pad_cap: int,
) -> dict[str, Any]:
    non_zero_items = sorted((length, count) for length, count in counter.items() if length > 0)
    if not non_zero_items:
        return {
            "min": 1,
            "max": 1,
            "p95": 1,
            "null_ratio": 1.0 if total_count > 0 else 1.0,
            "chosen_dim": 1,
        }

    lengths = [length for length, _ in non_zero_items]
    min_len = min(lengths)
    max_len = max(lengths)
    threshold = max(1, math.ceil(sum(count for _, count in non_zero_items) * 0.95))
    running = 0
    p95 = max_len
    for length, count in non_zero_items:
        running += count
        if running >= threshold:
            p95 = length
            break

    chosen_dim = min_len if min_len == max_len else min(p95, dense_pad_cap)
    return {
        "min": int(min_len),
        "max": int(max_len),
        "p95": int(p95),
        "null_ratio": float(counter.get(0, 0) / total_count) if total_count > 0 else 1.0,
        "chosen_dim": int(max(1, chosen_dim)),
    }


def _stable_hash_to_bucket(token: int, bucket_size: int) -> int:
    digest = hashlib.blake2b(str(token).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big") % bucket_size
