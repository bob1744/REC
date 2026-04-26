from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from src.utils.io import ensure_dir, load_json, save_json

from .collate import rec_collate_fn
from .dataset import EncodedRecDataset
from .preprocess import Preprocessor, apply_label_mapping
from .schema import FeatureSchema
from .streaming import scan_raw_batches


def build_encoded_signature(
    schema: FeatureSchema,
    preprocess_stats: dict[str, Any],
    split_manifest: dict[str, Any],
    config: dict[str, Any],
) -> str:
    payload = {
        "schema": schema.to_dict(),
        "preprocess_stats": preprocess_stats,
        "split_meta": {
            "selected_time_col": split_manifest["selected_time_col"],
            "train_rows": split_manifest["train_rows"],
            "valid_rows": split_manifest["valid_rows"],
        },
        "data_config": {
            "max_list_len": config["data"]["max_list_len"],
            "max_seq_len": config["data"]["max_seq_len"],
            "dense_pad_cap": config["data"]["dense_pad_cap"],
            "vocab_min_count": config["data"].get("vocab_min_count", 1),
            "scalar_vocab_max_size": config["data"].get("scalar_vocab_max_size"),
            "seq_vocab_max_size": config["data"].get("seq_vocab_max_size"),
            "rare_token_strategy": config["data"].get("rare_token_strategy", "oov"),
            "hash_bucket_size": config["data"].get("hash_bucket_size", 0),
            "dense_storage_dtype": config["data"].get("dense_storage_dtype", "float16"),
        },
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()


def load_encoded_manifest(path: str | Path) -> dict[str, Any]:
    return load_json(path)


def encoded_manifest_is_compatible(manifest: dict[str, Any], expected_signature: str) -> bool:
    return manifest.get("signature") == expected_signature


def iter_stage_dataframes(
    path: str | Path,
    columns: list[str],
    stage_by_row: np.ndarray,
    stage_code: int,
    batch_rows: int,
    label_col: str,
    label_mapping: dict[int, int] | None,
) -> Iterable[pd.DataFrame]:
    row_offset = 0
    for batch in scan_raw_batches(path=path, columns=columns, batch_rows=batch_rows):
        batch_df = batch.to_pandas()
        batch_len = len(batch_df)
        stage_slice = stage_by_row[row_offset : row_offset + batch_len]
        row_offset += batch_len
        mask = stage_slice == stage_code
        if not mask.any():
            continue
        filtered = batch_df.loc[mask].reset_index(drop=True)
        if label_mapping:
            filtered = apply_label_mapping(filtered, label_col, label_mapping)
        yield filtered


def build_encoded_shards(
    raw_data_path: str | Path,
    schema: FeatureSchema,
    split_manifest: dict[str, Any],
    preprocessor: Preprocessor,
    config: dict[str, Any],
    out_dir: str | Path,
    artifact_dir: str | Path,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    manifest_signature = build_encoded_signature(schema, preprocessor.stats_dict(), split_manifest, config)
    encoded_root = ensure_dir(out_dir / "encoded")
    encoded_dir = encoded_root / manifest_signature[:12]
    if encoded_dir.exists():
        encoded_dir = encoded_root / f"{manifest_signature[:12]}_{random.randint(1000, 9999)}"
    ensure_dir(encoded_dir)

    stage_by_row = np.load(split_manifest["stage_by_row_path"], mmap_mode="r")
    batch_rows = int(config["data"].get("scan_batch_rows", 50_000))
    shard_rows = int(config["data"].get("encoded_shard_rows", 100_000))
    dense_storage_dtype = str(config["data"].get("dense_storage_dtype", "float16"))
    label_mapping = {
        int(key): int(value)
        for key, value in config["data"].get("label_mapping", {}).items()
    }
    columns = [column.name for column in schema.columns]
    time_col = split_manifest["selected_time_col"]

    manifest = {
        "version": 1,
        "signature": manifest_signature,
        "raw_data_path": str(Path(raw_data_path).resolve()),
        "artifact_dir": str(Path(artifact_dir).resolve()),
        "encoded_root": str(encoded_dir.resolve()),
        "stages": {},
    }

    for stage_name, stage_code in split_manifest["stage_codes"].items():
        buffers: dict[str, list[Any]] = {
            "scalar_int": [],
            "list_int": [],
            "list_mask": [],
            "seq_int": [],
            "seq_mask": [],
            "dense": [],
            "label": [],
            "meta": [],
        }
        buffered_rows = 0
        stage_shards: list[dict[str, Any]] = []
        stage_dir = ensure_dir(encoded_dir / stage_name)
        row_offset = 0
        shard_index = 0

        for batch in scan_raw_batches(path=raw_data_path, columns=columns, batch_rows=batch_rows):
            batch_df = batch.to_pandas()
            batch_len = len(batch_df)
            stage_slice = stage_by_row[row_offset : row_offset + batch_len]
            raw_indices = np.arange(row_offset, row_offset + batch_len, dtype=np.int64)
            row_offset += batch_len

            mask = stage_slice == stage_code
            if not mask.any():
                continue

            selected_df = batch_df.loc[mask].reset_index(drop=True)
            if label_mapping:
                selected_df = apply_label_mapping(selected_df, preprocessor.label_col, label_mapping)
            selected_row_indices = raw_indices[mask].tolist()
            payload = preprocessor.encode_records_batch(
                selected_df.to_dict(orient="records"),
                time_col=time_col,
                row_indices=selected_row_indices,
                dense_storage_dtype=dense_storage_dtype,
            )
            for key in ("scalar_int", "list_int", "list_mask", "seq_int", "seq_mask", "dense", "label"):
                buffers[key].append(payload[key])
            buffers["meta"].append(payload["meta"])
            buffered_rows += len(selected_df)

            if buffered_rows >= shard_rows:
                stage_shards.append(_flush_stage_buffers(stage_dir, shard_index, buffers))
                shard_index += 1
                buffered_rows = 0

        if buffered_rows > 0:
            stage_shards.append(_flush_stage_buffers(stage_dir, shard_index, buffers))

        manifest["stages"][stage_name] = {
            "num_rows": int(sum(shard["rows"] for shard in stage_shards)),
            "num_shards": len(stage_shards),
            "shards": stage_shards,
        }

    return manifest


def _flush_stage_buffers(
    stage_dir: Path,
    shard_index: int,
    buffers: dict[str, list[Any]],
) -> dict[str, Any]:
    shard_prefix = f"shard_{shard_index:05d}"
    payload = {}
    for key in ("scalar_int", "list_int", "list_mask", "seq_int", "seq_mask", "dense", "label"):
        payload[key] = np.concatenate(buffers[key], axis=0)
    meta = {}
    for meta_key in buffers["meta"][0]:
        meta[meta_key] = np.concatenate([chunk[meta_key] for chunk in buffers["meta"]], axis=0)

    paths = {}
    for key, array in payload.items():
        target = stage_dir / f"{shard_prefix}_{key}.npy"
        np.save(target, array)
        paths[key] = str(target.resolve())

    meta_paths = {}
    for key, array in meta.items():
        target = stage_dir / f"{shard_prefix}_meta_{key}.npy"
        np.save(target, array)
        meta_paths[key] = str(target.resolve())

    rows = int(payload["label"].shape[0])
    for key in buffers:
        buffers[key].clear()

    return {
        "rows": rows,
        "paths": paths,
        "meta_paths": meta_paths,
    }


class EncodedShardDataset(IterableDataset):
    def __init__(
        self,
        encoded_manifest: dict[str, Any] | str | Path,
        stage: str,
        batch_size: int,
        shuffle: bool = False,
    ) -> None:
        super().__init__()
        self.manifest = (
            load_encoded_manifest(encoded_manifest)
            if isinstance(encoded_manifest, (str, Path))
            else encoded_manifest
        )
        self.stage = stage
        self.batch_size = batch_size
        self.shuffle = shuffle
        stats_path = Path(self.manifest["artifact_dir"]) / "preprocess_stats.json"
        self.preprocess_stats = load_json(stats_path)

    def __iter__(self):
        stage_payload = self.manifest["stages"][self.stage]
        shards = list(stage_payload["shards"])
        worker = get_worker_info()
        if worker is not None:
            shards = shards[worker.id :: worker.num_workers]

        rng = random.Random()
        if self.shuffle:
            rng.shuffle(shards)

        for shard in shards:
            yield from self._iter_shard_batches(shard, rng)

    def _iter_shard_batches(self, shard: dict[str, Any], rng: random.Random):
        arrays = {
            key: np.load(path, mmap_mode="r")
            for key, path in shard["paths"].items()
        }
        meta_arrays = {
            key: np.load(path, mmap_mode="r")
            for key, path in shard["meta_paths"].items()
        }
        row_indices = np.arange(shard["rows"], dtype=np.int64)
        if self.shuffle:
            rng.shuffle(row_indices)

        for start in range(0, shard["rows"], self.batch_size):
            selected = row_indices[start : start + self.batch_size]
            yield self._build_batch(arrays, meta_arrays, selected)

    def _build_batch(
        self,
        arrays: dict[str, np.ndarray],
        meta_arrays: dict[str, np.ndarray],
        selected: np.ndarray,
    ) -> dict[str, Any]:
        batch = {
            "scalar_int": {},
            "list_int": {},
            "list_mask": {},
            "dense_list": {},
            "label": torch.as_tensor(arrays["label"][selected], dtype=torch.float32),
            "meta": {key: meta_arrays[key][selected].tolist() for key in meta_arrays},
        }

        scalar_values = arrays["scalar_int"][selected]
        for index, feature_name in enumerate(self.preprocess_stats["scalar_feature_names"]):
            batch["scalar_int"][feature_name] = torch.as_tensor(
                scalar_values[:, index],
                dtype=torch.long,
            )

        list_values = arrays["list_int"][selected]
        list_masks = arrays["list_mask"][selected]
        for index, feature_name in enumerate(self.preprocess_stats["list_feature_names"]):
            batch["list_int"][feature_name] = torch.as_tensor(list_values[:, index, :], dtype=torch.long)
            batch["list_mask"][feature_name] = torch.as_tensor(list_masks[:, index, :], dtype=torch.bool)

        seq_values = arrays["seq_int"][selected]
        seq_masks = arrays["seq_mask"][selected]
        for index, feature_name in enumerate(self.preprocess_stats["sequence_feature_names"]):
            batch["list_int"][feature_name] = torch.as_tensor(seq_values[:, index, :], dtype=torch.long)
            batch["list_mask"][feature_name] = torch.as_tensor(seq_masks[:, index, :], dtype=torch.bool)

        dense_values = arrays["dense"][selected].astype(np.float32)
        for feature_name in self.preprocess_stats["dense_feature_names"]:
            start, end = self.preprocess_stats["dense_feature_offsets"][feature_name]
            batch["dense_list"][feature_name] = torch.as_tensor(dense_values[:, start:end], dtype=torch.float32)

        return batch


def build_data_loader(
    data_mode: str,
    config: dict[str, Any],
    stage: str,
    encoded_samples: list[dict[str, Any]] | None = None,
    encoded_manifest: dict[str, Any] | str | Path | None = None,
    shuffle: bool | None = None,
) -> DataLoader:
    if data_mode == "raw":
        if encoded_samples is None:
            raise ValueError("encoded_samples must be provided for raw data mode.")
        dataset = EncodedRecDataset(encoded_samples)
        return DataLoader(
            dataset,
            batch_size=int(config["data"]["batch_size"]),
            shuffle=bool(shuffle),
            num_workers=int(config["data"]["num_workers"]),
            pin_memory=bool(config["data"]["pin_memory"]),
            collate_fn=rec_collate_fn,
        )

    if encoded_manifest is None:
        raise ValueError("encoded_manifest must be provided for encoded data mode.")

    num_workers = int(config["data"]["num_workers"])
    prefetch_batches = int(config["data"].get("prefetch_batches", 2))
    dataset = EncodedShardDataset(
        encoded_manifest=encoded_manifest,
        stage=stage,
        batch_size=int(config["data"]["batch_size"]),
        shuffle=bool(shuffle),
    )
    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": None,
        "num_workers": num_workers,
        "pin_memory": bool(config["data"]["pin_memory"]),
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_batches
    return DataLoader(**loader_kwargs)
