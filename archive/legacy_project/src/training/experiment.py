from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from src.data.encoded import (
    build_data_loader,
    build_encoded_shards,
    build_encoded_signature,
    encoded_manifest_is_compatible,
    iter_stage_dataframes,
    load_encoded_manifest,
)
from src.data.preprocess import Preprocessor, apply_label_mapping, infer_binary_label_mapping
from src.data.schema import FeatureSchema, build_feature_schema
from src.data.splitter import build_split_manifest, time_split
from src.data.streaming import collect_columns_to_numpy, count_rows
from src.utils.io import deep_update, ensure_dir, load_config, load_json, save_json


DEFAULT_RAW_IN_MEMORY_MAX_ROWS = 100_000


@dataclass
class TrainingDataBundle:
    schema: FeatureSchema
    preprocess_stats: dict[str, Any]
    split_meta: dict[str, Any]
    label_mapping: dict[int, int]
    train_loader: torch.utils.data.DataLoader
    valid_loader: torch.utils.data.DataLoader
    artifact_dir: Path
    checkpoint_dir: Path
    report_dir: Path
    data_mode: str


@dataclass
class EvalDataBundle:
    schema: FeatureSchema
    preprocess_stats: dict[str, Any]
    valid_loader: torch.utils.data.DataLoader
    artifact_dir: Path
    data_mode: str


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def model_name_from_config(config: dict[str, Any]) -> str:
    model_config = config.get("model", {})
    return str(model_config.get("name") or model_config.get("backbone") or "mlp")


def load_eval_config(checkpoint: dict[str, Any], config_paths: list[str] | None) -> dict[str, Any]:
    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, dict):
        raise ValueError("Checkpoint does not contain a saved config; pass the full matching --config set.")

    config = deepcopy(checkpoint_config)
    if config_paths:
        config = deep_update(config, load_config(config_paths))
    return config


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any]):
    scheduler_name = str(config["train"]["scheduler"])
    if scheduler_name == "none":
        return None
    if scheduler_name == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=1,
            factor=0.5,
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def prepare_training_data(
    config: dict[str, Any],
    rebuild_encoded: bool = False,
    allow_raw_in_memory: bool = False,
) -> TrainingDataBundle:
    data_mode = str(config["data"].get("data_mode", "raw"))
    raw_data_path = config["paths"]["raw_data_path"]
    artifact_dir = ensure_dir(config["paths"]["artifact_dir"])
    processed_dir = ensure_dir(config["paths"]["processed_dir"])
    checkpoint_dir = ensure_dir(config["paths"]["checkpoint_dir"])
    report_dir = ensure_dir(config["paths"]["report_dir"])

    schema = build_feature_schema(pq.ParquetFile(raw_data_path).schema_arrow, config)
    schema.save(artifact_dir / "feature_schema.json")

    label_col = config["data"]["label_col"]
    label_values = collect_columns_to_numpy(
        raw_data_path,
        [label_col],
        batch_rows=int(config["data"].get("scan_batch_rows", 50_000)),
    )[label_col].tolist()
    label_mapping = infer_binary_label_mapping(label_values)
    config["data"]["label_mapping"] = {str(key): value for key, value in label_mapping.items()}

    if data_mode == "raw":
        train_loader, valid_loader, split_meta, preprocess_stats = _prepare_raw_training_data(
            raw_data_path=raw_data_path,
            schema=schema,
            config=config,
            artifact_dir=artifact_dir,
            label_col=label_col,
            label_mapping=label_mapping,
            allow_raw_in_memory=allow_raw_in_memory,
        )
    elif data_mode == "encoded":
        train_loader, valid_loader, split_meta, preprocess_stats = _prepare_encoded_training_data(
            raw_data_path=raw_data_path,
            schema=schema,
            config=config,
            artifact_dir=artifact_dir,
            processed_dir=processed_dir,
            label_col=label_col,
            label_mapping=label_mapping,
            rebuild_encoded=rebuild_encoded,
        )
    else:
        raise ValueError(f"Unsupported data mode: {data_mode}")

    return TrainingDataBundle(
        schema=schema,
        preprocess_stats=preprocess_stats,
        split_meta=split_meta,
        label_mapping=label_mapping,
        train_loader=train_loader,
        valid_loader=valid_loader,
        artifact_dir=artifact_dir,
        checkpoint_dir=checkpoint_dir,
        report_dir=report_dir,
        data_mode=data_mode,
    )


def prepare_eval_data(
    config: dict[str, Any],
    checkpoint: dict[str, Any],
    data_mode_override: str | None = None,
    allow_raw_in_memory: bool = False,
) -> EvalDataBundle:
    artifact_dir = Path(checkpoint.get("artifact_dir") or config["paths"]["artifact_dir"])
    data_mode = str(data_mode_override or checkpoint.get("data_mode") or config["data"].get("data_mode", "raw"))
    raw_data_path = config["paths"]["raw_data_path"]
    schema = _load_schema_for_eval(artifact_dir=artifact_dir, raw_data_path=raw_data_path, config=config)
    label_col = config["data"]["label_col"]
    label_mapping = _load_label_mapping(checkpoint, artifact_dir)

    preprocessor = Preprocessor.load_from_artifacts(schema, config, artifact_dir)
    preprocess_stats = preprocessor.stats_dict()

    if data_mode == "encoded":
        encoded_manifest = load_encoded_manifest(artifact_dir / "encoded_manifest.json")
        valid_loader = build_data_loader(
            data_mode="encoded",
            config=config,
            stage="valid",
            encoded_manifest=encoded_manifest,
            shuffle=False,
        )
    elif data_mode == "raw":
        validate_raw_in_memory_mode(raw_data_path, config, allow_raw_in_memory=allow_raw_in_memory)
        table = pq.read_table(raw_data_path)
        df = apply_label_mapping(table.to_pandas(), label_col, label_mapping)
        _, valid_df, split_meta = time_split(df, schema, config)
        valid_loader = build_data_loader(
            data_mode="raw",
            config=config,
            stage="valid",
            encoded_samples=preprocessor.transform(valid_df, time_col=split_meta["selected_time_col"]),
            shuffle=False,
        )
    else:
        raise ValueError(f"Unsupported data mode: {data_mode}")

    return EvalDataBundle(
        schema=schema,
        preprocess_stats=preprocess_stats,
        valid_loader=valid_loader,
        artifact_dir=artifact_dir,
        data_mode=data_mode,
    )


def validate_raw_in_memory_mode(
    raw_data_path: str | Path,
    config: dict[str, Any],
    allow_raw_in_memory: bool = False,
) -> int:
    raw_rows = count_rows(raw_data_path)
    max_rows = int(config["data"].get("raw_in_memory_max_rows", DEFAULT_RAW_IN_MEMORY_MAX_ROWS))
    if allow_raw_in_memory or raw_rows <= max_rows:
        return raw_rows

    raise ValueError(
        "raw data_mode reads the full parquet file into pandas and is reserved for "
        "demo/smoke/debug runs. "
        f"{raw_data_path} has {raw_rows} rows, which exceeds "
        f"data.raw_in_memory_max_rows={max_rows}. "
        "Use --data-mode encoded for regular training, or pass "
        "--allow-raw-in-memory for an intentional debug run."
    )


def _prepare_raw_training_data(
    raw_data_path: str | Path,
    schema: FeatureSchema,
    config: dict[str, Any],
    artifact_dir: Path,
    label_col: str,
    label_mapping: dict[int, int],
    allow_raw_in_memory: bool,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, dict[str, Any], dict[str, Any]]:
    validate_raw_in_memory_mode(raw_data_path, config, allow_raw_in_memory=allow_raw_in_memory)
    table = pq.read_table(raw_data_path)
    df = apply_label_mapping(table.to_pandas(), label_col, label_mapping)
    train_df, valid_df, split_meta = time_split(df, schema, config)
    split_meta["label_mapping"] = {str(key): value for key, value in label_mapping.items()}
    save_json(split_meta, artifact_dir / "split_meta.json")

    preprocessor = Preprocessor(schema=schema, config=config)
    preprocessor.fit(train_df)
    preprocessor.save_artifacts(artifact_dir)
    preprocess_stats = preprocessor.stats_dict()
    train_loader = build_data_loader(
        data_mode="raw",
        config=config,
        stage="train",
        encoded_samples=preprocessor.transform(train_df, time_col=split_meta["selected_time_col"]),
        shuffle=True,
    )
    valid_loader = build_data_loader(
        data_mode="raw",
        config=config,
        stage="valid",
        encoded_samples=preprocessor.transform(valid_df, time_col=split_meta["selected_time_col"]),
        shuffle=False,
    )
    return train_loader, valid_loader, split_meta, preprocess_stats


def _prepare_encoded_training_data(
    raw_data_path: str | Path,
    schema: FeatureSchema,
    config: dict[str, Any],
    artifact_dir: Path,
    processed_dir: Path,
    label_col: str,
    label_mapping: dict[int, int],
    rebuild_encoded: bool,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, dict[str, Any], dict[str, Any]]:
    split_meta = build_split_manifest(raw_data_path, schema, config, artifact_dir)
    split_meta["label_mapping"] = {str(key): value for key, value in label_mapping.items()}
    save_json(split_meta, artifact_dir / "split_meta.json")

    stage_by_row = np.load(split_meta["stage_by_row_path"], mmap_mode="r")
    preprocessor = Preprocessor(schema=schema, config=config)
    feature_columns = [column.name for column in schema.columns]
    train_batches = iter_stage_dataframes(
        path=raw_data_path,
        columns=feature_columns,
        stage_by_row=stage_by_row,
        stage_code=split_meta["stage_codes"]["train"],
        batch_rows=int(config["data"].get("scan_batch_rows", 50_000)),
        label_col=label_col,
        label_mapping=label_mapping,
    )
    preprocessor.fit_streaming(train_batches)
    preprocessor.save_artifacts(artifact_dir)
    preprocess_stats = preprocessor.stats_dict()

    encoded_manifest_path = artifact_dir / "encoded_manifest.json"
    expected_signature = build_encoded_signature(schema, preprocess_stats, split_meta, config)
    should_rebuild = rebuild_encoded or not encoded_manifest_path.exists()
    if not should_rebuild:
        existing_manifest = load_encoded_manifest(encoded_manifest_path)
        should_rebuild = not encoded_manifest_is_compatible(existing_manifest, expected_signature)

    if should_rebuild:
        encoded_manifest = build_encoded_shards(
            raw_data_path=raw_data_path,
            schema=schema,
            split_manifest=split_meta,
            preprocessor=preprocessor,
            config=config,
            out_dir=processed_dir,
            artifact_dir=artifact_dir,
        )
        save_json(encoded_manifest, encoded_manifest_path)
    else:
        encoded_manifest = load_encoded_manifest(encoded_manifest_path)

    train_loader = build_data_loader(
        data_mode="encoded",
        config=config,
        stage="train",
        encoded_manifest=encoded_manifest,
        shuffle=True,
    )
    valid_loader = build_data_loader(
        data_mode="encoded",
        config=config,
        stage="valid",
        encoded_manifest=encoded_manifest,
        shuffle=False,
    )
    return train_loader, valid_loader, split_meta, preprocess_stats


def _load_schema_for_eval(
    artifact_dir: Path,
    raw_data_path: str | Path,
    config: dict[str, Any],
) -> FeatureSchema:
    schema_path = artifact_dir / "feature_schema.json"
    if schema_path.exists():
        return FeatureSchema.load(schema_path)
    return build_feature_schema(pq.ParquetFile(raw_data_path).schema_arrow, config)


def _load_label_mapping(checkpoint: dict[str, Any], artifact_dir: Path) -> dict[int, int]:
    checkpoint_mapping = checkpoint.get("config", {}).get("data", {}).get("label_mapping", {})
    label_mapping = {int(key): int(value) for key, value in checkpoint_mapping.items()}
    if label_mapping:
        return label_mapping

    saved_split_meta = load_json(artifact_dir / "split_meta.json")
    return {int(key): int(value) for key, value in saved_split_meta.get("label_mapping", {}).items()}
