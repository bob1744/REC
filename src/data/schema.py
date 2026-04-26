from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa

from src.utils.io import load_json, save_json


@dataclass
class FeatureColumn:
    name: str
    role: str
    group: str
    dtype: str
    is_sequence: bool
    paired_feature_id: int | None = None


@dataclass
class FeatureSchema:
    columns: list[FeatureColumn]
    label_col: str
    time_cols: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_col": self.label_col,
            "time_cols": self.time_cols,
            "columns": [asdict(column) for column in self.columns],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureSchema":
        return cls(
            columns=[FeatureColumn(**column) for column in payload["columns"]],
            label_col=payload["label_col"],
            time_cols=payload["time_cols"],
        )

    @classmethod
    def load(cls, path: str | Path) -> "FeatureSchema":
        return cls.from_dict(load_json(path))

    def save(self, path: str | Path) -> None:
        save_json(self.to_dict(), path)

    def by_role(self, role: str) -> list[FeatureColumn]:
        return [column for column in self.columns if column.role == role]

    def by_group(self, group: str) -> list[FeatureColumn]:
        return [column for column in self.columns if column.group == group]

    @property
    def feature_columns(self) -> list[FeatureColumn]:
        return self.by_role("feature")


def build_feature_schema(arrow_schema: pa.Schema, config: dict[str, Any]) -> FeatureSchema:
    label_col = config["data"]["label_col"]
    time_cols = [config["data"]["label_time_col"], config["data"]["timestamp_col"]]

    dense_fids = {
        _extract_trailing_number(field.name)
        for field in arrow_schema
        if field.name.startswith("user_dense_feats_")
    }

    columns: list[FeatureColumn] = []
    for field in arrow_schema:
        role, group = infer_role_and_group(field.name, field.type, label_col, time_cols)
        columns.append(
            FeatureColumn(
                name=field.name,
                role=role,
                group=group,
                dtype=str(field.type),
                is_sequence=is_list_type(field.type),
                paired_feature_id=_build_pair_id(field.name, dense_fids),
            )
        )

    return FeatureSchema(columns=columns, label_col=label_col, time_cols=time_cols)


def infer_role_and_group(
    name: str,
    arrow_type: pa.DataType,
    label_col: str,
    time_cols: list[str],
) -> tuple[str, str]:
    if name == label_col:
        return "label", "label"
    if name in time_cols:
        return "time", "time"

    if name in {"user_id", "item_id"} or name.endswith("_id"):
        return "feature", "id"
    if name.startswith("user_dense_feats_"):
        return "feature", "user_dense"
    if name.startswith("user_int_feats_"):
        return "feature", "user_list" if is_list_type(arrow_type) else "user_scalar"
    if name.startswith("item_int_feats_"):
        return "feature", "item_list" if is_list_type(arrow_type) else "item_scalar"
    if name.startswith("domain_") and "_seq_" in name:
        return "feature", "domain_seq"

    if is_list_type(arrow_type):
        return "feature", "generic_list"
    return "feature", "generic_scalar"


def is_list_type(arrow_type: pa.DataType) -> bool:
    return pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type)


def _extract_trailing_number(name: str) -> int | None:
    if "_" not in name:
        return None
    suffix = name.rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdigit() else None


def _build_pair_id(name: str, dense_fids: set[int | None]) -> int | None:
    if not name.startswith("user_int_feats_"):
        return None
    fid = _extract_trailing_number(name)
    if fid is not None and fid in dense_fids:
        return fid
    return None
