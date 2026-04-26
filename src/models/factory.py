from __future__ import annotations

from typing import Any

from torch import nn

from src.data.schema import FeatureSchema
from src.utils.registry import Registry

MODEL_REGISTRY = Registry()


def register_model(name: str):
    return MODEL_REGISTRY.register(name)


def resolve_model_name(config: dict[str, Any]) -> str:
    model_config = config.get("model", {})
    return str(model_config.get("name") or model_config.get("backbone") or "mlp")


def build_model(schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> nn.Module:
    from . import rankers  # noqa: F401

    model_name = resolve_model_name(config)
    builder = MODEL_REGISTRY.get(model_name)
    return builder(schema=schema, preprocess_stats=preprocess_stats, config=config)
