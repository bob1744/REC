from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def looks_like_sequence_feature(name: str) -> bool:
    return name.startswith("domain_") and "_seq_" in name


def sequence_domain(name: str) -> str:
    if "_seq_" in name:
        return name.split("_seq_", 1)[0]
    return "sequence"


@dataclass
class FeatureBatch:
    scalar: dict[str, torch.Tensor]
    list: dict[str, torch.Tensor]
    list_mask: dict[str, torch.Tensor]
    sequence: dict[str, torch.Tensor]
    sequence_mask: dict[str, torch.Tensor]
    dense: dict[str, torch.Tensor]
    meta: dict[str, Any]
    label: torch.Tensor | None = None

    @classmethod
    def from_legacy(
        cls,
        batch: dict[str, Any] | "FeatureBatch",
        sequence_feature_names: list[str] | set[str] | None = None,
    ) -> "FeatureBatch":
        if isinstance(batch, FeatureBatch):
            if sequence_feature_names is None:
                return batch
            batch = batch.as_legacy_dict()

        explicit_sequence_names = set(sequence_feature_names or [])
        list_features: dict[str, torch.Tensor] = {}
        list_masks: dict[str, torch.Tensor] = {}
        sequence_features: dict[str, torch.Tensor] = {}
        sequence_masks: dict[str, torch.Tensor] = {}

        for name, tensor in batch.get("list_int", {}).items():
            is_sequence = name in explicit_sequence_names or (
                not explicit_sequence_names and looks_like_sequence_feature(name)
            )
            if is_sequence:
                sequence_features[name] = tensor
                sequence_masks[name] = batch.get("list_mask", {})[name]
            else:
                list_features[name] = tensor
                list_masks[name] = batch.get("list_mask", {})[name]

        return cls(
            scalar=dict(batch.get("scalar_int", {})),
            list=list_features,
            list_mask=list_masks,
            sequence=sequence_features,
            sequence_mask=sequence_masks,
            dense=dict(batch.get("dense_list", {})),
            meta=dict(batch.get("meta", {})),
            label=batch.get("label"),
        )

    def to(self, device: torch.device) -> "FeatureBatch":
        return FeatureBatch(
            scalar={name: tensor.to(device) for name, tensor in self.scalar.items()},
            list={name: tensor.to(device) for name, tensor in self.list.items()},
            list_mask={name: tensor.to(device) for name, tensor in self.list_mask.items()},
            sequence={name: tensor.to(device) for name, tensor in self.sequence.items()},
            sequence_mask={name: tensor.to(device) for name, tensor in self.sequence_mask.items()},
            dense={name: tensor.to(device) for name, tensor in self.dense.items()},
            meta=self.meta,
            label=self.label.to(device) if self.label is not None else None,
        )

    def as_legacy_dict(self) -> dict[str, Any]:
        list_int = {**self.list, **self.sequence}
        list_mask = {**self.list_mask, **self.sequence_mask}
        return {
            "scalar_int": self.scalar,
            "list_int": list_int,
            "list_mask": list_mask,
            "dense_list": self.dense,
            "meta": self.meta,
            "label": self.label,
        }

    def __getitem__(self, key: str) -> Any:
        if key == "scalar_int":
            return self.scalar
        if key == "list_int":
            return {**self.list, **self.sequence}
        if key == "list_mask":
            return {**self.list_mask, **self.sequence_mask}
        if key == "dense_list":
            return self.dense
        if key == "meta":
            return self.meta
        if key == "label":
            return self.label
        raise KeyError(key)


@dataclass
class SequenceFeatureTokens:
    name: str
    domain: str
    tokens: torch.Tensor
    mask: torch.Tensor


@dataclass
class DomainEventTokens:
    domain: str
    feature_names: list[str]
    tokens: torch.Tensor
    mask: torch.Tensor


@dataclass
class PairedFeatureTokens:
    name: str
    id_feature_name: str
    side_feature_name: str
    tokens: torch.Tensor
    mask: torch.Tensor


@dataclass
class EncodedFeatureBundle:
    flat: torch.Tensor
    ns_tokens: torch.Tensor
    sequence_tokens: dict[str, SequenceFeatureTokens]
    domain_event_tokens: dict[str, DomainEventTokens]
    paired_tokens: dict[str, PairedFeatureTokens]
    target_token: torch.Tensor
    dense_tokens: torch.Tensor
    feature_meta: dict[str, Any]
