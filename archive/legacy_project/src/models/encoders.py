from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .features import FeatureBatch
from .pooling import MaskedMeanPooling


class ScalarFeatureEncoder(nn.Module):
    def __init__(self, vocab_sizes: dict[str, int], embedding_dim: int) -> None:
        super().__init__()
        self.feature_names = sorted(vocab_sizes)
        self.embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(num_embeddings=size, embedding_dim=embedding_dim, padding_idx=0)
                for name, size in vocab_sizes.items()
            }
        )

    def forward(self, features: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        return [self.embeddings[name](features[name]) for name in self.feature_names]

    def encode_dict(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: self.embeddings[name](features[name]) for name in self.feature_names if name in features}


class ListFeatureEncoder(nn.Module):
    def __init__(self, vocab_sizes: dict[str, int], embedding_dim: int) -> None:
        super().__init__()
        self.feature_names = sorted(vocab_sizes)
        self.embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(num_embeddings=size, embedding_dim=embedding_dim, padding_idx=0)
                for name, size in vocab_sizes.items()
            }
        )
        self.pooling = MaskedMeanPooling()

    def forward(
        self,
        features: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
    ) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for name in self.feature_names:
            embedded = self.embeddings[name](features[name])
            outputs.append(self.pooling(embedded, masks[name]))
        return outputs

    def encode_token_dict(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: self.embeddings[name](features[name]) for name in self.feature_names if name in features}

    def encode_pooled_dict(
        self,
        features: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = {}
        for name in self.feature_names:
            if name not in features:
                continue
            embedded = self.embeddings[name](features[name])
            outputs[name] = self.pooling(embedded, masks[name])
        return outputs


class DenseFeatureEncoder(nn.Module):
    def __init__(self, dense_dims: dict[str, int], embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.dense_dims = dict(dense_dims)
        self.feature_names = sorted(dense_dims)
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, embedding_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                for name, dim in dense_dims.items()
            }
        )

    def forward(self, features: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        return [self.projections[name](self._align_dim(name, features[name])) for name in self.feature_names]

    def encode_dict(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            name: self.projections[name](self._align_dim(name, features[name]))
            for name in self.feature_names
            if name in features
        }

    def _align_dim(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(-1)
        target_dim = int(self.dense_dims[name])
        current_dim = int(tensor.shape[1])
        if current_dim == target_dim:
            return tensor
        if current_dim > target_dim:
            return tensor[:, :target_dim]
        padding = torch.zeros(
            tensor.shape[0],
            target_dim - current_dim,
            device=tensor.device,
            dtype=tensor.dtype,
        )
        return torch.cat([tensor, padding], dim=1)


def move_batch_to_device(batch: dict[str, Any] | FeatureBatch, device: torch.device) -> FeatureBatch:
    if isinstance(batch, FeatureBatch):
        return batch.to(device)

    moved = {"scalar_int": {}, "list_int": {}, "list_mask": {}, "dense_list": {}, "meta": batch["meta"]}
    for group in ("scalar_int", "list_int", "list_mask", "dense_list"):
        for feature_name, tensor in batch[group].items():
            moved[group][feature_name] = tensor.to(device)
    moved["label"] = batch["label"].to(device)
    return FeatureBatch.from_legacy(moved)
