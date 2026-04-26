from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .encoders import DenseFeatureEncoder, ListFeatureEncoder, ScalarFeatureEncoder
from .features import (
    DomainEventTokens,
    EncodedFeatureBundle,
    FeatureBatch,
    PairedFeatureTokens,
    SequenceFeatureTokens,
    sequence_domain,
)
from .pooling import MaskedMeanPooling


class FeatureEncoderHub(nn.Module):
    def __init__(
        self,
        preprocess_stats: dict[str, Any],
        embedding_dim: int,
        dropout: float,
        paired_token_fusion_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.scalar_feature_names = list(preprocess_stats.get("scalar_feature_names", []))
        self.list_feature_names = list(preprocess_stats.get("list_feature_names", []))
        self.sequence_feature_names = list(preprocess_stats.get("sequence_feature_names", []))
        self.dense_feature_names = list(preprocess_stats.get("dense_feature_names", []))
        self.paired_feature_groups = [
            dict(group)
            for group in preprocess_stats.get("paired_feature_groups", [])
            if group.get("id_feature_name") and group.get("side_feature_name")
        ]
        paired_config = dict(paired_token_fusion_config or {})
        self.paired_token_fusion_enabled = bool(paired_config.get("enabled", False))
        self.paired_token_fusion = str(paired_config.get("fusion", "concat_linear"))
        if self.paired_token_fusion_enabled and self.paired_token_fusion != "concat_linear":
            raise ValueError(f"Unsupported paired token fusion: {self.paired_token_fusion}")

        scalar_vocab_sizes = preprocess_stats.get("scalar_vocab_sizes", {})
        list_vocab_sizes = preprocess_stats.get("list_vocab_sizes", {})
        dense_feature_dims = preprocess_stats.get("dense_feature_dims", {})

        self.scalar_encoder = ScalarFeatureEncoder(scalar_vocab_sizes, embedding_dim) if scalar_vocab_sizes else None
        self.list_encoder = ListFeatureEncoder(list_vocab_sizes, embedding_dim) if list_vocab_sizes else None
        self.dense_encoder = DenseFeatureEncoder(dense_feature_dims, embedding_dim, dropout) if dense_feature_dims else None
        self.pooling = MaskedMeanPooling()
        self.sequence_features_by_domain = self._group_sequence_features_by_domain(self.sequence_feature_names)
        self.domain_event_fusions = nn.ModuleDict(
            {
                domain: nn.Sequential(
                    nn.LayerNorm(len(feature_names) * embedding_dim),
                    nn.Linear(len(feature_names) * embedding_dim, embedding_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                for domain, feature_names in self.sequence_features_by_domain.items()
            }
        )
        self.paired_feature_fusions = nn.ModuleDict(
            {
                group["id_feature_name"]: nn.Sequential(
                    nn.LayerNorm(embedding_dim + 1),
                    nn.Linear(embedding_dim + 1, embedding_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                for group in self.paired_feature_groups
                if self.paired_token_fusion_enabled
            }
        )

        self.flat_feature_names = (
            self.scalar_feature_names
            + self.list_feature_names
            + self.sequence_feature_names
            + self.dense_feature_names
        )
        self.flat_dim = len(self.flat_feature_names) * embedding_dim
        if self.flat_dim == 0:
            raise ValueError("No model features were detected. Please inspect the schema and preprocess stats.")

    def forward(self, batch: dict[str, Any] | FeatureBatch) -> EncodedFeatureBundle:
        feature_batch = FeatureBatch.from_legacy(batch, sequence_feature_names=self.sequence_feature_names)
        batch_size, device = self._infer_batch_size_and_device(feature_batch)
        zero = torch.zeros(batch_size, self.embedding_dim, device=device)

        scalar_embeddings = (
            self.scalar_encoder.encode_dict(feature_batch.scalar) if self.scalar_encoder is not None else {}
        )
        list_inputs = {**feature_batch.list, **feature_batch.sequence}
        list_masks = {**feature_batch.list_mask, **feature_batch.sequence_mask}
        list_token_embeddings = (
            self.list_encoder.encode_token_dict(list_inputs) if self.list_encoder is not None else {}
        )
        pooled_list_embeddings = {
            name: self.pooling(tokens, list_masks[name])
            for name, tokens in list_token_embeddings.items()
        }
        dense_embeddings = (
            self.dense_encoder.encode_dict(feature_batch.dense) if self.dense_encoder is not None else {}
        )

        flat_vectors: list[torch.Tensor] = []
        for name in self.scalar_feature_names:
            flat_vectors.append(scalar_embeddings.get(name, zero))
        for name in self.list_feature_names:
            flat_vectors.append(pooled_list_embeddings.get(name, zero))
        for name in self.sequence_feature_names:
            flat_vectors.append(pooled_list_embeddings.get(name, zero))
        for name in self.dense_feature_names:
            flat_vectors.append(dense_embeddings.get(name, zero))
        flat = torch.cat(flat_vectors, dim=-1)

        ns_vectors: list[torch.Tensor] = []
        ns_names: list[str] = []
        for name in self.scalar_feature_names:
            if name in scalar_embeddings:
                ns_vectors.append(scalar_embeddings[name])
                ns_names.append(name)
        for name in self.list_feature_names:
            if name in pooled_list_embeddings:
                ns_vectors.append(pooled_list_embeddings[name])
                ns_names.append(name)
        for name in self.dense_feature_names:
            if name in dense_embeddings:
                ns_vectors.append(dense_embeddings[name])
                ns_names.append(name)
        ns_tokens = self._stack_or_empty(ns_vectors, batch_size, device)

        dense_vectors = [dense_embeddings[name] for name in self.dense_feature_names if name in dense_embeddings]
        dense_tokens = self._stack_or_empty(dense_vectors, batch_size, device)

        sequence_tokens = {
            name: SequenceFeatureTokens(
                name=name,
                domain=sequence_domain(name),
                tokens=list_token_embeddings[name],
                mask=list_masks[name],
            )
            for name in self.sequence_feature_names
            if name in list_token_embeddings
        }
        domain_event_tokens = self._build_domain_event_tokens(
            list_token_embeddings=list_token_embeddings,
            list_masks=list_masks,
            batch_size=batch_size,
            device=device,
        )
        paired_tokens = self._build_paired_tokens(
            list_token_embeddings=list_token_embeddings,
            list_masks=list_masks,
            dense_features=feature_batch.dense,
            batch_size=batch_size,
            device=device,
        )

        target_vectors: list[torch.Tensor] = []
        target_names: list[str] = []
        for name in self.scalar_feature_names:
            if self._is_item_feature(name) and name in scalar_embeddings:
                target_vectors.append(scalar_embeddings[name])
                target_names.append(name)
        for name in self.list_feature_names:
            if self._is_item_feature(name) and name in pooled_list_embeddings:
                target_vectors.append(pooled_list_embeddings[name])
                target_names.append(name)
        for name in self.dense_feature_names:
            if self._is_item_feature(name) and name in dense_embeddings:
                target_vectors.append(dense_embeddings[name])
                target_names.append(name)
        target_token = torch.stack(target_vectors, dim=1).mean(dim=1) if target_vectors else zero

        return EncodedFeatureBundle(
            flat=flat,
            ns_tokens=ns_tokens,
            sequence_tokens=sequence_tokens,
            domain_event_tokens=domain_event_tokens,
            paired_tokens=paired_tokens,
            target_token=target_token,
            dense_tokens=dense_tokens,
            feature_meta={
                "flat_feature_names": list(self.flat_feature_names),
                "ns_token_names": ns_names,
                "dense_token_names": [name for name in self.dense_feature_names if name in dense_embeddings],
                "sequence_feature_names": list(sequence_tokens),
                "domain_event_feature_names": {
                    domain: list(feature_names)
                    for domain, feature_names in self.sequence_features_by_domain.items()
                    if domain in domain_event_tokens
                },
                "paired_feature_names": {
                    name: {
                        "id_feature_name": paired.id_feature_name,
                        "side_feature_name": paired.side_feature_name,
                    }
                    for name, paired in paired_tokens.items()
                },
                "target_feature_names": target_names,
            },
        )

    @staticmethod
    def _is_item_feature(name: str) -> bool:
        return name == "item_id" or name.startswith("item_")

    def _infer_batch_size_and_device(self, batch: FeatureBatch) -> tuple[int, torch.device]:
        for group in (batch.scalar, batch.list, batch.sequence, batch.dense):
            for tensor in group.values():
                return int(tensor.shape[0]), tensor.device
        if batch.label is not None:
            return int(batch.label.shape[0]), batch.label.device
        raise ValueError("Cannot infer batch size from an empty batch.")

    def _stack_or_empty(
        self,
        vectors: list[torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if vectors:
            return torch.stack(vectors, dim=1)
        return torch.zeros(batch_size, 0, self.embedding_dim, device=device)

    @staticmethod
    def _group_sequence_features_by_domain(feature_names: list[str]) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for name in feature_names:
            grouped.setdefault(sequence_domain(name), []).append(name)
        return grouped

    def _build_domain_event_tokens(
        self,
        list_token_embeddings: dict[str, torch.Tensor],
        list_masks: dict[str, torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> dict[str, DomainEventTokens]:
        output: dict[str, DomainEventTokens] = {}
        for domain, feature_names in self.sequence_features_by_domain.items():
            available_lengths = [
                int(list_token_embeddings[name].shape[1])
                for name in feature_names
                if name in list_token_embeddings
            ]
            if not available_lengths:
                continue
            target_len = max(available_lengths)
            aligned_tokens: list[torch.Tensor] = []
            aligned_masks: list[torch.Tensor] = []
            for name in feature_names:
                if name in list_token_embeddings:
                    tokens, mask = self._align_sequence_length(
                        tokens=list_token_embeddings[name],
                        mask=list_masks[name],
                        target_len=target_len,
                    )
                else:
                    tokens = torch.zeros(batch_size, target_len, self.embedding_dim, device=device)
                    mask = torch.zeros(batch_size, target_len, dtype=torch.bool, device=device)
                aligned_tokens.append(tokens)
                aligned_masks.append(mask)

            event_mask = torch.stack(aligned_masks, dim=0).any(dim=0)
            fused = self.domain_event_fusions[domain](torch.cat(aligned_tokens, dim=-1))
            fused = fused * event_mask.unsqueeze(-1).float()
            output[domain] = DomainEventTokens(
                domain=domain,
                feature_names=list(feature_names),
                tokens=fused,
                mask=event_mask,
            )
        return output

    def _build_paired_tokens(
        self,
        list_token_embeddings: dict[str, torch.Tensor],
        list_masks: dict[str, torch.Tensor],
        dense_features: dict[str, torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> dict[str, PairedFeatureTokens]:
        if not self.paired_token_fusion_enabled:
            return {}

        output: dict[str, PairedFeatureTokens] = {}
        for group in self.paired_feature_groups:
            id_feature_name = str(group["id_feature_name"])
            side_feature_name = str(group["side_feature_name"])
            if id_feature_name not in list_token_embeddings or side_feature_name not in dense_features:
                continue

            id_tokens = list_token_embeddings[id_feature_name]
            mask = list_masks[id_feature_name]
            side_values = self._align_side_values(
                values=dense_features[side_feature_name],
                target_len=int(id_tokens.shape[1]),
                batch_size=batch_size,
                device=device,
            )
            fused = self.paired_feature_fusions[id_feature_name](torch.cat([id_tokens, side_values], dim=-1))
            fused = fused * mask.unsqueeze(-1).float()
            output[id_feature_name] = PairedFeatureTokens(
                name=id_feature_name,
                id_feature_name=id_feature_name,
                side_feature_name=side_feature_name,
                tokens=fused,
                mask=mask,
            )
        return output

    def _align_sequence_length(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        target_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        current_len = int(tokens.shape[1])
        if current_len == target_len:
            return tokens, mask
        if current_len > target_len:
            return tokens[:, :target_len, :], mask[:, :target_len]

        pad_len = target_len - current_len
        token_padding = torch.zeros(
            tokens.shape[0],
            pad_len,
            tokens.shape[2],
            device=tokens.device,
            dtype=tokens.dtype,
        )
        mask_padding = torch.zeros(
            mask.shape[0],
            pad_len,
            device=mask.device,
            dtype=mask.dtype,
        )
        return torch.cat([tokens, token_padding], dim=1), torch.cat([mask, mask_padding], dim=1)

    def _align_side_values(
        self,
        values: torch.Tensor,
        target_len: int,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if values.ndim == 1:
            values = values.unsqueeze(-1)
        values = values.to(device=device, dtype=torch.float32)
        current_len = int(values.shape[1])
        if current_len > target_len:
            values = values[:, :target_len]
        elif current_len < target_len:
            pad_len = target_len - current_len
            padding = torch.zeros(batch_size, pad_len, device=device, dtype=values.dtype)
            values = torch.cat([values, padding], dim=1)
        return values.unsqueeze(-1)
