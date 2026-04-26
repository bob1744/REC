from __future__ import annotations

import math

import torch
from torch import nn

from .features import DomainEventTokens


class LongerLiteEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        domains: list[str],
        num_global_tokens: int = 2,
        token_merge_factor: int = 4,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_hidden_dim: int | None = None,
        max_sequence_len: int = 1000,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"LONGER-lite requires embedding_dim % num_heads == 0, got {embedding_dim} and {num_heads}."
            )
        if num_global_tokens < 1:
            raise ValueError("LONGER-lite requires at least one global token.")
        if token_merge_factor < 1:
            raise ValueError("token_merge_factor must be >= 1.")

        self.embedding_dim = embedding_dim
        self.domains = list(domains)
        self.num_global_tokens = num_global_tokens
        self.token_merge_factor = token_merge_factor
        self.max_sequence_len = max_sequence_len

        self.global_tokens = nn.Parameter(torch.empty(num_global_tokens, embedding_dim))
        nn.init.normal_(self.global_tokens, std=0.02)
        self.target_projection = nn.Linear(embedding_dim, embedding_dim)
        self.domain_embedding = nn.Embedding(max(1, len(self.domains)), embedding_dim)
        self.position_embedding = nn.Embedding(max_sequence_len, embedding_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(embedding_dim)
        self.cross_dropout = nn.Dropout(dropout)

        ff_dim = int(ffn_hidden_dim or embedding_dim * 4)
        if num_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.global_interaction = nn.TransformerEncoder(layer, num_layers=num_layers)
        else:
            self.global_interaction = nn.Identity()
        self.output_norm = nn.LayerNorm(embedding_dim)

    @property
    def output_num_tokens(self) -> int:
        return len(self.domains) * self.num_global_tokens

    def forward(
        self,
        domain_event_tokens: dict[str, DomainEventTokens],
        target_token: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, device = target_token.shape[0], target_token.device
        if not self.domains:
            return target_token.new_zeros(batch_size, 0, self.embedding_dim)

        domain_outputs: list[torch.Tensor] = []
        projected_target = self.target_projection(target_token)
        for domain_index, domain in enumerate(self.domains):
            event_group = domain_event_tokens.get(domain)
            if event_group is None:
                sequence = target_token.new_zeros(batch_size, 1, self.embedding_dim)
                mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
            else:
                sequence = event_group.tokens
                mask = event_group.mask

            sequence = self._add_domain_and_position(sequence, domain_index)
            sequence = sequence * mask.unsqueeze(-1).float()
            merged_sequence, merged_mask = self._token_merge(sequence, mask)
            merged_sequence, merged_mask = self._ensure_attendable(merged_sequence, merged_mask)

            domain_bias = self.domain_embedding.weight[domain_index].view(1, 1, -1)
            global_query = (
                self.global_tokens.unsqueeze(0).expand(batch_size, -1, -1)
                + projected_target.unsqueeze(1)
                + domain_bias
            )
            attended, _ = self.cross_attention(
                query=global_query,
                key=merged_sequence,
                value=merged_sequence,
                key_padding_mask=~merged_mask,
                need_weights=False,
            )
            domain_global = self.cross_norm(global_query + self.cross_dropout(attended))
            domain_outputs.append(domain_global)

        longer_tokens = torch.cat(domain_outputs, dim=1)
        longer_tokens = self.global_interaction(longer_tokens)
        return self.output_norm(longer_tokens)

    def _add_domain_and_position(self, sequence: torch.Tensor, domain_index: int) -> torch.Tensor:
        seq_len = int(sequence.shape[1])
        position_ids = torch.arange(seq_len, device=sequence.device).clamp_max(self.max_sequence_len - 1)
        position_bias = self.position_embedding(position_ids).unsqueeze(0)
        domain_bias = self.domain_embedding.weight[domain_index].view(1, 1, -1)
        return sequence + position_bias + domain_bias

    def _token_merge(self, sequence: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, dim = sequence.shape
        merge_factor = self.token_merge_factor
        merged_len = math.ceil(seq_len / merge_factor)
        padded_len = merged_len * merge_factor
        if padded_len > seq_len:
            pad_len = padded_len - seq_len
            sequence_padding = sequence.new_zeros(batch_size, pad_len, dim)
            mask_padding = torch.zeros(batch_size, pad_len, dtype=torch.bool, device=mask.device)
            sequence = torch.cat([sequence, sequence_padding], dim=1)
            mask = torch.cat([mask, mask_padding], dim=1)

        sequence = sequence.view(batch_size, merged_len, merge_factor, dim)
        mask = mask.view(batch_size, merged_len, merge_factor)
        mask_float = mask.unsqueeze(-1).float()
        merged = (sequence * mask_float).sum(dim=2)
        denom = mask_float.sum(dim=2).clamp_min(1.0)
        merged = merged / denom
        merged_mask = mask.any(dim=2)
        return merged, merged_mask

    def _ensure_attendable(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        empty_rows = ~mask.any(dim=1)
        if empty_rows.any():
            sequence = sequence.clone()
            mask = mask.clone()
            sequence[empty_rows, 0, :] = 0.0
            mask[empty_rows, 0] = True
        return sequence, mask
