from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TokenProjector(nn.Module):
    def __init__(self, embedding_dim: int, num_tokens: int, dropout: float) -> None:
        super().__init__()
        if num_tokens < 1:
            raise ValueError("RankMixer requires num_tokens >= 1.")
        self.embedding_dim = embedding_dim
        self.num_tokens = num_tokens
        self.padding_tokens = nn.Parameter(torch.empty(num_tokens, embedding_dim))
        nn.init.normal_(self.padding_tokens, std=0.02)
        self.output = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, current_tokens, dim = tokens.shape
        if dim != self.embedding_dim:
            raise ValueError(f"Expected token dim {self.embedding_dim}, got {dim}.")

        if current_tokens == self.num_tokens:
            projected = tokens
        elif current_tokens > self.num_tokens:
            projected = F.adaptive_avg_pool1d(
                tokens.transpose(1, 2),
                self.num_tokens,
            ).transpose(1, 2)
        else:
            padding = self.padding_tokens[: self.num_tokens - current_tokens]
            padding = padding.unsqueeze(0).expand(batch_size, -1, -1)
            projected = torch.cat([tokens, padding], dim=1)
        return self.output(projected)


class RankMixerBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_tokens: int,
        num_heads: int,
        ffn_hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"RankMixer requires embedding_dim % num_heads == 0, got {embedding_dim} and {num_heads}."
            )
        self.embedding_dim = embedding_dim
        self.num_tokens = num_tokens
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        token_mixing = torch.eye(num_tokens).unsqueeze(0).repeat(num_heads, 1, 1)
        self.token_mixing = nn.Parameter(token_mixing)
        self.token_norm = nn.LayerNorm(embedding_dim)
        self.token_output = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.Dropout(dropout),
        )

        self.ffn_norm = nn.LayerNorm(embedding_dim)
        self.per_token_ffn = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embedding_dim, ffn_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(ffn_hidden_dim, embedding_dim),
                )
                for _ in range(num_tokens)
            ]
        )
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size = tokens.shape[0]

        normalized = self.token_norm(tokens)
        heads = normalized.view(batch_size, self.num_tokens, self.num_heads, self.head_dim)
        heads = heads.permute(0, 2, 1, 3)
        mixing_weights = torch.softmax(self.token_mixing, dim=-1)
        mixed = torch.einsum("hts,bhsd->bhtd", mixing_weights, heads)
        mixed = mixed.permute(0, 2, 1, 3).contiguous().view(batch_size, self.num_tokens, self.embedding_dim)
        tokens = tokens + self.residual_dropout(self.token_output(mixed))

        normalized = self.ffn_norm(tokens)
        ffn_outputs = [
            token_ffn(normalized[:, token_index, :])
            for token_index, token_ffn in enumerate(self.per_token_ffn)
        ]
        ffn_output = torch.stack(ffn_outputs, dim=1)
        return tokens + self.residual_dropout(ffn_output)


class RankMixerEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_tokens: int = 16,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_hidden_dim: int | None = None,
        dropout: float = 0.2,
        use_sparse_moe: bool = False,
    ) -> None:
        super().__init__()
        if use_sparse_moe:
            raise NotImplementedError("RankMixer SparseMoE is reserved for later; set use_sparse_moe: false.")
        ff_dim = int(ffn_hidden_dim or embedding_dim * 4)
        self.embedding_dim = embedding_dim
        self.num_tokens = num_tokens
        self.projector = TokenProjector(
            embedding_dim=embedding_dim,
            num_tokens=num_tokens,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                RankMixerBlock(
                    embedding_dim=embedding_dim,
                    num_tokens=num_tokens,
                    num_heads=num_heads,
                    ffn_hidden_dim=ff_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.projector(tokens)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output_norm(hidden)
