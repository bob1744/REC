"""PCVRHyFormer: A hybrid transformer model for post-click conversion rate prediction."""

import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, NamedTuple, Tuple, Optional, Union


class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    item_dense_feats: torch.Tensor
    timestamps: torch.Tensor  # [B], current exposure timestamp
    time_context_feats: torch.Tensor  # [B, 4], relative exposure-time buckets
    seq_data: dict        # {domain: tensor [B, S, L]}
    seq_lens: dict        # {domain: tensor [B]}
    seq_time_buckets: dict  # {domain: tensor [B, L]}


# ═══════════════════════════════════════════════════════════════════════════════
# Rotary Position Embedding (RoPE)
# ═══════════════════════════════════════════════════════════════════════════════


class RotaryEmbedding(nn.Module):
    """Precomputes and caches RoPE cos/sin values.

    Attributes:
        dim: Rotary embedding dimension.
        max_seq_len: Maximum sequence length for cache.
        base: Base frequency for rotary encoding.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute inv_freq: (dim // 2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

        # Precompute cache
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
        self.register_buffer('cos_cached', emb.cos().unsqueeze(0), persistent=False)  # (1, seq_len, dim)
        self.register_buffer('sin_cached', emb.sin().unsqueeze(0), persistent=False)  # (1, seq_len, dim)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes cos/sin values for the given sequence length.

        Returns pre-computed slices from the cache. The cache is built once
        in __init__ with max_seq_len; no runtime expansion is performed so
        that the forward pass remains compatible with torch.compile().
        """
        cos = self.cos_cached[:, :seq_len, :].to(device)
        sin = self.sin_cached[:, :seq_len, :].to(device)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swaps and negates the first and second halves of the last dimension."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_to_tensor(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies Rotary Position Embedding to a single tensor.

    Args:
        x: (B, num_heads, L, head_dim)
        cos: (1, L_max, head_dim) or (B, L, head_dim) for batch-specific positions.
        sin: Same shape as cos.

    Returns:
        Rotated tensor of shape (B, num_heads, L, head_dim).
    """
    L = x.shape[2]
    cos_ = cos[:, :L, :].unsqueeze(1)  # (*, 1, L, head_dim)
    sin_ = sin[:, :L, :].unsqueeze(1)
    return x * cos_ + rotate_half(x) * sin_


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Basic Components
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLU(nn.Module):
    """SwiGLU activation: x1 * SiLU(x2)."""

    def __init__(self, d_model: int, hidden_mult: int = 4) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.fc = nn.Linear(d_model, 2 * hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.fc_out(x)
        return x


class RoPEMultiheadAttention(nn.Module):
    """Multi-head attention with Rotary Position Embedding support.

    Manually projects Q/K/V and reshapes for multi-head, then injects RoPE
    after projection and before dot-product. Uses F.scaled_dot_product_attention
    for efficient computation.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_on_q: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope_on_q = rope_on_q
        self.dropout = dropout

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.W_g = nn.Linear(d_model, d_model)

        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, 1.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        q_rope_cos: Optional[torch.Tensor] = None,
        q_rope_sin: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> tuple:
        """Computes multi-head attention with optional RoPE.

        Args:
            query: (B, Lq, D)
            key: (B, Lk, D)
            value: (B, Lk, D)
            key_padding_mask: (B, Lk), True indicates padding positions.
            attn_mask: (Lq, Lk) or (B*num_heads, Lq, Lk), additive mask.
            rope_cos: (1, L, head_dim), RoPE for KV side (also used for Q
                unless q_rope_* is provided).
            rope_sin: Same shape as rope_cos.
            q_rope_cos: (B, Lq, head_dim) or (1, Lq, head_dim), Q-specific
                RoPE for cross-attention with gathered positions.
            q_rope_sin: Same shape as q_rope_cos.
            need_weights: Compatibility parameter, not used.

        Returns:
            Tuple of (output, None).
        """
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        # 1. Linear projection
        Q = self.W_q(query)  # (B, Lq, D)
        K = self.W_k(key)    # (B, Lk, D)
        V = self.W_v(value)  # (B, Lk, D)

        # 2. Reshape to (B, num_heads, L, head_dim)
        Q = Q.view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Apply RoPE independently to Q and K
        if rope_cos is not None and rope_sin is not None:
            # K always uses rope_cos/rope_sin (KV-side positional encoding)
            K = apply_rope_to_tensor(K, rope_cos, rope_sin)

            if self.rope_on_q:
                # Q side: prefer dedicated q_rope_cos/sin (top_k positions in LongerEncoder cross-attn)
                q_cos = q_rope_cos if q_rope_cos is not None else rope_cos
                q_sin = q_rope_sin if q_rope_sin is not None else rope_sin
                Q = apply_rope_to_tensor(Q, q_cos, q_sin)

        # 4. Convert key_padding_mask to SDPA format
        sdpa_attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, Lk), True = padding
            # SDPA expects (B, 1, 1, Lk) bool mask, True = attend
            sdpa_attn_mask = ~key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Lk)
            sdpa_attn_mask = sdpa_attn_mask.expand(B, self.num_heads, Lq, Lk)

        if attn_mask is not None:
            # attn_mask: additive float mask (Lq, Lk), -inf means do not attend
            # Convert to bool: positions that are not -inf are True
            bool_attn = (attn_mask == 0)  # (Lq, Lk)
            bool_attn = bool_attn.unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, Lq, Lk)
            if sdpa_attn_mask is not None:
                sdpa_attn_mask = sdpa_attn_mask & bool_attn
            else:
                sdpa_attn_mask = bool_attn

        # 5. Scaled Dot-Product Attention
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=sdpa_attn_mask,
            dropout_p=dropout_p,
        )  # (B, num_heads, Lq, head_dim)

        # Replace NaN from all-padding softmax with 0 (zero vectors preserve original input via residual)
        out = torch.nan_to_num(out, nan=0.0)

        # 6. Reshape back and output projection
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        G = self.W_g(query)
        out = out * torch.sigmoid(G)
        out = self.W_o(out)

        return out, None


class CrossAttention(nn.Module):
    """Cross-attention module.

    Query comes from global tokens (Q tokens), Key/Value comes from sequence
    tokens. Only applies RoPE to KV side (rope_on_q=False).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        ln_mode: str = 'pre'
    ) -> None:
        super().__init__()
        self.ln_mode = ln_mode

        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=False,
        )

        if ln_mode in ['pre', 'post']:
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes cross-attention between query tokens and sequence tokens.

        Args:
            query: (B, Nq, D), query tokens.
            key_value: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), KV-side RoPE cosine values.
            rope_sin: (1, L, head_dim), KV-side RoPE sine values.

        Returns:
            Output tensor of shape (B, Nq, D).
        """
        residual = query

        if self.ln_mode == 'pre':
            query = self.norm_q(query)
            key_value = self.norm_kv(key_value)

        out, _ = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )

        out = residual + out

        if self.ln_mode == 'post':
            out = self.norm_q(out)

        return out


class RankMixerBlock(nn.Module):
    """HyFormer Query Boosting block.

    Performs three steps:
    1. Token Mixing: Parameter-free tensor reshaping.
    2. Per-token FFN: Shared-parameter feedforward network.
    3. Residual connection: Q_boost = Q + Q_e.

    Constraint: d_model must be divisible by n_total in 'full' mode.
    """

    def __init__(
        self,
        d_model: int,
        n_total: int,  # T = Nq + Nns
        hidden_mult: int = 4,
        dropout: float = 0.0,
        mode: str = 'full'  # 'full' | 'ffn_only' | 'none'
    ) -> None:
        super().__init__()
        self.T = n_total
        self.D = d_model
        self.mode = mode

        if mode == 'none':
            # Pure identity mapping, no submodules created
            return

        if mode == 'full':
            if d_model % n_total != 0:
                raise ValueError(
                    f"d_model={d_model} must be divisible by T={n_total} for token mixing."
                )
            self.d_sub = d_model // n_total

        # Per-token FFN (shared parameters) — used by both 'full' and 'ffn_only'
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * hidden_mult)
        self.fc2 = nn.Linear(d_model * hidden_mult, d_model)
        self.dropout = nn.Dropout(dropout)
        # Post-LN after residual to stabilize stacked block outputs
        self.post_norm = nn.LayerNorm(d_model)

    def token_mixing(self, Q: torch.Tensor) -> torch.Tensor:
        """Performs parameter-free token mixing via reshape and transpose.

        Steps:
        1. Splits channels into T subspaces: (B, T, D) -> (B, T, T, d_sub).
        2. Swaps token and subspace axes: (B, token, h, d_sub) -> (B, h, token, d_sub).
        3. Flattens back: (B, T, D).

        Args:
            Q: (B, T, D)

        Returns:
            Mixed tensor of shape (B, T, D).
        """
        B, T, D = Q.shape

        # (B, T, D) -> (B, T, T, d_sub)
        Q_split = Q.view(B, T, self.T, self.d_sub)

        # (B, token, h, d_sub) -> (B, h, token, d_sub)
        Q_rewired = Q_split.transpose(1, 2).contiguous()

        # (B, T, T, d_sub) -> (B, T, D)
        Q_hat = Q_rewired.view(B, T, D)
        return Q_hat

    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        """Applies query boosting: token mixing, FFN, and residual connection.

        Args:
            Q: (B, T, D) where T = Nq + Nns.

        Returns:
            Boosted tensor of shape (B, T, D).
        """
        if self.mode == 'none':
            return Q

        # Token Mixing (parameter-free rewire) or identity
        if self.mode == 'full':
            Q_hat = self.token_mixing(Q)
        else:  # 'ffn_only'
            Q_hat = Q

        # Per-token FFN
        x = self.norm(Q_hat)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        Q_e = self.fc2(x)

        # Residual from original Q
        Q_boost = Q + Q_e
        Q_boost = self.post_norm(Q_boost)
        return Q_boost


class MultiSeqQueryGenerator(nn.Module):
    """Multi-sequence query generation module.

    Generates Q tokens independently for each sequence:
    For each sequence i:
        GlobalInfo_i = Concat(F1..FM, MeanPool(Seq_i))
        Q_i = [FFN_{i,1}(GlobalInfo_i), ..., FFN_{i,N}(GlobalInfo_i)]
    """

    def __init__(
        self,
        d_model: int,
        num_ns: int,
        num_queries: int,
        num_sequences: int,
        hidden_mult: int = 4,
        seq_pooling: str = 'mean',
    ) -> None:
        super().__init__()
        if seq_pooling not in ('mean', 'recency'):
            raise ValueError(f"Unknown seq_pooling: {seq_pooling}")
        self.num_queries = num_queries
        self.num_sequences = num_sequences
        self.d_model = d_model
        self.seq_pooling = seq_pooling
        if seq_pooling == 'recency':
            self.recency_log_rates = nn.Parameter(torch.full((num_sequences,), -3.5))
        else:
            self.register_parameter('recency_log_rates', None)

        global_info_dim = (num_ns + 1) * d_model

        # LayerNorm on global_info to prevent gradient explosion from large-dim concat
        self.global_info_norm = nn.LayerNorm(global_info_dim)

        # Each sequence has N independent FFNs
        self.query_ffns_per_seq = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(global_info_dim, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    nn.LayerNorm(d_model),
                )
                for _ in range(num_queries)
            ])
            for _ in range(num_sequences)
        ])

    def _pool_sequence(
        self,
        seq_index: int,
        seq_tokens: torch.Tensor,
        seq_padding_mask: torch.Tensor,
        time_bucket_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Pool one sequence domain, optionally weighting recent events higher."""
        valid_mask = ~seq_padding_mask
        if self.seq_pooling == 'mean':
            valid = valid_mask.unsqueeze(-1).to(seq_tokens.dtype)
            seq_sum = (seq_tokens * valid).sum(dim=1)
            seq_count = valid.sum(dim=1).clamp(min=1.0)
            return seq_sum / seq_count

        if time_bucket_ids is None:
            raise ValueError("seq_pooling='recency' requires time bucket ids")

        valid_time = valid_mask & (time_bucket_ids > 0)
        bucket = time_bucket_ids.clamp(min=1).to(seq_tokens.dtype)
        rate = F.softplus(self.recency_log_rates[seq_index]).to(seq_tokens.dtype)
        weights = torch.exp(-rate * (bucket - 1.0))
        weights = weights * valid_time.to(seq_tokens.dtype)
        denom = weights.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (seq_tokens * weights.unsqueeze(-1)).sum(dim=1) / denom

    def forward(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        seq_time_bucket_list: Optional[list] = None,
    ) -> list:
        """Generates query tokens for each sequence.

        Args:
            ns_tokens: (B, M, D), shared NS tokens.
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S. True
                indicates padding.
            seq_time_bucket_list: Optional list of (B, L_i) time bucket ids.

        Returns:
            List of (B, Nq, D) query token tensors, length S.
        """
        B = ns_tokens.shape[0]
        ns_flat = ns_tokens.view(B, -1)  # (B, M*D)

        q_tokens_list = []
        for i in range(self.num_sequences):
            time_bucket_ids = None
            if seq_time_bucket_list is not None:
                time_bucket_ids = seq_time_bucket_list[i]
            seq_pooled = self._pool_sequence(
                i, seq_tokens_list[i], seq_padding_masks[i], time_bucket_ids)

            # GlobalInfo_i = Concat(NS_flat, seq_pooled_i)
            global_info = torch.cat([ns_flat, seq_pooled], dim=-1)  # (B, (M+1)*D)
            global_info = self.global_info_norm(global_info)

            # Generate N query tokens
            queries = [ffn(global_info) for ffn in self.query_ffns_per_seq[i]]
            q_tokens = torch.stack(queries, dim=1)  # (B, Nq, D)
            q_tokens_list.append(q_tokens)

        return q_tokens_list


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence Encoders
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLUEncoder(nn.Module):
    """Efficient attention-free sequence encoder.

    Structure: x + Dropout(SwiGLU(LN(x))).
    """

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.swiglu = SwiGLU(d_model, hidden_mult)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Applies the SwiGLU encoder with residual connection.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding. Not used by
                this encoder variant.
            **kwargs: Absorbs rope_cos/rope_sin and other unused parameters.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        residual = x
        x = self.norm(x)
        x = self.swiglu(x)
        x = self.dropout(x)
        x = residual + x
        return x, key_padding_mask


class TransformerEncoder(nn.Module):
    """High-capacity sequence encoder with self-attention and RoPE.

    Structure: Standard Transformer Encoder Layer (Pre-LN).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.self_attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies one Transformer encoder layer.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), RoPE cosine values.
            rope_sin: (1, L, head_dim), RoPE sine values.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        # Self-Attention (Pre-LN) with RoPE
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        x = residual + x

        # FFN (Pre-LN)
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x, key_padding_mask

class LongerEncoder(nn.Module):
    """Top-K compressed sequence encoder.

    Adapts behavior based on input length:
    - L > top_k (first MultiSeqHyFormerBlock): Cross Attention.
      Q = latest top_k tokens, K/V = all seq tokens -> output (B, top_k, D).
    - L <= top_k (subsequent MultiSeqHyFormerBlocks): Self Attention.
      Q = K = V = top_k tokens -> output (B, top_k, D).

    Causal mask is only applied among top_k tokens (self-attention layers);
    the first cross-attention layer does not use a causal mask since Q and K
    have different lengths.

    Returns (output, new_key_padding_mask) so downstream can update the mask.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        top_k: int = 50,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        causal: bool = False
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.causal = causal

        # Pre-LN for attention
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        # Shared RoPEMHA for both cross and self attention
        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        # FFN (Pre-LN + residual)
        self.ffn_norm = nn.LayerNorm(d_model)
        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def _gather_top_k(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Selects the latest top_k valid tokens from each sample.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding.

        Returns:
            top_k_tokens: (B, top_k, D)
            new_padding_mask: (B, top_k), True indicates padding.
            position_indices: (B, top_k), original position index for each
                selected token, used for Q-side RoPE.
        """
        B, L, D = x.shape
        device = x.device

        # Valid lengths per sample
        valid_len = (~key_padding_mask).sum(dim=1)  # (B,)

        # Start position for each sample: max(valid_len - top_k, 0)
        actual_k = torch.clamp(valid_len, max=self.top_k)  # (B,)
        start_pos = valid_len - actual_k  # (B,)

        # Build gather indices: (B, top_k)
        offsets = torch.arange(self.top_k, device=device).unsqueeze(0).expand(B, -1)  # (B, top_k)
        indices = start_pos.unsqueeze(1) + offsets  # (B, top_k)

        # For samples with valid_len < top_k, early indices may exceed valid range;
        # clamp to [0, L-1] and handle via mask below
        indices = torch.clamp(indices, min=0, max=L - 1)

        # Gather: (B, top_k, D)
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, D)  # (B, top_k, D)
        top_k_tokens = torch.gather(x, dim=1, index=indices_expanded)

        # New padding mask: first (top_k - actual_k) positions are padding
        new_valid_len = actual_k  # (B,)
        pad_count = self.top_k - new_valid_len  # (B,)
        pos_indices = torch.arange(self.top_k, device=device).unsqueeze(0)  # (1, top_k)
        new_padding_mask = pos_indices < pad_count.unsqueeze(1)  # (B, top_k)

        # Zero out tokens at padding positions
        top_k_tokens = top_k_tokens * (~new_padding_mask).unsqueeze(-1).float()

        # position_indices for Q-side RoPE
        position_indices = indices  # (B, top_k)

        return top_k_tokens, new_padding_mask, position_indices

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies the LongerEncoder with adaptive cross/self attention.

        Args:
            x: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding.
            rope_cos: (1, L, head_dim), RoPE cosine values (length must cover
                original sequence length L).
            rope_sin: (1, L, head_dim), RoPE sine values.

        Returns:
            output: (B, top_k, D), compressed sequence.
            new_key_padding_mask: (B, top_k), updated padding mask.
        """
        B, L, D = x.shape

        if L > self.top_k:
            # === Cross Attention mode (first MultiSeqHyFormerBlock) ===
            # 1. Extract latest top_k tokens as query
            q, new_mask, q_pos_indices = self._gather_top_k(x, key_padding_mask)

            # 2. Pre-LN
            q_normed = self.norm_q(q)
            kv_normed = self.norm_kv(x)

            # 3. Build Q-side RoPE cos/sin by gathering from global cos/sin at top_k positions
            q_rope_cos = None
            q_rope_sin = None
            if rope_cos is not None and rope_sin is not None:
                # rope_cos: (1, L_max, head_dim), q_pos_indices: (B, top_k)
                head_dim = rope_cos.shape[2]
                # Expand to batch dimension
                cos_expanded = rope_cos.expand(B, -1, -1)  # (B, L_max, head_dim)
                sin_expanded = rope_sin.expand(B, -1, -1)
                idx = q_pos_indices.unsqueeze(-1).expand(-1, -1, head_dim)  # (B, top_k, head_dim)
                q_rope_cos = torch.gather(cos_expanded, 1, idx)  # (B, top_k, head_dim)
                q_rope_sin = torch.gather(sin_expanded, 1, idx)

            # 4. Cross Attention (no causal mask since Q and K have different lengths)
            attn_out, _ = self.attn(
                query=q_normed,
                key=kv_normed,
                value=kv_normed,
                key_padding_mask=key_padding_mask,  # Original (B, L) mask
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                q_rope_cos=q_rope_cos,
                q_rope_sin=q_rope_sin,
            )
            out = q + attn_out  # Residual based on q
        else:
            # === Self Attention mode (subsequent MultiSeqHyFormerBlocks) ===
            new_mask = key_padding_mask

            # Pre-LN (Q and KV share norm_q)
            x_normed = self.norm_q(x)

            # Causal mask
            attn_mask = None
            if self.causal:
                attn_mask = nn.Transformer.generate_square_subsequent_mask(
                    L, device=x.device
                )

            attn_out, _ = self.attn(
                query=x_normed,
                key=x_normed,
                value=x_normed,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
            out = x + attn_out

        # FFN (Pre-LN + residual)
        residual = out
        out = self.ffn_norm(out)
        out = self.ffn(out)
        out = residual + out

        return out, new_mask


def create_sequence_encoder(
    encoder_type: str,
    d_model: int,
    num_heads: int = 4,
    hidden_mult: int = 4,
    dropout: float = 0.0,
    top_k: int = 50,
    causal: bool = False
) -> nn.Module:
    """Creates a sequence encoder of the specified type.

    Args:
        encoder_type: One of 'swiglu', 'transformer', or 'longer'.
        d_model: Model dimension.
        num_heads: Number of attention heads (used by transformer/longer).
        hidden_mult: FFN expansion multiplier.
        dropout: Dropout rate.
        top_k: Compression length for LongerEncoder (only used by longer).
        causal: Whether to use causal mask in LongerEncoder (only used by
            longer).

    Returns:
        A sequence encoder module.
    """
    if encoder_type == 'swiglu':
        return SwiGLUEncoder(d_model, hidden_mult, dropout)
    elif encoder_type == 'transformer':
        return TransformerEncoder(d_model, num_heads, hidden_mult, dropout)
    elif encoder_type == 'longer':
        return LongerEncoder(d_model, num_heads, top_k, hidden_mult, dropout, causal)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Blocks
# ═══════════════════════════════════════════════════════════════════════════════


class MultiSeqHyFormerBlock(nn.Module):
    """Multi-sequence HyFormer block.

    Each of the S sequences independently performs Sequence Evolution and
    Query Decoding, then all Q tokens and shared NS tokens are merged for
    joint Query Boosting.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_queries: int,
        num_ns: int,
        num_sequences: int,
        seq_encoder_type: str = 'swiglu',
        hidden_mult: int = 4,
        dropout: float = 0.0,
        top_k: int = 50,
        causal: bool = False,
        rank_mixer_mode: str = 'full'
    ) -> None:
        super().__init__()
        self.num_sequences = num_sequences
        self.num_queries = num_queries
        self.num_ns = num_ns

        # Independent sequence encoder per sequence
        self.seq_encoders = nn.ModuleList([
            create_sequence_encoder(
                encoder_type=seq_encoder_type,
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout,
                top_k=top_k,
                causal=causal
            )
            for _ in range(num_sequences)
        ])

        # Independent cross-attention per sequence
        self.cross_attns = nn.ModuleList([
            CrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                ln_mode='pre'
            )
            for _ in range(num_sequences)
        ])

        # RankMixer: input token count = Nq * S + Nns
        n_total = num_queries * num_sequences + num_ns
        self.mixer = RankMixerBlock(
            d_model=d_model,
            n_total=n_total,
            hidden_mult=hidden_mult,
            dropout=dropout,
            mode=rank_mixer_mode
        )

    def forward(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        rope_cos_list: Optional[List[torch.Tensor]] = None,
        rope_sin_list: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[list, torch.Tensor, list, list]:
        """Processes one multi-sequence HyFormer block step.

        Args:
            q_tokens_list: List of (B, Nq, D) tensors, length S.
            ns_tokens: (B, Nns, D)
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S.
            rope_cos_list: List of (1, L_i, head_dim) tensors, length S.
            rope_sin_list: List of (1, L_i, head_dim) tensors, length S.

        Returns:
            A tuple (next_q_list, next_ns, next_seq_list, next_masks), where
            next_q_list is a list of (B, Nq, D) updated query tensors,
            next_ns is (B, Nns, D) updated non-sequence tokens,
            next_seq_list is a list of (B, L_i', D) encoded sequence tensors,
            and next_masks is a list of (B, L_i') updated padding masks.
        """
        S = self.num_sequences
        Nq = self.num_queries

        # 1. Independent Sequence Evolution per sequence
        next_seqs = []
        next_masks = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            result = self.seq_encoders[i](
                seq_tokens_list[i], seq_padding_masks[i],
                rope_cos=rc, rope_sin=rs,
            )
            next_seq_i, mask_i = result
            next_seqs.append(next_seq_i)
            next_masks.append(mask_i)

        # 2. Independent Query Decoding per sequence
        decoded_qs = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            decoded_q_i = self.cross_attns[i](
                q_tokens_list[i], next_seqs[i], next_masks[i],
                rope_cos=rc, rope_sin=rs,
            )
            decoded_qs.append(decoded_q_i)

        # 3. Token Fusion: concatenate all decoded_q + ns_tokens
        combined = torch.cat(decoded_qs + [ns_tokens], dim=1)  # (B, Nq*S + Nns, D)

        # 4. Query Boosting
        boosted = self.mixer(combined)  # (B, Nq*S + Nns, D)

        # 5. Split back into per-sequence Q and NS
        next_q_list = []
        offset = 0
        for i in range(S):
            next_q_list.append(boosted[:, offset:offset + Nq, :])
            offset += Nq
        next_ns = boosted[:, offset:, :]

        return next_q_list, next_ns, next_seqs, next_masks


# ═══════════════════════════════════════════════════════════════════════════════
# PCVRHyFormer Main Model
# ═══════════════════════════════════════════════════════════════════════════════


class GroupNSTokenizer(nn.Module):
    """NS tokenizer used by ns_tokenizer_type='group'.

    Groups discrete features by fid, applies shared embedding with mean
    pooling per multi-valued feature, then projects each group to a single
    NS token (one token per group).
    """

    def __init__(self, feature_specs: List[Tuple[int, int, int]],
                 groups: List[List[int]], emb_dim: int, d_model: int,
                 emb_skip_threshold: int = 0) -> None:
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.emb_skip_threshold = emb_skip_threshold

        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # Per-group projection: num_fids_in_group * emb_dim -> d_model (with LayerNorm)
        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(group) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for group in groups
        ])

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        """Embeds and projects grouped discrete features into NS tokens.

        Args:
            int_feats: (B, total_int_dim), concatenated integer features.

        Returns:
            Tokens of shape (B, num_groups, D).
        """
        tokens = []
        for group, proj in zip(self.groups, self.group_projs):
            fid_embs = []
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    # Filtered high-cardinality feature: output zero vector
                    fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    if length == 1:
                        # Single-value feature: direct lookup
                        fid_emb = emb_layer(int_feats[:, offset].long())  # (B, emb_dim)
                    else:
                        # Multi-value feature: lookup then mean pooling (ignoring padding=0)
                        vals = int_feats[:, offset:offset + length].long()  # (B, length)
                        emb_all = emb_layer(vals)  # (B, length, emb_dim)
                        mask = (vals != 0).float().unsqueeze(-1)  # (B, length, 1)
                        count = mask.sum(dim=1).clamp(min=1)  # (B, 1)
                        fid_emb = (emb_all * mask).sum(dim=1) / count  # (B, emb_dim)
                fid_embs.append(fid_emb)
            cat_emb = torch.cat(fid_embs, dim=-1)  # (B, num_fids*emb_dim)
            tokens.append(F.silu(proj(cat_emb)).unsqueeze(1))  # (B, 1, D)
        return torch.cat(tokens, dim=1)  # (B, num_groups, D)


class RankMixerNSTokenizer(nn.Module):
    """NS Tokenizer following the RankMixer paper's approach.

    All group embedding vectors are concatenated into a single long vector,
    then equally split into num_ns_tokens segments, each projected to d_model.
    This allows num_ns_tokens to be chosen freely (independent of group count).
    """

    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        groups: List[List[int]],
        emb_dim: int,
        d_model: int,
        num_ns_tokens: int,
        emb_skip_threshold: int = 0,
    ) -> None:
        """Initializes RankMixerNSTokenizer.

        Args:
            feature_specs: [(vocab_size, offset, length), ...] per feature.
            groups: List of feature index groups (defines semantic ordering).
            emb_dim: Embedding dimension per feature.
            d_model: Output token dimension.
            num_ns_tokens: Number of NS tokens to produce (T segments).
            emb_skip_threshold: Skip embedding for features with vocab > threshold.
        """
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.num_ns_tokens = num_ns_tokens
        self.emb_skip_threshold = emb_skip_threshold

        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # Compute total embedding dim: sum of all fids across all groups
        total_num_fids = sum(len(g) for g in groups)
        total_emb_dim = total_num_fids * emb_dim

        # Pad total_emb_dim to be divisible by num_ns_tokens
        self.chunk_dim = math.ceil(total_emb_dim / num_ns_tokens)
        self.padded_total_dim = self.chunk_dim * num_ns_tokens
        self._pad_size = self.padded_total_dim - total_emb_dim

        # Per-chunk projection: chunk_dim -> d_model with LayerNorm
        self.token_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.chunk_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for _ in range(num_ns_tokens)
        ])

        logging.info(
            f"RankMixerNSTokenizer: {total_num_fids} fids, "
            f"total_emb_dim={total_emb_dim}, chunk_dim={self.chunk_dim}, "
            f"num_ns_tokens={num_ns_tokens}, pad={self._pad_size}"
        )

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        """Embeds all features, concatenates, splits, and projects.

        Args:
            int_feats: (B, total_int_dim) concatenated integer features.

        Returns:
            (B, num_ns_tokens, d_model) tensor.
        """
        # 1. Embed all fids in group order → flat cat
        all_embs = []
        for group in self.groups:
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    if length == 1:
                        fid_emb = emb_layer(int_feats[:, offset].long())
                    else:
                        vals = int_feats[:, offset:offset + length].long()
                        emb_all = emb_layer(vals)
                        mask = (vals != 0).float().unsqueeze(-1)
                        count = mask.sum(dim=1).clamp(min=1)
                        fid_emb = (emb_all * mask).sum(dim=1) / count
                all_embs.append(fid_emb)

        cat_emb = torch.cat(all_embs, dim=-1)  # (B, total_emb_dim)

        # 2. Pad if needed
        if self._pad_size > 0:
            cat_emb = F.pad(cat_emb, (0, self._pad_size))  # (B, padded_total_dim)

        # 3. Split into num_ns_tokens chunks and project each
        chunks = cat_emb.split(self.chunk_dim, dim=-1)  # list of (B, chunk_dim)
        tokens = []
        for chunk, proj in zip(chunks, self.token_projs):
            tokens.append(F.silu(proj(chunk)).unsqueeze(1))  # (B, 1, d_model)

        return torch.cat(tokens, dim=1)  # (B, num_ns_tokens, d_model)


class SemanticIntGroupTokenizerV2(nn.Module):
    """Builds one token per semantic int group with feature-aware pooling."""

    def __init__(
        self,
        feature_layout: List[Tuple[int, int, int, int]],
        fid_groups: List[Tuple[int, ...]],
        emb_dim: int,
        d_model: int,
        emb_skip_threshold: int = 0,
    ) -> None:
        super().__init__()
        self.feature_layout = [
            (int(fid), int(vocab_size), int(offset), int(length))
            for fid, vocab_size, offset, length in feature_layout
        ]
        self.fid_to_idx = {
            fid: i for i, (fid, _, _, _) in enumerate(self.feature_layout)
        }
        self.groups = self._groups_to_indices(fid_groups)
        self.emb_dim = emb_dim

        embs = []
        for _, vocab_size, _, length in self.feature_layout:
            skip = (
                vocab_size <= 0
                or (emb_skip_threshold > 0 and vocab_size > emb_skip_threshold)
            )
            if skip:
                embs.append(None)
            elif length == 1:
                # Scalar 0 can carry missing/unknown semantics, so keep it learnable.
                embs.append(nn.Embedding(vocab_size + 1, emb_dim))
            else:
                embs.append(nn.Embedding(vocab_size + 1, emb_dim, padding_idx=0))

        self.embs = nn.ModuleList([emb for emb in embs if emb is not None])
        self._emb_index = []
        real_idx = 0
        for emb in embs:
            if emb is None:
                self._emb_index.append(-1)
            else:
                self._emb_index.append(real_idx)
                real_idx += 1

        self.length_projs = nn.ModuleList([
            nn.Linear(1, emb_dim) for _ in self.groups
        ])
        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear((len(group) + 1) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for group in self.groups
        ])

    def _groups_to_indices(
        self,
        fid_groups: List[Tuple[int, ...]],
    ) -> List[List[int]]:
        groups = []
        for group in fid_groups:
            idx_group = []
            for fid in group:
                if int(fid) not in self.fid_to_idx:
                    raise ValueError(f"semantic_v2 missing int fid {fid}")
                idx_group.append(self.fid_to_idx[int(fid)])
            groups.append(idx_group)
        return groups

    def _embed_feature(
        self,
        int_feats: torch.Tensor,
        fid_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, vocab_size, offset, length = self.feature_layout[fid_idx]
        emb_real_idx = self._emb_index[fid_idx]
        if length == 1:
            vals = int_feats[:, offset].long().clamp(min=0, max=vocab_size)
            active_count = (vals != 0).float().unsqueeze(-1)
            if emb_real_idx == -1:
                return int_feats.new_zeros(int_feats.shape[0], self.emb_dim), active_count
            return self.embs[emb_real_idx](vals), active_count

        vals = int_feats[:, offset:offset + length].long().clamp(min=0, max=vocab_size)
        mask = (vals != 0).float().unsqueeze(-1)
        active_count = mask.sum(dim=1)
        if emb_real_idx == -1:
            return int_feats.new_zeros(int_feats.shape[0], self.emb_dim), active_count

        emb_all = self.embs[emb_real_idx](vals)
        denom = active_count.clamp(min=1.0)
        return (emb_all * mask).sum(dim=1) / denom, active_count

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        tokens = []
        for group, length_proj, group_proj in zip(
            self.groups, self.length_projs, self.group_projs
        ):
            fid_embs = []
            count_sum = int_feats.new_zeros(int_feats.shape[0], 1, dtype=torch.float)
            for fid_idx in group:
                fid_emb, active_count = self._embed_feature(int_feats, fid_idx)
                fid_embs.append(fid_emb)
                count_sum = count_sum + active_count.float()
            length_emb = F.silu(length_proj(torch.log1p(count_sum)))
            token = torch.cat(fid_embs + [length_emb], dim=-1)
            tokens.append(F.silu(group_proj(token)).unsqueeze(1))
        return torch.cat(tokens, dim=1)

    def iter_id_embeddings(self):
        yield from self.embs

    def iter_reinit_embeddings(self):
        for idx, (_, vocab_size, _, _) in enumerate(self.feature_layout):
            real_idx = self._emb_index[idx]
            if real_idx != -1:
                yield vocab_size, self.embs[real_idx]

    def filter_stats(self) -> Tuple[int, int]:
        return sum(1 for idx in self._emb_index if idx == -1), len(self._emb_index)


class SemanticUserNSTokenizerV2(nn.Module):
    """Conservative 7-token user tokenizer for aligned sparse/dense features."""

    PAIR_FIDS = (62, 63, 64, 65, 66)
    PROFILE_FIDS = (89, 90, 91)
    PROFILE_LEN = 10
    DENSE_VECTOR_FIDS = (61, 87)
    INT_GROUPS = [
        (1, 48, 49, 50, 51, 52, 55, 58, 59, 82, 93),
        (3, 4, 53, 56, 57),
        (54, 86, 92, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103,
         104, 105, 106, 107, 108, 109),
        (15, 60, 80),
    ]

    def __init__(
        self,
        user_int_feature_layout: List[Tuple[int, int, int, int]],
        user_dense_feature_layout: List[Tuple[int, int, int]],
        emb_dim: int,
        d_model: int,
        emb_skip_threshold: int = 0,
        semantic_token_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.int_layout: Dict[int, Tuple[int, int, int]] = {
            int(fid): (int(vocab_size), int(offset), int(length))
            for fid, vocab_size, offset, length in user_int_feature_layout
        }
        self.dense_layout: Dict[int, Tuple[int, int]] = {
            int(fid): (int(offset), int(length))
            for fid, offset, length in user_dense_feature_layout
        }
        self._validate_layout()

        self.remaining_tokenizer = SemanticIntGroupTokenizerV2(
            feature_layout=user_int_feature_layout,
            fid_groups=self.INT_GROUPS,
            emb_dim=emb_dim,
            d_model=d_model,
            emb_skip_threshold=emb_skip_threshold,
        )

        self.pair_id_embs = nn.ModuleList([
            nn.Embedding(self.int_layout[fid][0] + 1, emb_dim, padding_idx=0)
            for fid in self.PAIR_FIDS
        ])
        self.pair_fid_emb = nn.Embedding(len(self.PAIR_FIDS), emb_dim)
        self.pair_value_proj = nn.Sequential(
            nn.Linear(1, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.pair_slot_fusion = nn.Sequential(
            nn.Linear(emb_dim * 3, d_model),
            nn.LayerNorm(d_model),
        )
        self.pair_slot_attn = nn.ModuleList([
            nn.Linear(d_model, 1) for _ in self.PAIR_FIDS
        ])
        self.pair_fid_attn = nn.Linear(d_model, 1)

        self.profile_id_embs = nn.ModuleList([
            nn.Embedding(self.int_layout[fid][0] + 2, emb_dim, padding_idx=0)
            for fid in self.PROFILE_FIDS
        ])
        self.profile_fid_emb = nn.Embedding(len(self.PROFILE_FIDS), emb_dim)
        self.profile_pos_emb = nn.Embedding(self.PROFILE_LEN, emb_dim)
        self.profile_value_proj = nn.Sequential(
            nn.Linear(1, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.profile_slot_fusion = nn.Sequential(
            nn.Linear(emb_dim * 4, d_model),
            nn.LayerNorm(d_model),
        )
        self.profile_slot_attn = nn.ModuleList([
            nn.Linear(d_model, 1) for _ in self.PROFILE_FIDS
        ])
        self.profile_fid_attn = nn.Linear(d_model, 1)

        self.dense_vector_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.dense_layout[fid][1], d_model),
                nn.LayerNorm(d_model),
            )
            for fid in self.DENSE_VECTOR_FIDS
        ])
        self.dense_gate = nn.Sequential(
            nn.Linear(d_model * len(self.DENSE_VECTOR_FIDS), d_model),
            nn.SiLU(),
            nn.Linear(d_model, len(self.DENSE_VECTOR_FIDS)),
        )
        self.dropout = nn.Dropout(semantic_token_dropout)
        self.num_tokens = 7
        logging.info("SemanticUserNSTokenizerV2 tokens=%s", self.num_tokens)

    def _validate_layout(self) -> None:
        for fid in self.PAIR_FIDS + self.PROFILE_FIDS:
            if fid not in self.int_layout:
                raise ValueError(f"semantic_v2 missing user_int_feats_{fid}")
            if fid not in self.dense_layout:
                raise ValueError(f"semantic_v2 missing user_dense_feats_{fid}")
            vocab_size, _, int_len = self.int_layout[fid]
            _, dense_len = self.dense_layout[fid]
            if vocab_size <= 0:
                raise ValueError(f"user_int_feats_{fid} has invalid vocab_size={vocab_size}")
            if int_len != dense_len:
                raise ValueError(
                    f"user_int_feats_{fid} length={int_len} does not match "
                    f"user_dense_feats_{fid} length={dense_len}"
                )
            if fid in self.PROFILE_FIDS and int_len != self.PROFILE_LEN:
                raise ValueError(
                    f"user_int_feats_{fid} length={int_len}; expected {self.PROFILE_LEN}"
                )
        for fid in self.DENSE_VECTOR_FIDS:
            if fid not in self.dense_layout:
                raise ValueError(f"semantic_v2 missing user_dense_feats_{fid}")
            if self.dense_layout[fid][1] <= 0:
                raise ValueError(f"user_dense_feats_{fid} has empty dense vector")

    @staticmethod
    def _masked_weighted_sum(
        values: torch.Tensor,
        scores: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (values * weights).sum(dim=1)
        return pooled * mask.any(dim=1, keepdim=True).float()

    def _pair_token(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> torch.Tensor:
        fid_tokens = []
        fid_masks = []
        for idx, fid in enumerate(self.PAIR_FIDS):
            vocab_size, int_offset, length = self.int_layout[fid]
            dense_offset, _ = self.dense_layout[fid]
            ids = user_int_feats[:, int_offset:int_offset + length].long().clamp(
                min=0, max=vocab_size)
            vals = user_dense_feats[:, dense_offset:dense_offset + length].float()
            id_emb = self.pair_id_embs[idx](ids)
            val_emb = self.pair_value_proj(torch.log1p(vals.clamp(min=0.0)).unsqueeze(-1))
            fid_ids = torch.full((ids.shape[0], length), idx, device=ids.device, dtype=torch.long)
            fid_emb = self.pair_fid_emb(fid_ids)
            pair = F.silu(self.pair_slot_fusion(torch.cat([id_emb, val_emb, fid_emb], dim=-1)))
            active = (ids != 0) | (vals.abs() > 0)
            scores = self.pair_slot_attn[idx](pair).squeeze(-1)
            fid_tokens.append(self._masked_weighted_sum(pair, scores, active))
            fid_masks.append(active.any(dim=1))

        stacked = torch.stack(fid_tokens, dim=1)
        mask = torch.stack(fid_masks, dim=1)
        scores = self.pair_fid_attn(stacked).squeeze(-1)
        return self._masked_weighted_sum(stacked, scores, mask)

    def _profile_token(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> torch.Tensor:
        fid_tokens = []
        fid_masks = []
        pos_ids = torch.arange(self.PROFILE_LEN, device=user_int_feats.device)
        pos_emb = self.profile_pos_emb(pos_ids).unsqueeze(0)
        for idx, fid in enumerate(self.PROFILE_FIDS):
            vocab_size, int_offset, length = self.int_layout[fid]
            dense_offset, _ = self.dense_layout[fid]
            ids = user_int_feats[:, int_offset:int_offset + length].long().clamp(
                min=0, max=vocab_size)
            vals = user_dense_feats[:, dense_offset:dense_offset + length].float()
            id_emb = self.profile_id_embs[idx](ids + 1)
            signed_vals = torch.sign(vals) * torch.log1p(vals.abs())
            val_emb = self.profile_value_proj(signed_vals.unsqueeze(-1))
            fid_ids = torch.full((ids.shape[0], length), idx, device=ids.device, dtype=torch.long)
            fid_emb = self.profile_fid_emb(fid_ids)
            slot = F.silu(self.profile_slot_fusion(torch.cat([
                id_emb,
                val_emb,
                pos_emb.expand(ids.shape[0], -1, -1),
                fid_emb,
            ], dim=-1)))
            scores = self.profile_slot_attn[idx](slot).squeeze(-1)
            # Fixed slots have positional meaning; keep all non-empty rows active.
            active = torch.ones_like(ids, dtype=torch.bool)
            token = self._masked_weighted_sum(slot, scores, active)
            empty = (ids.sum(dim=1) == 0) & (vals.abs().sum(dim=1) == 0)
            fid_tokens.append(token.masked_fill(empty.unsqueeze(-1), 0.0))
            fid_masks.append(~empty)

        stacked = torch.stack(fid_tokens, dim=1)
        mask = torch.stack(fid_masks, dim=1)
        scores = self.profile_fid_attn(stacked).squeeze(-1)
        return self._masked_weighted_sum(stacked, scores, mask)

    def _dense_profile_token(self, user_dense_feats: torch.Tensor) -> torch.Tensor:
        vecs = []
        for fid, proj in zip(self.DENSE_VECTOR_FIDS, self.dense_vector_projs):
            offset, length = self.dense_layout[fid]
            x = user_dense_feats[:, offset:offset + length].float()
            vecs.append(F.silu(proj(x)))
        stacked = torch.stack(vecs, dim=1)
        gate = torch.softmax(self.dense_gate(torch.cat(vecs, dim=-1)), dim=-1).unsqueeze(-1)
        return (stacked * gate).sum(dim=1)

    def forward(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> torch.Tensor:
        tokens = [
            self.remaining_tokenizer(user_int_feats),
            self._pair_token(user_int_feats, user_dense_feats).unsqueeze(1),
            self._profile_token(user_int_feats, user_dense_feats).unsqueeze(1),
            self._dense_profile_token(user_dense_feats).unsqueeze(1),
        ]
        return self.dropout(torch.cat(tokens, dim=1))

    def iter_id_embeddings(self):
        yield from self.remaining_tokenizer.iter_id_embeddings()
        yield from self.pair_id_embs
        yield from self.profile_id_embs

    def iter_reinit_embeddings(self):
        yield from self.remaining_tokenizer.iter_reinit_embeddings()
        for fid, emb in zip(self.PAIR_FIDS, self.pair_id_embs):
            yield self.int_layout[fid][0], emb
        for fid, emb in zip(self.PROFILE_FIDS, self.profile_id_embs):
            yield self.int_layout[fid][0], emb

    def filter_stats(self) -> Tuple[int, int]:
        filtered, total = self.remaining_tokenizer.filter_stats()
        total += len(self.PAIR_FIDS) + len(self.PROFILE_FIDS)
        return filtered, total


class SemanticItemNSTokenizerV2(nn.Module):
    """Three-token item tokenizer for high-card, bucket, and sparse/missing groups."""

    ITEM_GROUPS = [
        (6, 7, 8, 10, 12, 16),
        (5, 9, 13, 81),
        (11, 83, 84, 85),
    ]

    def __init__(
        self,
        item_int_feature_layout: List[Tuple[int, int, int, int]],
        emb_dim: int,
        d_model: int,
        emb_skip_threshold: int = 0,
        semantic_token_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.group_tokenizer = SemanticIntGroupTokenizerV2(
            feature_layout=item_int_feature_layout,
            fid_groups=self.ITEM_GROUPS,
            emb_dim=emb_dim,
            d_model=d_model,
            emb_skip_threshold=emb_skip_threshold,
        )
        self.dropout = nn.Dropout(semantic_token_dropout)
        self.num_tokens = len(self.ITEM_GROUPS)
        logging.info("SemanticItemNSTokenizerV2 tokens=%s", self.num_tokens)

    def forward(self, item_int_feats: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.group_tokenizer(item_int_feats))

    def iter_id_embeddings(self):
        yield from self.group_tokenizer.iter_id_embeddings()

    def iter_reinit_embeddings(self):
        yield from self.group_tokenizer.iter_reinit_embeddings()

    def filter_stats(self) -> Tuple[int, int]:
        return self.group_tokenizer.filter_stats()


class PCVRHyFormer(nn.Module):
    """PCVRHyFormer model for post-click conversion rate prediction.

    Combines MultiSeqHyFormerBlock and MultiSeqQueryGenerator to process
    multiple input sequences with non-sequence features.
    """

    def __init__(
        self,
        # Data schema
        user_int_feature_specs: List[Tuple[int, int, int]],
        item_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_dim: int,
        item_dense_dim: int,
        seq_vocab_sizes: "dict[str, List[int]]",  # {domain: [vocab_size_per_fid, ...]}
        # NS grouping config (grouped by fid index)
        user_ns_groups: List[List[int]],
        item_ns_groups: List[List[int]],
        user_int_feature_layout: Optional[List[Tuple[int, int, int, int]]] = None,
        item_int_feature_layout: Optional[List[Tuple[int, int, int, int]]] = None,
        user_dense_feature_layout: Optional[List[Tuple[int, int, int]]] = None,
        # Model hyperparameters
        d_model: int = 64,
        emb_dim: int = 64,
        num_queries: int = 1,
        num_hyformer_blocks: int = 2,
        num_heads: int = 4,
        seq_encoder_type: str = 'transformer',
        hidden_mult: int = 4,
        dropout_rate: float = 0.01,
        seq_top_k: int = 50,
        seq_causal: bool = False,
        action_num: int = 1,
        num_time_buckets: int = 65,
        use_time_context: bool = False,
        time_context_version: str = 'absolute',
        seq_pooling: str = 'mean',
        seq_time_embedding_mode: str = 'shared',
        use_seq_activity_context: bool = False,
        rank_mixer_mode: str = 'full',
        use_rope: bool = False,
        rope_base: float = 10000.0,
        emb_skip_threshold: int = 0,
        seq_id_threshold: int = 10000,
        # NS tokenizer variant
        ns_tokenizer_type: str = 'rankmixer',
        user_ns_tokens: int = 0,
        item_ns_tokens: int = 0,
        semantic_token_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.emb_dim = emb_dim
        self.action_num = action_num
        self.num_queries = num_queries
        self.seq_domains = sorted(seq_vocab_sizes.keys())  # deterministic order
        self.num_sequences = len(self.seq_domains)
        self.num_time_buckets = num_time_buckets
        self.use_time_context = use_time_context
        if time_context_version not in ('absolute', 'relative'):
            raise ValueError(f"Unknown time_context_version: {time_context_version}")
        if seq_time_embedding_mode not in ('shared', 'domain'):
            raise ValueError(f"Unknown seq_time_embedding_mode: {seq_time_embedding_mode}")
        self.time_context_version = time_context_version
        self.seq_pooling = seq_pooling
        self.seq_time_embedding_mode = seq_time_embedding_mode
        self.use_seq_activity_context = use_seq_activity_context
        self.rank_mixer_mode = rank_mixer_mode
        self.use_rope = use_rope
        self.emb_skip_threshold = emb_skip_threshold
        self.seq_id_threshold = seq_id_threshold
        self.ns_tokenizer_type = ns_tokenizer_type

        # ================== NS Tokens Construction ==================

        if ns_tokenizer_type == 'group':
            # Original: one NS token per group
            self.user_ns_tokenizer = GroupNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_user_ns = len(user_ns_groups)

            self.item_ns_tokenizer = GroupNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_item_ns = len(item_ns_groups)
        elif ns_tokenizer_type == 'rankmixer':
            # RankMixer paper style: all embeddings cat → split → project
            # 0 means auto: fall back to group count
            if user_ns_tokens <= 0:
                user_ns_tokens = len(user_ns_groups)
            if item_ns_tokens <= 0:
                item_ns_tokens = len(item_ns_groups)
            self.user_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=user_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_user_ns = user_ns_tokens

            self.item_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=item_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_item_ns = item_ns_tokens
        elif ns_tokenizer_type == 'semantic_v2':
            if (
                user_int_feature_layout is None
                or item_int_feature_layout is None
                or user_dense_feature_layout is None
            ):
                raise ValueError(
                    "ns_tokenizer_type='semantic_v2' requires "
                    "user_int_feature_layout, item_int_feature_layout, "
                    "and user_dense_feature_layout"
                )
            self.user_ns_tokenizer = SemanticUserNSTokenizerV2(
                user_int_feature_layout=user_int_feature_layout,
                user_dense_feature_layout=user_dense_feature_layout,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
                semantic_token_dropout=semantic_token_dropout,
            )
            self.item_ns_tokenizer = SemanticItemNSTokenizerV2(
                item_int_feature_layout=item_int_feature_layout,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
                semantic_token_dropout=semantic_token_dropout,
            )
            num_user_ns = self.user_ns_tokenizer.num_tokens
            num_item_ns = self.item_ns_tokenizer.num_tokens
            if user_ns_tokens > 0 and user_ns_tokens != num_user_ns:
                raise ValueError(
                    f"semantic_v2 produces {num_user_ns} user tokens; "
                    f"got user_ns_tokens={user_ns_tokens}"
                )
            if item_ns_tokens > 0 and item_ns_tokens != num_item_ns:
                raise ValueError(
                    f"semantic_v2 produces {num_item_ns} item tokens; "
                    f"got item_ns_tokens={item_ns_tokens}"
                )
        else:
            raise ValueError(f"Unknown ns_tokenizer_type: {ns_tokenizer_type}")

        # User dense feature projection (if available)
        self.has_user_dense = user_dense_dim > 0 and ns_tokenizer_type != 'semantic_v2'
        if self.has_user_dense:
            self.user_dense_proj = nn.Sequential(
                nn.Linear(user_dense_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # Item dense feature projection (if available)
        self.has_item_dense = item_dense_dim > 0
        if self.has_item_dense:
            self.item_dense_proj = nn.Sequential(
                nn.Linear(item_dense_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # Total NS token count
        self.num_ns = (num_user_ns + (1 if self.has_user_dense else 0)
                       + num_item_ns + (1 if self.has_item_dense else 0))

        # ================== Check d_model % T == 0 constraint (full mode only) ==================
        T = num_queries * self.num_sequences + self.num_ns
        if rank_mixer_mode == 'full' and d_model % T != 0:
            valid_T_values = [t for t in range(1, d_model + 1) if d_model % t == 0]
            raise ValueError(
                f"d_model={d_model} must be divisible by T=num_queries*num_sequences+num_ns="
                f"{num_queries}*{self.num_sequences}+{self.num_ns}={T}. "
                f"Valid T values for d_model={d_model}: {valid_T_values}"
            )

        # ================== Seq Tokens Embedding ==================
        # seq_id_threshold decides which features inside the seq tokenizer are
        # treated as id features (they receive extra dropout). It is fully
        # independent of emb_skip_threshold (which skips Embedding creation).
        self.seq_id_emb_dropout = nn.Dropout(dropout_rate * 2)

        def _make_seq_embs(vocab_sizes):
            """Create embedding list, returning None for features skipped via
            emb_skip_threshold or with no vocab info (vs<=0)."""
            embs_raw = []
            for vs in vocab_sizes:
                skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
                if skip:
                    embs_raw.append(None)
                else:
                    embs_raw.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
            module_list = nn.ModuleList([e for e in embs_raw if e is not None])
            # Map from position index to real index in module_list (-1 if skipped)
            index_map = []
            real_idx = 0
            for e in embs_raw:
                if e is not None:
                    index_map.append(real_idx)
                    real_idx += 1
                else:
                    index_map.append(-1)
            is_id = [int(vs) > seq_id_threshold for vs in vocab_sizes]
            return module_list, index_map, is_id

        # ================== Dynamic Sequence Embeddings ==================
        self._seq_embs = nn.ModuleDict()
        self._seq_emb_index = {}    # domain -> index_map
        self._seq_is_id = {}        # domain -> is_id list
        self._seq_vocab_sizes = {}  # domain -> vocab_sizes list
        self._seq_proj = nn.ModuleDict()

        for domain in self.seq_domains:
            vs = seq_vocab_sizes[domain]
            embs, idx_map, is_id = _make_seq_embs(vs)
            self._seq_embs[domain] = embs
            self._seq_emb_index[domain] = idx_map
            self._seq_is_id[domain] = is_id
            self._seq_vocab_sizes[domain] = vs
            self._seq_proj[domain] = nn.Sequential(
                nn.Linear(len(vs) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # ================== Time Interval Bucket Embedding (optional) ==================
        if num_time_buckets > 0:
            if seq_time_embedding_mode == 'domain':
                self.time_embedding = nn.ModuleDict({
                    domain: nn.Embedding(num_time_buckets, d_model, padding_idx=0)
                    for domain in self.seq_domains
                })
            else:
                self.time_embedding = nn.Embedding(num_time_buckets, d_model, padding_idx=0)

        # Exposure-time context is added only to the existing user dense token,
        # so it does not change num_ns or the RankMixer token-count constraint.
        if use_time_context:
            if time_context_version == 'relative':
                self.relative_time_embeddings = nn.ModuleList([
                    nn.Embedding(17, d_model, padding_idx=0),
                    nn.Embedding(17, d_model, padding_idx=0),
                    nn.Embedding(9, d_model, padding_idx=0),
                    nn.Embedding(9, d_model, padding_idx=0),
                ])
            else:
                self.hour_embedding = nn.Embedding(24, d_model)
                self.dayofweek_embedding = nn.Embedding(7, d_model)
                self.daypart_embedding = nn.Embedding(4, d_model)
            self.time_context_norm = nn.LayerNorm(d_model)

        if use_seq_activity_context:
            self.seq_activity_proj = nn.Sequential(
                nn.Linear(self.num_sequences * 4, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )

        # ================== HyFormer Components ==================
        # MultiSeqQueryGenerator
        self.query_generator = MultiSeqQueryGenerator(
            d_model=d_model,
            num_ns=self.num_ns,
            num_queries=num_queries,
            num_sequences=self.num_sequences,
            hidden_mult=hidden_mult,
            seq_pooling=seq_pooling,
        )

        # MultiSeqHyFormerBlock stack
        self.blocks = nn.ModuleList([
            MultiSeqHyFormerBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_queries=num_queries,
                num_ns=self.num_ns,
                num_sequences=self.num_sequences,
                seq_encoder_type=seq_encoder_type,
                hidden_mult=hidden_mult,
                dropout=dropout_rate,
                top_k=seq_top_k,
                causal=seq_causal,
                rank_mixer_mode=rank_mixer_mode,
            )
            for _ in range(num_hyformer_blocks)
        ])

        # ================== RoPE ==================
        if use_rope:
            head_dim = d_model // num_heads
            self.rotary_emb = RotaryEmbedding(dim=head_dim, base=rope_base)
        else:
            self.rotary_emb = None

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(num_queries * self.num_sequences * d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Dropout
        self.emb_dropout = nn.Dropout(dropout_rate)

        # Classifier
        self.clsfier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, action_num)
        )

        # Initialize parameters
        self._init_params()

        # Log emb_skip_threshold filtering stats
        if emb_skip_threshold > 0:
            def _count_filtered(vocab_sizes, emb_index):
                filtered = sum(1 for idx in emb_index if idx == -1)
                return filtered, len(vocab_sizes)
            for domain in self.seq_domains:
                f, t = _count_filtered(self._seq_vocab_sizes[domain], self._seq_emb_index[domain])
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {domain} skipped {f}/{t} features")
            for name, tokenizer in [
                ("user_ns", self.user_ns_tokenizer),
                ("item_ns", self.item_ns_tokenizer),
            ]:
                if hasattr(tokenizer, "filter_stats"):
                    f, t = tokenizer.filter_stats()
                else:
                    f = sum(1 for idx in tokenizer._emb_index if idx == -1)
                    t = len(tokenizer._emb_index)
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {name} skipped {f}/{t} features")

    def _init_params(self) -> None:
        """Applies Xavier initialization to all embedding weights."""
        for domain in self.seq_domains:
            for emb in self._seq_embs[domain]:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        for tokenizer in [self.user_ns_tokenizer, self.item_ns_tokenizer]:
            if hasattr(tokenizer, "iter_id_embeddings"):
                embeddings = tokenizer.iter_id_embeddings()
            else:
                embeddings = tokenizer.embs
            for emb in embeddings:
                nn.init.xavier_normal_(emb.weight.data)
                if emb.padding_idx is not None:
                    emb.weight.data[emb.padding_idx, :] = 0

        if self.num_time_buckets > 0:
            if self.seq_time_embedding_mode == 'domain':
                for emb in self.time_embedding.values():
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
            else:
                nn.init.xavier_normal_(self.time_embedding.weight.data)
                self.time_embedding.weight.data[0, :] = 0

        if self.use_time_context:
            if self.time_context_version == 'relative':
                time_embs = self.relative_time_embeddings
            else:
                time_embs = [
                    self.hour_embedding,
                    self.dayofweek_embedding,
                    self.daypart_embedding,
                ]
            for emb in time_embs:
                nn.init.xavier_normal_(emb.weight.data)
                if emb.padding_idx is not None:
                    emb.weight.data[emb.padding_idx, :] = 0

    def reinit_high_cardinality_params(
        self, cardinality_threshold: int = 10000
    ) -> "set[int]":
        """Reinitializes only high-cardinality embeddings.

        Preserves low-cardinality and time feature embeddings.

        Args:
            cardinality_threshold: Only embeddings with vocab_size exceeding
                this value are reinitialized.

        Returns:
            A set of data_ptr() values for reinitialized parameters.
        """
        reinit_count = 0
        skip_count = 0
        reinit_ptrs = set()

        for emb_list, vocab_sizes, emb_index in [
            (self._seq_embs[d], self._seq_vocab_sizes[d], self._seq_emb_index[d])
            for d in self.seq_domains
        ]:
            for i, vs in enumerate(vocab_sizes):
                real_idx = emb_index[i]
                if real_idx == -1:
                    # Skipped by emb_skip_threshold, no embedding to reinit
                    continue
                emb = emb_list[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        for tokenizer in [self.user_ns_tokenizer, self.item_ns_tokenizer]:
            if hasattr(tokenizer, "iter_reinit_embeddings"):
                reinit_iter = tokenizer.iter_reinit_embeddings()
            else:
                reinit_iter = []
                for i, (vs, _, _) in enumerate(tokenizer.feature_specs):
                    real_idx = tokenizer._emb_index[i]
                    if real_idx != -1:
                        reinit_iter.append((vs, tokenizer.embs[real_idx]))
            for vs, emb in reinit_iter:
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    if emb.padding_idx is not None:
                        emb.weight.data[emb.padding_idx, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        # time_embedding is always preserved
        if self.num_time_buckets > 0:
            skip_count += self.num_sequences if self.seq_time_embedding_mode == 'domain' else 1
        if self.use_time_context:
            skip_count += 4 if self.time_context_version == 'relative' else 3

        logging.info(f"Re-initialized {reinit_count} high-cardinality Embeddings "
                     f"(vocab>{cardinality_threshold}), kept {skip_count}")
        return reinit_ptrs

    def get_sparse_params(self) -> List[nn.Parameter]:
        """Returns all embedding table parameters (optimized with Adagrad)."""
        sparse_params = set()
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                sparse_params.add(module.weight.data_ptr())
        return [p for p in self.parameters() if p.data_ptr() in sparse_params]

    def get_dense_params(self) -> List[nn.Parameter]:
        """Returns all non-embedding parameters (optimized with AdamW)."""
        sparse_ptrs = {p.data_ptr() for p in self.get_sparse_params()}
        return [p for p in self.parameters() if p.data_ptr() not in sparse_ptrs]

    def _embed_seq_domain(
        self,
        domain: str,
        seq: torch.Tensor,
        sideinfo_embs: nn.ModuleList,
        proj: nn.Module,
        is_id: List[bool],
        emb_index: List[int],
        time_bucket_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Embeds a sequence domain by concatenating sideinfo embeddings and projecting to d_model."""
        B, S, L = seq.shape
        emb_list = []
        for i in range(S):
            real_idx = emb_index[i] if i < len(emb_index) else -1
            if real_idx == -1:
                # Feature skipped by emb_skip_threshold: output zero vector
                emb_list.append(seq.new_zeros(B, L, self.emb_dim, dtype=torch.float))
            else:
                emb = sideinfo_embs[real_idx]
                e = emb(seq[:, i, :])  # (B, L, emb_dim)
                if is_id[i] and self.training:
                    e = self.seq_id_emb_dropout(e)
                emb_list.append(e)
        cat_emb = torch.cat(emb_list, dim=-1)  # (B, L, S*emb_dim)
        token_emb = F.gelu(proj(cat_emb))  # (B, L, D)

        # Add time bucket embedding (all-zero ids produce zero vectors via padding_idx=0)
        if self.num_time_buckets > 0:
            if self.seq_time_embedding_mode == 'domain':
                token_emb = token_emb + self.time_embedding[domain](time_bucket_ids)
            else:
                token_emb = token_emb + self.time_embedding(time_bucket_ids)

        return token_emb

    def _time_context_embedding(
        self,
        timestamps: torch.Tensor,
        time_context_feats: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Build exposure-time context, using relative buckets for v2."""
        if self.time_context_version == 'relative':
            if time_context_feats is None:
                time_context_feats = torch.zeros(
                    timestamps.shape[0], 4, dtype=torch.long, device=timestamps.device)
            feats = time_context_feats.long().to(timestamps.device)
            pos = feats[:, 0].clamp(0, 16)
            rev = feats[:, 1].clamp(0, 16)
            density = feats[:, 2].clamp(0, 8)
            coarse_hour = feats[:, 3].clamp(0, 8)
            emb = (
                self.relative_time_embeddings[0](pos)
                + self.relative_time_embeddings[1](rev)
                + self.relative_time_embeddings[2](density)
                + self.relative_time_embeddings[3](coarse_hour)
            )
            return self.time_context_norm(emb)

        # Backward-compatible absolute periodic context for older checkpoints.
        ts = timestamps.long().clamp(min=0)
        hour = torch.div(ts, 3600, rounding_mode='floor') % 24
        day = torch.div(ts, 86400, rounding_mode='floor')
        dayofweek = (day + 3) % 7
        daypart = (hour // 6).clamp(max=3)
        emb = (
            self.hour_embedding(hour)
            + self.dayofweek_embedding(dayofweek)
            + self.daypart_embedding(daypart)
        )
        return self.time_context_norm(emb)

    def _seq_activity_embedding(self, seq_time_buckets: dict) -> torch.Tensor:
        """Summarize per-domain recency activity without adding NS tokens."""
        feats = []
        for domain in self.seq_domains:
            tb = seq_time_buckets[domain]
            valid = tb > 0
            valid_count = valid.sum(dim=1)
            h1_count = (valid & (tb <= 31)).sum(dim=1)
            d1_count = (valid & (tb <= 48)).sum(dim=1)

            def _count_bucket(count: torch.Tensor) -> torch.Tensor:
                bucket = torch.floor(torch.log2(count.to(torch.float32) + 1.0))
                return bucket.clamp(0.0, 8.0) / 8.0

            max_bucket = max(float(self.num_time_buckets - 1), 1.0)
            fill_value = self.num_time_buckets if self.num_time_buckets > 0 else 1
            filled = torch.where(valid, tb, torch.full_like(tb, fill_value))
            latest = filled.min(dim=1).values.to(torch.float32)
            has_event = valid.any(dim=1)
            latest = torch.where(
                has_event, latest.clamp(1.0, max_bucket) / max_bucket,
                torch.zeros_like(latest))

            feats.extend([
                _count_bucket(valid_count),
                _count_bucket(h1_count),
                _count_bucket(d1_count),
                latest,
            ])
        activity = torch.stack(feats, dim=1)
        return self.seq_activity_proj(activity)

    def _make_padding_mask(
        self, seq_len: torch.Tensor, max_len: int
    ) -> torch.Tensor:
        """Generates a padding mask from sequence lengths."""
        device = seq_len.device
        idx = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
        return idx >= seq_len.unsqueeze(1)  # (B, max_len)

    def _run_multi_seq_blocks(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_masks_list: list,
        apply_dropout: bool = True
    ) -> torch.Tensor:
        """Runs the multi-sequence block stack with dropout and output projection."""
        if apply_dropout:
            q_tokens_list = [self.emb_dropout(q) for q in q_tokens_list]
            ns_tokens = self.emb_dropout(ns_tokens)
            seq_tokens_list = [self.emb_dropout(s) for s in seq_tokens_list]

        curr_qs = q_tokens_list
        curr_ns = ns_tokens
        curr_seqs = seq_tokens_list
        curr_masks = seq_masks_list

        for block in self.blocks:
            # Precompute RoPE cos/sin for each sequence
            rope_cos_list = None
            rope_sin_list = None
            if self.rotary_emb is not None:
                rope_cos_list = []
                rope_sin_list = []
                device = curr_seqs[0].device
                for seq_i in curr_seqs:
                    seq_len = seq_i.shape[1]
                    cos, sin = self.rotary_emb(seq_len, device)
                    rope_cos_list.append(cos)
                    rope_sin_list.append(sin)

            curr_qs, curr_ns, curr_seqs, curr_masks = block(
                q_tokens_list=curr_qs,
                ns_tokens=curr_ns,
                seq_tokens_list=curr_seqs,
                seq_padding_masks=curr_masks,
                rope_cos_list=rope_cos_list,
                rope_sin_list=rope_sin_list,
            )

        # Output: concatenate all sequences' Q tokens then project via MLP
        B = curr_qs[0].shape[0]
        all_q = torch.cat(curr_qs, dim=1)  # (B, Nq*S, D)
        output = all_q.view(B, -1)  # (B, Nq*S*D)
        output = self.output_proj(output)  # (B, D)

        return output

    def forward(self, inputs: ModelInput) -> torch.Tensor:
        """Runs the forward pass of the PCVRHyFormer model."""
        # 1. NS tokens: grouped projection
        if self.ns_tokenizer_type == 'semantic_v2':
            user_ns = self.user_ns_tokenizer(
                inputs.user_int_feats, inputs.user_dense_feats)
        else:
            user_ns = self.user_ns_tokenizer(inputs.user_int_feats)   # (B, num_user_groups, D)
        item_ns = self.item_ns_tokenizer(inputs.item_int_feats)   # (B, num_item_groups, D)

        ns_parts = [user_ns]
        if self.has_user_dense:
            user_dense_tok = F.silu(self.user_dense_proj(inputs.user_dense_feats)).unsqueeze(1)  # (B, 1, D)
            if self.use_time_context:
                user_dense_tok = user_dense_tok + self._time_context_embedding(
                    inputs.timestamps, inputs.time_context_feats).unsqueeze(1)
            if self.use_seq_activity_context:
                user_dense_tok = user_dense_tok + self._seq_activity_embedding(
                    inputs.seq_time_buckets).unsqueeze(1)
            ns_parts.append(user_dense_tok)
        ns_parts.append(item_ns)
        if self.has_item_dense:
            item_dense_tok = F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)  # (B, 1, D)
            ns_parts.append(item_dense_tok)

        ns_tokens = torch.cat(ns_parts, dim=1)  # (B, num_ns, D)

        # 2. Embed each sequence domain (dynamic)
        seq_tokens_list = []
        seq_masks_list = []
        seq_time_bucket_list = []
        for domain in self.seq_domains:
            time_bucket_ids = inputs.seq_time_buckets[domain]
            tokens = self._embed_seq_domain(
                domain,
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                time_bucket_ids)
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)
            seq_time_bucket_list.append(time_bucket_ids)

        # 3. Generate independent Q tokens per sequence via MultiSeqQueryGenerator
        q_tokens_list = self.query_generator(
            ns_tokens, seq_tokens_list, seq_masks_list, seq_time_bucket_list)

        # 4. Dropout + MultiSeqHyFormerBlock stack + output projection
        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=self.training
        )

        # 5. Classifier
        logits = self.clsfier(output)  # (B, action_num)
        return logits

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs inference without dropout, returning both logits and embeddings."""
        # Reuses forward logic but without dropout
        if self.ns_tokenizer_type == 'semantic_v2':
            user_ns = self.user_ns_tokenizer(
                inputs.user_int_feats, inputs.user_dense_feats)
        else:
            user_ns = self.user_ns_tokenizer(inputs.user_int_feats)
        item_ns = self.item_ns_tokenizer(inputs.item_int_feats)

        ns_parts = [user_ns]
        if self.has_user_dense:
            user_dense_tok = F.silu(self.user_dense_proj(inputs.user_dense_feats)).unsqueeze(1)
            if self.use_time_context:
                user_dense_tok = user_dense_tok + self._time_context_embedding(
                    inputs.timestamps, inputs.time_context_feats).unsqueeze(1)
            if self.use_seq_activity_context:
                user_dense_tok = user_dense_tok + self._seq_activity_embedding(
                    inputs.seq_time_buckets).unsqueeze(1)
            ns_parts.append(user_dense_tok)
        ns_parts.append(item_ns)
        if self.has_item_dense:
            item_dense_tok = F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)
            ns_parts.append(item_dense_tok)

        ns_tokens = torch.cat(ns_parts, dim=1)

        seq_tokens_list = []
        seq_masks_list = []
        seq_time_bucket_list = []
        for domain in self.seq_domains:
            time_bucket_ids = inputs.seq_time_buckets[domain]
            tokens = self._embed_seq_domain(
                domain,
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                time_bucket_ids)
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)
            seq_time_bucket_list.append(time_bucket_ids)

        q_tokens_list = self.query_generator(
            ns_tokens, seq_tokens_list, seq_masks_list, seq_time_bucket_list)

        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=False
        )

        logits = self.clsfier(output)
        return logits, output
