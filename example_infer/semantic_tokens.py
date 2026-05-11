"""Semantic non-sequence tokenizers for aligned PCVR features."""

import logging
from typing import Dict, Iterator, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


IntFeatureLayout = List[Tuple[int, int, int, int]]
DenseFeatureLayout = List[Tuple[int, int, int]]


class AlignedPair62TokenEncoder(nn.Module):
    """Compresses user_int/user_dense 62~66 aligned slots into one token."""

    PAIRED_FIDS = (62, 63, 64, 65, 66)

    def __init__(
        self,
        user_int_feature_layout: IntFeatureLayout,
        user_dense_feature_layout: DenseFeatureLayout,
        emb_dim: int,
        d_model: int,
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

        self.max_pair_len = max(self.int_layout[fid][2] for fid in self.PAIRED_FIDS)
        self.id_embs = nn.ModuleList([
            nn.Embedding(self.int_layout[fid][0] + 1, emb_dim, padding_idx=0)
            for fid in self.PAIRED_FIDS
        ])
        self.fid_emb = nn.Embedding(len(self.PAIRED_FIDS), emb_dim)
        self.pos_emb = nn.Embedding(self.max_pair_len, emb_dim)
        self.value_proj = nn.Sequential(
            nn.Linear(1, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.slot_proj = nn.Sequential(
            nn.Linear(emb_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.attn_score = nn.Linear(d_model, 1)
        self.num_tokens = 1
        logging.info(
            "AlignedPair62TokenEncoder fids=%s max_pair_len=%s",
            self.PAIRED_FIDS,
            self.max_pair_len,
        )

    def _validate_layout(self) -> None:
        for fid in self.PAIRED_FIDS:
            if fid not in self.int_layout:
                raise ValueError(f"user_int_feats_{fid} missing for aligned 62~66 token")
            if fid not in self.dense_layout:
                raise ValueError(f"user_dense_feats_{fid} missing for aligned 62~66 token")
            vocab_size, _, int_len = self.int_layout[fid]
            _, dense_len = self.dense_layout[fid]
            if vocab_size <= 0:
                raise ValueError(f"user_int_feats_{fid} has invalid vocab_size={vocab_size}")
            if int_len <= 0:
                raise ValueError(f"user_int_feats_{fid} has empty aligned slots")
            if int_len != dense_len:
                raise ValueError(
                    f"user_int_feats_{fid} length={int_len} does not match "
                    f"user_dense_feats_{fid} length={dense_len}"
                )

    def forward(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> torch.Tensor:
        slot_tokens = []
        slot_masks = []
        for fid_idx, fid in enumerate(self.PAIRED_FIDS):
            _, int_offset, length = self.int_layout[fid]
            dense_offset, _ = self.dense_layout[fid]
            ids = user_int_feats[:, int_offset:int_offset + length].long()
            vals = user_dense_feats[:, dense_offset:dense_offset + length].float()

            id_emb = self.id_embs[fid_idx](ids.clamp(min=0))
            val_emb = self.value_proj(torch.log1p(vals.clamp(min=0.0)).unsqueeze(-1))
            fid_ids = torch.full_like(ids, fid_idx)
            fid_emb = self.fid_emb(fid_ids)
            pos_ids = torch.arange(length, device=ids.device).unsqueeze(0).expand_as(ids)
            pos_emb = self.pos_emb(pos_ids)

            slot = id_emb + val_emb + fid_emb + pos_emb
            slot = F.silu(self.slot_proj(slot))
            active = (ids != 0) | (vals.abs() > 0)
            slot_tokens.append(slot)
            slot_masks.append(active)

        all_slots = torch.cat(slot_tokens, dim=1)
        active_mask = torch.cat(slot_masks, dim=1)
        scores = self.attn_score(all_slots).squeeze(-1).masked_fill(~active_mask, -1e4)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        token = (all_slots * weights).sum(dim=1)
        token = token * active_mask.any(dim=1, keepdim=True).to(token.dtype)
        return token.unsqueeze(1)

    def iter_id_embeddings(self) -> Iterator[nn.Embedding]:
        yield from self.id_embs

    def iter_reinit_embeddings(self) -> Iterator[Tuple[int, nn.Embedding]]:
        for fid, emb in zip(self.PAIRED_FIDS, self.id_embs):
            yield self.int_layout[fid][0], emb

    def filter_stats(self) -> Tuple[int, int]:
        return 0, len(self.PAIRED_FIDS)


class _GroupedIntTokenizer(nn.Module):
    """Projects fid groups to one token per group without splitting boundaries."""

    def __init__(
        self,
        feature_layout: IntFeatureLayout,
        fid_groups: Sequence[Sequence[int]],
        emb_dim: int,
        d_model: int,
        emb_skip_threshold: int = 0,
    ) -> None:
        super().__init__()
        self.feature_specs = [
            (int(vocab_size), int(offset), int(length))
            for _, vocab_size, offset, length in feature_layout
        ]
        self.fid_to_idx = {
            int(fid): i for i, (fid, _, _, _) in enumerate(feature_layout)
        }
        self.groups = self._groups_to_indices(fid_groups)
        self.emb_dim = emb_dim

        embs = []
        for _, vocab_size, _, _ in feature_layout:
            skip = (
                int(vocab_size) <= 0
                or (emb_skip_threshold > 0 and int(vocab_size) > emb_skip_threshold)
            )
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vocab_size) + 1, emb_dim, padding_idx=0))

        self.embs = nn.ModuleList([emb for emb in embs if emb is not None])
        self._emb_index = []
        real_idx = 0
        for emb in embs:
            if emb is None:
                self._emb_index.append(-1)
            else:
                self._emb_index.append(real_idx)
                real_idx += 1

        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(group) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for group in self.groups
        ])

    def _groups_to_indices(
        self,
        fid_groups: Sequence[Sequence[int]],
    ) -> List[List[int]]:
        groups: List[List[int]] = []
        for group in fid_groups:
            idx_group = []
            for fid in group:
                if int(fid) not in self.fid_to_idx:
                    raise ValueError(f"semantic tokenizer missing int fid {fid}")
                idx_group.append(self.fid_to_idx[int(fid)])
            groups.append(idx_group)
        return groups

    def _embed_feature(self, int_feats: torch.Tensor, fid_idx: int) -> torch.Tensor:
        vocab_size, offset, length = self.feature_specs[fid_idx]
        emb_real_idx = self._emb_index[fid_idx]
        if emb_real_idx == -1:
            return int_feats.new_zeros(int_feats.shape[0], self.emb_dim)

        emb_layer = self.embs[emb_real_idx]
        if length == 1:
            return emb_layer(int_feats[:, offset].long())

        vals = int_feats[:, offset:offset + length].long()
        emb_all = emb_layer(vals)
        mask = (vals != 0).float().unsqueeze(-1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return (emb_all * mask).sum(dim=1) / denom

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        tokens = []
        for group, proj in zip(self.groups, self.group_projs):
            fid_embs = [self._embed_feature(int_feats, fid_idx) for fid_idx in group]
            token = F.silu(proj(torch.cat(fid_embs, dim=-1))).unsqueeze(1)
            tokens.append(token)
        return torch.cat(tokens, dim=1)

    def iter_id_embeddings(self) -> Iterator[nn.Embedding]:
        yield from self.embs

    def iter_reinit_embeddings(self) -> Iterator[Tuple[int, nn.Embedding]]:
        for idx, (vocab_size, _, _) in enumerate(self.feature_specs):
            real_idx = self._emb_index[idx]
            if real_idx != -1:
                yield int(vocab_size), self.embs[real_idx]

    def filter_stats(self) -> Tuple[int, int]:
        return sum(1 for idx in self._emb_index if idx == -1), len(self._emb_index)


class SemanticUserNSTokenizer(nn.Module):
    """Builds semantically aligned user NS tokens before the backbone."""

    PAIRED_FIDS = (62, 63, 64, 65, 66)
    PROFILE_FIDS = (89, 90, 91)
    PROFILE_LEN = 10
    DENSE_VECTOR_FIDS = (61, 87)
    REMAINING_GROUPS = (
        (1, 48, 49, 50, 51, 52, 55, 58, 59, 82, 92, 93),
        (3, 4, 53, 54, 56, 57, 86),
        (15, 60, 80, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109),
    )

    def __init__(
        self,
        user_int_feature_layout: IntFeatureLayout,
        user_dense_feature_layout: DenseFeatureLayout,
        emb_dim: int,
        d_model: int,
        emb_skip_threshold: int = 0,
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

        self.paired_id_embs = nn.ModuleList([
            nn.Embedding(self.int_layout[fid][0] + 1, emb_dim, padding_idx=0)
            for fid in self.PAIRED_FIDS
        ])
        self.profile_id_embs = nn.ModuleList([
            nn.Embedding(self.int_layout[fid][0] + 2, emb_dim, padding_idx=0)
            for fid in self.PROFILE_FIDS
        ])
        self.paired_fid_emb = nn.Embedding(len(self.PAIRED_FIDS), emb_dim)
        self.profile_fid_emb = nn.Embedding(len(self.PROFILE_FIDS), emb_dim)
        self.profile_pos_emb = nn.Embedding(self.PROFILE_LEN, emb_dim)

        self.paired_value_proj = nn.Sequential(
            nn.Linear(1, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.profile_value_proj = nn.Sequential(
            nn.Linear(1, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.paired_fusion = nn.Sequential(
            nn.Linear(emb_dim * 3, d_model),
            nn.LayerNorm(d_model),
        )
        self.profile_fusion = nn.Sequential(
            nn.Linear(emb_dim * 4, d_model),
            nn.LayerNorm(d_model),
        )
        self.paired_attn = nn.ModuleList([
            nn.Linear(d_model, 1) for _ in self.PAIRED_FIDS
        ])

        self.dense_vector_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.dense_layout[fid][1], d_model),
                nn.LayerNorm(d_model),
            )
            for fid in self.DENSE_VECTOR_FIDS
        ])
        self.remaining_tokenizer = _GroupedIntTokenizer(
            feature_layout=user_int_feature_layout,
            fid_groups=self.REMAINING_GROUPS,
            emb_dim=emb_dim,
            d_model=d_model,
            emb_skip_threshold=emb_skip_threshold,
        )
        self.num_tokens = (
            len(self.PAIRED_FIDS)
            + len(self.PROFILE_FIDS)
            + len(self.DENSE_VECTOR_FIDS)
            + len(self.REMAINING_GROUPS)
        )
        logging.info("SemanticUserNSTokenizer tokens=%s", self.num_tokens)

    def _validate_layout(self) -> None:
        for fid in self.PAIRED_FIDS + self.PROFILE_FIDS:
            if fid not in self.int_layout:
                raise ValueError(f"user_int_feats_{fid} missing for semantic tokens")
            if fid not in self.dense_layout:
                raise ValueError(f"user_dense_feats_{fid} missing for semantic tokens")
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
                raise ValueError(f"user_dense_feats_{fid} missing for semantic tokens")
            if self.dense_layout[fid][1] <= 0:
                raise ValueError(f"user_dense_feats_{fid} has empty dense vector")

    def _paired_tokens(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> List[torch.Tensor]:
        tokens = []
        for idx, fid in enumerate(self.PAIRED_FIDS):
            _, int_offset, length = self.int_layout[fid]
            dense_offset, _ = self.dense_layout[fid]
            ids = user_int_feats[:, int_offset:int_offset + length].long()
            vals = user_dense_feats[:, dense_offset:dense_offset + length].float()

            id_emb = self.paired_id_embs[idx](ids)
            val_emb = self.paired_value_proj(torch.log1p(vals.clamp(min=0.0)).unsqueeze(-1))
            fid_ids = torch.full((ids.shape[0], length), idx, device=ids.device, dtype=torch.long)
            fid_emb = self.paired_fid_emb(fid_ids)

            pair = F.silu(self.paired_fusion(torch.cat([id_emb, val_emb, fid_emb], dim=-1)))
            active = (ids != 0) | (vals.abs() > 0)
            scores = self.paired_attn[idx](pair).squeeze(-1).masked_fill(~active, -1e4)
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)
            token = (pair * weights).sum(dim=1)
            token = token * active.any(dim=1, keepdim=True).float()
            tokens.append(token.unsqueeze(1))
        return tokens

    def _profile_tokens(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> List[torch.Tensor]:
        tokens = []
        pos_ids = torch.arange(self.PROFILE_LEN, device=user_int_feats.device)
        pos_emb = self.profile_pos_emb(pos_ids).unsqueeze(0)
        for idx, fid in enumerate(self.PROFILE_FIDS):
            _, int_offset, length = self.int_layout[fid]
            dense_offset, _ = self.dense_layout[fid]
            ids = user_int_feats[:, int_offset:int_offset + length].long()
            vals = user_dense_feats[:, dense_offset:dense_offset + length].float()

            id_emb = self.profile_id_embs[idx](ids.clamp(min=0) + 1)
            signed_vals = torch.sign(vals) * torch.log1p(vals.abs())
            val_emb = self.profile_value_proj(signed_vals.unsqueeze(-1))
            fid_ids = torch.full((ids.shape[0], length), idx, device=ids.device, dtype=torch.long)
            fid_emb = self.profile_fid_emb(fid_ids)

            slot = torch.cat([
                id_emb,
                val_emb,
                pos_emb.expand(ids.shape[0], -1, -1),
                fid_emb,
            ], dim=-1)
            slot = F.silu(self.profile_fusion(slot))
            token = slot.mean(dim=1)
            empty = (ids.sum(dim=1) == 0) & (vals.abs().sum(dim=1) == 0)
            token = token.masked_fill(empty.unsqueeze(-1), 0.0)
            tokens.append(token.unsqueeze(1))
        return tokens

    def _dense_vector_tokens(self, user_dense_feats: torch.Tensor) -> List[torch.Tensor]:
        tokens = []
        for fid, proj in zip(self.DENSE_VECTOR_FIDS, self.dense_vector_projs):
            offset, length = self.dense_layout[fid]
            x = user_dense_feats[:, offset:offset + length].float()
            tokens.append(F.silu(proj(x)).unsqueeze(1))
        return tokens

    def forward(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self._paired_tokens(user_int_feats, user_dense_feats)
        tokens.extend(self._profile_tokens(user_int_feats, user_dense_feats))
        tokens.extend(self._dense_vector_tokens(user_dense_feats))
        tokens.append(self.remaining_tokenizer(user_int_feats))
        return torch.cat(tokens, dim=1)

    def iter_id_embeddings(self) -> Iterator[nn.Embedding]:
        yield from self.paired_id_embs
        yield from self.profile_id_embs
        yield from self.remaining_tokenizer.iter_id_embeddings()

    def iter_reinit_embeddings(self) -> Iterator[Tuple[int, nn.Embedding]]:
        for fid, emb in zip(self.PAIRED_FIDS, self.paired_id_embs):
            yield self.int_layout[fid][0], emb
        for fid, emb in zip(self.PROFILE_FIDS, self.profile_id_embs):
            yield self.int_layout[fid][0], emb
        yield from self.remaining_tokenizer.iter_reinit_embeddings()

    def filter_stats(self) -> Tuple[int, int]:
        filtered, total = self.remaining_tokenizer.filter_stats()
        total += len(self.PAIRED_FIDS) + len(self.PROFILE_FIDS)
        return filtered, total


class SemanticItemNSTokenizer(nn.Module):
    """Builds item NS tokens by stable item attribute semantics."""

    ITEM_GROUPS = (
        (5, 6, 7, 8, 12, 16),
        (9, 10, 13, 81),
        (11, 83, 84, 85),
    )

    def __init__(
        self,
        item_int_feature_layout: IntFeatureLayout,
        emb_dim: int,
        d_model: int,
        emb_skip_threshold: int = 0,
    ) -> None:
        super().__init__()
        self.group_tokenizer = _GroupedIntTokenizer(
            feature_layout=item_int_feature_layout,
            fid_groups=self.ITEM_GROUPS,
            emb_dim=emb_dim,
            d_model=d_model,
            emb_skip_threshold=emb_skip_threshold,
        )
        self.num_tokens = len(self.ITEM_GROUPS)
        logging.info("SemanticItemNSTokenizer tokens=%s", self.num_tokens)

    def forward(self, item_int_feats: torch.Tensor) -> torch.Tensor:
        return self.group_tokenizer(item_int_feats)

    def iter_id_embeddings(self) -> Iterator[nn.Embedding]:
        yield from self.group_tokenizer.iter_id_embeddings()

    def iter_reinit_embeddings(self) -> Iterator[Tuple[int, nn.Embedding]]:
        yield from self.group_tokenizer.iter_reinit_embeddings()

    def filter_stats(self) -> Tuple[int, int]:
        return self.group_tokenizer.filter_stats()
