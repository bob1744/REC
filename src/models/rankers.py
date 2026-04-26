from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.data.schema import FeatureSchema

from .backbones import build_backbone
from .factory import register_model
from .features import FeatureBatch
from .rankmixer import RankMixerEncoder
from .sequence import LongerLiteEncoder
from .tokenizers import FeatureEncoderHub


class RankingModel(nn.Module):
    def forward(self, batch: dict[str, Any] | FeatureBatch) -> torch.Tensor:
        raise NotImplementedError


class FlatRankingModel(RankingModel):
    def __init__(
        self,
        schema: FeatureSchema,
        preprocess_stats: dict[str, Any],
        config: dict[str, Any],
        backbone_name: str,
    ) -> None:
        super().__init__()
        del schema
        model_config = config["model"]
        embedding_dim = int(model_config["embedding_dim"])
        dropout = float(model_config["dropout"])

        self.encoder_hub = FeatureEncoderHub(
            preprocess_stats=preprocess_stats,
            embedding_dim=embedding_dim,
            dropout=dropout,
            paired_token_fusion_config=model_config.get("paired_token_fusion"),
        )
        self.fusion_norm = nn.LayerNorm(self.encoder_hub.flat_dim)
        self.fusion_dropout = nn.Dropout(dropout)
        self.backbone = build_backbone(
            name=backbone_name,
            input_dim=self.encoder_hub.flat_dim,
            hidden_dims=list(model_config["hidden_dims"]),
            dropout=dropout,
            **_backbone_kwargs(model_config, default_parameterization="vector"),
        )
        output_dim = getattr(self.backbone, "output_dim", self.encoder_hub.flat_dim)
        self.output_layer = nn.Linear(output_dim, 1)

    def forward(self, batch: dict[str, Any] | FeatureBatch) -> torch.Tensor:
        bundle = self.encoder_hub(batch)
        flat = self.fusion_norm(bundle.flat)
        flat = self.fusion_dropout(flat)
        hidden = self.backbone(flat)
        return self.output_layer(hidden).squeeze(-1)


class DINAttentionPooling(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = embedding_dim * 4
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.PReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, 1))
        self.activation_unit = nn.Sequential(*layers)

    def forward(self, sequence_tokens: torch.Tensor, target_token: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        target = target_token.unsqueeze(1).expand_as(sequence_tokens)
        activation_input = torch.cat(
            [sequence_tokens, target, sequence_tokens - target, sequence_tokens * target],
            dim=-1,
        )
        scores = self.activation_unit(activation_input).squeeze(-1)
        scores = scores.masked_fill(~mask, -1.0e9)
        weights = torch.softmax(scores, dim=1) * mask.float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
        return torch.sum(sequence_tokens * weights.unsqueeze(-1), dim=1)


class DCNv2DINModel(RankingModel):
    def __init__(self, schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> None:
        super().__init__()
        del schema
        model_config = config["model"]
        embedding_dim = int(model_config["embedding_dim"])
        dropout = float(model_config["dropout"])

        din_config = dict(model_config.get("din", {}))
        self.sequence_source = str(din_config.get("sequence_source", "domain_event"))
        if self.sequence_source not in {"field", "domain_event"}:
            raise ValueError(f"Unsupported DIN sequence_source: {self.sequence_source}")

        self.sequence_feature_names = list(preprocess_stats.get("sequence_feature_names", []))
        self.domain_names = _sequence_domains_from_features(self.sequence_feature_names)
        if self.sequence_source == "domain_event" and self.domain_names:
            self.din_group_names = list(self.domain_names)
        else:
            self.din_group_names = list(self.sequence_feature_names)

        paired_config = dict(model_config.get("paired_token_fusion", {}))
        self.paired_feature_names = [
            str(group["id_feature_name"])
            for group in preprocess_stats.get("paired_feature_groups", [])
            if paired_config.get("enabled", False) and group.get("id_feature_name")
        ]
        self.encoder_hub = FeatureEncoderHub(
            preprocess_stats=preprocess_stats,
            embedding_dim=embedding_dim,
            dropout=dropout,
            paired_token_fusion_config=model_config.get("paired_token_fusion"),
        )
        self.din_attention = DINAttentionPooling(
            embedding_dim=embedding_dim,
            hidden_dims=list(model_config.get("din_hidden_dims", [64, 32])),
            dropout=dropout,
        )

        din_dim = (len(self.din_group_names) + len(self.paired_feature_names)) * embedding_dim
        backbone_input_dim = self.encoder_hub.flat_dim + din_dim
        self.fusion_norm = nn.LayerNorm(backbone_input_dim)
        self.fusion_dropout = nn.Dropout(dropout)
        self.backbone = build_backbone(
            name="dcnv2",
            input_dim=backbone_input_dim,
            hidden_dims=list(model_config["hidden_dims"]),
            dropout=dropout,
            **_backbone_kwargs(model_config, default_parameterization="matrix"),
        )
        output_dim = getattr(self.backbone, "output_dim", backbone_input_dim)
        self.output_layer = nn.Linear(output_dim, 1)

    def forward(self, batch: dict[str, Any] | FeatureBatch) -> torch.Tensor:
        bundle = self.encoder_hub(batch)
        din_vectors: list[torch.Tensor] = []
        if self.sequence_source == "domain_event" and self.domain_names:
            for domain in self.din_group_names:
                event_group = bundle.domain_event_tokens.get(domain)
                if event_group is None:
                    din_vectors.append(torch.zeros_like(bundle.target_token))
                    continue
                din_vectors.append(
                    self.din_attention(
                        sequence_tokens=event_group.tokens,
                        target_token=bundle.target_token,
                        mask=event_group.mask,
                    )
                )
        else:
            for name in self.din_group_names:
                sequence_group = bundle.sequence_tokens.get(name)
                if sequence_group is None:
                    din_vectors.append(torch.zeros_like(bundle.target_token))
                    continue
                din_vectors.append(
                    self.din_attention(
                        sequence_tokens=sequence_group.tokens,
                        target_token=bundle.target_token,
                        mask=sequence_group.mask,
                    )
                )

        for name in self.paired_feature_names:
            paired_group = bundle.paired_tokens.get(name)
            if paired_group is None:
                din_vectors.append(torch.zeros_like(bundle.target_token))
                continue
            din_vectors.append(
                self.din_attention(
                    sequence_tokens=paired_group.tokens,
                    target_token=bundle.target_token,
                    mask=paired_group.mask,
                )
            )

        if din_vectors:
            din_repr = torch.cat(din_vectors, dim=-1)
            model_input = torch.cat([bundle.flat, din_repr], dim=-1)
        else:
            model_input = bundle.flat

        model_input = self.fusion_norm(model_input)
        model_input = self.fusion_dropout(model_input)
        hidden = self.backbone(model_input)
        return self.output_layer(hidden).squeeze(-1)


class TokenPredictionTower(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError("TokenPredictionTower requires input_dim >= 1.")

        layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        flat = tokens.flatten(start_dim=1)
        return self.network(flat).squeeze(-1)


class RankMixerModel(RankingModel):
    def __init__(self, schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> None:
        super().__init__()
        del schema
        model_config = config["model"]
        embedding_dim = int(model_config["embedding_dim"])
        dropout = float(model_config["dropout"])
        rankmixer_config = dict(model_config.get("rankmixer", {}))

        self.encoder_hub = FeatureEncoderHub(
            preprocess_stats=preprocess_stats,
            embedding_dim=embedding_dim,
            dropout=dropout,
            paired_token_fusion_config=model_config.get("paired_token_fusion"),
        )
        self.rankmixer = RankMixerEncoder(
            embedding_dim=embedding_dim,
            num_tokens=int(rankmixer_config.get("num_tokens", 16)),
            num_layers=int(rankmixer_config.get("num_layers", 2)),
            num_heads=int(rankmixer_config.get("num_heads", 4)),
            ffn_hidden_dim=_optional_int(rankmixer_config.get("ffn_hidden_dim")),
            dropout=dropout,
            use_sparse_moe=bool(rankmixer_config.get("use_sparse_moe", False)),
        )
        self.output_layer = TokenPredictionTower(
            input_dim=self.rankmixer.num_tokens * embedding_dim,
            hidden_dims=list(model_config["hidden_dims"]),
            dropout=dropout,
        )

    def forward(self, batch: dict[str, Any] | FeatureBatch) -> torch.Tensor:
        bundle = self.encoder_hub(batch)
        tokens = self.rankmixer(bundle.ns_tokens)
        return self.output_layer(tokens)


class LongerModel(RankingModel):
    def __init__(self, schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> None:
        super().__init__()
        del schema
        model_config = config["model"]
        embedding_dim = int(model_config["embedding_dim"])
        dropout = float(model_config["dropout"])
        longer_config = dict(model_config.get("longer", {}))

        self.encoder_hub = FeatureEncoderHub(
            preprocess_stats=preprocess_stats,
            embedding_dim=embedding_dim,
            dropout=dropout,
            paired_token_fusion_config=model_config.get("paired_token_fusion"),
        )
        domains = _resolve_sequence_domains(
            configured_domains=longer_config.get("domains"),
            default_domains=list(self.encoder_hub.sequence_features_by_domain),
        )
        self.longer = LongerLiteEncoder(
            embedding_dim=embedding_dim,
            domains=domains,
            num_global_tokens=int(longer_config.get("num_global_tokens", 2)),
            token_merge_factor=int(longer_config.get("token_merge_factor", 4)),
            num_layers=int(longer_config.get("num_layers", 2)),
            num_heads=int(longer_config.get("num_heads", 4)),
            ffn_hidden_dim=_optional_int(longer_config.get("ffn_hidden_dim")),
            max_sequence_len=int(longer_config.get("max_sequence_len", 1000)),
            dropout=dropout,
        )
        self.output_layer = TokenPredictionTower(
            input_dim=self.longer.output_num_tokens * embedding_dim,
            hidden_dims=list(model_config["hidden_dims"]),
            dropout=dropout,
        )

    def forward(self, batch: dict[str, Any] | FeatureBatch) -> torch.Tensor:
        bundle = self.encoder_hub(batch)
        tokens = self.longer(
            domain_event_tokens=bundle.domain_event_tokens,
            target_token=bundle.target_token,
        )
        return self.output_layer(tokens)


class RankMixerLongerModel(RankingModel):
    def __init__(self, schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> None:
        super().__init__()
        del schema
        model_config = config["model"]
        embedding_dim = int(model_config["embedding_dim"])
        dropout = float(model_config["dropout"])
        rankmixer_config = dict(model_config.get("rankmixer", {}))
        longer_config = dict(model_config.get("longer", {}))

        self.encoder_hub = FeatureEncoderHub(
            preprocess_stats=preprocess_stats,
            embedding_dim=embedding_dim,
            dropout=dropout,
            paired_token_fusion_config=model_config.get("paired_token_fusion"),
        )
        domains = _resolve_sequence_domains(
            configured_domains=longer_config.get("domains"),
            default_domains=list(self.encoder_hub.sequence_features_by_domain),
        )
        self.longer = LongerLiteEncoder(
            embedding_dim=embedding_dim,
            domains=domains,
            num_global_tokens=int(longer_config.get("num_global_tokens", 2)),
            token_merge_factor=int(longer_config.get("token_merge_factor", 4)),
            num_layers=int(longer_config.get("num_layers", 2)),
            num_heads=int(longer_config.get("num_heads", 4)),
            ffn_hidden_dim=_optional_int(longer_config.get("ffn_hidden_dim")),
            max_sequence_len=int(longer_config.get("max_sequence_len", 1000)),
            dropout=dropout,
        )
        self.rankmixer = RankMixerEncoder(
            embedding_dim=embedding_dim,
            num_tokens=int(rankmixer_config.get("num_tokens", 16)),
            num_layers=int(rankmixer_config.get("num_layers", 2)),
            num_heads=int(rankmixer_config.get("num_heads", 4)),
            ffn_hidden_dim=_optional_int(rankmixer_config.get("ffn_hidden_dim")),
            dropout=dropout,
            use_sparse_moe=bool(rankmixer_config.get("use_sparse_moe", False)),
        )
        self.output_layer = TokenPredictionTower(
            input_dim=self.rankmixer.num_tokens * embedding_dim,
            hidden_dims=list(model_config["hidden_dims"]),
            dropout=dropout,
        )

    def forward(self, batch: dict[str, Any] | FeatureBatch) -> torch.Tensor:
        bundle = self.encoder_hub(batch)
        longer_tokens = self.longer(
            domain_event_tokens=bundle.domain_event_tokens,
            target_token=bundle.target_token,
        )
        tokens = torch.cat([bundle.ns_tokens, longer_tokens], dim=1)
        tokens = self.rankmixer(tokens)
        return self.output_layer(tokens)


def _backbone_kwargs(model_config: dict[str, Any], default_parameterization: str) -> dict[str, Any]:
    low_rank_dim = model_config.get("cross_low_rank_dim")
    return {
        "num_cross_layers": int(model_config.get("cross_num_layers", 3)),
        "structure": str(model_config.get("dcn_structure", "parallel")),
        "parameterization": str(model_config.get("cross_parameterization", default_parameterization)),
        "low_rank_dim": int(low_rank_dim) if low_rank_dim is not None else None,
    }


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def _resolve_sequence_domains(configured_domains: Any, default_domains: list[str]) -> list[str]:
    domains = list(configured_domains or default_domains)
    if not domains:
        raise ValueError("LONGER-lite requires at least one sequence domain in preprocess stats.")
    return domains


def _sequence_domains_from_features(feature_names: list[str]) -> list[str]:
    domains: list[str] = []
    for name in feature_names:
        if "_seq_" in name:
            domain = name.split("_seq_", 1)[0]
        else:
            domain = "sequence"
        if domain not in domains:
            domains.append(domain)
    return domains


def _planned_model(name: str):
    def _builder(**_: Any) -> nn.Module:
        raise NotImplementedError(
            f"{name} is registered as a planned model interface, but its ranking block is not implemented yet. "
            "The shared FeatureBatch and EncodedFeatureBundle interfaces are ready for this model family."
        )

    return _builder


@register_model("mlp")
def _build_mlp(schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> nn.Module:
    return FlatRankingModel(schema=schema, preprocess_stats=preprocess_stats, config=config, backbone_name="mlp")


@register_model("dcn")
def _build_dcn(schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> nn.Module:
    return FlatRankingModel(schema=schema, preprocess_stats=preprocess_stats, config=config, backbone_name="dcn")


@register_model("dcnv2")
def _build_dcnv2(schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> nn.Module:
    return FlatRankingModel(schema=schema, preprocess_stats=preprocess_stats, config=config, backbone_name="dcnv2")


@register_model("dcnv2_din")
def _build_dcnv2_din(schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> nn.Module:
    return DCNv2DINModel(schema=schema, preprocess_stats=preprocess_stats, config=config)


@register_model("rankmixer")
def _build_rankmixer(schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> nn.Module:
    return RankMixerModel(schema=schema, preprocess_stats=preprocess_stats, config=config)


@register_model("longer")
def _build_longer(schema: FeatureSchema, preprocess_stats: dict[str, Any], config: dict[str, Any]) -> nn.Module:
    return LongerModel(schema=schema, preprocess_stats=preprocess_stats, config=config)


@register_model("rankmixer_longer")
def _build_rankmixer_longer(
    schema: FeatureSchema,
    preprocess_stats: dict[str, Any],
    config: dict[str, Any],
) -> nn.Module:
    return RankMixerLongerModel(schema=schema, preprocess_stats=preprocess_stats, config=config)


register_model("interformer")(_planned_model("interformer"))
register_model("onetrans")(_planned_model("onetrans"))
register_model("hyformer")(_planned_model("hyformer"))
