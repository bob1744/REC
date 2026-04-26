from __future__ import annotations

import torch
from torch import nn

from src.utils.registry import Registry

BACKBONE_REGISTRY = Registry()


class MLPBackbone(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        self.network = nn.Sequential(*layers) if layers else nn.Identity()
        self.output_dim = current_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CrossLayer(nn.Module):
    def __init__(self, input_dim: int, parameterization: str = "vector") -> None:
        super().__init__()
        if parameterization not in {"vector", "matrix"}:
            raise ValueError(f"Unsupported cross parameterization: {parameterization}")
        self.parameterization = parameterization
        if parameterization == "matrix":
            self.kernel = nn.Linear(input_dim, input_dim, bias=False)
        else:
            self.weight = nn.Parameter(torch.empty(input_dim))
            nn.init.xavier_uniform_(self.weight.unsqueeze(0))
        self.bias = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        if self.parameterization == "matrix":
            crossed = self.kernel(xl)
        else:
            crossed = torch.sum(xl * self.weight, dim=1, keepdim=True)
        return x0 * crossed + self.bias + xl


class CrossNetwork(nn.Module):
    def __init__(self, input_dim: int, num_layers: int, parameterization: str = "vector") -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [CrossLayer(input_dim, parameterization=parameterization) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        xl = x
        for layer in self.layers:
            xl = layer(x0, xl)
        return xl


class DCNBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        dropout: float,
        num_cross_layers: int = 3,
        structure: str = "parallel",
        parameterization: str = "vector",
    ) -> None:
        super().__init__()
        if num_cross_layers < 1:
            raise ValueError("DCN requires at least one cross layer.")
        if structure not in {"parallel", "stacked"}:
            raise ValueError(f"Unsupported DCN structure: {structure}")

        self.structure = structure
        self.cross_network = CrossNetwork(
            input_dim=input_dim,
            num_layers=num_cross_layers,
            parameterization=parameterization,
        )

        if structure == "parallel":
            self.deep_network = MLPBackbone(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)
            self.output_dim = input_dim + self.deep_network.output_dim
        else:
            self.deep_network = MLPBackbone(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)
            self.output_dim = self.deep_network.output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cross_out = self.cross_network(x)
        if self.structure == "parallel":
            deep_out = self.deep_network(x)
            return torch.cat([cross_out, deep_out], dim=-1)
        return self.deep_network(cross_out)


class CrossNetV2Layer(nn.Module):
    def __init__(self, input_dim: int, low_rank_dim: int | None = None) -> None:
        super().__init__()
        self.low_rank_dim = low_rank_dim
        if low_rank_dim is not None and low_rank_dim > 0:
            self.proj_down = nn.Linear(input_dim, low_rank_dim, bias=False)
            self.proj_up = nn.Linear(low_rank_dim, input_dim, bias=False)
            self.cross = None
        else:
            self.cross = nn.Linear(input_dim, input_dim, bias=False)
            self.proj_down = None
            self.proj_up = None
        self.bias = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        if self.cross is not None:
            crossed = self.cross(xl)
        else:
            crossed = self.proj_up(self.proj_down(xl))
        return x0 * crossed + self.bias + xl


class CrossNetV2(nn.Module):
    def __init__(self, input_dim: int, num_layers: int, low_rank_dim: int | None = None) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [CrossNetV2Layer(input_dim=input_dim, low_rank_dim=low_rank_dim) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        xl = x
        for layer in self.layers:
            xl = layer(x0, xl)
        return xl


class DCNV2Backbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        dropout: float,
        num_cross_layers: int = 3,
        structure: str = "parallel",
        low_rank_dim: int | None = None,
    ) -> None:
        super().__init__()
        if num_cross_layers < 1:
            raise ValueError("DCNv2 requires at least one cross layer.")
        if structure not in {"parallel", "stacked"}:
            raise ValueError(f"Unsupported DCNv2 structure: {structure}")

        self.structure = structure
        self.cross_network = CrossNetV2(
            input_dim=input_dim,
            num_layers=num_cross_layers,
            low_rank_dim=low_rank_dim,
        )
        self.deep_network = MLPBackbone(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)
        self.output_dim = (
            input_dim + self.deep_network.output_dim
            if structure == "parallel"
            else self.deep_network.output_dim
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cross_out = self.cross_network(x)
        if self.structure == "parallel":
            deep_out = self.deep_network(x)
            return torch.cat([cross_out, deep_out], dim=-1)
        return self.deep_network(cross_out)

@BACKBONE_REGISTRY.register("mlp")
def _build_mlp(input_dim: int, hidden_dims: list[int], dropout: float, **_: dict) -> nn.Module:
    return MLPBackbone(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)


@BACKBONE_REGISTRY.register("dcn")
def _build_dcn(
    input_dim: int,
    hidden_dims: list[int],
    dropout: float,
    num_cross_layers: int = 3,
    structure: str = "parallel",
    parameterization: str = "vector",
    **_: dict,
) -> nn.Module:
    return DCNBackbone(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
        num_cross_layers=num_cross_layers,
        structure=structure,
        parameterization=parameterization,
    )


@BACKBONE_REGISTRY.register("dcnv2")
def _build_dcnv2(
    input_dim: int,
    hidden_dims: list[int],
    dropout: float,
    num_cross_layers: int = 3,
    structure: str = "parallel",
    low_rank_dim: int | None = None,
    **_: dict,
) -> nn.Module:
    return DCNV2Backbone(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
        num_cross_layers=num_cross_layers,
        structure=structure,
        low_rank_dim=low_rank_dim,
    )


def build_backbone(
    name: str,
    input_dim: int,
    hidden_dims: list[int],
    dropout: float,
    num_cross_layers: int = 3,
    structure: str = "parallel",
    parameterization: str = "vector",
    low_rank_dim: int | None = None,
    **kwargs,
) -> nn.Module:
    builder = BACKBONE_REGISTRY.get(name)
    return builder(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
        num_cross_layers=num_cross_layers,
        structure=structure,
        parameterization=parameterization,
        low_rank_dim=low_rank_dim,
        **kwargs,
    )
