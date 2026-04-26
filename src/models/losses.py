from __future__ import annotations

from torch import nn


def build_loss(name: str = "bce") -> nn.Module:
    if name != "bce":
        raise ValueError(f"Unsupported loss {name!r}. Expected 'bce'.")
    return nn.BCEWithLogitsLoss()
