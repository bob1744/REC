from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.utils.io import ensure_dir


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    torch.save(state, target)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location)
