from __future__ import annotations

from typing import Any

import torch

from src.models.encoders import move_batch_to_device


@torch.no_grad()
def predict(model: torch.nn.Module, data_loader: torch.utils.data.DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    all_logits: list[float] = []
    all_probs: list[float] = []
    all_meta: list[dict[str, Any]] = []

    for batch in data_loader:
        meta = batch["meta"]
        batch = move_batch_to_device(batch, device)
        logits = model(batch)
        probs = torch.sigmoid(logits)

        all_logits.extend(logits.detach().cpu().tolist())
        all_probs.extend(probs.detach().cpu().tolist())
        batch_size = len(next(iter(meta.values()))) if meta else len(probs)
        for index in range(batch_size):
            all_meta.append({key: values[index] for key, values in meta.items()})

    return {"logits": all_logits, "probs": all_probs, "meta": all_meta}

