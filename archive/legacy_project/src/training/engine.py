from __future__ import annotations

from typing import Any

import torch

from src.models.encoders import move_batch_to_device

from .metrics import summarize_classification_metrics


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    metrics_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model.train()
    metrics_config = metrics_config or {}
    compute_uauc = bool(metrics_config.get("compute_uauc", False))
    group_key = str(metrics_config.get("group_key", "user_id"))
    total_loss = 0.0
    total_examples = 0
    all_labels: list[float] = []
    all_scores: list[float] = []
    all_group_ids: list[Any] = []

    for batch in data_loader:
        batch = move_batch_to_device(batch, device)
        logits = model(batch)
        loss = criterion(logits, batch["label"])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = len(batch["label"])
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size
        all_labels.extend(batch["label"].detach().cpu().tolist())
        all_scores.extend(torch.sigmoid(logits).detach().cpu().tolist())
        if compute_uauc:
            all_group_ids.extend(batch["meta"].get(group_key, []))

    avg_loss = total_loss / max(1, total_examples)
    return summarize_classification_metrics(
        avg_loss,
        all_labels,
        all_scores,
        group_ids=all_group_ids if compute_uauc else None,
        compute_uauc=compute_uauc,
    )


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    metrics_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model.eval()
    metrics_config = metrics_config or {}
    compute_uauc = bool(metrics_config.get("compute_uauc", False))
    group_key = str(metrics_config.get("group_key", "user_id"))
    total_loss = 0.0
    total_examples = 0
    all_labels: list[float] = []
    all_scores: list[float] = []
    all_group_ids: list[Any] = []

    for batch in data_loader:
        batch = move_batch_to_device(batch, device)
        logits = model(batch)
        loss = criterion(logits, batch["label"])

        batch_size = len(batch["label"])
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size
        all_labels.extend(batch["label"].detach().cpu().tolist())
        all_scores.extend(torch.sigmoid(logits).detach().cpu().tolist())
        if compute_uauc:
            all_group_ids.extend(batch["meta"].get(group_key, []))

    avg_loss = total_loss / max(1, total_examples)
    return summarize_classification_metrics(
        avg_loss,
        all_labels,
        all_scores,
        group_ids=all_group_ids if compute_uauc else None,
        compute_uauc=compute_uauc,
    )
