from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.factory import build_model
from src.models.losses import build_loss
from src.training.callbacks import EarlyStopping
from src.training.checkpoint import save_checkpoint
from src.training.engine import evaluate, train_one_epoch
from src.training.experiment import build_scheduler, model_name_from_config, prepare_training_data, resolve_device
from src.utils.io import ensure_dir, load_config
from src.utils.logging import append_jsonl, setup_logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TAAC2026 baseline.")
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--data-mode", choices=["raw", "encoded"], default=None)
    parser.add_argument("--rebuild-encoded", action="store_true")
    parser.add_argument(
        "--allow-raw-in-memory",
        action="store_true",
        help="Allow raw mode to read the full parquet file into pandas for intentional debug runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.data_mode is not None:
        config["data"]["data_mode"] = args.data_mode
    set_seed(int(config["seed"]))

    log_dir = ensure_dir(config["paths"]["log_dir"])
    logger = setup_logger("train", log_dir / "train.log")
    data = prepare_training_data(
        config=config,
        rebuild_encoded=args.rebuild_encoded,
        allow_raw_in_memory=args.allow_raw_in_memory,
    )

    device = resolve_device(config["train"]["device"])
    model = build_model(schema=data.schema, preprocess_stats=data.preprocess_stats, config=config).to(device)
    criterion = build_loss("bce")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["learning_rate"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    scheduler = build_scheduler(optimizer, config)
    early_stopping = EarlyStopping(
        patience=int(config["train"]["early_stopping_patience"]),
        mode=config["train"]["monitor_mode"],
    )

    best_score = -math.inf
    best_path = data.checkpoint_dir / "best_auc.pt"
    last_path = data.checkpoint_dir / "last.pt"
    metrics_path = data.report_dir / "metrics.jsonl"

    logger.info(
        "Start training with %d train rows and %d valid rows.",
        data.split_meta["train_rows"],
        data.split_meta["valid_rows"],
    )
    logger.info("Data mode: %s", data.data_mode)
    logger.info("Using time column: %s", data.split_meta["selected_time_col"])
    logger.info("Using label mapping: %s", data.label_mapping)
    logger.info("Model: %s", model_name_from_config(config))
    logger.info("Device: %s", device)
    metrics_config = config.get("metrics", {})

    for epoch in range(1, int(config["train"]["epochs"]) + 1):
        train_metrics = train_one_epoch(model, data.train_loader, optimizer, criterion, device, metrics_config)
        valid_metrics = evaluate(model, data.valid_loader, criterion, device, metrics_config)
        current_lr = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_auc": train_metrics["auc"],
            "valid_loss": valid_metrics["loss"],
            "valid_auc": valid_metrics["auc"],
            "lr": current_lr,
        }
        if "uauc" in train_metrics:
            record["train_uauc"] = train_metrics["uauc"]
            record["train_uauc_valid_groups"] = train_metrics["uauc_valid_groups"]
        if "uauc" in valid_metrics:
            record["valid_uauc"] = valid_metrics["uauc"]
            record["valid_uauc_valid_groups"] = valid_metrics["uauc_valid_groups"]
        append_jsonl(metrics_path, record)
        logger.info(json.dumps(record, ensure_ascii=False))

        current_score = valid_metrics["auc"]
        checkpoint_state = {
            "epoch": epoch,
            "config": config,
            "split_meta": data.split_meta,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_metric": best_score,
            "artifact_dir": str(data.artifact_dir),
            "data_mode": data.data_mode,
        }
        save_checkpoint(checkpoint_state, last_path)

        if not math.isnan(current_score) and current_score > best_score:
            best_score = current_score
            checkpoint_state["best_metric"] = best_score
            save_checkpoint(checkpoint_state, best_path)

        if scheduler is not None:
            scheduler.step(current_score)

        if not math.isnan(current_score) and early_stopping.step(current_score):
            logger.info("Early stopping triggered at epoch %d.", epoch)
            break

    logger.info("Training finished. Best valid AUC: %.6f", best_score)


if __name__ == "__main__":
    main()
