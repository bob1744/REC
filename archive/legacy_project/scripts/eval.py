from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.factory import build_model
from src.models.losses import build_loss
from src.training.checkpoint import load_checkpoint
from src.training.engine import evaluate
from src.training.experiment import (
    load_eval_config,
    model_name_from_config,
    prepare_eval_data,
    resolve_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint on the valid split.")
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="Optional config overrides. By default eval uses the config saved in the checkpoint.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-mode", choices=["raw", "encoded"], default=None)
    parser.add_argument(
        "--allow-raw-in-memory",
        action="store_true",
        help="Allow raw mode to read the full parquet file into pandas for intentional debug eval runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = load_eval_config(checkpoint, args.config)
    data = prepare_eval_data(
        config=config,
        checkpoint=checkpoint,
        data_mode_override=args.data_mode,
        allow_raw_in_memory=args.allow_raw_in_memory,
    )

    device = resolve_device(config["train"]["device"])
    model = build_model(schema=data.schema, preprocess_stats=data.preprocess_stats, config=config).to(device)
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError as exc:
        checkpoint_model = model_name_from_config(checkpoint.get("config", {}))
        current_model = model_name_from_config(config)
        raise RuntimeError(
            "Failed to load checkpoint state_dict. "
            f"Checkpoint model={checkpoint_model!r}; current eval model={current_model!r}; "
            f"artifact_dir={str(data.artifact_dir)!r}; data_mode={data.data_mode!r}. "
            "Eval uses the checkpoint config by default. Any --config values are explicit overrides, "
            "so remove mismatched model configs or pass the exact matching model config."
        ) from exc

    criterion = build_loss("bce")
    metrics = evaluate(model, data.valid_loader, criterion, device, config.get("metrics", {}))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
