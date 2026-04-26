from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download TAAC2026 demo parquet from Hugging Face.")
    parser.add_argument("--repo-id", default="TAAC2026/data_sample_1000")
    parser.add_argument("--filename", default="demo_1000.parquet")
    parser.add_argument("--repo-type", default="dataset")
    parser.add_argument("--local-dir", default="data/raw")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    output_path = hf_hub_download(
        repo_id=args.repo_id,
        filename=args.filename,
        repo_type=args.repo_type,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
    )
    print(f"Downloaded file to: {output_path}")


if __name__ == "__main__":
    main()
