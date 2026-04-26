from __future__ import annotations

from typing import Any

import torch


def rec_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_feature_names = sorted(batch[0]["scalar_int"])
    list_feature_names = sorted(batch[0]["list_int"])
    dense_feature_names = sorted(batch[0]["dense_list"])

    collated = {
        "scalar_int": {},
        "list_int": {},
        "list_mask": {},
        "dense_list": {},
        "label": torch.tensor([sample["label"] for sample in batch], dtype=torch.float32),
        "meta": {},
    }

    for feature_name in scalar_feature_names:
        collated["scalar_int"][feature_name] = torch.tensor(
            [sample["scalar_int"][feature_name] for sample in batch],
            dtype=torch.long,
        )

    for feature_name in list_feature_names:
        collated["list_int"][feature_name] = torch.tensor(
            [sample["list_int"][feature_name] for sample in batch],
            dtype=torch.long,
        )
        collated["list_mask"][feature_name] = torch.tensor(
            [sample["list_mask"][feature_name] for sample in batch],
            dtype=torch.bool,
        )

    for feature_name in dense_feature_names:
        collated["dense_list"][feature_name] = torch.tensor(
            [sample["dense_list"][feature_name] for sample in batch],
            dtype=torch.float32,
        )

    meta_keys = batch[0]["meta"].keys()
    for key in meta_keys:
        collated["meta"][key] = [sample["meta"][key] for sample in batch]

    return collated
