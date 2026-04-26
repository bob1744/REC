from __future__ import annotations

import unittest

import torch

from src.data.schema import FeatureColumn, FeatureSchema
from src.models.factory import build_model
from src.models.features import FeatureBatch
from src.training.metrics import summarize_classification_metrics


def _schema() -> FeatureSchema:
    return FeatureSchema(
        label_col="label_type",
        time_cols=["label_time", "timestamp"],
        columns=[
            FeatureColumn("user_id", "feature", "id", "int64", False),
            FeatureColumn("item_id", "feature", "id", "int64", False),
            FeatureColumn("item_int_feats_5", "feature", "item_scalar", "int64", False),
            FeatureColumn("item_int_feats_11", "feature", "item_list", "list<int64>", True),
            FeatureColumn("domain_a_seq_38", "feature", "domain_seq", "list<int64>", True),
            FeatureColumn("domain_a_seq_39", "feature", "domain_seq", "list<int64>", True),
            FeatureColumn("domain_b_seq_67", "feature", "domain_seq", "list<int64>", True),
            FeatureColumn("user_dense_feats_61", "feature", "user_dense", "list<float>", True),
        ],
    )


def _preprocess_stats() -> dict:
    return {
        "scalar_feature_names": ["user_id", "item_id", "item_int_feats_5"],
        "list_feature_names": ["item_int_feats_11"],
        "sequence_feature_names": ["domain_a_seq_38", "domain_a_seq_39", "domain_b_seq_67"],
        "dense_feature_names": ["user_dense_feats_61"],
        "scalar_vocab_sizes": {"user_id": 10, "item_id": 12, "item_int_feats_5": 8},
        "list_vocab_sizes": {
            "item_int_feats_11": 20,
            "domain_a_seq_38": 30,
            "domain_a_seq_39": 31,
            "domain_b_seq_67": 32,
        },
        "dense_feature_dims": {"user_dense_feats_61": 4},
    }


def _paired_preprocess_stats() -> dict:
    stats = _preprocess_stats()
    stats["list_feature_names"] = ["item_int_feats_11", "user_int_feats_62"]
    stats["dense_feature_names"] = ["user_dense_feats_61", "user_dense_feats_62"]
    stats["list_vocab_sizes"] = {
        **stats["list_vocab_sizes"],
        "user_int_feats_62": 24,
    }
    stats["dense_feature_dims"] = {
        "user_dense_feats_61": 4,
        "user_dense_feats_62": 4,
    }
    stats["paired_feature_groups"] = [
        {
            "pair_id": 62,
            "id_feature_name": "user_int_feats_62",
            "side_feature_name": "user_dense_feats_62",
        }
    ]
    return stats


def _batch(all_padding_sequence: bool = False) -> FeatureBatch:
    seq_mask_5 = torch.zeros(3, 5, dtype=torch.bool) if all_padding_sequence else torch.ones(3, 5, dtype=torch.bool)
    seq_mask_4 = torch.zeros(3, 4, dtype=torch.bool) if all_padding_sequence else torch.ones(3, 4, dtype=torch.bool)
    return FeatureBatch.from_legacy(
        {
            "scalar_int": {
                "user_id": torch.tensor([2, 3, 4]),
                "item_id": torch.tensor([2, 5, 7]),
                "item_int_feats_5": torch.tensor([1, 2, 3]),
            },
            "list_int": {
                "item_int_feats_11": torch.randint(0, 20, (3, 4)),
                "domain_a_seq_38": torch.randint(0, 30, (3, 5)),
                "domain_a_seq_39": torch.randint(0, 31, (3, 5)),
                "domain_b_seq_67": torch.randint(0, 32, (3, 4)),
            },
            "list_mask": {
                "item_int_feats_11": torch.ones(3, 4, dtype=torch.bool),
                "domain_a_seq_38": seq_mask_5,
                "domain_a_seq_39": seq_mask_5,
                "domain_b_seq_67": seq_mask_4,
            },
            "dense_list": {"user_dense_feats_61": torch.randn(3, 4)},
            "label": torch.tensor([0.0, 1.0, 0.0]),
            "meta": {"user_id": [1, 2, 3], "item_id": [4, 5, 6]},
        },
        sequence_feature_names={"domain_a_seq_38", "domain_a_seq_39", "domain_b_seq_67"},
    )


def _paired_batch(side_dim: int = 4, all_padding_pair: bool = False) -> FeatureBatch:
    batch = _batch().as_legacy_dict()
    batch["list_int"]["user_int_feats_62"] = torch.randint(0, 24, (3, 4))
    batch["list_mask"]["user_int_feats_62"] = (
        torch.zeros(3, 4, dtype=torch.bool)
        if all_padding_pair
        else torch.ones(3, 4, dtype=torch.bool)
    )
    batch["dense_list"]["user_dense_feats_62"] = torch.randn(3, side_dim)
    return FeatureBatch.from_legacy(
        batch,
        sequence_feature_names={"domain_a_seq_38", "domain_a_seq_39", "domain_b_seq_67"},
    )


def _config(model_name: str) -> dict:
    return {
        "model": {
            "name": model_name,
            "backbone": model_name,
            "embedding_dim": 8,
            "hidden_dims": [16],
            "dropout": 0.0,
            "cross_num_layers": 2,
            "dcn_structure": "parallel",
            "cross_parameterization": "matrix",
            "din_hidden_dims": [16, 8],
            "din": {
                "sequence_source": "domain_event",
            },
            "paired_token_fusion": {
                "enabled": False,
                "fusion": "concat_linear",
            },
            "rankmixer": {
                "num_tokens": 6,
                "num_layers": 2,
                "num_heads": 2,
                "ffn_hidden_dim": 16,
                "use_sparse_moe": False,
            },
            "longer": {
                "max_sequence_len": 16,
                "num_global_tokens": 2,
                "token_merge_factor": 3,
                "num_layers": 1,
                "num_heads": 2,
                "ffn_hidden_dim": 16,
            },
        }
    }


def _paired_config(sequence_source: str = "domain_event") -> dict:
    config = _config("dcnv2_din")
    config["model"]["din"]["sequence_source"] = sequence_source
    config["model"]["paired_token_fusion"]["enabled"] = True
    return config


class ModelInterfaceTest(unittest.TestCase):
    def test_feature_bundle_contains_required_views(self) -> None:
        model = build_model(_schema(), _preprocess_stats(), _config("mlp"))
        bundle = model.encoder_hub(_batch())
        self.assertEqual(bundle.flat.shape, (3, 64))
        self.assertEqual(bundle.ns_tokens.shape, (3, 5, 8))
        self.assertEqual(bundle.target_token.shape, (3, 8))
        self.assertIn("domain_a_seq_38", bundle.sequence_tokens)
        self.assertEqual(bundle.sequence_tokens["domain_a_seq_38"].tokens.shape, (3, 5, 8))
        self.assertEqual(bundle.sequence_tokens["domain_a_seq_38"].mask.shape, (3, 5))
        self.assertIn("domain_a", bundle.domain_event_tokens)
        self.assertIn("domain_b", bundle.domain_event_tokens)
        self.assertEqual(bundle.domain_event_tokens["domain_a"].feature_names, ["domain_a_seq_38", "domain_a_seq_39"])
        self.assertEqual(bundle.domain_event_tokens["domain_a"].tokens.shape, (3, 5, 8))
        self.assertEqual(bundle.domain_event_tokens["domain_a"].mask.shape, (3, 5))
        self.assertEqual(bundle.domain_event_tokens["domain_b"].tokens.shape, (3, 4, 8))
        self.assertEqual(bundle.paired_tokens, {})

    def test_registered_models_forward_shape(self) -> None:
        for model_name in ("mlp", "dcn", "dcnv2_din", "rankmixer", "longer", "rankmixer_longer"):
            model = build_model(_schema(), _preprocess_stats(), _config(model_name))
            logits = model(_batch())
            self.assertEqual(logits.shape, (3,))

    def test_all_padding_sequence_models_are_finite(self) -> None:
        for model_name in ("dcnv2_din", "longer", "rankmixer_longer"):
            model = build_model(_schema(), _preprocess_stats(), _config(model_name))
            logits = model(_batch(all_padding_sequence=True))
            self.assertTrue(torch.isfinite(logits).all())

    def test_dcnv2_din_sequence_source_modes_are_finite(self) -> None:
        for sequence_source in ("field", "domain_event"):
            config = _config("dcnv2_din")
            config["model"]["din"]["sequence_source"] = sequence_source
            model = build_model(_schema(), _preprocess_stats(), config)
            logits = model(_batch())
            self.assertEqual(logits.shape, (3,))
            self.assertTrue(torch.isfinite(logits).all())

    def test_paired_feature_tokens_are_available_when_enabled(self) -> None:
        model = build_model(_schema(), _paired_preprocess_stats(), _paired_config())
        bundle = model.encoder_hub(_paired_batch())
        self.assertIn("user_int_feats_62", bundle.paired_tokens)
        paired = bundle.paired_tokens["user_int_feats_62"]
        self.assertEqual(paired.tokens.shape, (3, 4, 8))
        self.assertEqual(paired.mask.shape, (3, 4))
        self.assertEqual(paired.side_feature_name, "user_dense_feats_62")

    def test_paired_feature_fusion_handles_length_mismatch_and_padding(self) -> None:
        model = build_model(_schema(), _paired_preprocess_stats(), _paired_config())
        short_side_logits = model(_paired_batch(side_dim=2))
        padded_pair_logits = model(_paired_batch(side_dim=6, all_padding_pair=True))
        self.assertTrue(torch.isfinite(short_side_logits).all())
        self.assertTrue(torch.isfinite(padded_pair_logits).all())

    def test_uauc_skips_single_class_groups(self) -> None:
        metrics = summarize_classification_metrics(
            loss=0.5,
            y_true=[0.0, 0.0, 0.0, 1.0],
            y_score=[0.1, 0.2, 0.3, 0.9],
            group_ids=[1, 1, 2, 2],
            compute_uauc=True,
        )
        self.assertEqual(metrics["uauc_valid_groups"], 1)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["uauc"])))


if __name__ == "__main__":
    unittest.main()
