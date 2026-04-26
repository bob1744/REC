# Agent Handoff for `D:\rec`

Read this file first before making changes.

## Scope

- Project: TAAC2026 demo baseline in PyTorch
- Task type: supervised ranking / CVR-style scoring for a given target item
- Not in scope: recall, candidate generation, online reranking

## User Preferences

- Use Chinese by default
- Prefer high-level, educational, process-oriented explanations
- Avoid line-by-line code walkthroughs unless explicitly requested
- When changing code, explain why the change matters

## Current State

- Implemented:
  - inspect / schema / time split / preprocessing / train / eval
  - label mapping: `label_type {1,2} -> {0,1}`
  - MLP baseline
  - DCN backbone with `parallel` / `stacked`
  - streaming raw scan via Arrow batches
  - split manifest with per-row train/valid stage map
  - streaming preprocessor fit with vocab trimming / hash fallback
  - offline encoded shards + encoded IterableDataset loader
  - `train.py` / `eval.py` support `raw` and `encoded` data modes
  - paper PDFs and Markdown notes available in `article/`
  - model registry via `model.name` with backward-compatible `model.backbone`
  - `FeatureBatch` / `EncodedFeatureBundle` interface for flat vectors, NS tokens, sequence tokens, target token, and feature metadata
  - `FeatureEncoderHub` tokenizer shared by MLP / DCN / DCNv2+DIN and reserved future token backbones
  - DCNv2 full-matrix / optional low-rank cross backbone
  - DCNv2+DIN model with field-level target-aware sequence attention
  - domain event tokenization for aligned same-domain sequence fields via `domain_event_tokens`
  - DCNv2+DIN can consume either field-level sequence tokens or domain-event tokens via `model.din.sequence_source`
  - paired `ID list + side value` token fusion via `paired_feature_groups` and `model.paired_token_fusion`
  - LONGER-lite encoder with domain/position embeddings, candidate-aware global tokens, token merge, cross-attention, and global-token Transformer interaction
  - RankMixer token backbone with fixed token projection, multi-head token mixing, and per-token FFN
  - real model registrations/configs for `rankmixer`, `longer`, and `rankmixer_longer`
  - placeholder registrations and configs for OneTrans / HyFormer / InterFormer
  - model interface unit tests in `tests/test_model_interfaces.py`
  - raw feature semantic analysis script and report generation via `scripts/analyze_raw_semantics.py`
  - shared experiment preparation helpers in `src/training/experiment.py`
  - `scripts/train.py` and `scripts/eval.py` now reuse shared schema / preprocessor / loader preparation
  - raw in-memory data mode is explicitly a demo/smoke/debug path with a row-count guard
  - eval loads checkpoint config by default; CLI configs are treated as explicit overrides
  - removed the misleading `BaselineRecModel` wrapper and unused `training.engine.fit`
  - `src.data.streaming` falls back to `pyarrow.parquet.ParquetFile.iter_batches` when `pyarrow.dataset` is unavailable
- Important results:
  - MLP best valid AUC: `0.654545`
  - DCN best valid AUC: `0.598788`
  - MLP wins on the 1000-row demo but overfits badly
  - DCN is more stable now, but still weaker on the tiny demo
  - DCNv2+DIN raw 1-epoch smoke valid AUC: `0.562078`
  - DCNv2+DIN encoded 1-epoch smoke valid AUC observed: `0.592381` with rebuild, latest checkpoint/eval `0.531948`
  - MLP raw 1-epoch compatibility smoke valid AUC: `0.533160`
  - RankMixer raw 1-epoch smoke valid AUC: `0.335584`
  - LONGER-lite raw 1-epoch smoke valid AUC: `0.518615`
  - RankMixer+LONGER-lite raw 1-epoch smoke valid AUC: `0.445887`
  - RankMixer+LONGER-lite encoded 1-epoch smoke/eval valid AUC: `0.581818`
  - Post-refactor MLP raw 1-epoch smoke valid AUC: `0.523463`
  - Post-refactor MLP encoded 1-epoch smoke/eval valid AUC: `0.529697`
  - Phase-2 DCNv2+DIN encoded 1-epoch smoke/eval valid AUC: `0.569870`
  - Phase-2 DCNv2+DIN demo UAUC is `NaN` because no valid `user_id` groups have both positive and negative labels
  - These DCNv2+DIN / RankMixer / LONGER values are smoke checks, not tuned benchmark results
  - raw and encoded paths both pass smoke tests
  - encoded mode 1-epoch smoke run completed successfully on demo

## Dataset Snapshot

- Dataset: local parquet at `data/raw/demo_1000.parquet` (demo sample derived from TAAC2026 data)
- Rows: `1000`
- Columns: `120`
- Label raw distribution: `{1: 876, 2: 124}`
- Time fields: `label_time`, `timestamp`
- Current split uses: `label_time`
- Observed `label_time - timestamp`:
  - mean `228.458`
  - median `191.5`
  - min `2`
  - max `832`
  - always positive in demo

Working interpretation:

- `label_type` is now interpreted as interaction type: `1` means click, `2` means purchase/conversion
- `timestamp` likely acts like exposure time
- `label_time` likely acts like the click/purchase interaction time after exposure
- This is a data-driven hypothesis, not a confirmed guarantee
- Raw semantic analysis artifacts:
  - stats JSON: `data/artifacts/raw_semantic_stats.json`
  - Markdown report: `outputs/reports/raw_feature_semantics.md`

## Important Modeling Observations

- Feature mix is strongly heterogeneous:
  - scalar sparse IDs
  - `list<int64>`
  - `list<float>`
  - long multi-domain behavior sequences
- 45 domain sequence columns are the dominant signal family
- `user_dense_feats_61` and `user_dense_feats_87` look like precomputed dense embeddings / user profiles
- `user_dense_feats_62~66` are not center-normalized embeddings in the demo; they look more like non-negative side numeric/value lists aligned with `user_int_feats_62~66`
- `user_dense_feats_89~91` are fixed-length 10 vectors aligned with `user_int_feats_89~91`, closer to position-wise profile vectors than ordinary variable-length dense lists
- All `item_int_feats_*`, including list feature `item_int_feats_11`, are constant for repeated `item_id` rows in the demo, supporting the interpretation that they are candidate-item static attributes
- Likely aligned pairs:
  - `user_int_feats_62~66` with `user_dense_feats_62~66`
  - `user_int_feats_89~91` with `user_dense_feats_89~91`
- Paired feature upgrade:
  - token-level fusion for paired `ID list + side embedding/value` is implemented for models that enable `model.paired_token_fusion`
- Likely sequence hypothesis:
  - columns within each domain are now treated as aligned fields of the same event stream for RankMixer/LONGER-lite; demo validation shows same-domain sequence length alignment rate is 100% for domains A/B/C/D
  - different domains are not forced to align with each other
- Likely domain time columns in the demo:
  - `domain_a_seq_39`
  - `domain_b_seq_67`
  - `domain_c_seq_27`
  - `domain_d_seq_26`
  - all are reverse-chronological and no values are later than sample `timestamp` / `label_time` in the demo

## Files to Know

- `configs/base.yaml`
- `configs/model_mlp.yaml`
- `configs/model_dcn.yaml`
- `configs/model_dcnv2_din.yaml`
- `configs/model_rankmixer.yaml`
- `configs/model_longer.yaml`
- `configs/model_rankmixer_longer.yaml`
- `configs/model_onetrans.yaml`
- `configs/model_hyformer.yaml`
- `src/models/features.py`
- `src/models/tokenizers.py`
- `src/models/sequence.py`
- `src/models/rankmixer.py`
- `src/models/rankers.py`
- `src/models/factory.py`
- `src/data/streaming.py`
- `src/data/encoded.py`
- `scripts/inspect_data.py`
- `scripts/build_schema.py`
- `scripts/analyze_raw_semantics.py`
- `scripts/train.py`
- `scripts/eval.py`
- `src/data/`
- `src/models/`
- `src/training/`
- `src/training/experiment.py`
- `data/artifacts/`
- `outputs/logs/`
- `outputs/reports/`

## Commands

Install:

```powershell
python -m pip install -r requirements.txt
```

Inspect:

```powershell
python scripts/inspect_data.py --config configs/base.yaml --config configs/data_demo.yaml
```

Analyze raw feature semantics:

```powershell
python scripts/analyze_raw_semantics.py --config configs/base.yaml --config configs/data_demo.yaml
```

Train MLP:

```powershell
python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_mlp.yaml
```

Train MLP with encoded shards:

```powershell
python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_mlp.yaml --data-mode encoded --rebuild-encoded
```

Train DCN:

```powershell
python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_dcn.yaml
```

Train DCNv2+DIN:

```powershell
python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_dcnv2_din.yaml
```

Train RankMixer:

```powershell
python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_rankmixer.yaml
```

Train LONGER-lite:

```powershell
python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_longer.yaml
```

Train RankMixer+LONGER-lite:

```powershell
python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_rankmixer_longer.yaml
```

Run model interface tests:

```powershell
conda run -n fuxictr python -m unittest discover -s tests
```

Eval:

```powershell
python scripts/eval.py --checkpoint outputs/checkpoints/best_auc.pt
```

Optional eval configs now act as explicit overrides. Do not pass a different model config unless you intentionally want to test checkpoint/model incompatibility.

## Recommended Next Steps

1. Keep MLP as the demo benchmark
2. Tune DCNv2+DIN on larger data before judging it against MLP
3. Tune RankMixer/LONGER-lite hyperparameters only after moving beyond the 1000-row demo
4. Validate whether same-domain event alignment holds on the full dataset
5. Validate raw semantic report conclusions on the full dataset, especially domain time columns, item-static constancy, and paired dense/list alignment
6. Reproduce OneTrans / HyFormer after sequence grouping and token metadata are stable

## Current Limitations

- RankMixer does not implement SparseMoE yet; `use_sparse_moe: false` is required.
- LONGER-lite does not implement industrial LONGER serving features such as KV cache, distributed long-sequence optimization, or activation recomputation.
- Event fusion assumes same-domain sequence columns are event-aligned; cross-domain alignment is not assumed.
- Paired token fusion aligns dense side values to the ID-list token length by truncation/padding; validate this assumption on full data before treating it as final semantics.
- Raw in-memory mode still exists for demo/smoke/debug only. For larger datasets, use `--data-mode encoded`; bypass the row guard only with `--allow-raw-in-memory` when intentionally debugging.
- Eval uses checkpoint config by default. Passing `--config` is now an override mechanism and can still cause a state-dict mismatch if it changes the model architecture.

## Paper Context

Papers / Markdown notes in `article/`:

- `DCNv2.md`
- `DIN.md`
- `InterFormer.pdf`
- `InterFormer.md`
- `LONGER.md`
- `OneTrans.pdf`
- `OneTrans.md`
- `HyFormer.pdf`
- `HyFormer.md`
- `RankMixer.md`

Takeaway:

- These papers mainly innovate inside the ranking model, not the full recall-to-rerank system
- The trend is from separate sequence + feature interaction modules toward unified or hybrid unified ranking backbones

## Update Rule

When making substantial progress, update this file with:

- implemented modules
- best metrics
- new data hypotheses
- blockers and next recommended tasks
