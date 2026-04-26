# TAAC2026 Demo Baseline 技术报告

本文是一份学习型技术报告，帮助你理解当前 baseline 的组织方式、数据流、训练流、模型接口设计，以及后续如何在尽量少改框架主流程的前提下扩展 `DCNv2+DIN`、`RankMixer+LONGER`、`OneTrans`、`HyFormer` 等模型。

项目定位很明确：这是一个面向 TAAC2026 demo 数据的 PyTorch supervised ranking / CVR-style scoring baseline。模型输入是一条用户、目标物料和历史行为相关的样本，输出该目标物料的二分类打分。当前项目不覆盖 recall、candidate generation、在线 reranking，也不处理完整线上服务系统。

## 1. 项目总览

### 1.1 主流程

训练入口是 [`scripts/train.py`](../scripts/train.py)。它把多个 YAML 配置合并后，按以下顺序运行：

1. 加载配置、设置随机种子、创建输出目录。
2. 读取 parquet schema，并构建 [`FeatureSchema`](../src/data/schema.py)。
3. 扫描 label，自动把原始二分类 label 映射到 `{0, 1}`。
4. 根据 `data_mode` 选择 raw 或 encoded 数据路径。
5. 构建时间切分、预处理器、DataLoader。
6. 通过 `build_model(...)` 按 `model.name` 或旧字段 `model.backbone` 构建模型。
7. 执行训练、验证、早停、scheduler、checkpoint 和 metrics 记录。

整体数据流如下：

```mermaid
flowchart TD
    A["configs/*.yaml"] --> B["load_config 合并配置"]
    C["raw parquet"] --> D["build_feature_schema"]
    D --> E["FeatureSchema"]
    C --> F["label mapping"]
    C --> G{"data.data_mode"}
    G -->|"raw"| H["read_table + time_split"]
    G -->|"encoded"| I["build_split_manifest + streaming fit"]
    H --> J["Preprocessor.fit / transform"]
    I --> K["build_encoded_shards / EncodedShardDataset"]
    J --> L["DataLoader"]
    K --> L
    E --> M["build_model"]
    L --> N["train_one_epoch / evaluate"]
    M --> N
    N --> O["outputs/checkpoints/*.pt"]
    N --> P["outputs/reports/metrics.jsonl"]
```

### 1.2 设计重点

这个项目现在有两条比较重要的主线：

- 数据工程主线：从原始 parquet 到 schema、切分、vocab、编码样本、encoded shard、DataLoader。
- 模型接口主线：从 legacy batch 到 `FeatureBatch`，再到 `EncodedFeatureBundle`，最后由不同 ranker 消费不同视图。

这两条主线解耦后，后续新增模型时尽量只动 `src/models/`、`configs/` 和少量测试，而不是反复修改训练脚本和数据处理脚本。

## 2. 根目录组织

### [`configs/`](../configs)

配置目录。项目采用多个 YAML 叠加的方式组织配置，例如：

```powershell
conda run -n fuxictr python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_dcnv2_din.yaml
```

后面的配置会覆盖前面的同名字段。这样可以把通用配置、数据配置、模型配置、smoke 配置分开组合。

### [`src/`](../src)

核心 Python 源码目录。主要包括：

- `src/data/`：schema、切分、预处理、raw/encoded 数据加载。
- `src/models/`：特征编码、tokenizer、backbone、ranker、模型注册。
- `src/training/`：训练循环、评估、指标、checkpoint、早停。
- `src/inference/`：预测辅助逻辑。
- `src/utils/`：配置、日志、随机种子、registry 等通用工具。

### [`scripts/`](../scripts)

命令行入口目录。日常运行主要使用这里的脚本，而不是直接调用 `src/` 内部模块。

### [`tests/`](../tests)

测试目录。当前重点是模型接口测试，验证 `FeatureBatch`、`EncodedFeatureBundle` 和 `mlp/dcn/dcnv2_din` 的 forward shape 与稳定性。

### [`article/`](../article)

论文 PDF 和 Markdown 笔记目录。当前用于理解 DCNv2、DIN、RankMixer、LONGER、InterFormer、OneTrans、HyFormer 的模型演进方向。

### [`data/`](../data)

数据与中间产物目录。常见内容包括：

- `data/raw/`：原始 parquet 数据。
- `data/artifacts/`：schema、vocab、split manifest、preprocess stats 等。
- `data/processed/`：encoded shards。

### [`outputs/`](../outputs)

训练输出目录。常见内容包括：

- `outputs/checkpoints/`：`best_auc.pt`、`last.pt`。
- `outputs/logs/`：训练日志。
- `outputs/reports/`：metrics JSONL。

### [`AGENTS.md`](../AGENTS.md)

项目交接文件。它记录当前实现状态、重要实验结果、数据观察、推荐下一步。做了实质模型或数据进展后，应同步更新这里。

### [`README.md`](../README.md)

快速入门文档。它适合放最短运行说明；本技术报告则用于更系统地学习项目结构。

### [`requirements.txt`](../requirements.txt)

Python 依赖列表。当前核心依赖包括 `torch`、`pandas`、`pyarrow`、`scikit-learn`、`PyYAML`。

## 3. `src/data/` 数据层

数据层的责任是把混合类型 parquet 数据稳定地转成模型能消费的 batch。它不应该理解具体模型结构，只负责保证样本、特征、mask、label 和 meta 信息正确。

### [`src/data/schema.py`](../src/data/schema.py)

负责从 PyArrow schema 推断项目内部的 `FeatureSchema`。

核心类型：

- `FeatureColumn`：描述单列特征，包括 `name`、`role`、`group`、`dtype`、`is_sequence`、`paired_feature_id`。
- `FeatureSchema`：保存所有列、label 列、时间列，并提供按 role/group 查询的工具。

核心逻辑：

- `infer_role_and_group(...)` 根据列名和类型把特征分组。
- `user_id`、`item_id` 和 `*_id` 进入 `id` 组。
- `user_int_feats_*` 会按是否为 list 分成 `user_scalar` 或 `user_list`。
- `item_int_feats_*` 会按是否为 list 分成 `item_scalar` 或 `item_list`。
- `domain_*_seq_*` 进入 `domain_seq`，这是行为序列信号的主要来源。
- `user_dense_feats_*` 进入 `user_dense`。
- `_build_pair_id(...)` 识别可能的 `user_int_feats_x` 与 `user_dense_feats_x` 配对关系，为后续 token-level fusion 预留信息。

学习建议：如果你想理解“为什么某列进入某类特征”，先看这个文件。

### [`src/data/streaming.py`](../src/data/streaming.py)

负责以 Arrow batch 方式扫描 parquet，避免一次性把大数据全部读入内存。

核心函数：

- `scan_raw_batches(...)`：按 batch rows 读取 parquet。
- `count_rows(...)`：统计行数。
- `collect_columns_to_numpy(...)`：只收集指定列，用于 label、time 等轻量扫描。

学习建议：以后数据变大时，优先保持这个 streaming 方向，不要轻易退回全量 `read_table`。

### [`src/data/splitter.py`](../src/data/splitter.py)

负责时间感知切分。

核心函数：

- `analyze_time_columns(...)`：分析 `label_time`、`timestamp` 的可用性、范围和二者差值。
- `choose_time_column(...)`：选择用于切分的时间列。
- `time_split(...)`：raw 模式下对 DataFrame 做 train/valid 切分。
- `build_split_manifest(...)`：encoded 模式下生成每一行属于 train/valid 的 stage map。

设计原因：排序任务很容易发生时间泄漏，因此当前项目优先用时间列切分，而不是随机切分。

### [`src/data/preprocess.py`](../src/data/preprocess.py)

负责 fit vocab、编码样本、padding/truncation、dense list 维度处理、label mapping。

核心类型：

- `PreprocessorState`：保存 vocab、list length、dense dim、hash bucket、dense offset 等状态。
- `Preprocessor`：训练和推理时都使用的预处理器。

核心流程：

- `fit(...)` / `fit_streaming(...)`：只在训练集上统计 vocab 和 dense 长度。
- `encode_records_batch(...)`：把原始 records 编码成 numpy arrays。
- `transform(...)`：raw 模式下把 DataFrame 转成 list of encoded samples。
- `save_artifacts(...)` / `load_from_artifacts(...)`：保存和恢复 vocab 与 preprocess stats。

关键输出：

- `scalar_int`：标量离散特征。
- `list_int` / `list_mask`：短 list 特征。
- `seq_int` / `seq_mask`：domain sequence 特征。
- `dense`：拼接后的 dense list-float 特征。
- `label`：映射后的二分类 label。
- `meta`：`user_id`、`item_id`、`time`、可选 `row_index`。

学习建议：如果 shape mismatch 或 vocab size 出错，多半要从 `stats_dict()` 和 `encode_records_batch(...)` 查起。

### [`src/data/collate.py`](../src/data/collate.py)

负责 raw 模式下把 `EncodedRecDataset` 的单样本 list 合并成 PyTorch batch。

输出仍是 legacy batch 字典：

- `scalar_int`
- `list_int`
- `list_mask`
- `dense_list`
- `label`
- `meta`

后续模型层会把它封装成 `FeatureBatch`，所以数据层暂时不需要知道模型接口的细节。

### [`src/data/dataset.py`](../src/data/dataset.py)

定义简单的 `EncodedRecDataset`，用于 raw 模式。它只是包装已经编码好的 samples，供 PyTorch `DataLoader` 按 index 读取。

### [`src/data/encoded.py`](../src/data/encoded.py)

负责 encoded data mode。这个模式适合更大数据：先把原始 parquet 编码成 `.npy` shard，再用 `IterableDataset` 流式训练。

核心函数和类型：

- `build_encoded_signature(...)`：根据 schema、preprocess stats、split manifest、关键数据配置生成签名。
- `encoded_manifest_is_compatible(...)`：判断现有 encoded manifest 是否还能复用。
- `build_encoded_shards(...)`：扫描 raw parquet，分 train/valid 写入 encoded shards。
- `EncodedShardDataset`：从 encoded shards 流式产生 batch。
- `build_data_loader(...)`：统一创建 raw 或 encoded DataLoader。

设计原因：raw 模式适合 demo 和调试，encoded 模式适合大数据训练。两条路径最终都输出同一语义的 batch。

## 4. `src/models/` 模型层

模型层现在分成四个层次：

1. legacy batch 进入 `FeatureBatch`。
2. `FeatureEncoderHub` 把特征编码成 `EncodedFeatureBundle`。
3. 不同 ranker 消费 bundle 的不同视图。
4. backbone 负责 MLP/DCN/DCNv2 等底层结构。

模型接口层次如下：

```mermaid
flowchart TD
    A["legacy batch dict"] --> B["FeatureBatch"]
    B --> C["FeatureEncoderHub"]
    C --> D["EncodedFeatureBundle"]
    D --> E["flat"]
    D --> F["ns_tokens"]
    D --> G["sequence_tokens"]
    D --> H["target_token"]
    D --> I["dense_tokens"]
    D --> O["domain_event_tokens"]
    E --> J["MLP / DCN / DCNv2"]
    G --> K["DINAttentionPooling"]
    H --> K
    K --> L["DCNv2DINModel"]
    F --> M["RankMixerModel"]
    O --> N["LONGER-lite"]
    H --> N
    F --> P["OneTrans / HyFormer 预留"]
    N --> Q["RankMixerLongerModel"]
    M --> Q
```

### [`src/models/features.py`](../src/models/features.py)

定义模型层的公共输入/输出结构。

#### `FeatureBatch`

`FeatureBatch` 是模型的统一输入结构。它把原来的 legacy batch 拆成：

- `scalar`：离散标量特征。
- `list`：短 list 特征。
- `list_mask`：短 list mask。
- `sequence`：行为序列特征。
- `sequence_mask`：行为序列 mask。
- `dense`：dense/list-float 特征。
- `meta`：样本元信息。
- `label`：训练和评估使用，模型本身不应依赖 label。

为什么要拆：

- MLP/DCN 只需要 flat vector。
- DIN 需要 sequence tokens、sequence masks 和 target token。
- RankMixer/OneTrans/HyFormer 需要 non-sequential tokens 和 sequence tokens。
- 如果继续只用一个 `list_int`，模型很难区分“普通短 list”和“行为序列”。

`FeatureBatch.from_legacy(...)` 用于兼容当前数据层输出。这样数据层暂时不需要重写。

#### `EncodedFeatureBundle`

`EncodedFeatureBundle` 是 encoder 输出给模型的多视图特征包：

- `flat`：所有特征池化/投影后的拼接向量，给 MLP、DCN、DCNv2。
- `ns_tokens`：non-sequential tokens，给 RankMixer、OneTrans、HyFormer。
- `sequence_tokens`：每个行为序列列的 token embeddings 和 mask，给 DIN、LONGER、InterFormer、HyFormer。
- `domain_event_tokens`：按 domain 聚合后的事件级序列 tokens，同 domain 多列的同位置被视为同一事件，给 LONGER-lite、OneTrans、HyFormer。
- `target_token`：由全部 item 侧特征融合得到，给 target-aware 模型。
- `dense_tokens`：dense profile 或 side embedding token。
- `feature_meta`：记录 token 来源、特征名、序列名等元信息。

### [`src/models/encoders.py`](../src/models/encoders.py)

定义底层特征编码器。

核心类：

- `ScalarFeatureEncoder`：为每个 scalar feature 建一个 embedding table。
- `ListFeatureEncoder`：为 list/sequence feature 建 embedding table，并支持 token 输出和 pooled 输出。
- `DenseFeatureEncoder`：对 list-float / dense 特征做 LayerNorm + Linear + ReLU + Dropout 投影。
- `move_batch_to_device(...)`：把 batch 移动到 device，并返回 `FeatureBatch`。

注意：这里负责“每个特征如何变成向量”，但不负责决定哪些向量拼起来给哪个模型。后者由 `FeatureEncoderHub` 完成。

### [`src/models/tokenizers.py`](../src/models/tokenizers.py)

定义 `FeatureEncoderHub`，它是当前模型接口的核心。

它做几件事：

- 调用 scalar/list/dense encoder 得到基础 embedding。
- 对短 list 和 sequence 做 masked mean pooling，生成 flat 视图。
- 保留 sequence token embeddings 和 masks，生成 `sequence_tokens`。
- 将同 domain 的 sequence fields 融合成事件级 `domain_event_tokens`。
- 把 scalar、短 list、dense 特征组织成 `ns_tokens`。
- 用全部 item 侧特征构造 `target_token`。
- 返回统一的 `EncodedFeatureBundle`。

为什么叫 tokenizer：后续 RankMixer、OneTrans、HyFormer 的输入不是单个大向量，而是一组 feature tokens。`FeatureEncoderHub` 就是从传统表格特征到 token 化输入的桥。

事件级 tokenization 的第一版假设同 domain 多列严格对齐：例如同一个 `domain_a` 下的多个 `domain_a_seq_*` 字段，在相同下标处代表同一个行为事件的不同字段。实现上会先按 `preprocess_stats["sequence_feature_names"]` 顺序分组，再对每个位置做 `concat -> LayerNorm -> Linear -> ReLU -> Dropout` 融合。事件 mask 使用同 domain 字段 mask 的 OR；缺失字段用零向量补齐后参与融合。

### [`src/models/sequence.py`](../src/models/sequence.py)

定义事件级序列编码模块。当前核心是 `LongerLiteEncoder`，它不是论文工业版 LONGER 的完整复刻，而是工程可验证的 LONGER-lite：

- 输入 `bundle.domain_event_tokens` 和 `bundle.target_token`。
- 为每个 domain 添加 learnable domain embedding 和 absolute position embedding。
- 用 `learned_global + projected target_token + domain_embedding` 初始化 candidate-aware global tokens。
- 按 `token_merge_factor` 对序列分块，做 masked mean token merge。
- 让 global tokens 通过 cross-attention attend merged sequence tokens。
- 再用轻量 `TransformerEncoder` 让不同 domain/global tokens 交互。

它的输出是 `[batch, num_domains * num_global_tokens, embedding_dim]`，可以单独接 tower 做 `longer`，也可以和 `ns_tokens` 合并后送入 RankMixer。

### [`src/models/rankmixer.py`](../src/models/rankmixer.py)

定义 token-based feature interaction backbone。当前包含：

- `TokenProjector`：把任意 token set 投影到固定 `rankmixer.num_tokens`。token 过多时自适应平均压缩，token 不足时用可学习 padding tokens 补齐。
- `RankMixerBlock`：multi-head token mixing + per-token FFN。token mixing 负责跨 token 交互，per-token FFN 负责每个 token 自身的非线性变换。
- `RankMixerEncoder`：堆叠多个 `RankMixerBlock`，输出固定数量的 tokens。

当前 v0 不实现 SparseMoE；配置中保留 `use_sparse_moe` 字段，但必须保持 `false`。

### [`src/models/factory.py`](../src/models/factory.py)

负责完整模型注册和构建。

核心接口：

- `MODEL_REGISTRY`：完整 ranking model 的 registry。
- `register_model(name)`：注册新模型。
- `resolve_model_name(config)`：优先使用 `model.name`，没有时兼容旧的 `model.backbone`。
- `build_model(schema, preprocess_stats, config)`：训练和评估脚本统一调用的模型构建入口。

设计意义：以后切换模型应该改配置，而不是改训练脚本。

### [`src/models/rankers.py`](../src/models/rankers.py)

定义完整 ranking model。

当前已实现：

- `FlatRankingModel`：消费 `bundle.flat`，用于 MLP、DCN、DCNv2。
- `DINAttentionPooling`：DIN 的 target-aware attention pooling。
- `DCNv2DINModel`：消费 `bundle.flat`、`bundle.sequence_tokens`、`bundle.target_token`，把 DIN 输出拼回 DCNv2 输入。
- `RankMixerModel`：消费 `bundle.ns_tokens`，验证非序列 feature tokens 的交互能力。
- `LongerModel`：消费 `bundle.domain_event_tokens` 和 `bundle.target_token`，验证事件级序列建模能力。
- `RankMixerLongerModel`：先用 LONGER-lite 得到 sequence/global tokens，再与 `ns_tokens` 合并，交给 RankMixer 输出 logit。

当前已注册：

- `mlp`
- `dcn`
- `dcnv2`
- `dcnv2_din`
- `rankmixer`
- `longer`
- `rankmixer_longer`

当前预留但未实现完整模型块：

- `interformer`
- `onetrans`
- `hyformer`

这些预留注册的意义是：模型切换入口已经稳定，后续补模型时不需要再重新设计 registry。

### [`src/models/backbones.py`](../src/models/backbones.py)

定义底层 backbone。

已实现：

- `MLPBackbone`：标准多层感知机。
- `CrossNetwork` / `DCNBackbone`：原 DCN，支持 `parallel` / `stacked`，支持 vector/matrix parameterization。
- `CrossNetV2` / `DCNV2Backbone`：DCNv2 full-matrix cross，支持可选 low-rank cross。
- `BACKBONE_REGISTRY`：backbone 级 registry。

注意：`BACKBONE_REGISTRY` 是底层网络组件 registry，`MODEL_REGISTRY` 是完整 ranking model registry。不要混淆这两层。

### [`src/models/baseline.py`](../src/models/baseline.py)

兼容入口。它继续暴露 `build_model`，让旧的 `from src.models.baseline import build_model` 不需要改。

同时保留 `BaselineRecModel`，用 `FlatRankingModel` 实现旧的扁平向量 baseline。

### [`src/models/pooling.py`](../src/models/pooling.py)

定义 `MaskedMeanPooling`。它对 token embeddings 按 mask 求平均，用于 list/sequence 的基础池化。

### [`src/models/losses.py`](../src/models/losses.py)

定义 loss 构建函数。目前主要是 BCE 类二分类损失。

## 5. 训练、评估、推理与工具

### [`src/training/engine.py`](../src/training/engine.py)

定义训练和评估循环：

- `train_one_epoch(...)`
- `evaluate(...)`
- `fit(...)`

它只关心：

- 把 batch 移到 device。
- 调用 `model(batch)` 得到 logits。
- 计算 loss。
- 汇总 AUC、loss、样本数等指标。

设计要求：新增模型时尽量不要改这里。只要模型满足 `forward(batch) -> logits`，训练循环就能复用。

### [`src/training/metrics.py`](../src/training/metrics.py)

封装分类指标：

- `safe_roc_auc(...)`：处理 AUC 无法计算的边界情况。
- `summarize_classification_metrics(...)`：统一输出 loss、AUC、样本数、正样本率。

### [`src/training/checkpoint.py`](../src/training/checkpoint.py)

封装 checkpoint 保存和加载：

- `save_checkpoint(...)`
- `load_checkpoint(...)`

checkpoint 中保存模型参数、optimizer、scheduler、config、split meta、artifact dir 等。

### [`src/training/callbacks.py`](../src/training/callbacks.py)

定义 `EarlyStopping`。当前基于 `valid_auc` 监控，按配置中的 `monitor_mode` 判断是否早停。

### [`src/inference/predict.py`](../src/inference/predict.py)

定义 `predict(...)`，用于遍历 DataLoader 输出 logits、probabilities 和 meta。

### [`src/utils/io.py`](../src/utils/io.py)

负责：

- 目录创建。
- YAML 加载。
- 多配置 deep merge。
- JSON / pickle 保存加载。
- 无 PyYAML 时的简易 YAML fallback。

### [`src/utils/logging.py`](../src/utils/logging.py)

负责 logger 初始化和 JSONL metrics 追加。

### [`src/utils/registry.py`](../src/utils/registry.py)

通用 registry 实现。模型 registry 和 backbone registry 都基于它。

### [`src/utils/seed.py`](../src/utils/seed.py)

统一设置随机种子，增强实验可复现性。

## 6. `scripts/` 命令行入口

### [`scripts/inspect_data.py`](../scripts/inspect_data.py)

检查原始 parquet 数据，包括列、类型、list 长度、label 分布等。适合第一次拿到数据时运行。

### [`scripts/build_schema.py`](../scripts/build_schema.py)

构建并保存 feature schema。它适合单独检查 schema 推断是否符合预期。

### [`scripts/train.py`](../scripts/train.py)

训练主入口。支持：

- 多配置文件叠加。
- raw / encoded 数据模式。
- encoded shard 自动重建。
- label mapping。
- 时间切分。
- checkpoint 和 metrics 输出。

新增模型时，理想情况下不需要改这个文件。

### [`scripts/eval.py`](../scripts/eval.py)

评估 checkpoint 的入口。它会加载训练时保存的 artifact，重建模型并在 valid split 上评估。

### [`scripts/download_demo.py`](../scripts/download_demo.py)

下载 demo 数据的辅助脚本。

## 7. `configs/` 配置系统

### [`configs/base.yaml`](../configs/base.yaml)

基础配置，包含路径、数据处理参数、默认模型参数、训练参数。

重要字段：

- `paths.*`：数据、artifact、输出路径。
- `data.data_mode`：`raw` 或 `encoded`。
- `data.max_list_len` / `data.max_seq_len`：短 list 和行为序列截断长度。
- `data.*vocab*`：vocab 大小和低频 token 策略。
- `model.*`：默认模型参数。
- `train.*`：epoch、learning rate、scheduler、device、early stopping。

### [`configs/data_demo.yaml`](../configs/data_demo.yaml)

demo 数据覆盖配置。主要指定 demo parquet 路径和较小 batch size。

### [`configs/model_mlp.yaml`](../configs/model_mlp.yaml)

MLP baseline 配置。现在包含：

- `model.name: mlp`
- `model.backbone: mlp`

保留 `backbone` 是为了兼容旧配置习惯。

### [`configs/model_dcn.yaml`](../configs/model_dcn.yaml)

DCN baseline 配置。可调 cross 层数、结构和参数化方式。

### [`configs/model_dcnv2_din.yaml`](../configs/model_dcnv2_din.yaml)

DCNv2+DIN 配置。核心字段：

- `model.name: dcnv2_din`
- `model.backbone: dcnv2`
- `cross_num_layers`
- `dcn_structure`
- `cross_parameterization`
- `cross_low_rank_dim`
- `din_hidden_dims`

### [`configs/model_rankmixer_longer.yaml`](../configs/model_rankmixer_longer.yaml)

RankMixer+LONGER-lite 的组合模型配置。核心字段包括：

- `model.name: rankmixer_longer`
- `event_tokenizer.same_domain_event_aligned: true`
- `rankmixer.num_tokens`
- `rankmixer.num_layers`
- `rankmixer.num_heads`
- `rankmixer.ffn_hidden_dim`
- `rankmixer.use_sparse_moe: false`
- `longer.num_global_tokens`
- `longer.token_merge_factor`
- `longer.num_layers`
- `longer.num_heads`

这个配置现在可以直接训练。它实现的是 LONGER-lite + RankMixer 的工程版，不包含完整 LONGER 论文中的 KV cache、分布式长序列训练优化、activation recomputation 或 RankMixer SparseMoE。

### [`configs/model_rankmixer.yaml`](../configs/model_rankmixer.yaml)

RankMixer 独立 ablation 配置。它只消费 `bundle.ns_tokens`，用于验证非序列 token interaction 是否能独立跑通。

### [`configs/model_longer.yaml`](../configs/model_longer.yaml)

LONGER-lite 独立 ablation 配置。它只消费 `bundle.domain_event_tokens` 和 `bundle.target_token`，用于验证事件级序列建模链路是否能独立跑通。

### [`configs/model_onetrans.yaml`](../configs/model_onetrans.yaml)

OneTrans 的预留配置。当前用于表达统一 token transformer 方向的配置形态。

### [`configs/model_hyformer.yaml`](../configs/model_hyformer.yaml)

HyFormer 的预留配置。当前用于表达 global/query token、sequence encoder、query boosting 方向的配置形态。

### [`configs/_smoke_raw.yaml`](../configs/_smoke_raw.yaml) 和 [`configs/_smoke_encoded.yaml`](../configs/_smoke_encoded.yaml)

smoke test 配置。把 epoch 和 batch/shard 参数调小，用于快速验证主流程。

## 8. `tests/` 测试

### [`tests/test_model_interfaces.py`](../tests/test_model_interfaces.py)

当前最重要的接口测试。

覆盖内容：

- `EncodedFeatureBundle` 包含 `flat`、`ns_tokens`、`sequence_tokens`、`domain_event_tokens`、`target_token`。
- 同 domain 多字段、单字段 domain 都能构造事件级 tokens，且 token shape 与 mask shape 对齐。
- `mlp`、`dcn`、`dcnv2_din`、`rankmixer`、`longer`、`rankmixer_longer` 都能 forward，并输出 `[batch]` shape。
- DIN、LONGER-lite、RankMixer+LONGER-lite 面对全 padding sequence 时不会产生 NaN。
- token merge 在序列长度不能整除 `token_merge_factor` 时仍能稳定 forward。

这类测试的价值很高：后续新增模型接口时，可以先在小 batch 上验证 shape 和 mask，再跑真实训练。

## 9. 模型接口设计详解

### 9.1 为什么要引入 `FeatureBatch`

最初项目的 batch 是一个普通字典，里面有：

- `scalar_int`
- `list_int`
- `list_mask`
- `dense_list`
- `label`
- `meta`

这个结构对 MLP/DCN 足够，因为它们只需要把所有特征池化后拼成一个大向量。但它不适合更复杂的 ranking model：

- DIN 要知道哪些 list 是行为序列，还要拿到 token-level embeddings 和 target item。
- LONGER 要对长序列做专门编码，不能只拿 mean pooling。
- RankMixer 要把非序列特征组织成 tokens。
- OneTrans/HyFormer 要同时处理 sequential tokens、non-sequential tokens 和 global/query tokens。

所以 `FeatureBatch` 的作用是先把“数据层输出”转成“模型层能理解的结构化输入”。

### 9.2 为什么要引入 `EncodedFeatureBundle`

不同模型需要不同特征视图：

- MLP/DCN/DCNv2：需要 `flat`。
- DIN：需要 `sequence_tokens` + `target_token`。
- RankMixer：需要 `ns_tokens`。
- LONGER-lite：需要 `domain_event_tokens` + `target_token`。
- OneTrans：需要把 `S tokens` 和 `NS tokens` 合并。
- HyFormer：需要 global/query tokens 与 sequence K/V 表示。

如果每个模型都自己从原始 batch 里重新编码，就会造成大量重复代码，也容易出现不一致。因此 `FeatureEncoderHub` 统一编码一次，输出 `EncodedFeatureBundle`，模型只消费自己需要的视图。

### 9.3 `FeatureEncoderHub` 的边界

`FeatureEncoderHub` 负责：

- 管理 embedding/projection modules。
- 生成 flat vector。
- 生成 non-sequential tokens。
- 生成 sequence token groups。
- 生成 same-domain event-level sequence groups。
- 生成 item-side target token。

它不负责：

- 训练循环。
- loss。
- checkpoint。
- 具体模型结构里的 attention、cross、token mixing。

这样做的好处是：以后实现 OneTrans 或 HyFormer 时，可以复用 tokenizer，但模型结构仍然保持独立。

### 9.4 模型注册接口

完整模型通过 `MODEL_REGISTRY` 注册。配置中优先使用：

```yaml
model:
  name: dcnv2_din
```

旧配置仍然支持：

```yaml
model:
  backbone: mlp
```

推荐新模型都使用 `model.name`。原因是 `backbone` 更像底层模块名，而 `dcnv2_din`、`rankmixer_longer`、`hyformer` 是完整 ranking model 名。

### 9.5 DCNv2+DIN 当前实现

`DCNv2DINModel` 的输入构造方式是：

1. `FeatureEncoderHub` 输出 `bundle.flat`。
2. 用全部 item 侧特征融合出 `bundle.target_token`。
3. 对每个 domain sequence column 做字段级 DIN attention pooling。
4. 把所有 DIN pooled vectors 拼接成 `din_repr`。
5. 拼接 `bundle.flat` 和 `din_repr`。
6. 送入 `DCNV2Backbone`。
7. 线性层输出二分类 logit。

字段级 DIN attention 的含义是：`DCNv2DINModel` 仍保持较保守的列级建模方式，每个序列列单独和 target item 做相关性建模。事件级对齐假设主要在 `domain_event_tokens`、`LongerModel` 和 `RankMixerLongerModel` 中使用，这样旧 baseline 行为不会被新序列接口改变。

### 9.6 RankMixer/LONGER-lite 当前实现

#### RankMixer

`RankMixerModel` 消费 `bundle.ns_tokens`。它先用 `TokenProjector` 把 token set 变成固定 `rankmixer.num_tokens`，再通过多层 `RankMixerBlock` 做 token mixing 和 per-token FFN，最后 flatten tokens 进入 MLP tower 输出 logit。

#### LONGER-lite

`LongerModel` 消费 `bundle.domain_event_tokens` 和 `bundle.target_token`。它按 domain 独立做位置编码、domain 编码、token merge 和 candidate-aware global token cross-attention，最后把所有 domain 的 global tokens 拼起来进入 tower。

#### RankMixer+LONGER-lite

当前路径：

```text
domain_event_tokens + target_token -> LongerLiteEncoder -> longer_tokens
ns_tokens + longer_tokens -> RankMixerEncoder -> tower -> logits
```

这条路径是后续 OneTrans/HyFormer 的接口地基：`domain_event_tokens` 对应事件级 `S tokens`，`ns_tokens` 对应 `NS tokens`，`target_token/global tokens` 对应 candidate-aware query/global token。

### 9.7 后续模型应该接在哪里

#### OneTrans

推荐路径：

```text
domain_event_tokens -> S tokens
ns_tokens -> NS tokens
concat(S tokens, SEP, NS tokens) -> OneTrans stack -> logits
```

注意 causal mask、pyramid compression 和 mixed parameterization 应该在 OneTrans 模型内部实现，不要放进训练脚本。

#### HyFormer

推荐路径：

```text
ns_tokens + sequence pooling -> global/query tokens
domain_event_tokens -> sequence K/V
HyFormer layers: Query Decoding <-> Query Boosting
top tokens -> tower -> logits
```

HyFormer 需要更强的 sequence grouping 和 token metadata，因此建议在实现前先确认 domain sequence 的字段语义。

## 10. 常用命令

下面命令默认使用已验证的 `fuxictr` conda 环境。

### Inspect 数据

```powershell
conda run -n fuxictr python scripts/inspect_data.py --config configs/base.yaml --config configs/data_demo.yaml
```

### 构建 Schema

```powershell
conda run -n fuxictr python scripts/build_schema.py --config configs/base.yaml --config configs/data_demo.yaml
```

### 训练 MLP

```powershell
conda run -n fuxictr python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_mlp.yaml
```

### 训练 DCN

```powershell
conda run -n fuxictr python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_dcn.yaml
```

### 训练 DCNv2+DIN

```powershell
conda run -n fuxictr python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_dcnv2_din.yaml
```

### 训练 RankMixer

```powershell
conda run -n fuxictr python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_rankmixer.yaml
```

### 训练 LONGER-lite

```powershell
conda run -n fuxictr python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_longer.yaml
```

### 训练 RankMixer+LONGER-lite

```powershell
conda run -n fuxictr python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_rankmixer_longer.yaml
```

### raw smoke

```powershell
conda run -n fuxictr python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/_smoke_raw.yaml --config configs/model_rankmixer_longer.yaml
```

### encoded smoke

```powershell
conda run -n fuxictr python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/_smoke_encoded.yaml --config configs/model_rankmixer_longer.yaml --data-mode encoded --rebuild-encoded
```

### Eval

```powershell
conda run -n fuxictr python scripts/eval.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_rankmixer_longer.yaml --checkpoint outputs/checkpoints/best_auc.pt
```

注意：`eval.py` 仍按传入配置构建模型，所以评估 RankMixer/LONGER checkpoint 时必须传入对应 model config。只传 `base.yaml` 和 `data_demo.yaml` 会按默认 MLP 建模，导致 state dict 不匹配。

### 单元测试

```powershell
conda run -n fuxictr python -m unittest discover -s tests
```

## 11. 新增模型的推荐步骤

假设要新增一个完整模型 `my_model`：

1. 在 `src/models/rankers.py` 或新的 `src/models/my_model.py` 中实现 `RankingModel` 子类。
2. 让它消费 `FeatureEncoderHub(batch)` 返回的 `EncodedFeatureBundle`。
3. 用 `@register_model("my_model")` 注册构建函数。
4. 新增 `configs/model_my_model.yaml`，设置 `model.name: my_model`。
5. 在 `tests/test_model_interfaces.py` 或新测试文件中增加 forward shape、mask、全 padding 等测试。
6. 跑 unit test。
7. 跑 raw smoke。
8. 跑 encoded smoke。
9. 如果有实质指标或模块进展，更新 `AGENTS.md`。

通常不应该修改：

- `src/training/engine.py`
- `scripts/train.py`
- `scripts/eval.py`
- raw/encoded shard 格式

除非新增模型真的需要新的数据协议，例如多目标 label、负采样、样本级候选集合、事件级对齐特征等。

## 12. 常见问题排查

### 12.1 AUC 异常

先检查：

- label mapping 是否仍是 `{1, 2} -> {0, 1}`。
- train/valid 时间切分是否正确。
- `outputs/reports/metrics.jsonl` 中 train AUC 和 valid AUC 是否严重背离。
- 是否误用了旧 checkpoint 或不同 config eval。
- demo 只有 1000 行，单次 smoke AUC 波动不代表真实性能。

### 12.2 shape mismatch

优先检查：

- `data/artifacts/preprocess_stats.json`
- `FeatureEncoderHub.flat_dim`
- `bundle.feature_meta`
- list/sequence mask shape 是否和 token shape 前两维一致。
- 配置中的 `embedding_dim`、`hidden_dims`、`cross_num_layers`。

建议先写小 batch 单测，而不是直接跑完整训练。

### 12.3 encoded manifest 不兼容

encoded 模式依赖签名。如果 schema、vocab、split、max length、hash bucket、dense dtype 等变化，旧 shard 可能不再兼容。

解决方式：

```powershell
conda run -n fuxictr python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_dcnv2_din.yaml --data-mode encoded --rebuild-encoded
```

### 12.4 checkpoint 加载失败

常见原因：

- checkpoint 对应的模型配置和当前 eval 配置不一致。
- 修改了模型结构但尝试加载旧参数。
- artifact dir 中的 vocab/schema 与当前数据不一致。

排查顺序：

1. 看 checkpoint 内保存的 `config`。
2. 看 `artifact_dir` 指向哪里。
3. 确认 eval 命令使用的 model config 与训练一致。

### 12.5 DIN 全 padding 序列 NaN

当前 `DINAttentionPooling` 已在全 padding mask 情况下做稳定处理，并有单测覆盖。如果后续改 attention，请保留类似测试。

### 12.6 新模型误改训练主流程

如果实现新模型时发现必须修改 `train.py` 或 `engine.py`，先问自己：

- 是不是模型没有遵守 `forward(batch) -> logits`？
- 是不是应该把逻辑放进 `FeatureEncoderHub` 或 ranker 内部？
- 是不是真的改变了任务定义，例如从 pointwise 二分类变成 listwise ranking？

大多数 ranking backbone 替换都不应该影响训练主流程。

## 13. 推荐阅读顺序

如果你是第一次读这个项目，建议按下面顺序：

1. [`AGENTS.md`](../AGENTS.md)：了解当前状态和重要结论。
2. [`configs/base.yaml`](../configs/base.yaml)：理解项目默认参数。
3. [`scripts/train.py`](../scripts/train.py)：理解训练主流程。
4. [`src/data/schema.py`](../src/data/schema.py)：理解列如何分组。
5. [`src/data/preprocess.py`](../src/data/preprocess.py)：理解特征如何编码。
6. [`src/models/features.py`](../src/models/features.py)：理解模型输入接口。
7. [`src/models/tokenizers.py`](../src/models/tokenizers.py)：理解特征如何变成多视图 bundle。
8. [`src/models/sequence.py`](../src/models/sequence.py)：理解事件级序列和 LONGER-lite 如何建模。
9. [`src/models/rankmixer.py`](../src/models/rankmixer.py)：理解 token mixing backbone。
10. [`src/models/rankers.py`](../src/models/rankers.py)：理解 MLP/DCN/DCNv2+DIN/RankMixer/LONGER 如何消费 bundle。
11. [`tests/test_model_interfaces.py`](../tests/test_model_interfaces.py)：理解接口应该满足哪些基本约束。

如果你要新增模型，从第 6 步开始重点看；如果你要改数据处理，从第 4 步和第 5 步开始重点看。

## 14. 小结

当前框架的核心改造价值在于：把“数据如何编码”和“模型如何消费特征”分开了。

- 数据层继续稳定地产生 legacy batch。
- `FeatureBatch` 把 legacy batch 结构化。
- `FeatureEncoderHub` 统一生成 flat、tokens、sequence、target 等多视图。
- `MODEL_REGISTRY` 让完整模型通过 `model.name` 切换。
- MLP/DCN 仍可作为 benchmark。
- DCNv2+DIN 已作为下一代 baseline 接入。
- RankMixer、LONGER-lite、RankMixer+LONGER-lite 已作为 token/事件级序列接口的工程验证版接入。
- OneTrans/HyFormer 的接口入口仍然预留，后续可复用 `domain_event_tokens`、`ns_tokens` 和 target/global token 语义继续实现。

后续工作的原则是：新增模型优先新增模型文件和配置，尽量不动训练脚本、评估脚本和数据协议。这样项目会越来越像一个可扩展的 ranking model playground，而不是一堆互相缠住的实验脚本。

## 15. 阶段一工程收敛更新

本阶段没有改变 baseline 策略，也没有新增模型能力；目标是降低后续扩展模型和扩展数据规模时的维护成本。

- 训练与评估入口已收敛到共享编排模块 `src/training/experiment.py`。`scripts/train.py` 和 `scripts/eval.py` 只保留 CLI、训练循环或评估调用，schema、split、preprocess、loader 构建逻辑集中维护。
- `raw` in-memory 模式保留为 demo、smoke、debug 入口，但新增 `data.raw_in_memory_max_rows` 保护。超过阈值时需要改用 `--data-mode encoded`，或显式传入 `--allow-raw-in-memory` 表示这是一次有意的小规模调试。
- `eval.py` 默认使用 checkpoint 内保存的 `config`、`artifact_dir` 和 `data_mode`。命令行传入的 `--config` 现在是显式覆盖项，因此不再要求评估 RankMixer/LONGER 等 checkpoint 时额外传对应模型配置。
- 模型构建统一走 `src.models.factory.build_model`。原先容易误导的 `BaselineRecModel` 包装层已移除，只保留兼容性的 `build_model` re-export。
- 删除了未使用的 `training.engine.fit` 包装函数，保留当前实际使用的 `train_one_epoch` 和 `evaluate`。
- `src.data.streaming` 在 `pyarrow.dataset` 扩展不可用时会回退到 `pyarrow.parquet.ParquetFile.iter_batches`，避免训练入口因为环境里的 Arrow dataset 组件缺失而无法启动。
- 改造后 smoke 结果：MLP raw 1 epoch valid AUC 为 `0.523463`；MLP encoded 1 epoch 与默认 checkpoint eval valid AUC 为 `0.529697`。这些仍是功能验证，不作为模型优劣结论。

保留的分析与报告产物包括 `docs/technical_report.md`、`outputs/reports/raw_feature_semantics.md`、`outputs/reports/metrics.jsonl`、`data/artifacts/raw_semantic_stats.json` 等。本阶段清理范围只限代码冗余和无效注释。

## 16. 阶段二 DCNv2+DIN 主 Baseline 更新

本阶段把 `dcnv2_din` 明确推进为比赛主 baseline，但仍保留 `mlp` 作为 sanity/debug baseline。本阶段没有实现 OneTrans、HyFormer 或 InterFormer 的完整模型。

- `DCNv2+DIN` 的序列输入现在支持两种来源：`model.din.sequence_source: field` 使用原先逐列 sequence token；`domain_event` 使用同一 domain 内已融合的 event token。默认配置已切到 `domain_event`。
- 新增 paired token fusion：`model.paired_token_fusion.enabled: true` 时，`FeatureEncoderHub` 会根据 `preprocess_stats.paired_feature_groups` 将 `ID list + dense side value` 融合成 token 序列。当前主配置使用 `concat_linear`。
- paired side value 会按 ID-list 长度做截断或补零，保证缺失、长度不齐和全 padding 时模型前向稳定。这个对齐假设需要在全量数据上继续验证。
- `DCNv2+DIN` 会把 domain-event DIN 向量和 paired-token DIN 向量追加到 flat 特征后，再进入 DCNv2 backbone。
- 新增可选 UAUC/group AUC 指标：`metrics.compute_uauc: true`、`metrics.group_key: user_id`。只有同时包含正负样本的用户组会参与 UAUC。
- 阶段二 smoke：`DCNv2+DIN` encoded 1 epoch valid AUC 为 `0.569870`；默认 checkpoint eval AUC 一致。demo 上 UAUC 为 `NaN`，因为没有有效的正负混合用户组。

当前 baseline 梯队建议：

- `mlp`：sanity baseline，用于验证数据、label、split、预处理和训练入口。
- `dcn`：非序列特征交互 baseline。
- `dcnv2_din`：primary baseline，优先用于后续比赛实验。
- `rankmixer` / `longer` / `rankmixer_longer`：进阶实验模型，等主 baseline 稳定后再系统调参。
