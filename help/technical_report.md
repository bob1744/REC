# TAAC2026 官方 Baseline 开发手册

> 本文件是面向人类理解的长版资料。agent 默认先读 `docs/PROJECT_CONTEXT.md`、`docs/CODE_STRUCTURE.md` 和 `docs/PLATFORM_CONTRACTS.md`。

本文面向后续开发者和 coding agent，说明当前比赛主线 baseline 的代码组织、数据流、模型结构、训练/推理链路、已验证结果和后续优化方向。

当前项目主线已经收敛到官方平台上传结构：

- 训练上传包以 `example/` 为准。
- 评估上传包以 `example_infer/` 为准。
- 旧自研工程只作为归档参考，不再作为默认开发入口。

本文不复述旧工程的实验历史，也不再围绕旧的自研训练框架展开。实验流水账统一记录到 `docs/progress_log.md`，平台规则细节见 `docs/platform_rules_report.md`，训练参数完整清单见 `docs/train_args_reference.md`。

## 1. 当前结论

官方 baseline 已经完成一次端到端平台验证：

| 项目 | 结果 |
| --- | --- |
| 训练入口 | `example/run.sh` |
| 评估入口 | `example_infer/infer.py`，包含无参数 `main()` |
| 官方测评 Score | `0.80805` |
| 推理用时 | 约 `400s` |
| 当前基线用途 | 后续模型、参数和推理优化的第一版对照线 |

这说明当前 baseline 不是纯本地 demo，而是已经跑通过训练、checkpoint 发布、模型选择、评估推理和官方打分的完整链路。后续任何实质改动都应该和 `0.80805 / 400s` 做对照，同时记录训练资源、评估状态和平台风险。

需要注意：训练侧 `AUC/valid` 是内部验证集指标，官方 `Score` 是平台测试集最终指标。两者数据分布和评分口径可能不同，不能直接等同。

## 2. 平台链路

官方平台链路分为训练和评估两段：

1. 上传训练代码包，根入口必须包含 `run.sh`。
2. 平台执行 `run.sh`，训练脚本从 `TRAIN_DATA_PATH` 读取数据。
3. checkpoint 必须写入 `TRAIN_CKPT_PATH` 下以 `global_step` 开头的目录。
4. 从训练任务输出中选择 checkpoint 并发布为模型。
5. 创建评估任务，选择已发布模型并上传评估代码包。
6. 评估代码入口必须是 `infer.py`，且包含无参数 `main()`。
7. 推理脚本从 `EVAL_DATA_PATH` 读取测试集，从 `MODEL_OUTPUT_PATH` 读取已发布模型输出。
8. 推理脚本生成 `EVAL_RESULT_PATH/predictions.json`。
9. 平台读取 `predictions.json` 并计算最终 `Score`。

训练阶段关键环境变量：

| 变量 | 用途 |
| --- | --- |
| `TRAIN_DATA_PATH` | 训练数据目录 |
| `TRAIN_CKPT_PATH` | checkpoint 输出目录 |
| `TRAIN_TF_EVENTS_PATH` | TensorBoard scalar 输出目录 |
| `USER_CACHE_PATH` | 训练和评估共享缓存目录，配额约 20GB |

评估阶段关键环境变量：

| 变量 | 用途 |
| --- | --- |
| `MODEL_OUTPUT_PATH` | 平台发布模型后暴露给评估容器的模型目录 |
| `EVAL_DATA_PATH` | 测试数据目录 |
| `EVAL_RESULT_PATH` | 推理结果输出目录 |
| `USER_CACHE_PATH` | 共享缓存目录 |

当前仍需谨慎处理的未确认事项：

- 官方最终 `Score` 的具体计算逻辑。
- 平台测试集在 `EVAL_DATA_PATH` 下的精确目录结构。
- `MODEL_OUTPUT_PATH` 的精确内部结构。
- 如果测试集中同一个 `user_id` 出现多行，官方是否要求聚合以及如何聚合。

因此推理代码要保留存在性检查和日志输出，不要把未确认目录结构写死。

## 3. 训练上传包

`example/` 是当前训练上传包来源，包含：

| 文件 | 职责 |
| --- | --- |
| `run.sh` | 平台训练入口，设置 `PYTHONPATH` 并启动 `train.py` |
| `train.py` | 解析参数和环境变量，构建数据、模型、训练器 |
| `dataset.py` | 读取 Parquet 和 `schema.json`，生成 PyTorch batch |
| `model.py` | 定义 `PCVRHyFormer`、NS tokenizer、序列模块和预测接口 |
| `trainer.py` | 训练循环、验证、TensorBoard、EarlyStopping、checkpoint 保存 |
| `utils.py` | 日志、随机种子、EarlyStopping、Focal Loss 等工具 |
| `ns_groups.json` | 可选 NS 特征分组配置示例 |

### 3.1 `run.sh`

`run.sh` 先将脚本目录加入 `PYTHONPATH`，保证同目录模块可直接 import。当前激活配置为 RankMixer 风格 NS tokenizer：

```bash
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    "$@"
```

这几个参数是当前平台 baseline 的实际起点：

- `--ns_tokenizer_type rankmixer`：把离散特征 embedding 拼接后切成固定数量 NS token。
- `--user_ns_tokens 5`、`--item_ns_tokens 2`：显式控制用户侧和物品侧 NS token 数。
- `--num_queries 2`：每个序列域生成 2 个 query token。
- `--ns_groups_json ""`：不读取 `ns_groups.json`，先使用每个特征一个 group 的默认分组，再交给 RankMixer tokenizer 压缩成固定 token 数。
- `--emb_skip_threshold 1000000`：vocab size 超过阈值的特征不创建 embedding，用零向量占位以控制显存。
- `--num_workers 8`：覆盖 `train.py` 默认的 16 个 worker，降低平台共享内存和调度风险。

`run.sh` 中保留了 GroupNSTokenizer 的注释配置，但当前不是默认主线。切换前需要重新确认 `d_model % T == 0`，其中 `T = num_queries * 序列域数量 + NS token 数量`。

### 3.2 `train.py`

`train.py` 是训练编排入口，核心流程是：

1. 解析 CLI 参数。
2. 用平台环境变量覆盖路径参数。
3. 创建 checkpoint、日志和 TensorBoard 目录。
4. 读取 `schema.json`。
5. 解析 `seq_max_lens`。
6. 调用 `get_pcvr_data(...)` 构建 train/valid DataLoader。
7. 解析或生成 NS groups。
8. 根据数据 schema 构建 `PCVRHyFormer`。
9. 创建 `PCVRHyFormerRankingTrainer`。
10. 启动训练并关闭 TensorBoard writer。

路径参数的优先级是平台环境变量高于命令行：

| CLI 参数 | 环境变量覆盖 |
| --- | --- |
| `--data_dir` | `TRAIN_DATA_PATH` |
| `--ckpt_dir` | `TRAIN_CKPT_PATH` |
| `--log_dir` | `TRAIN_LOG_PATH` |
| 无 CLI 参数 | `TRAIN_TF_EVENTS_PATH` 写入 `args.tf_events_dir` |

如果没有传入 `--schema_path`，训练脚本默认使用：

```text
<TRAIN_DATA_PATH>/schema.json
```

这只是当前官方示例体现出的布局。除非平台进一步确认，不应在其他地方扩展出更多固定文件名假设。

## 4. 数据管道

数据管道在 `example/dataset.py` 中实现，核心类是 `PCVRParquetDataset`，继承自 `IterableDataset`。

### 4.1 输入与切分

数据输入支持：

- 一个包含 `*.parquet` 的目录。
- 一个单独 parquet 文件。

训练脚本通过 `get_pcvr_data(...)` 扫描所有 parquet 文件的 Row Group，并按 Row Group 做 train/valid 切分：

- `valid_ratio`：取尾部 Row Groups 作为验证集，默认 `0.1`。
- `train_ratio`：在训练 Row Groups 中取前 N%，默认 `1.0`。
- `buffer_batches`：训练时局部 shuffle 缓冲窗口，单位是 batch，默认 `20`。

这种切分方式简单、平台友好，但它是 Row Group 级别，不是严格的逐样本时间切分。后续如果怀疑验证集和线上分布不一致，应优先检查 Row Group 顺序与时间分布。

### 4.2 `schema.json`

`schema.json` 是数据和模型之间的核心契约。当前代码从其中读取：

- `user_int`
- `item_int`
- `user_dense`
- `item_dense`
- `seq`

`FeatureSchema` 会把每个 feature id 映射成展平张量中的 `(offset, length)`。训练和推理都依赖这个 offset/length 来构建模型输入和 feature specs。

### 4.3 Batch 结构

`PCVRParquetDataset` 每次产出一个 batch dict，主要字段包括：

| 字段 | 含义 |
| --- | --- |
| `user_int_feats` | 用户侧离散特征，shape 约为 `[B, total_user_int_dim]` |
| `item_int_feats` | 物品侧离散特征，shape 约为 `[B, total_item_int_dim]` |
| `user_dense_feats` | 用户侧连续特征 |
| `item_dense_feats` | 物品侧连续特征 |
| `seq_a` / `seq_b` / `seq_c` / `seq_d` | 各序列域特征，shape 约为 `[B, sideinfo_count, L]` |
| `seq_*_len` | 序列有效长度 |
| `seq_*_time_bucket` | 序列事件相对当前样本时间的分桶 id |
| `label` | 训练标签 |
| `timestamp` | 当前样本时间戳 |
| `user_id` | 推理输出需要使用的 key |
| `_seq_domains` | 当前 schema 中实际存在的序列域列表 |

训练标签由 `label_type == 2` 映射为正样本。评估阶段 `is_training=False` 时，dataset 返回全 0 label 占位，推理逻辑不会使用 label。

### 4.4 序列与时间桶

默认序列截断配置是：

```text
seq_a:256,seq_b:256,seq_c:512,seq_d:512
```

每个序列域会按 schema 中配置的 sideinfo 列组成 `[B, sideinfo_count, L]`。时间桶由样本 `timestamp` 和序列事件 timestamp 的差值计算，`0` 表示 padding，其余桶来自 `BUCKET_BOUNDARIES`。模型侧的 `NUM_TIME_BUCKETS` 必须和 dataset 中边界数量保持一致，因此训练和推理都从 `dataset.py` 常量推导，不把桶数作为独立超参数。

### 4.5 vocab 越界与性能细节

离散特征值会按 vocab size 做检查。当前默认 `clip_vocab=True`，越界 id 会被截断为 0，相当于 padding/unknown。这样更适合平台运行，因为测试集可能出现训练 schema 覆盖不到的 id；代价是这部分信息会丢失。

数据管道做了几项面向平台的性能处理：

- 预分配 numpy buffer，减少 batch 构造时反复分配。
- 预计算列索引和处理计划，避免逐行查列。
- 使用 `file_system` tensor sharing，降低多 worker 时 `/dev/shm` 耗尽风险。
- 序列 padding 和时间桶构造尽量批量化。

这些优化使当前 baseline 可以直接读取原始 Parquet，不需要额外离线预处理产物。

## 5. 模型框架

模型定义在 `example/model.py`，主类是 `PCVRHyFormer`。它是一个 pointwise CVR 二分类模型，输入用户特征、物品特征和多域行为序列，输出单个 logit。

### 5.1 `ModelInput`

训练器和推理脚本都会把 batch dict 转成 `ModelInput`：

```python
ModelInput(
    user_int_feats,
    item_int_feats,
    user_dense_feats,
    item_dense_feats,
    seq_data,
    seq_lens,
    seq_time_buckets,
)
```

其中 `seq_data`、`seq_lens`、`seq_time_buckets` 都按 domain 组织，便于模型处理动态序列域。

### 5.2 非序列特征：NS tokenizer

模型支持两种 NS tokenizer：

| 类型 | 行为 | 当前状态 |
| --- | --- | --- |
| `group` | 按 `ns_groups.json` 或默认 singleton groups 聚合，每个 group 投影成一个 token | 备用路径 |
| `rankmixer` | 每个 feature/group embedding 后拼接成长向量，再切分成固定数量 token 并投影到 `d_model` | 当前默认 |

当前 `run.sh` 选择 `rankmixer`，并指定用户侧 5 个 NS token、物品侧 2 个 NS token。dense 特征也会投影成 token 参与后续交互。

`emb_skip_threshold` 会影响 embedding 创建：vocab size 超过阈值的特征不建 embedding，forward 时用零向量代替。这是显存保护开关，但可能损失高基数特征信息。

### 5.3 序列特征

每个序列域先将 sideinfo 离散特征 embedding 后拼接，再投影到 `d_model`。如果启用时间桶，则把 time bucket embedding 加到序列 token 上。

序列 encoder 支持：

| `seq_encoder_type` | 说明 |
| --- | --- |
| `swiglu` | 轻量 FFN 路径，无注意力 |
| `transformer` | 标准 self-attention encoder，当前默认 |
| `longer` | Top-K compressed sequence encoder，使用 `seq_top_k` 和可选 causal mask |

可选 `--use_rope` 会在注意力中启用 RoPE 位置编码。当前默认不开启。

### 5.4 HyFormer Block

`PCVRHyFormer` 的主体由多层 `MultiSeqHyFormerBlock` 组成。每层大致包含：

1. 每个序列域独立做 Sequence Evolution。
2. Query token 对对应序列做 Query Decoding。
3. 所有 query token 与 NS token 合并。
4. `RankMixerBlock` 做 Query Boosting。

`rank_mixer_mode='full'` 时会做 token mixing + per-token FFN，并要求：

```text
d_model % T == 0
T = num_queries * 序列域数量 + num_ns
```

当前激活配置的实际 `T` 由平台数据 `schema.json` 中的序列域数量、离散 NS token 数和 dense token 是否存在共同决定。训练日志会输出 `num_ns`、`T`、`d_model` 和 `rank_mixer_mode`；平台 baseline 已跑通，说明本次实际组合满足该约束。后续调整 `num_queries`、NS token 数、dense 特征处理或 `d_model` 时，必须以训练日志和实际 schema 为准重新检查，不要只按 `run.sh` 参数手算。

### 5.5 输出

模型最终将 token 表示汇总后经过输出层得到 logit：

- 训练时 `forward(...)` 返回 logits。
- 推理时 `predict(...)` 返回 logits 和中间 embedding。
- 推理脚本对 logits 做 `sigmoid`，得到 0 到 1 的 conversion probability。

当前任务是 pointwise 二分类，不是 recall、candidate generation 或 listwise ranking。

## 6. 训练机制

训练逻辑在 `example/trainer.py` 中。类名是 `PCVRHyFormerRankingTrainer`，但当前实际训练目标是 pointwise binary classification。

### 6.1 损失与指标

支持两种 loss：

| 参数 | 说明 |
| --- | --- |
| `--loss_type bce` | `BCEWithLogitsLoss`，当前默认 |
| `--loss_type focal` | Focal Loss，使用 `focal_alpha` 和 `focal_gamma` |

验证指标：

- `AUC/valid`：用 `sklearn.metrics.roc_auc_score` 计算。
- `LogLoss/valid`：用 BCE with logits 计算。
- `Loss/train`：训练 step loss，写入 TensorBoard。

当验证集中标签只有单一类别或指标不可计算时，代码会走降级逻辑。平台分数不由这些本地指标直接决定。

### 6.2 优化器

模型如果提供 `get_sparse_params()` 和 `get_dense_params()`，训练器会使用双优化器：

| 参数组 | 优化器 | 默认学习率 |
| --- | --- | --- |
| embedding / sparse params | `Adagrad` | `sparse_lr=0.05` |
| 非 embedding / dense params | `AdamW` | `lr=1e-4` |

这种拆分适合包含大量稀疏离散特征的推荐模型。调参时应区分 dense lr 和 sparse lr，不要只看一个学习率。

### 6.3 EarlyStopping 与验证频率

默认 `num_epochs=999`，实际训练通常由 EarlyStopping 停止：

- `patience=5`
- 指标是 valid AUC，越高越好
- `eval_every_n_steps=0` 时每个 epoch 末验证
- 如果设置 `eval_every_n_steps > 0`，会按 step 做额外验证

当前平台截图显示 valid AUC 较早进入平台期，因此后续不建议只靠延长同配置训练获取收益。

### 6.4 高基数 embedding 重初始化

训练器支持在 epoch 结束后重初始化高基数 embedding：

- `reinit_sparse_after_epoch`
- `reinit_cardinality_threshold`

默认阈值为 0 时不会实际重置任何 embedding。后续如果开启，需要记录对 AUC、LogLoss、显存和推理的影响，避免引入不可解释波动。

## 7. Checkpoint 与发布

平台要求 checkpoint 写在 `TRAIN_CKPT_PATH` 下，且目录名必须以 `global_step` 开头。当前训练器会在 new best 时保存：

```text
global_step{N}.layer={num_hyformer_blocks}.head={num_heads}.hidden={d_model}.best_model/
```

目录中关键文件：

| 文件 | 作用 |
| --- | --- |
| `model.pt` | `state_dict` 权重 |
| `schema.json` | 训练时使用的特征布局 |
| `train_config.json` | 训练时的结构参数、数据参数和优化参数 |
| `ns_groups.json` | 可选，使用 group 配置时复制到 checkpoint 目录 |

这些 sidecar 文件是推理端复现模型结构的关键。尤其是 `train_config.json`，推理脚本会用它恢复 `d_model`、`num_queries`、`num_hyformer_blocks`、`seq_encoder_type`、`rank_mixer_mode`、`use_time_buckets`、NS tokenizer 类型等结构参数。

平台评估选择的是发布后的模型目录，不是本地路径。发布前必须确认选中的 `global_step*` 目录确实包含 `model.pt`，否则评估阶段会因找不到权重失败。

## 8. 评估上传包

`example_infer/` 是当前评估上传包来源，包含：

| 文件 | 职责 |
| --- | --- |
| `infer.py` | 平台评估入口，读取模型、测试数据并写出 `predictions.json` |
| `dataset.py` | 与训练侧同源的数据读取逻辑 |
| `model.py` | 与训练侧同源的模型定义 |

评估入口必须是：

```python
def main() -> None:
    ...
```

### 8.1 推理主流程

`infer.py` 的主流程是：

1. 读取 `MODEL_OUTPUT_PATH`、`EVAL_DATA_PATH`、`EVAL_RESULT_PATH`。
2. 创建结果目录。
3. 选择设备，优先 CUDA。
4. 优先使用 `MODEL_OUTPUT_PATH/schema.json`，缺失时回退到 `EVAL_DATA_PATH/schema.json`。
5. 从 `MODEL_OUTPUT_PATH/train_config.json` 读取训练配置。
6. 解析 `seq_max_lens`。
7. 创建 `PCVRParquetDataset(is_training=False)`。
8. 根据 schema 和训练配置重建 `PCVRHyFormer`。
9. 在 `MODEL_OUTPUT_PATH` 下寻找第一个 `*.pt` 并严格加载。
10. `model.eval()` + `torch.no_grad()` 执行推理。
11. 对 logits 做 sigmoid。
12. 写出 `EVAL_RESULT_PATH/predictions.json`。

输出格式必须是：

```json
{
  "predictions": {
    "user_id": 0.1234
  }
}
```

value 必须是 0 到 1 的浮点概率。

### 8.2 结构一致性风险

推理端严格 `load_state_dict(..., strict=True)`。如果推理构建出的模型结构和训练 checkpoint 不一致，会直接失败。这类问题通常来自：

- `train_config.json` 缺失。
- 训练和推理的 `model.py` 不一致。
- `schema.json` 不一致。
- `ns_groups.json` 与 schema 中的 fid 不匹配。
- 训练改了结构参数，但推理 fallback 仍使用默认值。

因此后续每次修改训练参数或模型结构，都要确认 checkpoint sidecar 文件完整，并同步评估包中的 `model.py` / `dataset.py` / `infer.py`。

### 8.3 推理性能关注点

当前官方 baseline 推理用时约 `400s`。后续模型 scaling up 时，推理时间很可能成为约束。优先关注：

- `batch_size` 是否可以在显存允许下增大。
- `num_workers` 是否过大导致 I/O 或共享内存压力。
- 序列长度 `seq_max_lens` 是否过长。
- `num_queries`、NS token 数、HyFormer 层数是否明显增加 attention 成本。
- 是否重复读取或重复构建可缓存对象。

推理优化必须以不破坏 `predictions.json` 完整性为前提。

## 9. 已验证 baseline 结果

2026-04-26 直接运行官方 baseline 后，平台评估结果为：

| 项目 | 结果 |
| --- | --- |
| 代码来源 | 官方 baseline，未做策略改动 |
| 官方测评 Score | `0.80805` |
| 推理用时 | 约 `400s` |
| 结论 | 可作为后续实验的第一版对照线 |

资源监控来自平台截图，图表提示有约 5 分钟延迟，以下按截图近似汇总：

| 资源 | 观测结果 |
| --- | --- |
| 训练监控时间范围 | 约 2026-04-26 01:52 到 10:13 |
| GPU 利用率 | 前段多在约 `100%` 附近并伴随尖峰；中后段波动增大；末段大多约 `250%` 到 `320%`，峰值接近 `390%`，可能是多卡或分区聚合口径 |
| GPU 显存 | 大部分时间约 `14.6GB` 到 `15.7GB`；中途有一次短暂下降到约 `5.4GB` 后恢复 |
| CPU 利用率 | 大部分时间约 `14%` 到 `16%`；后段提升到约 `18%` 到 `20%`；最高约 `24%` |
| 内存 | 从约 `19.5GB` 升至 `28GB` 到 `30GB`，随后主要稳定在约 `29GB` 到 `30GB`，周期性短暂回落 |

训练曲线截图结论：

| 指标 | 观测结果 |
| --- | --- |
| `Loss/train` | 到约 `42,580` step；主体集中在约 `0.18` 到 `0.30`，有少量尖峰，最大尖峰接近 `0.9` |
| `AUC/valid` | 基本稳定在约 `0.85` 到 `0.86` |
| `LogLoss/valid` | 大约在 `0.22` 到 `0.23` 区间，小幅波动 |

整体判断：

- 训练没有明显发散。
- valid 指标较早进入平台期，单纯延长同配置训练的优先级不高。
- 资源瓶颈更像是 GPU 显存、系统内存和推理吞吐，不是 CPU。
- 后续每次实验都要同时记录分数和推理时间，避免只提升 Score 但推理时间失控。

## 10. 后续优化方向

建议按小步实验推进，不要一次改多个高影响变量。

### 10.1 固化 baseline

先把当前 `0.80805 / 400s` 作为稳定对照：

- 记录训练参数、checkpoint 目录、发布时间和评估任务。
- 平台上传前建议打 tag，例如 `submit-20260426-official-baseline`。
- 后续每个实验都在 `docs/progress_log.md` 记录分支、改动、资源、分数和结论。

### 10.2 低风险调参

优先尝试：

- `lr`、`sparse_lr`
- `dropout_rate`
- `batch_size`
- `valid_ratio` 和 `eval_every_n_steps`
- `loss_type=bce/focal`、`focal_alpha`、`focal_gamma`
- `emb_skip_threshold`
- `seq_id_threshold`

这些改动通常不改变模型接口，平台提交风险较低。

### 10.3 参数 scaling up

可以小幅增加模型容量，但必须盯住显存和推理时间：

- `d_model`
- `num_hyformer_blocks`
- `num_queries`
- `user_ns_tokens` / `item_ns_tokens`
- `hidden_mult`
- `seq_encoder_type`
- `seq_top_k`

每次 scaling 前先检查：

```text
d_model % (num_queries * 序列域数量 + num_ns) == 0
```

如果不满足，可以选择调整 `d_model`、减少 token 数，或把 `rank_mixer_mode` 改为不要求整除的模式；这类改动要单独记录风险。

### 10.4 序列长度与推理成本

当前 `seq_c`、`seq_d` 默认长度为 512，attention 成本较高。可做成对实验：

- 降低长序列长度，看推理时间是否明显下降、Score 是否可接受。
- 增加短序列或长序列长度，看 Score 是否有收益。
- 对比 `transformer`、`swiglu`、`longer` 的速度和分数。

序列长度实验要同时记录 GPU 显存、推理时间和官方分数。

### 10.5 NS 分组实验

当前默认不使用 `ns_groups.json`，而是 singleton groups + RankMixer tokenizer。后续可比较：

- 当前 `rankmixer` token 化。
- `group` tokenizer + `ns_groups.json`。
- 不同 user/item NS token 数。

这类实验容易影响 `T` 和 `d_model` 整除约束，必须同步检查训练和推理配置。

## 11. 提交风险与检查清单

### 11.1 训练上传前

- `example/run.sh` 存在。
- `example/` 中包含 `train.py`、`dataset.py`、`model.py`、`trainer.py`、`utils.py`。
- 上传包不包含本地数据、缓存、日志、checkpoint、`.venv` 或论文 PDF。
- 代码大小不超过 100MB。
- checkpoint 输出目录来自 `TRAIN_CKPT_PATH`。
- checkpoint 子目录以 `global_step` 开头。
- TensorBoard scalar 写入 `TRAIN_TF_EVENTS_PATH`。
- 修改 Python 后已做语法检查。
- 正式提交前已更新 `docs/progress_log.md`。

### 11.2 评估上传前

- `example_infer/infer.py` 存在。
- `infer.py` 包含无参数 `main()`。
- `example_infer/` 中的 `dataset.py` 和 `model.py` 与训练侧结构兼容。
- 推理从 `MODEL_OUTPUT_PATH` 读取模型和 sidecar。
- 推理从 `EVAL_DATA_PATH` 读取测试数据。
- 输出写到 `EVAL_RESULT_PATH/predictions.json`。
- `predictions.json` 顶层包含 `predictions` 字段。
- 概率值在 `[0, 1]` 范围内。
- 不上传训练数据、测试数据、缓存或 checkpoint。

### 11.3 常见失败点

| 现象 | 优先检查 |
| --- | --- |
| 平台找不到 checkpoint | `TRAIN_CKPT_PATH` 下是否存在 `global_step*` 目录，目录中是否有 `model.pt` |
| 推理加载权重失败 | `train_config.json`、`schema.json`、`model.py` 是否与训练一致 |
| 推理找不到模型文件 | `MODEL_OUTPUT_PATH` 是否指向实际 checkpoint 目录，目录下是否有 `*.pt` |
| 评估失败 | `predictions.json` 路径、格式、key、概率范围和样本覆盖 |
| 显存不足 | 降 `batch_size`、`d_model`、序列长度、query/token 数或提高 `emb_skip_threshold` |
| 推理超时 | 降序列长度、减少模型层数/token 数、调整 batch size 和 worker |

## 12. 推荐工作流

每次实验建议按下面流程：

1. 从稳定主线开实验分支。
2. 只改一到两个核心变量。
3. 先做本地语法检查。
4. 上传训练包并记录训练任务。
5. 发布 checkpoint 前确认 `model.pt` 和 sidecar 文件齐全。
6. 上传评估包并记录 Score 与推理时间。
7. 更新 `docs/progress_log.md`。
8. 如果分数或工程稳定性有实质收益，再考虑合回主线并打 tag。

当前最重要的工程原则是：训练和推理必须成对维护。任何影响 `PCVRHyFormer` 构造参数、schema 解释、NS tokenizer 或序列处理的改动，都必须同时检查 `example/` 和 `example_infer/`。
