# 官方示例文件说明

> 本文件是面向人类理解的长版资料。agent 默认先读 `docs/CODE_STRUCTURE.md`。

本文只整理 `example/` 目录中的官方示例文件。它的主要职责是帮助理解官方训练模板本身，不系统整理平台 GUI 流程，也不修改或替代项目技术报告。

当前示例目录包含：

| 文件 | 主要作用 |
|---|---|
| `run.sh` | 平台训练入口脚本，负责设置脚本目录和启动 `train.py` |
| `train.py` | 训练主入口，读取环境变量和命令行参数，构建数据、模型和训练器 |
| `dataset.py` | Parquet 数据读取和 batch 张量化 |
| `trainer.py` | 训练循环、验证、指标记录和 checkpoint 保存 |
| `model.py` | PCVRHyFormer 模型、NS tokenizer、序列模块和预测接口 |
| `utils.py` | 日志、随机种子、EarlyStopping、Focal Loss 等工具 |
| `ns_groups.json` | NS 分组 JSON 的参考格式示例 |

## `run.sh`

`run.sh` 是官方示例的训练启动脚本。脚本首先确定自身所在目录：

```bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"
```

这意味着示例代码默认把上传脚本所在目录加入 `PYTHONPATH`，从而让 `train.py` 能直接导入同目录下的 `dataset.py`、`model.py`、`trainer.py` 和 `utils.py`。

默认激活的训练命令是：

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

关键含义：

- `python3 -u` 使用非缓冲输出，便于在平台日志中实时看到训练日志。
- `--ns_tokenizer_type rankmixer` 启用 RankMixer 风格的 NS tokenizer。
- `--user_ns_tokens 5` 和 `--item_ns_tokens 2` 指定用户侧、物品侧非序列 token 数。
- `--num_queries 2` 指定每个序列 domain 生成 2 个 query token。
- `--ns_groups_json ""` 表示默认不使用 `ns_groups.json` 的分组配置。
- `--emb_skip_threshold 1000000` 表示 vocab size 超过该阈值的 embedding 可被跳过，以节省显存。
- `--num_workers 8` 覆盖 `train.py` 默认的 DataLoader worker 数。
- `"$@"` 会把平台或用户额外传入的参数继续转发给 `train.py`。

`run.sh` 还保留了一个注释掉的替代配置：使用 `GroupNSTokenizer` 并读取 `ns_groups.json`。该替代配置说明，在 `d_model=64`、`num_sequences=4`、`num_ns=12` 的情况下，只有 `num_queries=1` 能让 `T = num_queries * 4 + num_ns` 整除 `d_model`。

## `train.py`

`train.py` 是训练主入口。它通过 `argparse` 定义路径、训练、数据、模型、损失函数、优化器和 tokenizer 相关参数。

### 路径与环境变量

示例代码中，环境变量优先于命令行参数：

```python
args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
args.ckpt_dir = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_dir)
args.log_dir = os.environ.get('TRAIN_LOG_PATH', args.log_dir)
args.tf_events_dir = os.environ.get('TRAIN_TF_EVENTS_PATH')
```

示例体现出的路径约定：

- `TRAIN_DATA_PATH` 对应训练数据目录。
- `TRAIN_CKPT_PATH` 对应 checkpoint 输出目录。
- `TRAIN_TF_EVENTS_PATH` 对应 TensorBoard event 输出目录。
- `TRAIN_LOG_PATH` 被示例代码用于普通日志目录。

注意：`TRAIN_LOG_PATH` 是示例代码使用的变量；平台截图中明确列出的训练环境变量包括 `TRAIN_TF_EVENTS_PATH`。后续适配平台脚本时，需要确认平台是否实际注入 `TRAIN_LOG_PATH`，或由脚本自行处理日志路径。

如果没有显式传入 `--schema_path`，示例会默认使用：

```python
schema_path = os.path.join(args.data_dir, 'schema.json')
```

这说明官方示例训练代码预期训练数据目录中同时存在 `*.parquet` 和 `schema.json`。这是示例代码体现出的数据布局，不应扩展成对所有平台目录结构的额外假设。

### 数据加载

`train.py` 调用 `get_pcvr_data(...)` 创建训练和验证 DataLoader：

```python
train_loader, valid_loader, pcvr_dataset = get_pcvr_data(
    data_dir=args.data_dir,
    schema_path=schema_path,
    batch_size=args.batch_size,
    valid_ratio=args.valid_ratio,
    train_ratio=args.train_ratio,
    num_workers=args.num_workers,
    buffer_batches=args.buffer_batches,
    seed=args.seed,
    seq_max_lens=seq_max_lens,
)
```

默认重要参数包括：

- `batch_size=256`
- `valid_ratio=0.1`
- `train_ratio=1.0`
- `num_workers=16`，但 `run.sh` 默认覆盖为 `8`
- `seq_max_lens='seq_a:256,seq_b:256,seq_c:512,seq_d:512'`
- `eval_every_n_steps=0`，即默认每个 epoch 结束后验证

### NS groups

如果 `--ns_groups_json` 指向的文件存在，`train.py` 会读取该 JSON，将其中的 feature id 转成 schema 中的 feature 位置索引。

如果 `--ns_groups_json` 为空或文件不存在，则退回到默认策略：

- 每个 user int feature 独立成一个 group。
- 每个 item int feature 独立成一个 group。

当前 `run.sh` 默认传入 `--ns_groups_json ""`，因此实际默认路径是“不读取 `ns_groups.json`，使用 singleton groups，再由 RankMixer tokenizer 将 embedding 拼接后切分成固定数量 token”。

### 模型构建

`train.py` 从 `pcvr_dataset` 读取以下 schema 信息来构建模型：

- `user_int_feature_specs`
- `item_int_feature_specs`
- `user_dense_dim`
- `item_dense_dim`
- `seq_vocab_sizes`
- `user_ns_groups`
- `item_ns_groups`

然后构建 `PCVRHyFormer`：

```python
model = PCVRHyFormer(**model_args).to(args.device)
```

模型默认配置包括：

- `d_model=64`
- `emb_dim=64`
- `num_hyformer_blocks=2`
- `num_heads=4`
- `seq_encoder_type='transformer'`
- `dropout_rate=0.01`
- `rank_mixer_mode='full'`
- `use_time_buckets=True`
- `ns_tokenizer_type='rankmixer'`

示例会记录 token 数约束：

```python
T = args.num_queries * num_sequences + num_ns
```

当 `rank_mixer_mode='full'` 时，`model.py` 要求 `d_model % T == 0`。

### 训练器启动

`train.py` 初始化 `EarlyStopping`，并把训练相关参数交给 `PCVRHyFormerRankingTrainer`：

```python
trainer = PCVRHyFormerRankingTrainer(
    model=model,
    train_loader=train_loader,
    valid_loader=valid_loader,
    lr=args.lr,
    num_epochs=args.num_epochs,
    device=args.device,
    save_dir=args.ckpt_dir,
    early_stopping=early_stopping,
    ...
)
trainer.train()
```

同时会把 `schema_path`、可选 `ns_groups_path` 和 `train_config=vars(args)` 传给训练器，以便 checkpoint 目录保存 sidecar 文件。

## `dataset.py`

`dataset.py` 负责从原始多列 Parquet 中构造模型需要的 batch。核心类是 `PCVRParquetDataset`，继承自 `IterableDataset`。

### 数据输入

`PCVRParquetDataset` 接收：

- `parquet_path`：可以是包含 `*.parquet` 的目录，也可以是单个 parquet 文件。
- `schema_path`：描述特征布局的 `schema.json`。
- `batch_size`
- `seq_max_lens`
- `shuffle`
- `buffer_batches`
- `row_group_range`
- `clip_vocab`
- `is_training`

如果 `parquet_path` 是目录，示例代码会读取：

```python
glob.glob(os.path.join(parquet_path, '*.parquet'))
```

并用 `pyarrow.parquet.ParquetFile` 逐 Row Group 迭代。

### `schema.json` 结构

示例代码预期 `schema.json` 至少包含：

```json
{
  "user_int": [[fid, vocab_size, dim]],
  "item_int": [[fid, vocab_size, dim]],
  "user_dense": [[fid, dim]],
  "seq": {
    "seq_a": {
      "prefix": "domain_a_seq",
      "ts_fid": 39,
      "features": [[fid, vocab_size]]
    }
  }
}
```

具体字段含义由示例代码体现：

- `user_int` 和 `item_int` 每项为 `[feature_id, vocab_size, dim]`。
- `user_dense` 每项为 `[feature_id, dim]`。
- `item_dense` 在示例中为空 schema。
- `seq` 按 domain 组织，每个 domain 有列名前缀、时间戳 fid 和特征 fid 列表。

### 标签映射

训练模式下，标签由 `label_type` 映射而来：

```python
labels = (label_type == 2).astype(np.int64)
```

也就是说，官方示例把 `label_type == 2` 作为正类，其余作为负类。推理或非训练模式下，示例将 label 填为全 0 占位。

### batch 输出字段

`_convert_batch` 会返回一个 dict，主要包含：

- `user_int_feats`：用户离散特征张量。
- `user_dense_feats`：用户稠密特征张量。
- `item_int_feats`：物品离散特征张量。
- `item_dense_feats`：示例中是形状为 `[B, 0]` 的空 float 张量。
- `label`：二分类标签。
- `timestamp`：样本时间戳。
- `user_id`：原始 user id 列表。
- `_seq_domains`：序列 domain 名称列表。
- 每个 domain 的序列张量，例如 `seq_a`、`seq_b`、`seq_c`、`seq_d`。
- 每个 domain 的长度张量，例如 `seq_a_len`。
- 每个 domain 的时间桶张量，例如 `seq_a_time_bucket`。

序列张量形状为：

```text
[batch_size, num_side_features, max_len]
```

模型侧会把它转换成每个 domain 的序列 token。

### 时间桶

`dataset.py` 定义了 `BUCKET_BOUNDARIES`，并设置：

```python
NUM_TIME_BUCKETS = len(BUCKET_BOUNDARIES) + 1
```

时间桶由样本 `timestamp` 和序列中的时间戳列计算：

```python
time_diff = np.maximum(timestamp - seq_timestamp, 0)
```

再通过 `np.searchsorted` 映射到离散 bucket。padding 位置的 time bucket 为 0。

### Row Group 切分

`get_pcvr_data` 会扫描所有 parquet 文件的 Row Group：

- 验证集取文件顺序中最后 `valid_ratio` 比例的 Row Group。
- 训练集取剩余前部 Row Group。
- 如果 `train_ratio < 1.0`，只使用训练 Row Group 的前一部分。

这是示例代码中的验证切分方式，主要服务于训练模板。

## `trainer.py`

`trainer.py` 中的核心类是 `PCVRHyFormerRankingTrainer`。虽然类名带有 `Ranking`，但注释和实现都说明它实际是 pointwise 二分类训练。

### 训练目标

训练支持两种 loss：

- `bce`：`binary_cross_entropy_with_logits`
- `focal`：`sigmoid_focal_loss`

训练时会将 batch 转成 `ModelInput`，然后调用：

```python
logits = self.model(model_input)
```

logits squeeze 后与二分类 label 计算 loss。

### 优化器

如果模型实现了 `get_sparse_params`，训练器会使用双优化器：

- sparse embedding 参数：`torch.optim.Adagrad`
- dense 参数：`torch.optim.AdamW`

这与推荐系统中高基数离散 embedding 和稠密网络参数分开优化的常见做法一致。

### 验证指标

验证阶段调用：

```python
logits, _ = self.model.predict(model_input)
```

然后计算：

- AUC：`sklearn.metrics.roc_auc_score`
- LogLoss：`binary_cross_entropy_with_logits`

如果预测中出现 NaN，示例会过滤 NaN 后再计算指标。

### TensorBoard scalar

训练器会写入 scalar：

- `Loss/train`
- `AUC/valid`
- `LogLoss/valid`

这些与平台只支持 TensorBoard scalar metrics 的规则兼容。

### checkpoint 保存

示例 checkpoint 目录名由 `_build_step_dir_name` 构造：

```text
global_step{global_step}.layer={...}.head={...}.hidden={...}
```

如果是最佳模型，会追加：

```text
.best_model
```

每个 checkpoint 目录中保存：

- `model.pt`
- `schema.json`
- 可选 `ns_groups.json`
- `train_config.json`

示例中最佳模型会保存为类似：

```text
global_step2500.layer=2.head=4.hidden=64.best_model/model.pt
```

这个目录名前缀与平台要求的 `global_step` 规则一致。

## `model.py`

`model.py` 定义 PCVRHyFormer 及其组件。

### `ModelInput`

模型输入是一个 `NamedTuple`：

```python
class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    item_dense_feats: torch.Tensor
    seq_data: dict
    seq_lens: dict
    seq_time_buckets: dict
```

它对应 `dataset.py` 和 `trainer.py` 组装出的 batch 结构。

### PCVRHyFormer 主体

`PCVRHyFormer` 面向 post-click conversion rate prediction。整体思路是：

- 非序列特征先转成 NS tokens。
- 每个序列 domain 独立做序列 embedding。
- 通过 `MultiSeqQueryGenerator` 为每个序列生成 query tokens。
- 多层 `MultiSeqHyFormerBlock` 进行序列演化、cross attention 和 token mixing。
- 最终将所有 query tokens 拼接投影，再经过分类器输出 logit。

### NS tokenizer

示例提供两种 NS tokenizer：

- `GroupNSTokenizer`：按预定义 group 将离散特征聚合成 token。
- `RankMixerNSTokenizer`：将所有 feature embedding 拼接后切分为固定数量 token。

当前 `run.sh` 默认使用 `RankMixerNSTokenizer`。

### RankMixer 约束

当 `rank_mixer_mode='full'` 时，模型会检查：

```text
d_model % T == 0
```

其中：

```text
T = num_queries * num_sequences + num_ns
```

当前默认 `run.sh` 配置下：

- `num_queries=2`
- `num_sequences=4`
- `user_ns_tokens=5`
- `item_ns_tokens=2`
- user dense token 为 1

因此 `T = 2 * 4 + 5 + 1 + 2 = 16`，默认 `d_model=64` 可以整除。

### 序列与时间桶

每个序列 domain 会为 side-info 特征建立 embedding，并投影到 `d_model`。如果开启 time bucket，模型还会加上：

```python
self.time_embedding(time_bucket_ids)
```

padding bucket 为 0，对应 embedding padding。

### 预测接口

`predict` 返回：

```python
logits, output
```

其中 `logits` 用于计算转化概率，`output` 是最终表示向量。

## `utils.py`

`utils.py` 提供训练辅助能力：

- `create_logger`：同时写文件日志和控制台日志。
- `set_seed`：设置 Python、NumPy、PyTorch 和 CUDA 随机种子。
- `EarlyStopping`：用更高更好的验证指标触发保存和早停。
- `sigmoid_focal_loss`：二分类 Focal Loss。

`EarlyStopping` 只保存 `model.state_dict()`，不保存优化器状态。

## `ns_groups.json`

`ns_groups.json` 是 NS 分组格式示例，不是强制方案。文件自身也写明：

- 它是 example/reference only。
- 顶层包含 `user_ns_groups` 和 `item_ns_groups`。
- 每个 group 的值是 feature id 列表。
- 以 `_` 开头的字段是说明性注释，训练代码会忽略。

当前默认 `run.sh` 传入 `--ns_groups_json ""`，因此默认训练不会读取该文件。

## 当前示例目录没有 `infer.py`

`example/` 当前只有训练相关示例文件，没有官方推理入口 `infer.py`。因此，这套示例文件能帮助理解训练模板、数据组织、模型构建和 checkpoint 保存方式，但不能直接回答评估阶段 `infer.py` 的完整实现细节。
