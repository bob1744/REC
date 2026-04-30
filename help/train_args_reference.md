# PCVRHyFormer 训练脚本参数手册（example/train.py）

> 本文件是面向人类理解的长版资料。agent 默认先读 `docs/CODE_STRUCTURE.md`，需要完整参数说明时再读本文。

本文整理自 [example/train.py](../example/train.py) 的 `parse_args()`，覆盖全部可配置参数，并补充面向学习阶段的简要技术说明。

## 1. 使用方式

基础命令：

```bash
python example/train.py
```

带参数示例：

```bash
python example/train.py \
  --data_dir data/raw \
  --schema_path data/raw/schema.json \
  --ckpt_dir outputs/checkpoints \
  --log_dir outputs/logs \
  --batch_size 256 \
  --num_epochs 20
```

## 2. 环境变量优先级说明

脚本里这几个环境变量会覆盖同名 CLI 参数：

- `TRAIN_DATA_PATH` 覆盖 `--data_dir`
- `TRAIN_CKPT_PATH` 覆盖 `--ckpt_dir`
- `TRAIN_LOG_PATH` 覆盖 `--log_dir`

另外：

- `TRAIN_TF_EVENTS_PATH` 用于 TensorBoard 日志目录（`args.tf_events_dir`）
- 该字段在代码中没有对应 CLI 参数，只能通过环境变量提供

技术说明：

- 在 `main()` 里会执行 `Path(args.tf_events_dir).mkdir(...)`。
- 因此训练前建议确认 `TRAIN_TF_EVENTS_PATH` 已设置，否则可能在目录创建时报错。

## 3. 参数总览（按功能分组）

## 3.1 路径与输出

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--data_dir` | str | `None` | 训练数据目录（Parquet 文件目录） |
| `--schema_path` | str | `None` | schema JSON 路径；若不传则用 `<data_dir>/schema.json` |
| `--ckpt_dir` | str | `None` | checkpoint 输出目录 |
| `--log_dir` | str | `None` | 日志目录 |

学习建议：

- 新手建议先显式传这四个路径，便于排查文件不存在问题。

## 3.2 训练超参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--batch_size` | int | `256` | 训练和验证共用 batch size |
| `--lr` | float | `1e-4` | 稠密参数学习率（AdamW） |
| `--num_epochs` | int | `999` | 最大训练轮数（通常会被早停提前终止） |
| `--patience` | int | `5` | 早停耐心值（连续多少次验证无提升后停止） |
| `--seed` | int | `42` | 随机种子 |
| `--device` | str | 自动（有 CUDA 则 `cuda`，否则 `cpu`） | 训练设备 |

学习建议：

- 如果显存紧张，优先先降 `batch_size`，再考虑简化模型。
- 小数据集上 `num_epochs` 可设大一些，依靠 `patience` 自动停。

## 3.3 数据管道与切分

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--num_workers` | int | `16` | DataLoader worker 数量 |
| `--buffer_batches` | int | `20` | 训练时局部打乱窗口大小（单位是 batch） |
| `--train_ratio` | float | `1.0` | 使用训练 Row Groups 的前 N% |
| `--valid_ratio` | float | `0.1` | 用于验证的 Row Groups 比例（取尾部） |
| `--eval_every_n_steps` | int | `0` | 每 N step 做一次验证；0 表示只在每个 epoch 末验证 |
| `--seq_max_lens` | str | `seq_a:256,seq_b:256,seq_c:512,seq_d:512` | 每个序列域的截断长度配置 |

技术说明：

- `buffer_batches` 越大，随机性通常更强，但内存占用也更高。
- `seq_max_lens` 字符串格式固定为 `域名:长度,域名:长度`。
- 例如：`--seq_max_lens seq_a:128,seq_b:128,seq_c:256,seq_d:256`。

## 3.4 模型结构参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--d_model` | int | `64` | 主干隐藏维度 |
| `--emb_dim` | int | `64` | 各 Embedding 表维度（投影前） |
| `--num_queries` | int | `1` | 每个序列域独立生成的 Query token 数 |
| `--num_hyformer_blocks` | int | `2` | MultiSeqHyFormerBlock 堆叠层数 |
| `--num_heads` | int | `4` | 注意力头数，需满足 `d_model % num_heads == 0` |
| `--seq_encoder_type` | str | `transformer` | 序列编码器类型：`swiglu`/`transformer`/`longer` |
| `--hidden_mult` | int | `4` | FFN 内层维度倍率 |
| `--dropout_rate` | float | `0.01` | 主干 dropout 率 |
| `--seq_top_k` | int | `50` | LongerEncoder 保留的最近 token 数（仅 `longer` 生效） |
| `--seq_causal` | flag | `False` | LongerEncoder 是否使用因果 mask（仅 `longer` 生效） |
| `--action_num` | int | `1` | 分类输出维度；1 表示单 logit 二分类 |
| `--use_time_buckets` | flag | `True` | 启用时间分桶 embedding |
| `--no_time_buckets` | flag | 关闭开关 | 显式禁用时间分桶 embedding |
| `--rank_mixer_mode` | str | `full` | RankMixer 模式：`full`/`ffn_only`/`none` |
| `--use_rope` | flag | `False` | 启用 RoPE 位置编码 |
| `--rope_base` | float | `10000.0` | RoPE base 频率 |

技术说明：

- `--use_time_buckets` 与 `--no_time_buckets` 是同一开关的正反两面。
- 当启用时间分桶时，桶数量由数据侧常量决定，而不是命令行输入整数。

## 3.5 损失函数参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--loss_type` | str | `bce` | 损失类型：`bce` 或 `focal` |
| `--focal_alpha` | float | `0.1` | Focal Loss 的正类权重（仅 `focal` 生效） |
| `--focal_gamma` | float | `2.0` | Focal Loss 的聚焦参数（仅 `focal` 生效） |

学习建议：

- 初学阶段先用 `bce` 建立稳定 baseline。
- 关注正负样本极不均衡时再尝试 `focal`。

## 3.6 稀疏优化器与重置策略

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--sparse_lr` | float | `0.05` | 稀疏参数学习率（Adagrad） |
| `--sparse_weight_decay` | float | `0.0` | 稀疏参数权重衰减 |
| `--reinit_sparse_after_epoch` | int | `1` | 从第 N 个 epoch 起，每轮结束后执行高基数 embedding 重置 |
| `--reinit_cardinality_threshold` | int | `0` | 基数阈值；超过阈值的 embedding 会被重置（0 表示不重置） |

技术说明：

- 这是“高基数特征冷重启”思路，用于降低过拟合风险。
- 学习阶段可先保持默认，等 baseline 稳定后再微调。

## 3.7 Embedding 构造控制

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--emb_skip_threshold` | int | `0` | 构模时跳过超高基数特征的 embedding（0 表示不跳过） |
| `--seq_id_threshold` | int | `10000` | 序列 tokenizer 中区分 id 特征与 side-info 的阈值 |

技术说明：

- `emb_skip_threshold` 可显著省显存，但可能损失这部分特征信息。
- `seq_id_threshold` 影响序列特征的正则化策略（高基数 id 特征会有额外 dropout）。

## 3.8 NS 分组与 tokenizer 参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--ns_groups_json` | str | `example/ns_groups.json` | NS 分组配置文件路径；不存在时回退为“每特征单独一组” |
| `--ns_tokenizer_type` | str | `rankmixer` | NS tokenizer 类型：`group` 或 `rankmixer` |
| `--user_ns_tokens` | int | `0` | `rankmixer` 模式下 user NS token 数，0 表示自动 |
| `--item_ns_tokens` | int | `0` | `rankmixer` 模式下 item NS token 数，0 表示自动 |

学习建议：

- 想先跑通流程时，保持默认即可。
- 对 token 预算敏感时再调 `user_ns_tokens` / `item_ns_tokens`。

## 4. 参数之间的关键联动

1. 数据切分联动：

- `valid_ratio` 先确定验证尾部分割。
- `train_ratio` 再对训练前段做比例裁剪。

2. 验证频率联动：

- `eval_every_n_steps > 0` 时会增加 step 级验证。
- 即使设为 0，epoch 末验证仍会执行。

3. 序列编码联动：

- `seq_top_k` 和 `seq_causal` 仅在 `seq_encoder_type=longer` 有效。

4. 损失函数联动：

- `focal_alpha` 与 `focal_gamma` 仅在 `loss_type=focal` 生效。

## 5. 新手起步配置建议

## 5.1 最稳妥起步（先跑通）

```bash
python example/train.py \
  --data_dir data/raw \
  --schema_path data/raw/schema.json \
  --ckpt_dir outputs/checkpoints \
  --log_dir outputs/logs \
  --batch_size 128 \
  --num_workers 4 \
  --num_epochs 20 \
  --patience 3 \
  --loss_type bce \
  --eval_every_n_steps 0
```

## 5.2 显存/内存紧张时

```bash
python example/train.py \
  --batch_size 64 \
  --num_workers 2 \
  --buffer_batches 4 \
  --seq_max_lens seq_a:128,seq_b:128,seq_c:256,seq_d:256
```

## 5.3 希望更密集监控验证集时

```bash
python example/train.py --eval_every_n_steps 200
```

## 6. 常见报错排查清单

1. 路径相关：

- 检查 `--data_dir` 是否包含 Parquet。
- 检查 `--schema_path` 是否存在。

2. 环境变量相关：

- 检查是否设置了 `TRAIN_TF_EVENTS_PATH`。

3. 维度相关：

- 检查 `d_model % num_heads == 0`。

4. longer 参数无效疑问：

- 只有 `--seq_encoder_type longer` 时，`--seq_top_k` 与 `--seq_causal` 才生效。

---

如需，我可以在下一步再给你补一版“按实验目的选参数”的速查表（例如：控过拟合、降显存、提吞吐、提验证频率四类）。
