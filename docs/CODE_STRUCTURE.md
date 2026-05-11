# CODE_STRUCTURE

本文件说明当前主线代码结构。长版示例说明见 `help/official_example_files.md` 和 `help/technical_report.md`。

## 训练上传包：`example/`

- `run.sh`：平台训练入口；当前激活配置为 v7-lite `rankmixer_aligned`（`d_model=72`、`num_queries=2`、`user_ns_tokens=6`、`item_ns_tokens=3`），并把参数转发给 `train.py`。
- `train.py`：解析 CLI 参数和平台环境变量，构建数据、模型、训练器。
- `dataset.py`：读取 Parquet 和 `schema.json`，生成 PyTorch batch；定义 `FeatureSchema` 和时间桶。
- `model.py`：定义 `PCVRHyFormer`、序列编码器、HyFormer block、NS tokenizer 和预测接口。
- `trainer.py`：训练循环、验证、TensorBoard scalar、EarlyStopping、checkpoint 保存。
- `utils.py`：日志、随机种子、EarlyStopping、loss 等工具。
- `ns_groups.json`：GroupNSTokenizer 的可选分组配置；当前 `run.sh` 默认使用 `rankmixer_aligned` 且不依赖该文件。

## 评估上传包：`example_infer/`

- `infer.py`：评估入口，包含无参数 `main()`；从平台环境变量读取模型、测试数据和结果路径。
- `dataset.py`：当前与训练侧数据读取逻辑保持同构。
- `model.py`：当前与训练侧模型定义保持同构。

推理构建模型时优先读取 checkpoint 目录中的 `train_config.json`。只有缺失时才使用 `infer.py` 内的 fallback 配置；fallback 必须与 `example/train.py` 默认值保持一致，否则可能出现 shape mismatch。

## 数据流

训练：

1. `run.sh` 设置 `PYTHONPATH` 并启动 `train.py`。
2. `train.py` 从 `TRAIN_DATA_PATH` 读取数据，从 `TRAIN_CKPT_PATH` 确定 checkpoint 输出。
3. `dataset.py` 读取 Parquet/schema，构造 batch。
4. `model.py` 前向计算 conversion probability。
5. `trainer.py` 训练、验证并保存 `global_step*` checkpoint。

评估：

1. 平台执行 `example_infer/infer.py` 的 `main()`。
2. `infer.py` 从 `MODEL_OUTPUT_PATH` 找 checkpoint、schema、`train_config.json`。
3. `dataset.py` 读取 `EVAL_DATA_PATH` 下测试数据。
4. `model.py` 重建模型并加载权重。
5. `infer.py` 写出 `EVAL_RESULT_PATH/predictions.json`。

## 维护规则

- 修改模型结构时，同步考虑 `example/model.py` 与 `example_infer/model.py`。
- 修改数据 batch 结构时，同步考虑训练和推理两侧的 `_batch_to_model_input`/模型输入。
- 修改训练结构超参时，确认 `trainer.py` 保存的 `train_config.json` 足够让推理重建模型。
- 修改 `NUM_TIME_BUCKETS` 或时间桶边界时，训练和推理必须保持一致。
- 不要让 `archive/legacy_project/` 重新成为默认开发入口。

## 近期平台变体

- 当前最佳得分变体：`d_model=72`，`user_ns_tokens=6`，`item_ns_tokens=3`，平台 AUC `0.812014`。
- 当前本地候选变体：v7-lite `rankmixer_aligned`，把 `user_int_feats_62~66` 与 `user_dense_feats_62~66` 压成 1 个 aligned token，并保持 `user_ns_tokens=6`。
- 可开关候选：`prediction_head=crossnet` 在现有 output projection 后加入 2 层低秩 CrossNet；默认仍为 `mlp`。
- `sparse_lr=0.1` 单独实验 AUC `0.809327`，是后续组合实验候选。
- 历史 `semantic_token` 是 Git 分支变体，使用 `UserAlignedFeatureTokenizer`，平台 AUC `0.807238`；不要把它与当前本地 semantic NS tokenizer 候选混淆。
