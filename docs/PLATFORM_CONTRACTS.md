# PLATFORM_CONTRACTS

本文件只记录平台上传和运行合约。更长的平台说明见 `help/platform_rules_report.md`。

## 训练侧

- 上传包必须包含根入口 `run.sh`。
- 平台启动训练时自动执行 `run.sh`。
- 训练数据从 `TRAIN_DATA_PATH` 读取，不要假设本地 `data/raw/` 结构存在于平台。
- checkpoint 必须写入 `TRAIN_CKPT_PATH` 下以 `global_step` 开头的目录。
- TensorBoard scalar 可写入 `TRAIN_TF_EVENTS_PATH`。
- `USER_CACHE_PATH` 是训练和评估共享缓存目录，配额约 `20GB`。
- 训练代码上传总大小限制为 `100MB`。

训练关键环境变量：

| 变量 | 用途 |
| --- | --- |
| `TRAIN_DATA_PATH` | 训练数据目录 |
| `TRAIN_CKPT_PATH` | checkpoint 输出目录 |
| `TRAIN_TF_EVENTS_PATH` | TensorBoard scalar 输出目录 |
| `USER_CACHE_PATH` | 训练/评估共享缓存目录 |

## 评估侧

- 上传包必须包含 `infer.py`。
- `infer.py` 必须包含无参数 `main()`。
- 推理数据从 `EVAL_DATA_PATH` 读取。
- 用户上传的推理代码位于 `EVAL_INFER_PATH`。
- 已发布模型输出路径由 `MODEL_OUTPUT_PATH` 提供，内部结构仍需防御式处理。
- 必须生成 `EVAL_RESULT_PATH/predictions.json`。
- 评估代码上传总大小限制为 `100MB`。
- 可选 `prepare.sh` 会在推理前执行；初期尽量依赖平台已安装包，避免网络和版本风险。

评估关键环境变量：

| 变量 | 用途 |
| --- | --- |
| `MODEL_OUTPUT_PATH` | 已发布模型输出目录 |
| `EVAL_DATA_PATH` | 测试集目录 |
| `EVAL_RESULT_PATH` | `predictions.json` 输出目录 |
| `EVAL_INFER_PATH` | 上传推理脚本所在目录 |
| `USER_CACHE_PATH` | 训练/评估共享缓存目录 |

## 输出格式

`predictions.json` 顶层必须包含 `predictions` 字段：

```json
{
  "predictions": {
    "user_001": 0.8732,
    "user_002": 0.1245
  }
}
```

要求：

- key 是测试集中的合法 `user_id`。
- value 是 `0` 到 `1` 的转化概率浮点数。
- 缺失或额外的 `user_id` 都可能影响最终分数。

## 上传前检查

训练上传前：

- `example/run.sh` 存在。
- `example/` 中训练依赖文件齐全。
- 上传包不包含 `data/`、`outputs/`、`.venv/`、checkpoint、cache。
- 如修改过 Python 文件，已做语法检查。
- 如用于正式提交，已记录 `docs/EXPERIMENT_LOG.md` 并建议打 tag。

评估上传前：

- `example_infer/infer.py` 存在。
- `infer.py` 有无参数 `main()`。
- 输出目标为 `EVAL_RESULT_PATH/predictions.json`。
- `predictions.json` 结构为 `{"predictions": {"user_id": probability}}`。
- 推理上传包不包含训练数据、评估数据、缓存或 checkpoint。
