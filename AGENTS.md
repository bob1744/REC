# Agent 指南：TAAC2026 比赛代码库

本文件只放 coding agent 的固定工作规则和阅读路由。默认用中文与用户沟通。解释改动时重点说明改动目的、影响范围、验证方式和平台提交风险，避免逐行复述代码。

## 开工规则

每次改动前先看：

```powershell
git status --short
```

不要随意删除、重置或覆盖用户已有改动。遇到与当前任务无关的脏文件，只说明并绕开；遇到会影响任务的脏文件，先读清楚再继续。

默认主线：

- 训练上传包：`example/`，平台入口是 `run.sh`。
- 评估上传包：`example_infer/`，平台入口是 `infer.py`，且必须有无参数 `main()`。
- 旧自研工程：`archive/legacy_project/`，只作参考；除非用户明确要求，不作为默认开发入口。
- 长篇解释文档：`help/`，面向用户理解，不作为每次默认上下文。
- 本地数据和产物：`data/`、`outputs/`、`.venv/`、checkpoint、cache、parquet/raw data 不进入平台上传包，也不提交 Git。

## 必读路由

按任务类型读取最少必要文档：

| 任务 | 必读 |
| --- | --- |
| 了解项目当前状态 | `docs/PROJECT_CONTEXT.md`、`docs/CURRENT_PLAN.md` |
| 平台训练/评估提交 | `docs/PLATFORM_CONTRACTS.md`、`docs/EXPERIMENT_LOG.md` |
| 修改训练逻辑 | `docs/CODE_STRUCTURE.md`、`docs/DATA_SCHEMA.md`、`docs/PLATFORM_CONTRACTS.md` |
| 修改推理逻辑 | `docs/CODE_STRUCTURE.md`、`docs/PLATFORM_CONTRACTS.md` |
| 设计特征或模型方案 | `docs/DATA_SCHEMA.md`、`docs/DECISION_LOG.md` |
| 复盘实验结果 | `docs/EXPERIMENT_LOG.md`、`docs/DECISION_LOG.md` |
| 需要长篇背景/教程 | `help/README.md` 后按需读取 `help/` 下文档 |

如果短文档信息不足，再读取 `help/` 中对应长文档，不要一开始就把长报告全部读入上下文。

## 平台硬约束

训练侧：

- 必须上传 `run.sh`。
- 训练数据从 `TRAIN_DATA_PATH` 读取。
- checkpoint 必须写入 `TRAIN_CKPT_PATH` 下以 `global_step` 开头的目录。
- TensorBoard scalar 可写入 `TRAIN_TF_EVENTS_PATH`。
- `USER_CACHE_PATH` 是训练和评估共享缓存目录，配额约 `20GB`。
- 上传代码总大小限制为 `100MB`。

评估侧：

- 必须上传 `infer.py`，且必须包含无参数 `main()`。
- 推理脚本从 `EVAL_DATA_PATH` 读取测试数据。
- 已发布模型输出路径由 `MODEL_OUTPUT_PATH` 提供；内部结构尚未完全确认，代码要做存在性检查和日志输出。
- 必须生成 `EVAL_RESULT_PATH/predictions.json`。
- `predictions.json` 顶层必须包含 `predictions` 字段，格式为 `user_id -> conversion probability`，概率为 `0` 到 `1` 的浮点数。

未确认事项要显式标注，不要写死假设：官方评分细节、平台测试集目录结构、`MODEL_OUTPUT_PATH` 精确内部结构、重复 `user_id` 聚合规则、官方是否另有推理模板。

## 文档沉淀规则

- `docs/PROJECT_CONTEXT.md`：比赛背景、当前目标、基线结果、主线目录、未确认项。
- `docs/PLATFORM_CONTRACTS.md`：平台入口、环境变量、输出格式、上传限制和检查清单。
- `docs/DATA_SCHEMA.md`：数据列组、label、特征类型和必须保留的语义约束。
- `docs/CODE_STRUCTURE.md`：训练/推理代码结构和维护规则。
- `docs/EXPERIMENT_LOG.md`：只记录平台训练、模型发布、评估提交和结果。
- `docs/DECISION_LOG.md`：记录为什么采用或放弃某方向。
- `docs/CURRENT_PLAN.md`：记录当前正在做什么、下一步优先级和阻塞项。
- `help/`：存放用户要求的帮助理解文档、长篇报告、教程和完整分析。

不要把实验流水账、长篇报告或旧方案历史塞回 `AGENTS.md`。

## 验证要求

文档改动：

- 至少查看 `git diff`，确认没有误删关键上下文。
- 确认 `AGENTS.md` 没有把 `archive/legacy_project/` 写成默认主线。

代码改动：

- 至少做 Python 语法检查。
- 修改训练逻辑时优先检查 `example/*.py`。
- 修改推理逻辑时优先检查 `example_infer/*.py`。
- 不要用会生成无关缓存的检查方式；如需只读语法检查，可用 `compile(...)`。

示例：

```powershell
python -c "from pathlib import Path; [compile(p.read_text(encoding='utf-8'), str(p), 'exec') for p in Path('example').glob('*.py')]; print('example syntax ok')"
python -c "from pathlib import Path; [compile(p.read_text(encoding='utf-8'), str(p), 'exec') for p in Path('example_infer').glob('*.py')]; print('example_infer syntax ok')"
```

不能验证时，要在最终回复里说明原因和剩余风险。
