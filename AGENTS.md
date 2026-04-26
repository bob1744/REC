# Agent 指南：TAAC2026 比赛代码库

本文件是给 coding agent 的项目入口说明。先读这里，再根据任务需要阅读 `docs/` 下的详细文档。

## 项目当前目标

当前主线是围绕官方平台完成训练、模型发布和评估提交：

- 训练上传包以 `example/` 为准。
- 评估上传包以 `example_infer/` 为准。
- 旧自研工程已经归档，不再作为默认开发入口。
- 每一版实质改进都要记录到 `docs/progress_log.md`，不要把长篇实验历史继续塞进本文件。

默认用中文与用户沟通。解释代码改动时，重点说明改动目的、影响范围、验证方式和平台提交风险，避免逐行复述代码。

## 目录职责

- `example/`：训练任务上传包来源。平台会自动执行 `run.sh`，训练相关改动优先发生在这里。
- `example_infer/`：评估任务上传包来源。平台要求入口脚本为 `infer.py`，且包含无参数 `main()`。
- `docs/`：平台规则、官方示例说明、参数说明、进展记录和后续报告。
- `archive/legacy_project/`：旧自研方案归档，仅作参考。除非用户明确要求，不要把这里作为比赛主线继续开发。
- `article/`：论文和方法笔记，可用于方案设计参考，不属于平台上传包。
- `data/`、`outputs/`、`.venv/`、checkpoint、cache、parquet/raw data：本地数据或产物，不应进入平台上传包，也不应提交到 Git。

优先参考：

- `docs/platform_rules_report.md`：平台提交规则和环境变量。
- `docs/official_example_files.md`：官方示例文件说明。
- `docs/train_args_reference.md`：训练参数说明。
- `docs/progress_log.md`：每版方案进展。

## 平台提交约束

训练侧：

- 必须上传 `run.sh`，它是训练任务启动入口。
- 训练数据从 `TRAIN_DATA_PATH` 读取，不要假设本地 `data/raw` 结构存在于平台。
- checkpoint 必须写入 `TRAIN_CKPT_PATH` 下以 `global_step` 开头的目录。
- TensorBoard scalar 可写入 `TRAIN_TF_EVENTS_PATH`。
- `USER_CACHE_PATH` 是训练和评估共享的缓存目录，配额约 20GB。
- 上传代码总大小限制为 100MB，不要上传数据、缓存、日志或 checkpoint。

评估侧：

- 必须上传 `infer.py`，且必须包含无参数 `main()`。
- 推理脚本从 `EVAL_DATA_PATH` 读取测试数据。
- 用户上传的推理代码位于 `EVAL_INFER_PATH`。
- 已发布模型输出路径由 `MODEL_OUTPUT_PATH` 提供；其内部结构尚未完全确认，写代码时要做存在性检查和日志输出。
- 必须生成 `EVAL_RESULT_PATH/predictions.json`。
- `predictions.json` 必须包含 `predictions` 字段，格式为 `user_id -> conversion probability`，概率为 0 到 1 的浮点数。
- 可选 `prepare.sh` 用于评估前安装依赖；初期尽量依赖平台已安装包，避免增加不确定性。

未确认事项要显式标注，不要写死假设：

- 官方评分细节。
- 平台测试集目录结构。
- `MODEL_OUTPUT_PATH` 的精确内部结构。
- 官方是否另有推理模板。

## 工作方式

每次改动前先看：

```powershell
git status --short
```

推荐 Git 流程：

- `main` 保持相对稳定，代表可回到的主线。
- 新实验优先从 `main` 开分支，例如 `exp/smoke-params`、`exp/infer-loader`。
- 每完成一个可解释的小阶段就提交一次。
- 平台上传前打 tag，例如 `submit-20260426-official-baseline`。
- 如果只是在整理文档，也要在最终回复里说明是否未提交。

不要随意删除或重置用户已有改动。遇到与当前任务无关的脏文件，只说明并绕开；遇到会影响任务的脏文件，先读清楚再继续。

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

## 进展记录规则

每一版实质改进后更新 `docs/progress_log.md`，记录：

- 日期。
- Git 分支、commit 或 tag。
- 改动目标。
- 修改范围。
- 平台训练任务状态。
- 平台评估分数或状态。
- 当前结论。
- 下一步。

`AGENTS.md` 只维护长期有效的协作规则，不维护实验流水账、长篇技术报告或旧方案历史。

## 平台上传检查清单

训练上传前：

- `example/run.sh` 存在。
- `example/` 中训练依赖文件齐全。
- 上传包不包含 `data/`、`outputs/`、`.venv/`、checkpoint、cache。
- 如修改过 Python 文件，已做语法检查。
- 如本次用于正式提交，已记录到 `docs/progress_log.md` 并建议打 tag。

评估上传前：

- `example_infer/infer.py` 存在。
- `infer.py` 有无参数 `main()`。
- 输出目标为 `EVAL_RESULT_PATH/predictions.json`。
- `predictions.json` 结构为 `{"predictions": {"user_id": probability}}`。
- 推理上传包不包含训练数据、评估数据、缓存或 checkpoint。

