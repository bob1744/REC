# PROJECT_CONTEXT

本项目是 TAAC2026 比赛代码库，当前目标是围绕官方平台完成训练、模型发布和评估提交。默认主线不再使用旧自研工程。

## 当前主线

- 训练上传包来源：`example/`。平台会自动执行其中的 `run.sh`。
- 评估上传包来源：`example_infer/`。平台要求入口为 `infer.py`，且包含无参数 `main()`。
- 旧自研工程：`archive/legacy_project/`，仅作参考，除非用户明确要求，不作为默认开发入口。
- 人类帮助文档：`help/`，用于长篇解释、报告、教程和背景材料。
- 本地数据与产物：`data/`、`outputs/`、`.venv/`、checkpoint、cache、parquet/raw data 不进入平台上传包，也不提交 Git。

## 已验证评估

- 官方 baseline 已完成一次平台端到端验证：`test_eval_1777191916300`，AUC `0.808054`，推理 `403.65s`。
- 当前最佳平台评估：`big_dmodle_eval_1777377952678`，AUC `0.812014`，推理 `391.33s`。
- 当前最佳配置：`d_model=72`，`user_ns_tokens=6`，`item_ns_tokens=3`。
- 已验证但暂不作为主线：`bigns` AUC `0.805302`，`big_d` AUC `0.806134`，`semantic_token` AUC `0.807238`，v7-lite `rankmixer_aligned + mlp` AUC `0.803`。
- `semantic_token` 是 Git 上另一个分支的实现，当前 main 工作区的 `model.py` 没有 `UserAlignedFeatureTokenizer`。
- `sparse_lr=0.1` 单独实验 AUC `0.809327`，可作为与当前最佳结构组合的候选方向。
- 训练侧内部 valid AUC 与官方 Score 不能直接等同。

## 已知未确认项

实现时不要硬编码以下假设，推理代码需要保留存在性检查和日志输出：

- 官方最终 `Score` 的具体计算逻辑。
- 平台测试集在 `EVAL_DATA_PATH` 下的精确目录结构。
- 训练数据在 `TRAIN_DATA_PATH` 下是否始终包含固定文件名。
- `MODEL_OUTPUT_PATH` 在评估容器中的精确内部结构。
- 官方是否另有推理模板。
- 如果测试集中同一个 `user_id` 出现多行，是否需要聚合以及如何聚合。

## 文档分层

- `AGENTS.md`：固定协作规则和任务阅读路由。
- `docs/`：agent 快速上下文，只放短文档。
- `help/`：面向用户理解的长文档。
- `docs/EXPERIMENT_LOG.md`：只记录平台训练、发布、评估实验。
- `docs/DECISION_LOG.md`：记录长期技术取舍。
- `docs/CURRENT_PLAN.md`：记录当前优先级、阻塞项和下一步。
