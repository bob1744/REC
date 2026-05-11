# CURRENT_PLAN

## 当前状态

- baseline：`test_eval_1777191916300`，AUC `0.808054`，推理 `403.65s`。
- 当前最佳：`big_dmodle_eval_1777377952678`，AUC `0.812014`，推理 `391.33s`；配置为 `d_model=72`、`user_ns_tokens=6`、`item_ns_tokens=3`。
- 已验证但暂不作为主线：`bigns`、`big_d`、历史 `semantic_token` 的 AUC 均低于 baseline 或当前最佳。
- 当前本地候选：v7-lite `rankmixer_aligned`，显式把 `user_int_feats_62~66` 与 `user_dense_feats_62~66` 压成 1 个 aligned token，同时保持 `user_ns_tokens=6`；尚未提交平台验证。
- 可开关候选：`prediction_head=crossnet`，在当前 MLP head 前加入 2 层低秩 CrossNet，默认暂不启用以便先做单点归因。
- 候选可组合方向：`sparse_lr=0.1` 单独实验 AUC `0.809327`，可能与当前最佳结构叠加验证。
- 当前代码入口：训练 `example/run.sh`，评估 `example_infer/infer.py`。
- 当前文档结构：`AGENTS.md` 负责规则和路由，`docs/` 负责短上下文，`help/` 负责长文档。

## 下一步优先级

1. 提交 v7-lite `rankmixer_aligned + mlp` 平台训练/评估，并与 AUC `0.812014` / `391.33s` 对照。
2. 如果 aligned token 有正收益，再提交 `rankmixer_aligned + crossnet`；如果无收益，优先回退当前最佳配置或验证 `sparse_lr=0.1`。
3. 固化当前最佳配置：确认 `d_model=72`、`user_ns_tokens=6`、`item_ns_tokens=3` 对应的训练代码、推理代码、发布模型和 Git commit/tag。
4. 补齐实验元数据：每条平台评估对应的训练 Job、模型发布名称、关键日志和代码版本。

## 当前阻塞/风险

- 官方 Score 细节未确认。
- 平台测试集目录结构未确认。
- `MODEL_OUTPUT_PATH` 内部结构未完全确认。
- 重复 `user_id` 的评估聚合要求未确认。
- 多个已提交平台实验尚未绑定本地 commit/tag，复现实验时存在版本追踪风险。
- 当前 v7-lite 是本地候选代码，尚无平台 AUC；历史 `UserAlignedFeatureTokenizer` 分支结果不代表当前实现。

## 短期验证

- 文档改动：查看 `git diff`，确认实验表、当前结论和决策记录一致。
- Python 改动：如果后续触碰 `example/*.py` 或 `example_infer/*.py`，用 `compile(...)` 做语法检查，避免生成无关缓存。
