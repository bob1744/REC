# CURRENT_PLAN

## 当前状态

- baseline：`test_eval_1777191916300`，AUC `0.808054`，推理 `403.65s`。
- 当前最佳：`big_dmodle_eval_1777377952678`，AUC `0.812014`，推理 `391.33s`；配置为 `d_model=72`、`user_ns_tokens=6`、`item_ns_tokens=3`。
- 已验证但暂不作为主线：`bigns`、`big_d`、`semantic_token`、v7-lite `rankmixer_aligned` 的 AUC 均低于 baseline 或当前最佳；其中 `semantic_token` 是 Git 分支实现，不在当前 main。
- 当前本地候选：`semantic_v2`，保持 `d_model=72`、`num_queries=2`、`num_ns=10`，用 7 个 user semantic tokens 和 3 个 item tokens 处理 `62~66` pair、`89~91` fixed-slot、`61/87` 用户画像和剩余 int 语义组；尚未平台验证。
- 候选可组合方向：`sparse_lr=0.1` 单独实验 AUC `0.809327`，可能与当前最佳结构叠加验证。
- 当前代码入口：训练 `example/run.sh`，评估 `example_infer/infer.py`。
- 当前文档结构：`AGENTS.md` 负责规则和路由，`docs/` 负责短上下文，`help/` 负责长文档。

## 下一步优先级

1. 提交 `semantic_v2` 平台训练/评估，并与当前最佳 AUC `0.812014` / 推理 `391.33s` 对照。
2. 如果 `semantic_v2` 无收益，回退当前最佳配置并优先验证当前最佳结构叠加 `sparse_lr=0.1`。
3. 暂缓扩大到 `d_model=96`、`T=24/num_ns=16`、继续历史 semantic token、或提交 v7-lite `crossnet` 组合；这些方向目前缺少超过 baseline 的平台证据。
4. 补齐实验元数据：每条平台评估对应的训练 Job、模型发布名称、关键日志和代码版本。

## 当前阻塞/风险

- 官方 Score 细节未确认。
- 平台测试集目录结构未确认。
- `MODEL_OUTPUT_PATH` 内部结构未完全确认。
- 重复 `user_id` 的评估聚合要求未确认。
- 多个已提交平台实验尚未绑定本地 commit/tag，复现实验时存在版本追踪风险。
- semantic token 的实现不在当前 main，本地直接搜索当前 `model.py` 找不到 `UserAlignedFeatureTokenizer` 是预期现象。
- v7-lite `rankmixer_aligned + mlp` AUC `0.803`，说明 `62~66` 单 token 对齐压缩目前不是有效主线；若后续重试，需要先做更小 ablation 或保留原 RankMixer 分布。
- `semantic_v2` 仍是未验证候选；平台 AUC 出来前不要写入 `docs/EXPERIMENT_LOG.md` 或替代当前最佳结论。

## 短期验证

- 文档改动：查看 `git diff`，确认实验表、当前结论和决策记录一致。
- Python 改动：如果后续触碰 `example/*.py` 或 `example_infer/*.py`，用 `compile(...)` 做语法检查，避免生成无关缓存。
