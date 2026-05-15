# EXPERIMENT_LOG

本文件只记录平台实验进展：上传训练代码、启动平台训练、发布模型、提交平台评估以及得到的结果。普通文档整理、协作规则调整、代码注释清理不在这里记录。

## 记录规则

- 每次平台训练、模型发布或评估提交后新增记录。
- Git 信息优先写 tag；没有 tag 时写分支和 commit；还没关联本地提交时写“平台提交，Git 待补充”。
- 平台任务未提交或结果未返回时，明确写“未提交”“运行中”或“待补充”。
- 结论要短，区分“已验证”和“待确认”。

## 评估结果表

| 日期 | Evaluation ID | Evaluation Name | Git 信息 | 配置/改动目标 | 状态 | Leaderboard AUC | 推理用时 | 结论 |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | --- |
| 2026-04-26 | 29295 | `test_eval_1777191916300` | 平台官方 baseline，未关联本地 commit | 最早 baseline；平台页面官方训练/推理代码 | Success | `0.808054` | `403.65s` | baseline 可形成有效提交，作为后续对照线 |
| 2026-04-28 | 33404 | `bigns_eval_1777341165632` | 平台提交，Git 待补充 | `num_queries=1`，`user_ns_tokens=8`，`item_ns_tokens=3` | Success | `0.805302` | `326.16s` | NS token 增大但 AUC 低于 baseline，暂不作为主线 |
| 2026-04-28 | 33501 | `splr_eval_1777342256447` | 平台提交，Git 待补充 | 稀疏优化器学习率 `sparse_lr=0.1` | Success | `0.809327` | `407.1s` | 小幅优于 baseline，可作为后续组合实验候选 |
| 2026-04-28 | 35172 | `big_dmodle_eval_1777377952678` | 平台提交，Git 待补充 | `d_model=72`，`user_ns_tokens=6`，`item_ns_tokens=3` | Success | `0.812014` | `391.33s` | 当前最佳 AUC；优先围绕该配置继续实验 |
| 2026-04-29 | 36696 | `big_d_eval_1777424956655` | 平台提交，Git 待补充 | `d_model=96`，`num_queries=3`，`user_ns_tokens=8`，`item_ns_tokens=3` | Success | `0.806134` | `285.13s` | 推理更快但 AUC 明显下降，暂不作为得分主线 |
| 2026-04-29 | 38536 | `semantic_token_eval_1777450591498` | Git 分支实现，分支名/commit 待补充；当前 main 不包含该实现 | `d_model=96`，`num_queries=2`；保留 baseline tokens：user RankMixer 5、global user dense 1、item RankMixer 2；利用 `62~66`、`89~91` 额外生成 8 个 semantic tokens，`num_ns=16`，`T=24` | Success | `0.807238` | `304.68s` | 分支变体未超过 baseline，暂不作为主线；不要误认为当前 main 的 `model.py` 已有该实现 |
| 2026-05-11 | 待补充 | 待补充 | `codex/semantic-ns-tokens-v1` commit `39fd8d7` | v7-lite `rankmixer_aligned + mlp`；`d_model=72`，`num_queries=2`，`user_ns_tokens=6`，`item_ns_tokens=3`；将 `user_int/user_dense 62~66` 压成 1 个 aligned token | Success | `0.803` | 待补充 | 明显低于 baseline 和当前最佳，暂不继续扩大到 `crossnet` |

## 当前结论

- 当前最高 AUC：`big_dmodle_eval_1777377952678`，AUC `0.812014`，推理 `391.33s`。
- `sparse_lr=0.1` 有小幅正收益，但尚未验证与 `d_model=72` 配置叠加后的效果。
- `d_model=96` 和 semantic token 分支方案推理更快，但目前 AUC 低于 baseline 或低于当前最佳。
- v7-lite `rankmixer_aligned + mlp` AUC `0.803`，低于 baseline `0.808054`，说明单独把 `62~66` 压成 aligned token 没有带来收益，暂不提交 `crossnet` 组合。
- semantic token 的 `UserAlignedFeatureTokenizer` 位于 Git 上的另一个分支，不在当前 main 工作区；复现时必须先确认分支名和 commit。
- 后续需要补齐每次平台训练任务的 Job Name、资源数、关键日志、发布模型名称和对应 Git commit/tag。
