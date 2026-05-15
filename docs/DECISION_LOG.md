# DECISION_LOG

本文件记录长期技术取舍和方向选择。平台实验结果写入 `docs/EXPERIMENT_LOG.md`，长篇解释写入 `help/`。

| 日期 | 决策 | 原因 | 影响 | 状态 |
| --- | --- | --- | --- | --- |
| 2026-04-26 | 主线收敛到官方上传结构：训练用 `example/`，评估用 `example_infer/` | 官方 baseline 已跑通训练、发布和评估；旧自研工程不再是最短提交路径 | 默认开发入口转向平台上传包，`archive/legacy_project/` 仅作参考 | 生效 |
| 2026-04-29 | 文档分层为 `AGENTS.md` + 短 `docs/` + 长 `help/` | 降低新窗口读取成本，让 agent 优先读取稳定规则和压缩上下文 | 长报告迁入根目录 `help/`；`docs/` 只保留 agent 快速上下文、实验日志、决策和当前计划 | 生效 |
| 2026-04-29 | 当前得分主线转向 `d_model=72`、`user_ns_tokens=6`、`item_ns_tokens=3` | 平台评估 `big_dmodle_eval_1777377952678` AUC `0.812014`，高于 baseline `0.808054` 和其他已提交变体 | 后续优先围绕该结构固化代码版本，并验证与 `sparse_lr=0.1` 的组合 | 生效 |
| 2026-04-29 | 暂不把 `bigns`、`big_d`、`semantic_token` 作为主线 | 三者 AUC 分别为 `0.805302`、`0.806134`、`0.807238`，均未超过 baseline；其中 `semantic_token` 是 Git 分支实现，当前 main 不含 `UserAlignedFeatureTokenizer` | 这些方向可作为速度或结构参考，但短期不优先继续扩大；复现 semantic token 前先确认分支和 commit | 生效 |
| 2026-05-11 | 暂不继续 v7-lite `rankmixer_aligned` 和 `crossnet` 组合 | `rankmixer_aligned + mlp` 平台 AUC 只有 `0.803`，低于 baseline `0.808054` 和当前最佳 `0.812014`；单独压缩 `62~66` 可能破坏 RankMixer 原有分布，且没有证明值得再叠加更强 head | 短期回到当前最佳结构，优先验证 `d_model=72` 配置与 `sparse_lr=0.1` 的组合；`62~66` 对齐特征仅保留为后续诊断参考 | 生效 |

新增决策时至少写清：

- 为什么选择该方向。
- 放弃或推迟了什么。
- 对训练、推理、平台提交或文档维护的影响。
- 是否已被平台实验验证。
