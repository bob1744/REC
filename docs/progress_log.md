# 比赛进展记录

本文件只记录平台实验进展：也就是每一次上传训练代码、启动平台训练、发布模型或提交平台评估后得到的结果。普通文档整理、协作规则调整、代码注释清理不在这里记录。

## 记录规则

- 每次上传训练代码、提交训练任务、发布模型或提交评估任务后，新增一行。
- 只做文档整理、注释清理、目录说明或本地协作规则调整时，不新增实验记录。
- 平台任务未提交或结果未返回时，明确写“未提交”“运行中”或“待补充”。
- Git 信息优先写 tag；没有 tag 时写分支和 commit；还没提交时写“未提交”。
- 结论要简短，区分“已验证”和“待确认”。

## 进展表

| 日期 | Git 分支/tag/commit | 改动目标 | 修改范围 | 平台训练任务状态 | 平台评估分数/状态 | 结论 | 下一步 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-04-26 | 平台官方 baseline，未关联本地 commit | 直接运行官方 baseline | 平台页面官方训练/推理代码；本地代码不作为本次提交来源 | 已完成训练；资源监控约 2026-04-26 01:52 到 10:13，GPU 利用率多数在约 100% 到 300%，末段峰值接近 390%；GPU 显存主要约 14.6GB 到 15.7GB；CPU 多数约 14% 到 20%；内存约 29GB 到 30GB 稳定 | 官方评估 Score `0.80805`；推理用时约 `400s` | 已验证官方 baseline 能形成有效提交；内部 valid AUC 约 0.85 到 0.86 且较平稳，但与官方测试分数不可直接等同 | 以 `0.80805 / 400s` 作为后续实验对照；下一次记录从本地训练包上传实验开始 |
| 2026-04-26 | 平台在线改 `run.sh`，未关联本地 commit | 一轮训练下调 dense lr | `run.sh` 增加/使用 `--num_epochs 1 --lr 5e-5`，其余参数保持 baseline | 已完成训练；训练 `3624` step；valid AUC `0.856594`，valid LogLoss `0.2290878` | 未提交官方评估 | 与 baseline valid AUC `0.862145`、LogLoss `0.2239896` 相比明显变差；一轮训练下 dense lr 减半收敛不足，不作为优先方向 | 保持 baseline `lr=1e-4`；下一步优先试 `sparse_lr`、dropout 或序列长度方向 |
| 2026-04-27 | 平台在线改 `run.sh`，未关联本地 commit | 一轮训练增大 dropout | `run.sh` 增加/使用 `--num_epochs 1 --dropout_rate 0.05`，其余参数保持 baseline | 已完成训练；训练 `3624` step；valid AUC `0.856394`，valid LogLoss `0.2282095`；train loss 主体约 `0.18` 到 `0.30`，存在少量尖峰 | 未提交官方评估 | 与 baseline valid AUC `0.862145`、LogLoss `0.2239896` 相比仍明显变差；一轮训练下 `dropout_rate=0.05` 偏强，可能带来欠拟合或收敛变慢 | 暂不优先增大 dropout；下一步优先试 `sparse_lr` 或序列长度方向 |
| 2026-04-27 | 平台在线改 `run.sh`，未关联本地 commit | 一轮训练下调 sparse lr | `run.sh` 增加/使用 `--num_epochs 1 --sparse_lr 0.03`，其余参数保持 baseline | 已完成训练；训练 `3624` step；valid AUC `0.856651`，valid LogLoss `0.2282475` | 未提交官方评估 | 与 baseline valid AUC `0.862145`、LogLoss `0.2239896` 相比仍明显变差；一轮训练下 sparse lr 从 `0.05` 降到 `0.03` 收敛不足或收益不明显 | 暂保留 baseline `sparse_lr=0.05`；下一步优先试序列长度缩短或其他低风险参数 |
| 2026-04-27 | 平台在线改 `run.sh`，未关联本地 commit | 调大学习率到 `0.1` | 疑似 `run.sh` 使用 `--sparse_lr 0.1`，其余参数待确认 | 训练曲线显示至少跑到 `21744` step；第 `3624` step valid AUC 约 `0.857`；最终点精确 AUC/LogLoss 待补充 | 未提交官方评估 | 从截图看前期仍低于 baseline valid AUC `0.862145`；需要最终 tooltip 精确值后判断是否值得继续 | 补充最终 AUC/LogLoss 和确认改的是 `sparse_lr` 还是 dense `lr` |

| 2026-04-28 | 本地未提交 | `d_model=96,T=24` 对齐语义 token 小改 | `example/` 与 `example_infer/` 增加 `62~66` ID/value 对齐 token、`89~91` fixed-slot profile token；`run.sh` 启用 `--d_model 96 --use_user_semantic_tokens` | 未提交平台训练 | 未提交官方评估 | 已完成本地代码改动并通过 Python 语法检查；本地环境缺少 `torch`，前向 smoke 待在训练环境确认 | 在有 `torch` 的环境短训，确认日志 `num_ns=16,T=24,d_model=96` 后再平台提交 |

## 待补充信息

- 每次平台训练任务的 Job Name、资源数、运行状态、关键日志和是否成功发布模型。
- 每次平台评估任务的 Evaluation Name、提交时间、状态、分数和失败原因。
- 与官方规则相关的新确认信息，例如测试集结构、`MODEL_OUTPUT_PATH` 内部结构、推理模板要求。
