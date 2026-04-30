# help 文档说明

`help/` 存放面向人类理解的长文档、教程、报告和详细分析。

这些文档可以解释背景、还原推导过程或保留完整材料，但不作为 coding agent 每次开工时的默认上下文。agent 默认应先读根目录 `AGENTS.md` 和 `docs/` 下的短上下文文档；只有用户明确要求解释、复盘、学习材料，或短文档信息不足时，才读取这里的长文档。

以后如果用户要求生成“帮助我理解”的文档，也默认放到本目录。

当前归档来源：

- `platform_rules_report.md`：平台规则长版整理。
- `official_example_files.md`：官方示例文件逐项说明。
- `train_args_reference.md`：训练参数长版手册。
- `raw_feature_semantics.md`：原始特征语义统计分析。
- `technical_report.md`：baseline 开发手册和技术报告。
