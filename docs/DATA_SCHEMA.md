# DATA_SCHEMA

本文件保留建模和推理需要快速知道的数据语义。完整统计报告见 `help/raw_feature_semantics.md`。

## 数据来源

- 平台训练数据从 `TRAIN_DATA_PATH` 读取。
- 平台评估数据从 `EVAL_DATA_PATH` 读取。
- 当前代码只支持 Parquet 数据和 `schema.json`。
- 不要写死平台目录下的具体文件名；必要时枚举、检查并记录日志。

## 标签与预测粒度

- demo 统计中 `label_type` 有 `1` 和 `2` 两类。
- 当前训练映射：`label_type == 2` 为正类 `1`，`label_type == 1` 为负类 `0`。
- 官方评估输出按当前规则记录为 `user_id -> conversion probability`。
- 如果测试集中同一个 `user_id` 出现多行，聚合规则仍未确认，不要无说明地写死新策略。

## 核心字段组

- ID/时间字段：`user_id`、`item_id`、`label_type`、`label_time`、`timestamp`。
- 用户稀疏特征：`user_int_feats_*`，包括标量、列表、多值 ID 和高缺失分桶特征。
- 用户 dense 特征：`user_dense_feats_*`，其中 `61`、`87` 更像固定长度预训练画像向量。
- 候选物品特征：`item_int_feats_*`，demo 中在重复 `item_id` 下保持稳定，更像 item 静态属性。
- 行为序列：`domain_a_seq_*`、`domain_b_seq_*`、`domain_c_seq_*`、`domain_d_seq_*`，同一 domain 内字段逐 step 对齐。

## 必须保留的语义约束

- `user_int_feats_62~66` 与 `user_dense_feats_62~66` 逐位等长对齐，适合按 ID token + side value 处理，不应当作互不相关的普通列。
- `user_int_feats_89~91` 与 `user_dense_feats_89~91` 是固定 10 位结构，位置语义需要保留。
- 高缺失列的缺失本身可能是信号，避免简单填 0 后丢失 missing indicator。
- 四个 domain 的序列字段同域等长，应按 step 合成事件 token，再做截断、padding 或编码。
- `timestamp` 更像曝光时间，`label_time` 更像点击/购买发生时间；不要引入未来信息。
- demo 中 `user_id` 复访规律不足，用户 ID 记忆价值未确认；item 静态属性更适合做稳定 baseline。

## 语义 token 分支实验记录

`semantic_token_eval_1777450591498` 是 Git 分支上的实验，不是当前 main 工作区实现。当前 main 的 `example/model.py` 和 `example_infer/model.py` 没有 `UserAlignedFeatureTokenizer`。

该分支尝试显式利用 user int/dense 对齐关系：

- 不修改 `dataset.py` 的 batch 输出，继续使用扁平 `user_int_feats` / `user_dense_feats`。
- 配置为 `d_model=96`、`num_queries=2`；保留 baseline tokens：user RankMixer tokens = 5、global user dense token = 1、item RankMixer tokens = 2。
- 在模型内部按 `schema` offset 切片，新增 `UserAlignedFeatureTokenizer`，额外生成 8 个 user semantic tokens。
- `62~66`：每个 fid 输出 1 个 ID/value 对齐 token，共 5 个。
- `89~91`：每个 fid 输出 1 个 fixed-slot profile token，共 3 个。
- token 计数：semantic tokens = 8，`num_ns=16`，`T = num_queries * 4 + num_ns = 2 * 4 + 16 = 24`。
- 启用时要求相关 fid 在 int/dense 两侧都存在，且长度一致；不做复杂兜底，结构不匹配应直接报错。
- 该实验平台 AUC 为 `0.807238`，低于 baseline `0.808054`，当前只作为语义建模参考，不作为 main 主线。

2026-05-11 复盘补充：v7-lite `rankmixer_aligned + mlp` 只把 `62~66` 压成 1 个 aligned token，并保留总 user token 数，平台 AUC 为 `0.803`。该结果说明“单 token 压缩 62~66”目前不是有效主线；后续若重试，应优先做不破坏原 RankMixer 分布的残差式/并行式 ablation，而不是直接替换原 user token 输入。

## semantic_v2 候选实现

当前工作区新增保守版 `semantic_v2` NS tokenizer，目标是在 `d_model=72`、`num_queries=2` 下保持 `num_ns=10`、`T=18`，避免在 100w 训练数据规模下过度增加 token 自由度。

- user tokens = 7：4 个剩余 user int 语义组、1 个 `62~66` pair-aware token、1 个 `89~91` fixed-slot profile token、1 个 `61/87` dense profile token。
- item tokens = 3：item 高基数/类别、item bucket/static、item list/missing。
- dense 侧不再整体投影成单 token；`62~66` 与同编号 int 逐位融合，`89~91` 保留 10 槽位置语义，`61/87` 先分别投影后 gated fusion。
- 该实现是待平台验证候选，不写入 `docs/EXPERIMENT_LOG.md`，直到有正式训练/评估结果。

## 代码中的数据接口

- `example/dataset.py` 的 `FeatureSchema` 记录 flattened tensor 中每个 feature id 的 offset 和 length。
- `PCVRParquetDataset` 直接读取原始多列 Parquet，并输出训练/推理 batch。
- `NUM_TIME_BUCKETS` 由 `BUCKET_BOUNDARIES` 决定，训练和推理必须一致。
