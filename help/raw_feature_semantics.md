# 原始数据列语义分析报告

> 本文件是面向人类理解的长版资料。agent 默认先读 `docs/DATA_SCHEMA.md`。

> 本报告基于当前 parquet 样本的统计证据生成。字段名已匿名化，因此“语义”是证据支持的假设，不是官方字段字典。

## Dataset Snapshot

- Raw path: `data/raw/demo_1000.parquet`
- Rows / columns: `1000` / `120`
- Label distribution: `{'1': 876, '2': 124}`
- Label mapping used by training: `{'1': 0, '2': 1}`，正类率 `12.4%`
- `label_time - timestamp`: min `2`, p50 `191.5`, p95 `549.1`, max `832`, mean `228.458`, non-positive `0`

## Meta/Time

| Column | Statistics | Inference | Confidence |
| --- | --- | --- | --- |
| `user_id` | miss=0.0%; unique=1000; range=2727076..12728427; top=3864676:1, 8507274:1 | 样本用户 ID；当前 demo 几乎不能验证用户复访规律 | `high` |
| `item_id` | miss=0.0%; unique=837; range=6854..278202253; top=41553391:17, 73786829:9 | 目标/候选 item ID | `high` |
| `label_type` | miss=0.0%; unique=2; range=1..2; top=1:876, 2:124 | 交互类型标签；1=点击，2=购买/转化，训练中 label_type=2 为正类 | `high` |
| `label_time` | miss=0.0%; unique=553; range=1772725027..1772725910; top=1772725763:6, 1772725599:6 | 点击/购买交互发生时间 | `high` |
| `timestamp` | miss=0.0%; unique=501; range=1772725000..1772725781; top=1772725087:7, 1772725159:6 | 样本曝光时间 | `high` |

结论：`timestamp` 更像曝光时间，`label_time` 更像点击/购买交互发生时间；demo 中二者差值始终为正，没有发现 `timestamp` 晚于 `label_time` 的行。

## User Features

| Column | Missing | Unique / length | Top or range | Inference | Confidence |
| --- | ---: | --- | --- | --- | --- |
| `user_int_feats_1` | 0.0% | unique=3 | range 1..4; top 4:776, 1:171, 2:53 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_3` | 3.0% | unique=341 | range 9..1839; top 894:36, 176:36, 1753:31 | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_4` | 3.0% | unique=268 | range 1..986; top 758:36, 969:36, 6:31 | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_15` | 13.9% | len p50/p95/max=3/8/13 | elem range 5..1171; elem_unique=447 | 用户多值稀疏属性/历史集合 | `medium` |
| `user_int_feats_48` | 0.2% | unique=52 | range 3..99; top 26:59, 40:58, 82:47 | 用户类别/分桶特征 | `medium` |
| `user_int_feats_49` | 0.7% | unique=2 | range 1..2; top 2:578, 1:415 | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_50` | 0.4% | unique=2 | range 0..1; top 1:994, 0:2 | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_51` | 0.1% | unique=5 | range 40..150; top 56:995, 78:1, 113:1 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_52` | 0.1% | unique=36 | range 5..174; top 152:172, 22:58, 123:51 | 用户类别/分桶特征 | `medium` |
| `user_int_feats_53` | 0.1% | unique=264 | range 3..557; top 415:39, 344:33, 222:29 | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_54` | 36.8% | unique=462 | range 3..2843; top 2771:7, 284:6, 1983:5 | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_55` | 1.9% | unique=13 | range 8..41; top 41:278, 19:181, 17:162 | 用户类别/分桶特征 | `medium` |
| `user_int_feats_56` | 1.9% | unique=405 | range 1..1434; top 1104:35, 276:22, 1232:21 | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_57` | 3.1% | unique=105 | range 2..250; top 56:73, 109:59, 220:54 | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_58` | 15.0% | unique=2 | range 1..2; top 2:594, 1:256 | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_59` | 15.0% | unique=8 | range 1..14; top 13:245, 10:175, 3:138 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_60` | 59.2% | len p50/p95/max=2/2/2 | elem range 2..2; elem_unique=1 | 用户多值稀疏属性/历史集合 | `medium` |
| `user_int_feats_62` | 7.0% | len p50/p95/max=2/4/5 | elem range 2..10; elem_unique=7 | 用户多值 ID 列，与 dense side feature 逐位对齐 | `high` |
| `user_int_feats_63` | 7.0% | len p50/p95/max=2/6/11 | elem range 0..45; elem_unique=33 | 用户多值 ID 列，与 dense side feature 逐位对齐 | `high` |
| `user_int_feats_64` | 7.0% | len p50/p95/max=4/9/18 | elem range 1..50; elem_unique=45 | 用户多值 ID 列，与 dense side feature 逐位对齐 | `high` |
| `user_int_feats_65` | 8.0% | len p50/p95/max=5/18/49 | elem range 1..442; elem_unique=218 | 用户多值 ID 列，与 dense side feature 逐位对齐 | `high` |
| `user_int_feats_66` | 8.6% | len p50/p95/max=6/22/66 | elem range 1..1472; elem_unique=533 | 用户多值 ID 列，与 dense side feature 逐位对齐 | `high` |
| `user_int_feats_80` | 20.0% | len p50/p95/max=1/3/5 | elem range 1..12; elem_unique=12 | 用户多值稀疏属性/历史集合 | `medium` |
| `user_int_feats_82` | 20.4% | unique=23 | range 1..23; top 2:155, 6:139, 11:81 | 用户类别/分桶特征 | `medium` |
| `user_int_feats_86` | 69.2% | unique=61 | range 2..245; top 90:33, 198:32, 32:25 | 用户类别/分桶特征 | `medium` |
| `user_int_feats_89` | 5.5% | len p50/p95/max=10/10/10 | elem range 0..9; elem_unique=5 | 固定 10 位用户画像/分桶 token，与 dense 侧信息逐位对齐 | `high` |
| `user_int_feats_90` | 9.1% | len p50/p95/max=10/10/10 | elem range 0..9; elem_unique=6 | 固定 10 位用户画像/分桶 token，与 dense 侧信息逐位对齐 | `high` |
| `user_int_feats_91` | 45.0% | len p50/p95/max=10/10/10 | elem range 0..9; elem_unique=7 | 固定 10 位用户画像/分桶 token，与 dense 侧信息逐位对齐 | `high` |
| `user_int_feats_92` | 49.4% | unique=2 | range 1..2; top 1:253, 2:253 | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_93` | 17.1% | unique=36 | range 1..37; top 12:127, 16:113, 10:105 | 用户类别/分桶特征 | `medium` |
| `user_int_feats_94` | 52.1% | unique=6 | range 1..6; top 6:172, 1:126, 2:61 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_95` | 31.8% | unique=3 | range 1..3; top 3:520, 2:159, 1:3 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_96` | 67.8% | unique=3 | range 1..3; top 2:259, 1:61, 3:2 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_97` | 29.2% | unique=3 | range 1..3; top 1:474, 3:190, 2:44 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_98` | 10.3% | unique=3 | range 1..3; top 3:665, 2:175, 1:57 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_99` | 81.2% | unique=2 | range 1..3; top 3:182, 1:6 | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_100` | 84.5% | unique=2 | range 1..2; top 2:148, 1:7 | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_101` | 91.0% | unique=2 | range 2..3; top 3:86, 2:4 | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_102` | 87.7% | unique=2 | range 1..3; top 1:115, 3:8 | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_103` | 86.2% | unique=3 | range 1..3; top 3:106, 2:25, 1:7 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_104` | 37.2% | unique=3 | range 1..3; top 3:425, 1:199, 2:4 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_105` | 30.9% | unique=3 | range 1..3; top 2:481, 3:204, 1:6 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_106` | 16.0% | unique=3 | range 1..3; top 2:636, 1:203, 3:1 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_107` | 30.0% | unique=2 | range 1..2; top 1:634, 2:66 | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_108` | 51.6% | unique=6 | range 2..7; top 7:175, 6:127, 5:61 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_109` | 85.4% | unique=7 | range 1..7; top 1:75, 7:18, 6:18 | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_dense_feats_61` | 0.2% | len p50/p95/max=256/256/256 | elem range -0.25107..0.201299; elem_unique=255049 | 预训练 dense embedding / 用户画像向量 | `high` |
| `user_dense_feats_62` | 7.0% | len p50/p95/max=2/4/5 | elem range 32..4954893; elem_unique=2099 | 与同编号 user_int 列对齐的 side 数值/权重列表 | `high` |
| `user_dense_feats_63` | 7.0% | len p50/p95/max=2/6/11 | elem range 6..4860850; elem_unique=2521 | 与同编号 user_int 列对齐的 side 数值/权重列表 | `high` |
| `user_dense_feats_64` | 7.0% | len p50/p95/max=4/9/18 | elem range 23..12762341; elem_unique=3758 | 与同编号 user_int 列对齐的 side 数值/权重列表 | `high` |
| `user_dense_feats_65` | 8.0% | len p50/p95/max=5/18/49 | elem range 5..18401112; elem_unique=5511 | 与同编号 user_int 列对齐的 side 数值/权重列表 | `high` |
| `user_dense_feats_66` | 8.6% | len p50/p95/max=6/22/66 | elem range 5..18401112; elem_unique=6868 | 与同编号 user_int 列对齐的 side 数值/权重列表 | `high` |
| `user_dense_feats_87` | 1.5% | len p50/p95/max=320/320/320 | elem range -0.6842..0.6844; elem_unique=10039 | 预训练 dense embedding / 用户画像向量 | `high` |
| `user_dense_feats_89` | 5.5% | len p50/p95/max=10/10/10 | elem range -0.7245..0.9087; elem_unique=5301 | 固定 10 位用户画像 dense side vector，与同编号 token 对齐 | `high` |
| `user_dense_feats_90` | 9.1% | len p50/p95/max=10/10/10 | elem range -0.7238..0.8788; elem_unique=5192 | 固定 10 位用户画像 dense side vector，与同编号 token 对齐 | `high` |
| `user_dense_feats_91` | 45.0% | len p50/p95/max=10/10/10 | elem range -0.7805..0.9076; elem_unique=3717 | 固定 10 位用户画像 dense side vector，与同编号 token 对齐 | `high` |

重点观察：
- `user_dense_feats_61` 固定 256 维、`user_dense_feats_87` 固定 320 维，取值中心化，最像预训练 embedding / 用户画像向量。
- `user_int_feats_62~66` 与 `user_dense_feats_62~66` 逐行等长，像 ID list + side 数值特征，而不是普通 dense embedding。
- `user_int_feats_89~91` 与 `user_dense_feats_89~91` 固定长度 10 且逐位对齐，像 10 位画像/分桶 token。
- `user_int_feats_95~109` 中多列缺失率很高，缺失本身应作为信号保留。

## Item Features

| Column | Missing | Unique / length | Top or range | Inference | Confidence |
| --- | ---: | --- | --- | --- | --- |
| `item_int_feats_5` | 0.2% | unique=82 | range 4..325; top 146:107, 23:79, 90:64 | 候选 item 静态类别/分桶特征 | `high` |
| `item_int_feats_6` | 0.2% | unique=216 | range 0..977; top 404:42, 504:32, 123:30 | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_7` | 0.2% | unique=349 | range 0..2806; top 0:86, 398:35, 175:28 | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_8` | 0.2% | unique=226 | range -1..2431; top 0:521, 369:35, 1832:19 | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_9` | 0.2% | unique=24 | range 3..37; top 32:135, 15:109, 11:106 | 候选 item 静态类别/分桶特征 | `high` |
| `item_int_feats_10` | 0.2% | unique=110 | range 2..309; top 303:71, 102:66, 134:44 | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_11` | 43.9% | len p50/p95/max=2/12/20 | elem range 38..32505; elem_unique=924 | 候选 item 静态多值属性列表 | `high` |
| `item_int_feats_12` | 0.2% | unique=352 | range 0..2777; top 0:86, 1979:35, 63:28 | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_13` | 0.2% | unique=8 | range 1..8; top 2:460, 6:235, 8:202 | 候选 item 静态低基数 ordinal/bucket 特征 | `high` |
| `item_int_feats_16` | 0.2% | unique=662 | range 2..35259; top 8617:19, 1720:16, 22498:11 | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_81` | 0.2% | unique=3 | range 0..2; top 0:659, 1:171, 2:168 | 候选 item 静态低基数 ordinal/bucket 特征 | `high` |
| `item_int_feats_83` | 83.2% | unique=22 | range 1..31; top 28:41, 8:23, 6:14 | 候选 item 静态类别/分桶特征 | `high` |
| `item_int_feats_84` | 83.2% | unique=66 | range 3..226; top 146:21, 226:13, 184:9 | 候选 item 静态类别/分桶特征 | `high` |
| `item_int_feats_85` | 83.2% | unique=103 | range 4..1001; top 61:17, 140:8, 466:7 | 候选 item 静态高基数类别 ID 特征 | `high` |

| Column | Repeated item count | Const rate | Interpretation |
| --- | ---: | ---: | --- |
| `item_int_feats_5` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_6` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_7` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_8` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_9` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_10` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_11` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_12` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_13` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_16` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_81` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_83` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_84` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |
| `item_int_feats_85` | 83 | 100.0% | 重复 item 下完全稳定，支持“候选 item 静态属性”解释 |

结论：所有 `item_int_feats_*` 在重复 `item_id` 下完全不变，因此更像目标 item 的静态属性，而不是用户-物品交叉行为。

## Domain Sequences

| Domain | Columns | Length p50/p95/max | Same length rate | Time column candidates | Notes |
| --- | ---: | --- | ---: | --- | --- |
| `a` | 9 | 582/1673.9/1888 | 100.0% | `domain_a_seq_39` | 同一 domain 内各列可按 step 合成事件 token |
| `b` | 14 | 411/1564.95/1952 | 100.0% | `domain_b_seq_67` | 同一 domain 内各列可按 step 合成事件 token |
| `c` | 12 | 322.5/1214.75/3894 | 100.0% | `domain_c_seq_27` | 同一 domain 内各列可按 step 合成事件 token |
| `d` | 10 | 1116.5/2461.05/3951 | 100.0% | `domain_d_seq_26` | 同一 domain 内各列可按 step 合成事件 token |

结论：四个 domain 的 same-length rate 都是 100%，说明同一 domain 内字段逐 step 对齐。时间列分别是 `domain_a_seq_39`、`domain_b_seq_67`、`domain_c_seq_27`、`domain_d_seq_26`，且序列内均为倒序历史时间，没有发现晚于样本时间的值。

## Cross-column Rules

### Paired User Features

| Feature id | Int column | Dense column | Length equal rate | Dense value clue |
| ---: | --- | --- | ---: | --- |
| 62 | `user_int_feats_62` | `user_dense_feats_62` | 100.0% | min/p50/max=32/30900.821289/4954893 |
| 63 | `user_int_feats_63` | `user_dense_feats_63` | 100.0% | min/p50/max=6/26826.650391/4860850 |
| 64 | `user_int_feats_64` | `user_dense_feats_64` | 100.0% | min/p50/max=23/23149.25/12762341 |
| 65 | `user_int_feats_65` | `user_dense_feats_65` | 100.0% | min/p50/max=5/23530/18401112 |
| 66 | `user_int_feats_66` | `user_dense_feats_66` | 100.0% | min/p50/max=5/25415/18401112 |
| 89 | `user_int_feats_89` | `user_dense_feats_89` | 100.0% | min/p50/max=-0.7245/-0.0051/0.9087 |
| 90 | `user_int_feats_90` | `user_dense_feats_90` | 100.0% | min/p50/max=-0.7238/-0.00525/0.8788 |
| 91 | `user_int_feats_91` | `user_dense_feats_91` | 100.0% | min/p50/max=-0.7805/-0.0047/0.9076 |

### High-missing Features

| Column | Missing rate | Missing-label diff | Recommendation |
| --- | ---: | ---: | --- |
| `user_int_feats_101` | 91.0% | -0.022 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_102` | 87.7% | -0.025 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_103` | 86.2% | 0.026 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_109` | 85.4% | -0.023 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_100` | 84.5% | -0.036 | 保留 missing indicator / learned missing embedding |
| `item_int_feats_85` | 83.2% | 0.035 | 保留 missing indicator / learned missing embedding |
| `item_int_feats_84` | 83.2% | 0.035 | 保留 missing indicator / learned missing embedding |
| `item_int_feats_83` | 83.2% | 0.035 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_99` | 81.2% | 0.028 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_86` | 69.2% | 0.02 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_96` | 67.8% | 0.036 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_60` | 59.2% | 0.007 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_94` | 52.1% | 0.006 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_108` | 51.6% | 0.004 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_92` | 49.4% | 0.027 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_91` | 45.0% | 0.001 | 保留 missing indicator / learned missing embedding |
| `user_dense_feats_91` | 45.0% | 0.001 | 保留 missing indicator / learned missing embedding |
| `item_int_feats_11` | 43.9% | -0.018 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_104` | 37.2% | -0.039 | 保留 missing indicator / learned missing embedding |
| `user_int_feats_54` | 36.8% | 0.002 | 保留 missing indicator / learned missing embedding |

## Semantic Inference Table

| Column | Group | Dtype | Missing | Key stats | Label clue | Inference | Confidence |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `user_id` | `id` | `int64` | 0.0% | miss=0.0%; unique=1000; range=2727076..12728427; top=3864676:1, 8507274:1 | NA / weak | 样本用户 ID；当前 demo 几乎不能验证用户复访规律 | `high` |
| `item_id` | `id` | `int64` | 0.0% | miss=0.0%; unique=837; range=6854..278202253; top=41553391:17, 73786829:9 | NA / weak | 目标/候选 item ID | `high` |
| `label_type` | `label` | `int32` | 0.0% | miss=0.0%; unique=2; range=1..2; top=1:876, 2:124 | value 2 lift=0.876 (n=124) | 交互类型标签；1=点击，2=购买/转化，训练中 label_type=2 为正类 | `high` |
| `label_time` | `time` | `int64` | 0.0% | miss=0.0%; unique=553; range=1772725027..1772725910; top=1772725763:6, 1772725599:6 | NA / weak | 点击/购买交互发生时间 | `high` |
| `timestamp` | `time` | `int64` | 0.0% | miss=0.0%; unique=501; range=1772725000..1772725781; top=1772725087:7, 1772725159:6 | NA / weak | 样本曝光时间 | `high` |
| `user_int_feats_1` | `user_scalar` | `int64` | 0.0% | miss=0.0%; unique=3; range=1..4; top=4:776, 1:171 | value 2 lift=-0.03 (n=53) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_3` | `user_scalar` | `int64` | 3.0% | miss=3.0%; unique=341; range=9..1839; top=894:36, 176:36 | value 712 lift=0.149 (n=11) | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_4` | `user_scalar` | `int64` | 3.0% | miss=3.0%; unique=268; range=1..986; top=758:36, 969:36 | value 274 lift=0.143 (n=15) | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_15` | `user_list` | `list<element: int64 not null>` | 13.9% | miss=13.9%; len p50/p95/max=3/8/13; elem_unique=447; top=213:148, 175:131 | len pos-neg=-0.477 | 用户多值稀疏属性/历史集合 | `medium` |
| `user_int_feats_48` | `user_scalar` | `int64` | 0.2% | miss=0.2%; unique=52; range=3..99; top=26:59, 40:58 | value 27 lift=0.149 (n=11) | 用户类别/分桶特征 | `medium` |
| `user_int_feats_49` | `user_scalar` | `int64` | 0.7% | miss=0.7%; unique=2; range=1..2; top=2:578, 1:415 | value 2 lift=-0.006 (n=578) | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_50` | `user_scalar` | `int64` | 0.4% | miss=0.4%; unique=2; range=0..1; top=1:994, 0:2 | value 1 lift=-0 (n=994) | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_51` | `user_scalar` | `int64` | 0.1% | miss=0.1%; unique=5; range=40..150; top=56:995, 78:1 | value 56 lift=-0 (n=995) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_52` | `user_scalar` | `int64` | 0.1% | miss=0.1%; unique=36; range=5..174; top=152:172, 22:58 | value 77 lift=-0.124 (n=17) | 用户类别/分桶特征 | `medium` |
| `user_int_feats_53` | `user_scalar` | `int64` | 0.1% | miss=0.1%; unique=264; range=3..557; top=415:39, 344:33 | value 557 lift=0.209 (n=15) | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_54` | `user_scalar` | `int64` | 36.8% | miss=36.8%; unique=462; range=3..2843; top=2771:7, 284:6 | NA / weak | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_55` | `user_scalar` | `int64` | 1.9% | miss=1.9%; unique=13; range=8..41; top=41:278, 19:181 | value 37 lift=-0.124 (n=11) | 用户类别/分桶特征 | `medium` |
| `user_int_feats_56` | `user_scalar` | `int64` | 1.9% | miss=1.9%; unique=405; range=1..1434; top=1104:35, 276:22 | value 276 lift=0.149 (n=22) | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_57` | `user_scalar` | `int64` | 3.1% | miss=3.1%; unique=105; range=2..250; top=56:73, 109:59 | value 120 lift=0.293 (n=12) | 用户高基数类别 ID 特征 | `medium` |
| `user_int_feats_58` | `user_scalar` | `int64` | 15.0% | miss=15.0%; unique=2; range=1..2; top=2:594, 1:256 | value 1 lift=0.001 (n=256) | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_59` | `user_scalar` | `int64` | 15.0% | miss=15.0%; unique=8; range=1..14; top=13:245, 10:175 | value 3 lift=0.028 (n=138) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_60` | `user_list` | `list<element: int64 not null>` | 59.2% | miss=59.2%; len p50/p95/max=2/2/2; elem_unique=1; top=2:617 | len pos-neg=-0.023 | 用户多值稀疏属性/历史集合 | `medium` |
| `user_int_feats_62` | `user_list` | `list<element: int64 not null>` | 7.0% | miss=7.0%; len p50/p95/max=2/4/5; elem_unique=7; top=4:697, 9:677 | len pos-neg=-0.029 | 用户多值 ID 列，与 dense side feature 逐位对齐 | `high` |
| `user_int_feats_63` | `user_list` | `list<element: int64 not null>` | 7.0% | miss=7.0%; len p50/p95/max=2/6/11; elem_unique=33; top=45:709, 27:686 | len pos-neg=-0.136 | 用户多值 ID 列，与 dense side feature 逐位对齐 | `high` |
| `user_int_feats_64` | `user_list` | `list<element: int64 not null>` | 7.0% | miss=7.0%; len p50/p95/max=4/9/18; elem_unique=45; top=2:446, 26:423 | len pos-neg=-0.404 | 用户多值 ID 列，与 dense side feature 逐位对齐 | `high` |
| `user_int_feats_65` | `user_list` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=5/18/49; elem_unique=218; top=139:402, 180:259 | len pos-neg=-0.436 | 用户多值 ID 列，与 dense side feature 逐位对齐 | `high` |
| `user_int_feats_66` | `user_list` | `list<element: int64 not null>` | 8.6% | miss=8.6%; len p50/p95/max=6/22/66; elem_unique=533; top=640:274, 1027:158 | len pos-neg=-0.453 | 用户多值 ID 列，与 dense side feature 逐位对齐 | `high` |
| `user_int_feats_80` | `user_list` | `list<element: int64 not null>` | 20.0% | miss=20.0%; len p50/p95/max=1/3/5; elem_unique=12; top=11:220, 6:212 | len pos-neg=0.059 | 用户多值稀疏属性/历史集合 | `medium` |
| `user_int_feats_82` | `user_scalar` | `int64` | 20.4% | miss=20.4%; unique=23; range=1..23; top=2:155, 6:139 | value 21 lift=0.126 (n=24) | 用户类别/分桶特征 | `medium` |
| `user_int_feats_86` | `user_scalar` | `int64` | 69.2% | miss=69.2%; unique=61; range=2..245; top=90:33, 198:32 | value 109 lift=0.143 (n=15) | 用户类别/分桶特征 | `medium` |
| `user_int_feats_89` | `user_list` | `list<element: int64 not null>` | 5.5% | miss=5.5%; len p50/p95/max=10/10/10; elem_unique=5; top=2:2835, 9:1890 | len pos-neg=-0.109 | 固定 10 位用户画像/分桶 token，与 dense 侧信息逐位对齐 | `high` |
| `user_int_feats_90` | `user_list` | `list<element: int64 not null>` | 9.1% | miss=9.1%; len p50/p95/max=10/10/10; elem_unique=6; top=9:1818, 2:1818 | len pos-neg=-0.158 | 固定 10 位用户画像/分桶 token，与 dense 侧信息逐位对齐 | `high` |
| `user_int_feats_91` | `user_list` | `list<element: int64 not null>` | 45.0% | miss=45.0%; len p50/p95/max=10/10/10; elem_unique=7; top=4:1100, 9:1100 | len pos-neg=-0.018 | 固定 10 位用户画像/分桶 token，与 dense 侧信息逐位对齐 | `high` |
| `user_int_feats_92` | `user_scalar` | `int64` | 49.4% | miss=49.4%; unique=2; range=1..2; top=1:253, 2:253 | value 2 lift=-0.013 (n=253) | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_93` | `user_scalar` | `int64` | 17.1% | miss=17.1%; unique=36; range=1..37; top=12:127, 16:113 | value 9 lift=0.194 (n=22) | 用户类别/分桶特征 | `medium` |
| `user_int_feats_94` | `user_scalar` | `int64` | 52.1% | miss=52.1%; unique=6; range=1..6; top=6:172, 1:126 | value 3 lift=-0.124 (n=14) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_95` | `user_scalar` | `int64` | 31.8% | miss=31.8%; unique=3; range=1..3; top=3:520, 2:159 | value 3 lift=-0.011 (n=520) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_96` | `user_scalar` | `int64` | 67.8% | miss=67.8%; unique=3; range=1..3; top=2:259, 1:61 | value 1 lift=-0.042 (n=61) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_97` | `user_scalar` | `int64` | 29.2% | miss=29.2%; unique=3; range=1..3; top=1:474, 3:190 | value 2 lift=0.081 (n=44) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_98` | `user_scalar` | `int64` | 10.3% | miss=10.3%; unique=3; range=1..3; top=3:665, 2:175 | value 1 lift=-0.019 (n=57) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_99` | `user_scalar` | `int64` | 81.2% | miss=81.2%; unique=2; range=1..3; top=3:182, 1:6 | value 3 lift=-0.025 (n=182) | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_100` | `user_scalar` | `int64` | 84.5% | miss=84.5%; unique=2; range=1..2; top=2:148, 1:7 | value 2 lift=0.025 (n=148) | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_101` | `user_scalar` | `int64` | 91.0% | miss=91.0%; unique=2; range=2..3; top=3:86, 2:4 | value 3 lift=0.016 (n=86) | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_102` | `user_scalar` | `int64` | 87.7% | miss=87.7%; unique=2; range=1..3; top=1:115, 3:8 | value 1 lift=0.033 (n=115) | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_103` | `user_scalar` | `int64` | 86.2% | miss=86.2%; unique=3; range=1..3; top=3:106, 2:25 | value 2 lift=0.116 (n=25) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_104` | `user_scalar` | `int64` | 37.2% | miss=37.2%; unique=3; range=1..3; top=3:425, 1:199 | value 1 lift=0.037 (n=199) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_105` | `user_scalar` | `int64` | 30.9% | miss=30.9%; unique=3; range=1..3; top=2:481, 3:204 | value 3 lift=-0.026 (n=204) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_106` | `user_scalar` | `int64` | 16.0% | miss=16.0%; unique=3; range=1..3; top=2:636, 1:203 | value 1 lift=0.014 (n=203) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_107` | `user_scalar` | `int64` | 30.0% | miss=30.0%; unique=2; range=1..2; top=1:634, 2:66 | value 1 lift=-0.004 (n=634) | 用户 binary/flag 特征 | `medium` |
| `user_int_feats_108` | `user_scalar` | `int64` | 51.6% | miss=51.6%; unique=6; range=2..7; top=7:175, 6:127 | value 3 lift=-0.124 (n=14) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_int_feats_109` | `user_scalar` | `int64` | 85.4% | miss=85.4%; unique=7; range=1..7; top=1:75, 7:18 | value 6 lift=0.154 (n=18) | 用户低基数 ordinal/bucket 特征 | `medium` |
| `user_dense_feats_61` | `user_dense` | `list<element: float not null>` | 0.2% | miss=0.2%; len p50/p95/max=256/256/256; elem_unique=255049 | len pos-neg=0.584 | 预训练 dense embedding / 用户画像向量 | `high` |
| `user_dense_feats_62` | `user_dense` | `list<element: float not null>` | 7.0% | miss=7.0%; len p50/p95/max=2/4/5; elem_unique=2099 | len pos-neg=-0.029 | 与同编号 user_int 列对齐的 side 数值/权重列表 | `high` |
| `user_dense_feats_63` | `user_dense` | `list<element: float not null>` | 7.0% | miss=7.0%; len p50/p95/max=2/6/11; elem_unique=2521 | len pos-neg=-0.136 | 与同编号 user_int 列对齐的 side 数值/权重列表 | `high` |
| `user_dense_feats_64` | `user_dense` | `list<element: float not null>` | 7.0% | miss=7.0%; len p50/p95/max=4/9/18; elem_unique=3758 | len pos-neg=-0.404 | 与同编号 user_int 列对齐的 side 数值/权重列表 | `high` |
| `user_dense_feats_65` | `user_dense` | `list<element: float not null>` | 8.0% | miss=8.0%; len p50/p95/max=5/18/49; elem_unique=5511 | len pos-neg=-0.436 | 与同编号 user_int 列对齐的 side 数值/权重列表 | `high` |
| `user_dense_feats_66` | `user_dense` | `list<element: float not null>` | 8.6% | miss=8.6%; len p50/p95/max=6/22/66; elem_unique=6868 | len pos-neg=-0.453 | 与同编号 user_int 列对齐的 side 数值/权重列表 | `high` |
| `user_dense_feats_87` | `user_dense` | `list<element: float not null>` | 1.5% | miss=1.5%; len p50/p95/max=320/320/320; elem_unique=10039 | len pos-neg=-6.304 | 预训练 dense embedding / 用户画像向量 | `high` |
| `user_dense_feats_89` | `user_dense` | `list<element: float not null>` | 5.5% | miss=5.5%; len p50/p95/max=10/10/10; elem_unique=5301 | len pos-neg=-0.109 | 固定 10 位用户画像 dense side vector，与同编号 token 对齐 | `high` |
| `user_dense_feats_90` | `user_dense` | `list<element: float not null>` | 9.1% | miss=9.1%; len p50/p95/max=10/10/10; elem_unique=5192 | len pos-neg=-0.158 | 固定 10 位用户画像 dense side vector，与同编号 token 对齐 | `high` |
| `user_dense_feats_91` | `user_dense` | `list<element: float not null>` | 45.0% | miss=45.0%; len p50/p95/max=10/10/10; elem_unique=3717 | len pos-neg=-0.018 | 固定 10 位用户画像 dense side vector，与同编号 token 对齐 | `high` |
| `item_int_feats_5` | `item_scalar` | `int64` | 0.2% | miss=0.2%; unique=82; range=4..325; top=146:107, 23:79 | value 61 lift=0.718 (n=19) | 候选 item 静态类别/分桶特征 | `high` |
| `item_int_feats_6` | `item_scalar` | `int64` | 0.2% | miss=0.2%; unique=216; range=0..977; top=404:42, 504:32 | value 553 lift=0.718 (n=19) | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_7` | `item_scalar` | `int64` | 0.2% | miss=0.2%; unique=349; range=0..2806; top=0:86, 398:35 | value 939 lift=0.718 (n=19) | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_8` | `item_scalar` | `int64` | 0.2% | miss=0.2%; unique=226; range=-1..2431; top=0:521, 369:35 | value 1832 lift=0.718 (n=19) | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_9` | `item_scalar` | `int64` | 0.2% | miss=0.2%; unique=24; range=3..37; top=32:135, 15:109 | value 22 lift=0.516 (n=25) | 候选 item 静态类别/分桶特征 | `high` |
| `item_int_feats_10` | `item_scalar` | `int64` | 0.2% | miss=0.2%; unique=110; range=2..309; top=303:71, 102:66 | value 276 lift=0.516 (n=25) | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_11` | `item_list` | `list<element: int64 not null>` | 43.9% | miss=43.9%; len p50/p95/max=2/12/20; elem_unique=924; top=18959:66, 16872:55 | len pos-neg=1.467 | 候选 item 静态多值属性列表 | `high` |
| `item_int_feats_12` | `item_scalar` | `int64` | 0.2% | miss=0.2%; unique=352; range=0..2777; top=0:86, 1979:35 | value 1398 lift=0.718 (n=19) | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_13` | `item_scalar` | `int64` | 0.2% | miss=0.2%; unique=8; range=1..8; top=2:460, 6:235 | value 4 lift=0.516 (n=25) | 候选 item 静态低基数 ordinal/bucket 特征 | `high` |
| `item_int_feats_16` | `item_scalar` | `int64` | 0.2% | miss=0.2%; unique=662; range=2..35259; top=8617:19, 1720:16 | missing diff=0.878 | 候选 item 静态高基数类别 ID 特征 | `high` |
| `item_int_feats_81` | `item_scalar` | `int64` | 0.2% | miss=0.2%; unique=3; range=0..2; top=0:659, 1:171 | value 2 lift=-0.029 (n=168) | 候选 item 静态低基数 ordinal/bucket 特征 | `high` |
| `item_int_feats_83` | `item_scalar` | `int64` | 83.2% | miss=83.2%; unique=22; range=1..31; top=28:41, 8:23 | value 6 lift=-0.124 (n=14) | 候选 item 静态类别/分桶特征 | `high` |
| `item_int_feats_84` | `item_scalar` | `int64` | 83.2% | miss=83.2%; unique=66; range=3..226; top=146:21, 226:13 | value 226 lift=-0.047 (n=13) | 候选 item 静态类别/分桶特征 | `high` |
| `item_int_feats_85` | `item_scalar` | `int64` | 83.2% | miss=83.2%; unique=103; range=4..1001; top=61:17, 140:8 | value 61 lift=0.052 (n=17) | 候选 item 静态高基数类别 ID 特征 | `high` |
| `domain_a_seq_38` | `domain_seq` | `list<element: int64 not null>` | 0.5% | miss=0.5%; len p50/p95/max=582/1673.9/1888; elem_unique=17776; top=0:662792, 247951:395 | len pos-neg=46.816 | domain A 事件级高基数对象/属性 ID | `medium` |
| `domain_a_seq_39` | `domain_seq` | `list<element: int64 not null>` | 0.5% | miss=0.5%; len p50/p95/max=582/1673.9/1888; elem_unique=321733; unix-like; top=1731340799:113, 1728662399:94 | len pos-neg=46.816 | domain A 历史事件时间戳（倒序） | `high` |
| `domain_a_seq_40` | `domain_seq` | `list<element: int64 not null>` | 0.5% | miss=0.5%; len p50/p95/max=582/1673.9/1888; elem_unique=17; top=2:529903, 7:78743 | len pos-neg=46.816 | domain A 事件级 action/type/bucket | `medium` |
| `domain_a_seq_41` | `domain_seq` | `list<element: int64 not null>` | 0.5% | miss=0.5%; len p50/p95/max=582/1673.9/1888; elem_unique=9; top=6:531511, 11:76342 | len pos-neg=46.816 | domain A 事件级 action/type/bucket | `medium` |
| `domain_a_seq_42` | `domain_seq` | `list<element: int64 not null>` | 0.5% | miss=0.5%; len p50/p95/max=582/1673.9/1888; elem_unique=407; top=149:176504, 840:129054 | len pos-neg=46.816 | domain A 事件级类别/统计桶 | `medium` |
| `domain_a_seq_43` | `domain_seq` | `list<element: int64 not null>` | 0.5% | miss=0.5%; len p50/p95/max=582/1673.9/1888; elem_unique=1263; top=0:364398, 2415:35656 | len pos-neg=46.816 | domain A 事件级高基数稀疏特征 | `medium` |
| `domain_a_seq_44` | `domain_seq` | `list<element: int64 not null>` | 0.5% | miss=0.5%; len p50/p95/max=582/1673.9/1888; elem_unique=3002; top=0:472398, 938:24114 | len pos-neg=46.816 | domain A 事件级高基数稀疏特征 | `medium` |
| `domain_a_seq_45` | `domain_seq` | `list<element: int64 not null>` | 0.5% | miss=0.5%; len p50/p95/max=582/1673.9/1888; elem_unique=2389; top=0:672005, 7404:856 | len pos-neg=46.816 | domain A 事件级高基数稀疏特征 | `medium` |
| `domain_a_seq_46` | `domain_seq` | `list<element: int64 not null>` | 0.5% | miss=0.5%; len p50/p95/max=582/1673.9/1888; elem_unique=12; top=1:207177, 0:116600 | len pos-neg=46.816 | domain A 事件级 action/type/bucket | `medium` |
| `domain_b_seq_67` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=421843; unix-like; top=1762877340:21, 1761752700:19 | len pos-neg=25.372 | domain B 历史事件时间戳（倒序） | `high` |
| `domain_b_seq_68` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=23; top=19:176846, 6:111277 | len pos-neg=25.372 | domain B 事件级 action/type/bucket | `medium` |
| `domain_b_seq_69` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=191931; top=3922986:44555, 18779796:5874 | len pos-neg=25.372 | domain B 事件级高基数对象/属性 ID | `medium` |
| `domain_b_seq_70` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=429; top=628:66636, 472:52360 | len pos-neg=25.372 | domain B 事件级类别/统计桶 | `medium` |
| `domain_b_seq_71` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=1344; top=0:157638, 2485:41945 | len pos-neg=25.372 | domain B 事件级高基数稀疏特征 | `medium` |
| `domain_b_seq_72` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=3663; top=0:235739, 7339:19193 | len pos-neg=25.372 | domain B 事件级高基数稀疏特征 | `medium` |
| `domain_b_seq_73` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=2580; top=0:461111, 1140:3697 | len pos-neg=25.372 | domain B 事件级高基数稀疏特征 | `medium` |
| `domain_b_seq_74` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=14338; top=0:509481, -1:759 | len pos-neg=25.372 | domain B 事件级高基数稀疏特征 | `medium` |
| `domain_b_seq_75` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=20; top=0:241387, 15:156929 | len pos-neg=25.372 | domain B 事件级 action/type/bucket | `medium` |
| `domain_b_seq_76` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=8802; top=0:418519, -1:74555 | len pos-neg=25.372 | domain B 事件级高基数稀疏特征 | `medium` |
| `domain_b_seq_77` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=127; top=0:232224, 110:72718 | len pos-neg=25.372 | domain B 事件级类别/统计桶 | `medium` |
| `domain_b_seq_78` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=2522; top=0:245998, 1798:56009 | len pos-neg=25.372 | domain B 事件级高基数稀疏特征 | `medium` |
| `domain_b_seq_79` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=6368; top=0:356501, 2265:44788 | len pos-neg=25.372 | domain B 事件级高基数稀疏特征 | `medium` |
| `domain_b_seq_88` | `domain_seq` | `list<element: int64 not null>` | 1.2% | miss=1.2%; len p50/p95/max=411/1564.95/1952; elem_unique=12270; top=0:338978, 70720:6723 | len pos-neg=25.372 | domain B 事件级高基数稀疏特征 | `medium` |
| `domain_c_seq_27` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=441676; unix-like; top=1733430388:16, 1744330511:15 | len pos-neg=59.071 | domain C 历史事件时间戳（倒序） | `high` |
| `domain_c_seq_28` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=59; top=31:336229, 10:46557 | len pos-neg=59.071 | domain C 事件级类别/统计桶 | `medium` |
| `domain_c_seq_29` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=172473; top=218314:2300, 5584973:1532 | len pos-neg=59.071 | domain C 事件级高基数对象/属性 ID | `medium` |
| `domain_c_seq_30` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=509; top=323:40989, 154:38513 | len pos-neg=59.071 | domain C 事件级类别/统计桶 | `medium` |
| `domain_c_seq_31` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=2948; top=0:313363, -1:8009 | len pos-neg=59.071 | domain C 事件级高基数稀疏特征 | `medium` |
| `domain_c_seq_32` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=6; top=2:333679, 5:76197 | len pos-neg=59.071 | domain C 事件级 action/type/bucket | `medium` |
| `domain_c_seq_33` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=3; top=1:416268, 3:33140 | len pos-neg=59.071 | domain C 事件级低基数状态/标记 | `medium` |
| `domain_c_seq_34` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=16901; top=789853:134115, 956826:77633 | len pos-neg=59.071 | domain C 事件级高基数对象/属性 ID | `medium` |
| `domain_c_seq_35` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=1587; top=0:48191, 314:14165 | len pos-neg=59.071 | domain C 事件级高基数稀疏特征 | `medium` |
| `domain_c_seq_36` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=55121; top=0:131513, 767838:2920 | len pos-neg=59.071 | domain C 事件级高基数对象/属性 ID | `medium` |
| `domain_c_seq_37` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=4092; top=0:94937, 9354:7439 | len pos-neg=59.071 | domain C 事件级高基数稀疏特征 | `medium` |
| `domain_c_seq_47` | `domain_seq` | `list<element: int64 not null>` | 0.2% | miss=0.2%; len p50/p95/max=322.5/1214.75/3894; elem_unique=287308; top=1415525:260, 33178875:188 | len pos-neg=59.071 | domain C 事件级高基数对象/属性 ID | `medium` |
| `domain_d_seq_17` | `domain_seq` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=1116.5/2461.05/3951; elem_unique=4; top=3:1080428, 4:9417 | len pos-neg=15.48 | domain D 事件级低基数状态/标记 | `medium` |
| `domain_d_seq_18` | `domain_seq` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=1116.5/2461.05/3951; elem_unique=422; top=256:77305, 882:53182 | len pos-neg=15.48 | domain D 事件级类别/统计桶 | `medium` |
| `domain_d_seq_19` | `domain_seq` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=1116.5/2461.05/3951; elem_unique=1466; top=0:157762, 1411:33900 | len pos-neg=15.48 | domain D 事件级高基数稀疏特征 | `medium` |
| `domain_d_seq_20` | `domain_seq` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=1116.5/2461.05/3951; elem_unique=3842; top=0:582804, 6517:13115 | len pos-neg=15.48 | domain D 事件级高基数稀疏特征 | `medium` |
| `domain_d_seq_21` | `domain_seq` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=1116.5/2461.05/3951; elem_unique=2451; top=0:953642, 1035:8389 | len pos-neg=15.48 | domain D 事件级高基数稀疏特征 | `medium` |
| `domain_d_seq_22` | `domain_seq` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=1116.5/2461.05/3951; elem_unique=17886; top=0:1026324, 228924:996 | len pos-neg=15.48 | domain D 事件级高基数稀疏特征 | `medium` |
| `domain_d_seq_23` | `domain_seq` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=1116.5/2461.05/3951; elem_unique=123039; top=0:48103, 180661:14996 | len pos-neg=15.48 | domain D 事件级高基数稀疏特征 | `medium` |
| `domain_d_seq_24` | `domain_seq` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=1116.5/2461.05/3951; elem_unique=24; top=548:328999, 0:318623 | len pos-neg=15.48 | domain D 事件级 action/type/bucket | `medium` |
| `domain_d_seq_25` | `domain_seq` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=1116.5/2461.05/3951; elem_unique=11; top=2:421070, 13:151121 | len pos-neg=15.48 | domain D 事件级 action/type/bucket | `medium` |
| `domain_d_seq_26` | `domain_seq` | `list<element: int64 not null>` | 8.0% | miss=8.0%; len p50/p95/max=1116.5/2461.05/3951; elem_unique=50828; unix-like; top=1772724900:278, 1772724840:264 | len pos-neg=15.48 | domain D 历史事件时间戳（倒序） | `high` |

## Modeling Recommendations

### 1. Domain 序列：优先做 step-level event token

同一 domain 内序列列逐行等长率为 100%，说明一个 step 中的多个字段大概率共同描述同一个历史事件。建模时建议先在 step 内融合字段，再在时间维度上做 DIN / attention / Mamba / Transformer 等序列建模。

不建议直接把同一 domain 的所有字段打散成无结构 token，因为那会弱化“同一个事件内部字段之间的关系”。更合理的形态是：

```text
event_t = fusion(timestamp_t, action_t, item/category/stat fields...)
sequence = [event_1, event_2, ..., event_T]
```

四个 domain 的时间列均为倒序历史时间，因此截断时应明确保留最近事件。当前 demo 的 p95 长度远高于 `max_seq_len=50`，例如 domain D 的 p95 约为 2461，说明只保留 50 个事件会截掉大量历史。这个截断策略可以先作为轻量 baseline，但在完整数据上应复验不同 `max_seq_len`、分 domain 截断和时间窗口截断。

### 2. `62~66`：不要当普通 embedding，适合 ID token + side value fusion

`user_int_feats_62~66` 与 `user_dense_feats_62~66` 逐行长度完全一致，且同编号一一对应。这更像“每个 ID 搭配一个 side value”，而不是两组彼此独立的特征。

```text
user_int_feats_65   = [139, 180, 26, 292, 163]
user_dense_feats_65 = [5.2, 18.7, 103.0, 9.4, 61.8]
```

更合理的解释是：第 1 个 side value 属于第 1 个 ID，第 2 个 side value 属于第 2 个 ID。模型应在 token 级别绑定二者：

```text
id_i -> embedding(id_i)
value_i -> log1p(value_i) -> normalize -> numeric_projection(value_i)
token_i = MLP([embedding(id_i), numeric_projection(value_i)])
```

这里的 numeric projection 是把一个标量 value 通过线性层或小 MLP 变成与 ID embedding 同维度的向量，使模型能融合“是什么 ID”和“这个 ID 的强度/权重/统计值是多少”。由于 `user_dense_feats_62~66` 的值多为非负大数，建议先做 `log1p` 和归一化，再投影，避免大数值直接进入网络造成训练不稳。

### 3. `89~91`：固定 10 位结构，保留位置语义

`user_int_feats_89~91` 和 `user_dense_feats_89~91` 都是固定长度 10，并且逐位对齐。这不像普通无序多值类别，更像 10 个固定槽位的画像/分桶结构。第 1 位和第 2 位可能代表不同画像维度，因此不应简单 embedding 后 sum/mean pooling。

推荐做 position-wise embedding：

```text
token_j = value_embedding(x_j) + position_embedding(j) + projection(dense_j)
```

更强一点可以用 position-specific embedding，即每个位置有自己的 embedding 表。也可以把 10 个 token 送入小型 adapter，例如 `concat -> MLP` 或 1 层 self-attention，再输出一个 profile vector。这样模型能学习 10 个固定位置之间的结构关系，而不是把它们当成普通无序类别集合。

### 4. 高缺失列：不要简单填 0

多列缺失率很高，例如 `user_int_feats_101/102/103/109/100` 和 `item_int_feats_83~85`。缺失本身可能代表“不适用、未覆盖、未发生某类行为、外部画像缺失”等业务状态；如果直接填 0，模型会把真实 0 和缺失混在一起。

对 sparse/category 特征，推荐将缺失编码为独立 token：

```text
normal category -> embedding(category)
missing         -> embedding([MISSING])
unseen/rare     -> embedding([OOV])
```

对连续数值特征，推荐保留填充值的同时加 missing indicator：

```text
value_filled = 0
is_missing = 1
```

报告里若干列的 missing diff 与 label 有弱关联，说明缺失不是完全随机的。demo 只有 1000 行，不能把这个关联当成最终规律，但足以提醒我们：缺失需要显式建模，而不是被普通 0 吞掉。

### 5. `user_id` 记忆价值有限，item 静态属性更适合做稳定 baseline

demo 中 `user_id` 的 unique 数等于样本行数，即每个用户只出现一次。模型如果给每个 user_id 学 embedding，容易记住这条样本的 label，而不是学到可迁移规律。验证/测试中新用户会落到 OOV 或未充分训练的 embedding，泛化收益有限。

相对地，`item_int_feats_*` 在重复 `item_id` 下完全不变，说明这些列更像候选 item 的静态属性，例如类目、品牌、价格/质量分桶或标签集合。item 静态属性能在不同样本间复用，也更容易迁移到相似商品，因此比单独记忆 `user_id` 更适合作为稳定 baseline 信号。

### 6. Label 关联只作为弱线索

报告中的 label lift、missing diff 和长度差异只用于发现线索，尤其 item 小样本 value lift 不应被当成泛化规律。完整数据上需要复验：字段语义、缺失机制、domain 事件对齐、候选 item 静态属性 constancy，以及不同截断和 fusion 策略的实际收益。

## Validation

- `expected_rows_1000`: `True`
- `expected_columns_120`: `True`
- `expected_label_distribution`: `True`
- `all_domain_same_length_rate_is_1`: `True`
- `all_item_features_static_on_repeated_items`: `True`
- `label_time_minus_timestamp_all_positive`: `True`
- `domain_time_columns_no_future_values`: `True`
- `domain_time_columns`: `['domain_a_seq_39', 'domain_b_seq_67', 'domain_c_seq_27', 'domain_d_seq_26']`
