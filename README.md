# TAAC2026 演示基线

面向 `TAAC2026/data_sample_1000` 演示数据集的 PyTorch 基线实现。

## 项目覆盖内容

- 对混合 `int64`、`list<int64>` 和 `list<float>` 列进行 Schema 检查
- 使用时间感知的训练/验证划分，降低数据泄漏风险
- 仅在训练集上进行逐特征词表（vocab）拟合
- 基线模型包含：
  - 标量稀疏特征嵌入
  - 列表特征嵌入 + 掩码均值池化
  - 稠密列表特征投影
  - MLP 主干网络
- 训练、验证、检查点保存与可复现输出

## 推荐工作流

1. 安装依赖：

```bash
python -m pip install -r requirements.txt
```

2. 下载演示 parquet 文件，或将其放到 `data/raw/demo_1000.parquet`。

3. 检查数据集：

```bash
python scripts/inspect_data.py --config configs/base.yaml --config configs/data_demo.yaml
```

4. 构建并保存特征 Schema：

```bash
python scripts/build_schema.py --config configs/base.yaml --config configs/data_demo.yaml
```

5. 训练基线模型：

```bash
python scripts/train.py --config configs/base.yaml --config configs/data_demo.yaml --config configs/model_mlp.yaml
```

6. 评估已保存的检查点：

```bash
python scripts/eval.py --config configs/base.yaml --config configs/data_demo.yaml --checkpoint outputs/checkpoints/best_auc.pt
```

## 说明

- 默认将 `label_type` 视为二分类目标。
- 会分析 `label_time` 与 `timestamp`，并选择其一作为主要划分键。
- 产物会写入 `data/artifacts/` 与 `outputs/`。
