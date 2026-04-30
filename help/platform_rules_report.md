# 平台规则报告

> 本文件是面向人类理解的长版资料。agent 默认先读 `docs/PLATFORM_CONTRACTS.md`。

本文整理当前截图和对话中已经确认的官方平台规则。它的主要职责是记录训练、评估、环境变量、输出格式、资源限制和仍未确认的信息，不解释 `example/` 示例代码细节。

## 总体链路

官方平台的完整链路是：

1. 创建训练任务并上传训练代码。
2. 点击 `Run` 启动训练。
3. 通过 `Instances` 查看实例、日志和输出。
4. 从训练输出中选择 checkpoint 并 `Publish` 为模型。
5. 在模型管理中选择已发布模型。
6. 创建评估任务并上传推理代码。
7. 推理脚本生成 `predictions.json`。
8. 平台读取预测结果并计算最终 `Score`。

关键点：训练任务产出 checkpoint 后，还需要发布模型；评估任务选择的是已发布模型，不是直接选择本地 checkpoint。

## 训练任务规则

### 创建训练任务

创建训练任务页面要求填写：

- `Job Name`
- `Job Description`

训练数据页面显示：

- `Training Dataset`: `TencentGR`
- 可点击 `View Demo Data`

训练代码支持两种方式：

- `Upload from Local`：从本地上传脚本文件。
- `New Script`：在网页中新建脚本。

### 训练入口

训练模板必须包含：

```text
run.sh
```

`run.sh` 是训练任务启动入口，平台会在任务启动时自动执行该脚本。

这意味着训练代码包至少需要保证：

- 根入口文件名严格为 `run.sh`。
- `run.sh` 能在平台容器中启动训练逻辑。
- 训练脚本通过平台环境变量读取数据和输出路径。

### 训练代码大小限制

训练代码区域显示总大小限制为：

```text
100 MB
```

因此训练上传包不应包含本地数据、大 checkpoint、论文 PDF、历史日志等无关大文件。

### 提交与运行

创建任务后点击 `Submit` 保存任务。

保存后的任务不会自动等价于训练完成，需要在任务列表中点击：

```text
Run
```

启动后实例状态会变为类似：

```text
Training Job Running
```

### 实例、输出和日志

训练任务列表中可以点击：

```text
Instances
```

进入实例页面后可以查看：

- `Output`：训练产物和 checkpoint。
- `Logs`：训练日志。
- `Stop`：终止正在运行的任务。

任务列表中的 `More` 菜单支持：

- `Copy`
- `Delete`
- `Edit`

### 发布模型

模型发布流程：

1. 从训练任务点击 `Instances`。
2. 点击实例页面中的 `Output`。
3. 选择要发布的 checkpoint。
4. 点击 `Publish`。
5. 填写 `Model Name` 和 `Model Description`。
6. 点击 `Submit`。

发布成功后，`Publish Status` 会自动切换为：

```text
Released
```

已发布模型可在左侧 `Model Management` 中查看和管理。

## 训练环境变量

平台会把训练所需目录通过环境变量传入容器。

| 变量名 | 含义 |
|---|---|
| `USER_CACHE_PATH` | 用户缓存目录，额度 20GB；训练和评估阶段都提供，可用于两阶段共享文件 |
| `TRAIN_DATA_PATH` | 训练数据目录 |
| `TRAIN_CKPT_PATH` | 模型 checkpoint 保存目录 |
| `TRAIN_TF_EVENTS_PATH` | TensorBoard event 文件目录 |

在 shell 脚本中读取环境变量：

```bash
${TRAIN_DATA_PATH}
```

在 Python 脚本中读取环境变量：

```python
import os

train_data_path = os.environ.get("TRAIN_DATA_PATH")
```

文档中不假设平台数据目录的内部结构；具体文件布局需要由平台实际数据或示例代码确认。

## 训练输出规范

### 模型输出

模型权重必须保存到：

```text
TRAIN_CKPT_PATH
```

迭代 checkpoint 文件必须放在以 `global_step` 开头的目录中，否则平台不会识别。

目录名要求：

- 必须以 `global_step` 为前缀。
- 目录名长度不能超过 300 个字符。
- 允许字符包括字母、数字、下划线、连字符、等号和点。

官方给出的目录名示例：

```text
global_step20.lr=0.001.layer=2.head=1.hidden=50.maxlen=200
```

### TensorBoard 指标

TensorBoard event 文件应写入：

```text
TRAIN_TF_EVENTS_PATH
```

平台只支持 scalar metrics。

PyTorch 示例：

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(os.environ.get("TRAIN_TF_EVENTS_PATH"))
```

## 评估任务规则

### 创建评估任务

评估任务需要先选择已经发布的模型：

```text
Select Model
```

然后上传推理代码：

- `Upload from Local`
- `New Script`

评估页面显示：

- `Evaluation Dataset`: `Platform Test Set`
- `Evaluation Method`: `Score`
- `Evaluation Resources`: `1`
- `Evaluation Docker Image`: `Default Docker Image`

### 推理入口

评估代码必须包含：

```text
infer.py
```

并且 `infer.py` 中必须包含无参数函数：

```python
def main():
    ...
```

要求：

- 文件名必须严格是 `infer.py`。
- `main()` 不能带任何参数。
- 缺少 `main()` 或 `main()` 带参数都会导致评估失败。

### 支持脚本

可以同时上传推理依赖脚本，例如：

- `dataset.py`
- `model.py`
- 自定义模块

所有上传的推理脚本会被放在：

```text
EVAL_INFER_PATH
```

推理代码总大小限制为：

```text
100 MB
```

### 评估提交次数

每个团队每天最多可以提交：

```text
3 个 evaluation tasks
```

失败和手动停止的任务不计入该次数。

官方文档使用的是 AOE 时间口径，即 Anywhere on Earth。

## 评估环境变量

平台会把评估所需目录通过环境变量传入容器。

| 变量名 | 含义 |
|---|---|
| `USER_CACHE_PATH` | 用户缓存目录，额度 20GB；训练和评估阶段都提供 |
| `MODEL_OUTPUT_PATH` | 已发布模型输出目录 |
| `EVAL_DATA_PATH` | 测试集目录 |
| `EVAL_RESULT_PATH` | 中间结果和 `predictions.json` 输出目录 |
| `EVAL_INFER_PATH` | 用户上传推理脚本所在目录 |

在 shell 脚本中读取环境变量：

```bash
${EVAL_DATA_PATH}
```

在 Python 脚本中读取环境变量：

```python
import os

eval_data_path = os.environ.get("EVAL_DATA_PATH")
```

## 评估输出规范

`infer.py` 的 `main()` 必须生成：

```text
predictions.json
```

并保存到：

```text
EVAL_RESULT_PATH
```

最终路径应为：

```text
EVAL_RESULT_PATH/predictions.json
```

### `predictions.json` 格式

JSON 顶层必须包含：

```text
predictions
```

`predictions` 是一个从 `user_id` 字符串到转化概率浮点数的映射：

```json
{
  "predictions": {
    "user_001": 0.8732,
    "user_002": 0.1245,
    "user_003": 0.5621
  }
}
```

字段要求：

- key 必须是测试集中的合法 `user_id`。
- value 必须是模型预测的转化概率。
- value 范围为 `0` 到 `1`。
- 缺失或额外的 `user_id` 都可能影响最终分数。

预测粒度按官方文档记录为：

```text
user_id -> conversion probability
```

当前不使用本地任务理解去改写该粒度。

## 评估状态流转

评估任务提交后会经历以下状态：

| 状态 | 含义 |
|---|---|
| `Pending` | 任务已提交，正在排队 |
| `Waiting for Inference Resources` | 等待推理算力资源 |
| `Inference Running` | 正在执行 `infer.py` |
| `Waiting for Evaluation Resources` | 推理完成，等待评分资源 |
| `Evaluation Running` | 平台正在给预测结果打分 |
| `Success` | 评估完成，可以查看分数 |
| `Failed` | 评估失败，需要查看日志 |

排错时可以按阶段区分：

- `Inference Running` 失败：通常优先检查 `infer.py`、路径、依赖、模型加载和输出文件。
- `Evaluation Running` 失败：通常优先检查 `predictions.json` 的格式、行数、key、概率值范围和缺失/多余 user。

## `prepare.sh`

评估阶段可以上传准备脚本：

```text
prepare.sh
```

要求：

- 文件名必须是 `prepare.sh`。
- 会在推理开始前自动执行。
- 执行环境是已经激活的 Conda 环境。
- 可以用于安装依赖或做其他准备。

官方模板形式：

```bash
#!/bin/bash

# This script will be executed before the inference logic starts.
# This script runs inside the activated conda environment.
# You can execute preparation commands here.
```

当前建议：

- 初版推理包尽量不依赖额外安装。
- 优先使用平台已安装的 `torch`、`numpy`、`pyarrow`、`pandas`、`scikit-learn`、`PyYAML` 等包。
- 只有确实缺包时再考虑使用 `prepare.sh`，避免网络、耗时和版本不稳定问题。

## 资源与运行环境

### 硬件资源

平台使用虚拟化 GPU 资源分区。一个资源分区规格约为：

| 资源 | 规格 |
|---|---|
| GPU 算力 | 单张 GPU 的 20% |
| GPU 显存 | 19GiB |
| CPU cores | 9 |
| 内存 | 55GiB |

因此，页面中的 `Training Resources = 1` 可以理解为申请 1 个这样的资源分区。

截图中 `Total 100 / Available 100` 表示当前可用资源额度或分区数量，不是代码大小或数据大小。

### 软件环境

平台系统和基础软件：

| 软件 | 版本 |
|---|---|
| OS | Ubuntu 22.04 |
| CUDA | 12.6 |
| cuDNN | 9.5.1 |
| cuBLAS | 12.6.3.3 |
| NCCL | 2.26.2+cuda12.6 |
| Conda | 26.1.1 |
| Python | 3.10.20 |

截图中能确认的关键 Python 包包括：

| 包 | 版本 |
|---|---|
| `torch` | 2.7.1+cu126 |
| `torchvision` | 0.22.1+cu126 |
| `torchaudio` | 2.7.1+cu126 |
| `pyarrow` | 23.0.1 |
| `numpy` | 2.2.5 |
| `pandas` | 2.3.3 |
| `scikit-learn` | 1.7.2 |
| `PyYAML` | 6.0.3 |
| `tensorboard` | 2.19.0 |
| `tqdm` | 4.67.3 |
| `transformers` | 4.35.0 |

这些依赖足够支撑 PyTorch、Parquet 读取、基础指标计算和 YAML 配置读取。

## 当前已知限制

- 训练代码上传大小限制为 `100MB`。
- 评估代码上传大小限制为 `100MB`。
- 评估每天最多 3 次有效提交。
- `run.sh` 是训练入口。
- `infer.py` 是评估入口。
- `infer.py` 必须有无参数 `main()`。
- checkpoint 必须位于 `TRAIN_CKPT_PATH` 下以 `global_step` 开头的目录。
- 评估输出必须是 `EVAL_RESULT_PATH/predictions.json`。

## 当前未确认项

以下内容当前不能硬猜，需要后续通过平台实测或更多官方说明确认：

- 官方最终 `Score` 的具体计算逻辑。
- 测试集在 `EVAL_DATA_PATH` 下的真实文件结构。
- 训练数据在 `TRAIN_DATA_PATH` 下是否始终包含固定文件名。
- `MODEL_OUTPUT_PATH` 在评估容器中的内部目录结构。
- 官方是否还提供单独的推理模板 `infer.py`。
- 如果测试集中同一个 `user_id` 出现多行，是否需要聚合，以及如何聚合。
- Final Round 的 `README.md` 技术报告细节，本阶段暂不展开。
