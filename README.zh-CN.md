# Refiner · 生成式推荐排序中的隐空间残差推理

[English](README.md) · [模型与注意力掩码](docs/method.md) · [数据与指标](docs/data.md)

多算一步，候选物品的分数会变化多少？这个 PyTorch 项目实现了论文 [Latent Residual Reasoning for Ranking in Generative Recommendation](https://arxiv.org/abs/2610.36890) 中的 Refiner 方法。模型冻结已训练的 SASRec 风格排序器，复用最近的历史状态，为每个候选单独计算分数修正量。同一请求中的候选共享用户历史，彼此的推理路径隔离。

## 项目内有什么

- **两阶段训练**。基础模型和 LoRA 适配器分开保存。示例冻结 28,449 个基础参数，训练 1,057 个新增参数。
- **逐步预测**。每个候选都输出完整分数轨迹。推理时可在多步修正之间复用注意力的键和值。
- **交互式注意力矩阵**。从模型实际使用的掩码生成本地页面，选中任一行即可查看该位置能读取哪些信息。
- **对照实验**。支持一步和两步推理、移除历史查询、关闭 LoRA、直接用 BCE 预测，逐任务统计 AUC、用户 GAUC 和 MSE。
- **数据入口**。提供人工请求、自定义多任务标签和 MovieLens 10M 本地转换工具。

## 在 CPU 上运行

使用 Python 3.11 或更高版本创建独立环境，在仓库根目录运行以下命令。

```bash
python -m pip install -e '.[dev]'
refiner demo runs/data
refiner pretrain runs/data configs/demo.json runs/base
refiner adapt runs/data runs/base/base.pt runs/full
refiner evaluate runs/data runs/base/base.pt runs/full/adapter.pt --cached
refiner predict runs/base/base.pt runs/full/adapter.pt examples/requests.jsonl --cached
```

[第一个请求](examples/requests.jsonl)包含四个历史物品和四个候选。一次 CPU 运行中，排在首位的是 `p02`。它的初始分数为 0.9025，两步修正量分别为 −0.0904 和 −0.0669，最终分数为 0.7452。`tasks.click.scores` 包含初始分数和每步结果，`changes` 记录相邻两步的分差。第二个请求演示空历史预测。

**最终分数用于排序。** 基础模型使用 sigmoid，累加的残差没有范围限制，结果可能超出 [0, 1]。负采样也会改变正负样本比例，因此不能直接将结果解释为线上点击概率。

## 查看注意力掩码和缓存

```bash
python examples/inspect_mask.py runs/mask.html
python examples/score.py runs/base/base.pt runs/full/adapter.pt
```

在浏览器中打开本地文件 `runs/mask.html`，点击候选 A 的第二步推理位置 A2。它能读取 A 和 A1，无法读取 B 和 B1。[检查点示例](examples/score.py) 会对比缓存推理与完整计算的输出。下面用一个新模型验证反向传播。

```python
import torch
from refiner import Ranker, Refiner, Settings, Shape, refinement_loss

base = Ranker(Shape(items=60, categories=8))
model = Refiner(base, Settings(steps=2, queries=2))
history = torch.tensor([[[2, 2], [3, 2], [5, 3]]])
candidates = torch.tensor([[[8, 4], [11, 3]]])
trace = model(history, candidates)
loss = refinement_loss(trace, torch.tensor([[[0.0], [1.0]]]))
loss.backward()
print(trace.scores.shape)  # [3, 1, 2, 1]
```

四个维度依次代表含初始分数的步数、批次、候选数和任务数。命令行流程会先训练基础模型，再训练适配器。多任务标签、变长候选、编号和补齐规则见[数据说明](docs/data.md)。

## 示例中哪些结果发生了变化

固定随机种子 2026，生成人工数据，共 120 个用户和 60 个物品。每个用户的 30 次请求按时间顺序分成 24 次训练、3 次验证和 3 次测试。每次请求包含一个正样本和一个采样负例。所有实验使用同一基础模型和相同的 720 条测试曝光。

| 方案 | AUC | GAUC | MSE |
| --- | ---: | ---: | ---: |
| 冻结的基础模型 | 0.8888 | 0.8769 | 0.1205 |
| Refiner 两步修正 | 0.8944 | 0.8898 | 0.1126 |
| Refiner 单独训练一步 | 0.8954 | 0.8907 | 0.1112 |
| 移除历史查询 | 0.8946 | 0.8898 | 0.1125 |
| 关闭 LoRA | 0.8935 | 0.8917 | 0.1132 |
| BCE 直接预测 | 0.8984 | 0.9093 | 0.1092 |

本次人工数据上，BCE 直接预测得分最高，单独训练的一步修正模型在 AUC 上也略高于两步修正模型。单个随机种子的 CPU 结果仅反映示例配置，无法据此推断线上收益。论文基准数据集的指标仍待验证。

```bash
refiner adapt runs/data runs/base/base.pt runs/no-hq --queries 0
refiner adapt runs/data runs/base/base.pt runs/no-lora --rank 0
refiner adapt runs/data runs/base/base.pt runs/direct --direct
refiner adapt runs/data runs/base/base.pt runs/one --steps 1
refiner evaluate runs/data runs/base/base.pt runs/direct/adapter.pt --cached
```

## 代码阅读顺序

1. [数据构造](src/refiner/data.py) 按用户组织请求，仅从训练曝光中建立词表。
2. [注意力掩码](src/refiner/masking.py) 实现历史因果约束、历史查询和候选路径隔离。
3. [模型实现](src/refiner/model.py) 从冻结模型的初始分数开始，逐步修正并计算累积得分的均方误差。
4. [训练与评估](src/refiner/pipeline.py) 管理配对检查点，调用[指标实现](src/refiner/metrics.py) 处理同分和单类别用户。
5. 运行 `python -m pytest -q` 验证候选独立性、梯度隔离、缓存一致性和数据边界。

[方法说明](docs/method.md) 记录 SASRec 排序骨干和相关工程选择。[MovieLens 指南](docs/data.md) 提供数据转换方式与使用条款。工业 MTGR 系统和在线实验尚未验证。

## 论文

Haihan Shi 等，[Latent Residual Reasoning for Ranking in Generative Recommendation](https://arxiv.org/abs/2610.36890)，2026。[全文](https://arxiv.org/html/2610.36890v1) · [MIT 许可](LICENSE)
