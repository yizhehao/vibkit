# VibKit Experiment Report

Total result entries: 15

## 1. Experiment Configuration

```yaml
models:
- name: svm
  params:
    kernel: rbf
    C: 1.0
- name: rf
  params:
    n_estimators: 50
    random_state: 42
- name: knn
  params:
    n_neighbors: 3
experiment:
  cv_folds: 3
  random_seed: 42
  split_modes:
  - segment
  - bearing
  - cross_load
```

## 2. Model Performance Comparison

| Model | Split Mode | Accuracy | Precision | Recall | F1 | Train Time (s) |
|-------|------------|----------|-----------|--------|----|----------------|
| knn | bearing | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.001 |
| knn | cross_load | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.001 |
| knn | segment | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.001 |
| rf | bearing | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.051 |
| rf | cross_load | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.052 |
| rf | segment | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.052 |
| svm | bearing | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.001 |
| svm | cross_load | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.001 |
| svm | segment | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.001 |

## 3. 评估协议对比 (Evaluation Protocol Comparison)

下表对比不同评估协议下的平均准确率。注意不同协议的严格程度不同：

| Model | segment (upper bound) | bearing (strict) | cross_load |
|-------|----------------------|------------------|-----------|
| knn | 1.0000 | 1.0000 | 1.0000 |
| rf | 1.0000 | 1.0000 | 1.0000 |
| svm | 1.0000 | 1.0000 | 1.0000 |

## 4. 泛化性分析 (Generalization Analysis)

跨工况泛化性分析比较同一工况内的准确率（segment，上界）与跨工况准确率（cross_load，下界）。准确率下降幅度越大，说明模型对工况变化越敏感。

| Model | Segment Acc | Cross-load Acc | Generalization Gap |
|-------|-------------|----------------|-------------------|
| knn | 1.0000 | 1.0000 | 0.0000 |
| rf | 1.0000 | 1.0000 | 0.0000 |
| svm | 1.0000 | 1.0000 | 0.0000 |

![Generalization Gap](figures/generalization_gap.png)

## 5. 数据泄露讨论 (Data Leakage Discussion)

在振动信号故障诊断实验中，**数据泄露 (data leakage)** 是导致模型性能被高估的常见陷阱。本框架提供四种评估协议，其数据泄露风险与评估严格度如下：

- **segment_split（分段划分）**：随机划分信号片段，但来自同一轴承/工况的相邻或重叠片段可能同时出现在训练集与测试集。这会导致信息泄露，准确率被显著高估，仅应作为**乐观上界**参考，不能作为模型真实泛化能力的依据。

- **bearing_split（轴承级划分）**：将同一轴承的所有片段放入同一个集合，彻底消除轴承内泄露。这是严格评估模式，反映模型对**未见轴承**的泛化能力，推荐作为主评估协议。

- **cross_load_split（跨工况划分）**：训练与测试使用不同负载（如不同 RPM），评估模型对**工况变化**的鲁棒性。准确率通常显著低于同工况评估。

- **cross_dataset_split（跨数据集划分）**：训练与测试使用不同数据集，评估最严格的跨域泛化能力。

**结论**：仅报告 segment_split 准确率会严重高估模型性能。研究者应至少同时报告 bearing_split 与 cross_load_split 结果，并分析泛化性差距，才能客观评估模型的工业部署价值。后续可通过域自适应 (domain adaptation) 与迁移学习 (transfer learning) 缩小泛化性差距。
