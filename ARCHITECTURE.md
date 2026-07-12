# VibKit 架构设计

## 概述

VibKit 是面向工业旋转机械（轴承、齿轮箱等）振动信号分析与故障诊断的 Python 工具包。本文档描述 VibKit v0.5 的顶层架构、子包职责、模块依赖关系、典型数据流、评估协议、可解释性与 Web 仪表板设计、架构决策记录（ADR）以及扩展机制，旨在帮助贡献者快速理解项目结构并参与开发。

架构设计的核心目标是：让研究者能够用最少的胶水代码完成从原始振动数据到故障诊断结果的完整 pipeline，同时保持各模块独立可测、易于扩展。v0.3 在 v0.2 的数据加载与信号处理能力之上，引入特征工程（`vibkit.features`）、诊断模型（`vibkit.models`）、防数据泄露分割（`vibkit.data.splitter`）与实验框架（`vibkit.experiments`）四个子包，将工具链从「特征提取」延伸至「模型训练 + 严谨评估 + 可复现报告」。v0.4 进一步引入可解释性子包（`vibkit.interpret`）与 Web 诊断仪表板（`vibkit.web`），补齐频谱/SHAP 可视化、故障特征频率映射与交互式诊断能力。v0.5 聚焦工程化完善与发布准备：新增 `vibkit.cli` 顶层命令行入口（`vibkit --version` / `vibkit info` / `vibkit web`）、Docker 多阶段构建、CI/CD 升级（Python 3.10–3.12 矩阵 + ruff format + Codecov）、Sphinx API 文档与 GitHub Pages 部署、pre-commit hooks、numba JIT 可选加速、`predict_batch(X)` 批量预测、Web 后台异步任务，以及本文件新增的 ADR 章节，为正式发布（v1.0）奠定基础。

## 设计原则

1. **模块化（Modularity）**：`data`、`signal`、`features`、`models`、`experiments`、`interpret`、`web`、`utils` 八个子包边界清晰、职责单一，可独立导入使用，避免不必要的相互依赖。用户即使只使用信号处理能力，也无需引入数据加载、机器学习或 Web 相关的依赖。`interpret` 与 `web` 为 v0.4 新增子包，均通过可选依赖懒加载，缺失时不阻塞核心包导入。
2. **可扩展（Extensibility）**：通过抽象基类与注册机制，新增数据集 loader、信号处理算法、特征选择策略或诊断模型只需实现少量接口，无需修改既有代码。`BaseDataset` 定义了 5 个抽象方法供新数据集接入；`BaseModel` 定义了 6 个抽象方法（`train` / `predict` / `evaluate` / `save` / `load` / `get_params`）并通过 `MODEL_REGISTRY` 注册表对外暴露 `get_model(name)` 工厂接口。
3. **学术严谨（Academic Rigor / 防数据泄露）**：旋转机械故障诊断研究中，分段级随机分割（segment-level random split）常因同一轴承的相邻/重叠分段同时进入训练/测试集而导致数据泄露，给出过于乐观的性能估计。VibKit 将「防数据泄露（anti-data-leakage）」作为核心设计原则，在 `vibkit.data.splitter` 中提供四种显式标注泄露风险的分割协议，并在 `ExperimentRunner` 中默认鼓励使用 `bearing_split` / `cross_load_split` / `cross_dataset_split` 等无泄露协议，便于研究者在论文中严谨报告模型性能上界与下界、泛化差距与跨域迁移能力。
4. **可复现（Reproducibility）**：通过 `Config` 类集中管理采样率、随机种子、输出目录等运行参数，支持从 YAML 加载与序列化；`ExperimentRunner` 进一步将数据集、预处理、特征提取、模型超参与分割协议统一收敛到一份 YAML 配置中，配合 `logger` 完整记录运行上下文，确保实验结果可追溯、可复现。
5. **研究友好（Research-Friendly）**：API 命名贴近领域术语（如 `envelope_spectrum`、`wavelet_decompose`、`bearing_split`、`get_model`、`compute_fault_frequency`），函数返回 NumPy 数组与 Pandas DataFrame 等标准数据结构，便于在 Jupyter 中交互探索与二次加工，降低研究者的认知负担。可选依赖（`torch`、`xgboost`、`flask`、`shap`）通过懒加载与优雅降级机制处理，缺失时给出明确安装提示而不阻塞核心包导入。

## 子包总览

| 子包 | 职责 | 引入版本 |
|------|------|----------|
| `vibkit.data` | 数据加载与统一接口（`BaseDataset` + 4 个 Loader + 合成数据生成） | v0.2 |
| `vibkit.data.splitter` | 防数据泄露分割协议（segment / bearing / cross_load / cross_dataset） | v0.3 |
| `vibkit.signal` | 信号处理（17 个函数：预处理 + 频域 + 时频 + 统计特征） | v0.2 |
| `vibkit.features` | 特征工程：时域/频域特征提取 + 特征选择（SelectKBest / RFECV / 相关性分析） | v0.3 |
| `vibkit.models` | 诊断模型：`BaseModel` ABC + 传统 ML（SVM/RF/KNN/XGBoost）+ 深度学习（1D-CNN / LSTM-Attention）+ `MODEL_REGISTRY` 注册表 | v0.3 |
| `vibkit.experiments` | 实验框架：YAML 驱动 `ExperimentRunner` + 报告生成 + 跨协议泛化差距分析 | v0.3 |
| `vibkit.interpret` | 可解释性：频谱/时频可视化（6 函数）+ SHAP 模型归因（4 函数）+ 轴承故障特征频率映射（3 函数） | v0.4 |
| `vibkit.web` | Web 诊断仪表板：Flask 工厂模式应用 + 7 个路由 + `DiagnosisService` 框架无关诊断 pipeline（可选依赖） | v0.4 |
| `vibkit.cli` | CLI 入口：`vibkit --version` / `vibkit info` / `vibkit web`，顶层命令行工具，可调用任意子包 | v0.5 |
| `vibkit.utils` | 配置（`Config`）、日志（`get_logger`）、评估指标（`metrics`） | v0.2 |

## 模块依赖关系图

下图展示 VibKit 各子包之间的分层依赖关系。箭头方向表示「依赖于」：上层模块调用下层模块提供的接口；同层模块之间尽量解耦，可独立导入使用。

```
   ┌──────────────────────────────────────────────────────────────┐
   │  vibkit.cli  (CLI 入口, 可调用任意子包) [v0.5]                  │  ← 顶层入口
   │  cli.py: --version / info / web                              │
   └──────────────────────────┬───────────────────────────────────┘
                              │ 分发: web 子命令→create_app; info→打印环境
   ┌──────────────────────────┴───────────────────────────────────┐
   │  vibkit.web  (Web 诊断仪表板, 可选) [v0.4]                     │  ← 顶层展示层
   │  app.py / diagnose.py / templates / static                   │
   └──────────────────────────┬───────────────────────────────────┘
                              │ 编排: interpret 可视化 + features/models 诊断
   ┌──────────────────────────┴───────────────────────────────────┐
   │                User Code / Notebooks                          │
   └──────────────────────────┬───────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│ vibkit.experiments│ │ vibkit.interpret │ │ vibkit.web       │
│  (实验编排层)      │ │  (可解释性层)     │ │  (展示层, 见上)   │
│  [v0.3]           │ │  [v0.4]          │ └──────────────────┘
│ ┌──────────────┐ │ │ ┌──────────────┐ │
│ │  runner      │ │ │ │  spectrum    │ │
│ │  report      │ │ │ │shap_explainer│ │
│ │cross_analysis│ │ │ │  fault_map   │ │
│ └──────────────┘ │ │ └──────────────┘ │
└──────┬───────────┘ └────────┬─────────┘
       │                      │
       │         ┌────────────┘ (interpret 复用 signal 的
       │         │              fft/envelope_spectrum/wavelet/
       │         │              emd/stft; 可选依赖 models 做 SHAP)
       │         ▼
       │  ┌──────────────────┐   ┌──────────────────┐
       │  │  vibkit.models   │   │  vibkit.utils    │
       │  │  (诊断模型层)     │   │ (基础设施层)      │
       │  │  [v0.3]          │   │ ┌──────────────┐ │
       │  │ ┌──────────────┐ │   │ │  config      │ │
       │  │ │   base       │ │   │ │  logger      │ │
       │  │ │traditional   │ │   │ │  metrics     │ │
       │  │ │ cnn / lstm   │ │   │ └──────────────┘ │
       │  │ └──────────────┘ │   └──────────────────┘
       │  └────────┬─────────┘
       │           │
       │           ▼
       │  ┌──────────────────┐
       │  │ vibkit.features  │
       │  │  (特征工程层)     │
       │  │  [v0.3]          │
       │  │ ┌──────────────┐ │
       │  │ │time_features │ │
       │  │ │freq_features │ │
       │  │ │   selector   │ │
       │  │ └──────────────┘ │
       │  └────────┬─────────┘
       │           │
       │           ▼
       │  ┌──────────────────┐
       │  │  vibkit.signal   │
       │  │  (信号处理层)     │
       │  │ ┌──────────────┐ │
       │  │ │ preprocess   │ │
       │  │ │ freq_domain  │ │
       │  │ │ time_freq    │ │
       │  │ │   stats      │ │
       │  │ └──────────────┘ │
       │  └──────────────────┘
       │
       ▼
┌─────────────────────┐                ┌──────────────────────────┐
│  vibkit.data        │                │   第三方依赖               │
│  (数据加载层)        │                │ numpy / scipy / pandas    │
│ ┌─────────────────┐ │                │ scikit-learn / matplotlib │
│ │  BaseDataset    │ │                │ torch (可选) / xgboost    │
│ │  cwru/phm/...   │ │                │ flask (可选) [v0.4]       │
│ │  splitter        │ │                │ shap (可选) [v0.4]        │
│ └─────────────────┘ │                │ numba (可选) [v0.5]       │
└─────────────────────┘                └──────────────────────────┘
```

**分层与依赖原则：**

- **自底向上的分层**：`data` → `signal` → `features` → `models`，每层只依赖其下层，不反向依赖。`utils` 是横切关注点，被所有层共享。
- **`vibkit.experiments` 是实验编排者**：`runner` 同时调用 `data.splitter`（生成训练/测试分割）、`features`（提取特征）与 `models`（通过 `get_model` 获取模型实例）；`runner` 完成实验后调用 `report` 生成 Markdown + CSV 报告，并调用 `cross_analysis` 计算不同分割协议间的泛化差距。
- **`vibkit.interpret` 依赖 `signal`、可选依赖 `models`（v0.4 新增）**：`spectrum.py` 复用 `vibkit.signal` 的 `fft` / `envelope_spectrum` / `wavelet_decompose` / `emd` / `stft` 完成底层谱计算，自身只负责可视化封装；`shap_explainer.py` 接收 `vibkit.models` 训练好的模型实例做 SHAP 归因（依赖为可选，仅在使用归因功能时需要）；`fault_map.py` 仅依赖 numpy 做几何频率计算，无下游耦合。
- **`vibkit.web` 是顶层展示层，编排多个下层子包（v0.4 新增）**：`app.py` 通过 `DiagnosisService`（位于 `diagnose.py`）调用 `vibkit.features`（特征提取）、`vibkit.models`（可选，诊断模型）与 `vibkit.interpret.spectrum`（可视化）完成端到端诊断；`web` 不直接依赖 `signal`，而是经由 `interpret` 与 `features` 间接复用。`web` 是整个工具链的最顶层，仅由用户/浏览器驱动，不被任何子包反向依赖。
- **`vibkit.cli` 是顶层命令行入口（v0.5 新增）**：`cli.py` 通过 `argparse` 提供 `--version` / `info` / `web` 三个子命令，仅做参数解析与子包分发——`vibkit info` 通过 `importlib.util.find_spec` 探测可选依赖（flask / shap / torch / xgboost / numba / pywt / sphinx）并打印环境信息；`vibkit web` 委托给 `vibkit.web.app.create_app()`。`cli` 不持有任何业务逻辑，可视为「能调用任意子包的最薄入口」，通过 `pyproject.toml` 的 `[project.scripts]` 注册为 `vibkit` 可执行命令。`cli` 不被任何子包反向依赖。
- **`vibkit.models` 与 `vibkit.features` 解耦**：模型层只接收 `X`（特征矩阵或信号数组）与 `y`（标签），不强制依赖 `features` 子包；用户可自由使用任意特征工程管线（包括第三方库）再喂给模型。
- **可选依赖隔离**：`torch`（CNN/LSTM）与 `xgboost` 通过 `vibkit/models/__init__.py` 的懒加载工厂函数隔离，仅在显式调用 `get_model("cnn")` 等时才触发导入；`flask` 与 `shap` 同样通过模块级 try/except 守卫，缺失时抛出带安装提示的 `ImportError`，不影响核心包导入与其他功能使用。v0.5 新增的 `numba`（JIT 加速）同样采用懒加载，未安装时回退纯 numpy 实现（详见 [ADR-005](#adr-005-numba-懒加载与纯-numpy-回退)）。
- **顶层 `vibkit/__init__.py`** 仅做便捷再导出（`data`、`signal`、`features`、`models`、`experiments`、`interpret`、`utils`、`__version__`），不引入额外耦合。

## 数据流设计

VibKit 的端到端 pipeline 从原始振动数据出发，经过加载、预处理、特征提取、模型训练与防泄露评估，最终输出诊断结果与实验报告。下图展示完整的数据流：

```
┌──────────────┐
│  原始数据     │  CWRU / PHM / IMS / XJTU-SY 原始文件
│  (.mat/.csv)  │  或 generate_synthetic 合成数据
└──────┬───────┘
       │
       ▼
┌──────────────────────────────┐
│  vibkit.data (加载层)         │
│  BaseDataset.load()          │  → 标准化 DataFrame
│  BaseDataset.get_sample(idx) │  → {signal, meta} 字典
└──────┬───────────────────────┘
       │  signal: np.ndarray, meta: {fs, label, bearing_id, load_id, ...}
       ▼
┌──────────────────────────────┐
│  vibkit.signal.preprocess    │  去趋势 / 去噪 / 归一化 / 重采样 / 分段
│  (预处理层)                   │
└──────┬───────────────────────┘
       │  cleaned signal: np.ndarray
       ▼
┌──────────────────────────────────────────────────────┐
│       vibkit.features (特征工程层)        [v0.3]      │
│  ┌──────────────┐  ┌──────────────┐                  │
│  │ time_features│  │ freq_features│  → 20 维特征向量   │
│  │  (12 维)     │  │  (8 维)      │                   │
│  └──────┬───────┘  └──────┬───────┘                  │
│         └────────┬────────┘                          │
│                  ▼                                    │
│         ┌──────────────┐  SelectKBest / RFECV / 相关性 │
│         │   selector   │  → 降维后的特征子集            │
│         └──────┬───────┘                              │
└────────────────┼─────────────────────────────────────┘
                 │  特征矩阵 X (n_samples, n_features)
                 ▼
┌──────────────────────────────────────────────────────┐
│       vibkit.data.splitter (防泄露分割层) [v0.3]      │
│  segment_split / bearing_split /                     │
│  cross_load_split / cross_dataset_split              │
│  → SplitResult(X_train, X_test, y_train, y_test,     │
│                metadata{mode, leakage_risk, ...})     │
└──────┬───────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────┐
│            vibkit.models (诊断模型层)      [v0.3]      │
│  get_model(name) → BaseModel 实例                     │
│  ┌────────────────┐  ┌────────────────┐              │
│  │ SVM/RF/KNN/XGB │  │  1D-CNN / LSTM │              │
│  │ (sklearn)      │  │  (PyTorch, 可选)│              │
│  └────────┬───────┘  └────────┬───────┘              │
│           └────────┬──────────┘                       │
│            model.train(X_train, y_train)              │
│            y_pred = model.predict(X_test)             │
└──────┬───────────────────────────────────────────────┘
       │  y_pred + metrics dict
       ▼
┌──────────────────────────────────────────────────────┐
│       vibkit.experiments (实验编排层)      [v0.3]      │
│  ExperimentRunner.run() → ExperimentResults           │
│    ├─ report.generate_report()  → Markdown + CSV      │
│    └─ cross_analysis             → 泛化差距分析        │
│       (analyze_load_transfer / analyze_dataset_       │
│        transfer / plot_generalization_gap)            │
└──────────────────────────────────────────────────────┘
```

**典型 pipeline 伪代码（v0.3 完整流程）：**

```python
from vibkit.data.cwru import CWRULoader
from vibkit.data.splitter import bearing_split
from vibkit.features import extract_all_features, select_k_best
from vibkit.models import get_model
from vibkit.utils.config import Config
from vibkit.utils.logger import get_logger
from vibkit.utils import metrics
import numpy as np

# 1. 配置与日志（保证可复现）
config = Config.from_yaml("config.yaml")
logger = get_logger("pipeline", level=config.log_level)

# 2. 数据加载
loader = CWRULoader(root=config.data_root, sampling_rate=config.sample_rate)
df = loader.load()
logger.info("加载样本数: %d", len(df))

# 3. 逐样本提取 20 维特征
X = np.array([list(extract_all_features(s, fs=config.sample_rate).values())
              for s in df["signal"]])
y = df["label"].to_numpy()

# 4. 特征选择（可选）
X_selected, selected_idx = select_k_best(X, y, k=15)

# 5. 防数据泄露分割：轴承级 holdout
res = bearing_split(
    X_selected, y,
    bearing_ids=df["bearing_id"].to_numpy(),
)

# 6. 训练 + 评估（统一接口，可一行切换模型）
model = get_model("svm", kernel="rbf", C=1.0)
model.train(res.X_train, res.y_train)
result = model.evaluate(res.X_test, res.y_test)
print("Accuracy:", result["accuracy"])
print("Leakage risk:", res.metadata["leakage_risk"])

# 7. 批量对比多模型 + 多分割协议可改用 ExperimentRunner（见 examples/03）
```

## 各子包职责详解

### `vibkit.data` — 数据加载与统一接口

负责从本地或远程数据源加载原始振动数据，并将其转化为统一的 `(signal, meta)` 结构，屏蔽不同数据集的文件格式与采样约定差异。

**核心抽象基类：`BaseDataset`**

`vibkit/data/base.py` 定义了所有数据集 loader 的统一接口，包含以下 5 个抽象方法：

| 方法 | 说明 |
|------|------|
| `load()` | 加载原始数据，返回标准化 `pandas.DataFrame`，包含信号、采样率、标签等字段 |
| `list_samples()` | 列出数据集中所有可用样本的标识（工况、故障类型、文件名等） |
| `get_sample(idx)` | 按索引获取单个样本，返回 `{"signal": np.ndarray, "meta": dict}` 字典 |
| `get_meta(idx)` | 返回单条记录的元信息（采样率、通道、标签、转速、轴承几何参数等） |
| `info()` | 返回数据集整体元信息（名称、根目录、样本数、采样率等） |

子类通过继承 `BaseDataset` 并实现上述方法接入新数据集。所有 loader 在 `__init__` 中接收 `root`（数据集根目录）与数据集特定的参数（如 `sampling_rate`、`run_id`、`condition`）。

**内置 Loader：**

| 文件 | 类 | 数据集 | 关键参数 |
|------|----|--------|----------|
| `cwru.py` | `CWRULoader` | 凯斯西储大学轴承数据集（CWRU） | `sampling_rate`（12k/48k） |
| `phm.py` | `PHMLoader` | PHM 数据挑战齿轮箱数据集 | — |
| `ims.py` | `IMSLoader` | 辛辛那提大学 IMS 轴承全寿命数据集 | `run_id`（1/2/3） |
| `xjtu.py` | `XJTULoader` | 西安交大 XJTU-SY 轴承全寿命数据集 | `condition`（1–15） |

**合成数据生成设计：**

每个 Loader 可选实现 `generate_synthetic()` 方法，用于生成含已知故障特征频率的模拟振动信号。其设计要点：

- 基于轴承几何参数（滚珠直径、节径、滚珠数、接触角）与转速计算 BPFO/BPFI/BSF/FTF 四类故障特征频率；
- 在基频正弦信号上叠加故障频率及其谐波成分，并注入可调强度的随机噪声；
- 返回与真实数据集相同结构的 `(signal, meta)`，便于在缺乏真实数据时进行算法验证、单元测试与基准对比；
- 通过固定随机种子保证合成数据的可复现性，便于回归测试。

### `vibkit.data.splitter` — 防数据泄露分割（v0.3 新增）

提供四种分割协议，每种协议在 `SplitResult.metadata` 中显式标注 `mode`、`leakage_risk` 与 `evaluation_meaning`，便于在论文实验中严谨报告。详见下文 [评估协议](#评估协议) 章节。

### `vibkit.signal` — 信号处理

按分析维度划分为四个模块，共 17 个函数，覆盖从原始信号到分析特征的全流程。所有函数遵循「输入 NumPy 数组 + 采样率，输出数组或 `(freq, value)` 元组」的签名约定。

**`preprocess.py` — 预处理（5 个函数）**

| 函数 | 职责 |
|------|------|
| `resample(signal, fs_original, fs_target)` | 基于 scipy 信号重采样，支持升采样与降采样 |
| `remove_trend(signal, method)` | 去除直流分量与低频漂移，支持 `linear`/`constant` 方法 |
| `denoise(signal, method)` | 信号去噪，支持小波阈值、中值滤波、Savitzky-Golay 等方法 |
| `normalize(signal, method)` | 幅值归一化，支持 `zscore`/`minmax`/`maxabs` 方法 |
| `segment(signal, window_size, overlap)` | 滑窗分段，将长信号切分为等长片段，便于逐段分析 |

**`freq_domain.py` — 频域分析（5 个函数）**

| 函数 | 职责 |
|------|------|
| `fft(signal, fs)` | 单边 FFT 幅值谱，返回 `(freqs, magnitude)` |
| `power_spectrum(signal, fs)` | 功率谱（Welch 法），返回 `(freqs, psd)` |
| `envelope_spectrum(signal, fs)` | 包络谱：Hilbert 变换解调后做 FFT，用于提取轴承故障特征频率 |
| `cepstrum(signal)` | 倒频谱：检测信号中的周期性冲击成分，适用于齿轮箱边带分析 |
| `order_spectrum(signal, fs, shaft_rpm)` | 阶次谱：将频率轴转换为阶次轴，适用于变速工况下的旋转机械分析 |

**`time_freq.py` — 时频分析（5 个函数）**

| 函数 | 职责 |
|------|------|
| `stft(signal, fs, nperseg, noverlap)` | 短时傅里叶变换，返回 `(frequencies, times, Zxx)` 复数时频矩阵 |
| `wavelet_decompose(signal, wavelet, level)` | 离散小波分解（MRA），返回各层近似与细节系数 |
| `wavelet_packet(signal, wavelet, level)` | 小波包分解，提供比 DWT 更细的频带划分 |
| `emd(signal, max_imf)` | 经验模态分解，自适应分解为多个本征模态函数（IMF） |
| `vmd(signal, alpha, k)` | 变分模态分解，较 EMD 更稳健，可指定模态数与带宽约束 |

**`stats.py` — 统计特征（2 个函数，共 20 维特征）**

| 函数 | 职责 |
|------|------|
| `time_domain_features(signal)` | 计算时域 12 维特征：均值、方差、RMS、峰值、峭度、偏度、裕度因子、波形因子、脉冲因子、峰值因子、余弦相似度、能量 |
| `frequency_domain_features(magnitude, freqs)` | 计算频域 8 维特征：频率重心、频率方差、频率均方根、频率峰值、频率偏度、频率峭度、谱熵、能量比 |

两个函数均返回字典（特征名 → 数值），便于直接拼接为 Pandas DataFrame 用于下游机器学习。

### `vibkit.features` — 特征工程（v0.3 新增）

在 `vibkit.signal.stats` 的 20 维统计特征之上，提供更工程化的特征提取与选择接口，便于构建可复现的特征工程管线。

**`time_features.py` — 时域特征（12 维）**：`extract_time_features(signal)` 返回 `TimeFeatures` dataclass，包含 `mean` / `variance` / `rms` / `peak` / `peak_to_peak` / `kurtosis` / `skewness` / `crest_factor` / `impulse_factor` / `margin_factor` / `shape_factor` / `clearance_factor` 共 12 个时域特征。

**`freq_features.py` — 频域特征（8 维）**：`extract_freq_features(signal, fs)` 返回 `FreqFeatures` dataclass，包含 `frequency_center` / `frequency_variance` / `rms_frequency` / `rvf` / `fc` / `msf` / `vf` / `rmsf` 共 8 个频域特征。

**统一入口 `extract_all_features(signal, fs)`**：一次性返回 20 维特征的字典，键名与上述 dataclass 字段一致。

**`selector.py` — 特征选择（3 种策略）**：

| 函数 | 策略 | 说明 |
|------|------|------|
| `select_k_best(X, y, k)` | SelectKBest | 基于 ANOVA F 检验等统计量选择 top-k 特征 |
| `recursive_feature_elimination(X, y, ...)` | RFECV | 基于交叉验证的递归特征消除，自动确定最优特征数 |
| `feature_correlation(X, threshold)` | 相关性分析 | 计算特征间 Pearson 相关系数矩阵，剔除高度相关的冗余特征 |

此外提供 `plot_feature_importance` 用于特征重要性可视化。

### `vibkit.models` — 诊断模型（v0.3 新增）

提供统一的诊断模型抽象与实现，覆盖传统机器学习与深度学习两类基线。

**核心抽象基类：`BaseModel`**

`vibkit/models/base.py` 定义所有诊断模型的统一接口，包含 6 个抽象方法：

| 方法 | 说明 |
|------|------|
| `train(X_train, y_train)` | 在训练集上训练模型 |
| `predict(X_test)` | 返回预测标签 |
| `evaluate(X_test, y_test)` | 返回含 `accuracy` / `precision` / `recall` / `f1` 的指标字典 |
| `save(path)` | 将模型持久化到文件 |
| `load(path)` | 从文件加载模型参数 |
| `get_params()` | 返回模型超参数字典 |

**内置模型：**

| 文件 | 类 | 类型 | 后端 | 可选依赖 |
|------|----|------|------|----------|
| `traditional.py` | `SVMClassifier` | 传统 ML | scikit-learn | — |
| `traditional.py` | `RFClassifier` | 传统 ML | scikit-learn | — |
| `traditional.py` | `KNNClassifier` | 传统 ML | scikit-learn | — |
| `traditional.py` | `XGBoostClassifier` | 传统 ML | xgboost | `xgboost>=1.7` |
| `cnn.py` | `CNNClassifier` | 深度学习 | PyTorch | `torch>=2.0` |
| `lstm.py` | `LSTMClassifier` | 深度学习 | PyTorch | `torch>=2.0` |

`CNNClassifier` 为 1D 卷积网络，适合原始信号端到端诊断；`LSTMClassifier` 为带 Attention 机制的 LSTM，适合捕捉时序长程依赖。两者均支持 GPU 加速（自动检测 CUDA）。

**模型注册表与工厂函数：**

`vibkit/models/__init__.py` 维护 `MODEL_REGISTRY` 字典（名称 → 类或懒加载工厂），并提供统一工厂函数：

```python
from vibkit.models import get_model

model = get_model("svm", kernel="rbf", C=1.0)   # 传统 ML
model = get_model("cnn", epochs=50, lr=1e-3)    # 深度学习（需安装 [ml]）
```

可选依赖模型（XGBoost / CNN / LSTM）通过懒加载工厂函数注册，仅在显式调用时触发导入；缺失依赖时抛出带安装提示的 `ImportError`，不影响核心包与其他模型使用。

### `vibkit.experiments` — 实验框架（v0.3 新增）

提供 YAML 配置驱动的批量实验编排能力，支持多模型 × 多分割协议的横向对比与自动报告生成。

**`runner.py` — `ExperimentRunner`**：

- 输入：一份 YAML 配置（模板见 `config_template.yaml`），包含 `dataset` / `preprocessing` / `feature_extraction` / `models` / `experiment`（含 `cv_folds`、`split_modes`、`random_seed`、`output_dir`）等字段；
- 流程：按配置依次执行特征提取 → 分割 → k 折 CV → 模型训练与评估，收集每个 (model, split_mode, fold) 组合的 `ModelResult`；
- 输出：`ExperimentResults` 对象，可序列化为 JSON，并可通过 `report.generate_report` 生成 Markdown + CSV 报告。

**`report.py` — 报告生成**：将 `ExperimentResults` 转换为可读的 Markdown 报告（含模型对比表、按分割协议分组的性能矩阵）与 CSV 明细，便于直接粘贴到论文或 README。

**`cross_analysis.py` — 泛化差距分析**：

| 函数 | 说明 |
|------|------|
| `analyze_load_transfer(results)` | 对比 `cross_load_split` 与 `segment_split` / `bearing_split` 的性能差，量化跨工况泛化差距 |
| `analyze_dataset_transfer(results)` | 对比 `cross_dataset_split` 与同数据集分割的性能差，量化跨域迁移差距 |
| `plot_generalization_gap(results, path)` | 绘制泛化差距柱状图并保存 |

### `vibkit.utils` — 配置、日志与评估

**`config.py` — `Config` 类**：基于 `dataclass` 的全局配置管理，集中管理 `random_seed`、`sample_rate`、`data_root`、`log_level`、`output_dir` 等运行参数。支持 `from_dict()` / `to_dict()` 与 YAML 文件互转，保证实验参数可序列化、可复现。

**`logger.py` — `get_logger()` 函数**：返回标准化的 `logging.Logger`，统一日志格式（`[时间][模块][级别] 消息`），支持控制台彩色输出与可选文件输出。若同名 logger 已配置过 handler 则直接返回，避免重复添加。

**`metrics.py` — 评估指标**：分类任务常用指标，包含：

| 函数 | 说明 |
|------|------|
| `accuracy(y_true, y_pred)` | 分类准确率 |
| `precision_recall_f1(y_true, y_pred, average)` | 一次性返回精确率、召回率与 F1 分数，支持 `binary`/`micro`/`macro`/`weighted` 平均 |
| `confusion_matrix(y_true, y_pred)` | 混淆矩阵 |
| `classification_report(y_true, y_pred)` | 多分类详细报告（含每个类的 P/R/F1 与支持数） |

## 评估协议

旋转机械故障诊断研究中，数据分割方式直接决定性能估计的可信度。VibKit 在 `vibkit.data.splitter` 中提供四种分割协议，按严格程度从低到高排列，每种协议在 `SplitResult.metadata` 中显式标注 `leakage_risk` 与 `evaluation_meaning`，便于研究者在论文中严谨报告模型性能上界、下界与泛化能力。

### 1. `segment_split` — 分段级随机分割（乐观上界）

**语义**：将所有信号分段（segment）打乱后随机划分为训练/测试集。

**泄露风险**：**高**。在滑窗分段 pipeline 中，同一轴承的相邻或重叠分段高度相关，可能同时进入训练集与测试集，导致模型「见过」测试样本的近似副本，给出**过于乐观**的性能估计。

**学术含义**：仅作为**性能上界参考**，衡量模型在「最理想、无分布偏移」条件下的可达精度。**不应**作为论文主结果报告；若报告，必须显式标注为「segment-level split (upper bound)」并说明泄露风险。

**适用场景**：算法可行性验证、快速原型对比、教学演示。

### 2. `bearing_split` — 轴承级 holdout（严格评估）

**语义**：以轴承为最小划分单元，同一轴承的所有分段只进入训练集或测试集之一。

**泄露风险**：**无**（轴承级隔离）。测试集中的轴承在训练阶段完全未见，评估的是模型对**未见轴承**的诊断能力。

**学术含义**：**严格、现实**的性能估计，是论文推荐的默认评估协议。它反映模型在同数据集、同工况下对未见样本的泛化能力，是绝大多数轴承故障诊断论文应报告的主结果。

**适用场景**：论文主实验、模型选型、超参搜索的评估指标。

### 3. `cross_load_split` — 跨工况分割（跨条件泛化）

**语义**：按转速/载荷（load）划分训练集与测试集，例如在 CWRU 的 0/1/2/3 hp 中取部分载荷训练、其余载荷测试。

**泄露风险**：**无**（工况级隔离）。测试工况在训练阶段完全未见。

**学术含义**：评估模型对**工况漂移（working-condition shift）**的鲁棒性。由于不同转速下轴承振动信号的特征频率与幅值分布会变化，性能通常低于同工况分割，反映模型在真实工业场景中应对变工况的能力。

**适用场景**：跨工况泛化研究、域适应方法的基线对比。

### 4. `cross_dataset_split` — 跨数据集分割（跨域泛化）

**语义**：将一个完整数据集（如 CWRU）作为训练集，另一个完整数据集（如 XJTU-SY）作为测试集。

**泄露风险**：**无**（数据集级隔离）。测试数据集在训练阶段完全未见。

**学术含义**：评估最严苛的**跨域迁移（cross-domain transfer）**场景，测试集与训练集在采集设备、传感器型号、采样率、轴承几何与故障注入方式上均可能不同。性能通常显著低于同数据集分割，是迁移学习与域适应方法的核心 benchmark。

**适用场景**：迁移学习/域适应研究、跨设备泛化评估、`analyze_dataset_transfer` 泛化差距分析。

### 协议选择建议

| 研究目标 | 推荐协议 | 报告建议 |
|----------|----------|----------|
| 算法可行性 / 性能上界 | `segment_split` | 显式标注为 upper bound，附泄露风险说明 |
| 论文主结果 / 模型选型 | `bearing_split` | 默认主结果，报告 accuracy + F1 + 混淆矩阵 |
| 跨工况泛化 | `cross_load_split` | 与 `bearing_split` 对比报告泛化差距 |
| 跨域迁移 | `cross_dataset_split` | 与 `bearing_split` 对比报告跨域差距 |

`ExperimentRunner` 支持在一次运行中同时评估多个 `split_modes`，并通过 `cross_analysis` 自动计算泛化差距，便于一次性生成完整的对比报告。

## 可解释性架构

`vibkit.interpret` 子包（v0.4 新增）从频谱可视化、模型归因与故障频率映射三个维度增强诊断结果的可解释性。该子包共导出 13 个公开函数，分布在 3 个模块中，与既有 `vibkit.signal` 函数深度复用、避免算法重复实现。

### 模块组成

| 模块 | 函数数 | 职责 |
|------|--------|------|
| `spectrum.py` | 6 | 频谱与时频可视化（时域波形、FFT、包络谱、小波、STFT、EMD） |
| `shap_explainer.py` | 4 | 基于 SHAP 的模型归因（解释器构建 + summary/waterfall/dependence 图） |
| `fault_map.py` | 3 | 轴承故障特征频率计算与综合诊断图 |

### `spectrum.py` — 频谱与时频可视化（6 函数）

| 函数 | 复用的 `vibkit.signal` 函数 | 输出 |
|------|------------------------------|------|
| `plot_time_waveform(signal, fs)` | — | 时域波形图 |
| `plot_fft_spectrum(signal, fs)` | `freq_domain.fft` | 单边 FFT 幅值谱 |
| `plot_envelope_spectrum(signal, fs)` | `freq_domain.envelope_spectrum` | 包络谱（含峰值标注） |
| `plot_wavelet_transform(signal, fs)` | `time_freq.wavelet_decompose` | 小波时频图 |
| `plot_stft(signal, fs)` | `time_freq.stft` | STFT 热力图 |
| `plot_emd(signal, fs)` | `time_freq.emd` | EMD 各阶 IMF 分量图 |

**设计要点**：`spectrum.py` 不重新实现 FFT / 包络谱 / 小波 / EMD / STFT 等算法，而是调用 `vibkit.signal` 对应函数获取数值结果，再由 matplotlib 负责可视化封装。所有函数返回 `(fig, ax)` 元组，便于调用方进一步定制或保存。这种「算法在 `signal`、可视化在 `interpret`」的分工保证了底层算法的单一定义点，避免逻辑重复。

### `shap_explainer.py` — SHAP 模型归因（4 函数）

| 函数 | 职责 |
|------|------|
| `explain_model(model, X_background, X_explain)` | 构建并返回 SHAP 解释器，计算 SHAP 值 |
| `plot_summary(shap_values, X, path)` | 绘制特征重要性 summary 图（蜂群图） |
| `plot_waterfall(shap_values, idx, path)` | 绘制单样本归因 waterfall 图 |
| `plot_dependence(shap_values, X, feature, path)` | 绘制单特征 dependence 图 |

**解释器自动选择**：`explain_model` 根据传入模型的类型自动选择合适的 SHAP 解释器，无需调用方手动指定：

- **`TreeExplainer`**：当模型为基于树的机器学习模型（如 `RandomForest`、`XGBoost`、`GradientBoosting` 等，通过检测 `feature_importances_` 属性或类名识别）时使用，精确且高效，仅需模型本身即可计算；
- **`DeepExplainer`**：当模型为基于 PyTorch 的深度学习模型（`vibkit.models` 的 CNN / LSTM 等，通过检测 `torch.nn.Module` 基类识别）时使用，需提供背景数据集；
- **`KernelExplainer`**：作为兜底方案，适用于不满足上述条件的任意黑盒模型（如 RBF 核 SVM、KNN），通过模型预测接口近似 SHAP 值，通用但计算开销较大。

SHAP 为可选依赖（`shap>=0.42`，通过 `[interpret]` extras 安装）。`shap_explainer.py` 中的 SHAP 导入延迟到 `explain_model` 调用时执行，缺失时抛出带安装提示的 `ImportError`；`spectrum.py` 与 `fault_map.py` 不依赖 SHAP，可独立使用。

### `fault_map.py` — 轴承故障特征频率映射（3 函数）

| 函数 | 职责 |
|------|------|
| `compute_fault_frequency(geom, fr)` | 基于轴承几何参数与轴频计算 BPFI / BPFO / BSF / FTF |
| `plot_fault_diagnosis(signal, fs, geom, fr, path)` | 综合诊断图：包络谱 + 理论故障频率竖线标注 |
| `compare_fault_modes(geom, fr)` | 对比四类故障模式的特征频率，输出对照表 |

**故障特征频率公式**：给定轴承几何参数——滚珠直径 `d`、节径 `D`、滚珠数 `n`、接触角 `α`，以及轴转频 `fr`（Hz），四类故障特征频率按下式计算：

```
BPFI = (n / 2) · fr · (1 + (d/D) · cos α)      # 内圈故障频率
BPFO = (n / 2) · fr · (1 − (d/D) · cos α)      # 外圈故障频率
BSF  = (D / (2·d)) · fr · (1 − ((d/D) · cos α)²)  # 滚动体故障频率
FTF  = (fr / 2) · (1 − (d/D) · cos α)           # 保持架故障频率
```

`plot_fault_diagnosis` 将上述理论频率作为竖线标注在包络谱上，并与包络谱的实际峰值对齐比对，辅助工程师研判故障模式。该模块仅依赖 numpy 做几何计算，不引入额外下游耦合。

## Web 应用架构

`vibkit.web` 子包（v0.4 新增）提供基于 Flask 的交互式诊断仪表板，是整个工具链的最顶层展示层。其设计目标是让非编程用户也能通过浏览器完成「上传信号 → 自动诊断 → 查看可视化结果」的完整流程，同时为程序化集成提供 JSON API。Flask 为可选依赖（`flask>=2.0`，通过 `[web]` extras 安装）。

### 应用工厂模式

入口函数 `create_app(config=None)` 位于 `vibkit/web/app.py`，采用经典的 Flask 应用工厂（Application Factory）模式：

```python
from vibkit.web.app import create_app

app = create_app()                          # 默认配置
app = create_app({"MAX_CONTENT_LENGTH": 50 * 1024 * 1024})  # 自定义配置
app.run(host="0.0.0.0", port=5000, debug=True)
```

工厂函数完成以下工作：检查 Flask 是否安装（缺失时抛出带安装提示的 `ImportError`）→ 创建 `Flask` 实例并指定模板与静态资源目录 → 合并可选配置 → 实例化 `DiagnosisService` 与结果存储 → 注册全部路由 → 返回配置好的 app。

### 路由设计

`create_app` 共注册 7 个路由，覆盖页面视图与 JSON API 两类：

| 方法 | 路径 | 视图函数 | 职责 |
|------|------|----------|------|
| `GET` | `/` | `index` | 渲染落地页，展示版本与功能概览 |
| `GET` | `/upload` | `upload` | 渲染信号上传页（拖拽上传表单） |
| `POST` | `/analyze` | `analyze` | 接收上传的 CSV/MAT 文件，运行诊断 pipeline，重定向至结果页 |
| `GET` | `/results/<task_id>` | `results` | 按 `task_id` 渲染诊断结果页（含 Base64 内嵌图） |
| `GET` | `/api/datasets` | `api_datasets` | 返回支持的数据集名称列表（JSON） |
| `POST` | `/api/diagnose` | `api_diagnose` | 接收 JSON 描述的信号，运行诊断并返回结构化结果（JSON） |
| `GET` | `/api/health` | `api_health` | 返回服务健康状态与版本元信息（JSON） |

页面路由（`/`、`/upload`、`/analyze`、`/results/<task_id>`）面向浏览器用户，提供完整的交互式体验；API 路由（`/api/*`）面向程序化集成，便于第三方系统调用 VibKit 诊断能力。`/analyze` 在内部使用 `task_id`（UUID）将诊断结果暂存于内存 `RESULTS_STORE`，再重定向至 `/results/<task_id>` 展示，避免在 URL 中传递大体积结果。

### 模板继承

模板位于 `vibkit/web/templates/`，采用 Jinja2 模板继承机制：

- `base.html`：基础布局骨架，定义页面整体框架、导航栏与可扩展的 `{% block content %}` 块，统一引入 Bootstrap 5 CSS/JS 与自定义静态资源；
- `index.html`：继承 `base.html`，渲染落地页内容；
- `upload.html`：继承 `base.html`，渲染文件上传表单（支持拖拽）与错误提示；
- `results.html`：继承 `base.html`，渲染诊断结果（故障类型、置信度、特征重要性、Base64 内嵌图）。

### 静态资源

静态资源位于 `vibkit/web/static/`，按类型分目录组织：

- **CSS**：`static/css/` 下自定义样式，补充 Bootstrap 5 默认主题；
- **JavaScript**：`static/js/` 下自定义脚本，负责拖拽上传交互与结果页可视化（如基于 Chart.js 的特征重要性柱状图）；
- **第三方库**：Bootstrap 5（响应式布局与组件）与 Chart.js（前端图表）通过 CDN 或本地引入。

`pyproject.toml` 的 `[tool.setuptools.package-data]` 已将 `templates/*.html` 与 `static/` 下资源纳入打包，确保源码安装时模板与静态资源可用。

### `DiagnosisService` — 框架无关的诊断 pipeline

`vibkit/web/diagnose.py` 中的 `DiagnosisService` 封装完整的诊断流程，是 Web 层与算法层之间的桥梁：

1. **预处理**：调用 `vibkit.signal.preprocess.normalize` 对信号做 z-score 归一化；
2. **特征提取**：调用 `vibkit.features.extract_all_features` 提取 20 维特征；
3. **诊断**：若注入了训练好的模型则调用 `model.predict`；否则使用内置的启发式 fallback（基于 RMS / 峭度 / 包络谱峰值给出 Normal / Ball Fault / Inner Race Fault / Outer Race Fault 判断），保证无训练模型时仍可演示；
4. **可视化**：调用 `vibkit.interpret.spectrum` 的 `plot_time_waveform` / `plot_fft_spectrum` / `plot_envelope_spectrum` 生成图形，并编码为 Base64 字符串内嵌至结果页。

**关键设计**：`diagnose.py` **不导入 Flask**，`DiagnosisService` 是纯粹的 Python 类，仅依赖 `numpy` / `matplotlib` / `vibkit.features` / `vibkit.interpret` / `vibkit.signal`。这使得诊断 pipeline 可独立于 Web 框架进行单元测试与复用（例如嵌入 Jupyter notebook 或其他服务框架）。`app.py` 负责所有 HTTP 相关逻辑，`diagnose.py` 负责所有诊断算法逻辑，二者通过 `DiagnosisService.diagnose(signal, fs, model_name)` 方法解耦。

同文件中的 `load_signal_file(path)` 工具函数负责从 CSV（解析 `# fs=...` 注释与表头）或 MAT 文件加载信号，返回 `(signal, fs)` 元组，供 `/analyze` 路由使用。

### 可选依赖懒加载

Flask 在 `app.py` 顶部通过 try/except 守卫导入，模块级 `_HAS_FLASK` 标志记录是否可用：

- **导入 `vibkit.web.app` 模块**时不需要 Flask 已安装，便于在无 Flask 环境下仍可执行 `from vibkit.web.app import create_app` 等导入语句（例如类型检查或文档生成）；
- **调用 `create_app()`** 时才检查 `_HAS_FLASK`，缺失时抛出 `ImportError('Flask is required ... pip install "vibkit[web]"')`，给出明确的安装指引。

`DiagnosisService` 与 `load_signal_file` 的导入同样延迟到 `create_app()` 内部执行，确保 Flask 缺失时不会触发下游模块的连锁导入失败。

## 架构决策记录（ADR）

本节记录 VibKit 演进过程中具有长期影响的关键架构决策，便于新贡献者理解「为什么这样设计」以及决策的权衡取舍。每条 ADR 包含状态、背景、决策与后果四段。ADR 一旦接受即不再修改正文，如需推翻或修订应新增 ADR 并将旧 ADR 标记为 Superseded。

### ADR-001: 可选依赖懒加载策略

**状态**: Accepted (v0.3)
**背景**: VibKit 集成 PyTorch、XGBoost、SHAP、Flask、numba 等重型/可选依赖。强制安装会显著增加用户安装成本（torch 单独 >2GB），且许多用户仅需核心信号处理功能。
**决策**: 所有可选依赖采用懒加载模式 — 在模块顶部 `try: import X / except ImportError: _HAS_X = False`，使用时检查 `_HAS_X` 并抛出带 `pip install "vibkit[extra]"` 提示的 `ImportError`。pyproject.toml 通过 `[project.optional-dependencies]` 分组（ml/web/interpret/perf/docs）。
**后果**:
- 优点：核心安装轻量（~6 个依赖），用户按需安装 extras；测试可在最小环境运行（用 pytest.importorskip 跳过可选功能）
- 缺点：模块顶部 try/except 增加少量样板代码；需谨慎处理 `_HAS_X` 标志的一致性

### ADR-002: 防数据泄露评估协议

**状态**: Accepted (v0.3)
**背景**: 旋转机械故障诊断研究中，分段级随机分割常因同一轴承的相邻/重叠分段同时进入训练/测试集而导致数据泄露，给出过于乐观的性能估计。许多论文未显式标注分割方式，使结果难以横向比较。
**决策**: 在 `vibkit.data.splitter` 中提供四种显式标注泄露风险的分割协议（segment / bearing / cross_load / cross_dataset），每种协议在 `SplitResult.metadata` 中以 `leakage_risk` 与 `evaluation_meaning` 字段标注泄露风险与学术含义；docstring 明确说明每种协议的泄露风险等级与适用场景。
**后果**:
- 优点：研究者可在论文中严谨报告模型性能上界（segment）与下界（bearing/cross_load/cross_dataset）；评估结果可复现、可对比
- 缺点：四种协议增加 API 表面积；用户需理解协议语义才能选择，存在一定学习曲线

### ADR-003: 模型注册表与工厂模式

**状态**: Accepted (v0.3)
**背景**: VibKit 需同时支持传统 ML（SVM/RF/KNN/XGBoost）与深度学习（CNN/LSTM）模型，且部分模型依赖可选包（torch / xgboost）。若在模块顶层直接 import 所有模型类，会破坏可选依赖懒加载策略。
**决策**: 采用「模型注册表 + 工厂函数」模式 — `vibkit/models/__init__.py` 维护 `MODEL_REGISTRY` 字典（名称 → 类或懒加载工厂），对外暴露统一 `get_model(name, **kwargs)` 接口；可选依赖模型通过 module 级 `__getattr__` 懒加载，仅在显式 `get_model("cnn")` 时触发 `from vibkit.models.cnn import CNNClassifier`。
**后果**:
- 优点：用户通过统一 `get_model(name)` 接口获取任意模型，便于在 `ExperimentRunner` 中通过 YAML 配置切换；新增模型只需在注册表中加一行；可选依赖未安装时不阻塞包导入与其他模型使用
- 缺点：`MODEL_REGISTRY` 与 `__getattr__` 双重入口需保持一致；类型检查器对动态工厂返回类型推断较弱（需 overload 注解）

### ADR-004: Flask 工厂模式与框架无关服务层

**状态**: Accepted (v0.4)
**背景**: Web 诊断仪表板需要编排 `features` / `models` / `interpret` 多个子包完成端到端诊断，但若诊断逻辑与 Flask 视图耦合，将难以单元测试，也无法在其他服务框架（FastAPI、CLI）中复用。
**决策**: 采用 Flask 应用工厂模式 `create_app(config=None)`，所有 HTTP 逻辑集中于 `app.py`；诊断 pipeline 抽象为 `DiagnosisService` 类（位于 `diagnose.py`），**不导入 Flask**，仅依赖 numpy / matplotlib / vibkit 子包。`app.py` 通过实例化 `DiagnosisService` 调用其 `diagnose(signal, fs, model_name)` 方法，二者解耦。
**后果**:
- 优点：`DiagnosisService` 可独立单元测试（`tests/test_web.py` 直接构造实例断言输出），也可嵌入 Jupyter notebook 或其他服务框架；`app.py` 只关注 HTTP 路由与模板渲染，职责单一
- 缺点：`DiagnosisService` 与 `app.py` 之间需通过明确接口传递数据，相比直接在视图函数内写逻辑多一层间接；Flask 配置注入 `DiagnosisService` 需额外约定

### ADR-005: numba 懒加载与纯 numpy 回退

**状态**: Accepted (v0.5)
**背景**: v0.5 计划对热点数值循环（如包络谱、特征提取中的统计量计算）引入 numba JIT 加速以提升大规模批量预测性能，但 numba 安装体积较大（含 LLVM），不应作为核心依赖强制安装。
**决策**: 通过 `_try_numba_jit` 辅助函数统一封装 numba 装饰逻辑 — numba 可用时返回 `@njit` 装饰后的函数，否则原函数原样返回。所有热点函数保留纯 numpy 实现作为回退路径，并由同一套测试覆盖两条路径（通过 `pytest.importorskip("numba")` 跳过 JIT 路径或 mock `_HAS_NUMBA` 标志）。
**后果**:
- 优点：核心安装不引入 numba；安装 `[perf]` / `[speed]` extras 后自动启用 JIT 加速，无需修改调用方代码；回退路径保证核心功能在任何环境可用
- 缺点：需为每个热点函数维护 numba 兼容版（避免不支持的 Python 特性如 dict comprehension、字符串操作）；两条路径需同步测试，维护成本略增；首次 JIT 编译有冷启动开销（~1–3s），对短任务可能反而变慢

## 扩展指南

### 添加新数据集

1. **新建模块**：在 `vibkit/data/` 下新建 `<your_dataset>.py`，例如 `mfpt.py`。
2. **继承基类**：定义 `<Your>Loader` 类，继承 `BaseDataset`。
3. **实现 5 个抽象方法**：
   - `load()`：解析原始文件（`.mat`/`.csv`/`.txt`），返回标准化 DataFrame；
   - `list_samples()`：返回样本标识列表（工况、故障类型、文件名等）；
   - `get_sample(idx)`：返回 `{"signal": np.ndarray, "meta": dict}`；
   - `get_meta(idx)`：返回采样率、通道、标签、转速等元信息；
   - `info()`：返回数据集名称、根目录、样本数等概要。
4. **可选实现 `generate_synthetic()`**：基于数据集的轴承/齿轮几何参数生成合成信号，用于测试与基准。
5. **导出**：在 `vibkit/data/__init__.py` 中导出该类。
6. **测试**：在 `tests/test_data.py` 中补充单元测试，覆盖正常加载、缺失文件、元信息完整性等场景；推荐使用合成数据避免依赖真实数据下载。
7. **文档**：更新 `README.md` 数据集表格与 `docs/api/` 文档。

### 添加新信号处理方法

1. **选择归属模块**：根据方法类型归入 `preprocess` / `freq_domain` / `time_freq` / `stats` 之一，将函数添加到对应文件。
2. **遵循签名约定**：输入为 NumPy 数组与采样率，输出为数组或 `(freq, value)` 元组，与其他函数保持一致。
3. **编写 Google 风格 docstring**：标注 `Parameters`、`Returns`、`Raises` 段落，必要时附参考文献（如算法原始论文）。
4. **补充测试**：在 `tests/test_signal.py` 中添加测试，至少覆盖：正确输出形状、已知输入下的期望值、边界条件（空数组、单点、NaN 处理）。
5. **导出与文档**：在模块 `__init__.py` 中导出，并更新 `README.md` 信号处理方法列表与 API 文档。

### 添加新特征选择策略

1. **归属模块**：将新策略实现为 `vibkit/features/selector.py` 中的函数，输入为特征矩阵 `X` 与标签 `y`，输出为选中的特征索引或降维后的矩阵。
2. **遵循签名约定**：与 `select_k_best` / `recursive_feature_elimination` 保持一致的返回结构（特征子集 + 选中索引），便于在 `ExperimentRunner` 中互换。
3. **补充测试**：在 `tests/test_features.py` 中覆盖：选中特征数正确、确定性（固定随机种子下结果可复现）、与全特征基线的对比。
4. **导出与文档**：在 `vibkit/features/__init__.py` 中导出，并在 README 特征工程小节补充。

### 添加新诊断模型

v0.3 已落地 `vibkit.models` 子包与 `BaseModel` 抽象基类，新增诊断模型的标准流程如下：

1. **选择归属文件**：传统机器学习模型添加到 `vibkit/models/traditional.py`；基于 PyTorch 的深度学习模型新建独立文件（如 `transformer.py`），与 `cnn.py` / `lstm.py` 保持一致。
2. **继承 `BaseModel`**：定义 `<Your>Classifier` 类，继承 `vibkit.models.base.BaseModel`，并实现以下 6 个抽象方法：

   | 方法 | 实现要点 |
   |------|----------|
   | `train(X_train, y_train)` | 拟合模型；深度学习模型在此完成 epoch 循环、loss 反向传播与早停 |
   | `predict(X_test)` | 返回 `np.ndarray` 形状的预测标签 |
   | `evaluate(X_test, y_test)` | 调用 `vibkit.utils.metrics` 计算 accuracy / precision / recall / f1，返回字典 |
   | `save(path)` | 序列化模型状态（sklearn 用 `joblib`，PyTorch 用 `state_dict`） |
   | `load(path)` | 反序列化并恢复模型状态 |
   | `get_params()` | 返回超参数字典，便于 `ExperimentRunner` 记录与复现 |

3. **处理可选依赖**：若模型依赖 `torch` / `xgboost` 等可选包，将导入语句放在函数体内或模块顶部并用 try/except 包裹，缺失时抛出带安装提示的 `ImportError`（参考 `cnn.py` 的处理方式）。
4. **注册到 `MODEL_REGISTRY`**：在 `vibkit/models/__init__.py` 的 `MODEL_REGISTRY` 字典中添加条目。对于可选依赖模型，使用懒加载工厂函数（参考 `_get_cnn` / `_get_lstm`），避免在包导入时触发可选依赖加载：

   ```python
   def _get_transformer():
       from vibkit.models.transformer import TransformerClassifier
       return TransformerClassifier

   MODEL_REGISTRY["transformer"] = _get_transformer
   ```

5. **补充测试**：在 `tests/test_models.py` 中添加测试，至少覆盖：
   - `train` → `predict` → `evaluate` 全流程在小型合成数据上可运行；
   - `save` / `load` 往返一致性（加载后的模型预测结果与保存前一致）；
   - `get_params` 返回的字典包含关键超参；
   - 可选依赖缺失时抛出带安装提示的 `ImportError`（可用 `pytest.importorskip` 或 mock）。
6. **更新文档**：在 `README.md` 的诊断模型特性小节与 `ARCHITECTURE.md` 的模型表格中补充新模型；若新增了示例脚本，同步更新 `README.md` 示例表格。

### Web 应用扩展点（v0.4 新增）

#### 添加新路由

在 `vibkit/web/app.py` 的 `create_app()` 函数体内，仿照既有路由使用 `@app.route` 装饰器注册新视图函数：

1. **确定路由方法与路径**：页面视图返回 `render_template(...)`；JSON API 返回 `jsonify(...)`。复杂业务逻辑应委托给 `DiagnosisService`，而非在视图函数内堆砌算法代码。
2. **注册路由**：在 `create_app()` 内追加装饰器与函数，例如新增一个返回模型列表的 API：

   ```python
   @app.route("/api/models")
   def api_models() -> Response:
       from vibkit.models import MODEL_REGISTRY
       return jsonify(sorted(MODEL_REGISTRY.keys()))
   ```

3. **保持框架无关**：若新路由需要新的诊断逻辑，优先将该逻辑实现为 `DiagnosisService` 的方法或 `diagnose.py` 中的独立函数，再由路由调用，避免在 `app.py` 中引入算法依赖。
4. **补充测试**：在 `tests/test_web.py` 中使用 Flask 的 `test_client()` 验证新路由的响应状态码、JSON 结构与边界条件（如缺失参数、无效文件）。

#### 添加新模板

1. **新建模板文件**：在 `vibkit/web/templates/` 下新建 `<your_page>.html`。
2. **继承 `base.html`**：使用 `{% extends "base.html" %}` 继承基础布局，并通过 `{% block content %} ... {% endblock %}` 填充页面主体，保持与 `index.html` / `upload.html` / `results.html` 一致的风格。
3. **添加路由渲染**：在 `create_app()` 中新增对应的页面视图函数，调用 `render_template("<your_page>.html", ...)` 并传入所需上下文变量。
4. **静态资源**：如需自定义 CSS/JS，分别在 `static/css/` 与 `static/js/` 下添加文件，并在模板中通过 `url_for("static", filename=...)` 引用；新静态资源目录需同步更新 `pyproject.toml` 的 `[tool.setuptools.package-data]` 以确保打包包含。

#### 用真实训练模型扩展 `DiagnosisService`

默认情况下 `DiagnosisService` 在未注入模型时使用启发式 fallback 进行诊断。接入真实训练好的模型只需在构造时传入：

```python
from vibkit.web.diagnose import DiagnosisService
from vibkit.models import get_model

# 1. 训练（或加载已保存的）模型
model = get_model("rf", n_estimators=100)
model.train(X_train, y_train)

# 2. 注入 DiagnosisService
svc = DiagnosisService(model_name="rf", model=model)
result = svc.diagnose(signal, fs)   # 走 model.predict 而非 fallback
```

在 Web 场景下，可通过 `create_app()` 的配置或修改 `app.config["DIAGNOSIS_SERVICE"]` 注入预训练模型实例。扩展建议：

- **模型需支持 `predict`**：`DiagnosisService` 调用 `model.predict([feature_vec])` 获取标签；若模型还实现 `predict_proba`，则置信度取最大概率，否则置为 1.0。
- **特征对齐**：注入的模型必须以 `extract_all_features` 输出的 20 维特征为输入空间，否则需在 `DiagnosisService` 内调整特征预处理（例如特征选择索引）。
- **可选依赖**：若模型为 CNN / LSTM / XGBoost，确保运行环境已安装 `[ml]` extras；`DiagnosisService` 不强制依赖这些包，但调用对应模型时会经由 `vibkit.models` 触发其懒加载。
- **持久化**：生产部署时建议在应用启动时一次性加载模型（`model.load(path)`），避免每次请求重复加载；`DiagnosisService` 本身是线程不安全的内存对象，多进程部署时应使用进程级单例或外部模型服务。

## 测试策略

### 测试组织

- 测试位于 `tests/` 目录，文件命名 `test_<module>.py`，与源码模块一一对应。
- 使用 `pytest` 作为测试框架，配置见 `pyproject.toml` 的 `[tool.pytest.ini_options]`（`testpaths=["tests"]`、`addopts="-v --tb=short"`）。
- 覆盖率由 `pytest-cov` 采集，目标为核心子包行覆盖率 ≥ 80%。

### 测试分层

| 层级 | 内容 | 示例 |
|------|------|------|
| **单元测试** | 单个函数的正确性、边界条件、数值稳定性 | `test_signal.py` 验证 `fft` 对已知频率正弦的输出峰值；`test_models.py` 验证 `SVMClassifier.train` → `predict` 流程 |
| **集成测试** | 多模块协作完成 pipeline | 数据加载 → 特征提取 → 防泄露分割 → 模型训练 → metrics 评估的端到端流程 |
| **示例测试** | 保证 `examples/` 脚本可运行 | 执行 `01_signal_processing_demo.py` / `02_fault_diagnosis_demo.py` / `03_experiment_runner_demo.py` / `04_interpretability_demo.py` / `05_web_app_demo.py`，验证不抛出非预期异常 |

### 合成数据原则

VibKit 的测试遵循「不依赖外部数据下载」原则：

- 单元测试优先使用 `generate_synthetic()` 或 `numpy` 构造的确定性信号（固定随机种子），避免因网络问题导致 CI 失败；
- 真实数据集测试标记为可选（通过 `pytest.mark.optional` 或环境变量控制），仅在本地数据可用时运行；
- 合成信号需覆盖典型场景：单频正弦、多频叠加、含冲击成分、含噪声、含趋势项等。

### CI 矩阵

- 配置文件：`.github/workflows/ci.yml`。
- 触发条件：`push` 到 `main`/`develop`、所有 `pull_request`。
- 测试矩阵：Python 3.10 / 3.11 / 3.12，运行于 `ubuntu-latest`（v0.5 起移除 Python 3.9，与 `requires-python >= 3.10` 一致）。
- 流程：安装依赖（`pip install -e ".[dev]"`，可选附加 `[ml]` / `[web]` / `[interpret]`）→ `ruff check vibkit tests examples` 静态检查 → `ruff format --check vibkit tests examples` 格式检查 → `pytest tests/ -v --tb=short` 运行测试（默认启用 `--cov=vibkit --cov-fail-under=80`）→ 上传覆盖率到 Codecov。
- 任一步骤失败即标记 CI 红色，禁止合入 `main`。

### 代码质量

- **风格**：`ruff`（lint + format），配置见 `pyproject.toml`（`line-length = 100`，`target-version = "py310"`，启用 `E/F/W/I/N/UP/B/C4` 规则集）。
- **类型**：`mypy` 静态类型检查（`python_version = "3.10"`，`ignore_missing_imports = true`）。
- **pre-commit**：仓库根目录 `.pre-commit-config.yaml` 集成 ruff（lint + format）与 pre-commit-hooks，`pre-commit install` 后提交时自动运行（详见 [CONTRIBUTING.md](CONTRIBUTING.md)）。
- **提交前自检**：建议本地运行 `ruff check . && ruff format --check . && pytest` 以提前发现问题。

## 版本演进

| 版本 | 阶段 | 主要内容 |
|------|------|----------|
| **v0.1** | 骨架 | 定义 `BaseDataset` 抽象基类与 4 个 Loader 占位；信号处理函数以 `NotImplementedError` 占位；搭建项目结构、CI、文档框架 |
| **v0.2** | 核心实现 | 完成 4 个 Loader 的数据加载逻辑与合成数据生成；实现 `vibkit.signal` 全部 17 个函数（5 预处理 + 5 频域 + 5 时频 + 2 统计特征）；完善 `utils`（Config YAML 支持、彩色 logger、metrics 四件套）；补充 pytest 测试套件与 matplotlib 可视化示例 |
| **v0.3** | 特征工程 + 诊断模型 + 实验框架 | 新增 `vibkit.features`（12+8 维特征 + SelectKBest/RFECV/相关性选择）；`vibkit.models`（`BaseModel` ABC + SVM/RF/KNN/XGBoost + 1D-CNN/LSTM-Attention，`MODEL_REGISTRY` + `get_model`）；`vibkit.data.splitter`（segment/bearing/cross_load/cross_dataset 四种防泄露分割协议）；`vibkit.experiments`（YAML 驱动 `ExperimentRunner` + Markdown/CSV 报告 + 泛化差距分析）；配套 `examples/02_fault_diagnosis_demo.py` 与 `examples/03_experiment_runner_demo.py` |
| **v0.4** | 可解释性 + Web 仪表板 | 新增 `vibkit.interpret`（`spectrum.py` 6 个频谱/时频可视化函数 + `shap_explainer.py` 4 个 SHAP 归因函数 + `fault_map.py` 3 个故障特征频率映射函数，共 13 个公开导出）；`vibkit.web`（Flask 工厂模式 `create_app` + 7 个路由 + `DiagnosisService` 框架无关诊断 pipeline + Bootstrap 5 前端 + 拖拽上传 CSV/MAT + Base64 内嵌可视化 + JSON API）；`pyproject.toml` 新增 `[web]`（flask）与 `[interpret]`（shap）可选 extras；顶层 `vibkit/__init__.py` 再导出 `interpret`；配套 `examples/04_interpretability_demo.py` 与 `examples/05_web_app_demo.py` |
| **v0.5** | 工程化完善与发布准备（当前） | `vibkit.cli`（CLI 入口：`vibkit --version` / `info` / `web`，`[project.scripts]` 注册）；Docker 多阶段构建 `Dockerfile` + `docker-compose.yml`（Web + Jupyter）；CI/CD 升级（Python 3.10–3.12 矩阵 + ruff format 检查 + Codecov 覆盖率上传 + `--cov-fail-under=80` 门禁）；Sphinx API 文档（myst-parser + sphinx-autodoc-typehints）+ GitHub Pages 部署工作流；PyPI 自动发布工作流（`v*` tag 触发）；6 个示例 Notebook（`notebooks/01-06_*.ipynb`）；`CHANGELOG.md`；`.pre-commit-config.yaml`（ruff + ruff-format + pre-commit-hooks）；Issue/PR 模板；numba JIT 可选加速（`[perf]` extras，懒加载 + 纯 numpy 回退，见 [ADR-005](#adr-005-numba-懒加载与纯-numpy-回退)）；`predict_batch(X)` 批量预测方法；Web 后台异步任务（`POST /api/diagnose_async` + `GET /api/tasks/<task_id>`）；通用测试 fixtures 与边界条件测试；ARCHITECTURE.md 新增 ADR 章节 |
| **v0.6** | 计划中 | 扩展数据集（MFPT、Paderborn 等）；补充高级特征（包络谱峰度、谱峭度图）；引入 Transformer 诊断模型与迁移学习方法（DANN、MMD、CORAL、对抗训练），支持跨工况、跨设备迁移诊断并建立跨数据集迁移诊断的标准化 benchmark |
| **v1.0** | 计划中 | 正式发布：稳定 API、完善文档、发布到 PyPI |
