# VibKit

![CI](https://github.com/yizhehao/vibkit/actions/workflows/ci.yml/badge.svg)
![Coverage](https://codecov.io/gh/yizhehao/vibkit/branch/main/graph/badge.svg)
![PyPI](https://img.shields.io/pypi/v/vibkit.svg)
![Python](https://img.shields.io/pypi/pyversions/vibkit.svg)
![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)
![Docker](https://img.shields.io/docker/v/yizhehao/vibkit?label=Docker)
![Version](https://img.shields.io/badge/version-0.5.0-orange.svg)
![Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)
![pytest](https://img.shields.io/badge/tests-pytest-0a9edc.svg)

> VibKit 是面向工业旋转机械振动信号分析与故障诊断的开源 Python 工具包。

---

## 目录

- [项目简介](#项目简介)
- [功能特性](#功能特性)
- [安装](#安装)
- [快速开始](#快速开始)
- [快速开始：故障诊断](#快速开始故障诊断)
- [快速开始：Web 诊断仪表板](#快速开始web-诊断仪表板)
- [快速开始：CLI 命令行工具](#快速开始cli-命令行工具v05-新增)
- [示例](#示例)
- [Notebook 示例](#notebook-示例)
- [项目架构图](#项目架构图)
- [支持的数据集](#支持的数据集)
- [信号处理方法列表](#信号处理方法列表)
- [使用场景](#使用场景)
- [开发计划路线图](#开发计划路线图)
- [贡献](#贡献)
- [引用](#引用)
- [许可证](#许可证)

## 项目简介

VibKit（Vibration Toolkit）是一个面向工业旋转机械（轴承、齿轮箱、电机等）振动信号分析与故障诊断的开源 Python 工具包。它将数据加载、信号预处理、频域/时频分析、统计特征提取、特征工程、诊断模型与防数据泄露评估整合在统一的接口之下，旨在让研究者与工程师以最少的胶水代码完成从原始振动数据到故障诊断结果的完整 pipeline。

旋转机械的故障诊断长期面临数据来源分散、格式各异、处理流程繁琐等问题：不同公开数据集（CWRU、PHM、IMS、XJTU-SY 等）的文件组织、采样率、标签约定差异显著；而信号处理本身又涉及预处理、FFT、包络谱、小波分解、EMD/VMD 等多种方法，研究者往往需要重复编写大量样板代码。VibKit 通过统一的 `BaseDataset` 抽象屏蔽数据集差异，通过 `vibkit.signal` 子包提供覆盖预处理、频域、时频与统计特征四大维度的 17 个函数；在 v0.3 引入 `vibkit.features`、`vibkit.models`、`vibkit.data.splitter` 与 `vibkit.experiments` 子包，将特征工程、传统机器学习与深度学习诊断模型、防数据泄露评估与可复现实验框架纳入同一工具链；并在 v0.4 引入 `vibkit.interpret`（频谱可视化 + SHAP 归因 + 故障特征频率映射）与 `vibkit.web`（Flask 诊断仪表板）子包，补齐可解释性与交互式诊断能力，显著降低研究复现与原型开发的门槛。

VibKit 的核心受众是测控、机械、自动化等相关学科的研究人员与工业工程师：研究者可基于它快速复现论文实验、验证新算法、对比基线模型；工程师可借助标准化的特征提取与诊断流程搭建状态监测原型系统。项目以 Apache-2.0 许可证开源，欢迎学术与工业场景自由使用、引用与二次开发。

## 功能特性

### 数据与信号处理（v0.2 已具备）

- **统一数据接口**：通过 `BaseDataset` 抽象基类提供一致的加载与样本访问接口，屏蔽 CWRU、PHM、IMS、XJTU-SY 四个主流数据集的格式差异，一行代码即可获得标准化的振动信号与元信息。
- **完整信号处理 pipeline**：覆盖预处理（去噪、归一化、分段、去趋势、重采样）、频域分析（FFT、包络谱、功率谱、倒频谱、阶次谱）、时频分析（小波分解、小波包、EMD、VMD、STFT）三大模块共 17 个函数，从原始信号到分析特征无缝衔接。
- **20 维统计特征**：内置时域 12 维与频域 8 维共 20 个旋转机械常用统计特征（RMS、峭度、裕度因子、偏度、峰值因子、频率重心、频率方差等），可直接用于状态监测与特征工程。
- **4 个标准数据集**：开箱即用支持 CWRU、PHM、IMS、XJTU-SY 四个国际主流轴承/齿轮箱故障数据集，降低研究复现门槛。
- **合成数据生成**：内置 `generate_synthetic` 接口可生成含故障特征频率（BPFO/BPFI/BSF/FTF）的模拟振动信号，便于在缺乏真实数据时进行算法验证与单元测试。

### 特征工程、诊断模型与实验框架（v0.3 新增）

- **特征工程 (Feature Engineering)**：`vibkit.features` 子包提供 12 维时域特征 + 8 维频域特征的统一提取接口 `extract_all_features`，并配套三种特征选择策略——`select_k_best`（SelectKBest，基于统计检验）、`recursive_feature_elimination`（RFECV，基于交叉验证的递归消除）与 `feature_correlation`（相关性分析，剔除冗余特征），并支持特征重要性可视化。
- **诊断模型 (Diagnosis Models)**：`vibkit.models` 子包提供统一 `BaseModel` ABC 与 `get_model(name)` 注册表，覆盖传统机器学习（SVM、Random Forest、KNN、XGBoost）与深度学习（1D-CNN、带 Attention 的 LSTM，基于 PyTorch）两类诊断模型。支持 GPU 加速；`torch` 与 `xgboost` 为可选依赖，缺失时优雅降级并提示安装命令，不阻塞核心包导入。
- **防数据泄露评估 (Anti-Data-Leakage Evaluation)**：`vibkit.data.splitter` 子包提供四种分割协议，每种协议附带显式的泄露风险标注，便于在论文实验中严谨报告模型性能上界与下界：
  - `segment_split`：分段级随机分割，**乐观上界**（同一轴承的相邻/重叠分段可能同时进入训练/测试集，存在数据泄露）；
  - `bearing_split`：轴承级 holdout，**严格评估**（同一轴承的所有分段只出现在训练集或测试集，无泄露）；
  - `cross_load_split`：跨工况分割，**跨条件泛化评估**（按转速/载荷划分，测试未见工况下的表现）；
  - `cross_dataset_split`：跨数据集分割，**跨域泛化评估**（如 CWRU → XJTU-SY，最具挑战性的迁移场景）。
- **实验框架 (Experiment Framework)**：`vibkit.experiments` 子包提供 YAML 配置驱动的 `ExperimentRunner`，支持 k 折交叉验证、多模型横向对比、自动报告生成（Markdown + CSV），并通过 `cross_analysis` 模块自动计算不同分割协议间的「泛化差距 (generalization gap)」，便于评估模型的工况/数据集迁移能力。

### 可解释性与 Web 仪表板（v0.4 新增）

- **可解释性模块 (Interpretability)**：`vibkit.interpret` 子包提供 13 个公开函数，从三个维度增强诊断结果的可解释性：
  - **频谱与时频可视化**：6 个可视化函数——时域波形（`plot_time_waveform`）、FFT 频谱（`plot_fft_spectrum`）、包络谱含峰值标注（`plot_envelope_spectrum`）、小波时频图（`plot_wavelet_transform`）、STFT 热力图（`plot_stft`）、EMD 分量图（`plot_emd`），复用 `vibkit.signal` 的 `fft` / `envelope_spectrum` / `wavelet_decompose` / `emd` / `stft` 算法实现。
  - **SHAP 模型归因**：`shap_explainer.py` 提供基于 [SHAP](https://github.com/shap/shap) 的模型归因能力，自动根据模型类型选择解释器——传统 ML（SVM/RF/XGBoost 等树模型）使用 `TreeExplainer`，深度学习（CNN/LSTM 等 PyTorch 模型）使用 `DeepExplainer` / `GradientExplainer`，并配套 summary、waterfall、dependence 三类归因图。
  - **轴承故障特征频率计算**：`fault_map.py` 基于轴承几何参数（滚珠直径、节径、滚珠数、接触角）与转速计算 BPFI / BPFO / BSF / FTF 四类故障特征频率，并生成综合诊断图，将包络谱峰值与理论故障频率对齐标注，辅助人工研判。
- **Web 诊断仪表板 (Web Dashboard)**：`vibkit.web` 子包提供基于 Flask 的交互式诊断仪表板：
  - **工厂模式应用**：`create_app()` 应用工厂返回配置好的 Flask 实例，7 个路由覆盖页面视图与 JSON API。
  - **Bootstrap 5 前端**：基于 Bootstrap 5 的响应式界面，支持拖拽上传 CSV / MAT 振动信号文件，自动完成预处理 → 特征提取 → 诊断 → 可视化的完整 pipeline。
  - **Base64 内嵌可视化**：诊断结果页将 matplotlib 图形编码为 Base64 字符串内嵌至 HTML，无需额外静态资源服务即可渲染时域波形、FFT 频谱与包络谱。
  - **JSON API 编程访问**：`/api/diagnose` 等接口支持以 JSON 描述信号并返回结构化诊断结果，便于第三方程序集成。

### 工程化特性（v0.5 新增）

- **CLI 入口**：`vibkit` 命令行工具提供三个子命令——`vibkit --version` 打印版本号、`vibkit info` 打印环境与已安装依赖信息、`vibkit web` 启动 Web 诊断仪表板。安装 VibKit 后即可在任意终端调用，无需手写 Python 启动脚本。
- **Docker 容器化**：提供多阶段构建的 `Dockerfile` 与 `docker-compose.yml`（Web + Jupyter 双服务），一行命令拉起完整运行环境，便于在 CI、云端与离线机器上以一致方式部署：
  ```bash
  docker build -t vibkit .
  docker run -p 5000:5000 vibkit
  ```
- **CI/CD**：GitHub Actions 工作流在 Python 3.10 / 3.11 / 3.12 矩阵下运行 `ruff check` + `ruff format --check` 静态检查与 `pytest` 测试，并自动上传覆盖率到 Codecov；打 `v*` tag 触发 PyPI 自动发布。
- **Sphinx API 文档**：基于 Sphinx + myst-parser + sphinx-autodoc-typehints 构建 API 文档，并通过 GitHub Pages 自动部署，方便在线查阅完整接口签名与 docstring。
- **pre-commit hooks**：仓库根目录提供 `.pre-commit-config.yaml`，集成 ruff（lint + format）与 pre-commit-hooks（trailing-whitespace、end-of-file-fixer、check-yaml 等），`git commit` 时自动修复格式问题，保证提交质量。
- **numba JIT 可选加速**：通过 `vibkit[speed]` / `vibkit[perf]` extras 安装 numba，对热点数值循环做 JIT 编译加速；采用懒加载策略，未安装时自动回退纯 numpy 实现，保证核心功能始终可用。
- **模型批量预测**：`BaseModel` 与各 classifier 新增 `predict_batch(X)` 方法，支持一次性预测多条样本，便于在批量评估与 Web 服务场景下减少逐次调用开销。
- **Web 后台异步任务**：Web 仪表板新增 `POST /api/diagnose_async` 与 `GET /api/tasks/<task_id>` 异步接口，长信号诊断任务在后台执行，避免阻塞 HTTP 请求，适合生产部署。

### 工程基础

- **可扩展架构**：模块化设计，新增数据集 loader、信号处理算法、特征选择策略或诊断模型只需继承基类并实现少量方法，详见 [ARCHITECTURE.md](ARCHITECTURE.md)。
- **彩色日志与 YAML 配置**：`utils.logger` 提供带颜色高亮的标准化日志输出，`utils.Config` 支持从 YAML 文件加载运行配置，保证实验可复现、可追溯。
- **完整测试与 CI**：配套 pytest 测试套件覆盖单元与集成场景，GitHub Actions 在多 Python 版本矩阵下运行 ruff 静态检查与 pytest 测试，保证代码质量与跨版本兼容性。

## 安装

### 环境要求

- **Python ≥ 3.10**
- 核心依赖（见 `pyproject.toml`）：
  - `numpy>=1.22.0`
  - `scipy>=1.8.0`
  - `pandas>=1.4.0`
  - `matplotlib>=3.5.0`
  - `PyYAML>=6.0`
  - `scikit-learn>=1.1.0`

### 通过 pip 安装

```bash
pip install vibkit
```

> 注：VibKit 当前尚未发布到 PyPI，上述命令将在首个正式版本（v1.0）后可用。在此之前，请使用源码安装：

```bash
git clone https://github.com/yizhehao/vibkit.git
cd vibkit
pip install -e .
```

### 可选依赖：机器学习扩展（v0.3 新增）

如需使用 PyTorch 深度学习模型（1D-CNN、LSTM）与 XGBoost 分类器，请安装 `[ml]` extras：

```bash
pip install "vibkit[ml]"        # 从 PyPI（v1.0 后可用）
# 或源码安装时附加：
pip install -e ".[ml]"
```

`[ml]` extras 会额外安装 `torch>=2.0` 与 `xgboost>=1.7`。未安装时，`vibkit.models` 仍可正常导入并使用 SVM / RF / KNN 等基于 scikit-learn 的模型；仅当显式调用 `get_model("cnn")` / `get_model("lstm")` / `get_model("xgboost")` 时才会抛出带安装提示的 `ImportError`。

### 可选依赖：Web 仪表板与可解释性（v0.4 新增）

v0.4 引入两个新的可选 extras：

```bash
pip install "vibkit[web]"         # Flask 诊断仪表板（flask>=2.0）
pip install "vibkit[interpret]"   # 基于 SHAP 的模型可解释性（shap>=0.42）
# 或源码安装时附加：
pip install -e ".[web]"
pip install -e ".[interpret]"
```

- `[web]` extras 安装 `flask>=2.0`，启用 `vibkit.web` 子包的交互式诊断仪表板。未安装时 `vibkit.web.app` 仍可导入，仅当调用 `create_app()` 时抛出带安装提示的 `ImportError`。
- `[interpret]` extras 安装 `shap>=0.42`，启用 `vibkit.interpret.shap_explainer` 的模型归因能力。`vibkit.interpret.spectrum` 与 `vibkit.interpret.fault_map` 不依赖 SHAP，可独立使用。

如需同时使用机器学习模型、Web 仪表板与可解释性能力，可组合安装多个 extras：

```bash
pip install "vibkit[ml,web,interpret]"
# 源码安装时附加开发工具：
pip install -e ".[dev,ml,web,interpret]"
```

### 开发模式安装（含测试与 lint 工具）

```bash
pip install -e ".[dev]"
```

开发依赖包括 `pytest>=7.0`、`pytest-cov>=4.0`、`ruff>=0.1.0`、`mypy>=1.0`。如同时需要机器学习模型与开发工具，可组合：`pip install -e ".[dev,ml]"`。

### Docker 安装（v0.5 新增）

VibKit 提供多阶段构建的官方 Docker 镜像，预装全部核心依赖与 Web 仪表板，适合在 CI、云端或离线环境中以一致方式运行：

```bash
# 1. 拉取官方镜像（推荐）
docker pull yizhehao/vibkit:latest
docker run -p 5000:5000 vibkit

# 2. 或从源码自行构建
git clone https://github.com/yizhehao/vibkit.git
cd vibkit
docker build -t vibkit .
docker run -p 5000:5000 vibkit
```

容器启动后访问 `http://localhost:5000` 即可使用 Web 诊断仪表板。如需在容器内运行 Jupyter Notebook 进行交互式探索，可使用仓库根目录的 `docker-compose.yml`：

```bash
docker compose up        # 同时拉起 Web (5000) 与 Jupyter (8888) 服务
```

## 快速开始

以下示例演示 VibKit v0.2 的信号处理 pipeline：合成数据生成 → 预处理 → 频域 FFT → 统计特征提取。

```python
import numpy as np
from vibkit.data.cwru import CWRULoader
from vibkit.signal import preprocess, freq_domain, stats
from vibkit.utils.config import Config
from vibkit.utils.logger import get_logger

# 1. 配置与日志
config = Config(sample_rate=12000, random_seed=42)
logger = get_logger("vibkit_demo", level="INFO")
logger.info("VibKit v0.4 快速开始示例")

# 2. 生成合成振动信号（含 50 Hz 主频 + 故障冲击成分 + 噪声）
fs = config.sample_rate
t = np.arange(0, 1, 1 / fs)
rng = np.random.default_rng(config.random_seed)
signal = (
    np.sin(2 * np.pi * 50 * t)
    + 0.3 * np.sin(2 * np.pi * 160 * t)  # 故障特征频率成分
    + 0.1 * rng.standard_normal(size=t.shape)
)
logger.info("信号长度: %d, 采样率: %d Hz", len(signal), fs)

# 3. 预处理：去趋势 + 去噪 + 归一化
signal_dt = preprocess.remove_trend(signal)
signal_dn = preprocess.denoise(signal_dt, method="wavelet")
signal_nm = preprocess.normalize(signal_dn, method="zscore")
logger.info("预处理完成，归一化后均值=%.4f, 标准差=%.4f",
            float(np.mean(signal_nm)), float(np.std(signal_nm)))

# 4. 频域分析：FFT 频谱
freqs, magnitude = freq_domain.fft(signal_nm, fs)
peak_freq = freqs[np.argmax(magnitude)]
logger.info("FFT 主频: %.2f Hz", peak_freq)

# 5. 统计特征提取：12 维时域特征 + 8 维频域特征
time_feats = stats.time_domain_features(signal_nm)
freq_feats = stats.frequency_domain_features(magnitude, freqs)
logger.info("时域特征 (12 维): %s", time_feats)
logger.info("频域特征 (8 维): %s", freq_feats)

# 6. （可选）加载真实 CWRU 数据集
# loader = CWRULoader(root="data/raw", sampling_rate=12000)
# df = loader.load()
# sample = loader.get_sample(0)
```

> 更多示例见 [`examples/`](examples/) 目录，其中包含基于 matplotlib 的信号波形、频谱与时频图可视化脚本。

## 快速开始：故障诊断

以下示例演示 v0.3 的端到端故障诊断流程：加载数据 → 提取 20 维特征 → 轴承级防泄露分割 → 训练 SVM → 评估。

```python
import numpy as np
from vibkit.data.cwru import CWRULoader
from vibkit.features import extract_all_features
from vibkit.data.splitter import bearing_split
from vibkit.models import get_model
from vibkit.utils import metrics

# 1. 加载数据并逐样本提取 20 维特征（12 时域 + 8 频域）
loader = CWRULoader(root="data/raw", sampling_rate=12000)
df = loader.load()
X = np.array([list(extract_all_features(s, fs=12000).values())
              for s in df["signal"]])
y = df["label"].to_numpy()
bearing_ids = df["bearing_id"].to_numpy()

# 2. 防数据泄露分割：轴承级 holdout（同一轴承只进一个集合）
res = bearing_split(X, y, bearing_ids=bearing_ids)

# 3. 训练 SVM（通过统一注册表获取模型）
model = get_model("svm", kernel="rbf", C=1.0)
model.train(res.X_train, res.y_train)

# 4. 评估
y_pred = model.predict(res.X_test)
print("Accuracy:", metrics.accuracy(res.y_test, y_pred))
print(metrics.classification_report(res.y_test, y_pred))
```

> 提示：将 `get_model("svm")` 替换为 `get_model("rf")`、`get_model("cnn")` 或 `get_model("lstm")` 即可横向对比不同基线模型；CNN/LSTM 需先安装 `pip install "vibkit[ml]"`。批量对比多模型 + 多分割协议请参考 [`examples/03_experiment_runner_demo.py`](examples/03_experiment_runner_demo.py) 与 `ExperimentRunner`。

## 快速开始：Web 诊断仪表板

以下示例演示 v0.4 的 Web 诊断仪表板：通过应用工厂创建 Flask 实例并启动开发服务器，浏览器访问 `http://localhost:5000` 即可拖拽上传 CSV / MAT 振动信号文件并自动获得诊断结果与可视化。

```python
from vibkit.web.app import create_app

app = create_app()
app.run(host='0.0.0.0', port=5000, debug=True)
```

也可使用命令行等价方式启动（读取环境变量 `VIBKIT_PORT` 与 `VIBKIT_DEBUG`）：

```bash
python -m vibkit.web.app
```

> 注：Web 仪表板依赖 Flask，需先安装 `pip install "vibkit[web]"`。完整演示脚本见 [`examples/05_web_app_demo.py`](examples/05_web_app_demo.py)。

## 快速开始：CLI 命令行工具（v0.5 新增）

v0.5 起 VibKit 提供统一的 `vibkit` 命令行入口，安装后即可在终端直接调用，无需编写 Python 脚本：

```bash
$ vibkit --version
vibkit 0.5.0
$ vibkit info    # 打印环境与依赖信息
$ vibkit web     # 启动 Web 诊断仪表板（等价于 create_app().run()）
```

`vibkit info` 会打印 Python 版本、平台、VibKit 版本以及已安装的可选依赖（flask / shap / torch / xgboost / numba / pywt / sphinx），便于排查环境问题。`vibkit web` 支持通过 `--port` 与 `--debug` 参数或 `VIBKIT_PORT` / `VIBKIT_DEBUG` 环境变量覆盖默认配置：

```bash
$ vibkit web --port 8080 --debug
```

## 示例

`examples/` 目录提供五个端到端可运行的演示脚本，覆盖从信号处理到批量实验、可解释性与 Web 仪表板的完整场景：

| 脚本 | 说明 |
|------|------|
| [`examples/01_signal_processing_demo.py`](examples/01_signal_processing_demo.py) | 信号处理 pipeline 演示：合成数据生成 → 预处理 → FFT/包络谱 → 小波/STFT → 12 维时域特征 → 2×3 多子图可视化，输出 PNG 到 `docs/images/`。 |
| [`examples/02_fault_diagnosis_demo.py`](examples/02_fault_diagnosis_demo.py) | 端到端故障诊断演示：特征提取 → 防泄露分割 → SVM / RF / 1D-CNN 三类模型横向对比 → 评估报告。 |
| [`examples/03_experiment_runner_demo.py`](examples/03_experiment_runner_demo.py) | 批量实验框架演示：基于 YAML 配置运行 `ExperimentRunner`，在多种分割协议（segment / bearing / cross_load）下评估多模型，自动生成 Markdown + CSV 报告与泛化差距分析。 |
| [`examples/04_interpretability_demo.py`](examples/04_interpretability_demo.py) | 可解释性演示：频谱与时频可视化（时域波形 / FFT / 包络谱 / 小波 / STFT / EMD）→ 轴承故障特征频率映射（BPFI/BPFO/BSF/FTF）→ SHAP 模型归因（summary / waterfall / dependence 图）。 |
| [`examples/05_web_app_demo.py`](examples/05_web_app_demo.py) | Web 仪表板演示：通过 `create_app()` 启动 Flask 诊断仪表板，演示拖拽上传 CSV/MAT 信号、自动诊断 pipeline 与 Base64 内嵌可视化结果。 |

## Notebook 示例

`notebooks/` 目录（v0.5 新增）提供 6 个交互式 Jupyter Notebook，按由浅入深的顺序覆盖从信号处理入门到端到端 pipeline 的完整学习路径，适合在浏览器中边读边跑、逐步修改参数观察效果：

| Notebook | 主题 | 说明 |
|----------|------|------|
| [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) | 数据探索 | 加载 CWRU / 合成数据，绘制时域波形与频谱，熟悉 `BaseDataset` 接口与信号可视化。 |
| [`notebooks/02_signal_processing.ipynb`](notebooks/02_signal_processing.ipynb) | 信号处理 | 演示预处理、FFT / 包络谱 / 倒频谱、小波 / STFT / EMD / VMD 与 20 维统计特征提取。 |
| [`notebooks/03_feature_engineering.ipynb`](notebooks/03_feature_engineering.ipynb) | 特征工程 | 12+8 维特征提取、SelectKBest / RFECV / 相关性选择三种降维策略对比与重要性可视化。 |
| [`notebooks/04_model_training.ipynb`](notebooks/04_model_training.ipynb) | 模型训练 | SVM / RF / KNN / XGBoost / 1D-CNN / LSTM 横向对比，`get_model` 工厂接口与 `predict_batch` 批量预测。 |
| [`notebooks/05_interpretability.ipynb`](notebooks/05_interpretability.ipynb) | 可解释性 | 频谱与时频可视化、BPFI/BPFO/BSF/FTF 故障频率映射、SHAP summary / waterfall / dependence 归因图。 |
| [`notebooks/06_end_to_end_pipeline.ipynb`](notebooks/06_end_to_end_pipeline.ipynb) | 端到端 pipeline | 从原始数据到诊断报告的完整流程：加载 → 预处理 → 特征 → 防泄露分割 → 模型 → 评估 → 可视化。 |

> 提示：可通过 `docker compose up` 一键拉起预装好 Jupyter 的容器环境，或本地 `pip install -e ".[dev,web,interpret]"` 后运行 `jupyter lab notebooks/`。

## 项目架构图

```
vibkit/
├── cli.py                 # CLI 入口（vibkit --version / info / web）                        [v0.5]
├── data/                  # 数据加载与统一接口 + 防泄露分割
│   ├── base.py            #   BaseDataset 抽象基类
│   ├── cwru.py            #   CWRULoader
│   ├── phm.py             #   PHMLoader
│   ├── ims.py             #   IMSLoader
│   ├── xjtu.py            #   XJTULoader
│   └── splitter.py        #   防数据泄露分割（segment/bearing/cross_load/cross_dataset）  [v0.3]
├── signal/                # 信号处理（17 个函数）
│   ├── preprocess.py      #   预处理（去趋势/去噪/归一化/重采样/分段）
│   ├── freq_domain.py     #   频域分析（FFT/包络谱/功率谱/倒频谱/阶次谱）
│   ├── time_freq.py       #   时频分析（STFT/小波/小波包/EMD/VMD）
│   └── stats.py           #   统计特征（12 时域 + 8 频域）
├── features/              # 特征工程                                                [v0.3]
│   ├── time_features.py   #   时域特征提取（12 维）
│   ├── freq_features.py   #   频域特征提取（8 维）
│   └── selector.py        #   特征选择（SelectKBest / RFECV / 相关性分析）
├── models/                # 诊断模型                                                 [v0.3]
│   ├── base.py            #   BaseModel 抽象基类（train/predict/evaluate/save/load/get_params）
│   ├── traditional.py     #   SVM / RF / KNN / XGBoost
│   ├── cnn.py             #   1D-CNN（PyTorch，可选）
│   ├── lstm.py            #   LSTM + Attention（PyTorch，可选）
│   └── __init__.py        #   MODEL_REGISTRY + get_model(name)
├── experiments/           # 实验框架                                                  [v0.3]
│   ├── runner.py          #   ExperimentRunner（YAML 驱动，k 折 CV，多模型对比）
│   ├── report.py          #   报告生成（Markdown + CSV）
│   ├── cross_analysis.py  #   泛化差距分析（跨工况/跨数据集）
│   └── config_template.yaml
├── interpret/             # 可解释性（频谱可视化 + SHAP 归因 + 故障频率映射）            [v0.4]
│   ├── spectrum.py        #   6 个频谱/时频可视化函数（波形/FFT/包络谱/小波/STFT/EMD）
│   ├── shap_explainer.py  #   SHAP 模型归因（Tree/Deep/Gradient Explainer 自动选择）
│   └── fault_map.py       #   轴承故障特征频率计算（BPFI/BPFO/BSF/FTF）+ 综合诊断图
├── web/                   # Web 诊断仪表板（Flask，可选依赖）                            [v0.4]
│   ├── app.py             #   create_app() 应用工厂 + 7 个路由（页面 + JSON API）
│   ├── diagnose.py        #   DiagnosisService（框架无关的诊断 pipeline）
│   ├── templates/         #   Jinja2 模板（base/index/upload/results）
│   └── static/            #   静态资源（Bootstrap 5 / Chart.js / 自定义 CSS/JS）
└── utils/                 # 配置、日志、评估指标
    ├── config.py          #   Config（YAML 序列化）
    ├── logger.py          #   彩色 logger
    └── metrics.py         #   accuracy / P/R/F1 / 混淆矩阵 / classification_report
```

子包边界清晰、职责单一：`vibkit.data` 负责数据加载与防泄露分割，`vibkit.signal` 负责信号处理与基础统计特征，`vibkit.features` 负责特征工程与选择，`vibkit.models` 负责诊断模型训练与评估，`vibkit.experiments` 负责实验编排与报告，`vibkit.interpret` 负责频谱可视化与 SHAP 归因（v0.4），`vibkit.web` 提供基于 Flask 的诊断仪表板（v0.4，可选依赖），`vibkit.utils` 提供配置、日志与评估指标等基础设施；`vibkit.cli`（v0.5 新增）作为顶层命令行入口，可调用 `vibkit.web` 启动仪表板或打印环境信息。各子包可独立导入使用，详见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 支持的数据集

| 名称 | 来源机构 | 采样率 | 规模 | 故障模式 |
|------|----------|--------|------|----------|
| **CWRU** | 凯斯西储大学（Case Western Reserve University） | 12 kHz / 48 kHz | 4 种载荷 × 多种故障直径（0.007–0.028 英寸） | 正常、内圈故障、外圈故障、滚动体故障 |
| **PHM** | PHM Society 数据挑战赛（2009/2010） | 64 kHz | 3 种转速 × 2 种载荷，含寿命数据 | 正常、齿面磨损、断齿、缺齿（齿轮箱） |
| **IMS** | 辛辛那提大学智能维护系统中心（IMS Center） | 20 kHz | 3 组全寿命试验，每组 4 个轴承运行至失效 | 正常、外圈磨损、内圈磨损、滚动体磨损 |
| **XJTU-SY** | 西安交通大学与 Schaeffler 联合发布 | 25.6 kHz | 15 种工况，15 个轴承运行至失效 | 内圈故障、外圈故障、滚动体故障、混合故障 |

> 所有数据集的原始版权属于其发布机构，用户需自行遵守各数据集的使用协议。VibKit 仅提供加载工具，不分发原始数据。

## 信号处理方法列表

VibKit 的 `vibkit.signal` 子包共提供 17 个函数，按分析维度分为四个模块：

### 预处理（`preprocess.py`）

| 函数 | 功能简述 |
|------|----------|
| `resample(signal, fs_original, fs_target)` | 重采样至目标采样率 |
| `remove_trend(signal, method)` | 去趋势（去除直流/低频漂移） |
| `denoise(signal, method)` | 去噪（小波/中值/Savitzky-Golay 等） |
| `normalize(signal, method)` | 归一化（z-score / min-max / max-abs） |
| `segment(signal, window_size, overlap)` | 信号分段（滑窗切片） |

### 频域分析（`freq_domain.py`）

| 函数 | 功能简述 |
|------|----------|
| `fft(signal, fs)` | 单边 FFT 幅值谱 |
| `power_spectrum(signal, fs)` | 功率谱（Welch 法） |
| `envelope_spectrum(signal, fs)` | 包络谱（Hilbert 解调 + FFT） |
| `cepstrum(signal)` | 倒频谱（用于周期性冲击检测） |
| `order_spectrum(signal, fs, shaft_rpm)` | 阶次谱（变频/变速工况下的阶次分析） |

### 时频分析（`time_freq.py`）

| 函数 | 功能简述 |
|------|----------|
| `stft(signal, fs, nperseg, noverlap)` | 短时傅里叶变换 |
| `wavelet_decompose(signal, wavelet, level)` | 离散小波分解（多尺度分解） |
| `wavelet_packet(signal, wavelet, level)` | 小波包分解（更细的频带划分） |
| `emd(signal, max_imf)` | 经验模态分解（EMD，自适应分解为 IMF） |
| `vmd(signal, alpha, k)` | 变分模态分解（VMD，较 EMD 更稳健） |

### 统计特征（`stats.py`）

| 函数 | 功能简述 |
|------|----------|
| `time_domain_features(signal)` | 时域 12 维特征（均值、方差、RMS、峰值、峭度、偏度、裕度因子、波形因子、脉冲因子、峰值因子、余弦相似度、能量） |
| `frequency_domain_features(magnitude, freqs)` | 频域 8 维特征（频率重心、频率方差、频率均方根、频率峰值、频率偏度、频率峭度、谱熵、能量比） |

## 使用场景

- **轴承故障诊断**：基于 CWRU/IMS/XJTU-SY 数据集，使用包络谱提取轴承故障特征频率（BPFO/BPFI/BSF/FTF），结合 `vibkit.features` 的 20 维统计特征训练 SVM/RF/CNN 分类器，并通过 `bearing_split` / `cross_load_split` 严谨评估模型在未见轴承或未见工况下的泛化能力。
- **齿轮箱状态监测**：基于 PHM 齿轮箱数据集，使用倒频谱与阶次谱分析变速工况下的齿轮啮合频率与边带，监测齿面磨损、断齿等异常。
- **剩余寿命预测**：基于 IMS、XJTU-SY 全寿命退化数据，提取时域 RMS 与峭度等趋势特征，结合退化轨迹建模预测轴承剩余使用寿命（RUL）。
- **研究复现与基线对比**：为旋转机械故障诊断论文提供标准化的数据加载、特征提取与防数据泄露评估工具。`ExperimentRunner` 支持通过一份 YAML 配置横向对比多模型在多种分割协议下的表现，并自动生成含泛化差距分析的报告，避免因数据预处理或分割方式差异导致的实验结果偏差。

## 开发计划路线图

| 版本 | 状态 | 计划内容 |
|------|------|----------|
| **v0.2** | ✅ 已完成 | 实现数据加载子包（4 个 Loader + 合成数据生成）、信号处理子包（17 个函数）、工具子包（Config/logger/metrics）、pytest 测试套件与可视化示例 |
| **v0.3** | ✅ 已完成 | 特征工程子包（12+8 维特征 + SelectKBest/RFECV/相关性选择）、诊断模型子包（SVM/RF/KNN/XGBoost + 1D-CNN/LSTM-Attention，统一 `BaseModel` + `get_model` 注册表）、防数据泄露分割（segment/bearing/cross_load/cross_dataset 四协议）、实验框架（YAML 驱动 `ExperimentRunner` + Markdown/CSV 报告 + 泛化差距分析） |
| **v0.4** | ✅ 已完成 | 可解释性子包（`vibkit.interpret`：6 个频谱/时频可视化函数 + SHAP 模型归因 + BPFI/BPFO/BSF/FTF 故障特征频率映射，共 13 个公开函数）、Web 诊断仪表板子包（`vibkit.web`：Flask 工厂模式应用 + 7 个路由 + Bootstrap 5 前端 + 拖拽上传 CSV/MAT + Base64 内嵌可视化 + JSON API）、配套 `examples/04_interpretability_demo.py` 与 `examples/05_web_app_demo.py` |
| **v0.5** | ✅ 已完成（当前版本） | 工程化完善与发布准备：CLI 入口（`vibkit --version` / `info` / `web`）、Docker 多阶段构建与 `docker-compose.yml`、CI/CD 升级（Python 3.10–3.12 矩阵 + ruff format + Codecov）、Sphinx API 文档与 GitHub Pages 部署、6 个示例 Notebook、`CHANGELOG.md`、`.pre-commit-config.yaml`、numba JIT 可选加速（`[perf]` extras）、`predict_batch(X)` 批量预测、Web 后台异步任务、Issue/PR 模板与覆盖率门禁 |
| **v0.6** | 📋 计划中 | 扩展更多数据集（MFPT、Paderborn 等）、补充高级特征（包络谱峰度、谱峭度图）、引入 Transformer 诊断模型与迁移学习方法（DANN、MMD、CORAL、对抗训练），支持跨工况、跨设备迁移诊断并建立跨数据集迁移诊断的标准化 benchmark |
| **v1.0** | 📋 计划中 | 正式发布：完善文档、稳定 API、发布到 PyPI |

## 贡献

我们欢迎社区以任何形式参与 VibKit 的建设——包括提交 Bug 报告、功能建议、文档改进或代码贡献。

请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 了解开发环境搭建、提交规范与 PR 流程。提交 Issue 前请搜索是否已有相同问题，以减少重复。

## 引用

如果 VibKit 在您的研究中有所帮助，请考虑引用：

```bibtex
@misc{vibkit,
  title        = {VibKit: An Open-Source Python Toolkit for Vibration Signal Analysis and Fault Diagnosis},
  author       = {VibKit Contributors},
  year         = {2026},
  url          = {https://github.com/yizhehao/vibkit},
  note         = {Version 0.5.0}
}
```

## 许可证

本项目基于 [Apache License 2.0](LICENSE) 开源。任何使用、复制、修改与分发均须遵守该许可证条款。
