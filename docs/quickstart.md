# 快速开始

VibKit 是一个端到端的工业振动信号智能诊断工具包。本指南在 5 分钟内带你完成
安装、数据合成、信号处理、特征提取与模型训练。

## 安装

VibKit 要求 Python ≥ 3.10。核心依赖（numpy / scipy / pandas / matplotlib /
scikit-learn / PyYAML）会随主包一起安装。

```bash
pip install vibkit
```

按需安装可选依赖：

```bash
pip install "vibkit[ml]"        # torch + xgboost（深度学习与梯度提升模型）
pip install "vibkit[web]"       # flask（Web 诊断仪表板）
pip install "vibkit[interpret]" # shap（可解释性）
pip install "vibkit[perf]"      # numba（JIT 加速）
pip install "vibkit[docs]"      # sphinx + myst-parser + rtd 主题
pip install "vibkit[dev]"       # pytest / ruff / mypy
```

开发模式安装：

```bash
git clone https://github.com/yizhehao/vibkit.git
cd vibkit
pip install -e ".[dev,ml,web,interpret]"
```

## 第一个示例

下面我们合成一段 CWRU 风格的轴承内圈故障信号，进行预处理、特征提取，并
训练一个 SVM 分类器。所有数据都是合成的，无需下载任何外部文件。

```python
import numpy as np
import vibkit
from vibkit.data.cwru import CWRULoader
from vibkit.signal import preprocess, freq_domain
from vibkit.features import extract_all_features
from vibkit.models import get_model

print("VibKit 版本:", vibkit.__version__)

fs = 12000  # 采样率 (Hz)

# 1. 合成 CWRU 风格的内圈故障信号
loader = CWRULoader(root="./data", fault_location="inner")
data = loader.generate_synthetic(n_samples=20, fs=fs, fault_type="inner")
signal = np.asarray(data["signals"][0], dtype=float)
print("信号形状:", signal.shape, "元信息:", data["metadata"])

# 2. 预处理：去噪 → 归一化 → 去趋势
denoised = preprocess.denoise(signal, method="wavelet")
normalized = preprocess.normalize(denoised, method="zscore")
clean = preprocess.remove_trend(normalized)

# 3. 提取 20 个时频域特征（12 时域 + 8 频域）
features = extract_all_features(clean, fs=fs)
print("特征数量:", len(features))
for k, v in list(features.items())[:5]:
    print(f"  {k} = {v:.4f}")

# 4. 查看频谱
freqs, mag = freq_domain.fft(clean, fs)
env_freqs, env_mag = freq_domain.envelope_spectrum(clean, fs)

# 5. 训练 SVM 分类器（用合成多类数据做演示）
X = np.array([[extract_all_features(preprocess.normalize(s), fs)[k]
               for k in features] for s in data["signals"]])
y = data["labels"]
model = get_model("svm", kernel="rbf", C=1.0)
model.train(X[:15], y[:15])
metrics = model.evaluate(X[15:], y[15:])
print("SVM 评估:", {k: v for k, v in metrics.items() if k != "confusion_matrix"})
```

## 模型工厂

`vibkit.models.get_model(name)` 返回 `BaseModel` 实例，统一接口：

| 名称      | 类                  | 依赖          |
|-----------|---------------------|---------------|
| `svm`     | `SVMClassifier`     | scikit-learn  |
| `rf`      | `RFClassifier`      | scikit-learn  |
| `knn`     | `KNNClassifier`     | scikit-learn  |
| `xgboost` | `XGBoostClassifier` | xgboost       |
| `cnn`     | `CNNClassifier`     | torch         |
| `lstm`    | `LSTMClassifier`    | torch         |

```python
from vibkit.models import get_model, MODEL_REGISTRY
print("已注册模型:", sorted(MODEL_REGISTRY))
model = get_model("rf", n_estimators=200, random_state=42)
model.train(X_train, y_train)
metrics = model.evaluate(X_test, y_test)
```

## 数据切分协议

`vibkit.data.splitter` 提供四种切分协议，从乐观到严格依次为：

| 模式             | 函数                  | 数据泄漏风险 | 评估含义             |
|------------------|-----------------------|--------------|----------------------|
| `segment`        | `segment_split`       | 高           | 乐观上界             |
| `bearing`        | `bearing_split`       | 无           | 严格（未见轴承）     |
| `cross_load`     | `cross_load_split`    | 无           | 跨工况泛化           |
| `cross_dataset`  | `cross_dataset_split` | 无           | 跨域泛化             |

```python
from vibkit.data.splitter import segment_split
split = segment_split(X, y, test_size=0.3, random_state=42)
print(split.metadata)
model.train(split.X_train, split.y_train)
metrics = model.evaluate(split.X_test, split.y_test)
```

## 下一步

- 进阶用法（自定义数据集 / 模型、实验配置、Docker 部署）见
  [advanced.md](advanced.md)。
- 完整可运行示例见 `examples/` 目录下的演示脚本。
- API 详细文档见 [API 参考](api/index.rst)。
- 交互式教程见 `notebooks/` 目录下的 6 个 Jupyter notebook。
