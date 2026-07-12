# 高级用法

本指南涵盖 VibKit 的高级用法，包括自定义数据集与模型接入、实验配置、性能
调优与 Docker 部署。

## 自定义数据集接入

所有数据集加载器都继承自 `vibkit.data.base.BaseDataset`。要接入自己的数据
源，只需实现 `load_data()`、`get_metadata()` 等方法即可，并复用 VibKit
统一的下游 pipeline（切分、特征提取、模型训练）。

```python
from pathlib import Path
from typing import Any
import numpy as np
from vibkit.data.base import BaseDataset


class MyDataset(BaseDataset):
    """自定义振动数据集加载器。"""

    def __init__(self, root: str, sampling_rate: int = 25600) -> None:
        super().__init__(root, name="MyDataset")
        self.sampling_rate = sampling_rate

    def load_data(self) -> dict[str, Any]:
        root_path = Path(self.root)
        # 示例：扫描 root 下的 .npy 文件并组装成 (n_samples, n_points) 数组。
        files = sorted(root_path.glob("*.npy"))
        signals = np.stack([np.load(f) for f in files], axis=0)
        labels = np.array([self._label_from_name(f.name) for f in files])
        return {
            "signals": signals,
            "labels": labels,
            "metadata": self.get_metadata(),
        }

    def get_metadata(self) -> dict[str, Any]:
        return {"name": self.name, "root": self.root,
                "sampling_rate": self.sampling_rate}

    @staticmethod
    def _label_from_name(name: str) -> int:
        # 自定义文件名 → 标签映射。
        return 0 if "normal" in name.lower() else 1
```

接入后可直接配合 splitter 与模型使用：

```python
from vibkit.data.splitter import segment_split
from vibkit.models import get_model

data = MyDataset(root="./data/my").load_data()
split = segment_split(data["signals"], data["labels"],
                      test_size=0.3, random_state=42)
model = get_model("rf")
model.train(split.X_train, split.y_train)
print(model.evaluate(split.X_test, split.y_test))
```

## 自定义模型接入

模型继承 `vibkit.models.base.BaseModel` 并实现 6 个抽象方法（`train` /
`predict` / `evaluate` / `save` / `load` / `get_params`），然后注册到
`MODEL_REGISTRY` 即可通过 `get_model(name)` 工厂获取。

```python
from pathlib import Path
import pickle
from typing import Any
import numpy as np
from vibkit.models.base import BaseModel
from vibkit.models import MODEL_REGISTRY
from vibkit.utils.metrics import accuracy, confusion_matrix, precision_recall_f1


class LogisticRegressionClassifier(BaseModel):
    """简单的逻辑回归分类器（多分类 one-vs-rest，sklearn 风格 API）。"""

    def __init__(self, C: float = 1.0, **kwargs: Any) -> None:
        self.params = {"C": C, **kwargs}
        from sklearn.linear_model import LogisticRegression
        self.model = LogisticRegression(C=C, max_iter=1000, **kwargs)

    def train(self, X_train, y_train) -> None:
        self.model.fit(X_train, y_train)

    def predict(self, X_test) -> np.ndarray:
        return self.model.predict(X_test)

    def evaluate(self, X_test, y_test) -> dict[str, Any]:
        y_pred = self.predict(X_test)
        p, r, f1 = precision_recall_f1(
            np.asarray(y_test), y_pred,
            average="macro" if len(np.unique(y_test)) > 2 else "binary",
        )
        return {
            "accuracy": accuracy(np.asarray(y_test), y_pred),
            "precision": p, "recall": r, "f1": f1,
            "confusion_matrix": confusion_matrix(np.asarray(y_test), y_pred).tolist(),
        }

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)

    def get_params(self) -> dict[str, Any]:
        return dict(self.params)


# 注册到工厂
MODEL_REGISTRY["logreg"] = LogisticRegressionClassifier

# 现在可以通过 get_model 使用
from vibkit.models import get_model
model = get_model("logreg", C=0.5)
```

## 实验配置详解

`vibkit.experiments.ExperimentRunner` 接受 YAML 配置文件，批量执行
多模型 × 多切分协议的对比实验。

```yaml
# experiment.yaml
experiment:
  split_modes: [segment, bearing, cross_load]
  cv_folds: 1
  random_seed: 42

models:
  - name: svm
    params: {kernel: rbf, C: 1.0}
  - name: rf
    params: {n_estimators: 100, random_state: 42}
  - name: knn
    params: {n_neighbors: 5}
```

四种 `split_modes` 的语义：

| 模式           | 必需参数                                       | 评估含义           |
|----------------|------------------------------------------------|--------------------|
| `segment`      | 无（默认 `test_size=0.3`）                     | 乐观上界           |
| `bearing`      | `bearing_ids`（每个样本的轴承 ID）             | 严格（未见轴承）   |
| `cross_load`   | `load_ids`（每个样本的工况 ID）                | 跨工况泛化         |
| `cross_dataset`| `X_target` / `y_target`（目标域特征与标签）    | 跨域泛化           |

```python
from vibkit.experiments import ExperimentRunner

runner = ExperimentRunner.from_yaml("experiment.yaml")
results = runner.run(
    X, y,
    bearing_ids=bearing_ids,    # 用于 bearing 模式
    load_ids=load_ids,          # 用于 cross_load 模式
    X_target=X_target, y_target=y_target,  # 用于 cross_dataset 模式
)
results.save("results.json")
runner.generate_report("experiment_report.md")
```

结果会以 `ModelResult` 列表保存到 `ExperimentResults`，并自动生成 Markdown
报告；`vibkit.experiments.cross_analysis` 还提供跨工况与跨数据集的泛化
差距分析及可视化。

## 性能调优

### Numba JIT 加速（可选）

安装 `vibkit[perf]` 后，部分 inner-loop 函数会自动启用 numba JIT：

```bash
pip install "vibkit[perf]"
```

### 批量预测

模型 `predict` 接受整个特征矩阵，无需逐样本循环：

```python
preds = model.predict(X_test)  # 一次性推理整个测试集
```

### 异步 Web 任务

`vibkit.web.app.create_app()` 返回的 Flask app 默认同步处理诊断请求。
在生产环境可用 gunicorn 多 worker 部署，或在调用 `DiagnosisService` 时
配合 `concurrent.futures.ThreadPoolExecutor` 实现后台异步任务：

```python
from concurrent.futures import ThreadPoolExecutor
from vibkit.web import DiagnosisService

service = DiagnosisService(model_path="model.pkl")
executor = ThreadPoolExecutor(max_workers=4)

def submit(signal):
    return executor.submit(service.diagnose, signal)
```

## Docker 部署

VibKit 仓库根目录提供 `Dockerfile` 与 `docker-compose.yml`。

### 构建镜像

```bash
docker build -t vibkit:latest .
```

### 启动 Web 仪表板服务

```bash
docker-compose up -d
```

`docker-compose.yml` 默认暴露 5000 端口，可访问
`http://localhost:5000` 进行振动信号上传与诊断。

### 在容器中运行实验

```bash
docker run --rm -v $(pwd)/data:/data -v $(pwd)/results:/results \
    vibkit:latest vibkit run --config /data/experiment.yaml --output /results
```

### 自定义镜像

如需在镜像中预装 PyTorch / shap 等可选依赖，可基于官方镜像扩展：

```dockerfile
FROM vibkit:latest
RUN pip install torch shap PyWavelets numba
```
