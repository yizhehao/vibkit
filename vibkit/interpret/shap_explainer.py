"""SHAP-based model explanation utilities."""

# Feature matrices follow the scikit-learn convention of uppercase ``X``
# (e.g., ``X_train``, ``X_test``). Suppress pep8-naming N803/N806 so the
# standard ML API is not forced into lowercase.
# ruff: noqa: N803, N806

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

try:
    import shap

    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False


def _require_shap() -> None:
    """Raise ImportError if shap is not available."""
    if not _HAS_SHAP:
        raise ImportError(
            'shap is required for explain_model. Install with: pip install "vibkit[interpret]"'
        )


def _is_tree_model(model: Any) -> bool:
    """Detect tree ensembles (sklearn RF/GBDT, XGBoost) via feature_importances_."""
    if hasattr(model, "feature_importances_"):
        return True
    # Unwrap VibKit BaseModel wrappers (e.g. RFClassifier.model).
    inner = getattr(model, "model", None)
    return inner is not None and hasattr(inner, "feature_importances_")


def _is_torch_model(model: Any) -> bool:
    """Detect PyTorch nn.Module (also VibKit wrappers that hold one)."""
    inner = getattr(model, "model", model)
    if hasattr(inner, "parameters") and callable(inner.parameters):
        return True
    try:
        import torch

        return isinstance(inner, torch.nn.Module)
    except ImportError:
        return False


def explain_model(
    model: Any,
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, Any]:
    """使用 SHAP 解释任意模型。

    根据模型类型自动选择解释器：

    - 树模型（含 ``feature_importances_`` 或 RF/GB/XGB）→ ``TreeExplainer``
    - PyTorch 模型 → ``DeepExplainer``，失败则退回 ``GradientExplainer``
    - 其他（SVM/KNN 等）→ ``KernelExplainer``（用 50 个背景样本）

    Args:
        model: 待解释的模型（sklearn 估计器、VibKit BaseModel 包装器或
            torch.nn.Module）。
        X_train: 训练特征矩阵，形状 ``(n_samples, n_features)``。
        X_test: 待解释的特征矩阵，形状 ``(n_samples, n_features)``。

    Returns:
        ``(shap_values, explainer)``，其中 shap_values 形状为
        ``(n_samples, n_features)`` 的 numpy 数组。

    Raises:
        ImportError: 当 shap 未安装时。
    """
    _require_shap()
    inner = getattr(model, "model", model)

    if _is_tree_model(model):
        explainer = shap.TreeExplainer(inner)
        shap_values = explainer.shap_values(X_test)
    elif _is_torch_model(model):
        try:
            explainer = shap.DeepExplainer(inner, X_train[:100])
            shap_values = explainer.shap_values(X_test)
        except Exception:
            explainer = shap.GradientExplainer(inner, X_train[:100])
            shap_values = explainer.shap_values(X_test)
    else:
        background = shap.sample(X_train, 50) if len(X_train) > 50 else X_train
        explainer = shap.KernelExplainer(inner.predict, background)
        shap_values = explainer.shap_values(X_test)

    # Normalize shap_values to a 2D array of shape (n_samples, n_features).
    if isinstance(shap_values, list):
        # Multi-class outputs: take the first class for simplicity.
        shap_values = np.asarray(shap_values[0])
    else:
        shap_values = np.asarray(shap_values)
    # Some tree explainers return (n_samples, n_features, n_classes).
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]
    return shap_values, explainer


def plot_summary(
    shap_values: np.ndarray,
    features: np.ndarray,
    feature_names: list[str] | None = None,
    ax: Axes | None = None,
) -> Figure:
    """绘制 SHAP summary plot。

    Args:
        shap_values: SHAP 值数组。
        features: 对应的特征矩阵。
        feature_names: 可选的特征名列表。
        ax: 可选的 matplotlib Axes 对象。

    Returns:
        当前 matplotlib Figure 对象（通过 ``plt.gcf()`` 获取）。
    """
    _require_shap()
    shap.summary_plot(
        shap_values,
        features,
        feature_names=feature_names,
        show=False,
        ax=ax,
    )
    return plt.gcf()


def plot_waterfall(
    shap_values: np.ndarray,
    idx: int,
    feature_names: list[str] | None = None,
) -> tuple[Figure, Axes]:
    """绘制单个样本的 SHAP waterfall 图。

    优先使用 ``shap.plots.waterfall``；若不可用（例如输入是原始 numpy 数组
    而非 ``shap.Explanation``），则回退到手动绘制的正负贡献条形图。

    Args:
        shap_values: SHAP 值数组。
        idx: 待可视化的样本索引。
        feature_names: 可选的特征名列表。

    Returns:
        ``(fig, ax)`` 元组。
    """
    _require_shap()
    try:
        shap.plots.waterfall(shap_values[idx], show=False)
        fig = plt.gcf()
        ax = plt.gca()
    except Exception:
        # Fallback: manual bar chart of positive/negative contributions.
        fig, ax = plt.subplots()
        vals = np.asarray(shap_values[idx]).ravel()
        names = feature_names if feature_names is not None else [f"f{i}" for i in range(len(vals))]
        colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in vals]
        ax.barh(names, vals, color=colors)
        ax.set_xlabel("SHAP value")
        ax.set_title(f"Waterfall (sample {idx})")
        ax.axvline(0, color="k", linewidth=0.5)
    return fig, ax


def plot_dependence(
    shap_values: np.ndarray,
    feature_idx: int,
    features: np.ndarray | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """绘制 SHAP dependence plot。

    Args:
        shap_values: SHAP 值数组。
        feature_idx: 特征索引。
        features: 对应的特征矩阵。
        ax: 可选的 matplotlib Axes 对象。

    Returns:
        ``(fig, ax)`` 元组。
    """
    _require_shap()
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    shap.dependence_plot(
        feature_idx,
        shap_values,
        features,
        show=False,
        ax=ax,
    )
    return fig, ax
