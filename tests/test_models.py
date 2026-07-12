"""Tests for vibkit.models (traditional, CNN, LSTM classifiers)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibkit.models import (
    BaseModel,
    KNNClassifier,
    RFClassifier,
    SVMClassifier,
    get_model,
)


def _make_3class_data() -> tuple[np.ndarray, np.ndarray]:
    """生成可分的 3 类小型分类数据 (30 samples x 5 features)."""
    rng = np.random.default_rng(42)
    x0 = rng.standard_normal((10, 5)) * 0.3
    x1 = rng.standard_normal((10, 5)) * 0.3 + 5.0
    x2 = rng.standard_normal((10, 5)) * 0.3 + 10.0
    x = np.vstack([x0, x1, x2])
    y = np.array([0] * 10 + [1] * 10 + [2] * 10)
    return x, y


def test_base_model_is_abstract() -> None:
    """BaseModel 为抽象类，直接实例化应抛出 TypeError。"""
    with pytest.raises(TypeError):
        BaseModel()


def test_svm_train_predict_evaluate(tmp_path: Path) -> None:
    """SVMClassifier 训练、预测、评估与保存/加载往返。"""
    x, y = _make_3class_data()
    model = SVMClassifier(kernel="rbf", C=1.0)
    model.train(x, y)
    preds = model.predict(x)
    assert preds.shape == (30,)
    metrics = model.evaluate(x, y)
    assert "accuracy" in metrics
    assert "f1" in metrics
    assert metrics["accuracy"] > 0.5
    path = tmp_path / "svm.pkl"
    model.save(str(path))
    model2 = SVMClassifier()
    model2.load(str(path))
    np.testing.assert_array_equal(preds, model2.predict(x))
    assert model.get_params()["kernel"] == "rbf"


def test_rf_train_predict_evaluate(tmp_path: Path) -> None:
    """RFClassifier 训练、预测、评估与保存/加载往返。"""
    x, y = _make_3class_data()
    model = RFClassifier(n_estimators=10)
    model.train(x, y)
    preds = model.predict(x)
    assert preds.shape == (30,)
    metrics = model.evaluate(x, y)
    assert "accuracy" in metrics
    assert "f1" in metrics
    assert metrics["accuracy"] > 0.5
    path = tmp_path / "rf.pkl"
    model.save(str(path))
    model2 = RFClassifier()
    model2.load(str(path))
    np.testing.assert_array_equal(preds, model2.predict(x))


def test_knn_train_predict_evaluate(tmp_path: Path) -> None:
    """KNNClassifier 训练、预测、评估与保存/加载往返。"""
    x, y = _make_3class_data()
    model = KNNClassifier(n_neighbors=3)
    model.train(x, y)
    preds = model.predict(x)
    assert preds.shape == (30,)
    metrics = model.evaluate(x, y)
    assert "accuracy" in metrics
    assert "f1" in metrics
    assert metrics["accuracy"] > 0.5
    path = tmp_path / "knn.pkl"
    model.save(str(path))
    model2 = KNNClassifier()
    model2.load(str(path))
    np.testing.assert_array_equal(preds, model2.predict(x))


def test_xgboost_optional(tmp_path: Path) -> None:
    """XGBoostClassifier 在 xgboost 未安装时跳过，否则训练/预测/保存加载。"""
    pytest.importorskip("xgboost")
    from vibkit.models.traditional import XGBoostClassifier

    x, y = _make_3class_data()
    model = XGBoostClassifier(n_estimators=10, max_depth=3)
    model.train(x, y)
    preds = model.predict(x)
    assert preds.shape == (30,)
    assert "accuracy" in model.evaluate(x, y)
    path = tmp_path / "xgb.pkl"
    model.save(str(path))
    model2 = XGBoostClassifier()
    model2.load(str(path))
    np.testing.assert_array_equal(preds, model2.predict(x))


def test_get_model_returns_correct_classes() -> None:
    """get_model 返回对应类实例。"""
    assert isinstance(get_model("svm"), SVMClassifier)
    assert isinstance(get_model("rf"), RFClassifier)
    assert isinstance(get_model("knn"), KNNClassifier)


def test_get_model_unknown_raises() -> None:
    """get_model 传入未知名称应抛出 ValueError。"""
    with pytest.raises(ValueError):
        get_model("unknown_name")


def test_cnn_optional() -> None:
    """CNNClassifier 在 torch 可用时进行 2 轮微训练并验证预测形状。"""
    pytest.importorskip("torch")
    from vibkit.models.cnn import CNNClassifier

    rng = np.random.default_rng(0)
    x = rng.standard_normal((20, 64)).astype(np.float32)
    y = np.array([0] * 7 + [1] * 7 + [2] * 6)
    model = CNNClassifier(epochs=2, batch_size=8)
    model.train(x, y)
    preds = model.predict(x)
    assert preds.shape == (20,)


def test_lstm_optional() -> None:
    """LSTMClassifier 在 torch 可用时进行 2 轮微训练并验证预测形状。"""
    pytest.importorskip("torch")
    from vibkit.models.lstm import LSTMClassifier

    rng = np.random.default_rng(0)
    x = rng.standard_normal((20, 64)).astype(np.float32)
    y = np.array([0] * 7 + [1] * 7 + [2] * 6)
    model = LSTMClassifier(epochs=2, batch_size=8, seq_len=64)
    model.train(x, y)
    preds = model.predict(x)
    assert preds.shape == (20,)
