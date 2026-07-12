"""Shared pytest fixtures for VibKit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Return a seeded random generator."""
    return np.random.default_rng(42)


@pytest.fixture
def signal(rng: np.random.Generator) -> np.ndarray:
    """Return a synthetic 1D vibration signal of length 2048."""
    t = np.linspace(0, 1, 2048, endpoint=False)
    # 50 Hz sine + 120 Hz sine + noise.
    return (
        1.0 * np.sin(2 * np.pi * 50 * t)
        + 0.5 * np.sin(2 * np.pi * 120 * t)
        + 0.1 * rng.standard_normal(2048)
    )


@pytest.fixture
def fs() -> int:
    """Return the sampling rate used by the signal fixture."""
    return 2048


@pytest.fixture
def sample_signal() -> np.ndarray:
    """返回 fs=12000、长度 2048 的合成振动信号（固定种子）。"""
    np.random.seed(42)
    n = 2048
    fs = 12000
    t = np.arange(n) / fs
    sig = np.sin(2 * np.pi * 50 * t) + 0.1 * np.random.randn(n)
    return sig


@pytest.fixture
def sample_signal_fs() -> int:
    """返回 sample_signal fixture 对应的采样率 (12000 Hz)。"""
    return 12000


@pytest.fixture
def sample_cwru_data() -> dict:
    """返回模拟 CWRU .mat 格式的合成数据字典。"""
    np.random.seed(42)
    n = 2048
    de = np.sin(2 * np.pi * 50 * np.arange(n) / 12000) + 0.05 * np.random.randn(n)
    fe = np.cos(2 * np.pi * 50 * np.arange(n) / 12000) + 0.05 * np.random.randn(n)
    return {
        "DE": de,
        "FE": fe,
        "fs": 12000,
    }


@pytest.fixture
def trained_model():
    """训练一个小型 SVMClassifier（基于合成特征），返回已训练模型。"""
    from vibkit.models import get_model

    rng = np.random.default_rng(0)
    x0 = rng.standard_normal((10, 4)) * 0.3
    x1 = rng.standard_normal((10, 4)) * 0.3 + 5.0
    x2 = rng.standard_normal((10, 4)) * 0.3 + 10.0
    x = np.vstack([x0, x1, x2])
    y = np.array([0] * 10 + [1] * 10 + [2] * 10)

    model = get_model("svm", kernel="rbf", C=1.0)
    model.train(x, y)
    return model


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    """包装 pytest 内置 tmp_path，返回临时目录 Path 对象。"""
    return tmp_path
