"""Tests for vibkit.data.splitter (anti-leakage split protocols)."""

from __future__ import annotations

import numpy as np

from vibkit.data.splitter import (
    SplitResult,
    bearing_split,
    cross_dataset_split,
    cross_load_split,
    segment_split,
)


def _make_data(n: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """生成小型分类数据。"""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, 4))
    y = rng.integers(0, 3, size=n)
    return x, y


def test_segment_split_shapes_and_mode() -> None:
    """segment_split 返回 SplitResult，划分比例约为 0.7，mode 为 segment。"""
    x, y = _make_data(100)
    result = segment_split(x, y, test_size=0.3)
    assert isinstance(result, SplitResult)
    assert result.metadata["mode"] == "segment"
    assert result.X_train.shape[0] + result.X_test.shape[0] == 100
    assert abs(result.X_train.shape[0] / 100 - 0.7) < 0.05


def test_segment_split_metadata_field() -> None:
    """SplitResult 含可访问的 metadata 字段。"""
    x, y = _make_data(50)
    result = segment_split(x, y, test_size=0.3)
    assert hasattr(result, "metadata")
    assert isinstance(result.metadata, dict)


def test_bearing_split_disjoint() -> None:
    """bearing_split 的训练/测试轴承 ID 互不相交（防泄露关键检查）。"""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((60, 4))
    y = rng.integers(0, 3, size=60)
    bearing_ids = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3] * 6)
    result = bearing_split(x, y, bearing_ids, test_bearings=[2, 3])
    train_bearings = set(result.metadata["train_bearings"])
    test_bearings = set(result.metadata["test_bearings"])
    assert train_bearings.isdisjoint(test_bearings)
    assert test_bearings == {2, 3}


def test_cross_load_split_no_overlap() -> None:
    """cross_load_split 的训练/测试负载不重叠。"""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((60, 4))
    y = rng.integers(0, 3, size=60)
    load_ids = np.array([0] * 20 + [1] * 20 + [2] * 20)
    result = cross_load_split(x, y, load_ids, train_loads=[0, 1], test_loads=[2])
    train_loads = set(result.metadata["train_loads"])
    test_loads = set(result.metadata["test_loads"])
    assert train_loads.isdisjoint(test_loads)
    assert result.metadata["mode"] == "cross_load"


def test_cross_dataset_split_mode() -> None:
    """cross_dataset_split 返回 SplitResult，mode 为 cross_dataset。"""
    rng = np.random.default_rng(0)
    x_train = rng.standard_normal((30, 4))
    y_train = rng.integers(0, 3, size=30)
    x_test = rng.standard_normal((20, 4))
    y_test = rng.integers(0, 3, size=20)
    result = cross_dataset_split(x_train, y_train, x_test, y_test)
    assert isinstance(result, SplitResult)
    assert result.metadata["mode"] == "cross_dataset"
    assert result.X_train.shape[0] == 30
    assert result.X_test.shape[0] == 20
