"""Tests for vibkit.features (time/freq feature extraction and selectors)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vibkit.features import (
    clearance_factor,
    crest_factor,
    extract_all_features,
    extract_freq_features,
    extract_time_features,
    feature_correlation,
    frequency_center,
    impulse_factor,
    kurtosis,
    margin_factor,
    mean,
    msf,
    peak,
    peak_to_peak,
    plot_feature_importance,
    recursive_feature_elimination,
    rms,
    rmsf,
    select_k_best,
    shape_factor,
    skewness,
    variance,
)


def _make_classification_data() -> tuple[np.ndarray, np.ndarray]:
    """生成可分的小型分类数据 (40 samples x 6 features, binary)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((40, 6))
    y = (x[:, 0] > 0).astype(int)
    return x, y


def test_mean_basic() -> None:
    """mean([1,2,3,4,5]) 应等于 3.0。"""
    sig = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert mean(sig) == pytest.approx(3.0)


def test_variance_basic() -> None:
    """variance([1,2,3,4,5]) 应等于 2.0。"""
    sig = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert variance(sig) == pytest.approx(2.0)


def test_rms_basic() -> None:
    """rms([1,-1,1,-1]) 应等于 1.0。"""
    sig = np.array([1.0, -1.0, 1.0, -1.0])
    assert rms(sig) == pytest.approx(1.0)


def test_peak_basic() -> None:
    """peak 返回最大绝对值。"""
    sig = np.array([1.0, -2.0, 3.0, -4.0])
    assert peak(sig) == pytest.approx(4.0)


def test_peak_to_peak_basic() -> None:
    """peak_to_peak([1,2,3,4,5]) 应等于 4.0。"""
    sig = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert peak_to_peak(sig) == pytest.approx(4.0)


def test_kurtosis_finite() -> None:
    """kurtosis 返回有限浮点数。"""
    sig = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    val = kurtosis(sig)
    assert isinstance(val, float)
    assert np.isfinite(val)


def test_skewness_symmetric() -> None:
    """对称信号的 skewness 应接近 0。"""
    sig = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(skewness(sig)) < 1e-9


def test_crest_factor_basic() -> None:
    """crest_factor([1,-1,1,-1]) = peak/rms = 1.0。"""
    sig = np.array([1.0, -1.0, 1.0, -1.0])
    assert crest_factor(sig) == pytest.approx(1.0)


def test_impulse_factor_positive() -> None:
    """impulse_factor 返回正浮点数。"""
    sig = np.array([1.0, -2.0, 3.0, -4.0, 5.0])
    val = impulse_factor(sig)
    assert isinstance(val, float)
    assert val > 0.0


def test_margin_factor_positive() -> None:
    """margin_factor 返回正浮点数。"""
    sig = np.array([1.0, -2.0, 3.0, -4.0, 5.0])
    val = margin_factor(sig)
    assert isinstance(val, float)
    assert val > 0.0


def test_shape_factor_positive() -> None:
    """shape_factor 返回正浮点数。"""
    sig = np.array([1.0, -2.0, 3.0, -4.0, 5.0])
    val = shape_factor(sig)
    assert isinstance(val, float)
    assert val > 0.0


def test_clearance_factor_positive() -> None:
    """clearance_factor 返回正浮点数。"""
    sig = np.array([1.0, -2.0, 3.0, -4.0, 5.0])
    val = clearance_factor(sig)
    assert isinstance(val, float)
    assert val > 0.0


def test_extract_time_features_has_12_fields() -> None:
    """extract_time_features 返回含 12 个字段的数据对象。"""
    sig = np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0])
    feats = extract_time_features(sig)
    expected = [
        "mean",
        "variance",
        "rms",
        "peak",
        "peak_to_peak",
        "kurtosis",
        "skewness",
        "crest_factor",
        "impulse_factor",
        "margin_factor",
        "shape_factor",
        "clearance_factor",
    ]
    for name in expected:
        assert hasattr(feats, name), f"missing field: {name}"


def test_freq_features_finite_positive() -> None:
    """frequency_center / msf / rmsf 对 60Hz 正弦信号返回有限正值。"""
    fs = 12000.0
    t = np.linspace(0, 1, 2048, endpoint=False)
    sig = np.sin(2 * np.pi * 60.0 * t)
    fc_val = frequency_center(sig, fs)
    msf_val = msf(sig, fs)
    rmsf_val = rmsf(sig, fs)
    assert np.isfinite(fc_val) and fc_val > 0.0
    assert np.isfinite(msf_val) and msf_val > 0.0
    assert np.isfinite(rmsf_val) and rmsf_val > 0.0


def test_extract_freq_features_has_8_fields() -> None:
    """extract_freq_features 返回含 8 个字段的数据对象。"""
    fs = 12000.0
    t = np.linspace(0, 1, 2048, endpoint=False)
    sig = np.sin(2 * np.pi * 60.0 * t)
    feats = extract_freq_features(sig, fs)
    expected = [
        "frequency_center",
        "frequency_variance",
        "rms_frequency",
        "rvf",
        "fc",
        "msf",
        "vf",
        "rmsf",
    ]
    for name in expected:
        assert hasattr(feats, name), f"missing field: {name}"


def test_extract_all_features_has_20_keys() -> None:
    """extract_all_features 返回含 20 个特征的 dict。"""
    fs = 12000.0
    t = np.linspace(0, 1, 2048, endpoint=False)
    sig = np.sin(2 * np.pi * 60.0 * t)
    feats = extract_all_features(sig, fs)
    assert isinstance(feats, dict)
    assert len(feats) == 20


def test_select_k_best_shape() -> None:
    """select_k_best 返回 (n_samples, k) 形状矩阵与索引数组。"""
    x, y = _make_classification_data()
    selected, indices = select_k_best(x, y, k=5)
    assert selected.shape == (40, 5)
    assert len(indices) == 5


def test_feature_correlation_symmetric() -> None:
    """feature_correlation 返回对称方阵，对角线约为 1.0。"""
    x, _ = _make_classification_data()
    corr = feature_correlation(x)
    assert corr.shape == (6, 6)
    assert np.allclose(corr, corr.T)
    assert np.allclose(np.diag(corr), 1.0)


def test_recursive_feature_elimination_indices() -> None:
    """recursive_feature_elimination 返回的特征索引数不超过总特征数。"""
    x, y = _make_classification_data()
    selected, indices = recursive_feature_elimination(x, y, n_features=3, cv=2)
    assert len(indices) <= 6
    assert selected.shape[0] == 40


def test_plot_feature_importance_no_raise(tmp_path: Path) -> None:
    """plot_feature_importance 不抛异常并返回重要性数组。"""
    import matplotlib

    matplotlib.use("Agg")
    x, y = _make_classification_data()
    out = tmp_path / "importance.png"
    importances = plot_feature_importance(x, y, output_path=str(out))
    assert importances.shape == (6,)
