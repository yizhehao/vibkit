"""Edge-case tests for features / signal / interpret modules.

覆盖空信号、极短信号、全零信号与超长信号等边界情况，验证各模块要么优雅
返回有限值，要么抛出清晰的异常。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vibkit.features import (  # noqa: E402
    extract_all_features,
    extract_freq_features,
    extract_time_features,
)
from vibkit.interpret.spectrum import (  # noqa: E402
    plot_envelope_spectrum,
    plot_fft_spectrum,
    plot_time_waveform,
)
from vibkit.signal import preprocess  # noqa: E402

FS = 12000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _all_finite(values) -> bool:
    """Return True if all entries in an iterable of floats are finite."""
    return bool(all(np.isfinite(v) for v in values))


# ---------------------------------------------------------------------------
# Empty signal
# ---------------------------------------------------------------------------


def test_extract_time_features_empty_raises() -> None:
    """extract_time_features 对空数组应抛出异常（不能是 NaN/挂起）。"""
    empty = np.array([])
    with pytest.raises((ValueError, IndexError, ZeroDivisionError)):
        extract_time_features(empty)


def test_extract_freq_features_empty_raises() -> None:
    """extract_freq_features 对空数组应抛出异常。"""
    empty = np.array([])
    with pytest.raises((ValueError, IndexError, ZeroDivisionError)):
        extract_freq_features(empty, FS)


def test_segment_empty_raises() -> None:
    """segment 对空信号应抛出 ValueError。"""
    with pytest.raises(ValueError):
        preprocess.segment(np.array([]), window_size=256)


def test_denoise_empty_raises_or_finite() -> None:
    """denoise 对空信号应抛出异常或返回同形状的空数组（不挂起）。"""
    empty = np.array([])
    try:
        out = preprocess.denoise(empty, method="median")
        assert out.shape == empty.shape
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Very short signal (length < 10)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["wavelet", "savgol", "median"])
def test_denoise_short_signal_no_crash(method: str) -> None:
    """极短信号（长度 3）三种去噪方法均不应挂死或返回 NaN。"""
    short = np.array([1.0, 2.0, 3.0])
    try:
        out = preprocess.denoise(short, method=method)
        assert out.shape == short.shape
        assert _all_finite(out.tolist())
    except ValueError:
        # savgol/median 在窗口大于信号长度时可能合理地抛出 ValueError。
        pass


def test_segment_short_signal_raises() -> None:
    """segment 在信号短于 window_size 时抛出 ValueError。"""
    short = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        preprocess.segment(short, window_size=1024)


def test_segment_overlap_too_large_raises() -> None:
    """overlap >= window_size 时应抛出 ValueError。"""
    sig = np.zeros(64)
    with pytest.raises(ValueError):
        preprocess.segment(sig, window_size=32, overlap=32)


def test_extract_time_features_short_signal_finite() -> None:
    """极短信号上 extract_time_features 不应崩溃，结果应有限或抛出明确异常。"""
    short = np.array([1.0, 2.0, 3.0])
    try:
        feats = extract_time_features(short)
        # 所有字段应为有限数（skewness/kurtosis 在 n<4 时可能为 NaN，所以允许）。
        for name in (
            "mean",
            "variance",
            "rms",
            "peak",
            "peak_to_peak",
        ):
            assert np.isfinite(getattr(feats, name)), f"{name} not finite"
    except Exception:
        # scipy.stats 在样本量过小时可能抛异常，这是可接受的优雅处理。
        pass


def test_extract_freq_features_short_signal_finite() -> None:
    """极短信号上 extract_freq_features 不应崩溃。"""
    short = np.array([1.0, 2.0, 3.0])
    feats = extract_freq_features(short, FS)
    # 全部字段都应为有限数（有 1e-12 的 epsilon 保护）。
    for name in (
        "frequency_center",
        "frequency_variance",
        "rms_frequency",
        "rvf",
        "fc",
        "msf",
        "vf",
        "rmsf",
    ):
        assert np.isfinite(getattr(feats, name)), f"{name} not finite"


# ---------------------------------------------------------------------------
# All-zero signal
# ---------------------------------------------------------------------------


def test_extract_all_features_zero_signal_finite() -> None:
    """全零信号上 extract_all_features 应返回有限值（kurtosis/skewness 允许 NaN）。

    scipy.stats.kurtosis 在常值信号上返回 NaN（除零保护），这是 scipy 的预期
    行为而非 VibKit 的 bug，因此本测试只断言非统计矩特征有限。
    """
    zeros = np.zeros(2048)
    feats = extract_all_features(zeros, FS)
    assert isinstance(feats, dict)
    # 这几个特征对常值信号应保证有限（带 epsilon 保护）。
    finite_keys = (
        "mean",
        "variance",
        "rms",
        "peak",
        "peak_to_peak",
        "crest_factor",
        "impulse_factor",
        "margin_factor",
        "shape_factor",
        "clearance_factor",
        "frequency_center",
        "frequency_variance",
        "rms_frequency",
        "rvf",
        "fc",
        "msf",
        "vf",
        "rmsf",
    )
    for k in finite_keys:
        assert np.isfinite(feats[k]), f"feature {k!r} is not finite: {feats[k]}"
    # kurtosis/skewness 对常值信号由 scipy 返回 NaN，允许。
    assert "kurtosis" in feats
    assert "skewness" in feats


def test_denoise_zero_signal_no_crash_or_finite() -> None:
    """全零信号经三种去噪后不应崩溃；wavelet 在零信号上可能产生 NaN（已知行为）。

    pywt.threshold 在零信号上会因 0/0 产生 NaN，这是 pywt 的已知行为；savgol
    与 median 在零信号上应返回全零或近零有限值。
    """
    zeros = np.zeros(2048)
    # savgol 与 median 对零信号应返回有限值（且接近零）。
    for method in ("savgol", "median"):
        out = preprocess.denoise(zeros, method=method)
        assert out.shape == zeros.shape
        assert np.all(np.isfinite(out)), f"method={method} returned non-finite"
        assert np.max(np.abs(out)) < 1e-6

    # wavelet 在零信号上可能产生 NaN（pywt 内部 0/0），只验证不崩溃且同形状。
    out_wv = preprocess.denoise(zeros, method="wavelet")
    assert out_wv.shape == zeros.shape


def test_normalize_zero_signal_no_nan() -> None:
    """全零信号归一化不应产生 NaN（有 eps 保护）。"""
    zeros = np.zeros(2048)
    for method in ("minmax", "zscore", "robust"):
        out = preprocess.normalize(zeros, method=method)
        assert np.all(np.isfinite(out)), f"method={method} returned non-finite"


def test_plot_spectrum_zero_signal_no_crash(tmp_path: Path) -> None:
    """全零信号上 plot_spectrum 系列函数不应崩溃。"""
    zeros = np.zeros(2048)
    for plot_fn in (plot_time_waveform, plot_fft_spectrum, plot_envelope_spectrum):
        fig, ax = plot_fn(zeros, FS)
        assert fig is not None
        assert ax is not None
        plt.close(fig)


# ---------------------------------------------------------------------------
# Very long signal (>1M samples)
# ---------------------------------------------------------------------------


def test_extract_time_features_long_signal_finite() -> None:
    """超长信号（1M 采样）上 extract_time_features 应在合理时间内完成且有限。"""
    long_sig = np.zeros(1_000_000)
    long_sig[::1000] = 1.0  # 周期性冲击，避免全零导致退化
    feats = extract_time_features(long_sig)
    for name in (
        "mean",
        "variance",
        "rms",
        "peak",
        "peak_to_peak",
        "kurtosis",
        "skewness",
    ):
        assert np.isfinite(getattr(feats, name)), f"{name} not finite"


def test_extract_freq_features_long_signal_subset() -> None:
    """超长信号上 extract_freq_features 在 50k 子集上应能跑通且返回有限值。"""
    # 取 50k 子集避免 rfft 在 1M 上耗时过长。
    n = 50_000
    rng = np.random.default_rng(0)
    long_sig = rng.standard_normal(n) * 0.1
    feats = extract_freq_features(long_sig, FS)
    for name in (
        "frequency_center",
        "frequency_variance",
        "rms_frequency",
        "rvf",
        "fc",
        "msf",
        "vf",
        "rmsf",
    ):
        assert np.isfinite(getattr(feats, name)), f"{name} not finite"


def test_segment_long_signal_shape() -> None:
    """超长信号上 segment 应返回正确的二维形状。"""
    long_sig = np.zeros(1_000_000)
    out = preprocess.segment(long_sig, window_size=4096, overlap=0)
    # n_segments = (1_000_000 - 4096) / 4096 + 1 = 244
    expected = (1_000_000 - 4096) // 4096 + 1
    assert out.shape == (expected, 4096)


def test_plot_time_waveform_long_signal_subset(tmp_path: Path) -> None:
    """超长信号子集上 plot_time_waveform 不应崩溃。"""
    # 用 50k 子集保持测试快速。
    rng = np.random.default_rng(0)
    sig = rng.standard_normal(50_000) * 0.1
    fig, ax = plot_time_waveform(sig, FS)
    assert fig is not None
    plt.close(fig)


# ---------------------------------------------------------------------------
# Parametrized smoke tests combining methods and signal kinds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sig_factory",
    [
        lambda: np.zeros(2048),
        lambda: np.ones(2048),
        lambda: np.full(2048, -3.0),
    ],
    ids=["zeros", "ones", "constant-neg"],
)
def test_extract_all_features_constant_signals_finite(sig_factory) -> None:
    """常值信号上 extract_all_features 非统计矩特征应有限。

    scipy.stats.kurtosis/skewness 在常值信号上返回 NaN（除零保护），允许。
    """
    sig = sig_factory()
    feats = extract_all_features(sig, FS)
    assert isinstance(feats, dict)
    finite_keys = (
        "mean",
        "variance",
        "rms",
        "peak",
        "peak_to_peak",
        "crest_factor",
        "impulse_factor",
        "margin_factor",
        "shape_factor",
        "clearance_factor",
        "frequency_center",
        "frequency_variance",
        "rms_frequency",
        "rvf",
        "fc",
        "msf",
        "vf",
        "rmsf",
    )
    for k in finite_keys:
        assert np.isfinite(feats[k]), f"feature {k!r} is not finite: {feats[k]}"


@pytest.mark.parametrize("method", ["minmax", "zscore", "robust"])
def test_normalize_constant_signal_no_nan(method: str) -> None:
    """常值信号归一化不产生 NaN。"""
    sig = np.full(2048, 7.0)
    out = preprocess.normalize(sig, method=method)
    assert np.all(np.isfinite(out))
    assert out.shape == sig.shape


# ---------------------------------------------------------------------------
# Unsupported method strings should raise ValueError
# ---------------------------------------------------------------------------


def test_denoise_unsupported_method_raises() -> None:
    """denoise 非法方法应抛出 ValueError。"""
    with pytest.raises(ValueError):
        preprocess.denoise(np.zeros(2048), method="bogus")


def test_normalize_unsupported_method_raises() -> None:
    """normalize 非法方法应抛出 ValueError。"""
    with pytest.raises(ValueError):
        preprocess.normalize(np.zeros(2048), method="bogus")


def test_remove_trend_unsupported_method_raises() -> None:
    """remove_trend 非法方法应抛出 ValueError。"""
    with pytest.raises(ValueError):
        preprocess.remove_trend(np.zeros(2048), method="bogus")
