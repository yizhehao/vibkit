"""Tests for the vibkit.signal processing functions.

使用 ``signal`` (长度 2048) 与 ``fs`` (2048) fixtures 验证 preprocess、
freq_domain、time_freq 与 stats 子模块下各函数的输出形状与基本行为。
"""

import numpy as np
import pytest

from vibkit.signal import freq_domain, preprocess, stats, time_freq


def test_denoise_wavelet(signal):
    """wavelet 去噪返回同形状数组。"""
    out = preprocess.denoise(signal, method="wavelet")
    assert out.shape == signal.shape


def test_denoise_savgol(signal):
    """savgol 去噪返回同形状数组。"""
    out = preprocess.denoise(signal, method="savgol")
    assert out.shape == signal.shape


def test_denoise_median(signal):
    """median 去噪返回同形状数组。"""
    out = preprocess.denoise(signal, method="median")
    assert out.shape == signal.shape


def test_denoise_invalid_method(signal):
    """非法 method 应抛出 ValueError。"""
    with pytest.raises(ValueError):
        preprocess.denoise(signal, method="invalid")


def test_normalize_minmax(signal):
    """minmax 归一化后值域约为 [0, 1]。"""
    out = preprocess.normalize(signal, method="minmax")
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_normalize_zscore(signal):
    """zscore 归一化后均值约为 0。"""
    out = preprocess.normalize(signal, method="zscore")
    assert abs(out.mean()) < 1e-6


def test_normalize_robust(signal):
    """robust 归一化返回同形状数组。"""
    out = preprocess.normalize(signal, method="robust")
    assert out.shape == signal.shape


def test_segment_shape(signal):
    """segment 应返回正确的 (n_segments, window_size) 形状。"""
    out = preprocess.segment(signal, 1024, 256)
    # n_segments = (2048 - 1024) // (1024 - 256) + 1 = 2
    n_segments = (2048 - 1024) // (1024 - 256) + 1
    assert out.shape == (n_segments, 1024)
    assert n_segments == 2


def test_segment_short_signal():
    """信号短于 window_size 应抛出 ValueError。"""
    short = np.array([1, 2, 3])
    with pytest.raises(ValueError):
        preprocess.segment(short, 1024)


def test_remove_trend_poly(signal):
    """poly 去趋势返回同形状数组。"""
    out = preprocess.remove_trend(signal, method="poly", order=1)
    assert out.shape == signal.shape


def test_remove_trend_mean(signal):
    """mean 去趋势后均值约为 0。"""
    out = preprocess.remove_trend(signal, method="mean")
    assert abs(out.mean()) < 1e-9


def test_resample(signal):
    """resample 应返回目标长度。"""
    out = preprocess.resample(signal, 2048, 1024)
    assert len(out) == 1024


def test_fft(signal, fs):
    """fft 返回的 freqs 长度应为 len//2+1。"""
    freqs, magnitude = freq_domain.fft(signal, fs)
    assert len(freqs) == 2048 // 2 + 1
    assert len(freqs) == len(magnitude)


def test_envelope_spectrum(signal, fs):
    """envelope_spectrum 返回等长的 freqs 与 env_mag。"""
    freqs, env_mag = freq_domain.envelope_spectrum(signal, fs)
    assert len(freqs) == len(env_mag)
    assert len(freqs) == 2048 // 2 + 1


def test_power_spectrum(signal, fs):
    """power_spectrum 返回等长的 freqs 与 psd。"""
    freqs, psd = freq_domain.power_spectrum(signal, fs)
    assert len(freqs) == len(psd)


def test_cepstrum(signal):
    """cepstrum 返回 1D 数组，长度等于输入。"""
    out = freq_domain.cepstrum(signal)
    assert out.ndim == 1
    assert len(out) == 2048


def test_order_spectrum(signal, fs):
    """order_spectrum 返回 (orders, mag)，orders[0] 应为 0。"""
    orders, mag = freq_domain.order_spectrum(signal, fs, rpm=1797)
    assert orders[0] == 0.0
    assert len(orders) == len(mag)


def test_wavelet_decompose(signal):
    """wavelet_decompose 返回 details 长度等于 level。"""
    approx, details = time_freq.wavelet_decompose(signal, wavelet="db4", level=4)
    assert len(details) == 4


def test_wavelet_packet(signal):
    """wavelet_packet 返回非空 dict。"""
    result = time_freq.wavelet_packet(signal, wavelet="db4", level=3)
    assert isinstance(result, dict)
    assert len(result) > 0


def test_emd(signal):
    """emd 返回 list，长度 >= 1。"""
    imfs = time_freq.emd(signal, max_imf=3)
    assert isinstance(imfs, list)
    assert len(imfs) >= 1


def test_vmd(signal):
    """vmd 返回 shape (K, len(signal))。"""
    modes = time_freq.vmd(signal, K=3)
    assert modes.shape == (3, 2048)


def test_stft(signal, fs):
    """stft 返回 Zxx shape 为 (len(freqs), len(times))。"""
    freqs, times, zxx = time_freq.stft(signal, fs, nperseg=256)
    assert zxx.shape == (len(freqs), len(times))


def test_time_domain_features(signal):
    """time_domain_features 返回含 12 个字段的 dataclass，rms > 0。"""
    feats = stats.time_domain_features(signal)
    expected_fields = [
        "mean",
        "std",
        "rms",
        "peak",
        "kurtosis",
        "skewness",
        "shape_factor",
        "crest_factor",
        "impulse_factor",
        "margin_factor",
        "clearance_factor",
        "variance",
    ]
    for name in expected_fields:
        assert hasattr(feats, name)
    assert feats.rms > 0


def test_frequency_domain_features(signal, fs):
    """frequency_domain_features 返回含 8 个字段的 dataclass，frequency_rms > 0。"""
    feats = stats.frequency_domain_features(signal, fs)
    expected_fields = [
        "frequency_center",
        "frequency_variance",
        "frequency_rms",
        "rvf",
        "fc",
        "msf",
        "vf",
        "rmsf",
    ]
    for name in expected_fields:
        assert hasattr(feats, name)
    assert feats.frequency_rms > 0
