"""Spectrum and time-frequency visualization utilities."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.signal import find_peaks

from vibkit.sigproc.freq_domain import envelope_spectrum, fft
from vibkit.sigproc.time_freq import emd, stft, wavelet_decompose


def plot_time_waveform(
    signal: np.ndarray,
    fs: float,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """绘制时域波形图。

    Args:
        signal: 一维输入信号。
        fs: 采样频率 (Hz)。
        ax: 可选的 matplotlib Axes 对象。若为 None，则创建新图。

    Returns:
        ``(fig, ax)`` 元组。
    """
    signal = np.asarray(signal, dtype=float)
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    t = np.arange(len(signal)) / fs
    ax.plot(t, signal, linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Time Waveform")
    return fig, ax


def plot_fft_spectrum(
    signal: np.ndarray,
    fs: float,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """绘制 FFT 幅值谱。

    Args:
        signal: 一维输入信号。
        fs: 采样频率 (Hz)。
        ax: 可选的 matplotlib Axes 对象。

    Returns:
        ``(fig, ax)`` 元组。
    """
    signal = np.asarray(signal, dtype=float)
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    freqs, magnitude = fft(signal, fs)
    ax.plot(freqs, magnitude, linewidth=0.8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_title("FFT Spectrum")
    return fig, ax


def plot_envelope_spectrum(
    signal: np.ndarray,
    fs: float,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """绘制包络谱，并自动标注前 5 个峰值频率。

    Args:
        signal: 一维输入信号。
        fs: 采样频率 (Hz)。
        ax: 可选的 matplotlib Axes 对象。

    Returns:
        ``(fig, ax)`` 元组。
    """
    signal = np.asarray(signal, dtype=float)
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    freqs, magnitude = envelope_spectrum(signal, fs)
    ax.plot(freqs, magnitude, linewidth=0.8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Envelope Spectrum")
    # Auto-annotate top 5 peaks with their frequency value.
    peaks_idx, _ = find_peaks(magnitude)
    if len(peaks_idx) > 0:
        top5 = peaks_idx[np.argsort(magnitude[peaks_idx])[-5:]]
        for idx in top5:
            ax.annotate(
                f"{freqs[idx]:.1f} Hz",
                xy=(freqs[idx], magnitude[idx]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )
    return fig, ax


def plot_wavelet_transform(
    signal: np.ndarray,
    wavelet: str = "db4",
    level: int = 4,
    ax: Axes | None = None,
) -> tuple[Figure, np.ndarray]:
    """绘制小波分解结果（近似 + 各层细节）的堆叠子图。

    若提供了 ``ax`` 则忽略，始终创建 ``level + 1`` 行新图。

    Args:
        signal: 一维输入信号。
        wavelet: 小波族名称（默认 ``"db4"``）。
        level: 分解层数。
        ax: 为保持 API 一致而保留，实际忽略。

    Returns:
        ``(fig, axes)`` 元组，axes 长度为 ``level + 1``，第 0 行为近似系数，
        其余依次为各层细节系数（由粗到细）。

    Raises:
        ImportError: 当 PyWavelets 未安装时，重新抛出带有清晰提示的异常。
    """
    signal = np.asarray(signal, dtype=float)
    try:
        approx, details = wavelet_decompose(signal, wavelet=wavelet, level=level)
    except ImportError as e:
        raise ImportError(
            "PyWavelets is required for plot_wavelet_transform. "
            "Install with: pip install PyWavelets"
        ) from e
    # squeeze=False ensures axes is always a 2D ndarray.
    fig, axes = plt.subplots(nrows=level + 1, squeeze=False)
    axes = axes[:, 0]
    axes[0].plot(approx, linewidth=0.8)
    axes[0].set_ylabel("Approx")
    for i, detail in enumerate(details):
        axes[i + 1].plot(detail, linewidth=0.8)
        axes[i + 1].set_ylabel(f"D{len(details) - i}")
    axes[-1].set_xlabel("Samples")
    return fig, axes


def plot_stft(
    signal: np.ndarray,
    fs: float,
    nperseg: int = 256,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """绘制短时傅里叶变换 (STFT) 时频图。

    Args:
        signal: 一维输入信号。
        fs: 采样频率 (Hz)。
        nperseg: 每段样本数。
        ax: 可选的 matplotlib Axes 对象。

    Returns:
        ``(fig, ax)`` 元组。
    """
    signal = np.asarray(signal, dtype=float)
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    freqs, times, zxx = stft(signal, fs=fs, nperseg=nperseg)
    pcm = ax.pcolormesh(times, freqs, np.abs(zxx), shading="auto")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("STFT")
    fig.colorbar(pcm, ax=ax, label="Magnitude")
    return fig, ax


def plot_emd(
    signal: np.ndarray,
    max_imf: int = 8,
    ax: Axes | None = None,
) -> tuple[Figure, np.ndarray]:
    """绘制经验模态分解 (EMD) 结果的堆叠子图。

    若提供了 ``ax`` 则忽略，始终创建 ``n_imf + 1`` 行新图。

    Args:
        signal: 一维输入信号。
        max_imf: 最大 IMF 数量。
        ax: 为保持 API 一致而保留，实际忽略。

    Returns:
        ``(fig, axes)`` 元组，第 0 行为原始信号，其余依次为各阶 IMF。
    """
    signal = np.asarray(signal, dtype=float)
    imfs = emd(signal, max_imf=max_imf)
    n_rows = len(imfs) + 1
    fig, axes = plt.subplots(nrows=n_rows, squeeze=False)
    axes = axes[:, 0]
    axes[0].plot(signal, linewidth=0.8)
    axes[0].set_ylabel("Original")
    for i, imf in enumerate(imfs):
        axes[i + 1].plot(imf, linewidth=0.8)
        axes[i + 1].set_ylabel(f"IMF{i + 1}")
    axes[-1].set_xlabel("Samples")
    return fig, axes
