"""Bearing fault frequency computation and diagnosis visualization."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from vibkit.interpret.spectrum import (
    plot_envelope_spectrum,
    plot_fft_spectrum,
    plot_time_waveform,
)
from vibkit.sigproc.freq_domain import fft

# Maps fault_type -> (output frequency key, human-readable formula string).
_FAULT_FORMULAS: dict[str, tuple[str, str]] = {
    "inner": ("BPFI", "BPFI = (N/2)*fs*(1+(Bd/Pd)*cos(alpha))"),
    "outer": ("BPFO", "BPFO = (N/2)*fs*(1-(Bd/Pd)*cos(alpha))"),
    "ball": ("BSF", "BSF = (Pd/(2*Bd))*fs*(1-((Bd/Pd)*cos(alpha))**2)"),
    "cage": ("FTF", "FTF = (1/2)*fs*(1-(Bd/Pd)*cos(alpha))"),
}


def compute_fault_frequency(
    fault_type: str,
    bearing_params: dict[str, float],
) -> dict[str, float | str]:
    """根据标准 SKF 公式计算轴承故障特征频率。

    Args:
        fault_type: 故障类型，可选 ``'inner'`` (BPFI)、``'outer'`` (BPFO)、
            ``'ball'`` (BSF) 或 ``'cage'`` (FTF)。
        bearing_params: 轴承参数字典，包含键：
            ``N``（球数）、``Bd``（球径）、``Pd``（节径）、
            ``alpha``（接触角，单位为度）、``shaft_freq``（轴频，Hz）。

    Returns:
        包含故障频率键（如 ``'BPFO'``）和 ``'formula'`` 字符串的字典，
        例如 ``{'BPFO': 107.36, 'formula': 'BPFO = ...'}``。

    Raises:
        ValueError: 当 ``fault_type`` 不在支持列表中时。
    """
    key = fault_type.lower()
    if key not in _FAULT_FORMULAS:
        raise ValueError(
            f"Unknown fault_type: {fault_type!r}. Expected one of: {sorted(_FAULT_FORMULAS)}"
        )
    freq_name, formula = _FAULT_FORMULAS[key]
    n = float(bearing_params["N"])
    bd = float(bearing_params["Bd"])
    pd = float(bearing_params["Pd"])
    alpha = np.deg2rad(float(bearing_params["alpha"]))
    fs = float(bearing_params["shaft_freq"])

    ratio = bd / pd * np.cos(alpha)
    if key == "inner":
        value = (n / 2.0) * fs * (1.0 + ratio)
    elif key == "outer":
        value = (n / 2.0) * fs * (1.0 - ratio)
    elif key == "ball":
        value = (pd / (2.0 * bd)) * fs * (1.0 - ratio**2)
    else:  # cage
        value = 0.5 * fs * (1.0 - ratio)

    return {freq_name: float(value), "formula": formula}


def plot_fault_diagnosis(
    signal: np.ndarray,
    fs: float,
    fault_type: str,
    bearing_params: dict[str, float],
    fig: Figure | None = None,
) -> tuple[Figure, np.ndarray]:
    """绘制三行故障诊断图：时域波形 + FFT 谱 + 包络谱，并标注故障频率。

    FFT 谱和包络谱上以红色虚线标出计算得到的故障特征频率。

    Args:
        signal: 一维输入信号。
        fs: 采样频率 (Hz)。
        fault_type: 故障类型（传给 ``compute_fault_frequency``）。
        bearing_params: 轴承参数字典。
        fig: 可选的 matplotlib Figure 对象；若为 None 则创建新图。

    Returns:
        ``(fig, axes)`` 元组，axes 为长度 3 的数组。
    """
    signal = np.asarray(signal, dtype=float)
    if fig is None:
        fig, axes = plt.subplots(nrows=3, figsize=(8, 8))
    else:
        axes = fig.subplots(nrows=3)
    axes = np.atleast_1d(axes)

    fault = compute_fault_frequency(fault_type, bearing_params)
    freq_name = next(k for k in fault if k != "formula")
    fault_freq = float(fault[freq_name])
    label = f"{freq_name}={fault_freq:.1f}Hz"

    plot_time_waveform(signal, fs, ax=axes[0])

    plot_fft_spectrum(signal, fs, ax=axes[1])
    axes[1].axvline(fault_freq, color="r", linestyle="--", linewidth=1.2, label=label)
    axes[1].legend(loc="best", fontsize=8)

    plot_envelope_spectrum(signal, fs, ax=axes[2])
    axes[2].axvline(fault_freq, color="r", linestyle="--", linewidth=1.2, label=label)
    axes[2].legend(loc="best", fontsize=8)

    fig.tight_layout()
    return fig, axes


def compare_fault_modes(
    signals_dict: dict[str, np.ndarray],
    fs: float,
    fig: Figure | None = None,
) -> tuple[Figure, Axes]:
    """在同一张图上叠加绘制多种故障模式的 FFT 幅值谱。

    Args:
        signals_dict: 故障名 → 一维信号数组的映射，例如
            ``{'Normal': sig1, 'Inner Race': sig2, ...}``。
        fs: 采样频率 (Hz)。
        fig: 可选的 matplotlib Figure 对象；若为 None 则创建新图。

    Returns:
        ``(fig, ax)`` 元组。
    """
    if fig is None:
        fig, ax = plt.subplots()
    else:
        ax = fig.subplots(1, 1)
    for name, sig in signals_dict.items():
        freqs, magnitude = fft(np.asarray(sig, dtype=float), fs)
        ax.plot(freqs, magnitude, linewidth=0.8, label=name)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Fault Mode Spectrum Comparison")
    ax.legend(loc="best")
    return fig, ax
