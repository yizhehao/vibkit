"""VibKit v0.2 信号处理完整演示。

本脚本完整演示 VibKit 工业振动信号智能诊断工具包的信号处理 pipeline，
覆盖以下环节：合成数据生成 → 预处理 → 频域分析 → 时频分析 → 特征提取 → 可视化，
并将汇总结果图保存为 PNG 文件输出到 ``docs/images/`` 目录。

覆盖的 VibKit API：
1. 合成数据：``CWRULoader.generate_synthetic`` 生成模拟轴承振动信号；
2. 预处理：``preprocess.denoise`` / ``normalize`` / ``remove_trend``；
3. 频域分析：``freq_domain.fft`` 与 ``freq_domain.envelope_spectrum``；
4. 时频分析：``time_freq.wavelet_decompose`` 与 ``time_freq.stft``；
5. 特征提取：``stats.time_domain_features``（12 个时域统计特征）；
6. 可视化：2×3 多子图汇总并输出 PNG 到 ``docs/images/``。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Headless matplotlib backend so the script runs in display-less environments.
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Ensure the vibkit package is importable when running directly from examples/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vibkit  # noqa: E402
from vibkit.data.cwru import CWRULoader  # noqa: E402
from vibkit.signal import freq_domain, preprocess, stats, time_freq  # noqa: E402
from vibkit.utils.logger import get_logger  # noqa: E402

# Sampling frequency (Hz) used throughout the demo.
_FS = 12000


def main() -> int:
    """运行 VibKit 信号处理演示。

    Returns
    -------
    int
        退出码，0 表示演示正常完成。
    """
    logger = get_logger("vibkit_demo")

    # Print VibKit version.
    logger.info("VibKit 版本: %s", vibkit.__version__)

    # Generate synthetic bearing vibration signals via CWRULoader.
    fs = _FS
    data = CWRULoader(root="./data").generate_synthetic(n_samples=10, fs=fs, fault_type="inner")
    # Take the first sample as the demo signal (1D, length = fs).
    signal = np.asarray(data["signals"][0], dtype=float)

    logger.info("信号长度: %d", signal.shape[0])
    logger.info("信号均值: %.6f", float(np.mean(signal)))
    logger.info("信号标准差: %.6f", float(np.std(signal)))
    logger.info("信号 RMS: %.6f", float(np.sqrt(np.mean(signal**2))))

    # Preprocessing pipeline: denoise -> normalize -> detrend.
    denoised = preprocess.denoise(signal, method="wavelet")
    normalized = preprocess.normalize(denoised, method="zscore")
    detrended = preprocess.remove_trend(normalized)

    # Frequency-domain analysis: FFT spectrum and envelope spectrum.
    freqs, mag = freq_domain.fft(detrended, fs)
    env_freqs, env_mag = freq_domain.envelope_spectrum(detrended, fs)

    # Time-frequency analysis: wavelet decomposition and STFT.
    approx, details = time_freq.wavelet_decompose(detrended, wavelet="db4", level=4)
    stft_freqs, stft_times, zxx = time_freq.stft(detrended, fs, nperseg=256)

    # Time-domain statistical features (12 features).
    tdf = stats.time_domain_features(detrended)
    feature_names = [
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
    feature_values = [float(getattr(tdf, name)) for name in feature_names]
    for name, value in zip(feature_names, feature_values, strict=True):
        logger.info("时域特征 %s: %.6f", name, value)

    # Visualization: 2x3 multi-subplot summary figure.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=100)
    fig.suptitle("VibKit v0.2 Signal Processing Demo", fontsize=14, fontweight="bold")

    # (a) Original signal time waveform (first 1000 points).
    ax = axes[0, 0]
    t_axis = np.arange(1000) / fs
    ax.plot(t_axis, signal[:1000], color="steelblue", linewidth=0.8)
    ax.set_title("(a) Original Signal (first 1000 samples)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

    # (b) FFT spectrum (limit 0-3000 Hz).
    ax = axes[0, 1]
    fft_mask = freqs <= 3000
    ax.plot(freqs[fft_mask], mag[fft_mask], color="darkorange", linewidth=0.8)
    ax.set_title("(b) FFT Spectrum (0-3000 Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

    # (c) Envelope spectrum (limit 0-500 Hz).
    ax = axes[0, 2]
    env_mask = env_freqs <= 500
    ax.plot(env_freqs[env_mask], env_mag[env_mask], color="seagreen", linewidth=0.8)
    ax.set_title("(c) Envelope Spectrum (0-500 Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

    # (d) STFT spectrogram (limit 0-3000 Hz).
    ax = axes[1, 0]
    stft_mask = stft_freqs <= 3000
    mesh = ax.pcolormesh(
        stft_times,
        stft_freqs[stft_mask],
        np.abs(zxx[stft_mask]),
        shading="auto",
        cmap="viridis",
    )
    ax.set_title("(d) STFT Spectrogram (0-3000 Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(mesh, ax=ax, label="Magnitude")

    # (e) Wavelet decomposition detail coefficients per level.
    ax = axes[1, 1]
    n_details = len(details)
    for i, detail in enumerate(details):
        level_label = n_details - i
        ax.plot(detail, label=f"D{level_label}", linewidth=0.7)
    ax.set_title("(e) Wavelet Detail Coefficients (db4, level=4)")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # (f) Time-domain feature bar chart (log scale of absolute values).
    ax = axes[1, 2]
    feat_arr = np.abs(np.asarray(feature_values, dtype=float)) + 1e-12
    ax.bar(feature_names, feat_arr, color="slateblue")
    ax.set_yscale("log")
    ax.set_title("(f) Time-Domain Features (log scale)")
    ax.set_xlabel("Feature")
    ax.set_ylabel("|Value| (log)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout(rect=(0, 0, 1, 0.96))

    # Save the figure to docs/images/.
    images_dir = Path(__file__).resolve().parent.parent / "docs" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    png_path = images_dir / "signal_processing_demo.png"
    fig.savefig(png_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    logger.info("图片已保存: %s", png_path)
    logger.info("文件大小: %d bytes", os.path.getsize(png_path))
    logger.info("演示结束")
    return 0


if __name__ == "__main__":
    sys.exit(main())
