"""Signal preprocessing module.

Provides common preprocessing functions for vibration signals including
denoising, normalization, segmentation, detrending, and resampling.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, medfilt, savgol_filter
from scipy.signal import resample as scipy_resample

try:  # PyWavelets is optional; fall back to Butterworth if unavailable.
    import pywt

    _HAS_PYWT = True
except ImportError:  # pragma: no cover
    _HAS_PYWT = False


def denoise(
    signal: np.ndarray,
    method: str = "wavelet",
    **kwargs,
) -> np.ndarray:
    """Denoise a signal using the specified method.

    Args:
        signal: 1D input signal.
        method: Denoising method: ``"wavelet"``, ``"savgol"``, or
            ``"median"``.
        **kwargs: Method-specific parameters:
            - wavelet: ``wavelet`` (str, default ``"db4"``), ``level``
              (int, default 3), ``threshold_mode`` (str, default
              ``"soft"``).
            - savgol: ``window_length`` (int, default 11), ``polyorder``
              (int, default 3).
            - median: ``kernel_size`` (int, default 5).

    Returns:
        Denoised signal with the same shape as the input.

    Raises:
        ValueError: If ``method`` is not supported.
    """
    signal = np.asarray(signal, dtype=float)

    if method == "wavelet":
        if _HAS_PYWT:
            wavelet = kwargs.get("wavelet", "db4")
            level = kwargs.get("level", 3)
            threshold_mode = kwargs.get("threshold_mode", "soft")
            # numba not beneficial here: pywt.threshold is already C-optimized.
            # Decompose and apply soft thresholding to detail coefficients.
            coeffs = pywt.wavedec(signal, wavelet, level=level)
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745
            threshold = sigma * np.sqrt(2 * np.log(len(signal)))
            new_coeffs = [coeffs[0]]
            for c in coeffs[1:]:
                new_coeffs.append(pywt.threshold(c, threshold, mode=threshold_mode))
            return pywt.waverec(new_coeffs, wavelet)[: len(signal)]
        # Fallback: 4th-order Butterworth low-pass at 0.4 * Nyquist.
        b, a = butter(4, 0.4, btype="low")
        return filtfilt(b, a, signal)

    if method == "savgol":
        window_length = kwargs.get("window_length", 11)
        polyorder = kwargs.get("polyorder", 3)
        # Ensure window_length is odd and valid.
        if window_length % 2 == 0:
            window_length += 1
        window_length = min(window_length, len(signal) if len(signal) % 2 == 1 else len(signal) - 1)
        return savgol_filter(signal, window_length, polyorder)

    if method == "median":
        kernel_size = kwargs.get("kernel_size", 5)
        if kernel_size % 2 == 0:
            kernel_size += 1
        return medfilt(signal, kernel_size=kernel_size)

    raise ValueError(f"Unsupported denoise method: {method}")


def normalize(signal: np.ndarray, method: str = "minmax") -> np.ndarray:
    """Normalize a signal.

    Args:
        signal: 1D input signal.
        method: Normalization method: ``"minmax"``, ``"zscore"``, or
            ``"robust"``.

    Returns:
        Normalized signal with the same shape as the input.

    Raises:
        ValueError: If ``method`` is not supported.
    """
    signal = np.asarray(signal, dtype=float)
    eps = 1e-12  # Avoid division by zero.

    if method == "minmax":
        lo, hi = signal.min(), signal.max()
        return (signal - lo) / (hi - lo + eps)

    if method == "zscore":
        return (signal - signal.mean()) / (signal.std() + eps)

    if method == "robust":
        median = np.median(signal)
        q1, q3 = np.percentile(signal, [25, 75])
        iqr = q3 - q1
        return (signal - median) / (iqr + eps)

    raise ValueError(f"Unsupported normalize method: {method}")


def segment(
    signal: np.ndarray,
    window_size: int,
    overlap: int = 0,
) -> np.ndarray:
    """Segment a signal into overlapping windows.

    Args:
        signal: 1D input signal.
        window_size: Number of samples per window.
        overlap: Number of overlapping samples between consecutive windows.

    Returns:
        A 2D array of shape ``(n_segments, window_size)``.

    Raises:
        ValueError: If the signal is shorter than ``window_size`` or
            ``overlap >= window_size``.
    """
    signal = np.asarray(signal, dtype=float)
    if overlap >= window_size:
        raise ValueError("overlap must be smaller than window_size")
    if len(signal) < window_size:
        raise ValueError(
            f"Signal length ({len(signal)}) is shorter than window_size ({window_size})"
        )

    step = window_size - overlap
    n_segments = (len(signal) - window_size) // step + 1
    # Vectorized segmentation via stride tricks: build a sliding window view
    # (allocation-free, just a view) and then stride it by ``step``. This is
    # equivalent to the previous Python loop but avoids per-segment copies on
    # the Python side. ``.copy()`` materializes a contiguous result so callers
    # can safely mutate it without aliasing the input.
    from numpy.lib.stride_tricks import sliding_window_view

    windows = sliding_window_view(signal, window_size)
    return windows[::step][:n_segments].copy()


def remove_trend(
    signal: np.ndarray,
    method: str = "poly",
    order: int = 1,
) -> np.ndarray:
    """Remove trend from a signal.

    Args:
        signal: 1D input signal.
        method: Detrending method: ``"poly"``, ``"mean"``, or ``"diff"``.
        order: Polynomial order when ``method == "poly"``.

    Returns:
        Detrended signal with the same shape as the input.

    Raises:
        ValueError: If ``method`` is not supported.
    """
    signal = np.asarray(signal, dtype=float)

    if method == "poly":
        x = np.arange(len(signal))
        coeffs = np.polyfit(x, signal, order)
        trend = np.polyval(coeffs, x)
        return signal - trend

    if method == "mean":
        return signal - signal.mean()

    if method == "diff":
        return np.diff(signal, prepend=signal[0])

    raise ValueError(f"Unsupported remove_trend method: {method}")


def resample(
    signal: np.ndarray,
    original_fs: float,
    target_fs: float,
) -> np.ndarray:
    """Resample a signal from ``original_fs`` to ``target_fs``.

    Args:
        signal: 1D input signal.
        original_fs: Original sampling frequency (Hz).
        target_fs: Target sampling frequency (Hz).

    Returns:
        Resampled signal.
    """
    signal = np.asarray(signal, dtype=float)
    new_length = int(round(len(signal) * target_fs / original_fs))
    if new_length < 1:
        new_length = 1
    return scipy_resample(signal, new_length)
