"""Time-frequency analysis module.

Provides wavelet decomposition, wavelet packet, EMD, VMD, and STFT for
vibration signal analysis.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import stft as scipy_stft

try:  # PyWavelets is required for wavelet methods.
    import pywt

    _HAS_PYWT = True
except ImportError:  # pragma: no cover
    _HAS_PYWT = False


def wavelet_decompose(
    signal: np.ndarray,
    wavelet: str = "db4",
    level: int = 4,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Decompose a signal using discrete wavelet transform (DWT).

    Args:
        signal: 1D input signal.
        wavelet: Wavelet family name (e.g., ``"db4"``).
        level: Number of decomposition levels.

    Returns:
        A tuple ``(approx, details)`` where ``approx`` is the
        approximation coefficients at the final level and ``details`` is
        a list of detail coefficients from the highest to the lowest
        level (length ``level``).

    Raises:
        ImportError: If PyWavelets is not installed.
    """
    if not _HAS_PYWT:
        raise ImportError(
            "PyWavelets is required for wavelet_decompose. Install with: pip install PyWavelets"
        )
    signal = np.asarray(signal, dtype=float)
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    approx = coeffs[0]
    details = coeffs[1:]
    return approx, details


def wavelet_packet(
    signal: np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
) -> dict[str, np.ndarray]:
    """Decompose a signal using wavelet packet transform (WPT).

    Args:
        signal: 1D input signal.
        wavelet: Wavelet family name.
        level: Decomposition level.

    Returns:
        A dict mapping node path strings (e.g., ``"aaa"``, ``"aad"``)
        to coefficient arrays.

    Raises:
        ImportError: If PyWavelets is not installed.
    """
    if not _HAS_PYWT:
        raise ImportError(
            "PyWavelets is required for wavelet_packet. Install with: pip install PyWavelets"
        )
    signal = np.asarray(signal, dtype=float)
    wp = pywt.WaveletPacket(data=signal, wavelet=wavelet, mode="symmetric", maxlevel=level)
    # Collect all leaf nodes at the target level.
    result: dict[str, np.ndarray] = {}
    for node in wp.get_level(level, "freq"):
        result[node.path] = node.data
    return result


def emd(signal: np.ndarray, max_imf: int = 10) -> list[np.ndarray]:
    """Empirical Mode Decomposition (EMD) via sifting.

    This is a simplified pure-numpy implementation of the sifting
    process. For research-grade EMD, consider using the ``PyEMD``
    package.

    Args:
        signal: 1D input signal.
        max_imf: Maximum number of IMFs to extract.

    Returns:
        A list of IMF arrays (each 1D, same length as the input).
    """
    signal = np.asarray(signal, dtype=float)
    imfs: list[np.ndarray] = []
    residual = signal.copy()

    for _ in range(max_imf):
        # Stop if the residual is too small or monotonic.
        if np.max(np.abs(residual)) < 1e-10 or _num_extrema(residual) < 4:
            break

        h = residual.copy()
        for _sift in range(100):  # Sifting iterations.
            maxima, minima = _find_extrema(h)
            if len(maxima) < 2 or len(minima) < 2:
                break

            # Cubic spline envelopes.
            t = np.arange(len(h))
            upper = _spline_interp(maxima[:, 0], maxima[:, 1], t)
            lower = _spline_interp(minima[:, 0], minima[:, 1], t)
            mean_env = (upper + lower) / 2.0
            h_new = h - mean_env

            # Stop if mean envelope is small enough (Cauchy criterion).
            if np.sum(h_new**2) / (np.sum(h**2) + 1e-12) < 1e-8:
                break
            h = h_new

        imfs.append(h)
        residual = residual - h

    return imfs


def vmd(
    signal: np.ndarray,
    alpha: float = 2000.0,
    K: int = 4,  # noqa: N803 - K is standard VMD notation
    tau: float = 0.0,
    DC: bool = False,  # noqa: N803 - DC is standard VMD notation
    init: int = 1,
    tol: float = 1e-7,
) -> np.ndarray:
    """Variational Mode Decomposition (VMD).

    Standard VMD implementation based on Dragomiretskiy & Zosso (2014).

    Args:
        signal: 1D input signal.
        alpha: Bandwidth constraint (moderate penalty).
        K: Number of modes to recover.
        tau: Time-step of the dual ascent (0 means no strict constraint).
        DC: Whether to impose a DC (zero-frequency) mode.
        init: Initialization of omegas (0 = zeros, 1 = uniform, 2 = random).
        tol: Convergence tolerance.

    Returns:
        A 2D array of shape ``(K, len(signal))`` containing the modes.
    """
    signal = np.asarray(signal, dtype=float)
    t_len = len(signal)
    # Mirror extension to reduce boundary effects.
    f = np.concatenate([signal[t_len // 2 :: -1], signal, signal[: t_len // 2][::-1]])
    t_ext = len(f)
    fs = 1.0 / t_ext

    # Full FFT frequency axis (handles both even and odd lengths).
    freqs_full = np.fft.fftfreq(t_ext, d=1.0 / t_ext)  # integer bin frequencies
    freqs_full = freqs_full * fs  # normalize to [0, 0.5] and [-0.5, 0)
    # One-sided positive frequencies (for omega updates).
    freqs = freqs_full[: t_ext // 2]

    # FFT of the extended signal.
    f_hat = np.fft.fft(f)
    f_hat_plus = np.copy(f_hat)
    f_hat_plus[t_ext // 2 + (t_ext % 2) :] = 0

    # Spectral modes and center frequencies.
    u_hat = np.zeros((K, t_ext), dtype=complex)
    omega = np.zeros(K)

    # Initialize omegas.
    if init == 1:
        omega = np.arange(K) * fs * 0.5 / K
    elif init == 2:
        omega = np.sort(np.random.uniform(0, 0.5, K))
    if DC:
        omega[0] = 0.0

    # Iteration loop.
    u_hat_prev = u_hat.copy()
    max_iter = 300
    lambda_hat = np.zeros(t_ext, dtype=complex)

    for _ in range(max_iter):
        for k in range(K):
            # Update u_hat[k] from previous modes.
            sum_others = np.sum(u_hat, axis=0) - u_hat[k]
            u_hat[k] = (f_hat_plus - sum_others + lambda_hat / 2.0) / (
                1.0 + alpha * (freqs_full - omega[k]) ** 2
            )
            # Update omega[k].
            if not (DC and k == 0):
                power = np.abs(u_hat[k, : t_ext // 2]) ** 2
                omega[k] = np.sum(freqs * power) / (np.sum(power) + 1e-12)

        # Update Lagrange multiplier.
        lambda_hat = lambda_hat + tau * (f_hat_plus - np.sum(u_hat, axis=0))

        # Convergence check.
        u_diff = np.sum(np.abs(u_hat - u_hat_prev) ** 2)
        u_hat_prev = u_hat.copy()
        if u_diff < tol:
            break

    # Inverse FFT to time domain, take the middle segment.
    modes = np.zeros((K, t_len))
    for k in range(K):
        mode_full = np.real(np.fft.ifft(u_hat[k]))
        modes[k] = mode_full[t_len // 2 : t_len // 2 + t_len]

    return modes


def stft(
    signal: np.ndarray,
    fs: float,
    nperseg: int = 256,
    noverlap: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Short-Time Fourier Transform (STFT).

    Args:
        signal: 1D input signal.
        fs: Sampling frequency (Hz).
        nperseg: Number of samples per segment.
        noverlap: Number of overlapping samples (default: ``nperseg // 2``).

    Returns:
        A tuple ``(frequencies, times, Zxx)`` where ``Zxx`` has shape
        ``(len(frequencies), len(times))``.
    """
    signal = np.asarray(signal, dtype=float)
    nperseg = min(nperseg, len(signal))
    freqs, times, zxx = scipy_stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
    return freqs, times, zxx


def _num_extrema(x: np.ndarray) -> int:
    """Count the number of local maxima and minima in x."""
    if len(x) < 3:
        return 0
    diff = np.diff(x)
    sign_changes = np.diff(np.sign(diff))
    n_max = np.sum(sign_changes < 0)
    n_min = np.sum(sign_changes > 0)
    return int(n_max + n_min)


def _find_extrema(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find local maxima and minima.

    Returns:
        Two arrays of shape (n, 2) with columns [index, value]:
        maxima and minima (including endpoints for stability).
    """
    n = len(x)
    if n < 3:
        return np.empty((0, 2)), np.empty((0, 2))

    diff = np.diff(x)
    # Indices where the first difference changes sign.
    max_idx = np.where((diff[:-1] > 0) & (diff[1:] <= 0))[0] + 1
    min_idx = np.where((diff[:-1] < 0) & (diff[1:] >= 0))[0] + 1

    # Append endpoints.
    max_idx = np.unique(np.concatenate([[0, n - 1], max_idx]))
    min_idx = np.unique(np.concatenate([[0, n - 1], min_idx]))

    maxima = np.column_stack([max_idx, x[max_idx]])
    minima = np.column_stack([min_idx, x[min_idx]])
    return maxima, minima


def _spline_interp(x: np.ndarray, y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Cubic spline interpolation with linear extrapolation."""
    if len(x) < 2:
        return np.full_like(t, float(y[0]) if len(y) else 0.0)
    from scipy.interpolate import CubicSpline

    # Sort by x to ensure monotonic.
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    cs = CubicSpline(x_sorted, y_sorted, extrapolate=True)
    return cs(t)
