"""Frequency-domain analysis module.

Provides FFT, envelope spectrum, power spectrum, cepstrum, and order
spectrum analysis for vibration signals.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert, welch


def fft(
    signal: np.ndarray,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the single-sided FFT spectrum of a signal.

    Args:
        signal: 1D input signal.
        fs: Sampling frequency (Hz).

    Returns:
        A tuple ``(freqs, magnitude)`` where ``freqs`` has length
        ``len(signal) // 2 + 1`` and ``magnitude`` is the normalized
        single-sided amplitude spectrum.
    """
    signal = np.asarray(signal, dtype=float)
    n = len(signal)
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # Normalize to single-sided amplitude.
    magnitude = np.abs(spectrum) / n * 2.0
    magnitude[0] /= 2.0  # DC component should not be doubled.
    if n % 2 == 0 and len(magnitude) > 1:
        magnitude[-1] /= 2.0  # Nyquist component should not be doubled.
    return freqs, magnitude


def envelope_spectrum(
    signal: np.ndarray,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the envelope spectrum via Hilbert transform.

    The envelope is obtained as the magnitude of the analytic signal
    (Hilbert transform), then its FFT is computed to reveal modulation
    frequencies such as bearing fault characteristic frequencies.

    Args:
        signal: 1D input signal.
        fs: Sampling frequency (Hz).

    Returns:
        A tuple ``(freqs, envelope_mag)``.
    """
    signal = np.asarray(signal, dtype=float)
    analytic = hilbert(signal)
    envelope = np.abs(analytic)
    # Remove DC of the envelope to highlight modulation components.
    envelope = envelope - envelope.mean()
    return fft(envelope, fs)


def power_spectrum(
    signal: np.ndarray,
    fs: float,
    nperseg: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the power spectral density (PSD) using Welch's method.

    Args:
        signal: 1D input signal.
        fs: Sampling frequency (Hz).
        nperseg: Number of samples per segment.

    Returns:
        A tuple ``(freqs, psd)``.
    """
    signal = np.asarray(signal, dtype=float)
    nperseg = min(nperseg, len(signal))
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg)
    return freqs, psd


def cepstrum(signal: np.ndarray) -> np.ndarray:
    """Compute the real cepstrum of a signal.

    The cepstrum is defined as the inverse FFT of the log magnitude
    spectrum squared. It is useful for detecting periodic structures
    such as harmonic families and sidebands in gearbox vibration.

    Args:
        signal: 1D input signal.

    Returns:
        The real cepstrum (1D numpy array), same length as the input.
    """
    signal = np.asarray(signal, dtype=float)
    spectrum = np.fft.fft(signal)
    log_mag = np.log(np.abs(spectrum) ** 2 + 1e-12)
    cep = np.real(np.fft.ifft(log_mag))
    return cep


def order_spectrum(
    signal: np.ndarray,
    fs: float,
    rpm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the order spectrum of a signal.

    The order spectrum is the FFT spectrum with the frequency axis
    converted to orders (multiples of the shaft rotational frequency),
    where ``order = freq * 60 / rpm``.

    Args:
        signal: 1D input signal.
        fs: Sampling frequency (Hz).
        rpm: Shaft rotational speed (revolutions per minute).

    Returns:
        A tuple ``(orders, magnitude)``.

    Raises:
        ValueError: If ``rpm`` is not positive.
    """
    if rpm <= 0:
        raise ValueError("rpm must be positive")
    freqs, magnitude = fft(signal, fs)
    orders = freqs * 60.0 / rpm
    return orders, magnitude
