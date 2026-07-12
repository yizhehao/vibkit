"""Frequency-domain feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FreqFeatures:
    """8 frequency-domain features.

    Attributes:
        frequency_center: FC = sum(f*P)/sum(P).
        frequency_variance: VF = MSF - FC^2.
        rms_frequency: RMSF = sqrt(MSF).
        rvf: Root Variance Frequency = sqrt(VF).
        fc: Alias of frequency_center.
        msf: Mean Square Frequency = sum(f^2*P)/sum(P).
        vf: Alias of frequency_variance.
        rmsf: Alias of rms_frequency.
    """

    frequency_center: float
    frequency_variance: float
    rms_frequency: float
    rvf: float
    fc: float
    msf: float
    vf: float
    rmsf: float


def _power_spectrum(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided power spectrum and frequencies."""
    signal = np.asarray(signal, dtype=float)
    n = len(signal)
    spectrum = np.fft.rfft(signal)
    power = (np.abs(spectrum) ** 2) / n
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, power


def frequency_center(signal: np.ndarray, fs: float) -> float:
    """Compute Frequency Center (FC) = sum(f*P)/sum(P)."""
    freqs, power = _power_spectrum(signal, fs)
    return float(np.sum(freqs * power) / (np.sum(power) + 1e-12))


def frequency_variance(signal: np.ndarray, fs: float) -> float:
    """Compute Variance Frequency (VF) = MSF - FC^2."""
    msf_val = msf(signal, fs)
    fc_val = frequency_center(signal, fs)
    return float(msf_val - fc_val**2)


def rms_frequency(signal: np.ndarray, fs: float) -> float:
    """Compute RMS Frequency (RMSF) = sqrt(MSF)."""
    return float(np.sqrt(msf(signal, fs)))


def rvf(signal: np.ndarray, fs: float) -> float:
    """Compute Root Variance Frequency (RVF) = sqrt(VF)."""
    vf_val = frequency_variance(signal, fs)
    return float(np.sqrt(max(vf_val, 0.0)))


def fc(signal: np.ndarray, fs: float) -> float:
    """Alias for frequency_center."""
    return frequency_center(signal, fs)


def msf(signal: np.ndarray, fs: float) -> float:
    """Compute Mean Square Frequency (MSF) = sum(f^2*P)/sum(P)."""
    freqs, power = _power_spectrum(signal, fs)
    return float(np.sum(freqs**2 * power) / (np.sum(power) + 1e-12))


def vf(signal: np.ndarray, fs: float) -> float:
    """Alias for frequency_variance."""
    return frequency_variance(signal, fs)


def rmsf(signal: np.ndarray, fs: float) -> float:
    """Alias for rms_frequency."""
    return rms_frequency(signal, fs)


def extract_freq_features(signal: np.ndarray, fs: float) -> FreqFeatures:
    """Extract all 8 frequency-domain features from a signal.

    Args:
        signal: 1D input signal.
        fs: Sampling frequency (Hz).

    Returns:
        A FreqFeatures dataclass instance with all 8 fields.
    """
    fc_val = frequency_center(signal, fs)
    msf_val = msf(signal, fs)
    rmsf_val = float(np.sqrt(msf_val))
    vf_val = float(msf_val - fc_val**2)
    rvf_val = float(np.sqrt(max(vf_val, 0.0)))
    return FreqFeatures(
        frequency_center=fc_val,
        frequency_variance=vf_val,
        rms_frequency=rmsf_val,
        rvf=rvf_val,
        fc=fc_val,
        msf=msf_val,
        vf=vf_val,
        rmsf=rmsf_val,
    )
