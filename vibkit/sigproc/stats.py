"""Statistical features module.

Provides time-domain (12 features) and frequency-domain (8 features)
statistical feature extraction for vibration signals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import kurtosis as sp_kurtosis
from scipy.stats import skew as sp_skew


@dataclass
class TimeDomainFeatures:
    """12 time-domain statistical features.

    Attributes:
        mean: Arithmetic mean of the signal.
        std: Standard deviation.
        rms: Root mean square.
        peak: Peak (maximum absolute) value.
        kurtosis: Kurtosis (excess).
        skewness: Skewness.
        shape_factor: Shape factor = RMS / mean(|x|).
        crest_factor: Crest factor = peak / RMS.
        impulse_factor: Impulse factor = peak / mean(|x|).
        margin_factor: Margin factor = peak / (mean(sqrt(|x|)))^2.
        clearance_factor: Clearance factor = peak / (mean(sqrt(|x|)))^2.
        variance: Variance (= std^2).
    """

    mean: float
    std: float
    rms: float
    peak: float
    kurtosis: float
    skewness: float
    shape_factor: float
    crest_factor: float
    impulse_factor: float
    margin_factor: float
    clearance_factor: float
    variance: float


@dataclass
class FrequencyDomainFeatures:
    """8 frequency-domain features.

    Attributes:
        frequency_center: Frequency Center (FC) = sum(f*P)/sum(P).
        frequency_variance: Variance Frequency (VF) = MSF - FC^2.
        frequency_rms: RMS Frequency (RMSF) = sqrt(MSF).
        rvf: Root Variance Frequency = sqrt(VF).
        fc: Alias of frequency_center.
        msf: Mean Square Frequency = sum(f^2*P)/sum(P).
        vf: Alias of frequency_variance.
        rmsf: Alias of frequency_rms.
    """

    frequency_center: float
    frequency_variance: float
    frequency_rms: float
    rvf: float
    fc: float
    msf: float
    vf: float
    rmsf: float


def time_domain_features(signal: np.ndarray) -> TimeDomainFeatures:
    """Compute 12 time-domain statistical features.

    Args:
        signal: 1D input signal.

    Returns:
        A TimeDomainFeatures dataclass instance.
    """
    signal = np.asarray(signal, dtype=float)
    eps = 1e-12

    mean = float(signal.mean())
    std = float(signal.std())
    variance = float(std**2)
    rms = float(np.sqrt(np.mean(signal**2)))
    peak = float(np.max(np.abs(signal)))
    abs_signal = np.abs(signal)
    mean_abs = float(abs_signal.mean())
    mean_sqrt_abs = float(np.mean(np.sqrt(abs_signal)))

    kurt = float(sp_kurtosis(signal, bias=False))
    skew = float(sp_skew(signal, bias=False))

    shape_factor = rms / (mean_abs + eps)
    crest_factor = peak / (rms + eps)
    impulse_factor = peak / (mean_abs + eps)
    margin_factor = peak / (mean_sqrt_abs**2 + eps)
    clearance_factor = peak / (mean_sqrt_abs**2 + eps)

    return TimeDomainFeatures(
        mean=mean,
        std=std,
        rms=rms,
        peak=peak,
        kurtosis=kurt,
        skewness=skew,
        shape_factor=shape_factor,
        crest_factor=crest_factor,
        impulse_factor=impulse_factor,
        margin_factor=margin_factor,
        clearance_factor=clearance_factor,
        variance=variance,
    )


def frequency_domain_features(
    signal: np.ndarray,
    fs: float,
) -> FrequencyDomainFeatures:
    """Compute 8 frequency-domain features from the FFT power spectrum.

    Args:
        signal: 1D input signal.
        fs: Sampling frequency (Hz).

    Returns:
        A FrequencyDomainFeatures dataclass instance.
    """
    signal = np.asarray(signal, dtype=float)
    n = len(signal)

    # One-sided power spectrum.
    spectrum = np.fft.rfft(signal)
    power = (np.abs(spectrum) ** 2) / n
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    total_power = np.sum(power) + 1e-12
    fc = float(np.sum(freqs * power) / total_power)
    msf = float(np.sum(freqs**2 * power) / total_power)
    rmsf = float(np.sqrt(msf))
    vf = float(msf - fc**2)
    rvf = float(np.sqrt(max(vf, 0.0)))

    return FrequencyDomainFeatures(
        frequency_center=fc,
        frequency_variance=vf,
        frequency_rms=rmsf,
        rvf=rvf,
        fc=fc,
        msf=msf,
        vf=vf,
        rmsf=rmsf,
    )
