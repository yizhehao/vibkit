"""Time-domain feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import kurtosis as sp_kurtosis
from scipy.stats import skew as sp_skew

# Optional numba JIT acceleration. The ``njit`` symbol is always defined: when
# numba is unavailable it is a passthrough decorator that returns the original
# function unchanged, so the module remains importable and correct without the
# optional ``perf`` extra (``pip install "vibkit[perf]"``).
try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        """Passthrough decorator when numba is unavailable."""

        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def _decorator(func):
            return func

        return _decorator


@dataclass
class TimeFeatures:
    """12 time-domain statistical features.

    Attributes:
        mean: Arithmetic mean.
        variance: Variance.
        rms: Root mean square.
        peak: Peak (max absolute) value.
        peak_to_peak: Peak-to-peak value.
        kurtosis: Kurtosis (excess).
        skewness: Skewness.
        crest_factor: Crest factor = peak / rms.
        impulse_factor: Impulse factor = peak / mean(|x|).
        margin_factor: Margin factor = peak / (mean(sqrt(|x|)))^2.
        shape_factor: Shape factor = rms / mean(|x|).
        clearance_factor: Clearance factor = peak / (mean(sqrt(|x|)))^2.
    """

    mean: float
    variance: float
    rms: float
    peak: float
    peak_to_peak: float
    kurtosis: float
    skewness: float
    crest_factor: float
    impulse_factor: float
    margin_factor: float
    shape_factor: float
    clearance_factor: float


# Leaf-level numeric helpers with explicit Python loops. These are the hot
# inner kernels that benefit from numba JIT compilation. They operate on plain
# numeric arrays only (no Python objects, no dicts, no strings), so ``@njit``
# can compile them cleanly. When numba is missing, the ``njit`` passthrough
# returns the function unchanged and it runs as pure Python — correct, just
# slower on large signals.


@njit(cache=True)
def _rms_core(signal: np.ndarray) -> float:
    """Sum-of-squares reduction for ``rms``."""
    s = 0.0
    n = signal.shape[0]
    for i in range(n):
        v = signal[i]
        s += v * v
    return (s / n) ** 0.5


@njit(cache=True)
def _peak_core(signal: np.ndarray) -> float:
    """Max-absolute-value reduction for ``peak``."""
    m = 0.0
    n = signal.shape[0]
    for i in range(n):
        v = signal[i]
        a = v if v >= 0.0 else -v
        if a > m:
            m = a
    return m


@njit(cache=True)
def _peak_to_peak_core(signal: np.ndarray) -> float:
    """Min/max reduction for ``peak_to_peak``."""
    lo = signal[0]
    hi = signal[0]
    n = signal.shape[0]
    for i in range(1, n):
        v = signal[i]
        if v < lo:
            lo = v
        if v > hi:
            hi = v
    return hi - lo


def mean(signal: np.ndarray) -> float:
    """Compute the arithmetic mean of the signal."""
    return float(np.mean(signal))


def variance(signal: np.ndarray) -> float:
    """Compute the variance of the signal."""
    return float(np.var(signal))


def rms(signal: np.ndarray) -> float:
    """Compute the root mean square of the signal."""
    return float(_rms_core(np.asarray(signal, dtype=float)))


def peak(signal: np.ndarray) -> float:
    """Compute the peak (max absolute) value of the signal."""
    return float(_peak_core(np.asarray(signal, dtype=float)))


def peak_to_peak(signal: np.ndarray) -> float:
    """Compute the peak-to-peak value of the signal."""
    return float(_peak_to_peak_core(np.asarray(signal, dtype=float)))


def kurtosis(signal: np.ndarray) -> float:
    """Compute the excess kurtosis of the signal."""
    return float(sp_kurtosis(signal, bias=False))


def skewness(signal: np.ndarray) -> float:
    """Compute the skewness of the signal."""
    return float(sp_skew(signal, bias=False))


def crest_factor(signal: np.ndarray) -> float:
    """Compute the crest factor = peak / rms."""
    eps = 1e-12
    return peak(signal) / (rms(signal) + eps)


def impulse_factor(signal: np.ndarray) -> float:
    """Compute the impulse factor = peak / mean(|x|)."""
    eps = 1e-12
    return peak(signal) / (float(np.mean(np.abs(signal))) + eps)


def margin_factor(signal: np.ndarray) -> float:
    """Compute the margin factor = peak / (mean(sqrt(|x|)))^2."""
    eps = 1e-12
    abs_sig = np.abs(signal)
    mean_sqrt_abs = float(np.mean(np.sqrt(abs_sig)))
    return peak(signal) / (mean_sqrt_abs**2 + eps)


def shape_factor(signal: np.ndarray) -> float:
    """Compute the shape factor = rms / mean(|x|)."""
    eps = 1e-12
    return rms(signal) / (float(np.mean(np.abs(signal))) + eps)


def clearance_factor(signal: np.ndarray) -> float:
    """Compute the clearance factor = peak / (mean(sqrt(|x|)))^2."""
    eps = 1e-12
    abs_sig = np.abs(signal)
    mean_sqrt_abs = float(np.mean(np.sqrt(abs_sig)))
    return peak(signal) / (mean_sqrt_abs**2 + eps)


def extract_time_features(signal: np.ndarray) -> TimeFeatures:
    """Extract all 12 time-domain features from a signal.

    Args:
        signal: 1D input signal.

    Returns:
        A TimeFeatures dataclass instance with all 12 fields.
    """
    return TimeFeatures(
        mean=mean(signal),
        variance=variance(signal),
        rms=rms(signal),
        peak=peak(signal),
        peak_to_peak=peak_to_peak(signal),
        kurtosis=kurtosis(signal),
        skewness=skewness(signal),
        crest_factor=crest_factor(signal),
        impulse_factor=impulse_factor(signal),
        margin_factor=margin_factor(signal),
        shape_factor=shape_factor(signal),
        clearance_factor=clearance_factor(signal),
    )
