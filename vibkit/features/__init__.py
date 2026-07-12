"""VibKit feature engineering subpackage."""

from vibkit.features import freq_features, selector, time_features
from vibkit.features.freq_features import (
    FreqFeatures,
    extract_freq_features,
    fc,
    frequency_center,
    frequency_variance,
    msf,
    rms_frequency,
    rmsf,
    rvf,
    vf,
)
from vibkit.features.selector import (
    feature_correlation,
    plot_feature_importance,
    recursive_feature_elimination,
    select_k_best,
)
from vibkit.features.time_features import (
    TimeFeatures,
    clearance_factor,
    crest_factor,
    extract_time_features,
    impulse_factor,
    kurtosis,
    margin_factor,
    mean,
    peak,
    peak_to_peak,
    rms,
    shape_factor,
    skewness,
    variance,
)

__all__ = [
    "time_features",
    "freq_features",
    "selector",
    # Time-domain features
    "TimeFeatures",
    "extract_time_features",
    "mean",
    "variance",
    "rms",
    "peak",
    "peak_to_peak",
    "kurtosis",
    "skewness",
    "crest_factor",
    "impulse_factor",
    "margin_factor",
    "shape_factor",
    "clearance_factor",
    # Frequency-domain features
    "FreqFeatures",
    "extract_freq_features",
    "frequency_center",
    "frequency_variance",
    "rms_frequency",
    "rvf",
    "fc",
    "msf",
    "vf",
    "rmsf",
    # Selector
    "select_k_best",
    "recursive_feature_elimination",
    "feature_correlation",
    "plot_feature_importance",
    # Unified entry
    "extract_all_features",
]


def extract_all_features(signal, fs: float) -> dict[str, float]:
    """Extract all 20 features (12 time-domain + 8 frequency-domain).

    Args:
        signal: 1D input signal.
        fs: Sampling frequency (Hz).

    Returns:
        A dict with 20 feature keys.
    """
    tf = extract_time_features(signal)
    ff = extract_freq_features(signal, fs)
    result: dict[str, float] = {}
    # Time-domain features (12).
    for f in [
        "mean",
        "variance",
        "rms",
        "peak",
        "peak_to_peak",
        "kurtosis",
        "skewness",
        "crest_factor",
        "impulse_factor",
        "margin_factor",
        "shape_factor",
        "clearance_factor",
    ]:
        result[f] = getattr(tf, f)
    # Frequency-domain features (8).
    for f in [
        "frequency_center",
        "frequency_variance",
        "rms_frequency",
        "rvf",
        "fc",
        "msf",
        "vf",
        "rmsf",
    ]:
        result[f] = getattr(ff, f)
    return result
