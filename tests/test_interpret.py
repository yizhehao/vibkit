"""Tests for vibkit.interpret (spectrum, fault_map, shap_explainer)."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from vibkit.interpret.fault_map import (
    compare_fault_modes,
    compute_fault_frequency,
    plot_fault_diagnosis,
)
from vibkit.interpret.shap_explainer import explain_model
from vibkit.interpret.spectrum import (
    plot_emd,
    plot_envelope_spectrum,
    plot_fft_spectrum,
    plot_stft,
    plot_time_waveform,
    plot_wavelet_transform,
)


@pytest.fixture
def bearing_params() -> dict[str, float]:
    """Return synthetic SKF 6205-style bearing geometry parameters."""
    return {
        "N": 8,
        "Bd": 0.3126,
        "Pd": 2.815,
        "alpha": 0,
        "shaft_freq": 29.95,
    }


def test_plot_time_waveform_returns_fig_ax(signal: np.ndarray, fs: int) -> None:
    """plot_time_waveform returns a (Figure, Axes) 2-tuple."""
    fig, ax = plot_time_waveform(signal, fs)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    plt.close(fig)


def test_plot_fft_spectrum_returns_fig_ax(signal: np.ndarray, fs: int) -> None:
    """plot_fft_spectrum returns a (Figure, Axes) 2-tuple."""
    fig, ax = plot_fft_spectrum(signal, fs)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    plt.close(fig)


def test_plot_envelope_spectrum_returns_fig_ax(signal: np.ndarray, fs: int) -> None:
    """plot_envelope_spectrum returns a (Figure, Axes) 2-tuple."""
    fig, ax = plot_envelope_spectrum(signal, fs)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    plt.close(fig)


def test_plot_wavelet_transform_returns_fig_axes(
    signal: np.ndarray,
) -> None:
    """plot_wavelet_transform returns (fig, axes) with axes length level+1."""
    pytest.importorskip("pywt")
    level = 3
    fig, axes = plot_wavelet_transform(signal, wavelet="db4", level=level)
    assert isinstance(fig, plt.Figure)
    assert len(axes) == level + 1
    plt.close(fig)


def test_plot_stft_returns_fig_ax(signal: np.ndarray, fs: int) -> None:
    """plot_stft returns a (Figure, Axes) 2-tuple."""
    fig, ax = plot_stft(signal, fs)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    plt.close(fig)


def test_plot_emd_returns_fig_axes(signal: np.ndarray) -> None:
    """plot_emd returns a (Figure, axes) 2-tuple."""
    fig, axes = plot_emd(signal, max_imf=4)
    assert isinstance(fig, plt.Figure)
    assert isinstance(axes, np.ndarray)
    plt.close(fig)


def test_compute_fault_frequency_inner(
    bearing_params: dict[str, float],
) -> None:
    """compute_fault_frequency('inner', ...) returns BPFI > 0 and a formula."""
    result = compute_fault_frequency("inner", bearing_params)
    assert "BPFI" in result
    assert result["BPFI"] > 0
    assert "formula" in result


def test_compute_fault_frequency_outer(
    bearing_params: dict[str, float],
) -> None:
    """compute_fault_frequency('outer', ...) returns BPFO > 0 and a formula."""
    result = compute_fault_frequency("outer", bearing_params)
    assert "BPFO" in result
    assert result["BPFO"] > 0
    assert "formula" in result


def test_compute_fault_frequency_ball(
    bearing_params: dict[str, float],
) -> None:
    """compute_fault_frequency('ball', ...) returns BSF > 0 and a formula."""
    result = compute_fault_frequency("ball", bearing_params)
    assert "BSF" in result
    assert result["BSF"] > 0
    assert "formula" in result


def test_compute_fault_frequency_cage(
    bearing_params: dict[str, float],
) -> None:
    """compute_fault_frequency('cage', ...) returns FTF > 0 and a formula."""
    result = compute_fault_frequency("cage", bearing_params)
    assert "FTF" in result
    assert result["FTF"] > 0
    assert "formula" in result


def test_compute_fault_frequency_invalid(
    bearing_params: dict[str, float],
) -> None:
    """compute_fault_frequency rejects an unknown fault type with ValueError."""
    with pytest.raises(ValueError):
        compute_fault_frequency("unknown", bearing_params)


def test_compute_fault_frequency_bpfi_plus_bpfo(
    bearing_params: dict[str, float],
) -> None:
    """BPFI + BPFO should equal N * shaft_freq (theoretical identity)."""
    bpfi = compute_fault_frequency("inner", bearing_params)["BPFI"]
    bpfo = compute_fault_frequency("outer", bearing_params)["BPFO"]
    expected = bearing_params["N"] * bearing_params["shaft_freq"]
    assert abs((bpfi + bpfo) - expected) < 0.1


def test_plot_fault_diagnosis_returns_fig_axes(
    signal: np.ndarray, fs: int, bearing_params: dict[str, float]
) -> None:
    """plot_fault_diagnosis returns (fig, axes) with axes length 3."""
    fig, axes = plot_fault_diagnosis(signal, fs, "outer", bearing_params)
    assert isinstance(fig, plt.Figure)
    assert len(axes) == 3
    plt.close(fig)


def test_compare_fault_modes_returns_fig_ax(signal: np.ndarray, fs: int) -> None:
    """compare_fault_modes returns a (Figure, Axes) 2-tuple."""
    signals_dict = {"Normal": signal, "Fault": signal * 2}
    fig, ax = compare_fault_modes(signals_dict, fs)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    plt.close(fig)


def test_shap_explain_model_skips_without_shap() -> None:
    """explain_model returns (shap_values, explainer) on a tiny RF model.

    Skipped automatically when shap is not installed.
    """
    pytest.importorskip("shap")
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.RandomState(0)
    x_train = rng.randn(40, 4)
    y_train = (x_train[:, 0] > 0).astype(int)
    x_test = rng.randn(5, 4)
    model = RandomForestClassifier(n_estimators=5, random_state=0)
    model.fit(x_train, y_train)
    shap_values, explainer = explain_model(model, x_train, x_test)
    assert shap_values.shape[0] == 5
    assert explainer is not None


def test_shap_import_error_message() -> None:
    """explain_model raises ImportError mentioning vibkit[interpret] when shap missing."""
    from vibkit.interpret import shap_explainer

    if shap_explainer._HAS_SHAP:
        pytest.skip("shap is installed; cannot test missing-shap error path")
    with pytest.raises(ImportError, match=r"vibkit\[interpret\]"):
        shap_explainer.explain_model(None, np.zeros((2, 2)), np.zeros((1, 2)))
