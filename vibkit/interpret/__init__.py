"""VibKit interpretability subpackage.

Provides spectrum/time-frequency visualization, SHAP-based model
explanation, and bearing fault characteristic frequency computation
with diagnostic plots.
"""

from vibkit.interpret.fault_map import (
    compare_fault_modes,
    compute_fault_frequency,
    plot_fault_diagnosis,
)
from vibkit.interpret.shap_explainer import (
    explain_model,
    plot_dependence,
    plot_summary,
    plot_waterfall,
)
from vibkit.interpret.spectrum import (
    plot_emd,
    plot_envelope_spectrum,
    plot_fft_spectrum,
    plot_stft,
    plot_time_waveform,
    plot_wavelet_transform,
)

__all__ = [
    # spectrum.py (6 functions)
    "plot_time_waveform",
    "plot_fft_spectrum",
    "plot_envelope_spectrum",
    "plot_wavelet_transform",
    "plot_stft",
    "plot_emd",
    # shap_explainer.py (4 functions)
    "explain_model",
    "plot_summary",
    "plot_waterfall",
    "plot_dependence",
    # fault_map.py (3 functions)
    "compute_fault_frequency",
    "plot_fault_diagnosis",
    "compare_fault_modes",
]
