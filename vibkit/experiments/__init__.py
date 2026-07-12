"""VibKit experiments subpackage."""

from vibkit.experiments.cross_analysis import (
    analyze_dataset_transfer,
    analyze_load_transfer,
    plot_generalization_gap,
)
from vibkit.experiments.report import generate_report
from vibkit.experiments.runner import (
    ExperimentResults,
    ExperimentRunner,
    ModelResult,
)

__all__ = [
    "ExperimentRunner",
    "ExperimentResults",
    "ModelResult",
    "generate_report",
    "analyze_load_transfer",
    "analyze_dataset_transfer",
    "plot_generalization_gap",
]
