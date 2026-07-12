"""Cross-condition / cross-dataset generalization analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend.
import matplotlib.pyplot as plt
import numpy as np

from vibkit.experiments.runner import ExperimentResults, ModelResult


def _filter_results(results: list[ModelResult], split_mode: str) -> list[ModelResult]:
    """Filter results by split mode."""
    return [r for r in results if r.split_mode == split_mode]


def _mean_accuracy(results: list[ModelResult]) -> float:
    """Compute mean accuracy across a list of results."""
    if not results:
        return 0.0
    accs = [r.metrics.get("accuracy", 0.0) for r in results]
    return float(np.mean(accs))


def analyze_load_transfer(results: ExperimentResults | list[ModelResult]) -> dict[str, Any]:
    """Analyze transfer performance across operating loads.

    Compares segment-level (same-condition) accuracy with cross_load
    accuracy, computing the generalization gap.

    Args:
        results: ExperimentResults or list of ModelResult.

    Returns:
        A dict with per-model segment accuracy, cross_load accuracy,
        and the generalization gap.
    """
    rs = results.results if isinstance(results, ExperimentResults) else results
    segment_by_model: dict[str, list[float]] = {}
    cross_load_by_model: dict[str, list[float]] = {}
    for r in rs:
        if r.split_mode == "segment":
            segment_by_model.setdefault(r.model_name, []).append(r.metrics.get("accuracy", 0.0))
        elif r.split_mode == "cross_load":
            cross_load_by_model.setdefault(r.model_name, []).append(r.metrics.get("accuracy", 0.0))

    analysis: dict[str, Any] = {"by_model": {}}
    for model in set(segment_by_model) | set(cross_load_by_model):
        seg_acc = float(np.mean(segment_by_model.get(model, [0.0])))
        cl_acc = float(np.mean(cross_load_by_model.get(model, [0.0])))
        analysis["by_model"][model] = {
            "segment_accuracy": seg_acc,
            "cross_load_accuracy": cl_acc,
            "generalization_gap": seg_acc - cl_acc,
        }
    return analysis


def analyze_dataset_transfer(results: ExperimentResults | list[ModelResult]) -> dict[str, Any]:
    """Analyze cross-dataset transfer performance.

    Args:
        results: ExperimentResults or list of ModelResult.

    Returns:
        A dict with per-model cross_dataset accuracy.
    """
    rs = results.results if isinstance(results, ExperimentResults) else results
    by_model: dict[str, list[float]] = {}
    for r in rs:
        if r.split_mode == "cross_dataset":
            by_model.setdefault(r.model_name, []).append(r.metrics.get("accuracy", 0.0))
    return {"by_model": {m: float(np.mean(accs)) for m, accs in by_model.items()}}


def plot_generalization_gap(
    results: ExperimentResults | list[ModelResult],
    output_path: str | Path,
) -> None:
    """Plot the generalization gap between segment and cross_load accuracy.

    Args:
        results: ExperimentResults or list of ModelResult.
        output_path: Path to save the PNG figure.
    """
    analysis = analyze_load_transfer(results)
    by_model = analysis["by_model"]
    if not by_model:
        # Write an empty figure if no data.
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(
            0.5,
            0.5,
            "No data for generalization gap plot",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        fig.tight_layout()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return

    models = sorted(by_model.keys())
    seg_accs = [by_model[m]["segment_accuracy"] for m in models]
    cl_accs = [by_model[m]["cross_load_accuracy"] for m in models]
    gaps = [by_model[m]["generalization_gap"] for m in models]

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, seg_accs, width, label="Segment (upper bound)", color="steelblue")
    ax.bar(x + width / 2, cl_accs, width, label="Cross-load", color="coral")
    for i, gap in enumerate(gaps):
        ax.annotate(
            f"gap={gap:.3f}",
            (x[i], max(seg_accs[i], cl_accs[i]) + 0.02),
            ha="center",
            fontsize=8,
            color="dimgray",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title("Generalization Gap: Segment vs Cross-load")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
