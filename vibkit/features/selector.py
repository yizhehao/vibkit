"""Feature selection utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV, SelectKBest, mutual_info_classif


def select_k_best(
    features: np.ndarray,
    labels: np.ndarray,
    k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the k best features using mutual information.

    Args:
        features: Feature matrix of shape (n_samples, n_features).
        labels: Target labels of shape (n_samples,).
        k: Number of features to select.

    Returns:
        A tuple (selected_features, selected_indices) where
        selected_features has shape (n_samples, k) and
        selected_indices has shape (k,).
    """
    k = min(k, features.shape[1])
    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    selected = selector.fit_transform(features, labels)
    indices = np.where(selector.get_support())[0]
    return selected, indices


def recursive_feature_elimination(
    features: np.ndarray,
    labels: np.ndarray,
    n_features: int = 10,
    cv: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Recursive feature elimination with cross-validation.

    Args:
        features: Feature matrix (n_samples, n_features).
        labels: Target labels.
        n_features: Target number of features (passed via min_features_to_select).
        cv: Number of cross-validation folds.

    Returns:
        A tuple (selected_features, selected_indices).
    """
    n_features = min(n_features, features.shape[1])
    estimator = RandomForestClassifier(n_estimators=30, random_state=42)
    selector = RFECV(
        estimator,
        step=1,
        cv=min(cv, max(2, min(5, len(labels) // 2))),
        min_features_to_select=n_features,
    )
    selected = selector.fit_transform(features, labels)
    indices = np.where(selector.get_support())[0]
    return selected, indices


def feature_correlation(features: np.ndarray) -> np.ndarray:
    """Compute the Pearson correlation matrix of features.

    Args:
        features: Feature matrix of shape (n_samples, n_features).

    Returns:
        Correlation matrix of shape (n_features, n_features).
    """
    return np.corrcoef(features, rowvar=False)


def plot_feature_importance(
    features: np.ndarray,
    labels: np.ndarray,
    output_path: str | Path | None = None,
    feature_names: list[str] | None = None,
) -> np.ndarray:
    """Plot feature importance via random forest and optionally save to file.

    Args:
        features: Feature matrix (n_samples, n_features).
        labels: Target labels.
        output_path: Optional path to save the PNG figure.
        feature_names: Optional list of feature names for the x-axis.

    Returns:
        Array of feature importances of shape (n_features,).
    """
    import matplotlib

    matplotlib.use("Agg")  # Use non-interactive backend.
    import matplotlib.pyplot as plt

    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(features, labels)
    importances = rf.feature_importances_

    n = len(importances)
    if feature_names is None:
        feature_names = [f"f{i}" for i in range(n)]

    # Sort importances descending.
    order = np.argsort(importances)[::-1]
    sorted_imp = importances[order]
    sorted_names = [feature_names[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(n), sorted_imp, color="steelblue")
    ax.set_xticks(range(n))
    ax.set_xticklabels(sorted_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Importance")
    ax.set_title("Feature Importance (Random Forest)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    try:
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=100, bbox_inches="tight")
    finally:
        plt.close(fig)
    return importances
