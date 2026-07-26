"""Data splitting utilities with anti-leakage protocols.

This module provides four splitting protocols for vibration fault diagnosis
experiments, each with different rigor levels regarding data leakage:

1. segment_split: Random split at the segment level (OPTIMISTIC UPPER BOUND,
   known to leak information between train/test due to overlapping segments
   from the same bearing).
2. bearing_split: Split at the bearing level (STRICT EVALUATION, no leakage
   because all segments from one bearing go to only one set).
3. cross_load_split: Split across operating loads (generalization evaluation
   across working conditions).
4. cross_dataset_split: Split across datasets (cross-domain evaluation).
"""

# Feature matrices follow the scikit-learn convention of uppercase ``X``
# (e.g., ``X_train``, ``X_test``). Suppress pep8-naming N803/N806 so the
# standard ML API is not forced into lowercase.
# ruff: noqa: N803, N806

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass
class SplitResult:
    """Result of a data split.

    Attributes:
        X_train: Training features of shape (n_train, ...).
        X_test: Test features of shape (n_test, ...).
        y_train: Training labels.
        y_test: Test labels.
        metadata: Dict with split mode, sample counts, bearing IDs, etc.
    """

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


def segment_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.3,
    random_state: int | None = 42,
) -> SplitResult:
    """Random segment-level split (optimistic upper bound).

    .. warning::

        This split randomly partitions individual signal segments, which
        typically come from the same bearing/operating condition. Adjacent
        or overlapping segments from the same bearing can appear in both
        train and test sets, leading to **data leakage** and **overly
        optimistic** performance estimates. Use only as an upper-bound
        reference; prefer bearing_split for rigorous evaluation.

    Args:
        X: Feature matrix or signal array of shape (n_samples, ...).
        y: Labels of shape (n_samples,).
        test_size: Fraction of data to use as test set.
        random_state: Random seed for reproducibility.

    Returns:
        A SplitResult with metadata {"mode": "segment", ...}.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if len(np.unique(y)) > 1 else None,
    )
    return SplitResult(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        metadata={
            "mode": "segment",
            "n_train": len(X_train),
            "n_test": len(X_test),
            "test_size": test_size,
            "leakage_risk": "high (segments from the same bearing may overlap)",
            "evaluation_meaning": "optimistic upper bound",
        },
    )


def bearing_split(
    X: np.ndarray,
    y: np.ndarray,
    bearing_ids: np.ndarray,
    test_bearings: list[Any] | None = None,
    random_state: int | None = 42,
) -> SplitResult:
    """Bearing-level split (strict evaluation, no leakage).

    All segments from the same bearing go to exactly one of train or test,
    eliminating inter-segment leakage from the same bearing. This provides
    a **strict, realistic** estimate of model performance on unseen bearings.

    By default, if test_bearings is None, the unique bearing IDs are sorted
    and split so that approximately 30% of bearings go to the test set. For
    CWRU-like datasets, callers can pass explicit bearing IDs (e.g.,
    different fault diameters) to control the split.

    Args:
        X: Feature matrix of shape (n_samples, ...).
        y: Labels of shape (n_samples,).
        bearing_ids: Array of bearing identifiers of shape (n_samples,).
        test_bearings: Optional explicit list of bearing IDs to put in test set.
        random_state: Random seed for reproducibility (used when
            test_bearings is None).

    Returns:
        A SplitResult with metadata including train/test bearing ID sets.

    Raises:
        ValueError: If test_bearings contains IDs not present in bearing_ids.
    """
    rng = np.random.default_rng(random_state)
    unique_bearings = np.unique(bearing_ids)

    if test_bearings is None:
        # Default: shuffle and take ~30% of bearings for test.
        shuffled = unique_bearings.copy()
        rng.shuffle(shuffled)
        n_test = max(1, int(round(len(shuffled) * 0.3)))
        test_bearings_list = shuffled[:n_test].tolist()
    else:
        test_bearings_list = list(test_bearings)
        # Validate.
        missing = [b for b in test_bearings_list if b not in unique_bearings]
        if missing:
            raise ValueError(f"test_bearings contains IDs not in bearing_ids: {missing}")

    test_set = set(test_bearings_list)
    train_mask = np.array([b not in test_set for b in bearing_ids])
    test_mask = ~train_mask

    # Check that both sets are non-empty.
    if not train_mask.any() or not test_mask.any():
        raise ValueError(
            "Split resulted in an empty train or test set. Check test_bearings parameter."
        )

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    train_bearings = sorted(set(bearing_ids[train_mask].tolist()))
    test_bearings_actual = sorted(set(bearing_ids[test_mask].tolist()))

    return SplitResult(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        metadata={
            "mode": "bearing",
            "n_train": len(X_train),
            "n_test": len(X_test),
            "train_bearings": train_bearings,
            "test_bearings": test_bearings_actual,
            "leakage_risk": "none (bearing-level isolation)",
            "evaluation_meaning": "strict evaluation on unseen bearings",
        },
    )


def cross_load_split(
    X: np.ndarray,
    y: np.ndarray,
    load_ids: np.ndarray,
    train_loads: list[Any],
    test_loads: list[Any],
) -> SplitResult:
    """Cross-load (cross-condition) split for generalization evaluation.

    Train and test are partitioned by operating load (e.g., RPM or torque
    level). The model is trained on some loads and tested on unseen loads,
    measuring **cross-condition generalization**. Performance is typically
    lower than same-condition splits due to distribution shift.

    Args:
        X: Feature matrix of shape (n_samples, ...).
        y: Labels of shape (n_samples,).
        load_ids: Array of load identifiers (e.g., RPM values) per sample.
        train_loads: List of load IDs for the training set.
        test_loads: List of load IDs for the test set.

    Returns:
        A SplitResult with metadata including train/test load sets.

    Raises:
        ValueError: If train_loads or test_loads is empty, or if a specified
            load ID is not present in load_ids.
    """
    if not train_loads or not test_loads:
        raise ValueError("train_loads and test_loads must be non-empty.")

    unique_loads = set(np.unique(load_ids).tolist())
    for name, loads in [("train_loads", train_loads), ("test_loads", test_loads)]:
        missing = [load_id for load_id in loads if load_id not in unique_loads]
        if missing:
            raise ValueError(f"{name} contains IDs not in load_ids: {missing}")

    train_set = set(train_loads)
    test_set = set(test_loads)

    # Validate that train and test loads are disjoint.
    overlap = train_set & test_set
    if overlap:
        raise ValueError(
            f"train_loads and test_loads must be disjoint; overlapping load IDs: {sorted(overlap)}"
        )

    train_mask = np.array([load_id in train_set for load_id in load_ids])
    test_mask = np.array([load_id in test_set for load_id in load_ids])

    if not train_mask.any() or not test_mask.any():
        raise ValueError(
            "Split resulted in an empty train or test set. "
            "Check train_loads/test_loads against load_ids."
        )

    return SplitResult(
        X_train=X[train_mask],
        X_test=X[test_mask],
        y_train=y[train_mask],
        y_test=y[test_mask],
        metadata={
            "mode": "cross_load",
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
            "train_loads": sorted(train_set),
            "test_loads": sorted(test_set),
            "leakage_risk": "none across loads (loads fully isolated)",
            "evaluation_meaning": "cross-condition generalization",
        },
    )


def cross_dataset_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    train_dataset: str = "source",
    test_dataset: str = "target",
) -> SplitResult:
    """Cross-dataset split for cross-domain evaluation.

    Combine a full dataset as train and another full dataset as test, then
    return a SplitResult. This evaluates the most challenging scenario:
    transferring a model trained on one dataset (e.g., CWRU) to another
    (e.g., XJTU-SY).

    Args:
        X_train: Training features from the source dataset.
        y_train: Training labels from the source dataset.
        X_test: Test features from the target dataset.
        y_test: Test labels from the target dataset.
        train_dataset: Name of the source dataset (for metadata).
        test_dataset: Name of the target dataset (for metadata).

    Returns:
        A SplitResult with metadata including dataset names.
    """
    return SplitResult(
        X_train=np.asarray(X_train),
        X_test=np.asarray(X_test),
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        metadata={
            "mode": "cross_dataset",
            "n_train": len(X_train),
            "n_test": len(X_test),
            "train_dataset": train_dataset,
            "test_dataset": test_dataset,
            "leakage_risk": "none across datasets",
            "evaluation_meaning": "cross-domain generalization",
        },
    )
