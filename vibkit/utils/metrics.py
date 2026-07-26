"""Evaluation metrics for classification."""

from typing import Any

import numpy as np


def _to_array(y) -> np.ndarray:
    """Convert input to a 1D numpy array."""
    return np.asarray(y).ravel()


def accuracy(y_true, y_pred) -> float:
    """Compute classification accuracy.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Accuracy in [0, 1].
    """
    y_true = _to_array(y_true)
    y_pred = _to_array(y_pred)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def precision_recall_f1(
    y_true,
    y_pred,
    average: str = "binary",
    positive_label: Any = 1,
) -> tuple[float, float, float]:
    """Compute precision, recall, and F1 score.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        average: Averaging strategy: "binary" (use positive_label),
            "micro", "macro".
        positive_label: Label treated as positive in binary mode.

    Returns:
        A tuple (precision, recall, f1).
    """
    y_true = _to_array(y_true)
    y_pred = _to_array(y_pred)

    def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        # Compute (precision, recall, f1) from raw counts.
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return p, r, f

    if average == "binary":
        tp = int(np.sum((y_true == positive_label) & (y_pred == positive_label)))
        fp = int(np.sum((y_true != positive_label) & (y_pred == positive_label)))
        fn = int(np.sum((y_true == positive_label) & (y_pred != positive_label)))
        p, r, f = _prf(tp, fp, fn)
        return float(p), float(r), float(f)

    if average == "micro":
        # Globally aggregate TP/FP/FN across all classes.
        labels = np.unique(np.concatenate([y_true, y_pred]))
        total_tp = total_fp = total_fn = 0
        for label in labels:
            total_tp += int(np.sum((y_true == label) & (y_pred == label)))
            total_fp += int(np.sum((y_true != label) & (y_pred == label)))
            total_fn += int(np.sum((y_true == label) & (y_pred != label)))
        p, r, f = _prf(total_tp, total_fp, total_fn)
        return float(p), float(r), float(f)

    if average == "macro":
        # Average per-class precision/recall/f1 uniformly.
        labels = np.unique(np.concatenate([y_true, y_pred]))
        precisions: list[float] = []
        recalls: list[float] = []
        f1s: list[float] = []
        for label in labels:
            tp = int(np.sum((y_true == label) & (y_pred == label)))
            fp = int(np.sum((y_true != label) & (y_pred == label)))
            fn = int(np.sum((y_true == label) & (y_pred != label)))
            p, r, f = _prf(tp, fp, fn)
            precisions.append(p)
            recalls.append(r)
            f1s.append(f)
        if not precisions:
            return 0.0, 0.0, 0.0
        return (
            float(np.mean(precisions)),
            float(np.mean(recalls)),
            float(np.mean(f1s)),
        )

    raise ValueError(f"Unsupported average mode: {average}")


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """Compute the confusion matrix.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        labels: Optional ordered list of labels.

    Returns:
        A 2D numpy array of shape (n_labels, n_labels) where rows are
        true labels and columns are predicted labels.
    """
    y_true = _to_array(y_true)
    y_pred = _to_array(y_pred)
    if labels is None:
        labels = list(np.unique(np.concatenate([y_true, y_pred])))
    else:
        labels = list(labels)
    index = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    matrix = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        if t in index and p in index:
            matrix[index[t], index[p]] += 1
    return matrix


def classification_report(y_true, y_pred, labels=None) -> str:
    """Generate a text classification report.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        labels: Optional ordered list of labels.

    Returns:
        A formatted string report with per-class precision/recall/f1/support,
        plus overall accuracy and macro average.
    """
    y_true = _to_array(y_true)
    y_pred = _to_array(y_pred)
    if labels is None:
        labels = list(np.unique(np.concatenate([y_true, y_pred])))
    else:
        labels = list(labels)

    header = f"{'':>12}{'precision':>10}{'recall':>10}{'f1-score':>10}{'support':>10}"
    lines = [header, ""]

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    total_support = 0
    for label in labels:
        tp = int(np.sum((y_true == label) & (y_pred == label)))
        fp = int(np.sum((y_true != label) & (y_pred == label)))
        fn = int(np.sum((y_true == label) & (y_pred != label)))
        support = int(np.sum(y_true == label))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)
        total_support += support
        row = f"{str(label):>12}{p:>10.4f}{r:>10.4f}{f:>10.4f}{support:>10}"
        lines.append(row)

    lines.append("")
    acc = accuracy(y_true, y_pred)
    acc_support = int(len(y_true))
    acc_row = f"{'accuracy':>12}{'':>10}{'':>10}{acc:>10.4f}{acc_support:>10}"
    lines.append(acc_row)

    macro_p = float(np.mean(precisions)) if precisions else 0.0
    macro_r = float(np.mean(recalls)) if recalls else 0.0
    macro_f = float(np.mean(f1s)) if f1s else 0.0
    macro_row = (
        f"{'macro avg':>12}{macro_p:>10.4f}{macro_r:>10.4f}{macro_f:>10.4f}{total_support:>10}"
    )
    lines.append(macro_row)

    return "\n".join(lines)
