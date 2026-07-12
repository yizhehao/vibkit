"""VibKit diagnosis models subpackage."""

from __future__ import annotations

from typing import Any

from vibkit.models.base import BaseModel
from vibkit.models.traditional import KNNClassifier, RFClassifier, SVMClassifier

__all__ = [
    "BaseModel",
    "SVMClassifier",
    "RFClassifier",
    "KNNClassifier",
    "XGBoostClassifier",
    "CNNClassifier",
    "LSTMClassifier",
    "get_model",
    "MODEL_REGISTRY",
]


# Lazy imports for optional-dependency models.
def _get_xgboost():
    from vibkit.models.traditional import XGBoostClassifier

    return XGBoostClassifier


def _get_cnn():
    from vibkit.models.cnn import CNNClassifier

    return CNNClassifier


def _get_lstm():
    from vibkit.models.lstm import LSTMClassifier

    return LSTMClassifier


# Model registry mapping name -> factory (lazy).
MODEL_REGISTRY: dict[str, Any] = {
    "svm": SVMClassifier,
    "rf": RFClassifier,
    "knn": KNNClassifier,
    "xgboost": _get_xgboost,
    "cnn": _get_cnn,
    "lstm": _get_lstm,
}


def get_model(name: str, **kwargs: Any) -> BaseModel:
    """Get a model instance by name.

    Args:
        name: Model name: 'svm', 'rf', 'knn', 'xgboost', 'cnn', 'lstm'.
        **kwargs: Model-specific hyperparameters.

    Returns:
        A BaseModel instance.

    Raises:
        ValueError: If the model name is not registered.
    """
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model name: {name!r}. Available: {sorted(MODEL_REGISTRY)}")
    entry = MODEL_REGISTRY[key]
    # Lazy entries are callables returning the class.
    cls = entry() if callable(entry) and not isinstance(entry, type) else entry
    return cls(**kwargs)


# Convenience properties (raise ImportError at import time only if accessed).
def __getattr__(name: str):
    if name == "XGBoostClassifier":
        return _get_xgboost()
    if name == "CNNClassifier":
        return _get_cnn()
    if name == "LSTMClassifier":
        return _get_lstm()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
