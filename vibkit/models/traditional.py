"""Traditional machine learning classifiers."""

# Feature matrices follow the scikit-learn convention of uppercase ``X``
# (e.g., ``X_train``, ``X_test``). Suppress pep8-naming N803/N806 so the
# standard ML API is not forced into lowercase.
# ruff: noqa: N803, N806

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from vibkit.models.base import BaseModel
from vibkit.utils.metrics import accuracy, confusion_matrix, precision_recall_f1


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute standard classification metrics."""
    labels = np.unique(y_true)
    if len(labels) > 2:
        avg = "macro"
    elif len(labels) == 2 and 1 in labels:
        avg = "binary"
    else:
        avg = "macro"  # 2-class but labels don't contain positive_label=1; macro is safe.
    p, r, f1 = precision_recall_f1(y_true, y_pred, average=avg)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": p,
        "recall": r,
        "f1": f1,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


class SVMClassifier(BaseModel):
    """Support Vector Machine classifier (sklearn.svm.SVC)."""

    def __init__(self, kernel: str = "rbf", C: float = 1.0, **kwargs: Any) -> None:
        # Store hyperparameters and create the sklearn estimator.
        self.params: dict[str, Any] = {"kernel": kernel, "C": C, **kwargs}
        self.model = SVC(**self.params)

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Vectorized batch prediction via sklearn."""
        return self.model.predict(np.asarray(X))

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
        y_pred = self.predict(X_test)
        return _evaluate_predictions(np.asarray(y_test), y_pred)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "params": self.params}, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            self.model = data["model"]
            self.params = data["params"]
        else:
            self.model = data

    def get_params(self) -> dict[str, Any]:
        return dict(self.params)


class RFClassifier(BaseModel):
    """Random Forest classifier (sklearn.ensemble.RandomForestClassifier)."""

    def __init__(
        self, n_estimators: int = 100, max_depth: int | None = None, **kwargs: Any
    ) -> None:
        self.params: dict[str, Any] = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            **kwargs,
        }
        self.model = RandomForestClassifier(**self.params)

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Vectorized batch prediction via sklearn."""
        return self.model.predict(np.asarray(X))

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
        y_pred = self.predict(X_test)
        return _evaluate_predictions(np.asarray(y_test), y_pred)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "params": self.params}, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            self.model = data["model"]
            self.params = data["params"]
        else:
            # Backward-compatible with old format (model-only pickle).
            self.model = data

    def get_params(self) -> dict[str, Any]:
        return dict(self.params)


class KNNClassifier(BaseModel):
    """K-Nearest Neighbors classifier (sklearn.neighbors.KNeighborsClassifier)."""

    def __init__(self, n_neighbors: int = 5, **kwargs: Any) -> None:
        self.params: dict[str, Any] = {"n_neighbors": n_neighbors, **kwargs}
        self.model = KNeighborsClassifier(**self.params)

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Vectorized batch prediction via sklearn."""
        return self.model.predict(np.asarray(X))

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
        y_pred = self.predict(X_test)
        return _evaluate_predictions(np.asarray(y_test), y_pred)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "params": self.params}, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            self.model = data["model"]
            self.params = data["params"]
        else:
            self.model = data

    def get_params(self) -> dict[str, Any]:
        return dict(self.params)


class XGBoostClassifier(BaseModel):
    """XGBoost classifier (requires optional xgboost dependency)."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 6, **kwargs: Any) -> None:
        # Defer import to raise a clear error only when used without xgboost.
        try:
            import xgboost as xgb  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "XGBoostClassifier requires the 'xgboost' package. "
                "Install with: pip install xgboost"
            ) from e
        self.params: dict[str, Any] = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            **kwargs,
        }
        self.model = xgb.XGBClassifier(**self.params)

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Vectorized batch prediction via sklearn."""
        return self.model.predict(np.asarray(X))

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
        y_pred = self.predict(X_test)
        return _evaluate_predictions(np.asarray(y_test), y_pred)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "params": self.params}, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            self.model = data["model"]
            self.params = data["params"]
        else:
            self.model = data

    def get_params(self) -> dict[str, Any]:
        return dict(self.params)
