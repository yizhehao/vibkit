"""Base model abstract class for fault diagnosis."""

# Feature matrices follow the scikit-learn convention of uppercase ``X``
# (e.g., ``X_train``, ``X_test``). Suppress pep8-naming N803/N806 so the
# standard ML API is not forced into lowercase.
# ruff: noqa: N803, N806

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseModel(ABC):
    """Abstract base class for all diagnosis models.

    All classifiers in VibKit should inherit from this class and
    implement the abstract methods to provide a unified interface for
    training, prediction, evaluation, persistence, and parameter access.
    """

    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the model on the given training data.

        Args:
            X_train: Training features of shape (n_samples, ...).
            y_train: Training labels of shape (n_samples,).
        """
        ...

    @abstractmethod
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Predict labels for the given test data.

        Args:
            X_test: Test features of shape (n_samples, ...).

        Returns:
            Predicted labels of shape (n_samples,).
        """
        ...

    def predict_batch(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Predict labels for a batch of samples.

        Default implementation loops over rows calling
        :meth:`predict` on each single-sample slice. Subclasses should
        override with a vectorized implementation for performance.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of predicted labels of shape (n_samples,).
        """
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return np.array([self.predict(X[i : i + 1])[0] for i in range(len(X))])

    @abstractmethod
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
        """Evaluate the model on the given test data.

        Args:
            X_test: Test features.
            y_test: True labels.

        Returns:
            A dict with metrics such as accuracy, precision, recall, f1.
        """
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        """Save the model to the given path.

        Args:
            path: Destination file path.
        """
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """Load the model from the given path.

        Args:
            path: Source file path.
        """
        ...

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Return the model's hyperparameters.

        Returns:
            A dict of hyperparameter name to value.
        """
        ...
