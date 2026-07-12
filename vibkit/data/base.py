"""Dataset abstract base class defining the unified interface."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseDataset(ABC):
    """Abstract base class for all vibration datasets.

    All dataset loaders in VibKit should inherit from this class and
    implement the abstract methods to provide a unified interface for
    data loading, signal/label access, metadata, and train/test split.

    Attributes:
        root: Root directory where the dataset is stored.
        name: Dataset name.
    """

    def __init__(self, root: str, name: str | None = None) -> None:
        # Initialize dataset root directory and optional name.
        self.root = root
        self.name = name

    @abstractmethod
    def load_data(self) -> dict[str, Any]:
        """Load raw data from disk.

        Returns:
            A dict containing signals, labels, and metadata.
        """
        ...

    @abstractmethod
    def get_signals(self) -> np.ndarray:
        """Return vibration signal array.

        Returns:
            A numpy array of shape (n_samples, n_points) or (n_points,).
        """
        ...

    @abstractmethod
    def get_labels(self) -> np.ndarray:
        """Return fault labels for each sample.

        Returns:
            A numpy array of shape (n_samples,).
        """
        ...

    @abstractmethod
    def get_metadata(self) -> dict[str, Any]:
        """Return dataset metadata (sampling rate, rpm, fault size, etc.).

        Returns:
            A dict of metadata key-value pairs.
        """
        ...

    @abstractmethod
    def train_test_split(
        self, test_size: float = 0.2, random_state: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train and test sets.

        Args:
            test_size: Fraction of data to use as test set.
            random_state: Random seed for reproducibility.

        Returns:
            A tuple (X_train, X_test, y_train, y_test).
        """
        ...

    def info(self) -> dict[str, Any]:
        """Return basic dataset info."""
        return {"name": self.name, "root": self.root}
