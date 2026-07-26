"""1D-CNN classifier for vibration signal classification (PyTorch)."""

# Feature matrices follow the scikit-learn convention of uppercase ``X``
# (e.g., ``X_train``, ``X_test``). Suppress pep8-naming N803/N806 so the
# standard ML API is not forced into lowercase.
# ruff: noqa: N803, N806

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

from vibkit.models.base import BaseModel
from vibkit.utils.metrics import accuracy, confusion_matrix, precision_recall_f1


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError("CNNClassifier requires PyTorch. Install with: pip install torch")


if _HAS_TORCH:

    class _CNNNet(nn.Module):
        """1D-CNN architecture: 3 conv blocks + GAP + FC."""

        def __init__(
            self,
            input_length: int,
            n_classes: int,
            channels: tuple[int, ...] = (16, 32, 64),
            kernel_size: int = 7,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            blocks: list[nn.Module] = []
            in_ch = 1
            for ch in channels:
                blocks.append(nn.Conv1d(in_ch, ch, kernel_size, padding=kernel_size // 2))
                blocks.append(nn.BatchNorm1d(ch))
                blocks.append(nn.ReLU())
                blocks.append(nn.MaxPool1d(2))
                in_ch = ch
            self.features = nn.Sequential(*blocks)
            self.gap = nn.AdaptiveAvgPool1d(1)
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(in_ch, n_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.features(x)
            x = self.gap(x).squeeze(-1)  # (B, C)
            x = self.dropout(x)
            return self.classifier(x)


class CNNClassifier(BaseModel):
    """1D-CNN classifier with 3 conv blocks + global average pooling.

    Attributes:
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        learning_rate: Adam learning rate.
        device: 'cuda' if available else 'cpu'.
        history: Training history dict with 'loss' and 'acc' lists.
    """

    def __init__(
        self,
        epochs: int = 20,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        channels: tuple[int, ...] = (16, 32, 64),
        kernel_size: int = 7,
        dropout: float = 0.3,
        random_state: int = 42,
    ) -> None:
        _require_torch()
        torch.manual_seed(random_state)
        self.params: dict[str, Any] = {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "channels": channels,
            "kernel_size": kernel_size,
            "dropout": dropout,
            "random_state": random_state,
        }
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.channels = channels
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net: _CNNNet | None = None
        self.n_classes: int = 0
        self.input_length: int = 0
        self.history: dict[str, list[float]] = {"loss": [], "acc": []}

    def _to_tensor(self, X: np.ndarray) -> torch.Tensor:
        # Ensure 2D (n_samples, input_length) -> add channel dim -> (n, 1, L).
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        elif X.ndim == 3:
            X = X.reshape(X.shape[0], -1)
        return torch.from_numpy(X).unsqueeze(1)

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        X_train = np.asarray(X_train, dtype=np.float32)
        if X_train.ndim == 3:
            X_train = X_train.reshape(X_train.shape[0], -1)
        self.input_length = X_train.shape[1]
        self.n_classes = int(np.max(y_train)) + 1
        self.net = _CNNNet(
            input_length=self.input_length,
            n_classes=self.n_classes,
            channels=self.channels,
            kernel_size=self.kernel_size,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()

        X_t = self._to_tensor(X_train).to(self.device)
        y_t = torch.from_numpy(np.asarray(y_train, dtype=np.int64)).to(self.device)

        n = X_t.shape[0]
        for _epoch in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n)
            epoch_loss = 0.0
            correct = 0
            for i in range(0, n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                xb = X_t[idx]
                yb = y_t[idx]
                optimizer.zero_grad()
                out = self.net(xb)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)
                correct += (out.argmax(dim=1) == yb).sum().item()
            self.history["loss"].append(epoch_loss / n)
            self.history["acc"].append(correct / n)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Model not trained. Call train() first.")
        self.net.eval()
        X_t = self._to_tensor(X_test).to(self.device)
        with torch.no_grad():
            out = self.net(X_t)
        return out.argmax(dim=1).cpu().numpy()

    def predict_batch(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Vectorized batch prediction via a single forward pass.

        ``predict`` already processes the full batch in one forward pass
        (the batch dimension is preserved by :meth:`_to_tensor`), so we
        simply delegate to it.
        """
        return self.predict(X)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
        y_pred = self.predict(X_test)
        y_test = np.asarray(y_test)
        labels = np.unique(y_test)
        if len(labels) > 2:
            avg = "macro"
        elif len(labels) == 2 and 1 in labels:
            avg = "binary"
        else:
            avg = "macro"
        p, r, f1 = precision_recall_f1(y_test, y_pred, average=avg)
        return {
            "accuracy": accuracy(y_test, y_pred),
            "precision": p,
            "recall": r,
            "f1": f1,
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "state_dict": (
                        {k: v.cpu() for k, v in self.net.state_dict().items()}
                        if self.net else None
                    ),
                    "params": self.params,
                    "n_classes": self.n_classes,
                    "input_length": self.input_length,
                },
                f,
            )

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.params = data["params"]
        self.n_classes = data["n_classes"]
        self.input_length = data["input_length"]
        # Restore instance attributes from saved params so train() after load() works.
        self.epochs = self.params["epochs"]
        self.batch_size = self.params["batch_size"]
        self.learning_rate = self.params["learning_rate"]
        self.channels = self.params["channels"]
        self.kernel_size = self.params["kernel_size"]
        self.dropout = self.params["dropout"]
        self.random_state = self.params["random_state"]
        self.net = _CNNNet(
            input_length=self.input_length,
            n_classes=self.n_classes,
            channels=self.params["channels"],
            kernel_size=self.params["kernel_size"],
            dropout=self.params["dropout"],
        ).to(self.device)
        if data["state_dict"] is not None:
            self.net.load_state_dict(data["state_dict"])

    def get_params(self) -> dict[str, Any]:
        return dict(self.params)
