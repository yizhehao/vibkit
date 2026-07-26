"""LSTM classifier with attention mechanism (PyTorch)."""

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
        raise ImportError("LSTMClassifier requires PyTorch. Install with: pip install torch")


if _HAS_TORCH:

    class _Attention(nn.Module):
        """Simple additive attention over LSTM outputs."""

        def __init__(self, hidden_dim: int) -> None:
            super().__init__()
            self.attn = nn.Linear(hidden_dim, 1)

        def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
            # lstm_out: (B, T, H). Compute attention weights then weighted sum.
            weights = torch.softmax(self.attn(lstm_out).squeeze(-1), dim=1)  # (B, T)
            context = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)  # (B, H)
            return context

    class _LSTMNet(nn.Module):
        """2-layer LSTM + Attention + FC."""

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            num_layers: int = 2,
            n_classes: int = 4,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.attention = _Attention(hidden_dim)
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden_dim, n_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T, input_dim)
            lstm_out, _ = self.lstm(x)  # (B, T, H)
            context = self.attention(lstm_out)  # (B, H)
            context = self.dropout(context)
            return self.classifier(context)


class LSTMClassifier(BaseModel):
    """LSTM classifier with 2 layers + attention + FC."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        epochs: int = 20,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        dropout: float = 0.3,
        seq_len: int = 128,
        random_state: int = 42,
    ) -> None:
        _require_torch()
        torch.manual_seed(random_state)
        self.params: dict[str, Any] = {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "dropout": dropout,
            "seq_len": seq_len,
            "random_state": random_state,
        }
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.seq_len = seq_len
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net: _LSTMNet | None = None
        self.n_classes: int = 0
        self.input_dim: int = 1
        self.history: dict[str, list[float]] = {"loss": [], "acc": []}

    def _prepare_sequences(self, X: np.ndarray) -> torch.Tensor:
        # Reshape to (n_samples, seq_len, input_dim). Pad/truncate to seq_len.
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        elif X.ndim == 3:
            X = X.reshape(X.shape[0], -1)
        n, total_len = X.shape
        # Truncate or pad to seq_len.
        if total_len >= self.seq_len:
            X = X[:, : self.seq_len]
        else:
            pad = np.zeros((n, self.seq_len - total_len), dtype=np.float32)
            X = np.concatenate([X, pad], axis=1)
        # input_dim = 1 (single-channel vibration signal).
        return torch.from_numpy(X).unsqueeze(-1)  # (n, seq_len, 1)

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.input_dim = 1
        self.n_classes = int(np.max(y_train)) + 1
        self.net = _LSTMNet(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            n_classes=self.n_classes,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()

        X_t = self._prepare_sequences(X_train).to(self.device)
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
        X_t = self._prepare_sequences(X_test).to(self.device)
        with torch.no_grad():
            out = self.net(X_t)
        return out.argmax(dim=1).cpu().numpy()

    def predict_batch(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Vectorized batch prediction via a single forward pass.

        ``predict`` already processes the full batch in one forward pass
        (the batch dimension is preserved by :meth:`_prepare_sequences`),
        so we simply delegate to it.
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
                    "input_dim": self.input_dim,
                },
                f,
            )

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.params = data["params"]
        self.n_classes = data["n_classes"]
        self.input_dim = data["input_dim"]
        self.hidden_dim = self.params["hidden_dim"]
        self.num_layers = self.params["num_layers"]
        self.dropout = self.params["dropout"]
        self.seq_len = self.params["seq_len"]
        # Restore training hyperparameters so train() after load() works.
        self.epochs = self.params["epochs"]
        self.batch_size = self.params["batch_size"]
        self.learning_rate = self.params["learning_rate"]
        self.net = _LSTMNet(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            n_classes=self.n_classes,
            dropout=self.dropout,
        ).to(self.device)
        if data["state_dict"] is not None:
            self.net.load_state_dict(data["state_dict"])

    def get_params(self) -> dict[str, Any]:
        return dict(self.params)
