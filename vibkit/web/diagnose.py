"""VibKit web diagnosis pipeline.

Encapsulates the full vibration signal diagnosis pipeline: preprocessing,
feature extraction, classification (with a synthetic heuristic fallback),
and Base64-encoded visualization figure generation. Framework-agnostic —
does not import Flask, so it can be unit-tested independently.
"""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Ensure headless rendering before pyplot is imported.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:  # scipy is a hard dependency, but wrap for robustness.
    from scipy.io import loadmat
except ImportError:  # pragma: no cover
    loadmat = None  # type: ignore[assignment]

from vibkit.features import extract_all_features
from vibkit.interpret.spectrum import (
    plot_envelope_spectrum,
    plot_fft_spectrum,
    plot_time_waveform,
)
from vibkit.sigproc.freq_domain import envelope_spectrum
from vibkit.sigproc.preprocess import normalize


class DiagnosisService:
    """Encapsulates the full vibration signal diagnosis pipeline.

    Provides a single ``diagnose`` entry point that: preprocesses the signal,
    extracts features, runs a classifier, and generates Base64-encoded
    visualization figures. Includes a synthetic fallback so it works even
    without a trained model.
    """

    def __init__(self, model_name: str = "svm", model: Any = None) -> None:
        """Initialize the diagnosis service.

        Args:
            model_name: Default model name (e.g. ``"svm"``).
            model: Optional pre-trained model instance. If ``None``, the
                service runs in fallback heuristic mode.
        """
        self.model_name = model_name
        self.model = model

    def diagnose(
        self,
        signal: np.ndarray,
        fs: float,
        model_name: str | None = None,
    ) -> dict:
        """Run the full diagnosis pipeline on a single signal.

        Args:
            signal: 1D vibration signal.
            fs: Sampling frequency (Hz).
            model_name: Override model name. If ``None``, uses the default
                set at construction time.

        Returns:
            A dict with ``fault_type``, ``confidence``, ``model_name``,
            ``figures``, ``feature_importance``, ``features``, ``fs`` and
            ``signal_length`` keys.
        """
        signal = np.asarray(signal, dtype=float).flatten()
        resolved_name = model_name if model_name is not None else self.model_name

        # Capture raw RMS before normalization for the heuristic fallback.
        raw_rms = float(np.sqrt(np.mean(signal**2))) if signal.size > 0 else 0.0

        # 1. Preprocess (handle short signals gracefully).
        if signal.size >= 2:
            signal = normalize(signal, "zscore")
        features = extract_all_features(signal, fs)

        # 2. Diagnosis logic — trained model or fallback heuristic.
        if self.model is not None:
            feature_vec = [list(features.values())]
            label = self.model.predict(feature_vec)[0]
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(feature_vec)[0]
                confidence = float(np.max(probs))
            else:
                confidence = 1.0
            fault_type = str(label)
            used_model = resolved_name
        else:
            fault_type, confidence = self._fallback_diagnose(signal, fs, features, raw_rms=raw_rms)
            used_model = "fallback"

        # 3. Visualization figures (time, FFT, envelope).
        figures: list[str] = []
        for plot_fn in (
            plot_time_waveform,
            plot_fft_spectrum,
            plot_envelope_spectrum,
        ):
            fig, _ = plot_fn(signal, fs)
            figures.append(self._fig_to_base64(fig))
            plt.close(fig)

        # 4. Top-5 feature importance by absolute value (informational).
        sorted_feats = sorted(features.items(), key=lambda kv: abs(kv[1]), reverse=True)
        feature_importance = {k: float(v) for k, v in sorted_feats[:5]}

        return {
            "fault_type": fault_type,
            "confidence": confidence,
            "model_name": used_model,
            "figures": figures,
            "feature_importance": feature_importance,
            "features": {k: float(v) for k, v in features.items()},
            "fs": float(fs),
            "signal_length": int(signal.size),
        }

    def _fallback_diagnose(
        self,
        signal: np.ndarray,
        fs: float,
        features: dict[str, float],
        raw_rms: float = 0.0,
    ) -> tuple[str, float]:
        """Heuristic diagnosis used when no trained model is available.

        Args:
            signal: Preprocessed 1D signal.
            fs: Sampling frequency (Hz).
            features: Feature dict from ``extract_all_features``.
            raw_rms: RMS of the signal before normalization.

        Returns:
            A tuple ``(fault_type, confidence)``.
        """
        kurt_val = float(features.get("kurtosis", 0.0))
        if raw_rms < 0.3:
            return "Normal", 0.7
        if kurt_val > 5.0:
            return "Ball Fault", 0.65
        # Dominant peak of envelope spectrum in 100-200 Hz → inner race fault.
        try:
            freqs, env_mag = envelope_spectrum(signal, fs)
            if freqs.size > 0 and env_mag.size > 0:
                peak_freq = float(freqs[int(np.argmax(env_mag))])
                if 100.0 <= peak_freq <= 200.0:
                    return "Inner Race Fault", 0.6
        except Exception:  # noqa: BLE001
            pass
        return "Outer Race Fault", 0.55

    @staticmethod
    def _fig_to_base64(fig) -> str:
        """Encode a matplotlib figure as a Base64 PNG string.

        Args:
            fig: A matplotlib Figure instance.

        Returns:
            Base64-encoded PNG string.
        """
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def _parse_csv_fs(path: Path, default: float) -> float:
    """Parse a ``# fs=...`` comment from the top of a CSV file.

    Args:
        path: Path to the CSV file.
        default: Default sampling frequency if no comment is found.

    Returns:
        Sampling frequency (Hz).
    """
    with open(path, encoding="utf-8") as f:
        for _ in range(10):
            line = f.readline()
            if not line:
                break
            if line.startswith("#") and "fs" in line:
                match = re.search(r"fs\s*=\s*([0-9.]+)", line)
                if match:
                    return float(match.group(1))
    return default


def _csv_has_header(path: Path) -> bool:
    """Detect whether a CSV file has a header row.

    A header row is identified by a first (non-comment, non-empty) line whose
    first comma-separated token cannot be parsed as a float.

    Args:
        path: Path to the CSV file.

    Returns:
        True if the file appears to have a header row.
    """
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            stripped = line.strip()
            if not stripped:
                continue
            first_token = stripped.split(",")[0].strip().strip("\"'")
            try:
                float(first_token)
            except ValueError:
                return True
            return False
    return False


def load_signal_file(path: str) -> tuple[np.ndarray, float]:
    """Load a vibration signal from a CSV or MAT file.

    Args:
        path: Path to the signal file (``.csv`` or ``.mat``).

    Returns:
        A tuple ``(signal, fs)`` where ``signal`` is a 1D float array and
        ``fs`` is the sampling frequency (Hz).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file extension is unsupported or the data is empty.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Signal file not found: {path}")
    ext = p.suffix.lower()

    if ext == ".csv":
        fs = _parse_csv_fs(p, default=12000.0)
        header = 0 if _csv_has_header(p) else None
        df = pd.read_csv(p, comment="#", header=header)
        if df.shape[0] == 0:
            raise ValueError(f"Empty CSV data: {path}")
        if "signal" in df.columns:
            signal = df["signal"].to_numpy()
        else:
            signal = df.iloc[:, 0].to_numpy()
        if signal.size == 0:
            raise ValueError(f"Empty CSV data: {path}")
        return np.asarray(signal, dtype=float), fs

    if ext == ".mat":
        if loadmat is None:  # pragma: no cover
            raise ImportError("scipy is required to read .mat files")
        mat = loadmat(str(p))
        fs = 12000.0
        if "fs" in mat:
            fs_arr = np.asarray(mat["fs"]).flatten()
            if fs_arr.size > 0:
                fs = float(fs_arr[0])
        for key in ("data", "Y", "signal", "DE_time"):
            if key in mat:
                arr = np.asarray(mat[key]).flatten()
                if arr.size > 0:
                    return arr.astype(float), fs
        # Fallback: look for CWRU-style keys ending with DE_time or FE_time.
        for key in mat:
            if key.startswith("__"):
                continue
            if key.endswith("DE_time") or key.endswith("FE_time"):
                arr = np.asarray(mat[key]).flatten()
                if arr.size > 0:
                    return arr.astype(float), fs
        raise ValueError(f"No signal variable found in MAT file: {path}")

    raise ValueError(f"Unsupported file extension: {ext!r}")
