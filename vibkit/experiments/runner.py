"""Experiment runner for batch model comparison."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.model_selection import StratifiedKFold

from vibkit.data.splitter import (
    SplitResult,
    bearing_split,
    cross_dataset_split,
    cross_load_split,
    segment_split,
)
from vibkit.models import get_model
from vibkit.utils.logger import get_logger

logger = get_logger("vibkit.experiments")


@dataclass
class ModelResult:
    """Result of a single model on a single split.

    Attributes:
        model_name: Name of the model.
        split_mode: Split mode used (segment/bearing/cross_load/cross_dataset).
        fold: Fold index (0 if no CV).
        metrics: Dict of metrics (accuracy, precision, recall, f1).
        train_time: Training time in seconds.
    """

    model_name: str
    split_mode: str
    fold: int
    metrics: dict[str, Any]
    train_time: float


@dataclass
class ExperimentResults:
    """Aggregated results of an experiment run.

    Attributes:
        config: Experiment configuration dict.
        results: List of ModelResult objects.
    """

    config: dict[str, Any]
    results: list[ModelResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a serializable dict."""
        return {
            "config": self.config,
            "results": [asdict(r) for r in self.results],
        }

    def save(self, path: str | Path) -> None:
        """Save results to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> ExperimentResults:
        """Load results from a JSON file."""
        with Path(path).open(encoding="utf-8") as f:
            data = json.load(f)
        results = [ModelResult(**r) for r in data["results"]]
        return cls(config=data["config"], results=results)


class ExperimentRunner:
    """Run batch model comparison experiments from a YAML config.

    Supports multiple split modes (segment/bearing/cross_load/cross_dataset),
    k-fold cross-validation, and automatic metric recording.

    Attributes:
        config: Experiment configuration dict.
        results: ExperimentResults instance.
    """

    def __init__(self, config: dict[str, Any] | str | Path) -> None:
        """Initialize from a config dict or path to a YAML file.

        Args:
            config: Dict or path to YAML config file.
        """
        if isinstance(config, str | Path):
            with Path(config).open(encoding="utf-8") as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = dict(config)
        if not isinstance(self.config, dict):
            raise ValueError(
                f"Config must be a dict, got {type(self.config).__name__}. "
                "Check that the YAML file is not empty and contains a valid mapping."
            )
        self.results = ExperimentResults(config=self.config)
        experiment_cfg = self.config.get("experiment") or {}
        self.random_seed = experiment_cfg.get("random_seed", 42)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentRunner:
        """Create a runner from a YAML config file."""
        return cls(path)

    def run(
        self,
        X: np.ndarray,  # noqa: N803
        y: np.ndarray,
        bearing_ids: np.ndarray | None = None,
        load_ids: np.ndarray | None = None,
        X_target: np.ndarray | None = None,  # noqa: N803
        y_target: np.ndarray | None = None,
    ) -> ExperimentResults:
        """Run the experiment on the given data.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Labels of shape (n_samples,).
            bearing_ids: Optional bearing IDs per sample (for bearing_split).
            load_ids: Optional load IDs per sample (for cross_load_split).
            X_target: Optional target dataset features (for cross_dataset_split).
            y_target: Optional target dataset labels.

        Returns:
            The populated ExperimentResults.
        """
        # Reset results to avoid accumulation on repeated runs.
        self.results = ExperimentResults(config=self.config)
        split_modes = self.config.get("experiment", {}).get("split_modes", ["segment"])
        cv_folds = self.config.get("experiment", {}).get("cv_folds", 1)
        models_cfg = self.config.get("models", [])

        for split_mode in split_modes:
            logger.info("Running split mode: %s", split_mode)
            splits = self._make_splits(
                X,
                y,
                bearing_ids,
                load_ids,
                X_target,
                y_target,
                split_mode,
                cv_folds,
            )
            for fold_idx, split in enumerate(splits):
                effective_mode = split.metadata.get("mode", split_mode)
                for model_cfg in models_cfg:
                    name = model_cfg["name"]
                    params = model_cfg.get("params", {})
                    try:
                        result = self._run_single(name, params, split, effective_mode, fold_idx)
                        self.results.results.append(result)
                        logger.info(
                            "  %s | %s | fold %d | acc=%.4f | time=%.2fs",
                            name,
                            split_mode,
                            fold_idx,
                            result.metrics.get("accuracy", 0.0),
                            result.train_time,
                        )
                    except Exception as e:  # noqa: BLE001
                        logger.error("  %s failed: %s", name, e)
        return self.results

    def _make_splits(
        self,
        X: np.ndarray,  # noqa: N803
        y: np.ndarray,
        bearing_ids: np.ndarray | None,
        load_ids: np.ndarray | None,
        X_target: np.ndarray | None,  # noqa: N803
        y_target: np.ndarray | None,
        split_mode: str,
        cv_folds: int,
    ) -> list[SplitResult]:
        """Create a list of splits according to the split mode and CV folds."""
        splits: list[SplitResult] = []
        if split_mode == "segment":
            if cv_folds <= 1:
                splits.append(segment_split(X, y, test_size=0.3, random_state=self.random_seed))
            else:
                kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_seed)
                for fold, (tr, te) in enumerate(kf.split(X, y)):
                    splits.append(
                        SplitResult(
                            X_train=X[tr],
                            X_test=X[te],
                            y_train=y[tr],
                            y_test=y[te],
                            metadata={
                                "mode": "segment_cv",
                                "fold": fold,
                                "n_train": len(tr),
                                "n_test": len(te),
                            },
                        )
                    )
        elif split_mode == "bearing":
            if bearing_ids is None:
                logger.warning("bearing_split requires bearing_ids; falling back to segment.")
                splits.append(segment_split(X, y, random_state=self.random_seed))
            else:
                splits.append(bearing_split(X, y, bearing_ids, random_state=self.random_seed))
        elif split_mode == "cross_load":
            if load_ids is None:
                logger.warning("cross_load requires load_ids; skipping.")
            else:
                unique_loads = np.unique(load_ids).tolist()
                # Use last load as test, others as train.
                train_loads = unique_loads[:-1]
                test_loads = [unique_loads[-1]]
                try:
                    splits.append(cross_load_split(X, y, load_ids, train_loads, test_loads))
                except ValueError as e:
                    logger.warning("cross_load split failed: %s", e)
        elif split_mode == "cross_dataset":
            if X_target is None or y_target is None:
                logger.warning("cross_dataset requires X_target/y_target; skipping.")
            else:
                splits.append(cross_dataset_split(X, y, X_target, y_target))
        else:
            logger.warning("Unknown split mode: %s", split_mode)
        return splits

    def _run_single(
        self,
        model_name: str,
        params: dict[str, Any],
        split: SplitResult,
        split_mode: str,
        fold: int,
    ) -> ModelResult:
        """Run a single model on a single split and record metrics."""
        model = get_model(model_name, **params)
        start = time.time()
        model.train(split.X_train, split.y_train)
        train_time = time.time() - start
        metrics = model.evaluate(split.X_test, split.y_test)
        # Flatten confusion_matrix for serialization (already list from evaluate).
        return ModelResult(
            model_name=model_name,
            split_mode=split_mode,
            fold=fold,
            metrics=metrics,
            train_time=train_time,
        )

    def save_results(self, path: str | Path) -> None:
        """Save results to a JSON file."""
        self.results.save(path)

    def generate_report(self, output_path: str | Path) -> str:
        """Generate a Markdown report.

        Args:
            output_path: Path to write the Markdown report.

        Returns:
            The Markdown report content.
        """
        from vibkit.experiments.report import generate_report

        return generate_report(self.results, output_path)
