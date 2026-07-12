"""VibKit 批量实验运行器演示。

本脚本演示使用 ``ExperimentRunner`` 进行批量模型对比实验：合成 3 类 10 维
特征数据 → 构建最小配置 (svm/rf/knn, cv_folds=3, segment + bearing +
cross_load 三种评估协议) → 运行实验 → 生成 Markdown 报告与泛化性差距图 →
打印结果汇总表。

脚本仅依赖 SVM/RF/KNN (无需 torch/xgboost)，退出码为 0。bearing_ids 与
load_ids 由脚本合成，分别驱动 bearing_split 与 cross_load_split 协议。
"""

# Feature matrices follow the scikit-learn convention of uppercase ``X``
# (e.g., ``X_train``). Suppress pep8-naming N803/N806 so the standard ML
# API is not forced into lowercase.
# ruff: noqa: N803, N806

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

# Ensure the vibkit package is importable when running directly from examples/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vibkit.experiments import (  # noqa: E402
    ExperimentRunner,
    generate_report,
    plot_generalization_gap,
)
from vibkit.utils.logger import get_logger  # noqa: E402

_RANDOM_SEED = 42
_N_PER_CLASS = 40
_N_FEATURES = 10
_N_CLASSES = 3
_N_BEARINGS = 5
_N_LOADS = 3


def generate_synthetic_features(
    n_per_class: int,
    n_features: int,
    n_classes: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate multi-class Gaussian-blob feature data for the experiment.

    Args:
        n_per_class: Number of samples per class.
        n_features: Number of features per sample.
        n_classes: Number of classes.
        random_seed: Seed for reproducibility.

    Returns:
        ``(X, y)`` where ``X`` has shape
        ``(n_classes * n_per_class, n_features)`` and ``y`` has shape
        ``(n_classes * n_per_class,)``.
    """
    rng = np.random.default_rng(random_seed)
    # Place class centres far apart along the all-ones direction for separability.
    centers = np.array([np.ones(n_features) * 5.0 * c for c in range(n_classes)])
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    for cls in range(n_classes):
        x_list.append(rng.normal(loc=centers[cls], scale=1.0, size=(n_per_class, n_features)))
        y_list.append(np.full(n_per_class, cls, dtype=int))
    return np.vstack(x_list), np.concatenate(y_list)


def _build_config() -> dict[str, Any]:
    """Build a minimal experiment config dict.

    Returns:
        A config dict with three models (svm/rf/knn) and three split modes
        (segment/bearing/cross_load) plus cv_folds=3.
    """
    return {
        "models": [
            {"name": "svm", "params": {"kernel": "rbf", "C": 1.0}},
            {
                "name": "rf",
                "params": {
                    "n_estimators": 50,
                    "random_state": _RANDOM_SEED,
                },
            },
            {"name": "knn", "params": {"n_neighbors": 3}},
        ],
        "experiment": {
            "cv_folds": 3,
            "random_seed": _RANDOM_SEED,
            "split_modes": ["segment", "bearing", "cross_load"],
        },
    }


def main() -> int:
    """运行批量实验运行器演示。

    Returns:
        0 表示演示正常完成。
    """
    np.random.seed(_RANDOM_SEED)
    logger = get_logger("vibkit_demo_runner")

    # 1. Generate synthetic 3-class feature data (40 per class => 120 samples).
    X, y = generate_synthetic_features(
        n_per_class=_N_PER_CLASS,
        n_features=_N_FEATURES,
        n_classes=_N_CLASSES,
        random_seed=_RANDOM_SEED,
    )
    n = len(y)
    # Synthesise per-sample metadata for bearing / cross_load splits. Both
    # id schemes are assigned cyclically so every group spans all classes.
    bearing_ids = np.arange(n) % _N_BEARINGS
    load_ids = np.arange(n) % _N_LOADS
    # Shuffle everything together to remove class-ordering bias.
    perm = np.random.default_rng(_RANDOM_SEED).permutation(n)
    X, y = X[perm], y[perm]
    bearing_ids, load_ids = bearing_ids[perm], load_ids[perm]
    logger.info(
        "合成数据: X=%s, y=%s, bearings=%d, loads=%d",
        X.shape,
        y.shape,
        len(np.unique(bearing_ids)),
        len(np.unique(load_ids)),
    )

    # 2. Build config and run the experiment over all split modes.
    config = _build_config()
    runner = ExperimentRunner(config=config)
    results = runner.run(X, y, bearing_ids=bearing_ids, load_ids=load_ids)
    logger.info("实验完成: 共 %d 条结果记录", len(results.results))

    # 3. Print a summary table of all result entries.
    print("\n==================== Experiment Results Summary ====================")
    print(f"{'Model':<10}{'Split Mode':<16}{'Accuracy':>12}{'F1':>10}{'Time(s)':>10}")
    print("-" * 58)
    for r in results.results:
        m = r.metrics
        print(
            f"{r.model_name:<10}{r.split_mode:<16}{m.get('accuracy', 0.0):>12.4f}"
            f"{m.get('f1', 0.0):>10.4f}{r.train_time:>10.3f}"
        )
    print("=" * 58)

    # 4. Generate a Markdown report -> docs/images/.
    images_dir = Path(__file__).resolve().parent.parent / "docs" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    report_path = images_dir / "experiment_report.md"
    generate_report(results, report_path)
    logger.info("实验报告已保存: %s", report_path)

    # 5. Generalization gap plot (segment vs cross_load) -> docs/images/.
    gap_path = images_dir / "experiment_generalization_gap.png"
    plot_generalization_gap(results, gap_path)
    logger.info("泛化性差距图已保存: %s", gap_path)
    logger.info("演示结束")
    return 0


if __name__ == "__main__":
    sys.exit(main())
