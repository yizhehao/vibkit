"""VibKit 故障诊断完整演示。

本脚本演示端到端的轴承故障诊断流程：合成 CWRU 风格振动数据 → 分段
预处理 (z-score 归一化) → 提取 20 维时频域特征 → segment_split 划分
训练/测试集 → 训练 SVM、随机森林与 (可选) 1D-CNN → 评估并对比各模型
准确率 / 宏 F1 / 混淆矩阵，最后输出对比柱状图到 ``docs/images/``。

CNN 模型依赖 PyTorch；若环境未安装 PyTorch，脚本会优雅跳过 CNN 并仍以
退出码 0 完成 (仅保留 SVM/RF 对比)。
"""

# Feature matrices follow the scikit-learn convention of uppercase ``X``
# (e.g., ``X_train``). Suppress pep8-naming N803/N806 so the standard ML
# API is not forced into lowercase.
# ruff: noqa: N803, N806

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Ensure the vibkit package is importable when running directly from examples/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vibkit.data.splitter import SplitResult, segment_split  # noqa: E402
from vibkit.features import extract_all_features  # noqa: E402
from vibkit.models.traditional import RFClassifier, SVMClassifier  # noqa: E402
from vibkit.signal.preprocess import normalize  # noqa: E402
from vibkit.utils.logger import get_logger  # noqa: E402

# Fixed feature key ordering (12 time-domain + 8 frequency-domain = 20).
_FEATURE_KEYS: tuple[str, ...] = (
    "mean",
    "variance",
    "rms",
    "peak",
    "peak_to_peak",
    "kurtosis",
    "skewness",
    "crest_factor",
    "impulse_factor",
    "margin_factor",
    "shape_factor",
    "clearance_factor",
    "frequency_center",
    "frequency_variance",
    "rms_frequency",
    "rvf",
    "fc",
    "msf",
    "vf",
    "rmsf",
)

# Demo constants: sampling rate, shaft speed, segment length and seed.
_FS = 12000.0
_RPM = 1797.0
_SIGNAL_LENGTH = 2048
_SEGMENTS_PER_CLASS = 50
_RANDOM_SEED = 42


def generate_synthetic_data(
    fs: float,
    rpm: float,
    signal_length: int,
    n_segments_per_class: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Generate synthetic CWRU-like bearing vibration signals.

    Four classes are synthesised: Normal, Inner Race, Outer Race and Ball
    fault. Each segment is a shaft-frequency sinusoid plus a class-specific
    impulse train (modelling the bearing characteristic defect frequency)
    riding on a structural resonance, plus Gaussian noise.

    Args:
        fs: Sampling frequency in Hz.
        rpm: Shaft speed in RPM (shaft frequency = rpm / 60).
        signal_length: Number of samples per segment.
        n_segments_per_class: Number of segments to generate per class.
        random_seed: Seed for the local random generator.

    Returns:
        A tuple ``(signals, labels, class_names)`` where ``signals`` has
        shape ``(4 * n_segments_per_class, signal_length)`` and ``labels``
        has shape ``(4 * n_segments_per_class,)``.
    """
    rng = np.random.default_rng(random_seed)
    shaft_freq = rpm / 60.0  # ~29.95 Hz
    # Characteristic defect frequencies (Hz) per class (SKF 6205-2RS @ 1797 RPM).
    fault_freqs: dict[int, float | None] = {
        0: None,  # Normal: no impulses.
        1: 162.2,  # Inner race (BPFI).
        2: 107.4,  # Outer race (BPFO).
        3: 76.6,  # Ball (BSF).
    }
    class_names = ["Normal", "Inner Race", "Outer Race", "Ball"]
    t = np.arange(signal_length) / fs
    resonance = 2000.0  # structural resonance carrier.
    decay = 800.0  # exponential decay of each impulse.

    signals_list: list[np.ndarray] = []
    labels_list: list[int] = []
    for cls, fault_freq in fault_freqs.items():
        for _ in range(n_segments_per_class):
            phase = float(rng.uniform(0, 2 * np.pi))
            amp = float(rng.uniform(0.8, 1.2))
            sig = amp * np.sin(2 * np.pi * shaft_freq * t + phase)
            if fault_freq is not None:
                period = max(1, int(round(fs / fault_freq)))
                strength = float(rng.uniform(2.5, 3.5))
                window = max(1, int(fs / 200))  # ~5 ms decay window.
                for start in range(0, signal_length, period):
                    if start >= signal_length:
                        break
                    w = min(window, signal_length - start)
                    tt = np.arange(w) / fs
                    envelope = strength * np.exp(-decay * tt)
                    carrier = np.sin(2 * np.pi * resonance * tt + float(rng.uniform(0, 2 * np.pi)))
                    sig[start : start + w] += envelope * carrier
            sig = sig + rng.normal(0.0, 0.3, signal_length)
            signals_list.append(sig)
            labels_list.append(cls)

    signals = np.asarray(signals_list, dtype=float)
    labels = np.asarray(labels_list, dtype=int)
    return signals, labels, class_names


def build_feature_matrix(
    signals: np.ndarray,
    fs: float,
) -> np.ndarray:
    """Normalise each segment (z-score) and extract the 20-dim feature vector.

    Args:
        signals: Raw signal array of shape ``(n_samples, signal_length)``.
        fs: Sampling frequency in Hz.

    Returns:
        Feature matrix of shape ``(n_samples, 20)`` with NaN/Inf replaced by 0.
    """
    n = signals.shape[0]
    feats = np.empty((n, len(_FEATURE_KEYS)), dtype=float)
    for i in range(n):
        seg = normalize(signals[i], "zscore")
        fdict = extract_all_features(seg, fs)
        feats[i] = [float(fdict[k]) for k in _FEATURE_KEYS]
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _run_traditional(
    name: str,
    model: Any,
    split: SplitResult,
    logger: Any,
) -> dict[str, Any]:
    """Train/evaluate a traditional model on features; return a result dict.

    Args:
        name: Display name of the model.
        model: A model exposing ``train`` / ``evaluate``.
        split: SplitResult with feature train/test arrays.
        logger: Logger for progress messages.

    Returns:
        Dict with name, accuracy, f1, confusion_matrix and train_time.
    """
    logger.info("训练 %s ...", name)
    start = time.time()
    model.train(split.X_train, split.y_train)
    train_time = time.time() - start
    metrics = model.evaluate(split.X_test, split.y_test)
    logger.info(
        "  %s | accuracy=%.4f | macro-F1=%.4f | time=%.3fs",
        name,
        metrics["accuracy"],
        metrics["f1"],
        train_time,
    )
    return {
        "name": name,
        "accuracy": float(metrics["accuracy"]),
        "f1": float(metrics["f1"]),
        "confusion_matrix": metrics["confusion_matrix"],
        "train_time": float(train_time),
    }


def _run_cnn(
    sig_split: SplitResult,
    logger: Any,
) -> dict[str, Any] | None:
    """Train/evaluate the 1D-CNN on raw signals if PyTorch is available.

    Args:
        sig_split: SplitResult with raw-signal train/test arrays.
        logger: Logger for progress messages.

    Returns:
        Result dict (same shape as ``_run_traditional``) or ``None`` if
        PyTorch is unavailable.
    """
    try:
        from vibkit.models.cnn import CNNClassifier

        cnn = CNNClassifier(
            epochs=15,
            batch_size=32,
            learning_rate=1e-3,
            random_state=_RANDOM_SEED,
        )
    except ImportError as exc:
        logger.info("跳过 CNN 模型: %s", exc)
        print(f"[skip] CNN model skipped (no PyTorch): {exc}")
        return None
    logger.info("训练 CNN (raw signals) ...")
    start = time.time()
    cnn.train(sig_split.X_train, sig_split.y_train)
    train_time = time.time() - start
    metrics = cnn.evaluate(sig_split.X_test, sig_split.y_test)
    logger.info(
        "  CNN | accuracy=%.4f | macro-F1=%.4f | time=%.3fs",
        metrics["accuracy"],
        metrics["f1"],
        train_time,
    )
    return {
        "name": "CNN",
        "accuracy": float(metrics["accuracy"]),
        "f1": float(metrics["f1"]),
        "confusion_matrix": metrics["confusion_matrix"],
        "train_time": float(train_time),
    }


def _print_confusion(
    name: str,
    cm: Any,
    class_names: list[str],
) -> None:
    """Pretty-print a confusion matrix to stdout.

    Args:
        name: Display name of the model.
        cm: Confusion matrix as a list of lists (rows = true labels).
        class_names: Ordered class names labelling the rows/columns.
    """
    print(f"\n--- Confusion matrix: {name} ---")
    header = "true\\pred".ljust(14) + "".join(c.rjust(12) for c in class_names)
    print(header)
    for i, row in enumerate(cm):
        row_str = "".join(str(int(v)).rjust(12) for v in row)
        print(class_names[i].ljust(14) + row_str)


def main() -> int:
    """运行故障诊断演示。

    Returns:
        0 表示演示正常完成。
    """
    np.random.seed(_RANDOM_SEED)
    logger = get_logger("vibkit_demo_fault")

    # 1. Generate synthetic CWRU-like data (4 classes x 50 segments = 200).
    signals, labels, class_names = generate_synthetic_data(
        fs=_FS,
        rpm=_RPM,
        signal_length=_SIGNAL_LENGTH,
        n_segments_per_class=_SEGMENTS_PER_CLASS,
        random_seed=_RANDOM_SEED,
    )
    logger.info(
        "合成数据: signals=%s, labels=%s, classes=%s",
        signals.shape,
        labels.shape,
        class_names,
    )

    # 2. Build feature matrix (z-score normalise per segment, 20 features each).
    X = build_feature_matrix(signals, _FS)
    logger.info("特征矩阵: %s", X.shape)

    # 3. Split. Two consistent splits with the same random_state yield the
    #    identical sample partition: feature split for SVM/RF, raw-signal
    #    split for the CNN (which takes unsegmented waveforms as input).
    feat_split = segment_split(X, labels, test_size=0.3, random_state=_RANDOM_SEED)
    sig_split = segment_split(
        signals,
        labels,
        test_size=0.3,
        random_state=_RANDOM_SEED,
    )
    logger.info(
        "划分: train=%d, test=%d (segment mode)",
        feat_split.metadata["n_train"],
        feat_split.metadata["n_test"],
    )

    # 4. Train and evaluate traditional models on the feature matrix.
    results: list[dict[str, Any]] = []
    results.append(
        _run_traditional(
            "SVM",
            SVMClassifier(kernel="rbf", C=1.0),
            feat_split,
            logger,
        )
    )
    results.append(
        _run_traditional(
            "RF",
            RFClassifier(n_estimators=100, random_state=_RANDOM_SEED),
            feat_split,
            logger,
        )
    )

    # 5. Optionally train the 1D-CNN on raw signals (skipped without PyTorch).
    cnn_res = _run_cnn(sig_split, logger)
    if cnn_res is not None:
        results.append(cnn_res)

    # 6. Print confusion matrices for every evaluated model.
    for r in results:
        _print_confusion(r["name"], r["confusion_matrix"], class_names)

    # 7. Final summary table.
    print("\n==================== Fault Diagnosis Summary ====================")
    print(f"{'Model':<10}{'Accuracy':>12}{'Macro-F1':>12}{'Time(s)':>12}")
    print("-" * 46)
    for r in results:
        print(f"{r['name']:<10}{r['accuracy']:>12.4f}{r['f1']:>12.4f}{r['train_time']:>12.3f}")
    print("=" * 46)

    # 8. Comparison bar chart (accuracy vs model) -> docs/images/.
    images_dir = Path(__file__).resolve().parent.parent / "docs" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
    names = [r["name"] for r in results]
    accs = [r["accuracy"] for r in results]
    colors = ["steelblue", "seagreen", "coral"][: len(names)]
    bars = ax.bar(names, accs, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("VibKit Fault Diagnosis: Model Comparison")
    ax.grid(axis="y", alpha=0.3)
    for bar, acc in zip(bars, accs, strict=True):
        ax.annotate(
            f"{acc:.3f}",
            (bar.get_x() + bar.get_width() / 2, acc),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    png_path = images_dir / "fault_diagnosis_comparison.png"
    fig.savefig(png_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    logger.info("对比图已保存: %s", png_path)
    logger.info("演示结束")
    return 0


if __name__ == "__main__":
    sys.exit(main())
