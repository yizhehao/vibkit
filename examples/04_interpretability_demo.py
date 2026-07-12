"""VibKit v0.4 可解释性演示。

本脚本演示 VibKit 的可解释性子包 ``vibkit.interpret``：合成 CWRU 风格的
轴承外圈故障振动信号 → 时域/频域/包络谱可视化 → 故障特征频率标注诊断图 →
多种故障模式频谱对比 → (可选) SHAP 模型归因解释。所有图均保存为 PNG
输出到 ``docs/images/`` 目录。

SHAP 归因依赖 ``shap`` 库；若环境未安装 shap，脚本会优雅跳过该部分并仍以
退出码 0 完成。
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

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Ensure the vibkit package is importable when running directly from examples/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vibkit.interpret.fault_map import (  # noqa: E402
    compare_fault_modes,
    compute_fault_frequency,
    plot_fault_diagnosis,
)
from vibkit.interpret.spectrum import (  # noqa: E402
    plot_envelope_spectrum,
    plot_fft_spectrum,
    plot_time_waveform,
)
from vibkit.models import get_model  # noqa: E402
from vibkit.utils.logger import get_logger  # noqa: E402

# Demo constants: sampling rate, shaft frequency, signal duration, seed.
_FS = 12000.0
_SHAFT_FREQ = 29.95  # 1797 RPM / 60
_DURATION = 1.0  # seconds
_RANDOM_SEED = 42

# SKF 6205-2RS bearing geometry (CWRU test rig).
_BEARING_PARAMS: dict[str, float] = {
    "N": 8,
    "Bd": 0.3126,
    "Pd": 2.815,
    "alpha": 0,
    "shaft_freq": _SHAFT_FREQ,
}

# Resonance carrier and decay for impulse synthesis.
_RESONANCE_FREQ = 2000.0
_DECAY = 800.0


def _synthesize_fault_signal(
    fault_type: str,
    fs: float,
    duration: float,
    bearing_params: dict[str, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a CWRU-like bearing fault vibration signal.

    Builds a shaft-frequency sinusoid plus a class-specific impulse train
    (modeling the bearing characteristic defect frequency) riding on a
    structural resonance, plus Gaussian noise.

    Args:
        fault_type: One of ``'normal'``, ``'inner'``, ``'outer'``, ``'ball'``.
        fs: Sampling frequency in Hz.
        duration: Signal duration in seconds.
        bearing_params: Bearing geometry dict for fault frequency computation.
        rng: NumPy random generator for reproducibility.

    Returns:
        1D float array of the synthesized signal.
    """
    n_samples = int(round(fs * duration))
    t = np.arange(n_samples) / fs
    phase = float(rng.uniform(0, 2 * np.pi))
    amp = float(rng.uniform(0.8, 1.2))
    sig = amp * np.sin(2 * np.pi * _SHAFT_FREQ * t + phase)

    if fault_type != "normal":
        fault = compute_fault_frequency(fault_type, bearing_params)
        freq_name = next(k for k in fault if k != "formula")
        fault_freq = float(fault[freq_name])
        period = max(1, int(round(fs / fault_freq)))
        strength = float(rng.uniform(2.5, 3.5))
        window = max(1, int(fs / 200))  # ~5 ms decay window.
        for start in range(0, n_samples, period):
            if start >= n_samples:
                break
            w = min(window, n_samples - start)
            tt = np.arange(w) / fs
            envelope = strength * np.exp(-_DECAY * tt)
            carrier = np.sin(2 * np.pi * _RESONANCE_FREQ * tt + float(rng.uniform(0, 2 * np.pi)))
            sig[start : start + w] += envelope * carrier

    sig = sig + rng.normal(0.0, 0.3, n_samples)
    return sig


def _save_fig(fig: Any, images_dir: Path, filename: str, logger: Any) -> Path:
    """Save a matplotlib figure to the images directory and close it.

    Args:
        fig: matplotlib Figure object.
        images_dir: Target directory for PNG output.
        filename: Target filename (e.g. ``'interp_01_time_waveform.png'``).
        logger: Logger for the save message.

    Returns:
        Path to the saved PNG file.
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    png_path = images_dir / filename
    fig.savefig(png_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    logger.info("图片已保存: %s", png_path)
    return png_path


def _run_shap_section(images_dir: Path, logger: Any) -> Path | None:
    """Train a tiny RF on synthetic features and produce a SHAP summary plot.

    Args:
        images_dir: Target directory for PNG output.
        logger: Logger for progress messages.

    Returns:
        Path to the saved SHAP summary PNG, or ``None`` if shap is unavailable.
    """
    try:
        import shap  # noqa: F401

        from vibkit.interpret.shap_explainer import explain_model, plot_summary
    except ImportError:
        logger.info("跳过 SHAP 归因: shap 未安装，请运行 pip install 'vibkit[interpret]'")
        return None

    logger.info("SHAP 已安装，开始模型归因 ...")
    rng = np.random.default_rng(_RANDOM_SEED)
    n_per_class = 50
    n_features = 8
    n_classes = 3
    # Place class centres far apart along the all-ones direction for separability.
    centers = np.array([np.ones(n_features) * 5.0 * c for c in range(n_classes)])
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    for cls in range(n_classes):
        x_list.append(rng.normal(loc=centers[cls], scale=1.0, size=(n_per_class, n_features)))
        y_list.append(np.full(n_per_class, cls, dtype=int))
    X = np.vstack(x_list)
    y = np.concatenate(y_list)
    feature_names = [f"feat_{i}" for i in range(n_features)]
    logger.info("合成特征数据: X=%s, y=%s, classes=%d", X.shape, y.shape, n_classes)

    # Train a tiny Random Forest on the synthetic features.
    rf = get_model("rf", n_estimators=50, random_state=_RANDOM_SEED)
    rf.train(X, y)
    logger.info("RF 训练完成 (n_estimators=50)")

    # Explain the model with SHAP (TreeExplainer auto-selected).
    shap_values, _ = explain_model(rf, X, X)
    logger.info("SHAP 值形状: %s", np.asarray(shap_values).shape)

    fig = plot_summary(shap_values, X, feature_names=feature_names)
    png_path = _save_fig(fig, images_dir, "interp_06_shap_summary.png", logger)
    return png_path


def main() -> int:
    """运行 VibKit 可解释性演示。

    Returns:
        0 表示演示正常完成。
    """
    np.random.seed(_RANDOM_SEED)
    logger = get_logger("vibkit_demo_interp")

    images_dir = Path(__file__).resolve().parent.parent / "docs" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(_RANDOM_SEED)

    # 1. Synthesize a CWRU-like outer race fault signal.
    logger.info("合成外圈故障信号: fs=%.1f Hz, duration=%.1f s", _FS, _DURATION)
    outer_sig = _synthesize_fault_signal("outer", _FS, _DURATION, _BEARING_PARAMS, rng)
    logger.info("信号长度: %d", outer_sig.shape[0])

    # 2. Time / FFT / envelope spectrum visualizations.
    fig, _ = plot_time_waveform(outer_sig, _FS)
    _save_fig(fig, images_dir, "interp_01_time_waveform.png", logger)

    fig, _ = plot_fft_spectrum(outer_sig, _FS)
    _save_fig(fig, images_dir, "interp_02_fft_spectrum.png", logger)

    fig, _ = plot_envelope_spectrum(outer_sig, _FS)
    _save_fig(fig, images_dir, "interp_03_envelope_spectrum.png", logger)

    # 3. Fault diagnosis plot with BPFO annotation.
    fig, _ = plot_fault_diagnosis(outer_sig, _FS, "outer", _BEARING_PARAMS)
    _save_fig(fig, images_dir, "interp_04_fault_diagnosis.png", logger)

    # 4. Compare 4 fault modes (Normal / Inner / Outer / Ball).
    fault_types = ["normal", "inner", "outer", "ball"]
    display_names = ["Normal", "Inner Race", "Outer Race", "Ball"]
    signals_dict: dict[str, np.ndarray] = {}
    for ftype, dname in zip(fault_types, display_names, strict=True):
        signals_dict[dname] = _synthesize_fault_signal(ftype, _FS, _DURATION, _BEARING_PARAMS, rng)
    fig, _ = compare_fault_modes(signals_dict, _FS)
    _save_fig(fig, images_dir, "interp_05_fault_comparison.png", logger)

    # 5. (Optional) SHAP model attribution.
    _run_shap_section(images_dir, logger)

    # 6. Summary of all generated figures.
    print("\n==================== Interpretability Demo Summary ====================")
    expected = [
        "interp_01_time_waveform.png",
        "interp_02_fft_spectrum.png",
        "interp_03_envelope_spectrum.png",
        "interp_04_fault_diagnosis.png",
        "interp_05_fault_comparison.png",
        "interp_06_shap_summary.png",
    ]
    for name in expected:
        path = images_dir / name
        status = "OK" if path.exists() else "skipped"
        print(f"  [{status}] {path}")
    print("=" * 70)

    logger.info("演示结束")
    return 0


if __name__ == "__main__":
    sys.exit(main())
