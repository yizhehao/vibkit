"""IMS bearing run-to-failure dataset loader.

This module provides :class:`IMSLoader` for loading the bearing run-to-failure
data published by the University of Cincinnati Intelligent Maintenance Systems
(IMS) Center. The dataset is sampled at 20 kHz with one 20480-point snapshot
captured every 10 minutes, across three separate run-to-failure experiments.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np

from vibkit.data.base import BaseDataset

# Module-level logger for load-time warnings.
_logger = logging.getLogger(__name__)

# Number of samples per IMS snapshot (1 second at 20 kHz).
IMS_SNAPSHOT_LENGTH = 20480

# Fault characteristic frequencies (Hz) used for each IMS experiment run.
# Run 1: outer-race fault, Run 2: outer-race fault, Run 3: inner-race fault.
_RUN_FAULT_FREQ: dict[int, float] = {1: 230.0, 2: 236.0, 3: 148.0}


class IMSLoader(BaseDataset):
    """IMS 轴承全寿命周期退化数据集加载器。

    数据来源于 University of Cincinnati Intelligent Maintenance Systems
    (IMS) Center，是经典的轴承运行至失效数据集。其主要特点包括：

    - 每组实验包含 4 个轴承并联运行
    - 每隔 10 分钟采集一次，每次 20480 个采样点
    - 共 3 组运行至失效实验（Run 1、Run 2、Run 3）
    - 采样频率 20 kHz

    Attributes:
        root: 数据集根目录路径。
        run_id: 实验编号，取值 1、2 或 3。
        sample_rate: 采样频率（Hz），默认 20000。
    """

    def __init__(
        self,
        root: str,
        run_id: int = 1,
        sample_rate: int = 20000,
    ) -> None:
        # Initialize loader with IMS-specific acquisition parameters.
        super().__init__(root, name="IMS")
        self.run_id: int = run_id
        self.sample_rate: int = sample_rate

    def _load_single_file(self, path: Path) -> np.ndarray:
        # Load a single IMS .txt snapshot into a 1-D float array of length 20480.
        arr = np.loadtxt(str(path), ndmin=2)
        # IMS files have one row per sample with 4 tab-separated bearing channels.
        # Take the first channel and pad/truncate to the standard snapshot length.
        signal = np.asarray(arr[:, 0], dtype=np.float64).ravel()
        if signal.shape[0] < IMS_SNAPSHOT_LENGTH:
            signal = np.pad(
                signal,
                (0, IMS_SNAPSHOT_LENGTH - signal.shape[0]),
                mode="constant",
            )
        else:
            signal = signal[:IMS_SNAPSHOT_LENGTH]
        return signal

    def load_data(self) -> dict[str, Any]:
        """扫描 root 下所有 .txt 文件并解析为 (n_samples, 20480) 数组。

        Returns:
            包含 ``signals``、``labels``、``metadata`` 三个键的字典。

        Raises:
            FileNotFoundError: 当 root 不存在或未包含任何 .txt 文件时抛出。
        """
        root_path = Path(self.root)
        if not root_path.exists():
            raise FileNotFoundError(
                f"IMS root directory '{self.root}' does not exist. "
                "Call generate_synthetic() to create simulated signals."
            )

        txt_files = sorted(root_path.glob("*.txt"))
        if not txt_files:
            raise FileNotFoundError(
                f"No .txt files found in '{self.root}'. "
                "Call generate_synthetic() to create simulated signals."
            )

        signals_list: list[np.ndarray] = []
        for txt_file in txt_files:
            try:
                signal = self._load_single_file(txt_file)
            except Exception as exc:
                # Skip unreadable files but keep loading the rest.
                _logger.warning("Failed to load %s: %s", txt_file.name, exc)
                continue
            signals_list.append(signal)

        if not signals_list:
            raise FileNotFoundError(
                f"No valid IMS .txt files found in '{self.root}'. "
                "Call generate_synthetic() to create simulated signals."
            )

        signals = np.stack(signals_list, axis=0)
        # IMS is run-to-failure: assign a monotonically increasing degradation
        # label equal to the snapshot index (0, 1, 2, ...).
        labels = np.arange(signals.shape[0], dtype=np.int64)

        metadata = self.get_metadata()
        metadata["n_samples"] = signals.shape[0]
        metadata["signal_length"] = int(signals.shape[1])
        return {"signals": signals, "labels": labels, "metadata": metadata}

    def get_signals(self) -> np.ndarray:
        """返回振动信号数组，形状为 (n_samples, 20480)。"""
        return self.load_data()["signals"]

    def get_labels(self) -> np.ndarray:
        """返回每个样本的退化索引标签，形状为 (n_samples,)。"""
        return self.load_data()["labels"]

    def get_metadata(self) -> dict[str, Any]:
        """返回数据集元信息（采样率、实验编号等）。"""
        return {
            "name": self.name,
            "root": self.root,
            "sample_rate": self.sample_rate,
            "run_id": self.run_id,
            "snapshot_length": IMS_SNAPSHOT_LENGTH,
        }

    def train_test_split(
        self, test_size: float = 0.2, random_state: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """将数据划分为训练集与测试集。

        Args:
            test_size: 测试集占比。
            random_state: 随机种子。

        Returns:
            (X_train, X_test, y_train, y_test) 四元组。
        """
        from sklearn.model_selection import train_test_split as _split

        data = self.load_data()
        x_train, x_test, y_train, y_test = _split(
            data["signals"],
            data["labels"],
            test_size=test_size,
            random_state=random_state,
            shuffle=False,  # Chronological split for run-to-failure data.
        )
        return x_train, x_test, y_train, y_test

    def generate_synthetic(
        self, n_samples: int = 100, fs: int = 20000, run_id: int = 1
    ) -> dict[str, Any]:
        """生成模拟的轴承全寿命周期退化振动信号。

        信号模型：基线冲击响应（故障特征频率处）+ 随样本索引增长的
        冲击幅度（模拟退化趋势）+ 高斯噪声。

        Args:
            n_samples: 样本数量（沿寿命方向）。
            fs: 采样频率（Hz），信号长度等于 ``fs``（1 秒数据）。
            run_id: 实验编号，影响故障特征频率。

        Returns:
            包含 ``signals``、``labels``、``metadata`` 的字典。
        """
        # Reproducible random generator.
        rng = np.random.default_rng(42)

        # Fault characteristic frequency for the selected run.
        fault_freq = _RUN_FAULT_FREQ.get(run_id, 230.0)
        resonance_freq = 3500.0
        damping = 400.0

        t = np.arange(fs) / fs
        signals = np.zeros((n_samples, fs), dtype=np.float64)

        # Build a decaying-sinusoid impulse response at the resonance.
        response_len = int(fs * 0.04)  # 40 ms response window
        t_resp = np.arange(response_len) / fs
        impulse_response = np.exp(-damping * t_resp) * np.sin(2 * np.pi * resonance_freq * t_resp)

        # Impulse train at the fault characteristic frequency.
        impulse_train = np.zeros(fs)
        period = max(int(fs / fault_freq), 1)
        impulse_train[::period] = 1.0
        # Baseline fault response (without degradation scaling).
        base_response = np.convolve(impulse_train, impulse_response, mode="same")

        # Normalize the baseline response to unit peak for scaling clarity.
        base_max = np.max(np.abs(base_response))
        if base_max > 1e-9:
            base_response = base_response / base_max

        for i in range(n_samples):
            # Degradation factor grows with sample index (early stage slow,
            # later stage accelerated), mimicking bearing run-to-failure.
            progress = i / max(n_samples - 1, 1)
            degradation = 0.1 + 1.5 * (progress**2)
            sig = degradation * base_response
            # Add a small steady-state background component.
            sig = sig + 0.2 * np.sin(2 * np.pi * 30.0 * t)
            # Add Gaussian measurement noise whose variance also grows slightly.
            noise_scale = 0.1 + 0.2 * progress
            sig = sig + noise_scale * rng.standard_normal(fs)
            # Normalize to unit peak amplitude.
            max_abs = np.max(np.abs(sig))
            if max_abs > 1e-9:
                sig = sig / max_abs
            signals[i] = sig

        # Labels: degradation index along the bearing lifetime.
        labels = np.arange(n_samples, dtype=np.int64)

        metadata = {
            "name": self.name,
            "sample_rate": fs,
            "run_id": run_id,
            "fault_frequency": fault_freq,
            "resonance_frequency": resonance_freq,
            "n_samples": n_samples,
            "duration_seconds": 1.0,
            "source": "synthetic",
        }
        return {"signals": signals, "labels": labels, "metadata": metadata}
