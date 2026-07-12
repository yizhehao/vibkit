"""PHM 2009 gearbox challenge dataset loader.

This module provides :class:`PHMLoader` for loading the gearbox fault data
from the PHM Society 2009 Data Challenge, sampled at 6.4 kHz. The dataset
covers several gear health conditions including normal, tooth wear, root
crack, and missing tooth.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np

from vibkit.data.base import BaseDataset

# Module-level logger for load-time warnings.
_logger = logging.getLogger(__name__)

# Mapping from gear fault-mode name to integer label.
GEAR_FAULTS: dict[str, int] = {
    "normal": 0,
    "tooth_wear": 1,
    "root_crack": 2,
    "missing_tooth": 3,
}


class PHMLoader(BaseDataset):
    """PHM 2009 齿轮箱故障数据集加载器。

    数据来源于 PHM Society 2009 数据挑战赛，采样率为 6.4 kHz，覆盖
    齿轮正常、齿面磨损、齿根裂纹、断齿等健康状态。

    Attributes:
        root: 数据集根目录路径。
        sample_rate: 采样频率（Hz），默认 6400。
        fault_mode: 故障模式，取值为 ``normal``/``tooth_wear``/``root_crack``/
            ``missing_tooth``。
    """

    def __init__(
        self,
        root: str,
        sample_rate: int = 6400,
        fault_mode: str = "tooth_wear",
    ) -> None:
        # Initialize loader with PHM-specific acquisition parameters.
        super().__init__(root, name="PHM")
        self.sample_rate: int = sample_rate
        self.fault_mode: str = fault_mode

    def _parse_label_from_filename(self, filename: str) -> int:
        # Heuristically infer gear fault-mode label from a PHM file name.
        name = filename.lower()
        if "normal" in name or "healthy" in name:
            return GEAR_FAULTS["normal"]
        if "wear" in name:
            return GEAR_FAULTS["tooth_wear"]
        if "crack" in name:
            return GEAR_FAULTS["root_crack"]
        if "missing" in name or "loss" in name:
            return GEAR_FAULTS["missing_tooth"]
        # Fall back to the instance-configured fault mode.
        return GEAR_FAULTS.get(self.fault_mode, 0)

    def _load_single_file(self, path: Path) -> np.ndarray:
        # Load a single PHM .txt/.csv sample as a 1-D float array.
        suffix = path.suffix.lower()
        if suffix == ".csv":
            arr = np.loadtxt(str(path), delimiter=",", ndmin=2)
        else:
            arr = np.loadtxt(str(path), ndmin=2)
        # Flatten to a 1-D signal (single-channel assumption).
        return np.asarray(arr, dtype=np.float64).ravel()

    def load_data(self) -> dict[str, Any]:
        """扫描 root 下所有 .txt/.csv 文件并解析振动信号。

        Returns:
            包含 ``signals``、``labels``、``metadata`` 三个键的字典。

        Raises:
            FileNotFoundError: 当 root 不存在或未包含任何 .txt/.csv 文件时抛出。
        """
        root_path = Path(self.root)
        if not root_path.exists():
            raise FileNotFoundError(
                f"PHM root directory '{self.root}' does not exist. "
                "Call generate_synthetic() to create simulated signals."
            )

        data_files = sorted([*root_path.glob("*.txt"), *root_path.glob("*.csv")])
        if not data_files:
            raise FileNotFoundError(
                f"No .txt/.csv files found in '{self.root}'. "
                "Call generate_synthetic() to create simulated signals."
            )

        signals_list: list[np.ndarray] = []
        labels_list: list[int] = []
        for data_file in data_files:
            try:
                signal = self._load_single_file(data_file)
            except Exception as exc:
                # Skip unreadable files but keep loading the rest.
                _logger.warning("Failed to load %s: %s", data_file.name, exc)
                continue
            if signal.size == 0:
                continue
            signals_list.append(signal)
            labels_list.append(self._parse_label_from_filename(data_file.name))

        if not signals_list:
            raise FileNotFoundError(
                f"No valid PHM data files found in '{self.root}'. "
                "Call generate_synthetic() to create simulated signals."
            )

        # Truncate all signals to the minimum length so they can be stacked.
        min_len = min(sig.shape[0] for sig in signals_list)
        signals = np.stack([sig[:min_len] for sig in signals_list], axis=0)
        labels = np.asarray(labels_list, dtype=np.int64)

        metadata = self.get_metadata()
        metadata["n_samples"] = signals.shape[0]
        metadata["signal_length"] = int(min_len)
        return {"signals": signals, "labels": labels, "metadata": metadata}

    def get_signals(self) -> np.ndarray:
        """返回振动信号数组，形状为 (n_samples, n_points)。"""
        return self.load_data()["signals"]

    def get_labels(self) -> np.ndarray:
        """返回每个样本的故障标签，形状为 (n_samples,)。"""
        return self.load_data()["labels"]

    def get_metadata(self) -> dict[str, Any]:
        """返回数据集元信息（采样率、故障模式等）。"""
        return {
            "name": self.name,
            "root": self.root,
            "sample_rate": self.sample_rate,
            "fault_mode": self.fault_mode,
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
            stratify=data["labels"] if len(np.unique(data["labels"])) > 1 else None,
        )
        return x_train, x_test, y_train, y_test

    def generate_synthetic(
        self, n_samples: int = 100, fs: int = 6400, fault_mode: str = "tooth_wear"
    ) -> dict[str, Any]:
        """生成模拟的齿轮箱振动信号。

        信号模型：齿轮啮合频率载波 + 故障相关的幅度/冲击调制 + 高斯噪声。

        Args:
            n_samples: 样本数量。
            fs: 采样频率（Hz），信号长度等于 ``fs``（1 秒数据）。
            fault_mode: 故障模式，取值为 ``normal``/``tooth_wear``/``root_crack``/
                ``missing_tooth``。

        Returns:
            包含 ``signals``、``labels``、``metadata`` 的字典。

        Raises:
            ValueError: 当 ``fault_mode`` 不在已知映射中时抛出。
        """
        if fault_mode not in GEAR_FAULTS:
            raise ValueError(
                f"Unknown fault_mode '{fault_mode}'. Must be one of {list(GEAR_FAULTS)}."
            )

        # Reproducible random generator.
        rng = np.random.default_rng(42)

        # Typical gearbox frequencies for the PHM challenge.
        shaft_freq = 20.0  # input shaft rotation (Hz)
        mesh_freq = 200.0  # gear meshing frequency (Hz)
        resonance_freq = 1500.0  # structural resonance (Hz)
        damping = 600.0

        t = np.arange(fs) / fs
        signals = np.zeros((n_samples, fs), dtype=np.float64)

        # Base gear-meshing carrier, amplitude-modulated by the shaft frequency.
        carrier = np.sin(2 * np.pi * mesh_freq * t)

        # Decaying-sinusoid impulse response used for localized tooth faults.
        response_len = int(fs * 0.03)  # 30 ms response window
        t_resp = np.arange(response_len) / fs
        impulse_response = np.exp(-damping * t_resp) * np.sin(2 * np.pi * resonance_freq * t_resp)

        # Number of teeth passing per revolution (one fault impulse per rev).
        period_samples = max(int(fs / shaft_freq), 1)

        for i in range(n_samples):
            if fault_mode == "normal":
                # Clean meshing with mild shaft modulation.
                am = 1.0 + 0.05 * np.sin(2 * np.pi * shaft_freq * t)
                sig = am * carrier
            elif fault_mode == "tooth_wear":
                # Slight amplitude modulation at the shaft frequency.
                am = 1.0 + 0.25 * np.sin(2 * np.pi * shaft_freq * t)
                sig = am * carrier
            elif fault_mode == "root_crack":
                # Localized impulse once per revolution convolved with response.
                impulse_train = np.zeros(fs)
                impulse_train[::period_samples] = 1.0
                crack_response = np.convolve(impulse_train, impulse_response, mode="same")
                sig = carrier + 0.8 * crack_response
            else:  # missing_tooth
                # Strong loss of meshing force once per revolution.
                notch = np.ones(fs)
                notch_width = max(int(0.02 * fs), 1)  # ~20 ms gap
                for start in range(0, fs, period_samples):
                    end = min(start + notch_width, fs)
                    notch[start:end] = 0.0
                sig = notch * carrier
                # Add a transient impulse at the missing-tooth location.
                impulse_train = np.zeros(fs)
                impulse_train[::period_samples] = 1.0
                missing_response = np.convolve(impulse_train, impulse_response, mode="same")
                sig = sig + 0.6 * missing_response

            # Add Gaussian measurement noise.
            sig = sig + 0.15 * rng.standard_normal(fs)
            # Normalize to unit peak amplitude.
            max_abs = np.max(np.abs(sig))
            if max_abs > 1e-9:
                sig = sig / max_abs
            signals[i] = sig

        labels = np.full(n_samples, GEAR_FAULTS[fault_mode], dtype=np.int64)

        metadata = {
            "name": self.name,
            "sample_rate": fs,
            "fault_mode": fault_mode,
            "shaft_frequency": shaft_freq,
            "mesh_frequency": mesh_freq,
            "n_samples": n_samples,
            "duration_seconds": 1.0,
            "source": "synthetic",
        }
        return {"signals": signals, "labels": labels, "metadata": metadata}
