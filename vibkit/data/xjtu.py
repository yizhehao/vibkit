"""XJTU-SY bearing run-to-failure dataset loader.

This module provides :class:`XJTULoader` for loading the XJTU-SY bearing
run-to-failure dataset jointly released by Xi'an Jiaotong University and
Schaeffler. The dataset is sampled at 25.6 kHz and covers 15 operating
conditions (5 speed levels × 3 radial loads), with bearings run to failure
under three fault modes: outer-race, inner-race, and rolling-element.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np

from vibkit.data.base import BaseDataset

# Module-level logger for load-time warnings.
_logger = logging.getLogger(__name__)

# Mapping from fault-type name to integer label.
FAULT_TYPES: dict[str, int] = {
    "normal": 0,
    "outer": 1,
    "inner": 2,
    "ball": 3,
}

# 15 operating conditions (5 speed levels x 3 radial loads).
CONDITIONS: list[int] = list(range(1, 16))

# Speed (rpm) and radial load (kN) for each operating condition.
# Conditions 1-3 -> 1500 rpm, 4-6 -> 1800 rpm, 7-9 -> 2100 rpm,
# 10-12 -> 2400 rpm, 13-15 -> 2700 rpm. Within each group, load is 0.1/0.3/0.5 kN.
_CONDITION_RPM: dict[int, int] = {
    c: {1: 1500, 2: 1800, 3: 2100, 4: 2400, 5: 2700}[(c - 1) // 3 + 1] for c in CONDITIONS
}

# Fault characteristic frequencies (Hz) used by generate_synthetic at ~1500 rpm.
_FAULT_FREQ_MAP: dict[str, float] = {
    "normal": 0.0,
    "inner": 148.0,  # BPFI
    "outer": 107.0,  # BPFO
    "ball": 64.0,  # BSF
}


class XJTULoader(BaseDataset):
    """XJTU-SY 轴承运行至失效数据集加载器。

    数据来源于西安交通大学（XJTU）与 Schaeffler 联合发布的轴承全寿命
    退化数据集。其主要特点包括：

    - 共 15 种工况（5 档转速 × 3 档径向力）
    - 采样频率 25.6 kHz，每次采集 32768 个点
    - 轴承运行至失效，可用于寿命预测与故障诊断
    - 涵盖外圈、内圈、滚动体等多种失效模式

    Attributes:
        root: 数据集根目录路径。
        condition: 工况编号，取值 1-15。
        sample_rate: 采样频率（Hz），默认 25600。
        fault_type: 故障类型，取值为 ``normal``/``outer``/``inner``/``ball``。
    """

    def __init__(
        self,
        root: str,
        condition: int = 1,
        sample_rate: int = 25600,
        fault_type: str = "outer",
    ) -> None:
        # Initialize loader with XJTU-SY-specific acquisition parameters.
        super().__init__(root, name="XJTU-SY")
        self.condition: int = condition
        self.sample_rate: int = sample_rate
        self.fault_type: str = fault_type

    def _parse_label_from_filename(self, filename: str) -> int:
        # Heuristically infer fault-type label from an XJTU-SY file name.
        name = filename.lower()
        if "normal" in name or "healthy" in name:
            return FAULT_TYPES["normal"]
        if "inner" in name:
            return FAULT_TYPES["inner"]
        if "outer" in name:
            return FAULT_TYPES["outer"]
        if "ball" in name or "roller" in name:
            return FAULT_TYPES["ball"]
        # Fall back to the instance-configured fault type.
        return FAULT_TYPES.get(self.fault_type, 0)

    def _load_single_file(self, path: Path) -> np.ndarray:
        # Load a single XJTU-SY .csv/.txt sample as a 1-D float array.
        suffix = path.suffix.lower()
        if suffix == ".csv":
            arr = np.loadtxt(str(path), delimiter=",", ndmin=2)
        else:
            arr = np.loadtxt(str(path), ndmin=2)
        # Flatten to a 1-D signal (single-channel assumption).
        return np.asarray(arr, dtype=np.float64).ravel()

    def load_data(self) -> dict[str, Any]:
        """扫描 root 下所有 .csv/.txt 文件并解析振动信号。

        Returns:
            包含 ``signals``、``labels``、``metadata`` 三个键的字典。

        Raises:
            FileNotFoundError: 当 root 不存在或未包含任何数据文件时抛出。
        """
        root_path = Path(self.root)
        if not root_path.exists():
            raise FileNotFoundError(
                f"XJTU-SY root directory '{self.root}' does not exist. "
                "Call generate_synthetic() to create simulated signals."
            )

        data_files = sorted([*root_path.glob("*.csv"), *root_path.glob("*.txt")])
        if not data_files:
            raise FileNotFoundError(
                f"No .csv/.txt files found in '{self.root}'. "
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
                f"No valid XJTU-SY data files found in '{self.root}'. "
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
        """返回数据集元信息（采样率、工况、故障类型等）。"""
        return {
            "name": self.name,
            "root": self.root,
            "sample_rate": self.sample_rate,
            "condition": self.condition,
            "rpm": _CONDITION_RPM.get(self.condition, 1500),
            "fault_type": self.fault_type,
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
        self, n_samples: int = 100, fs: int = 25600, fault_type: str = "outer"
    ) -> dict[str, Any]:
        """生成模拟的 XJTU-SY 轴承振动信号。

        信号模型：结构共振载波 + 故障特征频率处的冲击衰减振荡 + 高斯噪声。

        Args:
            n_samples: 样本数量。
            fs: 采样频率（Hz），信号长度等于 ``fs``（1 秒数据）。
            fault_type: 故障类型，取值为 ``normal``/``outer``/``inner``/``ball``。

        Returns:
            包含 ``signals``、``labels``、``metadata`` 的字典。

        Raises:
            ValueError: 当 ``fault_type`` 不在已知映射中时抛出。
        """
        if fault_type not in FAULT_TYPES:
            raise ValueError(
                f"Unknown fault_type '{fault_type}'. Must be one of {list(FAULT_TYPES)}."
            )

        # Reproducible random generator.
        rng = np.random.default_rng(42)

        fault_freq = _FAULT_FREQ_MAP[fault_type]
        # Structural resonance carrier frequency (Hz) and damping.
        resonance_freq = 4500.0
        damping = 600.0

        t = np.arange(fs) / fs
        signals = np.zeros((n_samples, fs), dtype=np.float64)

        # Build a decaying-sinusoid impulse response at the resonance.
        response_len = int(fs * 0.04)  # 40 ms response window
        t_resp = np.arange(response_len) / fs
        impulse_response = np.exp(-damping * t_resp) * np.sin(2 * np.pi * resonance_freq * t_resp)

        for i in range(n_samples):
            sig = np.zeros(fs, dtype=np.float64)
            if fault_freq > 0:
                # Impulse train at the fault characteristic frequency.
                impulse_train = np.zeros(fs)
                period = max(int(fs / fault_freq), 1)
                impulse_train[::period] = 1.0
                # Convolve impulses with the structural impulse response.
                sig = np.convolve(impulse_train, impulse_response, mode="same")
            # Add a low-amplitude shaft-frequency background component.
            shaft_freq = 25.0  # ~1500 rpm at the baseline condition
            sig = sig + 0.3 * np.sin(2 * np.pi * shaft_freq * t)
            # Add Gaussian measurement noise.
            sig = sig + 0.2 * rng.standard_normal(fs)
            # Normalize to unit peak amplitude.
            max_abs = np.max(np.abs(sig))
            if max_abs > 1e-9:
                sig = sig / max_abs
            signals[i] = sig

        labels = np.full(n_samples, FAULT_TYPES[fault_type], dtype=np.int64)

        metadata = {
            "name": self.name,
            "sample_rate": fs,
            "condition": self.condition,
            "rpm": _CONDITION_RPM.get(self.condition, 1500),
            "fault_type": fault_type,
            "fault_frequency": fault_freq,
            "resonance_frequency": resonance_freq,
            "n_samples": n_samples,
            "duration_seconds": 1.0,
            "source": "synthetic",
        }
        return {"signals": signals, "labels": labels, "metadata": metadata}
