"""CWRU bearing fault dataset loader.

This module provides :class:`CWRULoader` for loading the bearing fault data
published by the Case Western Reserve University Bearing Data Center, one of
the most widely used public benchmarks for bearing fault diagnosis.
"""

import logging
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from vibkit.data.base import BaseDataset

# Module-level logger for load-time warnings.
_logger = logging.getLogger(__name__)

# Public download base for CWRU .mat files.
CWRU_DOWNLOAD_BASE = "https://engineering.case.edu/bearingdatacenter/sites/default/files/"

# Mapping from fault location name to integer label.
FAULT_LOCATIONS: dict[str, int] = {
    "normal": 0,
    "inner": 1,
    "outer": 2,
    "ball": 3,
}

# Standard fault diameters (inches) provided by the CWRU dataset.
FAULT_DIAMETERS: list[float] = [0.007, 0.014, 0.021, 0.028]

# Approximate shaft speeds (rpm) for the four load conditions.
RPM_VALUES: list[int] = [1730, 1750, 1772, 1797]

# Representative set of CWRU .mat file names for downloading.
_CWRU_FILES: list[str] = [
    "97.mat",
    "98.mat",
    "99.mat",
    "100.mat",  # normal baseline
    "105.mat",
    "118.mat",
    "130.mat",  # 0.007 inch: inner, ball, outer
    "169.mat",
    "185.mat",
    "197.mat",  # 0.014 inch: inner, ball, outer
    "209.mat",
    "222.mat",
    "234.mat",  # 0.021 inch: inner, ball, outer
    "300.mat",  # 0.028 inch: inner
]

# Mapping from numeric CWRU file stems to fault types.
_CWRU_FILE_FAULTS: dict[str, str] = {
    "97": "normal", "98": "normal", "99": "normal", "100": "normal",
    "105": "inner", "118": "ball", "130": "outer",
    "169": "inner", "185": "ball", "197": "outer",
    "209": "inner", "222": "ball", "234": "outer",
    "300": "inner",
}


class CWRULoader(BaseDataset):
    """CWRU 轴承故障数据集加载器。

    数据来源于 Case Western Reserve University Bearing Data Center，是
    轴承故障诊断领域最常用的公开基准数据集之一。其主要特点包括：

    - 4 种故障直径（0.007、0.014、0.021、0.028 英寸）
    - 4 种负载（约 1797、1772、1750、1730 rpm）
    - 12 kHz 与 48 kHz 两档采样频率
    - 故障位置涵盖内圈、外圈、滚动体

    Attributes:
        root: 数据集根目录路径。
        sampling_rate: 采样频率（Hz）。
        fault_location: 故障位置（normal/inner/outer/ball）。
        fault_diameter: 故障直径（英寸）。
        rpm: 轴转速（rpm）。
    """

    def __init__(
        self,
        root: str,
        sampling_rate: int = 12000,
        fault_location: str = "inner",
        fault_diameter: float = 0.007,
        rpm: int = 1797,
    ) -> None:
        # Initialize loader with CWRU-specific acquisition parameters.
        super().__init__(root, name="CWRU")
        self.sampling_rate: int = sampling_rate
        self.fault_location: str = fault_location
        self.fault_diameter: float = fault_diameter
        self.rpm: int = rpm

    def _parse_label_from_filename(self, filename: str) -> int:
        """Infer fault-location label from a CWRU .mat filename.

        Uses the known mapping of numeric file stems to fault types first,
        then falls back to heuristic substring matching for user-renamed files,
        and finally to the instance-configured fault location.
        """
        stem = Path(filename).stem
        fault = _CWRU_FILE_FAULTS.get(stem)
        if fault is not None:
            return FAULT_LOCATIONS[fault]
        name = filename.lower()
        if "normal" in name:
            return FAULT_LOCATIONS["normal"]
        if "inner" in name:
            return FAULT_LOCATIONS["inner"]
        if "outer" in name:
            return FAULT_LOCATIONS["outer"]
        if "ball" in name:
            return FAULT_LOCATIONS["ball"]
        return FAULT_LOCATIONS.get(self.fault_location, 0)

    def load_data(self) -> dict[str, Any]:
        """扫描 root 下所有 .mat 文件并解析驱动端加速度信号。

        Returns:
            包含 ``signals``、``labels``、``metadata`` 三个键的字典。

        Raises:
            FileNotFoundError: 当 root 不存在或未包含任何 .mat 文件时抛出。
        """
        root_path = Path(self.root)
        if not root_path.exists():
            raise FileNotFoundError(
                f"CWRU root directory '{self.root}' does not exist. "
                "Call download() to fetch the dataset or generate_synthetic() "
                "to create simulated signals."
            )

        mat_files = sorted(root_path.glob("*.mat"))
        if not mat_files:
            raise FileNotFoundError(
                f"No .mat files found in '{self.root}'. "
                "Call download() to fetch the dataset or generate_synthetic() "
                "to create simulated signals."
            )

        signals_list: list[np.ndarray] = []
        labels_list: list[int] = []
        for mat_file in mat_files:
            try:
                mat = loadmat(str(mat_file))
            except Exception as exc:
                # Skip malformed .mat files but keep loading the rest.
                _logger.warning("Failed to load %s: %s", mat_file.name, exc)
                continue

            # Locate the drive-end acceleration time-series field.
            de_keys = [k for k in mat.keys() if k.endswith("DE_time") and not k.startswith("__")]
            if not de_keys:
                continue
            signal = np.asarray(mat[de_keys[0]], dtype=np.float64).ravel()
            signals_list.append(signal)
            labels_list.append(self._parse_label_from_filename(mat_file.name))

        if not signals_list:
            raise FileNotFoundError(
                f"No valid CWRU .mat files with DE_time field found in '{self.root}'. "
                "Call download() or generate_synthetic() instead."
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
        """返回数据集元信息（采样率、转速、故障位置、故障直径等）。"""
        return {
            "name": self.name,
            "root": self.root,
            "sampling_rate": self.sampling_rate,
            "rpm": self.rpm,
            "fault_location": self.fault_location,
            "fault_diameter": self.fault_diameter,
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

    def download(self, target_dir: str | None = None) -> str:
        """从 CWRU 官方站点下载 .mat 文件到本地目录。

        Args:
            target_dir: 目标目录，默认为 ``self.root``。

        Returns:
            实际下载目录的路径字符串。

        Raises:
            RuntimeError: 当网络受限或下载失败时抛出，并提示使用
                :meth:`generate_synthetic` 生成模拟信号。
        """
        dest = Path(target_dir) if target_dir is not None else Path(self.root)
        dest.mkdir(parents=True, exist_ok=True)

        try:
            for fname in _CWRU_FILES:
                out_path = dest / fname
                if out_path.exists():
                    # Skip already-downloaded files.
                    continue
                url = CWRU_DOWNLOAD_BASE + fname
                # Use a temporary file to avoid partial writes.
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mat") as tmp:
                    tmp_path = Path(tmp.name)
                try:
                    urllib.request.urlretrieve(url, tmp_path)
                    tmp_path.replace(out_path)
                except Exception:
                    # Clean up the temp file on failure and re-raise.
                    tmp_path.unlink(missing_ok=True)
                    raise
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download CWRU data from '{CWRU_DOWNLOAD_BASE}': {exc}. "
                "Network access may be restricted. Use generate_synthetic() to "
                "create simulated vibration signals instead."
            ) from exc

        return str(dest)

    def generate_synthetic(
        self, n_samples: int = 100, fs: int = 12000, fault_type: str = "inner"
    ) -> dict[str, Any]:
        """生成模拟的轴承振动信号。

        信号模型：载波（结构共振）+ 故障特征频率处的冲击衰减振荡 + 高斯噪声。

        Args:
            n_samples: 样本数量。
            fs: 采样频率（Hz），信号长度等于 ``fs``（1 秒数据）。
            fault_type: 故障类型，取值为 ``normal``/``inner``/``outer``/``ball``。

        Returns:
            包含 ``signals``、``labels``、``metadata`` 的字典。

        Raises:
            ValueError: 当 ``fault_type`` 不在已知映射中时抛出。
        """
        if fault_type not in FAULT_LOCATIONS:
            raise ValueError(
                f"Unknown fault_type '{fault_type}'. Must be one of {list(FAULT_LOCATIONS)}."
            )

        # Reproducible random generator.
        rng = np.random.default_rng(42)

        # Typical CWRU bearing fault characteristic frequencies at ~1797 rpm.
        fault_freq_map = {
            "normal": 0.0,
            "inner": 162.0,  # BPFI
            "outer": 107.0,  # BPFO
            "ball": 70.0,  # BSF
        }
        fault_freq = fault_freq_map[fault_type]

        # Structural resonance carrier frequency (Hz) and damping.
        resonance_freq = 4000.0
        damping = 500.0

        t = np.arange(fs) / fs
        signals = np.zeros((n_samples, fs), dtype=np.float64)

        # Build a decaying-sinusoid impulse response at the resonance.
        response_len = int(fs * 0.05)  # 50 ms response window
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
            sig = sig + 0.3 * np.sin(2 * np.pi * 30.0 * t)
            # Add Gaussian measurement noise.
            sig = sig + 0.2 * rng.standard_normal(fs)
            # Normalize to unit peak amplitude.
            max_abs = np.max(np.abs(sig))
            if max_abs > 1e-9:
                sig = sig / max_abs
            signals[i] = sig

        labels = np.full(n_samples, FAULT_LOCATIONS[fault_type], dtype=np.int64)

        metadata = {
            "name": self.name,
            "sampling_rate": fs,
            "fault_type": fault_type,
            "fault_frequency": fault_freq,
            "resonance_frequency": resonance_freq,
            "n_samples": n_samples,
            "duration_seconds": 1.0,
            "source": "synthetic",
        }
        return {"signals": signals, "labels": labels, "metadata": metadata}
