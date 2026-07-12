"""Synthetic-data tests for the CWRU/PHM/IMS/XJTU dataset loaders.

通过在 ``tmp_path`` 中构造合成 ``.mat`` / ``.txt`` / ``.csv`` 文件，覆盖
各 loader 的 ``load_data``、``get_signals``、``get_labels``、
``get_metadata``、``train_test_split`` 与 ``generate_synthetic`` 路径，
无需依赖真实数据集或网络下载。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from vibkit.data.cwru import CWRULoader
from vibkit.data.ims import IMSLoader
from vibkit.data.phm import PHMLoader
from vibkit.data.xjtu import XJTULoader

# ---------------------------------------------------------------------------
# CWRU
# ---------------------------------------------------------------------------


def _make_cwru_mat(path: Path, name: str, n: int = 1024, de_key: str = "X105_DE_time") -> None:
    """Write a synthetic CWRU-style .mat file with a DE_time field."""
    rng = np.random.RandomState(0)
    data = {de_key: rng.randn(n, 1)}
    savemat(str(path / name), data)


def test_cwru_load_data_from_synthetic_mat(tmp_path: Path) -> None:
    """CWRULoader.load_data 从合成 .mat 文件读取信号与标签。"""
    _make_cwru_mat(tmp_path, "105_inner.mat")
    _make_cwru_mat(tmp_path, "118_ball.mat")
    loader = CWRULoader(root=str(tmp_path))
    data = loader.load_data()
    assert "signals" in data
    assert "labels" in data
    assert data["signals"].ndim == 2
    assert data["signals"].shape[0] == 2


def test_cwru_get_signals_and_labels(tmp_path: Path) -> None:
    """CWRULoader.get_signals / get_labels 返回一致形状。"""
    _make_cwru_mat(tmp_path, "105.mat")
    loader = CWRULoader(root=str(tmp_path))
    sigs = loader.get_signals()
    labels = loader.get_labels()
    assert sigs.shape[0] == labels.shape[0]


def test_cwru_train_test_split(tmp_path: Path) -> None:
    """CWRULoader.train_test_split 返回 4 元组。"""
    # Need >= 2 samples for train_test_split.
    _make_cwru_mat(tmp_path, "105.mat")
    _make_cwru_mat(tmp_path, "118.mat")
    _make_cwru_mat(tmp_path, "130.mat")
    _make_cwru_mat(tmp_path, "169.mat")
    loader = CWRULoader(root=str(tmp_path))
    x_tr, x_te, y_tr, y_te = loader.train_test_split(test_size=0.5, random_state=0)
    assert x_tr.shape[0] + x_te.shape[0] == 4
    assert y_tr.shape[0] + y_te.shape[0] == 4


def test_cwru_parse_label_from_filename_fallback(tmp_path: Path) -> None:
    """CWRULoader._parse_label_from_filename 在文件名无关键词时回退到实例配置。"""
    _make_cwru_mat(tmp_path, "mystery.mat")  # no fault keyword in name
    loader = CWRULoader(root=str(tmp_path), fault_location="inner")
    data = loader.load_data()
    # Fallback uses fault_location='inner' -> label 1.
    assert int(data["labels"][0]) == 1


def test_cwru_load_data_empty_dir_raises(tmp_path: Path) -> None:
    """CWRULoader.load_data 在 root 存在但无 .mat 文件时抛 FileNotFoundError。"""
    loader = CWRULoader(root=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        loader.load_data()


def test_cwru_load_data_no_de_time_field_skipped(tmp_path: Path) -> None:
    """CWRULoader.load_data 跳过无 DE_time 字段的 .mat 文件并最终抛 FileNotFoundError。"""
    # Write a .mat without any *_DE_time key.
    savemat(str(tmp_path / "bad.mat"), {"foo": np.zeros((10, 1))})
    loader = CWRULoader(root=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        loader.load_data()


def test_cwru_generate_synthetic_invalid_fault_type_raises() -> None:
    """CWRULoader.generate_synthetic 未知 fault_type 应抛 ValueError。"""
    loader = CWRULoader(root="/tmp")
    with pytest.raises(ValueError):
        loader.generate_synthetic(n_samples=2, fault_type="bogus")


def test_cwru_get_metadata_contains_keys() -> None:
    """CWRULoader.get_metadata 包含 sampling_rate/rpm/fault_location 等键。"""
    loader = CWRULoader(root="/tmp", fault_location="outer", rpm=1750)
    md = loader.get_metadata()
    assert md["sampling_rate"] == 12000
    assert md["rpm"] == 1750
    assert md["fault_location"] == "outer"
    assert md["name"] == "CWRU"


# ---------------------------------------------------------------------------
# IMS
# ---------------------------------------------------------------------------


def _make_ims_txt(path: Path, name: str, n: int = 100, n_channels: int = 4) -> None:
    """Write a synthetic IMS-style .txt snapshot (n rows, tab-separated channels)."""
    rng = np.random.RandomState(0)
    arr = rng.randn(n, n_channels)
    np.savetxt(str(path / name), arr, delimiter="\t")


def test_ims_load_data_from_synthetic_txt(tmp_path: Path) -> None:
    """IMSLoader.load_data 从合成 .txt 读取并补齐到 IMS_SNAPSHOT_LENGTH。"""
    _make_ims_txt(tmp_path, "2004.02.12.10.32.39.txt", n=100)
    loader = IMSLoader(root=str(tmp_path))
    data = loader.load_data()
    assert data["signals"].shape[0] == 1
    # Padded to IMS_SNAPSHOT_LENGTH = 20480.
    assert data["signals"].shape[1] == 20480


def test_ims_load_data_truncates_long_signal(tmp_path: Path) -> None:
    """IMSLoader.load_data 对长度超过 20480 的信号做截断。"""
    _make_ims_txt(tmp_path, "long.txt", n=30000)
    loader = IMSLoader(root=str(tmp_path))
    data = loader.load_data()
    assert data["signals"].shape == (1, 20480)


def test_ims_get_signals_and_labels(tmp_path: Path) -> None:
    """IMSLoader.get_signals / get_labels 形状一致。"""
    _make_ims_txt(tmp_path, "a.txt", n=100)
    _make_ims_txt(tmp_path, "b.txt", n=100)
    loader = IMSLoader(root=str(tmp_path))
    sigs = loader.get_signals()
    labels = loader.get_labels()
    assert sigs.shape[0] == labels.shape[0] == 2


def test_ims_train_test_split(tmp_path: Path) -> None:
    """IMSLoader.train_test_split 返回 4 元组。"""
    for i in range(4):
        _make_ims_txt(tmp_path, f"snap_{i}.txt", n=100)
    loader = IMSLoader(root=str(tmp_path))
    x_tr, x_te, y_tr, y_te = loader.train_test_split(test_size=0.5, random_state=0)
    assert x_tr.shape[0] + x_te.shape[0] == 4


def test_ims_get_metadata() -> None:
    """IMSLoader.get_metadata 包含 run_id/sample_rate/snapshot_length。"""
    loader = IMSLoader(root="/tmp", run_id=2, sample_rate=20000)
    md = loader.get_metadata()
    assert md["run_id"] == 2
    assert md["sample_rate"] == 20000
    assert md["snapshot_length"] == 20480


def test_ims_load_data_no_files_raises(tmp_path: Path) -> None:
    """IMSLoader.load_data 在 root 存在但无 .txt 文件时抛 FileNotFoundError。"""
    loader = IMSLoader(root=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        loader.load_data()


def test_ims_load_data_skips_unreadable_files(tmp_path: Path) -> None:
    """IMSLoader.load_data 跳过不可解析文件并最终抛 FileNotFoundError。"""
    # Write a non-numeric text file.
    (tmp_path / "garbage.txt").write_text("not,numeric,data\n", encoding="utf-8")
    loader = IMSLoader(root=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        loader.load_data()


def test_ims_generate_synthetic_run_id_variants() -> None:
    """IMSLoader.generate_synthetic 对 run_id=1/2/3 均可正常运行。"""
    loader = IMSLoader(root="/tmp")
    for run_id in (1, 2, 3):
        result = loader.generate_synthetic(n_samples=2, fs=1024, run_id=run_id)
        assert result["signals"].shape == (2, 1024)
        assert result["metadata"]["run_id"] == run_id


# ---------------------------------------------------------------------------
# PHM
# ---------------------------------------------------------------------------


def _make_phm_txt(path: Path, name: str, n: int = 100) -> None:
    """Write a synthetic PHM-style single-column .txt file."""
    rng = np.random.RandomState(0)
    np.savetxt(str(path / name), rng.randn(n))


def test_phm_load_data_from_synthetic_txt(tmp_path: Path) -> None:
    """PHMLoader.load_data 从合成 .txt 读取信号与标签。"""
    _make_phm_txt(tmp_path, "wear.txt", n=100)
    _make_phm_txt(tmp_path, "crack.txt", n=100)
    loader = PHMLoader(root=str(tmp_path))
    data = loader.load_data()
    assert data["signals"].shape[0] == 2
    assert data["signals"].shape[1] == 100  # min length


def test_phm_load_data_from_csv(tmp_path: Path) -> None:
    """PHMLoader.load_data 也能读取 .csv 文件。"""
    rng = np.random.RandomState(0)
    arr = rng.randn(50)
    np.savetxt(str(tmp_path / "data.csv"), arr, delimiter=",")
    loader = PHMLoader(root=str(tmp_path))
    data = loader.load_data()
    assert data["signals"].shape == (1, 50)


def test_phm_get_signals_and_labels(tmp_path: Path) -> None:
    """PHMLoader.get_signals / get_labels 形状一致。"""
    _make_phm_txt(tmp_path, "a.txt", n=80)
    loader = PHMLoader(root=str(tmp_path))
    sigs = loader.get_signals()
    labels = loader.get_labels()
    assert sigs.shape[0] == labels.shape[0] == 1


def test_phm_train_test_split(tmp_path: Path) -> None:
    """PHMLoader.train_test_split 返回 4 元组。"""
    for i in range(4):
        _make_phm_txt(tmp_path, f"s_{i}.txt", n=80)
    loader = PHMLoader(root=str(tmp_path))
    x_tr, x_te, y_tr, y_te = loader.train_test_split(test_size=0.5, random_state=0)
    assert x_tr.shape[0] + x_te.shape[0] == 4


def test_phm_load_data_no_files_raises(tmp_path: Path) -> None:
    """PHMLoader.load_data 在 root 无 .txt/.csv 时抛 FileNotFoundError。"""
    loader = PHMLoader(root=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        loader.load_data()


def test_phm_generate_synthetic_all_modes() -> None:
    """PHMLoader.generate_synthetic 对四种 fault_mode 均可正常运行。"""
    loader = PHMLoader(root="/tmp")
    for mode in ("normal", "tooth_wear", "root_crack", "missing_tooth"):
        result = loader.generate_synthetic(n_samples=2, fs=1024, fault_mode=mode)
        assert result["signals"].shape == (2, 1024)
        assert result["metadata"]["fault_mode"] == mode


def test_phm_generate_synthetic_invalid_mode_raises() -> None:
    """PHMLoader.generate_synthetic 未知 fault_mode 应抛 ValueError。"""
    loader = PHMLoader(root="/tmp")
    with pytest.raises(ValueError):
        loader.generate_synthetic(n_samples=2, fault_mode="bogus")


def test_phm_get_metadata() -> None:
    """PHMLoader.get_metadata 包含 sample_rate/fault_mode。"""
    loader = PHMLoader(root="/tmp", fault_mode="root_crack")
    md = loader.get_metadata()
    assert md["fault_mode"] == "root_crack"
    assert md["name"] == "PHM"


# ---------------------------------------------------------------------------
# XJTU
# ---------------------------------------------------------------------------


def _make_xjtu_csv(path: Path, name: str, n: int = 100) -> None:
    """Write a synthetic XJTU-style single-column .csv file."""
    rng = np.random.RandomState(0)
    np.savetxt(str(path / name), rng.randn(n), delimiter=",")


def test_xjtu_load_data_from_synthetic_csv(tmp_path: Path) -> None:
    """XJTULoader.load_data 从合成 .csv 读取信号与标签。"""
    _make_xjtu_csv(tmp_path, "outer_1.csv", n=100)
    _make_xjtu_csv(tmp_path, "inner_2.csv", n=100)
    loader = XJTULoader(root=str(tmp_path))
    data = loader.load_data()
    assert data["signals"].shape[0] == 2


def test_xjtu_get_signals_and_labels(tmp_path: Path) -> None:
    """XJTULoader.get_signals / get_labels 形状一致。"""
    _make_xjtu_csv(tmp_path, "a.csv", n=80)
    loader = XJTULoader(root=str(tmp_path))
    sigs = loader.get_signals()
    labels = loader.get_labels()
    assert sigs.shape[0] == labels.shape[0] == 1


def test_xjtu_train_test_split(tmp_path: Path) -> None:
    """XJTULoader.train_test_split 返回 4 元组。"""
    for i in range(4):
        _make_xjtu_csv(tmp_path, f"s_{i}.csv", n=80)
    loader = XJTULoader(root=str(tmp_path))
    x_tr, x_te, y_tr, y_te = loader.train_test_split(test_size=0.5, random_state=0)
    assert x_tr.shape[0] + x_te.shape[0] == 4


def test_xjtu_load_data_no_files_raises(tmp_path: Path) -> None:
    """XJTULoader.load_data 在 root 无 .csv/.txt 时抛 FileNotFoundError。"""
    loader = XJTULoader(root=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        loader.load_data()


def test_xjtu_generate_synthetic_all_types() -> None:
    """XJTULoader.generate_synthetic 对四种 fault_type 均可正常运行。"""
    loader = XJTULoader(root="/tmp")
    for ft in ("normal", "outer", "inner", "ball"):
        result = loader.generate_synthetic(n_samples=2, fs=1024, fault_type=ft)
        assert result["signals"].shape == (2, 1024)


def test_xjtu_generate_synthetic_invalid_type_raises() -> None:
    """XJTULoader.generate_synthetic 未知 fault_type 应抛 ValueError。"""
    loader = XJTULoader(root="/tmp")
    with pytest.raises(ValueError):
        loader.generate_synthetic(n_samples=2, fault_type="bogus")


def test_xjtu_get_metadata_contains_condition_and_rpm() -> None:
    """XJTULoader.get_metadata 包含 condition/rpm 字段。"""
    loader = XJTULoader(root="/tmp", condition=5)
    md = loader.get_metadata()
    assert md["condition"] == 5
    # condition 5 -> 1800 rpm per _CONDITION_RPM mapping (conditions 4-6 → 1800).
    assert md["rpm"] == 1800
    assert md["name"] == "XJTU-SY"


def test_xjtu_get_metadata_high_condition_rpm() -> None:
    """XJTULoader 高工况号 (13-15) 应映射到 2700 rpm。"""
    loader = XJTULoader(root="/tmp", condition=14)
    md = loader.get_metadata()
    assert md["condition"] == 14
    assert md["rpm"] == 2700


# ---------------------------------------------------------------------------
# BaseDataset.info() (already covered indirectly, explicit assertion here)
# ---------------------------------------------------------------------------


def test_base_dataset_info_returns_name_and_root() -> None:
    """BaseDataset.info() 子类返回 name 与 root。"""
    loader = CWRULoader(root="/some/path")
    info = loader.info()
    assert info["name"] == "CWRU"
    assert info["root"] == "/some/path"
