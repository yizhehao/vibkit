"""Tests for the vibkit.data loaders.

覆盖 BaseDataset 抽象基类与 CWRU/PHM/IMS/XJTU 四个加载器的接口行为，
主要验证实例化属性、``info``/``get_metadata`` 元信息以及
``generate_synthetic`` 合成信号的形状。
"""

import pytest

from vibkit.data.base import BaseDataset
from vibkit.data.cwru import CWRULoader
from vibkit.data.ims import IMSLoader
from vibkit.data.phm import PHMLoader
from vibkit.data.xjtu import XJTULoader


def test_base_dataset_is_abstract():
    """BaseDataset 是抽象基类，直接实例化应抛出 TypeError。"""
    with pytest.raises(TypeError):
        BaseDataset(root="/tmp")


def test_cwru_loader_init():
    """CWRULoader 实例化后 name 应为 'CWRU'，info() 返回含 'name' 的字典。"""
    loader = CWRULoader(root="/tmp")
    assert loader.name == "CWRU"
    info = loader.info()
    assert isinstance(info, dict)
    assert "name" in info


def test_cwru_generate_synthetic_shape():
    """generate_synthetic 返回的 signals/labels 形状应正确。"""
    loader = CWRULoader(root="/tmp")
    result = loader.generate_synthetic(n_samples=10, fs=12000, fault_type="inner")
    assert result["signals"].shape == (10, 12000)
    assert result["labels"].shape == (10,)


def test_cwru_generate_synthetic_fault_types():
    """所有合法 fault_type 都应能正常运行不报错。"""
    loader = CWRULoader(root="/tmp")
    for fault_type in ["normal", "inner", "outer", "ball"]:
        result = loader.generate_synthetic(n_samples=2, fs=1200, fault_type=fault_type)
        assert result["signals"].shape[0] == 2


def test_phm_loader_init():
    """PHMLoader 实例化后 name 应为 'PHM'。"""
    loader = PHMLoader(root="/tmp")
    assert loader.name == "PHM"


def test_phm_generate_synthetic():
    """PHM generate_synthetic 返回的 signals 形状应正确。"""
    loader = PHMLoader(root="/tmp")
    result = loader.generate_synthetic(n_samples=8, fs=6400)
    assert result["signals"].shape == (8, 6400)


def test_ims_loader_init():
    """IMSLoader 应正确保存 run_id，name 为 'IMS'。"""
    loader = IMSLoader(root="/tmp", run_id=2)
    assert loader.run_id == 2
    assert loader.name == "IMS"


def test_ims_generate_synthetic():
    """IMS generate_synthetic 返回的 signals 形状应正确。"""
    loader = IMSLoader(root="/tmp")
    result = loader.generate_synthetic(n_samples=8, fs=20000)
    assert result["signals"].shape == (8, 20000)


def test_xjtu_loader_init():
    """XJTULoader 应正确保存 condition，name 为 'XJTU-SY'。"""
    loader = XJTULoader(root="/tmp", condition=3)
    assert loader.condition == 3
    assert loader.name == "XJTU-SY"


def test_xjtu_generate_synthetic():
    """XJTU generate_synthetic 返回的 signals 形状应正确。"""
    loader = XJTULoader(root="/tmp")
    result = loader.generate_synthetic(n_samples=8, fs=25600)
    assert result["signals"].shape == (8, 25600)


def test_get_metadata_returns_dict():
    """CWRULoader.get_metadata 应返回字典。"""
    loader = CWRULoader(root="/tmp")
    metadata = loader.get_metadata()
    assert isinstance(metadata, dict)


def test_load_data_no_files_raises():
    """root 不存在时 load_data 应抛出 FileNotFoundError。"""
    loader = CWRULoader(root="/nonexistent_dir_xyz")
    with pytest.raises(FileNotFoundError):
        loader.load_data()
