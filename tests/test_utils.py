"""Tests for vibkit.utils (Config, logger, metrics).

覆盖 Config dataclass 的默认值/读写/YAML 往返、get_logger 的返回类型与
幂等性及文件输出，以及 metrics 模块下准确率、精确率/召回率/F1、
混淆矩阵与分类报告等接口行为。
"""

import logging

import pytest

from vibkit.utils import metrics
from vibkit.utils.config import Config
from vibkit.utils.logger import get_logger


def test_config_defaults():
    """Config 默认值应符合约定。"""
    cfg = Config()
    assert cfg.random_seed == 42
    assert cfg.sample_rate == 12000


def test_config_to_dict():
    """to_dict 应返回包含所有字段的 dict。"""
    d = Config().to_dict()
    assert isinstance(d, dict)
    expected_keys = {
        "random_seed",
        "sample_rate",
        "data_root",
        "log_level",
        "output_dir",
        "dataset_paths",
        "model_params",
    }
    assert expected_keys.issubset(d.keys())


def test_config_from_dict():
    """from_dict 应使用字典中提供的字段覆盖默认值。"""
    cfg = Config.from_dict({"random_seed": 100})
    assert cfg.random_seed == 100


def test_config_set_get():
    """set/get 应正确读写字段。"""
    cfg = Config()
    cfg.set("random_seed", 999)
    assert cfg.get("random_seed") == 999


def test_config_set_invalid_key():
    """set 非法 key 应抛出 AttributeError。"""
    cfg = Config()
    with pytest.raises(AttributeError):
        cfg.set("invalid_key", 1)


def test_config_yaml_roundtrip(tmp_path):
    """Config 保存到 YAML 后应能加载还原。"""
    cfg1 = Config()
    cfg1.set("random_seed", 100)
    path = tmp_path / "c.yaml"
    cfg1.save(path)
    cfg2 = Config.load(path)
    assert cfg2.random_seed == 100


def test_config_load_nonexistent():
    """加载不存在的 YAML 应抛出 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        Config.load("/nonexistent.yaml")


def test_get_logger_returns_logger():
    """get_logger 应返回 logging.Logger 实例。"""
    lg = get_logger("test1")
    assert isinstance(lg, logging.Logger)


def test_get_logger_idempotent():
    """同一名称多次调用 get_logger 应返回同一对象。"""
    lg1 = get_logger("test2")
    lg2 = get_logger("test2")
    assert lg1 is lg2


def test_get_logger_file_output(tmp_path):
    """带 log_file 的 logger 应将消息写入文件。"""
    # Use a tmp-path-derived name to keep the test independent of run order.
    logger_name = f"test3_{tmp_path.name}"
    log_file = tmp_path / "log.txt"
    lg = get_logger(logger_name, log_file=str(log_file))
    lg.info("hello")
    # Flush all handlers to ensure the message reaches disk.
    for handler in lg.handlers:
        handler.flush()
    assert log_file.exists()
    assert "hello" in log_file.read_text(encoding="utf-8")


def test_accuracy():
    """accuracy 应正确计算分类准确率。"""
    assert metrics.accuracy([1, 0, 1, 1], [1, 0, 0, 1]) == 0.75


def test_accuracy_empty():
    """空输入的 accuracy 应为 0.0。"""
    assert metrics.accuracy([], []) == 0.0


def test_precision_recall_f1_binary():
    """binary 模式应返回合理的 (precision, recall, f1) 三元组。"""
    p, r, f1 = metrics.precision_recall_f1([1, 0, 1, 1], [1, 0, 0, 1], average="binary")
    assert 0.0 <= p <= 1.0
    assert 0.0 <= r <= 1.0
    assert 0.0 <= f1 <= 1.0


def test_precision_recall_f1_macro():
    """macro 模式应返回三元组。"""
    result = metrics.precision_recall_f1([0, 1, 2, 0, 1], [0, 1, 2, 1, 1], average="macro")
    assert isinstance(result, tuple)
    assert len(result) == 3


def test_confusion_matrix():
    """confusion_matrix 返回 2D ndarray，shape 合理。"""
    cm = metrics.confusion_matrix([0, 1, 2, 0, 1], [0, 1, 2, 1, 1])
    assert cm.ndim == 2
    assert cm.shape[0] == cm.shape[1]


def test_classification_report():
    """classification_report 返回含 'precision' 或 'recall' 的字符串。"""
    report = metrics.classification_report([0, 1, 2, 0, 1], [0, 1, 2, 1, 1])
    assert isinstance(report, str)
    assert "precision" in report or "recall" in report
