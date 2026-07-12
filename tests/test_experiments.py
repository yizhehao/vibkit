"""Tests for vibkit.experiments (runner, report, persistence)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vibkit.experiments.report import generate_report
from vibkit.experiments.runner import (
    ExperimentResults,
    ExperimentRunner,
    ModelResult,
)


def _make_config() -> dict[str, object]:
    """构建最小实验配置：2 个传统模型 + segment 划分 + 2 折 CV。"""
    return {
        "experiment": {
            "split_modes": ["segment"],
            "cv_folds": 2,
            "random_seed": 42,
        },
        "models": [
            {"name": "svm", "params": {"kernel": "rbf", "C": 1.0}},
            {"name": "rf", "params": {"n_estimators": 10}},
        ],
    }


def _make_experiment_data() -> tuple[np.ndarray, np.ndarray]:
    """生成 60 样本 x 8 特征、3 类可分数据。"""
    rng = np.random.default_rng(42)
    x0 = rng.standard_normal((20, 8)) * 0.5
    x1 = rng.standard_normal((20, 8)) * 0.5 + 5.0
    x2 = rng.standard_normal((20, 8)) * 0.5 + 10.0
    x = np.vstack([x0, x1, x2])
    y = np.array([0] * 20 + [1] * 20 + [2] * 20)
    return x, y


def test_runner_produces_4_results() -> None:
    """ExperimentRunner 对 2 模型 x 2 折产生 4 个 ModelResult。"""
    runner = ExperimentRunner(_make_config())
    x, y = _make_experiment_data()
    results = runner.run(x, y)
    assert len(results.results) == 4


def test_model_result_fields() -> None:
    """每个 ModelResult 含 model_name/metrics(accuracy,f1)/train_time。"""
    runner = ExperimentRunner(_make_config())
    x, y = _make_experiment_data()
    results = runner.run(x, y)
    for r in results.results:
        assert isinstance(r, ModelResult)
        assert hasattr(r, "model_name")
        assert hasattr(r, "train_time")
        assert "accuracy" in r.metrics
        assert "f1" in r.metrics


def test_generate_report_contains_required_headers(tmp_path: Path) -> None:
    """generate_report 写入含三个必需中文小节标题的 Markdown。"""
    import matplotlib

    matplotlib.use("Agg")
    runner = ExperimentRunner(_make_config())
    x, y = _make_experiment_data()
    results = runner.run(x, y)
    out = tmp_path / "report.md"
    generate_report(results, out)
    content = out.read_text(encoding="utf-8")
    assert "评估协议对比" in content
    assert "泛化性分析" in content
    assert "数据泄露讨论" in content


def test_results_save_load_roundtrip(tmp_path: Path) -> None:
    """ExperimentResults 的 JSON 保存/加载往返一致。"""
    runner = ExperimentRunner(_make_config())
    x, y = _make_experiment_data()
    results = runner.run(x, y)
    path = tmp_path / "results.json"
    results.save(path)
    loaded = ExperimentResults.load(path)
    assert len(loaded.results) == len(results.results)
    assert loaded.results[0].model_name == results.results[0].model_name
