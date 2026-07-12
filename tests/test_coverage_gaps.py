"""Targeted tests for low-coverage modules to push coverage ≥80%.

Covers:
- ``vibkit.web.__init__`` lazy ``__getattr__`` (create_app / DiagnosisService /
  AttributeError).
- ``vibkit.web.__main__`` module-level imports and ``__main__`` entry point.
- ``vibkit.web.diagnose`` trained-model diagnose path and MAT file loading.
- ``vibkit.features.freq_features`` alias functions (fc / vf / rvf /
  frequency_variance).
- ``vibkit.utils.metrics`` micro averaging mode and edge cases.
- ``vibkit.data.splitter`` validation error paths and default test_bearings.
- ``vibkit.experiments.runner`` bearing / cross_load / cross_dataset split
  modes, YAML loading, save_results, generate_report, exception handler.
- ``vibkit.experiments.cross_analysis`` helper functions and empty-data
  plotting branch.
- ``vibkit.interpret.shap_explainer`` helper predicates (_is_tree_model /
  _is_torch_model) which do not require shap.
- ``vibkit.cli`` web ImportError path and ``__main__`` entry.
- ``vibkit.models`` lazy ``__getattr__`` and XGBoost / CNN / LSTM
  ImportError paths.
- ``vibkit.models.traditional`` RF / KNN ``get_params`` and XGBoostClassifier
  ImportError.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# vibkit.web.__init__ — lazy __getattr__
# ---------------------------------------------------------------------------


def test_web_lazy_create_app() -> None:
    """``vibkit.web.create_app`` 通过 __getattr__ 懒加载返回可调用对象。"""
    import vibkit.web as web_pkg

    attr = web_pkg.create_app
    assert callable(attr)


def test_web_lazy_diagnosis_service() -> None:
    """``vibkit.web.DiagnosisService`` 通过 __getattr__ 懒加载返回类。"""
    import vibkit.web as web_pkg

    attr = web_pkg.DiagnosisService
    assert callable(attr)


def test_web_getattr_unknown_raises() -> None:
    """访问 ``vibkit.web`` 不存在的属性应抛出 AttributeError。"""
    import vibkit.web as web_pkg

    with pytest.raises(AttributeError):
        _ = web_pkg.does_not_exist  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# vibkit.web.__main__ — module import + __main__ entry
# ---------------------------------------------------------------------------


def test_web_main_module_imports() -> None:
    """导入 ``vibkit.web.__main__`` 应不抛异常并暴露模块级对象。"""
    import importlib

    mod = importlib.import_module("vibkit.web.__main__")
    assert mod is not None
    # The module should have imported os and create_app at module level.
    assert hasattr(mod, "os")
    assert hasattr(mod, "create_app")


def test_web_main_entry_point_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``python -m vibkit.web`` 在 __main__ 下调用 app.run（mock 避免真实端口）。"""
    import runpy

    import vibkit.web.app as app_module

    run_kwargs: dict[str, Any] = {}

    class _FakeApp:
        def run(self, **kwargs: Any) -> None:
            run_kwargs.update(kwargs)

    monkeypatch.setattr(app_module, "create_app", lambda config=None: _FakeApp())
    # Force re-execution of __main__.py by removing it from the module cache.
    monkeypatch.delitem(sys.modules, "vibkit.web.__main__", raising=False)

    runpy.run_module("vibkit.web", run_name="__main__", alter_sys=False)

    out = capsys.readouterr().out
    assert "VibKit" in out or "vibkit" in out.lower()
    assert run_kwargs.get("host") == "0.0.0.0"
    assert run_kwargs.get("port") == 5000


# ---------------------------------------------------------------------------
# vibkit.web.diagnose — trained-model diagnose path + MAT loading
# ---------------------------------------------------------------------------


def test_diagnose_with_trained_model() -> None:
    """DiagnosisService 携带已训练模型时走 model.predict 路径。"""
    from vibkit.features import extract_all_features
    from vibkit.models import get_model
    from vibkit.web.diagnose import DiagnosisService

    np.random.seed(42)
    fs = 12000.0
    # Build training data from extract_all_features output (20 features).
    train_signals = [
        np.sin(2 * np.pi * 50 * np.arange(2048) / fs) + 0.1 * np.random.randn(2048)
        for _ in range(15)
    ]
    X_train = np.array(  # noqa: N806
        [list(extract_all_features(s, fs).values()) for s in train_signals]
    )
    y_train = np.array([0] * 5 + [1] * 5 + [2] * 5)
    model = get_model("svm", kernel="rbf", C=1.0)
    model.train(X_train, y_train)

    signal = np.sin(2 * np.pi * 50 * np.arange(2048) / fs) + 0.1 * np.random.randn(2048)
    service = DiagnosisService(model_name="svm", model=model)
    result = service.diagnose(signal, fs=fs)
    assert "fault_type" in result
    assert "confidence" in result
    assert result["model_name"] == "svm"
    assert len(result["figures"]) == 3
    assert "feature_importance" in result


def test_diagnose_with_trained_model_no_proba() -> None:
    """已训练模型无 predict_proba 时 confidence 应为 1.0，model_name 为默认值。"""
    from vibkit.web.diagnose import DiagnosisService

    class _NoProbaModel:
        """Minimal model stub without predict_proba."""

        def predict(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
            return np.array([0])

    np.random.seed(0)
    signal = np.random.randn(2048) * 0.5
    # model_name defaults to "svm"; used_model = resolved_name = "svm".
    service = DiagnosisService(model=_NoProbaModel())
    result = service.diagnose(signal, fs=12000.0)
    assert result["confidence"] == 1.0
    assert result["model_name"] == "svm"


def test_load_signal_file_mat(tmp_path: Path) -> None:
    """load_signal_file 对 .mat 文件应返回信号数组与采样率。"""
    from scipy.io import savemat

    from vibkit.web.diagnose import load_signal_file

    np.random.seed(1)
    sig = np.random.randn(512).astype(np.float64)
    mat_path = tmp_path / "signal.mat"
    savemat(str(mat_path), {"data": sig, "fs": np.array([12000.0])})
    out, fs = load_signal_file(str(mat_path))
    assert out.shape == (512,)
    assert fs == 12000.0


def test_load_signal_file_mat_with_de_time_key(tmp_path: Path) -> None:
    """load_signal_file 对含 DE_time 键的 .mat 文件应正确提取。"""
    from scipy.io import savemat

    from vibkit.web.diagnose import load_signal_file

    np.random.seed(2)
    sig = np.random.randn(256).astype(np.float64)
    mat_path = tmp_path / "de_time.mat"
    savemat(str(mat_path), {"DE_time": sig})
    out, fs = load_signal_file(str(mat_path))
    assert out.shape == (256,)
    assert fs == 12000.0  # default when no fs key


def test_load_signal_file_mat_no_signal_key_raises(tmp_path: Path) -> None:
    """load_signal_file 对无信号键的 .mat 文件应抛出 ValueError。"""
    from scipy.io import savemat

    from vibkit.web.diagnose import load_signal_file

    mat_path = tmp_path / "empty.mat"
    savemat(str(mat_path), {"unrelated": np.array([1, 2, 3])})
    with pytest.raises(ValueError, match="No signal variable"):
        load_signal_file(str(mat_path))


def test_load_signal_file_mat_empty_csv_raises(tmp_path: Path) -> None:
    """load_signal_file 对空 CSV（仅注释无数据行）应抛出 ValueError。"""
    from vibkit.web.diagnose import load_signal_file

    csv_path = tmp_path / "only_comments.csv"
    csv_path.write_text("# fs=12000\n# just a comment\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_signal_file(str(csv_path))


# ---------------------------------------------------------------------------
# vibkit.features.freq_features — alias functions
# ---------------------------------------------------------------------------


def test_freq_features_aliases_match_canonical() -> None:
    """fc / vf / rmsf / rvf / frequency_variance 返回值与标准函数一致。"""
    from vibkit.features.freq_features import (
        fc,
        frequency_center,
        frequency_variance,
        msf,
        rms_frequency,
        rmsf,
        rvf,
        vf,
    )

    np.random.seed(42)
    fs = 12000.0
    t = np.arange(2048) / fs
    sig = np.sin(2 * np.pi * 60 * t) + 0.1 * np.random.randn(2048)

    assert fc(sig, fs) == pytest.approx(frequency_center(sig, fs))
    assert vf(sig, fs) == pytest.approx(frequency_variance(sig, fs))
    assert rmsf(sig, fs) == pytest.approx(rms_frequency(sig, fs))
    # rvf = sqrt(max(vf, 0))
    assert rvf(sig, fs) == pytest.approx(np.sqrt(max(frequency_variance(sig, fs), 0.0)))
    # frequency_variance = msf - fc^2
    expected_vf = msf(sig, fs) - frequency_center(sig, fs) ** 2
    assert frequency_variance(sig, fs) == pytest.approx(expected_vf)


# ---------------------------------------------------------------------------
# vibkit.utils.metrics — micro averaging + edge cases
# ---------------------------------------------------------------------------


def test_precision_recall_f1_micro() -> None:
    """micro 模式应返回 (precision, recall, f1) 三元组，且对完美预测 = (1,1,1)。"""
    from vibkit.utils.metrics import precision_recall_f1

    y_true = [0, 1, 2, 0, 1]
    y_pred = [0, 1, 2, 0, 1]
    p, r, f1 = precision_recall_f1(y_true, y_pred, average="micro")
    assert p == pytest.approx(1.0)
    assert r == pytest.approx(1.0)
    assert f1 == pytest.approx(1.0)


def test_precision_recall_f1_micro_partial() -> None:
    """micro 模式对部分正确预测应返回介于 0 和 1 之间的值。"""
    from vibkit.utils.metrics import precision_recall_f1

    y_true = [0, 1, 2, 0, 1]
    y_pred = [0, 1, 1, 0, 2]
    p, r, f1 = precision_recall_f1(y_true, y_pred, average="micro")
    assert 0.0 <= p <= 1.0
    assert 0.0 <= r <= 1.0
    assert 0.0 <= f1 <= 1.0
    # micro precision == recall == accuracy for multiclass (sum of diagonal / total).
    assert p == pytest.approx(3 / 5)


def test_precision_recall_f1_macro_empty_labels() -> None:
    """macro 模式在无标签匹配时应返回 (0, 0, 0)。"""
    from vibkit.utils.metrics import precision_recall_f1

    # No matching labels at all → precisions list is non-empty but all zeros.
    p, r, f1 = precision_recall_f1([0, 0, 0], [1, 1, 1], average="macro")
    assert p == 0.0
    assert r == 0.0
    assert f1 == 0.0


def test_precision_recall_f1_unsupported_average_raises() -> None:
    """不支持的 average 模式应抛出 ValueError。"""
    from vibkit.utils.metrics import precision_recall_f1

    with pytest.raises(ValueError, match="Unsupported average mode"):
        precision_recall_f1([0, 1], [0, 1], average="weighted")  # type: ignore[arg-type]


def test_confusion_matrix_with_explicit_labels() -> None:
    """confusion_matrix 使用显式 labels 参数时应按指定顺序构造矩阵。"""
    from vibkit.utils.metrics import confusion_matrix

    cm = confusion_matrix([0, 1, 2], [0, 1, 2], labels=[2, 1, 0])
    assert cm.shape == (3, 3)
    # labels=[2,1,0] → diagonal should be [1,1,1] in that order.
    assert cm[0, 0] == 1  # label 2
    assert cm[1, 1] == 1  # label 1
    assert cm[2, 2] == 1  # label 0


def test_classification_report_with_explicit_labels() -> None:
    """classification_report 使用显式 labels 参数时应返回含指定标签的字符串。"""
    from vibkit.utils.metrics import classification_report

    report = classification_report([0, 1, 2], [0, 1, 2], labels=[0, 1, 2])
    assert "0" in report
    assert "1" in report
    assert "2" in report
    assert "accuracy" in report


# ---------------------------------------------------------------------------
# vibkit.data.splitter — validation error paths
# ---------------------------------------------------------------------------


def test_bearing_split_default_test_bearings() -> None:
    """bearing_split 在 test_bearings=None 时自动取 ~30% 轴承作为测试集。"""
    from vibkit.data.splitter import bearing_split

    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 4))
    y = rng.integers(0, 3, size=100)
    bearing_ids = np.repeat(np.arange(10), 10)  # 10 bearings, 10 samples each
    result = bearing_split(x, y, bearing_ids)
    assert result.metadata["mode"] == "bearing"
    # ~30% of 10 bearings = 3 in test set.
    assert len(result.metadata["test_bearings"]) == 3
    assert len(result.metadata["train_bearings"]) == 7
    # Disjoint.
    train_set = set(result.metadata["train_bearings"])
    test_set = set(result.metadata["test_bearings"])
    assert train_set.isdisjoint(test_set)


def test_bearing_split_invalid_test_bearings_raises() -> None:
    """test_bearings 含不存在 ID 时应抛出 ValueError。"""
    from vibkit.data.splitter import bearing_split

    rng = np.random.default_rng(0)
    x = rng.standard_normal((20, 4))
    y = rng.integers(0, 2, size=20)
    bearing_ids = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3] * 2)
    with pytest.raises(ValueError, match="not in bearing_ids"):
        bearing_split(x, y, bearing_ids, test_bearings=[99])


def test_bearing_split_all_in_test_raises() -> None:
    """所有轴承都在测试集时（训练集为空）应抛出 ValueError。"""
    from vibkit.data.splitter import bearing_split

    rng = np.random.default_rng(0)
    x = rng.standard_normal((10, 4))
    y = rng.integers(0, 2, size=10)
    bearing_ids = np.array([0, 1, 2, 3, 4] * 2)
    with pytest.raises(ValueError, match="empty train or test"):
        bearing_split(x, y, bearing_ids, test_bearings=[0, 1, 2, 3, 4])


def test_cross_load_split_empty_loads_raises() -> None:
    """cross_load_split 传入空 train_loads 或 test_loads 时应抛出 ValueError。"""
    from vibkit.data.splitter import cross_load_split

    rng = np.random.default_rng(0)
    x = rng.standard_normal((10, 4))
    y = rng.integers(0, 2, size=10)
    load_ids = np.array([0] * 5 + [1] * 5)
    with pytest.raises(ValueError, match="must be non-empty"):
        cross_load_split(x, y, load_ids, train_loads=[], test_loads=[1])
    with pytest.raises(ValueError, match="must be non-empty"):
        cross_load_split(x, y, load_ids, train_loads=[0], test_loads=[])


def test_cross_load_split_invalid_load_id_raises() -> None:
    """cross_load_split 传入不存在的 load ID 时应抛出 ValueError。"""
    from vibkit.data.splitter import cross_load_split

    rng = np.random.default_rng(0)
    x = rng.standard_normal((10, 4))
    y = rng.integers(0, 2, size=10)
    load_ids = np.array([0] * 5 + [1] * 5)
    with pytest.raises(ValueError, match="not in load_ids"):
        cross_load_split(x, y, load_ids, train_loads=[99], test_loads=[1])


# ---------------------------------------------------------------------------
# vibkit.experiments.runner — split modes + helpers
# ---------------------------------------------------------------------------


def _make_runner_config(modes: list[str]) -> dict[str, Any]:
    """构建含指定 split_modes 的实验配置。"""
    return {
        "experiment": {"split_modes": modes, "cv_folds": 1, "random_seed": 42},
        "models": [{"name": "svm", "params": {"kernel": "rbf", "C": 1.0}}],
    }


def _make_runner_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """生成 4 轴承 × 3 工况的分类数据。"""
    rng = np.random.default_rng(42)
    x = rng.standard_normal((60, 6))
    y = rng.integers(0, 3, size=60)
    bearing_ids = np.repeat(np.arange(4), 15)
    load_ids = np.repeat(np.arange(3), 20)
    return x, y, bearing_ids, load_ids


def test_runner_bearing_split_mode() -> None:
    """ExperimentRunner 在 bearing 模式下应使用 bearing_split 划分。"""
    from vibkit.experiments.runner import ExperimentRunner

    runner = ExperimentRunner(_make_runner_config(["bearing"]))
    x, y, bearing_ids, _ = _make_runner_data()
    results = runner.run(x, y, bearing_ids=bearing_ids)
    assert len(results.results) == 1
    assert results.results[0].split_mode == "bearing"


def test_runner_cross_load_split_mode() -> None:
    """ExperimentRunner 在 cross_load 模式下应使用 cross_load_split 划分。"""
    from vibkit.experiments.runner import ExperimentRunner

    runner = ExperimentRunner(_make_runner_config(["cross_load"]))
    x, y, _, load_ids = _make_runner_data()
    results = runner.run(x, y, load_ids=load_ids)
    assert len(results.results) == 1
    assert results.results[0].split_mode == "cross_load"


def test_runner_cross_dataset_split_mode() -> None:
    """ExperimentRunner 在 cross_dataset 模式下应使用 cross_dataset_split。"""
    from vibkit.experiments.runner import ExperimentRunner

    runner = ExperimentRunner(_make_runner_config(["cross_dataset"]))
    x, y, _, _ = _make_runner_data()
    x_target = x[:20].copy()
    y_target = y[:20].copy()
    results = runner.run(x, y, X_target=x_target, y_target=y_target)
    assert len(results.results) == 1
    assert results.results[0].split_mode == "cross_dataset"


def test_runner_unknown_split_mode_skips() -> None:
    """ExperimentRunner 对未知 split_mode 应跳过（不产生结果）。"""
    from vibkit.experiments.runner import ExperimentRunner

    runner = ExperimentRunner(_make_runner_config(["unknown_mode"]))
    x, y, _, _ = _make_runner_data()
    results = runner.run(x, y)
    assert len(results.results) == 0


def test_runner_bearing_without_ids_falls_back() -> None:
    """bearing 模式但未传 bearing_ids 时应回退到 segment_split。"""
    from vibkit.experiments.runner import ExperimentRunner

    runner = ExperimentRunner(_make_runner_config(["bearing"]))
    x, y, _, _ = _make_runner_data()
    results = runner.run(x, y, bearing_ids=None)
    assert len(results.results) == 1
    assert results.results[0].split_mode == "bearing"


def test_runner_cross_load_without_ids_skips() -> None:
    """cross_load 模式但未传 load_ids 时应跳过。"""
    from vibkit.experiments.runner import ExperimentRunner

    runner = ExperimentRunner(_make_runner_config(["cross_load"]))
    x, y, _, _ = _make_runner_data()
    results = runner.run(x, y, load_ids=None)
    assert len(results.results) == 0


def test_runner_cross_dataset_without_target_skips() -> None:
    """cross_dataset 模式但未传 X_target 时应跳过。"""
    from vibkit.experiments.runner import ExperimentRunner

    runner = ExperimentRunner(_make_runner_config(["cross_dataset"]))
    x, y, _, _ = _make_runner_data()
    results = runner.run(x, y)
    assert len(results.results) == 0


def test_runner_exception_handler_logs_error() -> None:
    """模型加载失败时 ExperimentRunner 应捕获异常并跳过（不崩溃）。"""
    from vibkit.experiments.runner import ExperimentRunner

    config = {
        "experiment": {"split_modes": ["segment"], "cv_folds": 1, "random_seed": 42},
        "models": [{"name": "nonexistent_model", "params": {}}],
    }
    runner = ExperimentRunner(config)
    x, y, _, _ = _make_runner_data()
    results = runner.run(x, y)
    # The invalid model causes an exception which is caught → 0 results.
    assert len(results.results) == 0


def test_runner_from_yaml(tmp_path: Path) -> None:
    """ExperimentRunner.from_yaml 从 YAML 文件加载配置。"""
    import yaml as yaml_module

    from vibkit.experiments.runner import ExperimentRunner

    config = _make_runner_config(["segment"])
    yaml_path = tmp_path / "config.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml_module.safe_dump(config, f)
    runner = ExperimentRunner.from_yaml(yaml_path)
    assert "experiment" in runner.config
    x, y, _, _ = _make_runner_data()
    results = runner.run(x, y)
    assert len(results.results) == 1


def test_runner_save_results(tmp_path: Path) -> None:
    """save_results 将结果写入 JSON 文件。"""
    from vibkit.experiments.runner import ExperimentRunner

    runner = ExperimentRunner(_make_runner_config(["segment"]))
    x, y, _, _ = _make_runner_data()
    runner.run(x, y)
    out_path = tmp_path / "results.json"
    runner.save_results(out_path)
    assert out_path.exists()
    assert out_path.read_text(encoding="utf-8").startswith("{")


def test_runner_generate_report(tmp_path: Path) -> None:
    """generate_report 生成 Markdown 报告文件。"""
    from vibkit.experiments.runner import ExperimentRunner

    runner = ExperimentRunner(_make_runner_config(["segment"]))
    x, y, _, _ = _make_runner_data()
    runner.run(x, y)
    out_path = tmp_path / "report.md"
    content = runner.generate_report(out_path)
    assert "VibKit Experiment Report" in content
    assert out_path.exists()


# ---------------------------------------------------------------------------
# vibkit.experiments.cross_analysis — helpers + empty-data branch
# ---------------------------------------------------------------------------


def test_filter_results_and_mean_accuracy() -> None:
    """_filter_results 按 split_mode 过滤；_mean_accuracy 对空列表返回 0.0。"""
    from vibkit.experiments.cross_analysis import _filter_results, _mean_accuracy
    from vibkit.experiments.runner import ModelResult

    results = [
        ModelResult(
            model_name="svm",
            split_mode="segment",
            fold=0,
            metrics={"accuracy": 0.9},
            train_time=0.1,
        ),
        ModelResult(
            model_name="svm",
            split_mode="bearing",
            fold=0,
            metrics={"accuracy": 0.8},
            train_time=0.2,
        ),
    ]
    filtered = _filter_results(results, "segment")
    assert len(filtered) == 1
    assert _mean_accuracy(filtered) == pytest.approx(0.9)
    # Empty list → 0.0.
    assert _mean_accuracy([]) == 0.0


def test_analyze_dataset_transfer_with_data() -> None:
    """analyze_dataset_transfer 对含 cross_dataset 结果的列表返回 per-model 准确率。"""
    from vibkit.experiments.cross_analysis import analyze_dataset_transfer
    from vibkit.experiments.runner import ModelResult

    results = [
        ModelResult(
            model_name="svm",
            split_mode="cross_dataset",
            fold=0,
            metrics={"accuracy": 0.85},
            train_time=0.1,
        ),
        ModelResult(
            model_name="rf",
            split_mode="cross_dataset",
            fold=0,
            metrics={"accuracy": 0.75},
            train_time=0.2,
        ),
    ]
    analysis = analyze_dataset_transfer(results)
    assert "by_model" in analysis
    assert analysis["by_model"]["svm"] == pytest.approx(0.85)
    assert analysis["by_model"]["rf"] == pytest.approx(0.75)


def test_analyze_load_transfer_cross_load_branch() -> None:
    """analyze_load_transfer 对含 cross_load 结果的列表计算泛化差距。"""
    from vibkit.experiments.cross_analysis import analyze_load_transfer
    from vibkit.experiments.runner import ModelResult

    results = [
        ModelResult(
            model_name="svm",
            split_mode="segment",
            fold=0,
            metrics={"accuracy": 0.95},
            train_time=0.1,
        ),
        ModelResult(
            model_name="svm",
            split_mode="cross_load",
            fold=0,
            metrics={"accuracy": 0.70},
            train_time=0.1,
        ),
    ]
    analysis = analyze_load_transfer(results)
    svm_info = analysis["by_model"]["svm"]
    assert svm_info["segment_accuracy"] == pytest.approx(0.95)
    assert svm_info["cross_load_accuracy"] == pytest.approx(0.70)
    assert svm_info["generalization_gap"] == pytest.approx(0.25)


def test_plot_generalization_gap_empty_writes_figure(tmp_path: Path) -> None:
    """plot_generalization_gap 对空数据应写入占位 PNG 图片。"""
    from vibkit.experiments.cross_analysis import plot_generalization_gap

    out = tmp_path / "gap_empty.png"
    plot_generalization_gap([], out)
    assert out.exists()
    assert out.stat().st_size > 0
    plt.close("all")


def test_plot_generalization_gap_with_data(tmp_path: Path) -> None:
    """plot_generalization_gap 对含数据的结果应写入 PNG 图片。"""
    from vibkit.experiments.cross_analysis import plot_generalization_gap
    from vibkit.experiments.runner import ModelResult

    results = [
        ModelResult(
            model_name="svm",
            split_mode="segment",
            fold=0,
            metrics={"accuracy": 0.9},
            train_time=0.1,
        ),
        ModelResult(
            model_name="svm",
            split_mode="cross_load",
            fold=0,
            metrics={"accuracy": 0.6},
            train_time=0.1,
        ),
    ]
    out = tmp_path / "gap_with_data.png"
    plot_generalization_gap(results, out)
    assert out.exists()
    assert out.stat().st_size > 0
    plt.close("all")


# ---------------------------------------------------------------------------
# vibkit.interpret.shap_explainer — helper predicates (no shap needed)
# ---------------------------------------------------------------------------


def test_is_tree_model_with_feature_importances() -> None:
    """_is_tree_model 对含 feature_importances_ 的对象返回 True。"""
    from vibkit.interpret.shap_explainer import _is_tree_model

    class _TreeLike:
        feature_importances_ = np.array([0.1, 0.9])

    assert _is_tree_model(_TreeLike()) is True


def test_is_tree_model_with_wrapped_inner() -> None:
    """_is_tree_model 对包装了含 feature_importances_ 内部模型的对象返回 True。"""
    from vibkit.interpret.shap_explainer import _is_tree_model

    class _Inner:
        feature_importances_ = np.array([0.5, 0.5])

    class _Wrapper:
        def __init__(self) -> None:
            self.model = _Inner()

    assert _is_tree_model(_Wrapper()) is True


def test_is_tree_model_plain_object_returns_false() -> None:
    """_is_tree_model 对普通对象返回 False。"""
    from vibkit.interpret.shap_explainer import _is_tree_model

    class _Plain:
        pass

    assert _is_tree_model(_Plain()) is False


def test_is_torch_model_with_parameters_method() -> None:
    """_is_torch_model 对含 parameters 方法的对象返回 True。"""
    from vibkit.interpret.shap_explainer import _is_torch_model

    class _TorchLike:
        def parameters(self):
            return iter([])

    assert _is_torch_model(_TorchLike()) is True


def test_is_torch_model_plain_object_returns_false() -> None:
    """_is_torch_model 对普通对象返回 False（torch 未安装时）。"""
    from vibkit.interpret.shap_explainer import _is_torch_model

    class _Plain:
        pass

    assert _is_torch_model(_Plain()) is False


def test_require_shap_raises_when_missing() -> None:
    """_require_shap 在 shap 未安装时抛出 ImportError。"""
    from vibkit.interpret import shap_explainer

    if shap_explainer._HAS_SHAP:
        pytest.skip("shap is installed; cannot test missing-shap path")
    with pytest.raises(ImportError, match=r"vibkit\[interpret\]"):
        shap_explainer._require_shap()


# ---------------------------------------------------------------------------
# vibkit.cli — web ImportError path + __main__ entry
# ---------------------------------------------------------------------------


def test_cli_web_import_error_returns_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``vibkit web`` 在 create_app 不可导入时应返回 1 并打印错误。"""
    # Force the import inside _run_web to fail.
    import builtins

    from vibkit import cli

    real_import = builtins.__import__

    def _fail_flask_import(name: str, *args: Any, **kwargs: Any):
        if "vibkit.web.app" in name:
            raise ImportError("No module named 'flask' (simulated)")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fail_flask_import)
    rc = cli.main(["web", "--port", "7000"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "错误" in err or "vibkit[web]" in err or "flask" in err.lower()


def test_cli_main_entry_calls_sys_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``python -m vibkit.cli`` 在 __main__ 下调用 sys.exit(main())。"""
    import runpy

    # Mock create_app to avoid starting a real server (in case --version isn't
    # the default). We run with --version which returns 0 before any web start.
    rc_holder: dict[str, Any] = {}
    monkeypatch.setattr(sys, "exit", lambda code=0: rc_holder.__setitem__("code", code))
    # Remove cached cli module so runpy re-executes __main__ block.
    monkeypatch.delitem(sys.modules, "vibkit.cli", raising=False)
    runpy.run_module("vibkit.cli", run_name="__main__", alter_sys=False)
    assert rc_holder.get("code") == 0


# ---------------------------------------------------------------------------
# vibkit.models — lazy __getattr__ + ImportError paths
# ---------------------------------------------------------------------------


def test_models_lazy_xgboost_class() -> None:
    """``vibkit.models.XGBoostClassifier`` 通过 __getattr__ 返回类对象。"""
    import vibkit.models as models_pkg

    cls = models_pkg.XGBoostClassifier
    assert cls is not None
    assert callable(cls)


def test_models_lazy_cnn_class() -> None:
    """``vibkit.models.CNNClassifier`` 通过 __getattr__ 返回类对象。"""
    import vibkit.models as models_pkg

    cls = models_pkg.CNNClassifier
    assert cls is not None
    assert callable(cls)


def test_models_lazy_lstm_class() -> None:
    """``vibkit.models.LSTMClassifier`` 通过 __getattr__ 返回类对象。"""
    import vibkit.models as models_pkg

    cls = models_pkg.LSTMClassifier
    assert cls is not None
    assert callable(cls)


def test_models_getattr_unknown_raises() -> None:
    """访问 ``vibkit.models`` 不存在的属性应抛出 AttributeError。"""
    import vibkit.models as models_pkg

    with pytest.raises(AttributeError):
        _ = models_pkg.nonexistent_model  # type: ignore[attr-defined]


def test_xgboost_classifier_init_raises_without_xgboost() -> None:
    """XGBoostClassifier 在 xgboost 未安装时实例化应抛出 ImportError。"""
    from vibkit.models.traditional import XGBoostClassifier

    with pytest.raises(ImportError, match="xgboost"):
        XGBoostClassifier()


def test_cnn_classifier_init_raises_without_torch() -> None:
    """CNNClassifier 在 torch 未安装时实例化应抛出 ImportError。"""
    from vibkit.models.cnn import CNNClassifier

    with pytest.raises(ImportError, match="PyTorch"):
        CNNClassifier()


def test_lstm_classifier_init_raises_without_torch() -> None:
    """LSTMClassifier 在 torch 未安装时实例化应抛出 ImportError。"""
    from vibkit.models.lstm import LSTMClassifier

    with pytest.raises(ImportError, match="PyTorch"):
        LSTMClassifier()


def test_rf_get_params() -> None:
    """RFClassifier.get_params 返回含 n_estimators 的参数 dict。"""
    from vibkit.models import RFClassifier

    model = RFClassifier(n_estimators=15, max_depth=5)
    params = model.get_params()
    assert params["n_estimators"] == 15
    assert params["max_depth"] == 5


def test_knn_get_params() -> None:
    """KNNClassifier.get_params 返回含 n_neighbors 的参数 dict。"""
    from vibkit.models import KNNClassifier

    model = KNNClassifier(n_neighbors=7)
    params = model.get_params()
    assert params["n_neighbors"] == 7


def test_get_model_xgboost_raises_without_xgboost() -> None:
    """get_model('xgboost') 在 xgboost 未安装时应抛出 ImportError。"""
    from vibkit.models import get_model

    with pytest.raises(ImportError, match="xgboost"):
        get_model("xgboost")
