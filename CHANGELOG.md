# Changelog

All notable changes to VibKit are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2026-07-04

### Added
- CLI 入口 (`vibkit --version` / `vibkit info` / `vibkit web`) via `vibkit.cli` 模块
- Docker 多阶段构建 (`Dockerfile`) 与 `docker-compose.yml` (Web + Jupyter)
- CI/CD 工作流升级：Python 3.10/3.11/3.12 矩阵、ruff format 检查、Codecov 覆盖率上传
- Sphinx API 文档构建与 GitHub Pages 部署工作流 (`.github/workflows/docs.yml`)
- PyPI 发布工作流 (`.github/workflows/release.yml`)，打 `v*` tag 自动发布
- 6 个示例 Notebook (`notebooks/01-06_*.ipynb`)
- `CHANGELOG.md` (本文件)
- `.pre-commit-config.yaml` (ruff + ruff-format + pre-commit-hooks)
- Issue 模板 (bug_report.md, feature_request.md) 与 PR 模板
- `predict_batch(X)` 批量预测方法到 `BaseModel` 与各 classifier
- numba JIT 可选加速 (`vibkit[speed]` extras)，懒加载，未安装时回退纯 numpy
- Web 后台异步任务 (`POST /api/diagnose_async` + `GET /api/tasks/<task_id>`)
- 通用测试 fixtures (`sample_signal`, `sample_cwru_data`, `trained_model`, `temp_dir`)
- 边界条件测试 (空/极短/全零/超长信号)
- Web API 端到端测试
- ARCHITECTURE.md 新增 ADR（架构决策记录）章节
- `docs/quickstart.md` 与 `docs/advanced.md`

### Changed
- 版本号 0.4.0 → 0.5.0
- CI 矩阵移除 Python 3.9（已声明 requires-python >= 3.10）
- pytest 默认启用覆盖率检查 (`--cov=vibkit --cov-fail-under=80`)
- `[docs]` extras 增加 `myst-parser` 与 `sphinx-autodoc-typehints`
- 新增 `[perf]` extras (`numba>=0.57`)
- 新增 `Framework :: Flask` classifier

### Removed
- Python 3.9 CI 矩阵项（实际已不支持）

## [0.4.0] - 2026-07-04

### Added
- 可解释性模块 `vibkit/interpret/`：6 个频谱可视化函数、4 个 SHAP 归因函数、3 个故障特征频率函数
- Web 诊断仪表板 `vibkit/web/`：Flask 工厂模式应用、7 个路由、Bootstrap 5 模板、DiagnosisService
- `[web]` 与 `[interpret]` 可选依赖
- `examples/04_interpretability_demo.py` 与 `examples/05_web_app_demo.py`
- `tests/test_interpret.py` 与 `tests/test_web.py`

## [0.3.0] - 2026-07-03

### Added
- 特征工程模块 `vibkit/features/`：12 时域 + 8 频域特征、特征选择
- 诊断模型模块 `vibkit/models/`：SVM/RF/KNN/XGBoost + 1D-CNN/LSTM (PyTorch 可选)
- 防数据泄露评估 `vibkit/data/splitter.py`：segment/bearing/cross_load/cross_dataset 四种划分
- 实验框架 `vibkit/experiments/`：YAML 配置驱动、多模型对比、k-fold CV、报告生成
- `examples/02_fault_diagnosis_demo.py` 与 `examples/03_experiment_runner_demo.py`

## [0.2.0] - 2026-07-02

### Added
- 数据加载模块 `vibkit/data/`：CWRU/PHM/IMS/XJTU-SY 四个数据集加载器
- 信号处理模块 `vibkit/signal/`：预处理/频域/时频/统计特征
- 工具模块 `vibkit/utils/`：配置/日志/指标
- `examples/01_signal_processing_demo.py`

## [0.1.0] - 2026-07-01

### Added
- 项目骨架：目录结构、pyproject.toml、CI 配置、README/ARCHITECTURE/CONTRIBUTING
- Apache-2.0 许可证
- BaseDataset 抽象基类
