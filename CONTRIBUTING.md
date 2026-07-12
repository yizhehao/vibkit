# 贡献指南

首先，**感谢**您考虑为 VibKit 贡献力量！无论是修复一个错别字、报告一个 Bug、补充一段文档，还是实现一个新算法，社区都因您的参与而更好。

本文档描述参与 VibKit 开发的工作流与规范。请耐心阅读后再提交 Issue 或 Pull Request。

## 目录

- [行为准则](#行为准则)
- [开发环境搭建](#开发环境搭建)
- [开发工作流](#开发工作流)
- [提交规范](#提交规范)
- [代码风格](#代码风格)
- [Pull Request 流程](#pull-request-流程)
- [报告 Bug 与功能建议](#报告-bug-与功能建议)
- [Issue 模板](#issue-模板)
- [添加新数据集或算法](#添加新数据集或算法)

## 行为准则

参与本项目的所有贡献者均应遵守 [Contributor Covenant 2.1](https://www.contributor-covenant.org/version/2/1/code_of_conduct/) 行为准则。请以礼貌、尊重、包容的方式与他人协作。我们期待一个对来自不同背景的研究者与工程师都友好的社区。

如遇不可接受的行为，请通过 GitHub Issues 或邮件联系维护者。

## 开发环境搭建

### 前置要求

- **Python ≥ 3.10**（推荐 3.10 / 3.11 / 3.12，CI 矩阵覆盖这三个版本）
- **Git** ≥ 2.20
- 操作系统：Linux / macOS / Windows 均可（CI 主线在 Linux）

### 搭建步骤

```bash
# 1. 克隆仓库（fork 后替换为自己的远程地址）
git clone https://github.com/yizhehao/vibkit.git
cd vibkit

# 2. 创建并激活虚拟环境
python -m venv .venv
source .venv/bin/activate    # Linux / macOS
# .venv\Scripts\activate     # Windows (PowerShell)

# 3. 以开发模式安装（含测试、lint 工具与 Web 仪表板）
pip install -e ".[dev,web]"

# 4. 安装小波测试所需的 PyWavelets（用于 wavelet_decompose / wavelet_packet 测试）
pip install PyWavelets

# 5. 安装 pre-commit git hooks（提交时自动运行 ruff lint + format 与基础检查）
pre-commit install

# 6. 验证安装
pytest          # 运行测试（默认启用 --cov=vibkit --cov-fail-under=80）
ruff check .    # 静态检查
ruff format --check .   # 格式检查（不修改文件）
mypy vibkit     # 类型检查（可选）
```

开发依赖（定义于 `pyproject.toml` 的 `[project.optional-dependencies]`）：

| 工具 | 用途 |
|------|------|
| `pytest>=7.0` | 单元测试框架 |
| `pytest-cov>=4.0` | 测试覆盖率采集（CI 门禁 ≥ 80%） |
| `ruff>=0.1.0` | 代码风格与静态检查（lint + format） |
| `mypy>=1.0` | 静态类型检查 |

如需使用机器学习模型、可解释性或 numba 加速进行本地测试，可附加对应 extras：`pip install -e ".[dev,web,ml,interpret,perf]"`。

## 开发工作流

VibKit 采用经典的 fork + PR 工作流：

1. **Fork** 仓库到自己的 GitHub 账号。
2. **Clone** fork 到本地。
3. **创建分支**：从最新的 `main` 切出新分支，命名见下方约定。
4. **开发**：编写代码、补充测试、更新文档。
5. **本地验证**：运行 `ruff check .` 与 `pytest` 确保通过。
6. **Commit**：按 [提交规范](#提交规范) 编写 commit message，可拆为多个原子提交。
7. **Push** 到自己的 fork。
8. **Pull Request**：向 `yizhehao/vibkit` 的 `main` 分支发起 PR，填写模板。

### 分支命名约定

- 功能：`feat/<short-description>`，如 `feat/cwru-loader`
- 修复：`fix/<short-description>`，如 `fix/envelope-spectrum-shape`
- 文档：`docs/<short-description>`，如 `docs/architecture-update`

## 提交规范

VibKit 采用 [Conventional Commits](https://www.conventionalcommits.org/) 规范，便于自动生成 changelog 与版本管理。

### Commit Message 格式

```
<type>(<scope>): <subject>

<body>
```

### Type 列表

| Type | 用途 | 示例 |
|------|------|------|
| `feat` | 新功能 | `feat(data): 实现 CWRULoader` |
| `fix` | Bug 修复 | `fix(signal): 修复 fft_spectrum 单边谱能量归一化` |
| `docs` | 文档变更 | `docs: 更新 README 路线图` |
| `style` | 代码风格（格式、空白、分号等，不影响逻辑） | `style(models): ruff format 自动格式化` |
| `refactor` | 重构（不改变行为） | `refactor(utils): 简化 Config 序列化逻辑` |
| `test` | 测试相关 | `test(signal): 为 kurtosis 添加边界测试` |
| `chore` | 构建/工具/杂项 | `chore: 升级 ruff 至 0.4.x` |
| `perf` | 性能优化 | `perf(signal): 向量化 envelope_spectrum` |
| `ci` | CI 配置 | `ci: 在测试矩阵中加入 Python 3.12` |

示例（带 scope 与 body）：

```
feat(web): add async diagnosis endpoint

新增 POST /api/diagnose_async 与 GET /api/tasks/<task_id> 异步接口，
长信号诊断任务在后台线程执行，避免阻塞 HTTP 请求。任务结果暂存于
内存 RESULTS_STORE，可通过 task_id 轮询查询状态与结果。
```

### 书写要求

- `<subject>` 使用中文或英文均可，但同一 PR 内保持一致；不超过 50 字。
- `<subject>` 使用祈使句（如「实现…」而非「实现了…」），结尾不加句号。
- `<scope>` 可选，建议为子包名（如 `data`、`signal`、`utils`）。
- `<body>` 解释「为什么」而非「做了什么」，每行不超过 100 字符。

## 代码风格

### Ruff 配置

代码风格由 `ruff` 统一管理（lint + format），配置已写入 `pyproject.toml`：

```toml
[tool.ruff]
line-length = 100
target-version = "py310"

[tool.ruff.lint]
select = ["E", "F", "W", "I", "N", "UP", "B", "C4"]
```

- **行长上限**：100 字符
- **目标版本**：Python 3.10（可使用 3.10+ 语法，如 `match-case`、`X | Y` 类型联合、参数化泛型）
- 启用规则集：pycodestyle（E/W）、pyflakes（F）、isort（I）、pep8-naming（N）、pyupgrade（UP）、bugbear（B）、comprehensions（C4）
- **格式化器**：`ruff format` 为默认格式化器，与 `ruff check` 共享配置；CI 会同时运行 `ruff check` 与 `ruff format --check` 两条命令。

本地检查：

```bash
ruff check .                # lint 检查
ruff check . --fix          # 自动修复可修复项
ruff format .               # 格式化（直接修改文件）
ruff format --check .       # 仅检查格式，不修改（CI 使用此命令）
```

### pre-commit hooks

仓库根目录提供 `.pre-commit-config.yaml`，集成 ruff（lint + format）与 pre-commit-hooks（trailing-whitespace、end-of-file-fixer、check-yaml、check-added-large-files 等）。完成 `pre-commit install` 后，每次 `git commit` 会自动在暂存区上运行这些钩子，格式问题会被自动修复并重新暂存，lint 报错则阻断提交。

如需手动运行全部钩子（含未暂存文件）：

```bash
pre-commit run --all-files
```

### 其他约定

- **导入顺序**：标准库 → 第三方库 → 本项目，组间空行，组内按字母序（由 isort 规则强制）。
- **命名**：类用 `PascalCase`，函数与变量用 `snake_case`，常量用 `UPPER_SNAKE`。
- **类型注解**：所有公共 API（`BaseDataset` 子类、`vibkit.signal` 公开函数、`vibkit.models` 的 `BaseModel` 子类、`vibkit.cli` 等）**必须**添加类型注解；私有辅助函数建议添加。
- **docstring**：公共函数与类**必须**使用 Google 风格 docstring，标注 `Args`、`Returns`、`Raises` 段落，必要时附 `Example` 与参考文献。

## Pull Request 流程

### 提交前自检清单

- [ ] 分支基于最新 `main`，已解决冲突。
- [ ] 代码通过 `ruff check .` 与 `ruff format --check .`（或本地 `ruff format .` 后再提交）。
- [ ] 测试通过 `pytest tests/`（默认启用 `--cov=vibkit --cov-fail-under=80`，覆盖率不得低于 80%）。
- [ ] 新增功能有对应测试，且覆盖核心路径与边界条件（空/极短/全零/超长信号等）。
- [ ] 文档已更新（如适用）：`README.md`、`docs/`、docstring 与 `ARCHITECTURE.md`。
- [ ] `CHANGELOG.md` 已更新（在 `[Unreleased]` 下补充 `Added` / `Changed` / `Fixed` / `Removed` 条目）。
- [ ] commit message 遵循 [Conventional Commits](#提交规范)（`feat` / `fix` / `docs` / `style` / `refactor` / `test` / `chore` / `perf` / `ci`）。

### PR 描述

请在 PR 描述中说明：

1. **动机**：解决了什么问题 / 实现了什么功能，关联 Issue 编号（如 `Closes #12`）。
2. **方案**：简要说明实现思路与关键设计选择。
3. **测试**：补充了哪些测试，如何验证。
4. **破坏性变更**：如有 API 不兼容变更需显式标注。

### 审核标准

维护者会按以下维度审核：

1. **正确性**：实现是否符合预期，数值结果是否准确。
2. **测试**：是否覆盖核心路径与边界条件，覆盖率不显著下降。
3. **风格**：符合 ruff 规则与命名约定。
4. **文档**：docstring 与相关文档同步更新。
5. **API 一致性**：新增函数的签名、返回类型与既有模块保持一致。
6. **CI 绿色**：所有 CI 检查通过。

### 审核周期

- 维护者将在 5 个工作日内给出首次反馈。
- 大型 PR（新数据集、新模块）可能需要多轮讨论，建议先开 Issue 讨论方案再实现。
- 通过后由维护者合入 `main`。

## 报告 Bug 与功能建议

请通过 [GitHub Issues](https://github.com/yizhehao/vibkit/issues) 提交。提交前请：

1. **搜索已有 Issue**：避免重复。
2. **使用模板**：Bug 报告请包含以下信息：
   - VibKit 版本与 Python 版本、操作系统。
   - 复现步骤（最小可复现示例最佳）。
   - 期望行为与实际行为。
   - 相关日志或错误堆栈。
3. **功能建议**：说明使用场景、期望的 API 形态，如有同类工具的参考请一并附上。

## Issue 模板

仓库在 `.github/ISSUE_TEMPLATE/` 下提供两个标准 Issue 模板，GitHub 在新建 Issue 时会自动展示供选择：

- **`bug_report.md`**：Bug 报告模板，预填 VibKit 版本、Python 版本、操作系统、复现步骤、期望行为、实际行为、日志/堆栈等字段，确保 Bug 报告信息完整、便于维护者快速定位问题。
- **`feature_request.md`**：功能建议模板，预填使用场景、期望 API 形态、替代方案、参考工具等字段，帮助维护者理解需求动机与设计取向。

请优先使用模板提交 Issue；如属一般讨论或疑问，可直接在 Discussions（如已开启）或 Issues 中以空白模板发起。维护者在收到 Issue 后会按严重程度与影响范围排期回复。

## 添加新数据集或算法

VibKit 高度重视可扩展性。如需添加新数据集或信号处理算法，请参考 [ARCHITECTURE.md](ARCHITECTURE.md) 中的「扩展点说明」章节，其中详细列出了：

- 添加新数据集：继承 `BaseDataset`、实现抽象方法、补充测试与文档的完整步骤。
- 添加新信号处理方法：模块归属、函数签名约定、docstring 与测试要求。
- 添加新诊断模型：等待 v0.5 路线图落地后的 `BaseModel` 接口约定。

通用建议：

- **先开 Issue 讨论**：实现前先开 Issue 描述意图，避免与已有工作重复或方向偏离。
- **小步快走**：将大型贡献拆分为多个可独立 review 的小 PR。
- **保持兼容**：不破坏既有 API；如必须变更，需在 PR 中显式说明并提供迁移指引。

---

再次感谢您的贡献！如有任何疑问，欢迎在 Issues 中提出。
