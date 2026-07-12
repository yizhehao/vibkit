"""Tests for ``vibkit.cli`` — argument parsing, version, info, and web help.

不真正启动 Flask 服务器，只验证命令行解析与输出。版本与 help 子命令会触发
``SystemExit``（argparse 行为），用 ``try/except SystemExit`` 包裹。
"""

from __future__ import annotations

from typing import Any

import pytest

from vibkit import __version__, cli

# ---------------------------------------------------------------------------
# --version
# ---------------------------------------------------------------------------


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    """``vibkit --version`` 输出包含版本号 0.5.0。"""
    rc = _run_cli(["--version"], capsys)
    # argparse with action="store_true" doesn't sys.exit on --version itself;
    # _print_version returns from main() with rc=0.
    assert rc == 0
    out = capsys.readouterr().out
    assert __version__ in out
    assert "vibkit" in out.lower()


def test_version_flag_prints_version_string(capsys: pytest.CaptureFixture[str]) -> None:
    """``vibkit --version`` 输出字符串以 'vibkit' 开头并包含版本号。"""
    _run_cli(["--version"], capsys)
    out = capsys.readouterr().out
    # Output format: "vibkit 0.5.0"
    assert "vibkit" in out.lower()
    assert __version__ in out


# ---------------------------------------------------------------------------
# info subcommand
# ---------------------------------------------------------------------------


def test_info_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    """``vibkit info`` 输出含版本号、Python 版本与平台信息。"""
    rc = _run_cli(["info"], capsys)
    assert rc == 0
    out = capsys.readouterr().out
    assert __version__ in out
    # Python version line includes something like "3.10" / "3.11" / "3.12".
    assert "Python" in out
    assert "vibkit version" in out
    # 应包含可选依赖检查与子包列表。
    assert "data" in out
    assert "signal" in out


def test_info_subcommand_lists_optional_deps(capsys: pytest.CaptureFixture[str]) -> None:
    """``vibkit info`` 列出可选依赖检查小节。"""
    _run_cli(["info"], capsys)
    out = capsys.readouterr().out
    # Optional deps section header.
    assert "可选依赖" in out or "依赖" in out


# ---------------------------------------------------------------------------
# No args -> prints help (returns 0)
# ---------------------------------------------------------------------------


def test_no_args_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    """``vibkit`` 无参数应打印帮助并返回 0。"""
    rc = _run_cli([], capsys)
    # main() prints help and returns 0 when no subcommand is given.
    assert rc == 0
    out = capsys.readouterr().out
    assert "usage" in out.lower() or "vibkit" in out.lower()


# ---------------------------------------------------------------------------
# web --help (argparse prints help and exits with SystemExit(0))
# ---------------------------------------------------------------------------


def test_web_subcommand_help(capsys: pytest.CaptureFixture[str]) -> None:
    """``vibkit web --help`` 由 argparse 打印帮助并以 SystemExit(0) 退出。"""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["web", "--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "web" in out
    assert "--port" in out
    assert "--debug" in out


def test_top_level_help(capsys: pytest.CaptureFixture[str]) -> None:
    """``vibkit --help`` 由 argparse 打印帮助并退出。"""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "vibkit" in out.lower()
    assert "info" in out
    assert "web" in out


# ---------------------------------------------------------------------------
# build_parser
# ---------------------------------------------------------------------------


def test_build_parser_returns_argparser() -> None:
    """build_parser 返回 argparse.ArgumentParser 实例。"""
    parser = cli.build_parser()
    assert parser is not None
    assert parser.prog == "vibkit"


def test_parser_has_version_and_subcommands() -> None:
    """parser 含 --version 与 info/web 子命令。"""
    parser = cli.build_parser()
    # Parse --version without exit (action="store_true").
    args = parser.parse_args(["--version"])
    assert args.version is True
    # Parse info.
    args = parser.parse_args(["info"])
    assert args.command == "info"
    # Parse web with port.
    args = parser.parse_args(["web", "--port", "8080"])
    assert args.command == "web"
    assert args.port == 8080
    assert args.debug is None  # default None per source


# ---------------------------------------------------------------------------
# web subcommand without starting server (mock create_app.run)
# ---------------------------------------------------------------------------


def test_web_subcommand_starts_app(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``vibkit web --port 5050`` 调用 app.run；用 mock 替换避免真正监听端口。"""
    calls: dict[str, Any] = {}

    class _FakeApp:
        def run(self, **kwargs: Any) -> None:
            calls["run_kwargs"] = kwargs

    def _fake_create_app(config: Any = None) -> _FakeApp:
        calls["config"] = config
        return _FakeApp()

    # Patch create_app inside the cli module's import scope.
    import vibkit.web.app as app_module

    monkeypatch.setattr(app_module, "create_app", _fake_create_app)

    rc = cli.main(["web", "--port", "5050"])
    assert rc == 0
    assert calls["run_kwargs"]["port"] == 5050
    assert calls["run_kwargs"]["host"] == "0.0.0.0"
    # Should print startup message.
    out = capsys.readouterr().out
    assert "5050" in out


def test_web_subcommand_debug_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``vibkit web --debug`` 启用调试模式。"""
    calls: dict[str, Any] = {}

    class _FakeApp:
        def run(self, **kwargs: Any) -> None:
            calls["run_kwargs"] = kwargs

    def _fake_create_app(config: Any = None) -> _FakeApp:
        return _FakeApp()

    import vibkit.web.app as app_module

    monkeypatch.setattr(app_module, "create_app", _fake_create_app)

    rc = cli.main(["web", "--port", "6000", "--debug"])
    assert rc == 0
    assert calls["run_kwargs"]["debug"] is True
    assert calls["run_kwargs"]["port"] == 6000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> int:
    """Run cli.main(argv) and return its exit code.

    ``cli.main`` doesn't call sys.exit for ``--version`` / ``info`` / no-args
    paths, so a plain int return works. argparse help paths use SystemExit and
    are handled by the calling test with ``pytest.raises(SystemExit)``.
    """
    return cli.main(argv)
