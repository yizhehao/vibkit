"""VibKit command-line interface.

Provides ``vibkit --version``, ``vibkit info``, and ``vibkit web`` subcommands.
"""

from __future__ import annotations

import argparse
import importlib.util
import platform
import sys
from collections.abc import Sequence


def _print_version() -> None:
    """Print the VibKit version string."""
    from vibkit import __version__

    print(f"vibkit {__version__}")


def _print_info() -> None:
    """Print environment and dependency info."""
    from vibkit import __version__

    print("VibKit 环境信息")
    print("=" * 50)
    print(f"  vibkit version : {__version__}")
    print(f"  Python version : {sys.version.split()[0]}")
    print(f"  Platform       : {platform.platform()}")
    print(f"  Implementation : {platform.python_implementation()}")
    print()
    print("已安装的可选依赖:")
    optional_deps = {
        "flask": "web (Web 仪表板)",
        "shap": "interpret (SHAP 可解释性)",
        "torch": "ml (CNN/LSTM 深度学习模型)",
        "xgboost": "ml (XGBoost 分类器)",
        "numba": "perf (JIT 性能加速)",
        "pywt": "PyWavelets (小波变换)",
        "sphinx": "docs (API 文档构建)",
    }
    any_installed = False
    for pkg, desc in optional_deps.items():
        if importlib.util.find_spec(pkg) is not None:
            print(f"  [OK]   {pkg:<10} - {desc}")
            any_installed = True
    if not any_installed:
        print("  (无可选依赖已安装)")
    print()
    print("可用子包:")
    # Import all subpackages to confirm they load.
    import vibkit  # noqa: F401

    print("  data, sigproc, features, models, interpret, experiments, web, utils")


def _run_web(args: argparse.Namespace) -> int:
    """Start the Flask web dashboard.

    Args:
        args: Parsed CLI args containing ``port`` and ``debug``.

    Returns:
        Process exit code.
    """
    try:
        from vibkit.web.app import create_app
    except ImportError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print('请安装 Web 依赖: pip install "vibkit[web]"', file=sys.stderr)
        return 1

    import os

    port = args.port if args.port is not None else int(os.environ.get("VIBKIT_PORT", "5000"))
    debug = args.debug if args.debug is not None else os.environ.get("VIBKIT_DEBUG", "0") == "1"

    app = create_app()
    print(f"VibKit Web 诊断仪表板启动中: http://0.0.0.0:{port} (debug={debug})")
    app.run(host="0.0.0.0", port=port, debug=debug)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser.

    Returns:
        Configured ``ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        prog="vibkit",
        description="VibKit - 工业振动信号智能诊断工具包",
    )
    parser.add_argument("--version", action="store_true", help="显示版本号并退出")
    subparsers = parser.add_subparsers(dest="command", help="可用子命令")

    subparsers.add_parser("info", help="打印环境与依赖信息")

    web_parser = subparsers.add_parser("web", help="启动 Web 诊断仪表板")
    web_parser.add_argument(
        "--port", type=int, default=None, help="监听端口 (默认 5000 或 VIBKIT_PORT)"
    )
    web_parser.add_argument(
        "--debug",
        action="store_true",
        default=None,
        help="启用调试模式 (默认 VIBKIT_DEBUG=1)",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        _print_version()
        return 0

    if args.command == "info":
        _print_info()
        return 0

    if args.command == "web":
        return _run_web(args)

    # No subcommand: print help.
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
