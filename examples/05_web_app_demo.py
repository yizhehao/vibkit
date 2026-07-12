"""VibKit v0.4 Web 应用演示。

本脚本演示如何启动 VibKit 的 Flask Web 诊断仪表板。仪表板提供以下功能：
- 主页：展示 VibKit 版本与功能概览；
- /upload：上传 CSV/MAT 振动信号文件并触发自动诊断；
- /api/health：返回服务健康状态 JSON；
- /api/diagnose：接收 JSON 描述的信号并返回诊断结果。

使用方法::

    python examples/05_web_app_demo.py
    # 浏览器访问 http://localhost:5000

可通过环境变量配置：
    VIBKIT_PORT  (默认 5000)  — 监听端口
    VIBKIT_DEBUG (默认 0)     — 是否开启调试模式 (1=开启)

Flask 是可选依赖；若未安装，脚本会打印安装提示并以退出码 0 结束。
在 CI 环境 (CI=true) 下，脚本会跳过实际的服务器启动以避免挂起。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure the vibkit package is importable when running directly from examples/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vibkit.utils.logger import get_logger  # noqa: E402


def main() -> int:
    """启动 VibKit Web 诊断仪表板。

    若 Flask 未安装，打印安装提示并以退出码 0 返回；若检测到 CI 环境
    (``CI=true``)，跳过阻塞式 ``app.run()`` 调用以避免挂起。

    Returns:
        0 表示演示正常完成 (包括 Flask 未安装时的优雅跳过)。
    """
    logger = get_logger("vibkit_demo_web")

    try:
        from vibkit.web.app import create_app

        app = create_app()
    except ImportError:
        print('Flask 未安装，无法启动 Web 仪表板。\n请运行: pip install "vibkit[web]"')
        logger.info("跳过 Web 演示: Flask 未安装")
        return 0

    port = int(os.environ.get("VIBKIT_PORT", "5000"))
    debug = os.environ.get("VIBKIT_DEBUG", "0") == "1"

    print("=" * 60)
    print("VibKit Web 诊断仪表板")
    print("=" * 60)
    print(f"访问 http://localhost:{port} 查看仪表板")
    print(f"访问 http://localhost:{port}/upload 上传信号文件")
    print(f"访问 http://localhost:{port}/api/health 检查服务状态")
    print("按 Ctrl+C 停止服务")
    print("=" * 60)
    logger.info("端口: %d, 调试模式: %s", port, debug)

    # In CI environments (no TTY), skip the blocking server start to avoid hang.
    if os.environ.get("CI") == "true":
        print("CI environment detected — skipping actual server start")
        logger.info("CI 环境检测到，跳过实际服务器启动")
        return 0

    print("启动 Web 服务器...")
    app.run(host="0.0.0.0", port=port, debug=debug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
