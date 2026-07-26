"""Logging utilities with colored console output."""

import logging
import sys
from pathlib import Path

# ANSI color codes for log levels.
_LEVEL_COLORS = {
    "DEBUG": "\033[36m",  # cyan
    "INFO": "\033[32m",  # green
    "WARNING": "\033[33m",  # yellow
    "ERROR": "\033[31m",  # red
    "CRITICAL": "\033[35m",  # magenta
}
_RESET = "\033[0m"


class ColoredFormatter(logging.Formatter):
    """Formatter that colors the log level name."""

    def format(self, record: logging.LogRecord) -> str:
        # Colorize the level name based on the level.
        color = _LEVEL_COLORS.get(record.levelname, "")
        if not color:
            return super().format(record)
        original = record.levelname
        record.levelname = f"{color}{original}{_RESET}"
        try:
            return super().format(record)
        finally:
            record.levelname = original


def get_logger(
    name: str = "vibkit",
    level: str = "INFO",
    log_file: str | None = None,
    color: bool = True,
) -> logging.Logger:
    """Get a configured VibKit logger.

    Args:
        name: Logger name.
        level: Logging level (e.g., "DEBUG", "INFO", "WARNING").
        log_file: Optional file path for file output. If None, only console.
        color: Whether to use colored console output.

    Returns:
        A configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        # Already configured; ensure level is up to date.
        logger.setLevel(level)
        return logger

    logger.setLevel(level)
    fmt = "[%(asctime)s][%(name)s][%(levelname)s] %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    # Console handler with optional color.
    console = logging.StreamHandler(sys.stdout)
    if color:
        console_formatter = ColoredFormatter(fmt, datefmt=datefmt)
    else:
        console_formatter = logging.Formatter(fmt, datefmt=datefmt)
    console.setFormatter(console_formatter)
    logger.addHandler(console)

    # Optional file handler (plain text, no color).
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        logger.addHandler(fh)

    # Prevent propagation to root logger to avoid duplicate messages.
    logger.propagate = False
    return logger
