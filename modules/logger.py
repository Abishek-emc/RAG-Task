"""Centralised Loguru logger factory.

All sub-packages import ``get_logger`` from here so that sink
configuration is defined in one place and never duplicated.

Usage::

    from modules.logger import get_logger

    logger = get_logger(__name__)
    logger.info("hello from {module}", module=__name__)
"""

import sys
from pathlib import Path

from loguru import logger as _root_logger

# Ensure the logs directory exists relative to where the app is run.
_LOG_DIR = Path("logs")
_LOG_DIR.mkdir(exist_ok=True)

_STDOUT_FMT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> "
    "- <level>{message}</level>"
)

_FILE_FMT = "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | " "{name}:{function}:{line} - {message}"

# Remove the default loguru handler once at import time.
_root_logger.remove()

# Stdout — DEBUG and above, colourised.
_root_logger.add(
    sys.stdout,
    format=_STDOUT_FMT,
    level="DEBUG",
    colorize=True,
    enqueue=True,
)

# Rotating file — INFO and above, compressed, 7-day retention.
_root_logger.add(
    _LOG_DIR / "app.log",
    format=_FILE_FMT,
    level="INFO",
    rotation="10 MB",
    retention="7 days",
    compression="zip",
    enqueue=True,
)


def get_logger(name: str):
    """Return a logger bound to *name*.

    Using ``logger.bind`` attaches the caller's module name so log lines
    are unambiguous when multiple sub-packages emit to the same sinks.

    Args:
    ----
        name (str): Typically ``__name__`` of the calling module.

    Returns:
    -------
        BoundLogger: Loguru logger instance bound to *name*.

    """
    return _root_logger.bind(module=name)
