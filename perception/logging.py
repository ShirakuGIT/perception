"""perception/logging.py — Configured logger for the perception pipeline.

Usage:
    from perception.logging import get_logger
    log = get_logger(__name__)
    log.info("message")
    log.warning("message")
    log.error("message")
    log.debug("message")

Configuration (from config.yaml logging: section or env vars):
    PERCEPTION_LOG_LEVEL: DEBUG | INFO | WARNING | ERROR  (default: INFO)
    PERCEPTION_LOG_FILE:  path to log file  (default: stdout only)

Call configure_logger() once at startup. Subsequent get_logger() calls return
child loggers under the "perception" root.
"""
import logging
import os
import sys
from pathlib import Path

_LOGGERS = {}


def configure_logger(level="INFO", log_file=None):
    """Configure the perception root logger. Call once at app startup."""
    level = os.environ.get("PERCEPTION_LOG_LEVEL", level)
    log_file = os.environ.get("PERCEPTION_LOG_FILE", log_file)

    root = logging.getLogger("perception")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s  [%(levelname)-5s]  %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(fmt)
    root.addHandler(handler)

    if log_file:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(p))
        fh.setFormatter(fmt)
        root.addHandler(fh)

    root.info("Logger initialized: level=%s, file=%s", level, log_file or "(stdout)")


def get_logger(name):
    """Get a child logger of the 'perception' root.

    Pass __name__ from the calling module:
        log = get_logger(__name__)
        log.info("...")
    """
    return logging.getLogger(f"perception.{name}")
