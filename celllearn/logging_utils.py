"""Centralised logging: console + rotating file handler, configured once per name."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_CONFIGURED: set[str] = set()


def get_logger(name: str = "celllearn", level: str = "INFO",
               log_dir: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if name in _CONFIGURED:
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        root = name.split(".")[0]
        file_handler = logging.FileHandler(Path(log_dir) / f"{root}.log")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    logger.propagate = False
    _CONFIGURED.add(name)
    return logger
