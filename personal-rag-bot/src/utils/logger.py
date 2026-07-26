"""Logging utility.

Defines `get_logger(name)`, which returns a configured `logging.Logger`
instance for consistent log formatting across the project.

Imports: `logging`.
Imported by: `scripts/ingest.py`, `scripts/chat.py`.
"""

from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    """Build a logger with a consistent format, configured once per name.

    Args:
        name: Logger name, typically `__name__`.

    Returns:
        A configured `logging.Logger`.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
