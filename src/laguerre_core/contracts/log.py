from __future__ import annotations
from loguru import logger

__all__ = ["logger", "ts"]


def ts(*args: object) -> None:
    logger.info(" ".join((str(a) for a in args)))
