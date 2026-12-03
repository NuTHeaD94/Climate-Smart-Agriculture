"""Helpers for logging tracebacks without exception messages or request data."""

import logging
from pathlib import Path
import traceback


def log_exception_safely(
    logger: logging.Logger,
    message: str,
    exc: BaseException,
) -> None:
    parts = []
    current: BaseException | None = exc
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__} traceback:\n")
        if current.__traceback__ is not None:
            for frame in traceback.extract_tb(current.__traceback__):
                filename = "/".join(Path(frame.filename).parts[-2:])
                parts.append(
                    f'  File "{filename}", line {frame.lineno}, in {frame.name}\n'
                )
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    logger.error("%s\n%s", message, "".join(parts).rstrip())
