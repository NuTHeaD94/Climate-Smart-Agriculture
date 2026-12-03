"""Lightweight cgroup memory measurements for temporary RAG diagnostics."""

import logging
import sys
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)
CGROUP_V2_ROOT = Path("/sys/fs/cgroup")
_SCALAR_FILES = ("memory.current", "memory.peak", "memory.max")


def read_cgroup_memory(cgroup_root: Path = CGROUP_V2_ROOT) -> Dict[str, object]:
    if not sys.platform.startswith("linux"):
        return {}

    metrics: Dict[str, object] = {}
    for filename in _SCALAR_FILES:
        try:
            value = (cgroup_root / filename).read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            continue
        if filename == "memory.max" and value == "max":
            metrics[filename] = "max"
            continue
        try:
            metrics[filename] = int(value)
        except ValueError:
            continue

    try:
        events_text = (cgroup_root / "memory.events").read_text(
            encoding="ascii"
        )
    except (OSError, UnicodeError):
        pass
    else:
        events: Dict[str, int] = {}
        for line in events_text.splitlines():
            fields = line.split()
            if len(fields) != 2:
                continue
            try:
                events[fields[0]] = int(fields[1])
            except ValueError:
                continue
        metrics["memory.events"] = events

    return metrics


def log_cgroup_memory(
    phase: str,
    elapsed_seconds: float,
    cgroup_root: Path = CGROUP_V2_ROOT,
) -> Dict[str, object]:
    metrics = read_cgroup_memory(cgroup_root)
    if not metrics:
        logger.info(
            "RAG memory phase=%s elapsed_seconds=%.3f cgroup_memory=unavailable",
            phase,
            elapsed_seconds,
        )
        return metrics

    scalar_values = " ".join(
        f"{filename.replace('.', '_')}={metrics.get(filename, 'unavailable')}"
        for filename in _SCALAR_FILES
    )
    events = metrics.get("memory.events")
    if isinstance(events, dict):
        event_values = ",".join(
            f"{name}:{value}" for name, value in sorted(events.items())
        ) or "none"
    else:
        event_values = "unavailable"
    logger.info(
        "RAG memory phase=%s elapsed_seconds=%.3f %s memory_events=%s",
        phase,
        elapsed_seconds,
        scalar_values,
        event_values,
    )
    return metrics
