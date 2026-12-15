"""Small numeric helpers shared by the profiler.

All of them treat "missing" (None) and "zero duration" as unknown and return
None, never 0 or infinity. A speed of 0 tok/s would look like a real (and
alarming) measurement in a report; None honestly says "not measured".
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable


def rate(count: int | None, duration_ns: int | None) -> float | None:
    """Tokens per second from a token count and a duration in nanoseconds.

    Ollama reports durations in nanoseconds (1 s = 1,000,000,000 ns), so
    tokens/s = count / (duration_ns / 1e9).
    """
    if not count or not duration_ns or count < 0 or duration_ns <= 0:
        return None
    return count / (duration_ns / 1e9)


def ns_to_ms(ns: int | None) -> float | None:
    return None if ns is None else ns / 1e6


def median(values: Iterable[float | int | None]) -> float | None:
    """Median of the non-None values, or None if there are none.

    The median is used instead of the mean because one slow outlier (a
    background process, a thermal hiccup) shifts a mean but barely moves the
    median.
    """
    present = [v for v in values if v is not None]
    if not present:
        return None
    return statistics.median(present)


def max_or_none(values: Iterable[float | int | None]) -> float | int | None:
    present = [v for v in values if v is not None]
    return max(present) if present else None


def mean_or_none(values: Iterable[float | int | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None
