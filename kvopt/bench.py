"""Benchmarking utilities — measure wall time, peak RSS, and (optional) MPS memory."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import psutil
import torch


def _peak_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _mps_alloc_mb() -> float | None:
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / (1024 * 1024)
    return None


@contextmanager
def measure(label: str) -> Iterator[dict]:
    """Context manager capturing wall time, peak RSS, and MPS allocation.

    The yielded dict is populated on exit. Access fields after the `with` block.
    """
    result: dict = {"label": label}
    rss_start = _peak_rss_mb()
    mps_start = _mps_alloc_mb()
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        result["wall_seconds"] = time.perf_counter() - t0
        rss_end = _peak_rss_mb()
        result["peak_rss_mb"] = max(rss_start, rss_end)
        result["rss_delta_mb"] = rss_end - rss_start
        mps_end = _mps_alloc_mb()
        if mps_start is not None and mps_end is not None:
            result["mps_peak_mb"] = max(mps_start, mps_end)
            result["mps_delta_mb"] = mps_end - mps_start


class TTFTRecorder:
    """Records the time between start() and the first on_token() call."""

    def __init__(self) -> None:
        self._t_start: float | None = None
        self._t_first: float | None = None

    def start(self) -> None:
        self._t_start = time.perf_counter()
        self._t_first = None

    def on_token(self) -> None:
        if self._t_start is None:
            raise RuntimeError("TTFTRecorder.on_token() called before start()")
        if self._t_first is None:
            self._t_first = time.perf_counter()

    @property
    def ttft_seconds(self) -> float:
        if self._t_start is None or self._t_first is None:
            raise RuntimeError("TTFT not recorded: start() and on_token() required")
        return self._t_first - self._t_start


def tabulate(rows: list[dict]) -> str:
    """Render a list of result dicts as a markdown table."""
    if not rows:
        return ""
    keys = list(dict.fromkeys(k for row in rows for k in row.keys()))

    def cell(v: object) -> str:
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)

    header = "| " + " | ".join(keys) + " |"
    sep = "| " + " | ".join("---" for _ in keys) + " |"
    body = "\n".join("| " + " | ".join(cell(r.get(k, "")) for k in keys) + " |" for r in rows)
    return "\n".join([header, sep, body])


def plot_comparison(rows: list[dict], metric: str, ax=None):
    """Bar chart of a single metric across rows. Returns the matplotlib axes."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    labels = [r["label"] for r in rows]
    values = [r[metric] for r in rows]
    ax.bar(labels, values)
    ax.set_ylabel(metric)
    ax.set_title(f"Comparison: {metric}")
    return ax
