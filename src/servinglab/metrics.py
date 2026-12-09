"""In-process request latency metrics (Prometheus text exposition)."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Self


class LatencyStore:
    def __init__(self, window: int = 2000) -> None:
        if not isinstance(window, int) or isinstance(window, bool) or window < 1:
            raise ValueError("window must be a positive integer")
        self._lock = threading.Lock()
        self._durations_ms: deque[float] = deque(maxlen=window)
        self._count = 0

    def record(self, duration_ms: float) -> None:
        if not isinstance(duration_ms, (int, float)) or isinstance(duration_ms, bool):
            raise TypeError("duration_ms must be a number")
        if not math.isfinite(duration_ms) or duration_ms < 0:
            raise ValueError("duration_ms must be finite and non-negative")
        with self._lock:
            self._durations_ms.append(float(duration_ms))
            self._count += 1

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            vals = sorted(self._durations_ms)
        if not vals:
            return {"count": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
        return {
            "count": float(self._count),
            "p50_ms": _percentile(vals, 50),
            "p95_ms": _percentile(vals, 95),
        }

    def prometheus_text(self) -> str:
        s = self.snapshot()
        lines = [
            "# HELP serving_request_duration_ms Request duration in milliseconds",
            "# TYPE serving_request_duration_ms summary",
            f'serving_request_duration_ms{{quantile="0.5"}} {s["p50_ms"]:.4f}',
            f'serving_request_duration_ms{{quantile="0.95"}} {s["p95_ms"]:.4f}',
            f"serving_request_count_total {int(s['count'])}",
        ]
        return "\n".join(lines) + "\n"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


class Timer:
    def __init__(self, store: LatencyStore) -> None:
        self._store = store
        self._start = 0.0

    def __enter__(self) -> Self:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        self._store.record(elapsed_ms)
