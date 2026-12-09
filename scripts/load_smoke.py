"""Smoke load test against a running server."""

from __future__ import annotations

import argparse
import math
import statistics
import time

import httpx


def positive_int(value: str) -> int:
    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if count < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        raise ValueError("percentiles require at least one value")
    if not 0 <= pct <= 100:
        raise ValueError("pct must be between 0 and 100")
    position = (len(sorted_values) - 1) * pct / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("-n", type=positive_int, default=500)
    args = parser.parse_args()
    payload = {"features": [1.5, 24.0, 2.0]}
    times: list[float] = []
    with httpx.Client(timeout=5.0) as client:
        for _ in range(args.n):
            t0 = time.perf_counter()
            r = client.post(f"{args.url}/v1/predict", json=payload)
            r.raise_for_status()
            times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p50 = percentile(times, 50)
    p95 = percentile(times, 95)
    print(
        f"requests={args.n} p50_ms={p50:.2f} p95_ms={p95:.2f} mean_ms={statistics.mean(times):.2f}"
    )


if __name__ == "__main__":
    main()
