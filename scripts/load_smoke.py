"""Smoke load test against a running server."""

from __future__ import annotations

import argparse
import statistics
import time

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("-n", type=int, default=500)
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
    p50 = times[len(times) // 2]
    p95 = times[int(len(times) * 0.95) - 1]
    print(
        f"requests={args.n} p50_ms={p50:.2f} p95_ms={p95:.2f} mean_ms={statistics.mean(times):.2f}"
    )


if __name__ == "__main__":
    main()
