import pytest

from servinglab.metrics import LatencyStore


@pytest.mark.parametrize("window", [0, -1, 1.5, True])
def test_latency_store_rejects_invalid_window(window) -> None:
    with pytest.raises(ValueError, match="window must be a positive integer"):
        LatencyStore(window=window)


@pytest.mark.parametrize("duration", [-1, float("nan"), float("inf")])
def test_latency_store_rejects_invalid_duration(duration) -> None:
    store = LatencyStore()

    with pytest.raises(ValueError, match="duration_ms must be finite and non-negative"):
        store.record(duration)


def test_latency_count_includes_samples_outside_percentile_window() -> None:
    store = LatencyStore(window=2)
    for duration in (1, 3, 5):
        store.record(duration)

    assert store.snapshot() == {"count": 3.0, "p50_ms": 4.0, "p95_ms": 4.9}
