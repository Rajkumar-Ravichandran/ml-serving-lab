from __future__ import annotations

import argparse

import pytest

from scripts.load_smoke import percentile, positive_int


@pytest.mark.parametrize("value", ["0", "-1", "one", "1.5"])
def test_positive_int_rejects_invalid_request_counts(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="positive integer"):
        positive_int(value)


def test_positive_int_accepts_positive_count() -> None:
    assert positive_int("12") == 12


def test_percentile_interpolates_and_handles_single_sample() -> None:
    assert percentile([0.0, 10.0, 20.0], 50) == 10.0
    assert percentile([0.0, 10.0, 20.0], 95) == 19.0
    assert percentile([7.0], 95) == 7.0


def test_percentile_rejects_empty_data_and_invalid_quantile() -> None:
    with pytest.raises(ValueError, match="at least one value"):
        percentile([], 95)
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile([1.0], 101)
