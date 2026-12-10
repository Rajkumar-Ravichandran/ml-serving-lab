import pytest
from pydantic import ValidationError

from servinglab.app import PredictRequest


@pytest.mark.parametrize("value", [True, False, "12", "1.5"])
def test_predict_request_rejects_boolean_and_string_features(value) -> None:
    with pytest.raises(ValidationError, match="features must contain only JSON numbers"):
        PredictRequest(features=[value, 12, 1])


def test_predict_request_accepts_integer_and_float_features() -> None:
    request = PredictRequest(features=[1, 12.5, 0])

    assert request.features == [1.0, 12.5, 0.0]
