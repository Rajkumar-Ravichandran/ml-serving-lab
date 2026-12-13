import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from servinglab.app import PredictRequest

ROOT = Path(__file__).resolve().parents[1]


def test_predict_request_rejects_boolean_features() -> None:
    with pytest.raises(ValidationError, match="numbers, not booleans"):
        PredictRequest.model_validate_json('{"features": [true, 1.0]}')


def _ensure_artifacts() -> None:
    if not (ROOT / "artifacts" / "model.joblib").is_file():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py")], check=True)


def test_health_and_predict() -> None:
    _ensure_artifacts()
    from servinglab.app import app

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        version = h.json()["model_version"]
        p = client.post("/v1/predict", json={"features": [1.0, 12.0, 1.0]})
        assert p.status_code == 200
        body = p.json()
        assert body["model_version"] == version
        assert 0.0 <= body["proba"] <= 1.0
        m = client.get("/metrics")
        assert m.status_code == 200
        assert "serving_request_count_total" in m.text

        invalid = client.post("/v1/predict", json={"features": [1.0]})
        assert invalid.status_code == 422
        assert invalid.json()["detail"] == "expected 3 features, got 1"
