from fastapi.testclient import TestClient

from servinglab.app import app


def test_predict_rejects_non_finite_json_numbers() -> None:
    with TestClient(app, raise_server_exceptions=False) as client:
        for value in ("NaN", "Infinity", "-Infinity"):
            response = client.post(
                "/v1/predict",
                content=f'{{"features":[{value},12,1]}}',
                headers={"content-type": "application/json"},
            )
            assert response.status_code == 422
            assert response.json() == {"detail": "features must contain only finite numbers"}
