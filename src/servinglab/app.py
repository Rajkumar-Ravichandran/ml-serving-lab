"""FastAPI application."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from servinglab.metrics import LatencyStore, Timer

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
META_PATH = ARTIFACTS / "metadata.json"


def load_model_artifacts(model_path: Path, metadata_path: Path) -> tuple[Any, dict[str, Any]]:
    """Verify artifact identity before deserializing the model."""
    if not model_path.is_file() or not metadata_path.is_file():
        raise RuntimeError("Missing model or metadata artifact; run: python scripts/train.py")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    expected_version_suffix = f"+sha256:{digest}"
    if metadata.get("model_sha256") != digest or not str(
        metadata.get("model_version", "")
    ).endswith(expected_version_suffix):
        raise RuntimeError(
            "model artifact checksum does not match metadata; run: python scripts/train.py"
        )
    _validate_model_metadata(metadata)
    model = joblib.load(model_path)
    _validate_binary_classifier(model)
    return model, metadata


def _validate_binary_classifier(model: Any) -> None:
    """Ensure response labels match the probability column used by the API."""
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classifier = model.named_steps.get("clf")
        classes = getattr(classifier, "classes_", None)
    try:
        valid_classes = list(classes) == [0, 1]
    except TypeError:
        valid_classes = False
    if not valid_classes:
        raise RuntimeError("model artifact must be a binary classifier with class order [0, 1]")


def _validate_model_metadata(metadata: Any) -> None:
    """Reject incomplete or unsafe serving metadata before model deserialization."""
    message = "invalid model metadata; run: python scripts/train.py"
    if not isinstance(metadata, dict):
        raise RuntimeError(message)  # noqa: TRY004 -- startup contract uses RuntimeError

    n_features = metadata.get("n_features")
    feature_names = metadata.get("feature_names")
    threshold = metadata.get("threshold")
    if (
        not isinstance(n_features, int)
        or isinstance(n_features, bool)
        or n_features < 1
        or not isinstance(feature_names, list)
        or len(feature_names) != n_features
        or any(not isinstance(name, str) or not name.strip() for name in feature_names)
        or not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise RuntimeError(message)


class PredictRequest(BaseModel):
    features: list[float] = Field(..., min_length=1, description="Feature vector in training order")

    @field_validator("features", mode="before")
    @classmethod
    def reject_boolean_features(cls, values: Any) -> Any:
        if isinstance(values, list) and any(isinstance(value, bool) for value in values):
            raise ValueError("features must contain numbers, not booleans")
        return values

    @field_validator("features")
    @classmethod
    def require_finite_features(cls, values: list[float]) -> list[float]:
        if not all(math.isfinite(value) for value in values):
            raise HTTPException(status_code=422, detail="features must contain only finite numbers")
        return values


class PredictResponse(BaseModel):
    model_version: str
    proba: float
    label: int


def create_app() -> FastAPI:
    latency = LatencyStore()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model, app.state.meta = load_model_artifacts(MODEL_PATH, META_PATH)
        app.state.latency = latency
        yield

    app = FastAPI(title="ML Serving Lab", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model_version": app.state.meta["model_version"]}

    @app.post("/v1/predict", response_model=PredictResponse)
    def predict(body: PredictRequest) -> PredictResponse:
        with Timer(latency):
            model = app.state.model
            meta: dict[str, Any] = app.state.meta
            n = meta["n_features"]
            if len(body.features) != n:
                raise HTTPException(
                    status_code=422,
                    detail=f"expected {n} features, got {len(body.features)}",
                )
            proba = float(model.predict_proba([body.features])[0][1])
            label = int(proba >= meta.get("threshold", 0.5))
            return PredictResponse(
                model_version=meta["model_version"],
                proba=round(proba, 6),
                label=label,
            )

    @app.get("/metrics")
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(content=latency.prometheus_text(), media_type="text/plain")

    return app


app = create_app()
