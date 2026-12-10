"""FastAPI application."""

from __future__ import annotations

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


class PredictRequest(BaseModel):
    features: list[float] = Field(..., min_length=1, description="Feature vector in training order")

    @field_validator("features", mode="before")
    @classmethod
    def require_json_numbers(cls, values: Any) -> Any:
        if isinstance(values, list) and any(
            isinstance(value, bool) or not isinstance(value, (int, float)) for value in values
        ):
            raise ValueError("features must contain only JSON numbers")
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
        if not MODEL_PATH.is_file():
            raise RuntimeError(f"Missing {MODEL_PATH}; run: python scripts/train.py")
        app.state.model = joblib.load(MODEL_PATH)
        app.state.meta = json.loads(META_PATH.read_text(encoding="utf-8"))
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
