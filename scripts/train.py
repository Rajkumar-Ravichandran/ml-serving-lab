"""Train a small sklearn pipeline and write artifacts/."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def artifact_identity(model_path: Path, trained_at: datetime) -> tuple[str, str]:
    """Return a UTC-date version and SHA-256 digest for a model artifact."""
    if trained_at.tzinfo is None or trained_at.utcoffset() is None:
        raise ValueError("trained_at must include a timezone")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    date = trained_at.astimezone(UTC).strftime("%Y.%m.%d")
    return f"{date}+sha256:{digest}", digest


def main() -> None:
    rng = np.random.default_rng(0)
    n = 8000
    # churn-like synthetic: usage, tenure, tickets
    usage = rng.exponential(2.0, size=n)
    tenure = rng.integers(1, 60, size=n)
    tickets = rng.poisson(1.5, size=n)
    logit = -1.2 + 0.4 * (3.0 - usage) + 0.03 * (30 - tenure) + 0.35 * tickets
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p)
    x = np.column_stack([usage, tenure, tickets])

    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )
    pipe.fit(x, y)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS / "model.joblib"
    joblib.dump(pipe, model_path)
    version, digest = artifact_identity(model_path, datetime.now(UTC))
    meta = {
        "model_version": version,
        "model_sha256": digest,
        "n_features": 3,
        "feature_names": ["usage", "tenure", "tickets"],
        "threshold": 0.5,
        "train_rows": n,
        "train_accuracy": float(pipe.score(x, y)),
    }
    (ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote artifacts with model_version={version}")


if __name__ == "__main__":
    main()
