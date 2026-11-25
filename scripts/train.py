"""Train a small sklearn pipeline and write artifacts/."""

from __future__ import annotations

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
    version = datetime.now(UTC).strftime("%Y.%m.%d")
    joblib.dump(pipe, ARTIFACTS / "model.joblib")
    meta = {
        "model_version": version,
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
