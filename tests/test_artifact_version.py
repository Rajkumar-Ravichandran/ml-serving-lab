import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pytest

from scripts.train import artifact_identity
from servinglab.app import (
    _validate_binary_classifier,
    _validate_model_metadata,
    load_model_artifacts,
)


class BinaryClassifier:
    classes_ = (0, 1)


class ReversedBinaryClassifier:
    classes_ = (1, 0)


def test_artifact_identity_changes_for_different_models_on_same_day(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    trained_at = datetime(2026, 12, 13, tzinfo=UTC)

    model_path.write_bytes(b"model one")
    first_version, first_digest = artifact_identity(model_path, trained_at)
    model_path.write_bytes(b"model two")
    second_version, second_digest = artifact_identity(model_path, trained_at)

    assert first_version == f"2026.12.13+sha256:{first_digest}"
    assert second_version == f"2026.12.13+sha256:{second_digest}"
    assert first_digest != second_digest
    assert first_version != second_version


def test_startup_rejects_model_metadata_checksum_mismatch(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    model_path.write_bytes(b"replaced model artifact")
    metadata_path.write_text(
        json.dumps(
            {
                "model_version": "2026.12.13+sha256:" + "0" * 64,
                "model_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="checksum does not match metadata"):
        load_model_artifacts(model_path, metadata_path)


def test_startup_loads_model_when_metadata_matches_artifact(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    model = BinaryClassifier()
    joblib.dump(model, model_path)
    version, digest = artifact_identity(model_path, datetime(2026, 12, 13, tzinfo=UTC))
    metadata = {
        "model_version": version,
        "model_sha256": digest,
        "n_features": 3,
        "feature_names": ["usage", "tenure", "tickets"],
        "threshold": 0.5,
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    model, loaded_metadata = load_model_artifacts(model_path, metadata_path)

    assert isinstance(model, BinaryClassifier)
    assert loaded_metadata == metadata


@pytest.mark.parametrize(
    "model",
    [ReversedBinaryClassifier(), object(), None],
)
def test_startup_rejects_model_with_unsupported_class_order(tmp_path: Path, model: object) -> None:
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    joblib.dump(model, model_path)
    version, digest = artifact_identity(model_path, datetime(2026, 12, 13, tzinfo=UTC))
    metadata_path.write_text(
        json.dumps(
            {
                "model_version": version,
                "model_sha256": digest,
                "n_features": 1,
                "feature_names": ["value"],
                "threshold": 0.5,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match=r"class order \[0, 1\]"):
        load_model_artifacts(model_path, metadata_path)


def test_startup_accepts_binary_classifier_with_expected_class_order() -> None:
    _validate_binary_classifier(BinaryClassifier())


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {"n_features": True, "feature_names": ["usage"], "threshold": 0.5},
        {"n_features": 2, "feature_names": ["usage"], "threshold": 0.5},
        {"n_features": 1, "feature_names": [" "], "threshold": 0.5},
        {"n_features": 1, "feature_names": ["usage"], "threshold": True},
        {"n_features": 1, "feature_names": ["usage"], "threshold": float("nan")},
        {"n_features": 1, "feature_names": ["usage"], "threshold": 1.01},
    ],
)
def test_startup_rejects_invalid_serving_metadata(metadata: object) -> None:
    with pytest.raises(RuntimeError, match="invalid model metadata"):
        _validate_model_metadata(metadata)


def test_startup_accepts_valid_serving_metadata() -> None:
    _validate_model_metadata(
        {"n_features": 3, "feature_names": ["usage", "tenure", "tickets"], "threshold": 0.5}
    )
