import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.ml.feature_mapping import (
    FeatureCompatibilityResult,
    FeatureMappingResult,
    VkFeatureMapper,
)
from app.ml.pipeline import ModelManager
from app.ml.predict import (
    ArtifactPredictor,
    FeatureCompatibilityError,
    IncompleteInputDataError,
    ModelArtifactNotFoundError,
)


def build_predictor() -> ArtifactPredictor:
    return ArtifactPredictor.from_artifact(Path("app/ml/artifacts"))


def build_mapper() -> VkFeatureMapper:
    manager = ModelManager.from_artifact(Path("app/ml/artifacts"))
    return VkFeatureMapper(manager.metadata)


def build_full_profile() -> dict:
    with Path("project_context/vk_profile_example.json").open("r", encoding="utf-8") as file:
        profile = json.load(file)

    profile.update(
        {
            "id": 42,
            "can_post": 1,
            "can_write_private_message": 1,
            "site": "https://example.com",
            "status": "hello",
            "followers_count": 17,
            "occupation": {"type": "work"},
            "city": {"title": "Moscow"},
        }
    )
    return profile


def build_wall_metrics() -> dict:
    return {
        "posts_count": 10,
        "avg_likes": 3.5,
        "links_ratio": 0.1,
        "hashtags_ratio": 0.05,
        "avg_keywords": 5.0,
        "avg_text_length": 120.0,
        "attachments_ratio": 0.7,
        "avg_comments": 2.0,
        "reposts_ratio": 0.2,
        "ads_ratio": 0.0,
        "avg_views": 100.0,
        "posting_frequency_days": 3.5,
        "phone_numbers_ratio": 0.0,
        "avg_text_uniqueness": 0.85,
    }


def test_predict_single_returns_required_fields() -> None:
    predictor = build_predictor()
    mapper = build_mapper()
    mapped_result = mapper.map_profile(build_full_profile(), build_wall_metrics())

    prediction = predictor.predict_single(mapped_result)

    assert prediction.predicted_label in {"bot", "human"}
    assert 0.0 <= prediction.bot_probability <= 1.0
    assert prediction.used_model_version == predictor.model_manager.version
    assert isinstance(prediction.missing_features_count, int)
    assert prediction.timestamp is not None


def test_predict_many_returns_results_for_batch() -> None:
    predictor = build_predictor()
    mapper = build_mapper()
    mapped_results = [
        mapper.map_profile(build_full_profile(), build_wall_metrics()),
        mapper.map_profile(
            {
                "id": 77,
                "first_name": "Ivan",
                "last_name": "Ivanov",
                "screen_name": "ivanov",
            },
            {},
        ),
    ]

    predictions = predictor.predict_many(mapped_results)

    assert len(predictions) == 2
    assert all(prediction.used_model_version == predictor.model_manager.version for prediction in predictions)


def test_predict_single_raises_for_empty_input() -> None:
    predictor = build_predictor()
    mapper = build_mapper()
    mapped_result = mapper.map_profile({}, {})

    with pytest.raises(IncompleteInputDataError):
        predictor.predict_single(mapped_result)


def test_predict_single_raises_for_incompatible_features() -> None:
    predictor = build_predictor()
    incompatible_frame = pd.DataFrame([[1.0]], columns=["unexpected_feature"])
    mapped_result = FeatureMappingResult(
        feature_frame=incompatible_frame,
        missing_features=[],
        missing_features_count=0,
        unmapped_source_fields=[],
        compatibility=FeatureCompatibilityResult(
            is_compatible=False,
            missing_columns=["has_domain"],
            unexpected_columns=["unexpected_feature"],
            order_matches=False,
        ),
    )

    with pytest.raises(FeatureCompatibilityError):
        predictor.predict_single(mapped_result)


def test_predict_single_uses_safe_fallback_without_predict_proba() -> None:
    predictor = build_predictor()
    mapper = build_mapper()
    mapped_result = mapper.map_profile(build_full_profile(), build_wall_metrics())

    class DummyPipeline:
        def predict(self, frame: pd.DataFrame) -> np.ndarray:
            return np.array([1])

    predictor.model_manager.pipeline = DummyPipeline()
    prediction = predictor.predict_single(mapped_result)

    assert prediction.predicted_label == "bot"
    assert prediction.bot_probability == 0.5


def test_predictor_raises_for_missing_artifact() -> None:
    with pytest.raises(ModelArtifactNotFoundError):
        ArtifactPredictor.from_artifact(Path("app/ml/unknown_artifact_dir"))
