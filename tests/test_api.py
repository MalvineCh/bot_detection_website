import os
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Tuple

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

os.environ["DATABASE_URL"] = "sqlite://"

from app.db.models import (  # noqa: E402
    Analysis,
    AnalysisItem,
    AnalystReview,
    ModelVersion,
    PostCommentsAnalysisSummary,
    User,
)
from app.db.repositories import AnalysisRepository  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402
from app.ml.feature_mapping import FeatureCompatibilityResult, FeatureMappingResult  # noqa: E402
from app.ml.predict import (  # noqa: E402
    FeatureCompatibilityError,
    PredictionExecutionError,
    PredictionResult,
)
from app.schemas.analysis import (  # noqa: E402
    PostCommentsAnalyzeResponse,
    PostCommentsAnalyzeSummary,
    ProfileAnalyzeResponse,
)
from app.services.vk_client import VkPermissionDeniedError  # noqa: E402


def login(client: TestClient) -> None:
    response = client.post(
        "/login",
        data={"username": "analyst", "password": "analyst123"},
        follow_redirects=False,
    )
    assert response.status_code == 303


def cleanup_analysis_tables() -> None:
    with SessionLocal() as db:
        db.execute(delete(AnalystReview))
        db.execute(delete(PostCommentsAnalysisSummary))
        db.execute(delete(AnalysisItem))
        db.execute(delete(Analysis))
        db.commit()


def build_mapped_result() -> FeatureMappingResult:
    return FeatureMappingResult(
        feature_frame=pd.DataFrame([{"feature_a": 1.0, "feature_b": None}]),
        missing_features=["feature_b"],
        missing_features_count=1,
        unmapped_source_fields=[],
        compatibility=FeatureCompatibilityResult(
            is_compatible=True,
            missing_columns=[],
            unexpected_columns=[],
            order_matches=True,
        ),
    )


def seed_history_records() -> Tuple[int, int]:
    cleanup_analysis_tables()
    with SessionLocal() as db:
        model = db.scalar(select(ModelVersion).limit(1))
        user = db.scalar(select(User).where(User.username == "analyst"))
        assert model is not None
        assert user is not None

        repository = AnalysisRepository(db)

        profile_analysis = repository.create_analysis(
            analysis_type="single_profile",
            source_kind="profile_url",
            source_url="https://vk.com/id123456",
            model_record=model,
            requested_by_user_id=user.id,
        )
        repository.add_analysis_item(
            analysis=profile_analysis,
            item_index=0,
            vk_user_id=123456,
            mapped_result=build_mapped_result(),
            prediction=PredictionResult(
                predicted_label="human",
                bot_probability=0.1,
                used_model_version=model.version,
                missing_features_count=1,
                timestamp=datetime.now(timezone.utc),
            ),
            raw_profile_json={"id": 123456, "screen_name": "id123456"},
        )
        repository.mark_completed(profile_analysis)

        post_analysis = repository.create_analysis(
            analysis_type="post_comments",
            source_kind="post_url",
            source_url="https://vk.com/wall-1_1",
            model_record=model,
            requested_by_user_id=user.id,
        )
        repository.add_analysis_item(
            analysis=post_analysis,
            item_index=0,
            vk_user_id=200001,
            mapped_result=build_mapped_result(),
            prediction=PredictionResult(
                predicted_label="human",
                bot_probability=0.2,
                used_model_version=model.version,
                missing_features_count=1,
                timestamp=datetime.now(timezone.utc),
            ),
            raw_profile_json={"id": 200001},
        )
        repository.add_analysis_item(
            analysis=post_analysis,
            item_index=1,
            vk_user_id=200002,
            mapped_result=build_mapped_result(),
            prediction=PredictionResult(
                predicted_label="bot",
                bot_probability=0.9,
                used_model_version=model.version,
                missing_features_count=1,
                timestamp=datetime.now(timezone.utc),
            ),
            raw_profile_json={"id": 200002},
        )
        repository.save_post_summary(
            post_analysis,
            PostCommentsAnalyzeSummary(
                total_users=2,
                bots_count=1,
                humans_count=1,
                bots_ratio=0.5,
                avg_bot_probability=0.55,
            ),
            avg_bot_probability=0.55,
        )
        repository.mark_completed(post_analysis)
        db.commit()

        return profile_analysis.id, post_analysis.id


@contextmanager
def override_analysis_service(fake_service):
    original_service = app.state.analysis_service
    app.state.analysis_service = fake_service
    try:
        yield
    finally:
        app.state.analysis_service = original_service


class SuccessfulService:
    def analyze_profile(self, db, profile_url, requested_by_user_id=None):
        return ProfileAnalyzeResponse(
            analysis_id=1,
            analysis_type="single_profile",
            source_kind="profile_url",
            source_url=profile_url,
            model_version="v1.0.0",
            status="completed",
            result={
                "vk_user_id": 123,
                "predicted_label": "human",
                "bot_probability": 0.12,
                "used_model_version": "v1.0.0",
                "missing_features_count": 2,
                "timestamp": datetime.now(timezone.utc),
            },
            created_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        )

    def analyze_post_comments(self, db, post_url, requested_by_user_id=None):
        return PostCommentsAnalyzeResponse(
            analysis_id=2,
            analysis_type="post_comments",
            source_kind="post_url",
            source_url=post_url,
            model_version="v1.0.0",
            status="completed",
            summary={
                "total_users": 2,
                "bots_count": 0,
                "humans_count": 2,
                "bots_ratio": 0.0,
                "avg_bot_probability": 0.12,
            },
            results=[
                {
                    "vk_user_id": 1,
                    "predicted_label": "human",
                    "bot_probability": 0.1,
                    "used_model_version": "v1.0.0",
                    "missing_features_count": 1,
                    "timestamp": datetime.now(timezone.utc),
                },
                {
                    "vk_user_id": 2,
                    "predicted_label": "human",
                    "bot_probability": 0.14,
                    "used_model_version": "v1.0.0",
                    "missing_features_count": 2,
                    "timestamp": datetime.now(timezone.utc),
                }
            ],
            created_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        )


class VkErrorService:
    def analyze_profile(self, db, profile_url, requested_by_user_id=None):
        raise VkPermissionDeniedError("Доступ к VK API ограничен.")


class FeatureErrorService:
    def analyze_profile(self, db, profile_url, requested_by_user_id=None):
        raise FeatureCompatibilityError("Набор признаков несовместим с моделью.")


class InferenceErrorService:
    def analyze_post_comments(self, db, post_url, requested_by_user_id=None):
        raise PredictionExecutionError("Не удалось выполнить предсказание.")


def test_health_endpoint_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_profile_analysis_endpoint_returns_success_response() -> None:
    with TestClient(app) as client:
        login(client)
        with override_analysis_service(SuccessfulService()):
            response = client.post("/analyze/profile", json={"profile_url": "https://vk.com/id1"})

    assert response.status_code == 201
    body = response.json()
    assert body["analysis_type"] == "single_profile"
    assert body["source_kind"] == "profile_url"
    assert body["status"] == "completed"
    assert body["result"]["predicted_label"] == "human"


def test_post_comments_analysis_endpoint_returns_success_response() -> None:
    with TestClient(app) as client:
        login(client)
        with override_analysis_service(SuccessfulService()):
            response = client.post("/analyze/post-comments", json={"post_url": "https://vk.com/wall-1_1"})

    assert response.status_code == 201
    body = response.json()
    assert body["analysis_type"] == "post_comments"
    assert body["source_kind"] == "post_url"
    assert body["summary"]["total_users"] == 2
    assert "avg_bot_probability" in body["summary"]


def test_history_endpoint_returns_saved_analyses() -> None:
    with TestClient(app) as client:
        login(client)
        profile_id, post_id = seed_history_records()
        response = client.get("/history")

    assert response.status_code == 200
    body = response.json()
    returned_ids = [item["id"] for item in body]
    assert profile_id in returned_ids
    assert post_id in returned_ids
    assert any(item["source_kind"] == "post_url" for item in body)
    assert any(item["requested_by_username"] == "analyst" for item in body)


def test_history_detail_endpoint_returns_analysis_details() -> None:
    with TestClient(app) as client:
        login(client)
        _, post_id = seed_history_records()
        response = client.get(f"/history/{post_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == post_id
    assert body["analysis_type"] == "post_comments"
    assert body["items_count"] == 2
    assert body["summary"]["bots_count"] == 1
    assert len(body["items"]) == 2
    assert "raw_features_json" in body["items"][0]


def test_history_detail_endpoint_returns_404_for_unknown_analysis() -> None:
    with TestClient(app) as client:
        login(client)
        cleanup_analysis_tables()
        response = client.get("/history/999999")

    assert response.status_code == 404


def test_profile_analysis_validation_error_returns_422() -> None:
    with TestClient(app) as client:
        login(client)
        response = client.post("/analyze/profile", json={})

    assert response.status_code == 422


def test_profile_analysis_vk_error_returns_403() -> None:
    with TestClient(app) as client:
        login(client)
        with override_analysis_service(VkErrorService()):
            response = client.post("/analyze/profile", json={"profile_url": "https://vk.com/id1"})

    assert response.status_code == 403


def test_profile_analysis_feature_mapping_error_returns_422() -> None:
    with TestClient(app) as client:
        login(client)
        with override_analysis_service(FeatureErrorService()):
            response = client.post("/analyze/profile", json={"profile_url": "https://vk.com/id1"})

    assert response.status_code == 422


def test_post_comments_inference_error_returns_500() -> None:
    with TestClient(app) as client:
        login(client)
        with override_analysis_service(InferenceErrorService()):
            response = client.post("/analyze/post-comments", json={"post_url": "https://vk.com/wall-1_1"})

    assert response.status_code == 500
