import os
from datetime import datetime, timezone

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

os.environ["DATABASE_URL"] = "sqlite://"

from app.core.config import settings  # noqa: E402
from app.db.init_db import create_db_and_tables  # noqa: E402
from app.db.models import Analysis, AnalysisItem, AnalystReview, ModelVersion, PostCommentsAnalysisSummary, User  # noqa: E402
from app.db.repositories import AnalysisRepository  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402
from app.ml.feature_mapping import FeatureCompatibilityResult, FeatureMappingResult  # noqa: E402
from app.ml.predict import PredictionResult  # noqa: E402


def login(client: TestClient) -> None:
    response = client.post(
        "/login",
        data={"username": "analyst", "password": "analyst123"},
        follow_redirects=False,
    )
    assert response.status_code == 303


def cleanup_analysis_tables() -> None:
    create_db_and_tables()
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


def seed_many_profile_analyses(count: int) -> None:
    cleanup_analysis_tables()
    with SessionLocal() as db:
        model = db.scalar(select(ModelVersion).limit(1))
        analyst = db.scalar(select(User).where(User.username == "analyst"))
        assert model is not None
        assert analyst is not None

        repository = AnalysisRepository(db)
        for index in range(count):
            analysis = repository.create_analysis(
                analysis_type="single_profile",
                source_kind="profile_url",
                source_url=f"https://vk.com/id{100000 + index}",
                model_record=model,
                requested_by_user_id=analyst.id,
            )
            repository.add_analysis_item(
                analysis=analysis,
                item_index=0,
                vk_user_id=100000 + index,
                mapped_result=build_mapped_result(),
                prediction=PredictionResult(
                    predicted_label="human",
                    bot_probability=0.1,
                    used_model_version=model.version,
                    missing_features_count=1,
                    timestamp=datetime.now(timezone.utc),
                ),
                raw_profile_json={"id": 100000 + index},
            )
            repository.mark_completed(analysis)
        db.commit()


def test_history_page_allows_navigation_to_older_results() -> None:
    with TestClient(app) as client:
        login(client)
        seed_many_profile_analyses(settings.history_limit + 5)
        first_page = client.get("/history-page?page=1")
        second_page = client.get("/history-page?page=2")

    assert first_page.status_code == 200
    assert second_page.status_code == 200
    assert "Страница 1 из 2" in first_page.text
    assert "Страница 2 из 2" in second_page.text
    assert "/results/" in second_page.text
    assert "/export.csv" in second_page.text
