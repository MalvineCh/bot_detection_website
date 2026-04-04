import os
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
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
from app.db.init_db import create_db_and_tables  # noqa: E402
from app.db.repositories import AnalysisRepository  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402
from app.api.endpoints.web import _csv_missing_features, _sorted_analysis_items  # noqa: E402
from app.main import app  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.ml.feature_mapping import FeatureCompatibilityResult, FeatureMappingResult  # noqa: E402
from app.ml.predict import PredictionResult  # noqa: E402
from app.schemas.analysis import PostCommentsAnalyzeSummary  # noqa: E402


def login(client: TestClient, username: str, password: str) -> None:
    response = client.post(
        "/login",
        data={"username": username, "password": password},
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


def seed_post_analysis() -> Tuple[int, int, int]:
    cleanup_analysis_tables()
    with SessionLocal() as db:
        model = db.scalar(select(ModelVersion).limit(1))
        analyst = db.scalar(select(User).where(User.username == "analyst"))
        assert model is not None
        assert analyst is not None

        repository = AnalysisRepository(db)
        analysis = repository.create_analysis(
            analysis_type="post_comments",
            source_kind="post_url",
            source_url="https://vk.com/wall-1_1",
            model_record=model,
            requested_by_user_id=analyst.id,
        )

        first_item = repository.add_analysis_item(
            analysis=analysis,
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
            raw_profile_json={"id": 200001, "first_name": "Иван", "last_name": "Иванов"},
        )
        second_item = repository.add_analysis_item(
            analysis=analysis,
            item_index=1,
            vk_user_id=200002,
            mapped_result=build_mapped_result(),
            prediction=PredictionResult(
                predicted_label="bot",
                bot_probability=0.91,
                used_model_version=model.version,
                missing_features_count=1,
                timestamp=datetime.now(timezone.utc),
            ),
            raw_profile_json={"id": 200002, "screen_name": "id200002"},
        )
        repository.save_post_summary(
            analysis,
            PostCommentsAnalyzeSummary(
                total_users=2,
                bots_count=1,
                humans_count=1,
                bots_ratio=0.5,
                avg_bot_probability=0.555,
            ),
            avg_bot_probability=0.555,
        )
        repository.mark_completed(analysis)
        db.commit()

        return analysis.id, first_item.id, second_item.id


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


@contextmanager
def client_with_login(username: str = "analyst", password: str = "analyst123"):
    with TestClient(app) as client:
        login(client, username, password)
        yield client


def test_index_page_shows_history_links() -> None:
    with client_with_login() as client:
        analysis_id, _, _ = seed_post_analysis()
        response = client.get("/")

    assert response.status_code == 200
    assert f"/results/{analysis_id}" in response.text
    assert f"/results/{analysis_id}/export.csv" in response.text


def test_analysis_result_page_shows_summary_and_items() -> None:
    with client_with_login() as client:
        analysis_id, _, _ = seed_post_analysis()
        response = client.get(f"/results/{analysis_id}")

    assert response.status_code == 200
    assert "https://vk.com/wall-1_1" in response.text
    assert "Индивидуальные результаты пользователей" in response.text
    assert "Агрегированная статистика по анализу поста" in response.text
    assert "/results/{}/items/".format(analysis_id)[:-1] in response.text


def test_item_detail_confirmation_saves_review() -> None:
    with client_with_login() as client:
        analysis_id, item_id, _ = seed_post_analysis()
        response = client.post(
            f"/results/items/{item_id}/confirm",
            data={
                "next_url": f"/results/{analysis_id}/items/{item_id}",
                "comment": "Проверено аналитиком",
            },
            follow_redirects=False,
        )

    assert response.status_code == 303
    assert response.headers["location"] == f"/results/{analysis_id}/items/{item_id}"

    with SessionLocal() as db:
        review = db.scalar(select(AnalystReview).where(AnalystReview.analysis_item_id == item_id))
        assert review is not None
        assert review.confirmed_label == "human"
        assert review.comment == "Проверено аналитиком"


def test_export_csv_returns_attachment() -> None:
    with client_with_login() as client:
        analysis_id, _, _ = seed_post_analysis()
        response = client.get(f"/results/{analysis_id}/export.csv")

    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert f'filename="analysis_{analysis_id}.csv"' in response.headers["content-disposition"]
    assert "analysis_id" in response.text
    assert "200001" in response.text
    assert "200002" in response.text


def test_legacy_result_routes_remain_available() -> None:
    with client_with_login() as client:
        analysis_id, _, _ = seed_post_analysis()
        detail_response = client.get(f"/analyses/{analysis_id}")
        export_response = client.get(f"/analyses/{analysis_id}/export.csv")

    assert detail_response.status_code == 200
    assert export_response.status_code == 200
    assert "text/csv" in export_response.headers["content-type"]


def test_admin_page_requires_admin_role() -> None:
    with client_with_login() as client:
        response = client.get("/admin", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/"


def test_admin_page_is_available_for_admin() -> None:
    with client_with_login("admin", "admin123") as client:
        seed_post_analysis()
        response = client.get("/admin")

    assert response.status_code == 200
    assert "Пользователи системы" in response.text
    assert "Режим VK-клиента" in response.text


def test_sorted_analysis_items_handles_legacy_null_indexes() -> None:
    items = [
        SimpleNamespace(id=5, item_index=None),
        SimpleNamespace(id=3, item_index=0),
        SimpleNamespace(id=4, item_index=2),
    ]

    sorted_ids = [item.id for item in _sorted_analysis_items(items)]

    assert sorted_ids == [3, 4, 5]


def test_csv_missing_features_handles_legacy_null_value() -> None:
    item = SimpleNamespace(missing_features=None)

    assert _csv_missing_features(item) == ""
