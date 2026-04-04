from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import Base
from app.db.models import (
    ANALYSIS_STATUS_COMPLETED,
    ANALYSIS_TYPE_POST_COMMENTS,
    ModelVersion,
    User,
)
from app.db.repositories import AnalysisRepository
from app.ml.feature_mapping import FeatureCompatibilityResult, FeatureMappingResult
from app.ml.predict import PredictionResult
from app.schemas.analysis import PostCommentsAnalyzeSummary
from app.services.auth_service import hash_password


def build_session() -> Session:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    return session_factory()


def test_analysis_repository_saves_request_items_and_summary() -> None:
    db = build_session()

    user = User(
        username="analyst",
        password_hash=hash_password("secret"),
        role="analyst",
        is_active=True,
    )
    model = ModelVersion(
        version="v1.0.0",
        algorithm="HistGradientBoostingClassifier",
        dataset_path="dataset/bots_vs_users.csv",
        feature_columns=["feature_a", "feature_b"],
        numeric_columns=["feature_a"],
        categorical_columns=["feature_b"],
        is_active=True,
    )
    db.add_all([user, model])
    db.commit()
    db.refresh(user)
    db.refresh(model)

    repository = AnalysisRepository(db)
    analysis = repository.create_analysis(
        analysis_type=ANALYSIS_TYPE_POST_COMMENTS,
        source_kind="post_url",
        source_url="https://vk.com/wall-1_1",
        model_record=model,
        requested_by_user_id=user.id,
    )

    mapped_result = FeatureMappingResult(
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

    prediction = PredictionResult(
        predicted_label="human",
        bot_probability=0.125,
        used_model_version="v1.0.0",
        missing_features_count=1,
        timestamp=datetime.now(timezone.utc),
    )

    repository.add_analysis_item(
        analysis=analysis,
        item_index=0,
        vk_user_id=123,
        mapped_result=mapped_result,
        prediction=prediction,
        raw_profile_json={"id": 123},
    )
    summary = PostCommentsAnalyzeSummary(
        total_users=1,
        bots_count=0,
        humans_count=1,
        bots_ratio=0.0,
    )
    repository.save_post_summary(analysis, summary, avg_bot_probability=0.125)
    repository.mark_completed(analysis)
    db.commit()
    db.refresh(analysis)

    assert analysis.status == ANALYSIS_STATUS_COMPLETED
    assert analysis.requested_by_user_id == user.id
    assert analysis.post_summary is not None
    assert analysis.post_summary.total_users == 1
    assert analysis.post_summary.avg_bot_probability == 0.125
    assert len(analysis.items) == 1
    assert analysis.items[0].features_json == {"feature_a": 1.0, "feature_b": None}
    assert analysis.items[0].raw_features_json == {"feature_a": 1.0, "feature_b": None}
    assert analysis.items[0].feature_vector_json == {"feature_a": 1.0, "feature_b": None}
    assert analysis.items[0].predicted_at is not None
