from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

from sqlalchemy import desc, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import (
    ANALYSIS_STATUS_COMPLETED,
    ANALYSIS_STATUS_FAILED,
    ANALYSIS_STATUS_PENDING,
    Analysis,
    AnalysisItem,
    ModelVersion,
    PostCommentsAnalysisSummary,
)
from app.ml.feature_mapping import FeatureMappingResult
from app.ml.predict import PredictionResult
from app.schemas.analysis import PostCommentsAnalyzeSummary


@dataclass
class AnalysisRepository:
    """Инкапсулирует операции записи и чтения сущностей анализа."""

    db: Session

    def create_analysis(
        self,
        analysis_type: str,
        source_kind: str,
        source_url: str,
        model_record: ModelVersion,
        requested_by_user_id: Optional[int] = None,
    ) -> Analysis:
        analysis = Analysis(
            analysis_type=analysis_type,
            source_kind=source_kind,
            source_url=source_url,
            status=ANALYSIS_STATUS_PENDING,
            requested_by_user_id=requested_by_user_id,
            model_version_id=model_record.id,
            model_version=model_record.version,
        )
        self.db.add(analysis)
        self.db.flush()
        return analysis

    def add_analysis_item(
        self,
        analysis: Analysis,
        item_index: int,
        vk_user_id: int,
        mapped_result: FeatureMappingResult,
        prediction: PredictionResult,
        raw_profile_json: Dict,
    ) -> AnalysisItem:
        feature_payload = mapped_result.to_storage_dict()
        item = AnalysisItem(
            analysis_id=analysis.id,
            item_index=item_index,
            vk_user_id=vk_user_id,
            predicted_label=prediction.predicted_label,
            bot_probability=prediction.bot_probability,
            missing_features_count=prediction.missing_features_count,
            features_json=feature_payload,
            raw_features_json=feature_payload,
            feature_vector_json=feature_payload,
            missing_features=mapped_result.missing_features,
            raw_profile_json=raw_profile_json,
            predicted_at=prediction.timestamp,
        )
        self.db.add(item)
        return item

    def save_post_summary(
        self,
        analysis: Analysis,
        summary: PostCommentsAnalyzeSummary,
        avg_bot_probability: Optional[float],
    ) -> PostCommentsAnalysisSummary:
        post_summary = analysis.post_summary
        if post_summary is None:
            post_summary = PostCommentsAnalysisSummary(analysis_id=analysis.id)
            self.db.add(post_summary)

        post_summary.total_users = summary.total_users
        post_summary.bots_count = summary.bots_count
        post_summary.humans_count = summary.humans_count
        post_summary.bots_ratio = summary.bots_ratio
        post_summary.avg_bot_probability = avg_bot_probability
        analysis.summary_json = summary.model_dump()
        return post_summary

    def mark_completed(self, analysis: Analysis) -> None:
        analysis.status = ANALYSIS_STATUS_COMPLETED
        analysis.error_message = None
        analysis.completed_at = datetime.now(timezone.utc)

    def mark_failed(self, analysis: Analysis, error_message: str) -> None:
        analysis.status = ANALYSIS_STATUS_FAILED
        analysis.error_message = error_message
        analysis.completed_at = datetime.now(timezone.utc)

    def list_recent_analyses(self, limit: int) -> List[Analysis]:
        stmt = (
            select(Analysis)
            .options(
                selectinload(Analysis.items),
                selectinload(Analysis.post_summary),
                selectinload(Analysis.requested_by_user),
            )
            .order_by(desc(Analysis.created_at))
            .limit(limit)
        )
        return list(self.db.scalars(stmt).all())

    def get_analysis_by_id(self, analysis_id: int) -> Optional[Analysis]:
        stmt = (
            select(Analysis)
            .where(Analysis.id == analysis_id)
            .options(
                selectinload(Analysis.items).selectinload(AnalysisItem.analyst_review),
                selectinload(Analysis.post_summary),
                selectinload(Analysis.requested_by_user),
            )
        )
        return self.db.scalar(stmt)
