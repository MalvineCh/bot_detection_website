from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from sqlalchemy.orm import Session

from app.db.models import (
    ANALYSIS_TYPE_POST_COMMENTS,
    ANALYSIS_TYPE_SINGLE_PROFILE,
    SOURCE_KIND_POST_URL,
    SOURCE_KIND_PROFILE_URL,
    ModelVersion,
)
from app.db.repositories import AnalysisRepository
from app.ml.feature_mapping import VkFeatureMapper
from app.ml.predict import ArtifactPredictor, PredictionResult
from app.ml.pipeline import ModelManager
from app.schemas.analysis import (
    AnalysisItemResult,
    PostCommentsAnalyzeResponse,
    PostCommentsAnalyzeSummary,
    ProfileAnalyzeResponse,
)
from app.services.vk_client import VkDataProvider
from app.services.url_parser import parse_post_url, parse_profile_url


@dataclass
class AnalysisService:
    vk_client: VkDataProvider
    model_manager: ModelManager
    model_record: ModelVersion

    def __post_init__(self) -> None:
        self.feature_mapper = VkFeatureMapper(self.model_manager.metadata)
        self.predictor = ArtifactPredictor(self.model_manager)

    def analyze_profile(
        self,
        db: Session,
        profile_url: str,
        requested_by_user_id: Optional[int] = None,
    ) -> ProfileAnalyzeResponse:
        parsed = parse_profile_url(profile_url)
        repository = AnalysisRepository(db)
        analysis = repository.create_analysis(
            analysis_type=ANALYSIS_TYPE_SINGLE_PROFILE,
            source_kind=SOURCE_KIND_PROFILE_URL,
            source_url=parsed.normalized_url,
            model_record=self.model_record,
            requested_by_user_id=requested_by_user_id,
        )

        try:
            bundle = self.vk_client.get_user_profile_by_url(parsed.normalized_url)
            mapped = self.feature_mapper.map_profile(bundle.profile, bundle.wall_metrics)
            prediction = self.predictor.predict_single(mapped)
            vk_user_id = self._extract_vk_user_id(bundle.profile)

            repository.add_analysis_item(
                analysis=analysis,
                item_index=0,
                vk_user_id=vk_user_id,
                mapped_result=mapped,
                prediction=prediction,
                raw_profile_json=bundle.profile,
            )
            repository.mark_completed(analysis)
            db.commit()
            db.refresh(analysis)
        except Exception as error:
            repository.mark_failed(analysis, str(error))
            db.commit()
            raise

        return ProfileAnalyzeResponse(
            analysis_id=analysis.id,
            analysis_type=analysis.analysis_type,
            source_kind=analysis.source_kind,
            source_url=analysis.source_url,
            model_version=analysis.model_version,
            status=analysis.status,
            result=self._build_analysis_item_result(vk_user_id, prediction),
            created_at=analysis.created_at,
            completed_at=analysis.completed_at,
        )

    def analyze_post_comments(
        self,
        db: Session,
        post_url: str,
        requested_by_user_id: Optional[int] = None,
    ) -> PostCommentsAnalyzeResponse:
        parsed = parse_post_url(post_url)
        repository = AnalysisRepository(db)
        analysis = repository.create_analysis(
            analysis_type=ANALYSIS_TYPE_POST_COMMENTS,
            source_kind=SOURCE_KIND_POST_URL,
            source_url=parsed.normalized_url,
            model_record=self.model_record,
            requested_by_user_id=requested_by_user_id,
        )

        try:
            commenter_bundles = self.vk_client.get_post_commenters_by_url(parsed.normalized_url)
            mapped_rows = [
                self.feature_mapper.map_profile(bundle.profile, bundle.wall_metrics)
                for bundle in commenter_bundles
            ]
            predictions = self.predictor.predict_many(mapped_rows)

            results = []
            bot_count = 0

            for item_index, (bundle, mapped, prediction) in enumerate(
                zip(commenter_bundles, mapped_rows, predictions)
            ):
                vk_user_id = self._extract_vk_user_id(bundle.profile)

                if prediction.predicted_label == "bot":
                    bot_count += 1

                repository.add_analysis_item(
                    analysis=analysis,
                    item_index=item_index,
                    vk_user_id=vk_user_id,
                    mapped_result=mapped,
                    prediction=prediction,
                    raw_profile_json=bundle.profile,
                )
                results.append(self._build_analysis_item_result(vk_user_id, prediction))

            total_users = len(results)
            humans_count = total_users - bot_count
            summary = PostCommentsAnalyzeSummary(
                total_users=total_users,
                bots_count=bot_count,
                humans_count=humans_count,
                bots_ratio=round(bot_count / total_users, 4) if total_users else 0.0,
                avg_bot_probability=None,
            )
            avg_bot_probability = self._calculate_average_bot_probability(predictions)
            repository.save_post_summary(analysis, summary, avg_bot_probability)
            summary.avg_bot_probability = avg_bot_probability
            repository.mark_completed(analysis)
            db.commit()
            db.refresh(analysis)
        except Exception as error:
            repository.mark_failed(analysis, str(error))
            db.commit()
            raise

        return PostCommentsAnalyzeResponse(
            analysis_id=analysis.id,
            analysis_type=analysis.analysis_type,
            source_kind=analysis.source_kind,
            source_url=analysis.source_url,
            model_version=analysis.model_version,
            status=analysis.status,
            summary=summary,
            results=results,
            created_at=analysis.created_at,
            completed_at=analysis.completed_at,
        )

    def _extract_vk_user_id(self, profile: dict) -> int:
        raw_value = profile.get("id")
        if raw_value is None:
            raise ValueError("В ответе VK отсутствует идентификатор пользователя.")
        return int(raw_value)

    def _build_analysis_item_result(
        self,
        vk_user_id: int,
        prediction: PredictionResult,
    ) -> AnalysisItemResult:
        return AnalysisItemResult(
            vk_user_id=vk_user_id,
            predicted_label=prediction.predicted_label,
            bot_probability=prediction.bot_probability,
            used_model_version=prediction.used_model_version,
            missing_features_count=prediction.missing_features_count,
            timestamp=prediction.timestamp,
        )

    def _calculate_average_bot_probability(self, predictions: List[PredictionResult]) -> Optional[float]:
        if not predictions:
            return None
        total = sum(prediction.bot_probability for prediction in predictions)
        return round(total / len(predictions), 4)
