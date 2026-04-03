from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.db.models import Analysis, AnalysisItem, ModelVersion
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

    def analyze_profile(self, db: Session, profile_url: str) -> ProfileAnalyzeResponse:
        parsed = parse_profile_url(profile_url)
        bundle = self.vk_client.fetch_profile(parsed.normalized_url)
        mapped = self.feature_mapper.map_profile(bundle.profile, bundle.wall_metrics)
        prediction = self.predictor.predict_single(mapped)
        vk_user_id = self._extract_vk_user_id(bundle.profile)

        analysis = Analysis(
            analysis_type="single_profile",
            source_url=parsed.normalized_url,
            model_version=self.model_manager.version,
            model_version_id=self.model_record.id,
        )
        db.add(analysis)
        db.flush()

        db.add(
            AnalysisItem(
                analysis_id=analysis.id,
                vk_user_id=vk_user_id,
                predicted_label=prediction.predicted_label,
                bot_probability=prediction.bot_probability,
                missing_features_count=prediction.missing_features_count,
                features_json=mapped.to_storage_dict(),
                missing_features=mapped.missing_features,
                raw_profile_json=bundle.profile,
            )
        )
        db.commit()
        db.refresh(analysis)

        return ProfileAnalyzeResponse(
            analysis_id=analysis.id,
            analysis_type=analysis.analysis_type,
            source_url=analysis.source_url,
            model_version=analysis.model_version,
            result=self._build_analysis_item_result(vk_user_id, prediction),
            created_at=analysis.created_at,
        )

    def analyze_post_comments(self, db: Session, post_url: str) -> PostCommentsAnalyzeResponse:
        parsed = parse_post_url(post_url)
        commenter_bundles = self.vk_client.fetch_post_commenters(parsed.normalized_url)

        mapped_rows = [
            self.feature_mapper.map_profile(bundle.profile, bundle.wall_metrics)
            for bundle in commenter_bundles
        ]
        predictions = self.predictor.predict_many(mapped_rows)

        results = []
        bot_count = 0

        analysis = Analysis(
            analysis_type="post_comments",
            source_url=parsed.normalized_url,
            model_version=self.model_manager.version,
            model_version_id=self.model_record.id,
        )
        db.add(analysis)
        db.flush()

        for bundle, mapped, prediction in zip(commenter_bundles, mapped_rows, predictions):
            vk_user_id = self._extract_vk_user_id(bundle.profile)

            if prediction.predicted_label == "bot":
                bot_count += 1

            item = AnalysisItem(
                analysis_id=analysis.id,
                vk_user_id=vk_user_id,
                predicted_label=prediction.predicted_label,
                bot_probability=prediction.bot_probability,
                missing_features_count=prediction.missing_features_count,
                features_json=mapped.to_storage_dict(),
                missing_features=mapped.missing_features,
                raw_profile_json=bundle.profile,
            )
            db.add(item)
            results.append(self._build_analysis_item_result(vk_user_id, prediction))

        total_users = len(results)
        humans_count = total_users - bot_count
        summary = PostCommentsAnalyzeSummary(
            total_users=total_users,
            bots_count=bot_count,
            humans_count=humans_count,
            bots_ratio=round(bot_count / total_users, 4) if total_users else 0.0,
        )

        analysis.summary_json = summary.model_dump()
        db.commit()
        db.refresh(analysis)

        return PostCommentsAnalyzeResponse(
            analysis_id=analysis.id,
            analysis_type=analysis.analysis_type,
            source_url=analysis.source_url,
            model_version=analysis.model_version,
            summary=summary,
            results=results,
            created_at=analysis.created_at,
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
