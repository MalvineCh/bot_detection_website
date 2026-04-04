class AnalysisService:
    def __post_init__(self) -> None:
        self.feature_mapper = VkFeatureMapper(self.model_manager.metadata)
        self.predictor = ArtifactPredictor(self.model_manager)

    def analyze_profile(self, db: Session, profile_url: str) -> ProfileAnalyzeResponse:
        parsed = parse_profile_url(profile_url)
        bundle = self.vk_client.fetch_profile(parsed.normalized_url)
        mapped = self.feature_mapper.map_profile(bundle.profile, bundle.wall_metrics)
        prediction = self.predictor.predict_single(mapped)
        vk_user_id = self._extract_vk_user_id(bundle.profile)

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
