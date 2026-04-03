class VkFeatureMapper:
    """Строго преобразует данные профиля VK в признаки, ожидаемые обученной моделью."""

    def __init__(self, metadata: DatasetMetadata):
        self.metadata = metadata
        self.expected_features = list(metadata.feature_columns)

    def map_profile(
        self,
        profile: Dict[str, Any],
        wall_metrics: Optional[Dict[str, Any]] = None,
    ) -> FeatureMappingResult:
        """Преобразует профиль VK в одну строку DataFrame в точной схеме модели."""
        profile = profile or {}
        wall_metrics = wall_metrics or {}
        row: Dict[str, Any] = {}
        missing_features: List[str] = []

        for feature_name in self.expected_features:
            value = self._compute_feature_value(feature_name, profile, wall_metrics)
            if self._is_missing_value(value):
                missing_features.append(feature_name)
                row[feature_name] = np.nan
            else:
                row[feature_name] = value

        feature_frame = pd.DataFrame([row], columns=self.expected_features)
        compatibility = validate_feature_compatibility(feature_frame, self.expected_features)

        return FeatureMappingResult(
            feature_frame=feature_frame,
            missing_features=missing_features,
            missing_features_count=len(missing_features),
            unmapped_source_fields=[],
            compatibility=compatibility,
        )
