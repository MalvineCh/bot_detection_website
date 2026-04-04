from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class PredictionResult:
    predicted_label: str
    bot_probability: float
    used_model_version: str
    missing_features_count: int
    timestamp: datetime


class ArtifactPredictor:
    """Выполняет предсказание на основе сохранённого артефакта модели."""

    def predict_single(self, mapped_result: FeatureMappingResult) -> PredictionResult:
        self._ensure_input_is_sufficient(mapped_result)
        prepared_frame = self._prepare_compatible_frame(mapped_result.feature_frame)
        raw_prediction = self._predict_frame(prepared_frame)[0]
        return PredictionResult(
            predicted_label=raw_prediction["predicted_label"],
            bot_probability=raw_prediction["bot_probability"],
            used_model_version=self.model_manager.version,
            missing_features_count=mapped_result.missing_features_count,
            timestamp=datetime.now(timezone.utc),
        )
