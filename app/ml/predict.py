from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.ml.feature_mapping import (
    FeatureMappingResult,
    validate_feature_compatibility,
)
from app.ml.pipeline import ModelManager


class InferenceError(Exception):
    """Базовое исключение inference-слоя."""


class ModelArtifactNotFoundError(InferenceError):
    """Вызывается, если артефакт модели не найден."""


class FeatureCompatibilityError(InferenceError):
    """Вызывается, если набор признаков несовместим с артефактом модели."""


class IncompleteInputDataError(InferenceError):
    """Вызывается, если входных данных недостаточно для безопасного предсказания."""


class PredictionExecutionError(InferenceError):
    """Вызывается, если модель не смогла выполнить предсказание."""


@dataclass
class PredictionResult:
    """Содержит нормализованный результат inference для одного пользователя."""

    predicted_label: str
    bot_probability: float
    used_model_version: str
    missing_features_count: int
    timestamp: datetime


class ArtifactPredictor:
    """Выполняет предсказание на основе сохранённого артефакта модели."""

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    @classmethod
    def from_artifact(cls, artifact_dir: Path) -> "ArtifactPredictor":
        """Создаёт predictor на основе сохранённых артефактов модели."""
        try:
            model_manager = ModelManager.from_artifact(artifact_dir)
        except FileNotFoundError as error:
            raise ModelArtifactNotFoundError(str(error)) from error
        return cls(model_manager=model_manager)

    def predict_single(self, mapped_result: FeatureMappingResult) -> PredictionResult:
        """Выполняет предсказание для одного уже сформированного набора признаков."""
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

    def predict_many(self, mapped_results: List[FeatureMappingResult]) -> List[PredictionResult]:
        """Выполняет пакетное предсказание для нескольких пользователей."""
        if not mapped_results:
            return []

        for index, mapped_result in enumerate(mapped_results):
            try:
                self._ensure_input_is_sufficient(mapped_result)
            except IncompleteInputDataError as error:
                raise IncompleteInputDataError(
                    "Недостаточно данных для предсказания пользователя с индексом "
                    f"{index}: {error}"
                ) from error

        combined_frame = pd.concat(
            [mapped_result.feature_frame for mapped_result in mapped_results],
            ignore_index=True,
        )
        prepared_frame = self._prepare_compatible_frame(combined_frame)
        raw_predictions = self._predict_frame(prepared_frame)
        timestamp = datetime.now(timezone.utc)

        results: List[PredictionResult] = []
        for mapped_result, raw_prediction in zip(mapped_results, raw_predictions):
            results.append(
                PredictionResult(
                    predicted_label=raw_prediction["predicted_label"],
                    bot_probability=raw_prediction["bot_probability"],
                    used_model_version=self.model_manager.version,
                    missing_features_count=mapped_result.missing_features_count,
                    timestamp=timestamp,
                )
            )
        return results

    def _prepare_compatible_frame(self, feature_frame: pd.DataFrame) -> pd.DataFrame:
        compatibility = validate_feature_compatibility(
            feature_frame,
            self.model_manager.metadata.feature_columns,
        )
        if not compatibility.is_compatible:
            raise FeatureCompatibilityError(
                "Сформированный набор признаков несовместим с моделью: "
                f"missing={compatibility.missing_columns}, "
                f"unexpected={compatibility.unexpected_columns}, "
                f"order_matches={compatibility.order_matches}."
            )
        return self.model_manager.prepare_feature_frame(feature_frame.copy())

    def _ensure_input_is_sufficient(self, mapped_result: FeatureMappingResult) -> None:
        total_features = len(self.model_manager.metadata.feature_columns)
        if mapped_result.missing_features_count >= total_features:
            raise IncompleteInputDataError(
                "Во входных данных отсутствуют все ожидаемые признаки модели."
            )

    def _predict_frame(self, prepared_frame: pd.DataFrame) -> List[Dict[str, Any]]:
        try:
            labels = self.model_manager.pipeline.predict(prepared_frame)
        except Exception as error:  # noqa: BLE001
            raise PredictionExecutionError(
                "Модель не смогла выполнить предсказание."
            ) from error

        probabilities = self._resolve_bot_probabilities(prepared_frame, labels)
        results: List[Dict[str, Any]] = []
        for predicted_label, bot_probability in zip(labels, probabilities):
            results.append(
                {
                    "predicted_label": "bot" if int(predicted_label) == 1 else "human",
                    "bot_probability": round(float(bot_probability), 4),
                }
            )
        return results

    def _resolve_bot_probabilities(
        self,
        prepared_frame: pd.DataFrame,
        labels: Any,
    ) -> np.ndarray:
        if hasattr(self.model_manager.pipeline, "predict_proba"):
            try:
                probabilities = self.model_manager.pipeline.predict_proba(prepared_frame)
                return self._extract_bot_probability_column(probabilities)
            except Exception as error:  # noqa: BLE001
                raise PredictionExecutionError(
                    "Модель не смогла вычислить вероятности классов."
                ) from error

        if hasattr(self.model_manager.pipeline, "decision_function"):
            try:
                decision_values = self.model_manager.pipeline.decision_function(prepared_frame)
                return self._decision_function_to_probability(decision_values)
            except Exception:
                pass

        return np.full(len(labels), 0.5, dtype=float)

    def _extract_bot_probability_column(self, probabilities: Any) -> np.ndarray:
        probability_matrix = np.asarray(probabilities, dtype=float)
        if probability_matrix.ndim == 1:
            return probability_matrix
        if probability_matrix.shape[1] == 1:
            return probability_matrix[:, 0]

        classes = getattr(self.model_manager.pipeline, "classes_", None)
        if classes is not None:
            classes_list = list(classes)
            if 1 in classes_list:
                return probability_matrix[:, classes_list.index(1)]
        return probability_matrix[:, min(1, probability_matrix.shape[1] - 1)]

    def _decision_function_to_probability(self, decision_values: Any) -> np.ndarray:
        values = np.asarray(decision_values, dtype=float)
        if values.ndim == 1:
            return 1.0 / (1.0 + np.exp(-values))

        shifted = values - np.max(values, axis=1, keepdims=True)
        exponents = np.exp(shifted)
        probabilities = exponents / np.sum(exponents, axis=1, keepdims=True)
        if probabilities.shape[1] == 1:
            return probabilities[:, 0]
        return probabilities[:, min(1, probabilities.shape[1] - 1)]
