from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ml.dataset import DatasetMetadata, UNKNOWN_TOKEN


PIPELINE_FILENAME = "model_pipeline.joblib"
METADATA_FILENAME = "model_metadata.json"


@dataclass
class ModelArtifactMetadata:
    version: str
    algorithm_name: str
    target_column: str
    feature_columns: List[str]
    numeric_columns: List[str]
    categorical_columns: List[str]
    dataset_path: str
    trained_at: str
    test_size: float
    random_state: int
    selected_metrics: Dict[str, float]
    candidate_metrics: Dict[str, Dict[str, float]]


def build_preprocessor(metadata: DatasetMetadata) -> ColumnTransformer:
    """Строит единый препроцессор для числовых и категориальных признаков."""
    transformers = []

    if metadata.numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                metadata.numeric_columns,
            )
        )

    if metadata.categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                metadata.categorical_columns,
            )
        )

    return ColumnTransformer(transformers=transformers)


def build_candidate_estimators(random_state: int) -> Dict[str, Any]:
    """Возвращает набор моделей-кандидатов для сравнения."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            class_weight="balanced",
        ),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
            random_state=random_state,
        ),
    }


def create_pipeline(metadata: DatasetMetadata, estimator: Any) -> Pipeline:
    """Собирает конвейер обработки данных и классификатор."""
    preprocessor = build_preprocessor(metadata)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


class ModelManager:
    """Загружает обученный артефакт и предоставляет единый интерфейс предсказаний."""

    def __init__(
        self,
        pipeline: Pipeline,
        metadata: ModelArtifactMetadata,
        artifact_dir: Path,
    ):
        self.pipeline = pipeline
        self.artifact_dir = artifact_dir
        self.version = metadata.version
        self.algorithm_name = metadata.algorithm_name
        self.dataset_path = Path(metadata.dataset_path)
        self.metadata = DatasetMetadata(
            feature_columns=metadata.feature_columns,
            numeric_columns=metadata.numeric_columns,
            categorical_columns=metadata.categorical_columns,
            target_column=metadata.target_column,
        )
        self.artifact_metadata = metadata

    @classmethod
    def from_artifact(cls, artifact_dir: Path) -> "ModelManager":
        """Загружает обученную модель и метаданные из каталога артефактов."""
        pipeline_path = artifact_dir / PIPELINE_FILENAME
        metadata_path = artifact_dir / METADATA_FILENAME

        if not pipeline_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                "Артефакты модели не найдены. Сначала выполните обучение через python -m app.ml.train."
            )

        pipeline = joblib.load(pipeline_path)
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata_payload = json.load(file)
        metadata = ModelArtifactMetadata(**metadata_payload)
        return cls(pipeline=pipeline, metadata=metadata, artifact_dir=artifact_dir)

    def prepare_features(self, rows: List[Dict[str, Any]]) -> pd.DataFrame:
        """Приводит входные данные к ожидаемому набору признаков обученной модели."""
        frame = pd.DataFrame(rows)
        return self.prepare_feature_frame(frame)

    def prepare_feature_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Приводит DataFrame к ожидаемой схеме и типам обученной модели."""
        for column in self.metadata.feature_columns:
            if column not in frame.columns:
                frame[column] = None

        for column in self.metadata.numeric_columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        for column in self.metadata.categorical_columns:
            frame[column] = frame[column].astype("string").fillna(UNKNOWN_TOKEN)

        return frame[self.metadata.feature_columns]

    def predict_frame(self, frame: pd.DataFrame) -> List[Dict[str, Any]]:
        """Выполняет предсказание для DataFrame, уже сформированного feature mapper'ом."""
        prepared_frame = self.prepare_feature_frame(frame.copy())
        probabilities = self.pipeline.predict_proba(prepared_frame)
        labels = self.pipeline.predict(prepared_frame)
        results: List[Dict[str, Any]] = []
        for predicted_label, probability_row in zip(labels, probabilities):
            bot_probability = float(probability_row[1]) if len(probability_row) > 1 else float(probability_row[0])
            results.append(
                {
                    "predicted_label": "bot" if int(predicted_label) == 1 else "human",
                    "bot_probability": round(bot_probability, 4),
                }
            )
        return results

    def predict_many(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Выполняет предсказание для нескольких записей и возвращает результат в формате API."""
        frame = self.prepare_features(rows)
        return self.predict_frame(frame)


def save_artifacts(
    pipeline: Pipeline,
    artifact_metadata: ModelArtifactMetadata,
    artifact_dir: Path,
) -> None:
    """Сохраняет обученный конвейер и метаданные модели в каталог артефактов."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = artifact_dir / PIPELINE_FILENAME
    metadata_path = artifact_dir / METADATA_FILENAME

    joblib.dump(pipeline, pipeline_path)
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(asdict(artifact_metadata), file, ensure_ascii=False, indent=2)


def build_artifact_metadata(
    version: str,
    algorithm_name: str,
    metadata: DatasetMetadata,
    dataset_path: Path,
    test_size: float,
    random_state: int,
    selected_metrics: Dict[str, float],
    candidate_metrics: Dict[str, Dict[str, float]],
) -> ModelArtifactMetadata:
    """Формирует метаданные для сохранения вместе с обученной моделью."""
    return ModelArtifactMetadata(
        version=version,
        algorithm_name=algorithm_name,
        target_column=metadata.target_column,
        feature_columns=metadata.feature_columns,
        numeric_columns=metadata.numeric_columns,
        categorical_columns=metadata.categorical_columns,
        dataset_path=str(dataset_path),
        trained_at=datetime.utcnow().isoformat(),
        test_size=test_size,
        random_state=random_state,
        selected_metrics=selected_metrics,
        candidate_metrics=candidate_metrics,
    )
