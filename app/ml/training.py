from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from app.ml.dataset import DatasetMetadata, TrainingDataset, load_training_dataset
from app.ml.pipeline import (
    build_artifact_metadata,
    build_candidate_estimators,
    create_pipeline,
    save_artifacts,
)


@dataclass
class CandidateResult:
    model_name: str
    metrics: Dict[str, float]
    pipeline: object


@dataclass
class TrainingResult:
    metadata: DatasetMetadata
    selected_model_name: str
    selected_metrics: Dict[str, float]
    candidate_metrics: Dict[str, Dict[str, float]]
    trained_pipeline: object
    artifact_dir: Path


def evaluate_predictions(y_true, y_pred) -> Dict[str, float]:
    """Вычисляет базовый набор метрик бинарной классификации."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def select_best_result(results: List[CandidateResult]) -> CandidateResult:
    """Выбирает лучшую модель по F1 с детерминированным правилом разрешения равенства."""
    return sorted(
        results,
        key=lambda item: (
            item.metrics["f1"],
            item.metrics["recall"],
            item.metrics["precision"],
            item.metrics["accuracy"],
        ),
        reverse=True,
    )[0]


def train_and_save_model(
    dataset_path: Path,
    artifact_dir: Path,
    version: str,
    target_column: Optional[str],
    test_size: float,
    random_state: int,
) -> TrainingResult:
    """Обучает несколько моделей, выбирает лучшую и сохраняет артефакты."""
    training_dataset: TrainingDataset = load_training_dataset(dataset_path, target_column=target_column)

    x_train, x_test, y_train, y_test = train_test_split(
        training_dataset.frame,
        training_dataset.target,
        test_size=test_size,
        random_state=random_state,
        stratify=training_dataset.target,
    )

    candidate_results: List[CandidateResult] = []
    estimators = build_candidate_estimators(random_state=random_state)
    for model_name, estimator in estimators.items():
        pipeline = create_pipeline(training_dataset.metadata, estimator)
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        metrics = evaluate_predictions(y_test, predicted)
        candidate_results.append(
            CandidateResult(
                model_name=model_name,
                metrics=metrics,
                pipeline=pipeline,
            )
        )

    best_result = select_best_result(candidate_results)
    candidate_metrics = {
        result.model_name: result.metrics
        for result in candidate_results
    }

    artifact_metadata = build_artifact_metadata(
        version=version,
        algorithm_name=best_result.model_name,
        metadata=training_dataset.metadata,
        dataset_path=dataset_path,
        test_size=test_size,
        random_state=random_state,
        selected_metrics=best_result.metrics,
        candidate_metrics=candidate_metrics,
    )
    save_artifacts(
        pipeline=best_result.pipeline,
        artifact_metadata=artifact_metadata,
        artifact_dir=artifact_dir,
    )

    return TrainingResult(
        metadata=training_dataset.metadata,
        selected_model_name=best_result.model_name,
        selected_metrics=best_result.metrics,
        candidate_metrics=candidate_metrics,
        trained_pipeline=best_result.pipeline,
        artifact_dir=artifact_dir,
    )


def build_evaluation_split(
    dataset_path: Path,
    target_column: Optional[str],
    test_size: float,
    random_state: int,
) -> Tuple[TrainingDataset, object, object, object, object]:
    """Подготавливает ту же отложенную выборку, которая используется при обучении."""
    training_dataset = load_training_dataset(dataset_path, target_column=target_column)
    x_train, x_test, y_train, y_test = train_test_split(
        training_dataset.frame,
        training_dataset.target,
        test_size=test_size,
        random_state=random_state,
        stratify=training_dataset.target,
    )
    return training_dataset, x_train, x_test, y_train, y_test
