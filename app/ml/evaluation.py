from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

from app.core.config import settings
from app.ml.pipeline import ModelManager
from app.ml.training import build_evaluation_split


def build_parser() -> argparse.ArgumentParser:
    """Создаёт CLI-парсер для оценки сохранённой модели."""
    parser = argparse.ArgumentParser(description="Оценка обученной модели классификации пользователей VK.")
    parser.add_argument(
        "--dataset-path",
        default=str(settings.dataset_full_path),
        help="Путь к CSV-файлу с исходным датасетом.",
    )
    parser.add_argument(
        "--artifact-dir",
        default=str(settings.model_artifact_full_path),
        help="Каталог с сохранёнными артефактами модели.",
    )
    return parser


def main() -> None:
    """Загружает артефакт и выводит отчёт классификации и матрицу ошибок."""
    parser = build_parser()
    args = parser.parse_args()

    manager = ModelManager.from_artifact(Path(args.artifact_dir))
    training_dataset, _, x_test, _, y_test = build_evaluation_split(
        dataset_path=Path(args.dataset_path),
        target_column=manager.metadata.target_column,
        test_size=manager.artifact_metadata.test_size,
        random_state=manager.artifact_metadata.random_state,
    )

    predicted = manager.pipeline.predict(x_test)
    report = classification_report(y_test, predicted, digits=4, zero_division=0)
    matrix = confusion_matrix(y_test, predicted)

    print("Отчёт классификации:")
    print(report)
    print("Матрица ошибок:")
    print(matrix)
    print(f"Использована модель: {manager.algorithm_name}")
    print(f"Ожидаемые признаки: {len(training_dataset.metadata.feature_columns)}")


if __name__ == "__main__":
    main()
