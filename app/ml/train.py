from __future__ import annotations

import argparse
from pathlib import Path

from app.core.config import settings
from app.ml.training import train_and_save_model


def build_parser() -> argparse.ArgumentParser:
    """Создаёт CLI-парсер для запуска обучения модели."""
    parser = argparse.ArgumentParser(description="Обучение модели классификации пользователей VK.")
    parser.add_argument(
        "--dataset-path",
        default=str(settings.dataset_full_path),
        help="Путь к CSV-файлу с обучающими данными.",
    )
    parser.add_argument(
        "--target-column",
        default=None,
        help="Имя целевой колонки. Если не указано, будет предпринята безопасная автоопределение.",
    )
    parser.add_argument(
        "--artifact-dir",
        default=str(settings.model_artifact_full_path),
        help="Каталог сохранения артефактов обученной модели.",
    )
    parser.add_argument(
        "--version",
        default=settings.model_version,
        help="Версия обучаемой модели.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Доля выборки для оценки на отложенной части данных.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Фиксированное случайное зерно.",
    )
    return parser


def main() -> None:
    """Запускает обучение и выводит краткую сводку по результатам."""
    parser = build_parser()
    args = parser.parse_args()

    result = train_and_save_model(
        dataset_path=Path(args.dataset_path),
        artifact_dir=Path(args.artifact_dir),
        version=args.version,
        target_column=args.target_column,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    print("Обучение завершено.")
    print(f"Лучшая модель: {result.selected_model_name}")
    print(f"Метрики лучшей модели: {result.selected_metrics}")
    print(f"Каталог артефактов: {result.artifact_dir}")


if __name__ == "__main__":
    main()
