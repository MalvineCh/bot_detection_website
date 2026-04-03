from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd


UNKNOWN_TOKEN = "Unknown"
TARGET_CANDIDATE_NAMES = [
    "target",
    "label",
    "class",
    "is_bot",
    "bot",
    "y",
]


@dataclass
class DatasetMetadata:
    feature_columns: List[str]
    numeric_columns: List[str]
    categorical_columns: List[str]
    target_column: str


@dataclass
class TrainingDataset:
    frame: pd.DataFrame
    target: pd.Series
    metadata: DatasetMetadata


def detect_target_column(frame: pd.DataFrame, target_column: Optional[str] = None) -> str:
    """Определяет целевую колонку по имени или по безопасным соглашениям."""
    if target_column is not None:
        if target_column not in frame.columns:
            raise ValueError(f"Целевая колонка '{target_column}' не найдена в датасете.")
        return target_column

    matched_columns = [
        column
        for column in frame.columns
        if column.strip().lower() in TARGET_CANDIDATE_NAMES
    ]
    if len(matched_columns) == 1:
        return matched_columns[0]

    if len(matched_columns) > 1:
        raise ValueError(
            "Целевая колонка определяется неоднозначно. Укажите её через параметр --target-column."
        )

    raise ValueError(
        "Не удалось автоматически определить целевую колонку. Укажите её через параметр --target-column."
    )


def _is_numeric_feature(series: pd.Series) -> bool:
    raw = series.dropna()
    if raw.empty:
        return False

    without_unknown = raw.astype("string").replace(UNKNOWN_TOKEN, pd.NA).dropna()
    if without_unknown.empty:
        return False

    coerced = pd.to_numeric(without_unknown, errors="coerce")
    return int(coerced.notna().sum()) == int(without_unknown.shape[0])


def prepare_training_dataset(frame: pd.DataFrame, target_column: str) -> TrainingDataset:
    """Подготавливает датасет к обучению: разделяет признаки и целевую колонку."""
    if target_column not in frame.columns:
        raise ValueError(f"Целевая колонка '{target_column}' не найдена в датасете.")

    feature_columns = [column for column in frame.columns if column != target_column]
    numeric_columns: List[str] = []
    categorical_columns: List[str] = []

    processed = pd.DataFrame(index=frame.index)
    for column in feature_columns:
        series = frame[column]
        if _is_numeric_feature(series):
            numeric_columns.append(column)
            processed[column] = pd.to_numeric(
                series.astype("string").replace(UNKNOWN_TOKEN, pd.NA),
                errors="coerce",
            )
        else:
            categorical_columns.append(column)
            processed[column] = series.astype("string").fillna(UNKNOWN_TOKEN)

    target = pd.to_numeric(frame[target_column], errors="raise").astype(int)
    unique_target_values = sorted(target.dropna().unique().tolist())
    if unique_target_values != [0, 1]:
        raise ValueError(
            "Ожидается бинарная целевая колонка со значениями 0 и 1."
        )

    metadata = DatasetMetadata(
        feature_columns=feature_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        target_column=target_column,
    )
    return TrainingDataset(frame=processed, target=target, metadata=metadata)


def load_training_dataset(dataset_path: Path, target_column: Optional[str] = None) -> TrainingDataset:
    """Загружает CSV и подготавливает его для обучения модели."""
    frame = pd.read_csv(dataset_path)
    resolved_target_column = detect_target_column(frame, target_column=target_column)
    return prepare_training_dataset(frame, resolved_target_column)
