from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd


UNKNOWN_TOKEN = "Unknown"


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


def _is_numeric_feature(series: pd.Series) -> bool:
    raw = series.dropna()
    if raw.empty:
        return False

    without_unknown = raw.astype("string").replace(UNKNOWN_TOKEN, pd.NA).dropna()
    if without_unknown.empty:
        return False

    coerced = pd.to_numeric(without_unknown, errors="coerce")
    return int(coerced.notna().sum()) == int(without_unknown.shape[0])


def load_training_dataset(dataset_path: Path, target_column: str) -> TrainingDataset:
    frame = pd.read_csv(dataset_path)
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' was not found in {dataset_path}.")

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
    metadata = DatasetMetadata(
        feature_columns=feature_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        target_column=target_column,
    )
    return TrainingDataset(frame=processed, target=target, metadata=metadata)
