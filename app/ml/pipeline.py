from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.ml.dataset import DatasetMetadata, TrainingDataset, load_training_dataset


class ModelManager:
    def __init__(self, dataset_path: Path, target_column: str, version: str):
        self.dataset_path = dataset_path
        self.version = version
        self.algorithm_name = "RandomForestClassifier"
        self.training_dataset: TrainingDataset = load_training_dataset(dataset_path, target_column)
        self.metadata: DatasetMetadata = self.training_dataset.metadata
        self.pipeline = self._build_pipeline()
        self.pipeline.fit(self.training_dataset.frame, self.training_dataset.target)

    def _build_pipeline(self) -> Pipeline:
        transformers = []
        if self.metadata.numeric_columns:
            transformers.append(
                (
                    "numeric",
                    Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                    self.metadata.numeric_columns,
                )
            )

        if self.metadata.categorical_columns:
            transformers.append(
                (
                    "categorical",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    self.metadata.categorical_columns,
                )
            )

        preprocessor = ColumnTransformer(transformers=transformers)
        classifier = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        )
        return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])

    def prepare_features(self, rows: List[Dict[str, Any]]) -> pd.DataFrame:
        frame = pd.DataFrame(rows)
        for column in self.metadata.feature_columns:
            if column not in frame.columns:
                frame[column] = None

        for column in self.metadata.numeric_columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        for column in self.metadata.categorical_columns:
            frame[column] = frame[column].astype("string").fillna("Unknown")

        return frame[self.metadata.feature_columns]

    def predict_many(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        frame = self.prepare_features(rows)
        probabilities = self.pipeline.predict_proba(frame)
        labels = self.pipeline.predict(frame)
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
