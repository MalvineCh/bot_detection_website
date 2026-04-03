from pathlib import Path

from app.ml.dataset import load_training_dataset
from app.ml.pipeline import ModelManager


def test_target_column_is_detected_automatically() -> None:
    dataset = load_training_dataset(Path("dataset/bots_vs_users.csv"))
    assert dataset.metadata.target_column == "target"
    assert len(dataset.metadata.feature_columns) == 59


def test_model_artifact_can_be_loaded() -> None:
    manager = ModelManager.from_artifact(Path("app/ml/artifacts"))
    assert manager.algorithm_name in {
        "LogisticRegression",
        "RandomForestClassifier",
        "HistGradientBoostingClassifier",
    }
    assert len(manager.metadata.feature_columns) == 59
