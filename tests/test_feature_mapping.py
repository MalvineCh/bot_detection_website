import json
from pathlib import Path

from app.ml.dataset import load_training_dataset
from app.ml.feature_mapping import VkFeatureMapper


def test_feature_mapper_generates_complete_feature_space() -> None:
    dataset = load_training_dataset(Path("dataset/bots_vs_users.csv"), "target")
    mapper = VkFeatureMapper(dataset.metadata)

    with Path("project_context/vk_profile_example.json").open("r", encoding="utf-8") as file:
        profile = json.load(file)

    result = mapper.map_profile(profile, {"posts_count": 10, "avg_likes": 3.5})

    assert set(result.features.keys()) == set(dataset.metadata.feature_columns)
    assert result.features["has_birth_date"] == 1.0
    assert result.features["city"] == "Moscow"
    assert "avg_text_length" in result.missing_features
