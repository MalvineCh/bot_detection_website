import json
from pathlib import Path

import pandas as pd

from app.ml.feature_mapping import VkFeatureMapper, validate_feature_compatibility
from app.ml.pipeline import ModelManager


def build_mapper() -> VkFeatureMapper:
    manager = ModelManager.from_artifact(Path("app/ml/artifacts"))
    return VkFeatureMapper(manager.metadata)


def build_full_profile() -> dict:
    with Path("project_context/vk_profile_example.json").open("r", encoding="utf-8") as file:
        profile = json.load(file)

    profile.update(
        {
            "can_post": 1,
            "can_write_private_message": 1,
            "site": "https://example.com",
            "nickname": "ivan",
            "maiden_name": "Ivanova",
            "contacts": {"mobile_phone": "+79000000000"},
            "wall_default": "owner",
            "interests": "analytics",
            "books": "book",
            "tv": "tv",
            "quotes": "quote",
            "about": "about",
            "games": "games",
            "movies": "movies",
            "activities": "activities",
            "music": "music",
            "can_send_friend_request": 1,
            "can_invite_to_chats": 1,
            "blacklisted": 0,
            "is_service": 0,
            "career": [{"company": "Example"}],
            "military": [{"unit": "Example"}],
            "home_town": "Moscow",
            "relation": 1,
            "universities": [{"id": 1}],
            "schools": [{"id": 2}],
            "relatives": [{"id": 3}],
            "occupation": {"type": "work"},
            "personal": {"smoking": 1},
        }
    )
    return profile


def build_wall_metrics() -> dict:
    return {
        "posts_count": 10,
        "avg_likes": 3.5,
        "links_ratio": 0.1,
        "hashtags_ratio": 0.05,
        "avg_keywords": 5.0,
        "avg_text_length": 120.0,
        "attachments_ratio": 0.7,
        "avg_comments": 2.0,
        "reposts_ratio": 0.2,
        "ads_ratio": 0.0,
        "avg_views": 100.0,
        "posting_frequency_days": 3.5,
        "phone_numbers_ratio": 0.0,
        "avg_text_uniqueness": 0.85,
    }


def test_feature_mapper_handles_full_profile() -> None:
    mapper = build_mapper()
    result = mapper.map_profile(build_full_profile(), build_wall_metrics())

    assert result.feature_frame.shape == (1, 59)
    assert result.compatibility.is_compatible is True
    assert list(result.feature_frame.columns) == mapper.expected_features
    assert result.feature_frame.iloc[0]["city"] == "Moscow"
    assert result.feature_frame.iloc[0]["has_birth_date"] == 1.0
    assert result.missing_features_count == 0


def test_feature_mapper_handles_partial_profile() -> None:
    mapper = build_mapper()
    profile = {
        "id": 1,
        "first_name": "Ivan",
        "last_name": "Ivanov",
        "screen_name": "ivanov",
    }
    result = mapper.map_profile(profile, {})

    assert result.compatibility.is_compatible is True
    assert result.feature_frame.iloc[0]["has_first_name"] == 1.0
    assert result.feature_frame.iloc[0]["posts_count"] != result.feature_frame.iloc[0]["posts_count"]
    assert result.missing_features_count > 0
    assert "avg_text_length" in result.missing_features


def test_feature_mapper_ignores_unknown_fields() -> None:
    mapper = build_mapper()
    profile = build_full_profile()
    profile["unexpected_field"] = "value"
    profile["another_unknown"] = {"nested": True}
    result = mapper.map_profile(profile, build_wall_metrics())

    assert result.compatibility.is_compatible is True
    assert "unexpected_field" in result.unmapped_source_fields
    assert "another_unknown" in result.unmapped_source_fields


def test_feature_mapper_handles_empty_profile() -> None:
    mapper = build_mapper()
    result = mapper.map_profile({}, {})

    assert result.compatibility.is_compatible is True
    assert result.missing_features_count == len(mapper.expected_features)
    assert result.feature_frame.shape == (1, len(mapper.expected_features))


def test_to_storage_dict_replaces_nan_with_none() -> None:
    mapper = build_mapper()
    result = mapper.map_profile(
        {
            "id": 1,
            "first_name": "Ivan",
            "last_name": "Ivanov",
            "screen_name": "ivanov",
        },
        {},
    )

    storage_dict = result.to_storage_dict()

    assert storage_dict["has_first_name"] == 1.0
    assert storage_dict["can_post_on_wall"] is None
    assert storage_dict["posts_count"] is None


def test_validate_feature_compatibility_detects_wrong_order() -> None:
    mapper = build_mapper()
    frame = pd.DataFrame([[1, 2]], columns=["has_birth_date", "has_domain"])
    compatibility = validate_feature_compatibility(frame, ["has_domain", "has_birth_date"])

    assert compatibility.is_compatible is False
    assert compatibility.order_matches is False
