from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.ml.dataset import DatasetMetadata
from app.ml.feature_rules import FEATURE_RULES, FeatureRule


@dataclass
class FeatureCompatibilityResult:
    """Содержит результат проверки совместимости набора признаков с моделью."""

    is_compatible: bool
    missing_columns: List[str]
    unexpected_columns: List[str]
    order_matches: bool


@dataclass
class FeatureMappingResult:
    """Содержит результат строгого преобразования профиля VK в признаки модели."""

    feature_frame: pd.DataFrame
    missing_features: List[str]
    missing_features_count: int
    unmapped_source_fields: List[str]
    compatibility: FeatureCompatibilityResult

    @property
    def features(self) -> Dict[str, Any]:
        """Возвращает признаки в словарном виде для обратной совместимости."""
        return self.feature_frame.iloc[0].to_dict()

    def to_storage_dict(self) -> Dict[str, Any]:
        """Возвращает признаки в виде словаря, пригодного для сохранения в JSON."""
        storage_row: Dict[str, Any] = {}
        for key, value in self.feature_frame.iloc[0].to_dict().items():
            storage_row[key] = None if pd.isna(value) else value
        return storage_row


def validate_feature_compatibility(
    feature_frame: pd.DataFrame,
    expected_features: List[str],
) -> FeatureCompatibilityResult:
    """Проверяет совместимость сформированных признаков с ожидаемой схемой модели."""
    actual_columns = list(feature_frame.columns)
    missing_columns = [column for column in expected_features if column not in actual_columns]
    unexpected_columns = [column for column in actual_columns if column not in expected_features]
    order_matches = actual_columns == expected_features
    return FeatureCompatibilityResult(
        is_compatible=not missing_columns and not unexpected_columns and order_matches,
        missing_columns=missing_columns,
        unexpected_columns=unexpected_columns,
        order_matches=order_matches,
    )


class VkFeatureMapper:
    """
    Строго преобразует данные профиля VK в признаки, ожидаемые обученной моделью.

    Источником истины для набора признаков служат метаданные обученной модели.
    Все отсутствующие или недоступные значения подставляются безопасно через
    `np.nan`, а факт отсутствия признака фиксируется отдельно.
    """

    def __init__(self, metadata: DatasetMetadata):
        self.metadata = metadata
        self.expected_features = list(metadata.feature_columns)
        self.numeric_features = set(metadata.numeric_columns)
        self.categorical_features = set(metadata.categorical_columns)
        self._rules_by_feature = {rule.feature_name: rule for rule in FEATURE_RULES}

    def map_profile(
        self,
        profile: Dict[str, Any],
        wall_metrics: Optional[Dict[str, Any]] = None,
    ) -> FeatureMappingResult:
        """Преобразует профиль VK в одну строку DataFrame в точной схеме модели."""
        profile = profile or {}
        wall_metrics = wall_metrics or {}
        row: Dict[str, Any] = {}
        missing_features: List[str] = []

        for feature_name in self.expected_features:
            value = self._compute_feature_value(feature_name, profile, wall_metrics)
            if self._is_missing_value(value):
                missing_features.append(feature_name)
                row[feature_name] = np.nan
            else:
                row[feature_name] = value

        feature_frame = pd.DataFrame([row], columns=self.expected_features)
        compatibility = validate_feature_compatibility(feature_frame, self.expected_features)

        known_profile_fields = self._collect_known_profile_fields()
        unmapped_source_fields = sorted(
            [key for key in profile.keys() if key not in known_profile_fields]
        )

        return FeatureMappingResult(
            feature_frame=feature_frame,
            missing_features=missing_features,
            missing_features_count=len(missing_features),
            unmapped_source_fields=unmapped_source_fields,
            compatibility=compatibility,
        )

    def get_feature_rules_table(self) -> List[Dict[str, Any]]:
        """Возвращает правила преобразования в таблично-ориентированном виде."""
        return [
            {
                "поле_vk_api": ", ".join(rule.source_fields),
                "признак_модели": rule.feature_name,
                "правило_преобразования": rule.transformation_rule,
                "допущение": rule.assumption,
            }
            for rule in FEATURE_RULES
        ]

    def _collect_known_profile_fields(self) -> set:
        known_fields = set()
        for rule in FEATURE_RULES:
            for field_name in rule.source_fields:
                if field_name.startswith("profile."):
                    known_fields.add(field_name.split(".", 1)[1].split(".")[0])
        return known_fields

    def _compute_feature_value(
        self,
        feature_name: str,
        profile: Dict[str, Any],
        wall_metrics: Dict[str, Any],
    ) -> Any:
        contacts = self._nested_dict(profile, "contacts")
        counters = self._nested_dict(profile, "counters")
        city = self._nested_dict(profile, "city")
        occupation = self._nested_dict(profile, "occupation")

        if feature_name == "has_domain":
            return self._flag(profile.get("screen_name"))
        if feature_name == "has_birth_date":
            return self._flag(profile.get("bdate"))
        if feature_name == "has_photo":
            return self._flag(profile.get("has_photo") or profile.get("photo_max_orig"))
        if feature_name == "can_post_on_wall":
            return self._flag(profile.get("can_post"))
        if feature_name == "can_send_message":
            return self._flag(profile.get("can_write_private_message"))
        if feature_name == "has_website":
            return self._flag(profile.get("site"))
        if feature_name == "gender":
            return self._to_float(profile.get("sex"))
        if feature_name == "has_short_name":
            return self._flag(profile.get("screen_name"))
        if feature_name == "has_first_name":
            return self._flag(profile.get("first_name"))
        if feature_name == "has_last_name":
            return self._flag(profile.get("last_name"))
        if feature_name == "access_to_closed_profile":
            return self._flag(profile.get("can_access_closed"))
        if feature_name == "is_profile_closed":
            return self._flag(profile.get("is_closed"))
        if feature_name == "has_nickname":
            return self._flag(profile.get("nickname"))
        if feature_name == "has_maiden_name":
            return self._flag(profile.get("maiden_name"))
        if feature_name == "has_mobile":
            return self._flag(contacts.get("mobile_phone"))
        if feature_name == "all_posts_visible":
            if "wall_default" not in profile:
                return np.nan
            return self._flag(profile.get("wall_default") == "owner")
        if feature_name == "audio_available":
            return self._flag(counters.get("audios") or profile.get("can_see_audio"))
        if feature_name == "has_interests":
            return self._flag(profile.get("interests"))
        if feature_name == "has_books":
            return self._flag(profile.get("books"))
        if feature_name == "has_tv":
            return self._flag(profile.get("tv"))
        if feature_name == "has_quotes":
            return self._flag(profile.get("quotes"))
        if feature_name == "has_about":
            return self._flag(profile.get("about"))
        if feature_name == "has_games":
            return self._flag(profile.get("games"))
        if feature_name == "has_movies":
            return self._flag(profile.get("movies"))
        if feature_name == "has_activities":
            return self._flag(profile.get("activities"))
        if feature_name == "has_music":
            return self._flag(profile.get("music"))
        if feature_name == "can_add_as_friend":
            return self._flag(profile.get("can_send_friend_request"))
        if feature_name == "can_invite_to_group":
            return self._flag(profile.get("can_invite_to_chats"))
        if feature_name == "subscribers_count":
            return self._to_float(profile.get("followers_count"))
        if feature_name == "is_blacklisted":
            return self._flag(profile.get("blacklisted"))
        if feature_name == "has_career":
            return self._flag(profile.get("career"))
        if feature_name == "has_military_service":
            return self._flag(profile.get("military"))
        if feature_name == "has_hometown":
            return self._flag(profile.get("home_town"))
        if feature_name == "marital_status":
            return self._to_float(profile.get("relation"))
        if feature_name == "has_universities":
            return self._flag(profile.get("universities"))
        if feature_name == "has_schools":
            return self._flag(profile.get("schools"))
        if feature_name == "has_relatives":
            return self._flag(profile.get("relatives"))
        if feature_name == "is_verified":
            return self._flag(profile.get("verified"))
        if feature_name == "is_confirmed":
            return self._flag(profile.get("is_service"))
        if feature_name == "has_status":
            return self._flag(profile.get("status"))
        if feature_name in {
            "posts_count",
            "avg_likes",
            "links_ratio",
            "hashtags_ratio",
            "avg_keywords",
            "avg_text_length",
            "attachments_ratio",
            "avg_comments",
            "reposts_ratio",
            "ads_ratio",
            "avg_views",
            "posting_frequency_days",
            "phone_numbers_ratio",
            "avg_text_uniqueness",
        }:
            return self._to_float(wall_metrics.get(feature_name))
        if feature_name == "city":
            return city.get("title") if city else np.nan
        if feature_name == "has_occupation":
            return 1.0 if occupation else np.nan
        if feature_name == "occupation_type_university":
            if not occupation:
                return np.nan
            return 1.0 if occupation.get("type") == "university" else 0.0
        if feature_name == "occupation_type_work":
            if not occupation:
                return np.nan
            return 1.0 if occupation.get("type") == "work" else 0.0
        if feature_name == "has_personal_data":
            return self._flag(
                profile.get("personal")
                or profile.get("bdate")
                or contacts.get("mobile_phone")
                or profile.get("home_town")
            )
        return np.nan

    def _nested_dict(self, payload: Dict[str, Any], key: str) -> Dict[str, Any]:
        value = payload.get(key)
        return value if isinstance(value, dict) else {}

    def _is_missing_value(self, value: Any) -> bool:
        return pd.isna(value)

    def _flag(self, raw_value: Any) -> Any:
        if raw_value is None:
            return np.nan
        if isinstance(raw_value, str):
            return 0.0 if raw_value.strip() == "" else 1.0
        if isinstance(raw_value, (list, dict, tuple, set)):
            return 1.0 if len(raw_value) > 0 else 0.0
        return 1.0 if bool(raw_value) else 0.0

    def _to_float(self, value: Any) -> Any:
        if value is None or value == "":
            return np.nan
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan
