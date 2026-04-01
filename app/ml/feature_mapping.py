from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.ml.dataset import DatasetMetadata, UNKNOWN_TOKEN


@dataclass
class FeatureMappingResult:
    features: Dict[str, Any]
    missing_features: List[str]


class VkFeatureMapper:
    """
    Преобразует данные, похожие на ответ VK API, в пространство признаков модели.

    Важно:
    - часть правил является эвристикой, потому что доступный пример VK содержит
      профиль пользователя, но не содержит полный набор данных по стене и постам;
    - поведенческие признаки берутся из `wall_metrics`, если они переданы,
      иначе остаются пропущенными.
    """

    def __init__(self, metadata: DatasetMetadata):
        self.metadata = metadata
        self.numeric_features = set(metadata.numeric_columns)

    def map_profile(
        self,
        profile: Dict[str, Any],
        wall_metrics: Optional[Dict[str, Any]] = None,
    ) -> FeatureMappingResult:
        wall_metrics = wall_metrics or {}
        features: Dict[str, Any] = {}
        missing_features: List[str] = []

        for column in self.metadata.feature_columns:
            value, is_missing = self._resolve_feature(column, profile, wall_metrics)
            features[column] = value
            if is_missing:
                missing_features.append(column)

        return FeatureMappingResult(features=features, missing_features=missing_features)

    def _resolve_feature(
        self,
        column: str,
        profile: Dict[str, Any],
        wall_metrics: Dict[str, Any],
    ) -> Tuple[Any, bool]:
        value = self._feature_value(column, profile, wall_metrics)
        if value is None:
            return self._missing_placeholder(column), True

        if isinstance(value, str) and value == UNKNOWN_TOKEN:
            return value, True

        return value, False

    def _missing_placeholder(self, column: str) -> Any:
        return None if column in self.numeric_features else UNKNOWN_TOKEN

    def _flag(self, raw_value: Any) -> Optional[float]:
        if raw_value is None:
            return None
        if isinstance(raw_value, str) and raw_value.strip() == "":
            return 0.0
        if isinstance(raw_value, (list, dict, tuple, set)):
            return 1.0 if len(raw_value) > 0 else 0.0
        return 1.0 if bool(raw_value) else 0.0

    def _feature_value(
        self,
        column: str,
        profile: Dict[str, Any],
        wall_metrics: Dict[str, Any],
    ) -> Any:
        screen_name = profile.get("screen_name")
        contacts = profile.get("contacts") or {}
        counters = profile.get("counters") or {}
        occupation = profile.get("occupation") or {}

        simple_mapping = {
            "has_domain": self._flag(screen_name),
            "has_birth_date": self._flag(profile.get("bdate")),
            "has_photo": self._flag(profile.get("has_photo") or profile.get("photo_max_orig")),
            "can_post_on_wall": self._flag(profile.get("can_post")),
            "can_send_message": self._flag(profile.get("can_write_private_message")),
            "has_website": self._flag(profile.get("site")),
            "gender": float(profile["sex"]) if profile.get("sex") is not None else None,
            "has_short_name": self._flag(screen_name),
            "has_first_name": self._flag(profile.get("first_name")),
            "has_last_name": self._flag(profile.get("last_name")),
            "access_to_closed_profile": self._flag(profile.get("can_access_closed")),
            "is_profile_closed": self._flag(profile.get("is_closed")),
            "has_nickname": self._flag(profile.get("nickname")),
            "has_maiden_name": self._flag(profile.get("maiden_name")),
            "has_mobile": self._flag(contacts.get("mobile_phone")),
            "all_posts_visible": self._flag(profile.get("wall_default") == "owner"),
            "audio_available": self._flag(counters.get("audios") or profile.get("can_see_audio")),
            "has_interests": self._flag(profile.get("interests")),
            "has_books": self._flag(profile.get("books")),
            "has_tv": self._flag(profile.get("tv")),
            "has_quotes": self._flag(profile.get("quotes")),
            "has_about": self._flag(profile.get("about")),
            "has_games": self._flag(profile.get("games")),
            "has_movies": self._flag(profile.get("movies")),
            "has_activities": self._flag(profile.get("activities")),
            "has_music": self._flag(profile.get("music")),
            "can_add_as_friend": self._flag(profile.get("can_send_friend_request")),
            "can_invite_to_group": self._flag(profile.get("can_invite_to_chats")),
            "subscribers_count": profile.get("followers_count"),
            "is_blacklisted": self._flag(profile.get("blacklisted")),
            "has_career": self._flag(profile.get("career")),
            "has_military_service": self._flag(profile.get("military")),
            "has_hometown": self._flag(profile.get("home_town")),
            "marital_status": float(profile["relation"]) if profile.get("relation") is not None else None,
            "has_universities": self._flag(profile.get("universities")),
            "has_schools": self._flag(profile.get("schools")),
            "has_relatives": self._flag(profile.get("relatives")),
            "is_verified": self._flag(profile.get("verified")),
            "is_confirmed": self._flag(profile.get("is_service")),
            "has_status": self._flag(profile.get("status")),
            "posts_count": wall_metrics.get("posts_count"),
            "avg_likes": wall_metrics.get("avg_likes"),
            "links_ratio": wall_metrics.get("links_ratio"),
            "hashtags_ratio": wall_metrics.get("hashtags_ratio"),
            "avg_keywords": wall_metrics.get("avg_keywords"),
            "avg_text_length": wall_metrics.get("avg_text_length"),
            "attachments_ratio": wall_metrics.get("attachments_ratio"),
            "avg_comments": wall_metrics.get("avg_comments"),
            "reposts_ratio": wall_metrics.get("reposts_ratio"),
            "ads_ratio": wall_metrics.get("ads_ratio"),
            "avg_views": wall_metrics.get("avg_views"),
            "posting_frequency_days": wall_metrics.get("posting_frequency_days"),
            "phone_numbers_ratio": wall_metrics.get("phone_numbers_ratio"),
            "avg_text_uniqueness": wall_metrics.get("avg_text_uniqueness"),
            "city": (profile.get("city") or {}).get("title"),
            "has_occupation": self._flag(occupation),
            "occupation_type_university": 1.0 if occupation.get("type") == "university" else 0.0 if occupation else None,
            "occupation_type_work": 1.0 if occupation.get("type") == "work" else 0.0 if occupation else None,
            "has_personal_data": self._flag(
                profile.get("personal")
                or profile.get("bdate")
                or contacts.get("mobile_phone")
                or profile.get("home_town")
            ),
        }
        return simple_mapping.get(column)
