from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Protocol, Tuple

import httpx

from app.core.config import Settings
from app.services.url_parser import parse_post_url, parse_profile_url


@dataclass
class VkProfileBundle:
    profile: Dict[str, Any]
    wall_metrics: Dict[str, float]


PROFILE_FIELDS = [
    "screen_name",
    "nickname",
    "sex",
    "bdate",
    "city",
    "country",
    "photo_max_orig",
    "has_photo",
    "verified",
    "status",
    "followers_count",
    "counters",
    "relation",
    "last_seen",
    "can_write_private_message",
    "can_see_all_posts",
    "can_post",
    "universities",
    "can_invite_to_chats",
    "contacts",
    "site",
    "about",
    "activities",
    "books",
    "games",
    "movies",
    "music",
    "quotes",
    "tv",
    "maiden_name",
    "career",
    "military",
    "home_town",
    "schools",
    "relatives",
    "occupation",
    "personal",
    "is_closed",
    "blacklisted",
    "can_access_closed",
]
URL_PATTERN = re.compile(r"https?://|vk\.cc", re.IGNORECASE)
HASHTAG_PATTERN = re.compile(r"#\w+", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"(\+?\d[\d\-\s()]{6,}\d)")
TOKEN_PATTERN = re.compile(r"\b[а-яА-Яa-zA-Z0-9_]{4,}\b")
AD_MARKER_PATTERN = re.compile(r"\b(акция|скидк|подписывай|реклама|promo|промокод)\b", re.IGNORECASE)


class VkClientError(Exception):
    """Базовое исключение источника данных VK."""


class VkApiError(VkClientError):
    """Ошибка ответа VK API."""


class VkPermissionDeniedError(VkClientError):
    """Ограничение доступа или прав токена при обращении к VK API."""


class VkUserUnavailableError(VkClientError):
    """Пользователь недоступен, удалён или не найден."""


class VkPrivateProfileError(VkClientError):
    """Профиль закрыт или часть данных недоступна по настройкам приватности."""


class VkEmptyResponseError(VkClientError):
    """VK API вернул пустой или неполный ответ."""


class VkUnsupportedScenarioError(VkClientError):
    """Сценарий не поддерживается в текущем режиме доступа VK API."""


class VkDataProvider(Protocol):
    """Описывает минимальный интерфейс источника данных VK для анализа."""

    def get_user_profile_by_url(self, url: str) -> VkProfileBundle:
        """Возвращает данные одного VK-профиля по ссылке."""

    def get_post_commenters_by_url(self, url: str) -> List[VkProfileBundle]:
        """Возвращает данные комментаторов по ссылке на пост VK."""

    def fetch_profile(self, profile_url: str) -> VkProfileBundle:
        """Возвращает данные одного профиля и связанные агрегаты."""

    def fetch_post_commenters(self, post_url: str) -> List[VkProfileBundle]:
        """Возвращает данные профилей комментаторов и связанные агрегаты."""


class MockVkClient:
    """
    Локальная замена реальной интеграции с VK API.

    Нужна для того, чтобы остальная архитектура приложения оставалась рабочей
    без сетевого доступа и production-учётных данных. Интерфейс намеренно
    сделан похожим на будущий реальный адаптер.
    """

    def __init__(self, profile_example_path: Path):
        with profile_example_path.open("r", encoding="utf-8") as file:
            self.example_profile = json.load(file)

    def get_user_profile_by_url(self, url: str) -> VkProfileBundle:
        return self.fetch_profile(url)

    def get_post_commenters_by_url(self, url: str) -> List[VkProfileBundle]:
        return self.fetch_post_commenters(url)

    def fetch_profile(self, profile_url: str) -> VkProfileBundle:
        parsed = parse_profile_url(profile_url)
        profile = copy.deepcopy(self.example_profile)

        if parsed.identifier.startswith("id"):
            profile["id"] = int(parsed.identifier[2:])
        else:
            profile["id"] = self._hash_to_int(parsed.identifier, 6)
            profile["screen_name"] = parsed.identifier

        profile["status"] = f"Profile snapshot for {parsed.identifier}"
        profile["followers_count"] = 50 + self._hash_to_int(parsed.identifier, 3)
        wall_metrics = self._build_wall_metrics(parsed.identifier)
        return VkProfileBundle(profile=profile, wall_metrics=wall_metrics)

    def fetch_post_commenters(self, post_url: str) -> List[VkProfileBundle]:
        parsed = parse_post_url(post_url)
        rng = random.Random(self._hash_to_int(parsed.wall_reference, 8))
        bundles: List[VkProfileBundle] = []

        commenters_count = rng.randint(5, 9)
        for index in range(commenters_count):
            profile = copy.deepcopy(self.example_profile)
            profile_id = 100000 + rng.randint(1, 999999)
            profile["id"] = profile_id
            profile["screen_name"] = f"user_{profile_id}"
            profile["first_name"] = f"User{index + 1}"
            profile["last_name"] = f"Commenter{index + 1}"
            profile["followers_count"] = rng.randint(0, 1500)
            profile["is_closed"] = bool(rng.randint(0, 1))
            profile["can_access_closed"] = not profile["is_closed"]
            profile["verified"] = 1 if rng.random() > 0.95 else 0
            profile["status"] = f"Generated commenter {index + 1}"
            profile["city"] = {"title": rng.choice(["Moscow", "Saint Petersburg", "Kazan", "Unknown"])}

            if rng.random() > 0.4:
                profile["occupation"] = {"type": rng.choice(["work", "university"])}
            if rng.random() > 0.5:
                profile["relation"] = rng.choice([1, 2, 4, 6])
            if rng.random() > 0.5:
                profile["career"] = [{"company": "Example"}]
            if rng.random() > 0.6:
                profile["universities"] = [{"name": "Example University"}]
            if rng.random() > 0.6:
                profile["schools"] = [{"name": "Example School"}]
            if rng.random() > 0.7:
                profile["home_town"] = rng.choice(["Moscow", "Tver", "Yaroslavl"])
            if rng.random() > 0.5:
                profile["contacts"] = {"mobile_phone": "+7-900-000-00-00"}

            wall_metrics = self._build_wall_metrics(f"{parsed.wall_reference}:{profile_id}")
            bundles.append(VkProfileBundle(profile=profile, wall_metrics=wall_metrics))

        return bundles

    def _build_wall_metrics(self, seed_source: str) -> Dict[str, float]:
        rng = random.Random(self._hash_to_int(seed_source, 8))
        return {
            "posts_count": float(rng.randint(3, 60)),
            "avg_likes": round(rng.uniform(0, 30), 2),
            "links_ratio": round(rng.uniform(0, 0.8), 2),
            "hashtags_ratio": round(rng.uniform(0, 0.8), 2),
            "avg_keywords": round(rng.uniform(0, 45), 2),
            "avg_text_length": round(rng.uniform(20, 1200), 2),
            "attachments_ratio": round(rng.uniform(0, 1), 2),
            "avg_comments": round(rng.uniform(0, 20), 2),
            "reposts_ratio": round(rng.uniform(0, 1), 2),
            "ads_ratio": round(rng.uniform(0, 1), 2),
            "avg_views": round(rng.uniform(0, 1000), 2),
            "posting_frequency_days": round(rng.uniform(0.01, 180), 2),
            "phone_numbers_ratio": round(rng.uniform(0, 0.5), 2),
            "avg_text_uniqueness": round(rng.uniform(0.1, 1), 2),
        }

    def _hash_to_int(self, value: str, digits: int) -> int:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        return int(digest[:digits], 16)


class RealVkClient:
    """
    Реальный адаптер VK API на основе сервисного ключа.

    Адаптер не предполагает полноту данных: отсутствие полей, закрытые профили,
    ограничения прав доступа и частичные ответы считаются нормальным сценарием.
    """

    def __init__(
        self,
        service_token: str,
        api_version: str,
        base_url: str,
        timeout_seconds: float,
        commenters_limit: int,
        wall_posts_limit: int,
        http_client: Optional[httpx.Client] = None,
    ):
        self.service_token = service_token
        self.api_version = api_version
        self.base_url = base_url.rstrip("/")
        self.commenters_limit = commenters_limit
        self.wall_posts_limit = wall_posts_limit
        self.http_client = http_client or httpx.Client(timeout=timeout_seconds)
        self._owns_http_client = http_client is None

    def close(self) -> None:
        """Закрывает HTTP-клиент, если он был создан внутри адаптера."""
        if self._owns_http_client:
            self.http_client.close()

    def get_user_profile_by_url(self, url: str) -> VkProfileBundle:
        return self.fetch_profile(url)

    def get_post_commenters_by_url(self, url: str) -> List[VkProfileBundle]:
        return self.fetch_post_commenters(url)

    def fetch_profile(self, profile_url: str) -> VkProfileBundle:
        parsed = parse_profile_url(profile_url)
        profiles = self._get_users_by_ids([parsed.identifier])
        if not profiles:
            raise VkUserUnavailableError("Пользователь VK не найден или недоступен.")

        profile = profiles[0]
        wall_metrics = self._load_wall_metrics_for_profile(profile)
        return VkProfileBundle(profile=profile, wall_metrics=wall_metrics)

    def fetch_post_commenters(self, post_url: str) -> List[VkProfileBundle]:
        parsed = parse_post_url(post_url)
        owner_id, post_id = self._parse_wall_reference(parsed.wall_reference)
        response = self._call_method(
            "wall.getComments",
            {
                "owner_id": owner_id,
                "post_id": post_id,
                "extended": 1,
                "count": self.commenters_limit,
                "fields": ",".join(PROFILE_FIELDS),
            },
        )

        items = response.get("items", [])
        profiles = response.get("profiles", [])
        profile_map: Dict[int, Dict[str, Any]] = {
            int(profile["id"]): profile
            for profile in profiles
            if profile.get("id") is not None
        }

        user_ids: List[int] = []
        for item in items:
            from_id = item.get("from_id")
            if isinstance(from_id, int) and from_id > 0 and from_id not in user_ids:
                user_ids.append(from_id)

        missing_user_ids = [user_id for user_id in user_ids if user_id not in profile_map]
        if missing_user_ids:
            for profile in self._get_users_by_ids(missing_user_ids):
                if profile.get("id") is not None:
                    profile_map[int(profile["id"])] = profile

        bundles: List[VkProfileBundle] = []
        for user_id in user_ids:
            profile = profile_map.get(user_id)
            if profile is None:
                continue
            wall_metrics = self._load_wall_metrics_for_profile(profile, suppress_errors=True)
            bundles.append(VkProfileBundle(profile=profile, wall_metrics=wall_metrics))

        return bundles

    def _get_users_by_ids(self, user_ids: List[Any]) -> List[Dict[str, Any]]:
        if not user_ids:
            return []

        response = self._call_method(
            "users.get",
            {
                "user_ids": ",".join(str(user_id) for user_id in user_ids),
                "fields": ",".join(PROFILE_FIELDS),
            },
        )
        if not isinstance(response, list):
            raise VkEmptyResponseError("VK API вернул неожиданный формат ответа метода users.get.")

        profiles: List[Dict[str, Any]] = []
        for profile in response:
            normalized = self._normalize_profile_payload(profile)
            if normalized:
                profiles.append(normalized)
        return profiles

    def _normalize_profile_payload(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        if not profile:
            raise VkEmptyResponseError("VK API вернул пустой профиль пользователя.")

        if profile.get("deactivated"):
            raise VkUserUnavailableError("Пользователь VK удалён или заблокирован.")

        if profile.get("id") is None:
            raise VkEmptyResponseError("В ответе VK API отсутствует идентификатор пользователя.")

        return profile

    def _load_wall_metrics_for_profile(
        self,
        profile: Dict[str, Any],
        suppress_errors: bool = False,
    ) -> Dict[str, float]:
        try:
            owner_id = int(profile["id"])
        except (KeyError, TypeError, ValueError):
            return {}

        params: Dict[str, Any] = {
            "owner_id": owner_id,
            "count": self.wall_posts_limit,
        }
        if profile.get("screen_name"):
            params["domain"] = profile["screen_name"]

        try:
            response = self._call_method("wall.get", params)
        except (VkPermissionDeniedError, VkPrivateProfileError, VkUnsupportedScenarioError, VkApiError):
            if suppress_errors:
                return {}
            return {}

        items = response.get("items", [])
        return self._aggregate_wall_metrics(response, items)

    def _aggregate_wall_metrics(
        self,
        response: Dict[str, Any],
        items: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        filtered_items = [item for item in items if not item.get("is_pinned")]
        texts = [str(item.get("text", "") or "") for item in filtered_items]

        if not filtered_items:
            return {"posts_count": float(response.get("count", 0))}

        likes = [self._safe_nested_number(item, "likes", "count") for item in filtered_items]
        comments = [self._safe_nested_number(item, "comments", "count") for item in filtered_items]
        views = [
            self._safe_nested_number(item, "views", "count")
            for item in filtered_items
            if self._safe_nested_number(item, "views", "count") is not None
        ]
        timestamps = [item.get("date") for item in filtered_items if item.get("date")]

        return {
            "posts_count": float(response.get("count", len(filtered_items))),
            "avg_likes": self._mean_or_none(likes),
            "links_ratio": self._ratio(texts, lambda text: bool(URL_PATTERN.search(text))),
            "hashtags_ratio": self._ratio(texts, lambda text: bool(HASHTAG_PATTERN.search(text))),
            "avg_keywords": self._mean_or_none([self._keyword_count(text) for text in texts]),
            "avg_text_length": self._mean_or_none([float(len(text)) for text in texts]),
            "attachments_ratio": self._ratio(filtered_items, lambda item: bool(item.get("attachments"))),
            "avg_comments": self._mean_or_none(comments),
            "reposts_ratio": self._ratio(filtered_items, lambda item: bool(item.get("copy_history"))),
            "ads_ratio": self._ratio(
                filtered_items,
                lambda item: bool(item.get("marked_as_ads"))
                or bool(AD_MARKER_PATTERN.search(str(item.get("text", "") or ""))),
            ),
            "avg_views": self._mean_or_none(views),
            "posting_frequency_days": self._posting_frequency_days(timestamps),
            "phone_numbers_ratio": self._ratio(texts, lambda text: bool(PHONE_PATTERN.search(text))),
            "avg_text_uniqueness": self._mean_or_none([self._text_uniqueness(text) for text in texts]),
        }

    def _call_method(self, method_name: str, params: Dict[str, Any]) -> Any:
        prepared_params = dict(params)
        prepared_params["access_token"] = self.service_token
        prepared_params["v"] = self.api_version

        try:
            response = self.http_client.get(f"{self.base_url}/{method_name}", params=prepared_params)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise VkApiError(f"Сетевая ошибка при обращении к VK API: {error}") from error

        try:
            payload = response.json()
        except ValueError as error:
            raise VkApiError("VK API вернул некорректный JSON-ответ.") from error

        if "error" in payload:
            self._raise_vk_error(payload["error"])

        if "response" not in payload:
            raise VkEmptyResponseError("VK API не вернул поле response.")

        return payload["response"]

    def _raise_vk_error(self, error_payload: Dict[str, Any]) -> None:
        error_code = int(error_payload.get("error_code", 0))
        error_message = str(error_payload.get("error_msg", "Неизвестная ошибка VK API"))

        if error_code in {15, 200, 203}:
            raise VkPermissionDeniedError(f"Доступ к данным VK API ограничен: {error_message}")
        if error_code in {18, 113}:
            raise VkUserUnavailableError(f"Пользователь VK недоступен: {error_message}")
        if error_code == 30:
            raise VkPrivateProfileError(f"Профиль пользователя закрыт: {error_message}")
        if error_code in {100, 104}:
            raise VkUnsupportedScenarioError(
                f"VK API не смог обработать текущий сценарий: {error_message}"
            )
        raise VkApiError(f"Ошибка VK API {error_code}: {error_message}")

    def _parse_wall_reference(self, wall_reference: str) -> Tuple[int, int]:
        match = re.match(r"^wall(?P<owner>-?\d+)_(?P<post>\d+)$", wall_reference)
        if not match:
            raise ValueError("Ссылка на пост VK имеет некорректный формат.")
        return int(match.group("owner")), int(match.group("post"))

    def _safe_nested_number(
        self,
        payload: Dict[str, Any],
        key: str,
        nested_key: str,
    ) -> Optional[float]:
        nested = payload.get(key)
        if not isinstance(nested, dict):
            return None
        value = nested.get(nested_key)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _mean_or_none(self, values: List[Optional[float]]) -> Optional[float]:
        filtered_values = [float(value) for value in values if value is not None]
        if not filtered_values:
            return None
        return round(mean(filtered_values), 4)

    def _ratio(self, values: List[Any], predicate) -> Optional[float]:
        if not values:
            return None
        matched = sum(1 for value in values if predicate(value))
        return round(matched / len(values), 4)

    def _keyword_count(self, text: str) -> float:
        tokens = [token.lower() for token in TOKEN_PATTERN.findall(text)]
        if not tokens:
            return 0.0
        return float(len(set(tokens)))

    def _text_uniqueness(self, text: str) -> float:
        tokens = [token.lower() for token in TOKEN_PATTERN.findall(text)]
        if not tokens:
            return 0.0
        return round(len(set(tokens)) / len(tokens), 4)

    def _posting_frequency_days(self, timestamps: List[Any]) -> Optional[float]:
        normalized = sorted(int(timestamp) for timestamp in timestamps if timestamp is not None)
        if len(normalized) < 2:
            return None

        deltas = []
        for previous, current in zip(normalized[:-1], normalized[1:]):
            deltas.append(abs(current - previous) / 86400)
        return round(mean(deltas), 4) if deltas else None


def build_vk_data_provider(
    settings: Settings,
    http_client: Optional[httpx.Client] = None,
) -> VkDataProvider:
    """Создаёт подходящий источник данных VK в зависимости от настроек приложения."""
    mode = settings.vk_client_mode
    has_token = bool(settings.vk_service_token)

    if mode == "mock":
        return MockVkClient(settings.profile_example_full_path)

    if mode == "real":
        if not has_token:
            raise ValueError("Для режима real необходимо задать VK_SERVICE_TOKEN.")
        return RealVkClient(
            service_token=settings.vk_service_token,
            api_version=settings.vk_api_version,
            base_url=settings.vk_api_base_url,
            timeout_seconds=settings.vk_http_timeout_seconds,
            commenters_limit=settings.vk_commenters_limit,
            wall_posts_limit=settings.vk_wall_posts_limit,
            http_client=http_client,
        )

    if has_token:
        return RealVkClient(
            service_token=settings.vk_service_token,
            api_version=settings.vk_api_version,
            base_url=settings.vk_api_base_url,
            timeout_seconds=settings.vk_http_timeout_seconds,
            commenters_limit=settings.vk_commenters_limit,
            wall_posts_limit=settings.vk_wall_posts_limit,
            http_client=http_client,
        )

    return MockVkClient(settings.profile_example_full_path)
