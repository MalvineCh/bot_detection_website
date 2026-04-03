from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Protocol

from app.services.url_parser import parse_post_url, parse_profile_url


@dataclass
class VkProfileBundle:
    profile: Dict[str, Any]
    wall_metrics: Dict[str, float]


class VkDataProvider(Protocol):
    """Описывает минимальный интерфейс источника данных VK для анализа."""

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
