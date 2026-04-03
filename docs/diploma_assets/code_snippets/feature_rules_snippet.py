from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class FeatureRule:
    """Описывает правило преобразования данных VK API в признак модели."""

    feature_name: str
    source_fields: List[str]
    transformation_rule: str
    assumption: str


FEATURE_RULES = [
    FeatureRule(
        "has_domain",
        ["profile.screen_name"],
        "1, если у профиля есть screen_name; иначе пропуск.",
        "Screen name общедоступен не для всех сценариев и может отсутствовать.",
    ),
    FeatureRule(
        "has_birth_date",
        ["profile.bdate"],
        "1, если указана дата рождения; иначе пропуск.",
        "Дата рождения может быть скрыта настройками приватности.",
    ),
    FeatureRule(
        "posts_count",
        ["wall_metrics.posts_count"],
        "Берётся из агрегированных метрик стены; при отсутствии данных пропуск.",
        "Требует отдельной загрузки постов, не получается напрямую из users.get.",
    ),
]
