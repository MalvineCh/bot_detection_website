from __future__ import annotations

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
    FeatureRule("has_domain", ["profile.screen_name"], "1, если у профиля есть screen_name; иначе пропуск.", "Screen name общедоступен не для всех сценариев и может отсутствовать."),
    FeatureRule("has_birth_date", ["profile.bdate"], "1, если указана дата рождения; иначе пропуск.", "Дата рождения может быть скрыта настройками приватности."),
    FeatureRule("has_photo", ["profile.has_photo", "profile.photo_max_orig"], "1, если доступен флаг has_photo или ссылка на фото; иначе пропуск.", "Наличие фото определяется только по доступным публичным полям."),
    FeatureRule("can_post_on_wall", ["profile.can_post"], "Преобразование булева значения в 0/1; при отсутствии поля пропуск.", "Поле не гарантировано сервисным ключом для любого пользователя."),
    FeatureRule("can_send_message", ["profile.can_write_private_message"], "Преобразование булева значения в 0/1; при отсутствии поля пропуск.", "Поле зависит от контекста доступа и может отсутствовать."),
    FeatureRule("has_website", ["profile.site"], "1, если заполнено поле сайта; иначе пропуск.", "Поле сайта может отсутствовать в открытых данных пользователя."),
    FeatureRule("gender", ["profile.sex"], "Числовое значение пола из VK API; при отсутствии пропуск.", "Используется только если поле реально присутствует в ответе."),
    FeatureRule("has_short_name", ["profile.screen_name"], "1, если указан screen_name; иначе пропуск.", "Используется как ближайший доступный аналог короткого имени."),
    FeatureRule("has_first_name", ["profile.first_name"], "1, если указано имя; иначе пропуск.", "Имя обычно доступно в публичном профиле."),
    FeatureRule("has_last_name", ["profile.last_name"], "1, если указана фамилия; иначе пропуск.", "Фамилия обычно доступна в публичном профиле."),
    FeatureRule("access_to_closed_profile", ["profile.can_access_closed"], "Преобразование булева значения в 0/1; при отсутствии поля пропуск.", "Поле зависит от статуса профиля и доступности API-ответа."),
    FeatureRule("is_profile_closed", ["profile.is_closed"], "Преобразование булева значения в 0/1; при отсутствии поля пропуск.", "Поле доступно только если возвращается API."),
    FeatureRule("has_nickname", ["profile.nickname"], "1, если заполнен nickname; иначе пропуск.", "Псевдоним не является обязательным полем VK."),
    FeatureRule("has_maiden_name", ["profile.maiden_name"], "1, если указано maiden_name; иначе пропуск.", "Поле может быть скрыто или отсутствовать."),
    FeatureRule("has_mobile", ["profile.contacts.mobile_phone"], "1, если доступен номер телефона; иначе пропуск.", "Номер телефона обычно не гарантирован при доступе сервисным ключом."),
    FeatureRule("all_posts_visible", ["profile.wall_default"], "1, если wall_default равно owner; иначе 0; при отсутствии поля пропуск.", "Поле не гарантировано и зависит от настроек страницы."),
    FeatureRule("audio_available", ["profile.counters.audios", "profile.can_see_audio"], "1, если доступны аудио или их счётчик; иначе пропуск.", "Аудиоданные могут быть недоступны сервисному ключу и ограничены приватностью."),
    FeatureRule("has_interests", ["profile.interests"], "1, если заполнено поле interests; иначе пропуск.", "Поле может отсутствовать в публичных данных."),
    FeatureRule("has_books", ["profile.books"], "1, если заполнено поле books; иначе пропуск.", "Поле может отсутствовать в публичных данных."),
    FeatureRule("has_tv", ["profile.tv"], "1, если заполнено поле tv; иначе пропуск.", "Поле может отсутствовать в публичных данных."),
    FeatureRule("has_quotes", ["profile.quotes"], "1, если заполнено поле quotes; иначе пропуск.", "Поле может отсутствовать в публичных данных."),
    FeatureRule("has_about", ["profile.about"], "1, если заполнено поле about; иначе пропуск.", "Поле может отсутствовать в публичных данных."),
    FeatureRule("has_games", ["profile.games"], "1, если заполнено поле games; иначе пропуск.", "Поле может отсутствовать в публичных данных."),
    FeatureRule("has_movies", ["profile.movies"], "1, если заполнено поле movies; иначе пропуск.", "Поле может отсутствовать в публичных данных."),
    FeatureRule("has_activities", ["profile.activities"], "1, если заполнено поле activities; иначе пропуск.", "Поле может отсутствовать в публичных данных."),
    FeatureRule("has_music", ["profile.music"], "1, если заполнено поле music; иначе пропуск.", "Поле может отсутствовать в публичных данных."),
    FeatureRule("can_add_as_friend", ["profile.can_send_friend_request"], "Преобразование булева значения в 0/1; при отсутствии поля пропуск.", "Поле зависит от статуса авторизации и контекста доступа."),
    FeatureRule("can_invite_to_group", ["profile.can_invite_to_chats"], "Преобразование булева значения в 0/1; при отсутствии поля пропуск.", "Используется как ближайший доступный аналог, прямого 1:1 соответствия нет."),
    FeatureRule("subscribers_count", ["profile.followers_count"], "Числовое значение количества подписчиков; при отсутствии пропуск.", "Счётчик зависит от доступности поля в ответе API."),
    FeatureRule("is_blacklisted", ["profile.blacklisted"], "Преобразование булева значения в 0/1; при отсутствии поля пропуск.", "Поле не гарантировано для сервисного ключа."),
    FeatureRule("has_career", ["profile.career"], "1, если список career не пуст; иначе пропуск.", "Поле career может отсутствовать в публичных данных."),
    FeatureRule("has_military_service", ["profile.military"], "1, если список military не пуст; иначе пропуск.", "Поле military может отсутствовать в публичных данных."),
    FeatureRule("has_hometown", ["profile.home_town"], "1, если заполнено home_town; иначе пропуск.", "Поле может отсутствовать в публичных данных."),
    FeatureRule("marital_status", ["profile.relation"], "Числовой код семейного положения; при отсутствии пропуск.", "Поле relation может быть скрыто пользователем."),
    FeatureRule("has_universities", ["profile.universities"], "1, если список universities не пуст; иначе пропуск.", "Образовательные поля могут быть скрыты или отсутствовать."),
    FeatureRule("has_schools", ["profile.schools"], "1, если список schools не пуст; иначе пропуск.", "Образовательные поля могут быть скрыты или отсутствовать."),
    FeatureRule("has_relatives", ["profile.relatives"], "1, если список relatives не пуст; иначе пропуск.", "Поле relatives может отсутствовать в публичных данных."),
    FeatureRule("is_verified", ["profile.verified"], "Преобразование булева значения в 0/1; при отсутствии поля пропуск.", "Поле verified доступно не для всех объектов."),
    FeatureRule("is_confirmed", ["profile.is_service"], "Преобразование булева значения в 0/1; при отсутствии поля пропуск.", "Используется как приближённый аналог подтверждённости, прямого соответствия нет."),
    FeatureRule("has_status", ["profile.status"], "1, если заполнен статус; иначе пропуск.", "Статус может отсутствовать или быть недоступным."),
    FeatureRule("posts_count", ["wall_metrics.posts_count"], "Берётся из агрегированных метрик стены; при отсутствии данных пропуск.", "Требует отдельной загрузки постов, не получается напрямую из users.get."),
    FeatureRule("avg_likes", ["wall_metrics.avg_likes"], "Среднее число лайков по анализируемым постам; при отсутствии данных пропуск.", "Требует отдельной выгрузки постов и реакций."),
    FeatureRule("links_ratio", ["wall_metrics.links_ratio"], "Доля постов со ссылками; при отсутствии данных пропуск.", "Требует анализа текстов постов."),
    FeatureRule("hashtags_ratio", ["wall_metrics.hashtags_ratio"], "Доля постов с хэштегами; при отсутствии данных пропуск.", "Требует анализа текстов постов."),
    FeatureRule("avg_keywords", ["wall_metrics.avg_keywords"], "Среднее количество ключевых слов; при отсутствии данных пропуск.", "Требует текстового анализа постов."),
    FeatureRule("avg_text_length", ["wall_metrics.avg_text_length"], "Средняя длина текста постов; при отсутствии данных пропуск.", "Требует выгрузки и анализа текстов постов."),
    FeatureRule("attachments_ratio", ["wall_metrics.attachments_ratio"], "Доля постов с вложениями; при отсутствии данных пропуск.", "Требует загрузки содержимого стены."),
    FeatureRule("avg_comments", ["wall_metrics.avg_comments"], "Среднее число комментариев по постам; при отсутствии данных пропуск.", "Требует агрегирования данных по постам."),
    FeatureRule("reposts_ratio", ["wall_metrics.reposts_ratio"], "Доля репостов среди записей; при отсутствии данных пропуск.", "Требует анализа структуры записей стены."),
    FeatureRule("ads_ratio", ["wall_metrics.ads_ratio"], "Доля рекламоподобных записей; при отсутствии данных пропуск.", "Требует отдельной эвристики и анализа текстов."),
    FeatureRule("avg_views", ["wall_metrics.avg_views"], "Среднее число просмотров по постам; при отсутствии данных пропуск.", "Не для всех типов записей просмотры доступны публично."),
    FeatureRule("posting_frequency_days", ["wall_metrics.posting_frequency_days"], "Средний интервал публикаций в днях; при отсутствии данных пропуск.", "Требует анализа временных меток нескольких постов."),
    FeatureRule("phone_numbers_ratio", ["wall_metrics.phone_numbers_ratio"], "Доля постов с телефонными номерами; при отсутствии данных пропуск.", "Требует текстового анализа содержимого постов."),
    FeatureRule("avg_text_uniqueness", ["wall_metrics.avg_text_uniqueness"], "Средняя уникальность текстов постов; при отсутствии данных пропуск.", "Требует анализа корпуса публикаций пользователя."),
    FeatureRule("city", ["profile.city.title"], "Название города из вложенного объекта city; при отсутствии пропуск.", "Город может отсутствовать или быть скрыт."),
    FeatureRule("has_occupation", ["profile.occupation"], "1, если объект occupation присутствует; иначе пропуск.", "Поле occupation может отсутствовать в ответе API."),
    FeatureRule("occupation_type_university", ["profile.occupation.type"], "1, если occupation.type = university; 0, если occupation есть, но тип другой; иначе пропуск.", "Поле occupation.type доступно только при наличии occupation."),
    FeatureRule("occupation_type_work", ["profile.occupation.type"], "1, если occupation.type = work; 0, если occupation есть, но тип другой; иначе пропуск.", "Поле occupation.type доступно только при наличии occupation."),
    FeatureRule("has_personal_data", ["profile.personal", "profile.bdate", "profile.contacts.mobile_phone", "profile.home_town"], "1, если доступно хотя бы одно поле персональных данных; иначе пропуск.", "Признак является производным и не имеет прямого 1:1 соответствия одному полю VK API."),
]
