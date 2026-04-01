from __future__ import annotations

import re
from dataclasses import dataclass


PROFILE_PATTERN = re.compile(
    r"^https?://(?:m\.)?vk\.com/(?P<identifier>id\d+|[A-Za-z0-9_.]+?)/?$",
    re.IGNORECASE,
)
POST_PATTERN = re.compile(
    r"^https?://(?:m\.)?vk\.com/(?P<wall>wall-?\d+_\d+)/?$",
    re.IGNORECASE,
)


@dataclass
class ParsedProfileUrl:
    original_url: str
    normalized_url: str
    identifier: str


@dataclass
class ParsedPostUrl:
    original_url: str
    normalized_url: str
    wall_reference: str


def normalize_vk_host(url: str) -> str:
    return url.replace("https://m.vk.com/", "https://vk.com/").replace("http://m.vk.com/", "https://vk.com/")


def parse_profile_url(url: str) -> ParsedProfileUrl:
    normalized = normalize_vk_host(url.strip())
    match = PROFILE_PATTERN.match(normalized)
    if not match:
        raise ValueError("Profile URL must look like https://vk.com/id123456 or https://vk.com/screen_name")

    identifier = match.group("identifier")
    return ParsedProfileUrl(original_url=url, normalized_url=f"https://vk.com/{identifier}", identifier=identifier)


def parse_post_url(url: str) -> ParsedPostUrl:
    normalized = normalize_vk_host(url.strip())
    match = POST_PATTERN.match(normalized)
    if not match:
        raise ValueError("Post URL must look like https://vk.com/wall-12345_67890 or https://vk.com/wall12345_67890")

    wall_reference = match.group("wall")
    return ParsedPostUrl(original_url=url, normalized_url=f"https://vk.com/{wall_reference}", wall_reference=wall_reference)
