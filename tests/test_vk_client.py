import httpx
import pytest

from app.core.config import Settings
from app.services.url_parser import parse_post_url, parse_profile_url
from app.services.vk_client import (
    MockVkClient,
    RealVkClient,
    VkPermissionDeniedError,
    build_vk_data_provider,
)


def build_settings(**overrides) -> Settings:
    base_values = {
        "vk_client_mode": "auto",
        "vk_service_token": "",
        "vk_api_version": "5.199",
        "vk_api_base_url": "https://api.vk.com/method",
        "vk_http_timeout_seconds": 15.0,
        "vk_commenters_limit": 20,
        "vk_wall_posts_limit": 20,
        "profile_example_path": "project_context/vk_profile_example.json",
    }
    base_values.update(overrides)
    return Settings(**base_values)


def make_client(handler) -> httpx.Client:
    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport, timeout=5.0)


def test_build_vk_data_provider_returns_mock_without_token() -> None:
    provider = build_vk_data_provider(build_settings())
    assert isinstance(provider, MockVkClient)


def test_build_vk_data_provider_returns_mock_in_mock_mode() -> None:
    provider = build_vk_data_provider(
        build_settings(vk_client_mode="mock", vk_service_token="token-value")
    )
    assert isinstance(provider, MockVkClient)


def test_build_vk_data_provider_returns_real_when_token_exists() -> None:
    provider = build_vk_data_provider(build_settings(vk_service_token="token-value"))
    assert isinstance(provider, RealVkClient)
    provider.close()


def test_build_vk_data_provider_raises_in_real_mode_without_token() -> None:
    with pytest.raises(ValueError):
        build_vk_data_provider(build_settings(vk_client_mode="real", vk_service_token=""))


def test_parse_vk_urls_accepts_valid_links() -> None:
    profile = parse_profile_url("https://vk.com/id123456")
    post = parse_post_url("https://vk.com/wall-12345_67890")

    assert profile.identifier == "id123456"
    assert post.wall_reference == "wall-12345_67890"


def test_real_vk_client_raises_for_invalid_profile_url() -> None:
    client = RealVkClient(
        service_token="token",
        api_version="5.199",
        base_url="https://api.vk.com/method",
        timeout_seconds=5.0,
        commenters_limit=20,
        wall_posts_limit=20,
        http_client=make_client(lambda request: httpx.Response(200, json={"response": []})),
    )

    with pytest.raises(ValueError):
        client.fetch_profile("https://example.com/not-vk")


def test_real_vk_client_handles_vk_api_permission_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"error": {"error_code": 15, "error_msg": "Access denied"}},
        )

    client = RealVkClient(
        service_token="token",
        api_version="5.199",
        base_url="https://api.vk.com/method",
        timeout_seconds=5.0,
        commenters_limit=20,
        wall_posts_limit=20,
        http_client=make_client(handler),
    )

    with pytest.raises(VkPermissionDeniedError):
        client.fetch_profile("https://vk.com/id1")


def test_real_vk_client_returns_partial_profile_when_wall_is_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/users.get"):
            return httpx.Response(
                200,
                json={
                    "response": [
                        {
                            "id": 1,
                            "first_name": "Ivan",
                            "last_name": "Ivanov",
                            "screen_name": "ivanov",
                            "is_closed": True,
                            "can_access_closed": False,
                        }
                    ]
                },
            )
        if request.url.path.endswith("/wall.get"):
            return httpx.Response(
                200,
                json={"error": {"error_code": 15, "error_msg": "Access denied"}},
            )
        raise AssertionError("Неожиданный метод VK API")

    client = RealVkClient(
        service_token="token",
        api_version="5.199",
        base_url="https://api.vk.com/method",
        timeout_seconds=5.0,
        commenters_limit=20,
        wall_posts_limit=20,
        http_client=make_client(handler),
    )

    bundle = client.fetch_profile("https://vk.com/id1")

    assert bundle.profile["id"] == 1
    assert bundle.profile["is_closed"] is True
    assert bundle.wall_metrics == {}


def test_real_vk_client_raises_for_comments_permission_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"error": {"error_code": 15, "error_msg": "Access denied"}},
        )

    client = RealVkClient(
        service_token="token",
        api_version="5.199",
        base_url="https://api.vk.com/method",
        timeout_seconds=5.0,
        commenters_limit=20,
        wall_posts_limit=20,
        http_client=make_client(handler),
    )

    with pytest.raises(VkPermissionDeniedError):
        client.fetch_post_commenters("https://vk.com/wall-12345_67890")
