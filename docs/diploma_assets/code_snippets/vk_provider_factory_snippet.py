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
