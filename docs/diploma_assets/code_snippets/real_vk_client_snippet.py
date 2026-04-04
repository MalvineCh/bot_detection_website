def fetch_profile(self, profile_url: str) -> VkProfileBundle:
    parsed = parse_profile_url(profile_url)
    profiles = self._get_users_by_ids([parsed.identifier])
    if not profiles:
        raise VkUserUnavailableError("Пользователь VK не найден или недоступен.")

    profile = profiles[0]
    wall_metrics = self._load_wall_metrics_for_profile(profile)
    return VkProfileBundle(profile=profile, wall_metrics=wall_metrics)
