from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "VK User Classification Prototype"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    session_secret_key: str = "change-me-for-production"
    session_cookie_name: str = "vk_bot_session"
    database_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/bot_detection"
    dataset_path: str = "dataset/bots_vs_users.csv"
    model_artifact_dir: str = "app/ml/artifacts"
    profile_example_path: str = "project_context/vk_profile_example.json"
    target_column: str = "target"
    model_version: str = "v1.0.0"
    history_limit: int = 20
    debug: bool = False
    default_admin_username: str = "admin"
    default_admin_password: str = "admin123"
    default_analyst_username: str = "analyst"
    default_analyst_password: str = "analyst123"
    api_title: str = Field(default="VK User Classification API")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("debug", mode="before")
    @classmethod
    def normalize_debug_value(cls, value):
        """Нормализует распространенные строковые режимы окружения в bool."""
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on", "debug", "development", "dev"}:
                return True
            if normalized in {"0", "false", "no", "off", "release", "prod", "production"}:
                return False
        return value

    @property
    def dataset_full_path(self) -> Path:
        return PROJECT_ROOT / self.dataset_path

    @property
    def profile_example_full_path(self) -> Path:
        return PROJECT_ROOT / self.profile_example_path

    @property
    def model_artifact_full_path(self) -> Path:
        return PROJECT_ROOT / self.model_artifact_dir

    @property
    def templates_dir(self) -> Path:
        return PROJECT_ROOT / "app" / "templates"

    @property
    def static_dir(self) -> Path:
        return PROJECT_ROOT / "app" / "static"


settings = Settings()
