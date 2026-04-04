from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app.api.router import api_router
from app.core.config import settings
from app.db.init_db import create_db_and_tables, seed_default_users, sync_model_version
from app.db.session import SessionLocal
from app.ml.pipeline import ModelManager
from app.services.analysis_service import AnalysisService
from app.services.auth_service import AuthService
from app.services.vk_client import RealVkClient, build_vk_data_provider


OPENAPI_TAGS = [
    {"name": "health", "description": "Проверка доступности API."},
    {"name": "auth", "description": "Минимальная авторизация пользователя в прототипе."},
    {"name": "analysis", "description": "Запуск анализа и просмотр истории результатов."},
    {"name": "web", "description": "HTML-интерфейс прототипа."},
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()

    model_manager = ModelManager.from_artifact(settings.model_artifact_full_path)
    vk_client = build_vk_data_provider(settings)
    auth_service = AuthService(settings=settings)

    with SessionLocal() as db:
        model_record = sync_model_version(db, model_manager)
        seed_default_users(db, auth_service)

    app.state.analysis_service = AnalysisService(
        vk_client=vk_client,
        model_manager=model_manager,
        model_record=model_record,
    )
    app.state.auth_service = auth_service
    yield

    if isinstance(vk_client, RealVkClient):
        vk_client.close()


app = FastAPI(
    title=settings.api_title,
    debug=settings.debug,
    lifespan=lifespan,
    openapi_tags=OPENAPI_TAGS,
)
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.session_secret_key,
    session_cookie=settings.session_cookie_name,
    same_site="lax",
)
app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")
app.include_router(api_router)
