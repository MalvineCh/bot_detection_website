from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.router import api_router
from app.core.config import settings
from app.db.init_db import create_db_and_tables, sync_model_version
from app.db.session import SessionLocal
from app.ml.pipeline import ModelManager
from app.services.analysis_service import AnalysisService
from app.services.vk_client import MockVkClient


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()

    model_manager = ModelManager(
        dataset_path=settings.dataset_full_path,
        target_column=settings.target_column,
        version=settings.model_version,
    )
    vk_client = MockVkClient(settings.profile_example_full_path)

    with SessionLocal() as db:
        model_record = sync_model_version(db, model_manager)

    app.state.analysis_service = AnalysisService(
        vk_client=vk_client,
        model_manager=model_manager,
        model_record=model_record,
    )
    yield


app = FastAPI(
    title=settings.api_title,
    debug=settings.debug,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")
app.include_router(api_router)
