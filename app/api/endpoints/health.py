from __future__ import annotations

from fastapi import APIRouter

from app.schemas.analysis import HealthResponse


router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Проверить доступность API",
    description="Возвращает краткий ответ о доступности HTTP-слоя приложения.",
)
def healthcheck() -> HealthResponse:
    return HealthResponse(status="ok")
