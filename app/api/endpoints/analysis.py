from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_analysis_service, get_db, require_role
from app.db.models import User
from app.db.repositories import AnalysisRepository
from app.ml.predict import (
    FeatureCompatibilityError,
    IncompleteInputDataError,
    ModelArtifactNotFoundError,
    PredictionExecutionError,
)
from app.services.vk_client import (
    VkApiError,
    VkClientError,
    VkEmptyResponseError,
    VkPermissionDeniedError,
    VkPrivateProfileError,
    VkUnsupportedScenarioError,
    VkUserUnavailableError,
)
from app.schemas.analysis import (
    AnalysisDetailsResponse,
    AnalysisItemDetailsResponse,
    AnalysisHistoryItem,
    AnalystReviewResponse,
    PostCommentsAnalyzeRequest,
    PostCommentsAnalyzeResponse,
    PostCommentsAnalyzeSummary,
    ProfileAnalyzeRequest,
    ProfileAnalyzeResponse,
)
from app.services.analysis_service import AnalysisService
from app.services.auth_service import ROLE_ADMIN, ROLE_ANALYST


router = APIRouter()


def _raise_api_error(error: Exception) -> None:
    """Преобразует доменные ошибки сервисного слоя в HTTP-ответы API."""
    if isinstance(error, (VkUserUnavailableError, VkPrivateProfileError, VkEmptyResponseError)):
        raise HTTPException(status_code=404, detail=str(error)) from error
    if isinstance(error, (VkPermissionDeniedError, VkUnsupportedScenarioError)):
        raise HTTPException(status_code=403, detail=str(error)) from error
    if isinstance(error, VkApiError):
        raise HTTPException(status_code=502, detail=str(error)) from error
    if isinstance(error, VkClientError):
        raise HTTPException(status_code=400, detail=str(error)) from error
    if isinstance(error, (IncompleteInputDataError, FeatureCompatibilityError)):
        raise HTTPException(status_code=422, detail=str(error)) from error
    if isinstance(error, (ModelArtifactNotFoundError, PredictionExecutionError)):
        raise HTTPException(status_code=500, detail=str(error)) from error
    if isinstance(error, ValueError):
        raise HTTPException(status_code=400, detail=str(error)) from error
    raise error


def _build_post_summary(analysis) -> Optional[PostCommentsAnalyzeSummary]:
    if analysis.post_summary is None:
        return None
    return PostCommentsAnalyzeSummary(
        total_users=analysis.post_summary.total_users,
        bots_count=analysis.post_summary.bots_count,
        humans_count=analysis.post_summary.humans_count,
        bots_ratio=analysis.post_summary.bots_ratio,
        avg_bot_probability=analysis.post_summary.avg_bot_probability,
    )


def _build_analyst_review_response(review) -> AnalystReviewResponse:
    return AnalystReviewResponse(
        review_status=review.review_status,
        confirmed_label=review.confirmed_label,
        comment=review.comment,
        analyst_user_id=review.analyst_user_id,
        confirmed_by=review.analyst.username if review.analyst else None,
        confirmed_at=review.reviewed_at,
        is_confirmed=review.review_status == "confirmed",
        reviewed_at=review.reviewed_at,
    )


def _build_analysis_detail_response(analysis) -> AnalysisDetailsResponse:
    items = sorted(analysis.items, key=lambda item: item.item_index)
    return AnalysisDetailsResponse(
        id=analysis.id,
        analysis_type=analysis.analysis_type,
        source_kind=analysis.source_kind,
        source_url=analysis.source_url,
        model_version=analysis.model_version,
        status=analysis.status,
        created_at=analysis.created_at,
        completed_at=analysis.completed_at,
        error_message=analysis.error_message,
        requested_by_username=analysis.requested_by_user.username if analysis.requested_by_user else None,
        items_count=len(items),
        summary=_build_post_summary(analysis),
        items=[
            AnalysisItemDetailsResponse(
                id=item.id,
                item_index=item.item_index,
                vk_user_id=item.vk_user_id,
                predicted_label=item.predicted_label,
                bot_probability=item.bot_probability,
                missing_features_count=item.missing_features_count,
                missing_features=item.missing_features,
                predicted_at=item.predicted_at,
                raw_features_json=item.raw_features_json,
                feature_vector_json=item.feature_vector_json,
                raw_profile_json=item.raw_profile_json,
                analyst_review=_build_analyst_review_response(item.analyst_review)
                if item.analyst_review
                else None,
            )
            for item in items
        ],
    )


@router.post(
    "/analyze/profile",
    response_model=ProfileAnalyzeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Запустить анализ одного VK-профиля",
    description="Получает профиль VK по ссылке, формирует признаки, выполняет предсказание и сохраняет результат в БД.",
)
def analyze_profile(
    payload: ProfileAnalyzeRequest,
    db: Session = Depends(get_db),
    service: AnalysisService = Depends(get_analysis_service),
    user: User = Depends(require_role([ROLE_ADMIN, ROLE_ANALYST])),
) -> ProfileAnalyzeResponse:
    try:
        return service.analyze_profile(db, payload.profile_url, requested_by_user_id=user.id)
    except Exception as error:  # noqa: BLE001
        _raise_api_error(error)


@router.post(
    "/analyze/post-comments",
    response_model=PostCommentsAnalyzeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Запустить анализ комментаторов поста VK",
    description="Получает доступных комментаторов поста VK, выполняет предсказание по каждому пользователю и сохраняет историю анализа.",
)
def analyze_post_comments(
    payload: PostCommentsAnalyzeRequest,
    db: Session = Depends(get_db),
    service: AnalysisService = Depends(get_analysis_service),
    user: User = Depends(require_role([ROLE_ADMIN, ROLE_ANALYST])),
) -> PostCommentsAnalyzeResponse:
    try:
        return service.analyze_post_comments(db, payload.post_url, requested_by_user_id=user.id)
    except Exception as error:  # noqa: BLE001
        _raise_api_error(error)


@router.get(
    "/history",
    response_model=List[AnalysisHistoryItem],
    summary="Получить историю анализов",
    description="Возвращает последние запросы на анализ с базовой служебной информацией и агрегированной сводкой.",
)
@router.get("/analyses", response_model=List[AnalysisHistoryItem], include_in_schema=False)
def list_history(
    db: Session = Depends(get_db),
    user: User = Depends(require_role([ROLE_ADMIN, ROLE_ANALYST])),
) -> List[AnalysisHistoryItem]:
    analyses = AnalysisRepository(db).list_recent_analyses(limit=20)
    return [
        AnalysisHistoryItem(
            id=analysis.id,
            analysis_type=analysis.analysis_type,
            source_kind=analysis.source_kind,
            source_url=analysis.source_url,
            model_version=analysis.model_version,
            status=analysis.status,
            created_at=analysis.created_at,
            completed_at=analysis.completed_at,
            results_count=len(analysis.items),
            summary=_build_post_summary(analysis),
            requested_by_username=analysis.requested_by_user.username if analysis.requested_by_user else None,
        )
        for analysis in analyses
    ]


@router.get(
    "/history/{analysis_id}",
    response_model=AnalysisDetailsResponse,
    summary="Получить детальную информацию по анализу",
    description="Возвращает детальную карточку анализа, включая результаты по пользователям и агрегированную статистику.",
)
def get_history_item(
    analysis_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_role([ROLE_ADMIN, ROLE_ANALYST])),
) -> AnalysisDetailsResponse:
    analysis = AnalysisRepository(db).get_analysis_by_id(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Анализ с указанным идентификатором не найден.")
    return _build_analysis_detail_response(analysis)
