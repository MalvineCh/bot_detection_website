import csv
from io import StringIO
from typing import Optional, Union

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.core.config import settings
from app.db.models import Analysis, REVIEW_STATUS_CONFIRMED, User
from app.db.repositories import AnalysisRepository
from app.services.auth_service import ROLE_ADMIN, ROLE_ANALYST


router = APIRouter()
templates = Jinja2Templates(directory=str(settings.templates_dir))


def redirect_to_login() -> RedirectResponse:
    """Возвращает перенаправление на страницу входа."""
    return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)


def _ensure_page_user(user: Optional[User]) -> Union[User, RedirectResponse]:
    if user is None:
        return redirect_to_login()
    return user


def _safe_next_url(next_url: str, fallback_url: str) -> str:
    if not next_url or not next_url.startswith("/"):
        return fallback_url
    return next_url


def _get_analysis_or_404(repository: AnalysisRepository, analysis_id: int) -> Analysis:
    analysis = repository.get_analysis_by_id(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Анализ не найден.")
    return analysis


def _get_item_or_404(repository: AnalysisRepository, analysis_id: int, item_id: int):
    item = repository.get_analysis_item_by_id(item_id)
    if item is None or item.analysis_id != analysis_id:
        raise HTTPException(status_code=404, detail="Результат пользователя не найден.")
    return item


def _profile_display_name(profile: dict) -> str:
    first_name = str(profile.get("first_name") or "").strip()
    last_name = str(profile.get("last_name") or "").strip()
    full_name = " ".join(part for part in [first_name, last_name] if part)
    if full_name:
        return full_name
    screen_name = profile.get("screen_name")
    if screen_name:
        return str(screen_name)
    profile_id = profile.get("id")
    if profile_id is not None:
        return f"id{profile_id}"
    return "Пользователь VK"


def _review_context(review) -> dict:
    if review is None:
        return {
            "is_confirmed": False,
            "confirmed_by": None,
            "confirmed_at": None,
            "review_status": "не подтверждено",
            "confirmed_label": None,
            "comment": None,
        }

    return {
        "is_confirmed": review.review_status == REVIEW_STATUS_CONFIRMED,
        "confirmed_by": review.analyst.username if review.analyst else None,
        "confirmed_at": review.reviewed_at,
        "review_status": review.review_status,
        "confirmed_label": review.confirmed_label,
        "comment": review.comment,
    }


def _sorted_analysis_items(items) -> list:
    """Возвращает результаты анализа в устойчивом порядке даже для старых записей."""
    return sorted(
        items,
        key=lambda item: (
            item.item_index is None,
            item.item_index if item.item_index is not None else item.id,
            item.id,
        ),
    )


def _csv_missing_features(item) -> str:
    """Преобразует список пропущенных признаков в строку для экспорта CSV."""
    missing_features = item.missing_features or []
    return ", ".join(str(feature) for feature in missing_features)


@router.get("/", response_class=HTMLResponse)
def index(
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
) -> HTMLResponse:
    user_or_redirect = _ensure_page_user(user)
    if isinstance(user_or_redirect, RedirectResponse):
        return user_or_redirect

    analyses = AnalysisRepository(db).list_recent_analyses(settings.history_limit)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "app_name": settings.app_name,
            "model_version": settings.model_version,
            "analyses": analyses,
            "current_user": user_or_redirect,
            "role_admin": ROLE_ADMIN,
        },
    )


@router.get("/history-page", response_class=HTMLResponse)
def history_page(
    request: Request,
    page: int = 1,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
) -> HTMLResponse:
    user_or_redirect = _ensure_page_user(user)
    if isinstance(user_or_redirect, RedirectResponse):
        return user_or_redirect

    current_page = page if page > 0 else 1
    page_size = settings.history_limit
    repository = AnalysisRepository(db)
    total_items = repository.count_analyses()
    total_pages = max(1, (total_items + page_size - 1) // page_size)
    if current_page > total_pages:
        current_page = total_pages

    analyses = repository.list_analyses_page(
        limit=page_size,
        offset=(current_page - 1) * page_size,
    )
    return templates.TemplateResponse(
        request=request,
        name="history.html",
        context={
            "app_name": settings.app_name,
            "analyses": analyses,
            "current_user": user_or_redirect,
            "role_admin": ROLE_ADMIN,
            "page": current_page,
            "total_pages": total_pages,
            "total_items": total_items,
        },
    )


@router.get("/results/{analysis_id}", response_class=HTMLResponse)
@router.get("/analysis/{analysis_id}", response_class=HTMLResponse, include_in_schema=False)
@router.get("/analyses/{analysis_id}", response_class=HTMLResponse, include_in_schema=False)
@router.get("/analysis-results/{analysis_id}", response_class=HTMLResponse, include_in_schema=False)
def analysis_result_page(
    analysis_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
) -> HTMLResponse:
    user_or_redirect = _ensure_page_user(user)
    if isinstance(user_or_redirect, RedirectResponse):
        return user_or_redirect

    repository = AnalysisRepository(db)
    analysis = _get_analysis_or_404(repository, analysis_id)
    sorted_items = _sorted_analysis_items(analysis.items)

    return templates.TemplateResponse(
        request=request,
        name="analysis_detail.html",
        context={
            "app_name": settings.app_name,
            "analysis": analysis,
            "items": sorted_items,
            "current_user": user_or_redirect,
            "role_admin": ROLE_ADMIN,
        },
    )


@router.get("/results/{analysis_id}/items/{item_id}", response_class=HTMLResponse)
def analysis_item_page(
    analysis_id: int,
    item_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
) -> HTMLResponse:
    user_or_redirect = _ensure_page_user(user)
    if isinstance(user_or_redirect, RedirectResponse):
        return user_or_redirect

    repository = AnalysisRepository(db)
    item = _get_item_or_404(repository, analysis_id, item_id)

    return templates.TemplateResponse(
        request=request,
        name="analysis_item_detail.html",
        context={
            "app_name": settings.app_name,
            "analysis": item.analysis,
            "item": item,
            "profile_display_name": _profile_display_name(item.raw_profile_json),
            "review_context": _review_context(item.analyst_review),
            "current_user": user_or_redirect,
            "can_confirm": user_or_redirect.role in {ROLE_ANALYST, ROLE_ADMIN},
            "role_admin": ROLE_ADMIN,
        },
    )


@router.post("/results/items/{item_id}/confirm")
def confirm_analysis_item(
    item_id: int,
    next_url: str = Form(...),
    comment: str = Form(""),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
) -> RedirectResponse:
    user_or_redirect = _ensure_page_user(user)
    if isinstance(user_or_redirect, RedirectResponse):
        return user_or_redirect
    if user_or_redirect.role not in {ROLE_ANALYST, ROLE_ADMIN}:
        return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)

    repository = AnalysisRepository(db)
    item = repository.get_analysis_item_by_id(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Результат пользователя не найден.")

    repository.upsert_analyst_review(
        item=item,
        analyst=user_or_redirect,
        comment=comment.strip() or None,
        confirmed_label=item.predicted_label,
    )
    db.commit()

    return RedirectResponse(
        url=_safe_next_url(next_url, f"/results/{item.analysis_id}/items/{item.id}"),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.get("/results/{analysis_id}/export.csv")
@router.get("/analysis/{analysis_id}/export.csv", include_in_schema=False)
@router.get("/analyses/{analysis_id}/export.csv", include_in_schema=False)
@router.get("/analysis-results/{analysis_id}/export.csv", include_in_schema=False)
def export_analysis_csv(
    analysis_id: int,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
) -> StreamingResponse:
    user_or_redirect = _ensure_page_user(user)
    if isinstance(user_or_redirect, RedirectResponse):
        raise HTTPException(status_code=401, detail="Требуется аутентификация.")

    repository = AnalysisRepository(db)
    analysis = _get_analysis_or_404(repository, analysis_id)
    summary = analysis.post_summary

    output = StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=[
            "analysis_id",
            "analysis_type",
            "source_url",
            "status",
            "model_version",
            "created_at",
            "completed_at",
            "summary_total_users",
            "summary_bots_count",
            "summary_humans_count",
            "summary_bots_ratio",
            "summary_avg_bot_probability",
            "vk_user_id",
            "predicted_label",
            "bot_probability",
            "missing_features_count",
            "missing_features",
            "predicted_at",
            "review_status",
            "confirmed_label",
            "confirmed_by",
            "confirmed_at",
        ],
    )
    writer.writeheader()

    for item in _sorted_analysis_items(analysis.items):
        review = _review_context(item.analyst_review)
        writer.writerow(
            {
                "analysis_id": analysis.id,
                "analysis_type": analysis.analysis_type,
                "source_url": analysis.source_url,
                "status": analysis.status,
                "model_version": analysis.model_version,
                "created_at": analysis.created_at.isoformat() if analysis.created_at else "",
                "completed_at": analysis.completed_at.isoformat() if analysis.completed_at else "",
                "summary_total_users": summary.total_users if summary else "",
                "summary_bots_count": summary.bots_count if summary else "",
                "summary_humans_count": summary.humans_count if summary else "",
                "summary_bots_ratio": summary.bots_ratio if summary else "",
                "summary_avg_bot_probability": summary.avg_bot_probability if summary else "",
                "vk_user_id": item.vk_user_id,
                "predicted_label": item.predicted_label,
                "bot_probability": item.bot_probability,
                "missing_features_count": item.missing_features_count,
                "missing_features": _csv_missing_features(item),
                "predicted_at": item.predicted_at.isoformat() if item.predicted_at else "",
                "review_status": review["review_status"],
                "confirmed_label": review["confirmed_label"] or "",
                "confirmed_by": review["confirmed_by"] or "",
                "confirmed_at": review["confirmed_at"].isoformat() if review["confirmed_at"] else "",
            }
        )

    csv_body = "\ufeff" + output.getvalue()
    return StreamingResponse(
        iter([csv_body]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="analysis_{analysis.id}.csv"'},
    )


@router.get("/admin", response_class=HTMLResponse)
@router.get("/system", response_class=HTMLResponse)
def system_info(
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
) -> HTMLResponse:
    user_or_redirect = _ensure_page_user(user)
    if isinstance(user_or_redirect, RedirectResponse):
        return user_or_redirect
    if user_or_redirect.role != ROLE_ADMIN:
        return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)

    repository = AnalysisRepository(db)
    analyses_count = db.scalar(select(func.count(Analysis.id))) or 0
    users = repository.list_system_users()

    return templates.TemplateResponse(
        request=request,
        name="system.html",
        context={
            "app_name": settings.app_name,
            "current_user": user_or_redirect,
            "model_version": settings.model_version,
            "database_url": settings.database_url,
            "history_limit": settings.history_limit,
            "users_count": len(users),
            "analyses_count": analyses_count,
            "vk_client_mode": settings.vk_client_mode,
            "users": users,
        },
    )
