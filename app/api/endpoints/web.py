from typing import Optional

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import get_current_user, get_db
from app.core.config import settings
from app.db.models import Analysis, User
from app.services.auth_service import ROLE_ADMIN


router = APIRouter()
templates = Jinja2Templates(directory=str(settings.templates_dir))


def redirect_to_login() -> RedirectResponse:
    """Возвращает перенаправление на страницу входа."""
    return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/", response_class=HTMLResponse)
def index(
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
) -> HTMLResponse:
    if user is None:
        return redirect_to_login()

    stmt = (
        select(Analysis)
        .options(selectinload(Analysis.items))
        .order_by(desc(Analysis.created_at))
        .limit(settings.history_limit)
    )
    analyses = db.scalars(stmt).all()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "app_name": settings.app_name,
            "model_version": settings.model_version,
            "analyses": analyses,
            "current_user": user,
            "role_admin": ROLE_ADMIN,
        },
    )


@router.get("/system", response_class=HTMLResponse)
def system_info(
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
) -> HTMLResponse:
    if user is None:
        return redirect_to_login()
    if user.role != ROLE_ADMIN:
        return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)

    analyses_count = db.scalar(select(func.count(Analysis.id))) or 0
    users_count = db.scalar(select(func.count(User.id))) or 0

    return templates.TemplateResponse(
        request=request,
        name="system.html",
        context={
            "app_name": settings.app_name,
            "current_user": user,
            "model_version": settings.model_version,
            "database_url": settings.database_url,
            "history_limit": settings.history_limit,
            "users_count": users_count,
            "analyses_count": analyses_count,
        },
    )
