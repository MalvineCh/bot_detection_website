from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import get_db
from app.core.config import settings
from app.db.models import Analysis


router = APIRouter()
templates = Jinja2Templates(directory=str(settings.templates_dir))


@router.get("/", response_class=HTMLResponse)
def index(request: Request, db: Session = Depends(get_db)) -> HTMLResponse:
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
        },
    )
