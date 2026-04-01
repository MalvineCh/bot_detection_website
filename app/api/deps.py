from typing import Generator

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.services.analysis_service import AnalysisService


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_analysis_service(request: Request) -> AnalysisService:
    service = getattr(request.app.state, "analysis_service", None)
    if service is None:
        raise HTTPException(status_code=500, detail="Analysis service is not initialized.")
    return service
