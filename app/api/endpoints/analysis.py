from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import get_analysis_service, get_db
from app.db.models import Analysis
from app.schemas.analysis import (
    AnalysisHistoryItem,
    PostCommentsAnalyzeRequest,
    PostCommentsAnalyzeResponse,
    ProfileAnalyzeRequest,
    ProfileAnalyzeResponse,
)
from app.services.analysis_service import AnalysisService


router = APIRouter()


@router.post("/analyze/profile", response_model=ProfileAnalyzeResponse, status_code=status.HTTP_201_CREATED)
def analyze_profile(
    payload: ProfileAnalyzeRequest,
    db: Session = Depends(get_db),
    service: AnalysisService = Depends(get_analysis_service),
) -> ProfileAnalyzeResponse:
    try:
        return service.analyze_profile(db, payload.profile_url)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post(
    "/analyze/post-comments",
    response_model=PostCommentsAnalyzeResponse,
    status_code=status.HTTP_201_CREATED,
)
def analyze_post_comments(
    payload: PostCommentsAnalyzeRequest,
    db: Session = Depends(get_db),
    service: AnalysisService = Depends(get_analysis_service),
) -> PostCommentsAnalyzeResponse:
    try:
        return service.analyze_post_comments(db, payload.post_url)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/analyses", response_model=List[AnalysisHistoryItem])
def list_analyses(db: Session = Depends(get_db)) -> List[AnalysisHistoryItem]:
    stmt = (
        select(Analysis)
        .options(selectinload(Analysis.items))
        .order_by(desc(Analysis.created_at))
        .limit(20)
    )
    analyses = db.scalars(stmt).all()
    return [
        AnalysisHistoryItem(
            id=analysis.id,
            analysis_type=analysis.analysis_type,
            source_url=analysis.source_url,
            model_version=analysis.model_version,
            created_at=analysis.created_at,
            results_count=len(analysis.items),
            summary_json=analysis.summary_json,
        )
        for analysis in analyses
    ]
