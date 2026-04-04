from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str


class ProfileAnalyzeRequest(BaseModel):
    profile_url: str = Field(..., examples=["https://vk.com/id123456"])


class PostCommentsAnalyzeRequest(BaseModel):
    post_url: str = Field(..., examples=["https://vk.com/wall-12345_67890"])


class AnalystReviewResponse(BaseModel):
    review_status: str
    confirmed_label: Optional[str] = None
    comment: Optional[str] = None
    analyst_user_id: int
    confirmed_by: Optional[str] = None
    confirmed_at: Optional[datetime] = None
    is_confirmed: bool = False
    reviewed_at: datetime


class AnalysisItemResult(BaseModel):
    vk_user_id: int
    predicted_label: str
    bot_probability: float
    used_model_version: str
    missing_features_count: int
    timestamp: datetime


class AnalysisItemDetailsResponse(BaseModel):
    id: int
    item_index: int
    vk_user_id: int
    predicted_label: str
    bot_probability: float
    missing_features_count: int
    missing_features: List[str]
    predicted_at: datetime
    raw_features_json: Optional[Dict[str, Any]] = None
    feature_vector_json: Optional[Dict[str, Any]] = None
    raw_profile_json: Dict[str, Any]
    analyst_review: Optional[AnalystReviewResponse] = None


class PostCommentsAnalyzeSummary(BaseModel):
    total_users: int
    bots_count: int
    humans_count: int
    bots_ratio: float
    avg_bot_probability: Optional[float] = None


class ProfileAnalyzeResponse(BaseModel):
    analysis_id: int
    analysis_type: str
    source_kind: str
    source_url: str
    model_version: str
    status: str
    result: AnalysisItemResult
    created_at: datetime
    completed_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class PostCommentsAnalyzeResponse(BaseModel):
    analysis_id: int
    analysis_type: str
    source_kind: str
    source_url: str
    model_version: str
    status: str
    summary: PostCommentsAnalyzeSummary
    results: List[AnalysisItemResult]
    created_at: datetime
    completed_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class AnalysisHistoryItem(BaseModel):
    id: int
    analysis_type: str
    source_kind: str
    source_url: str
    model_version: str
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    results_count: int
    summary: Optional[PostCommentsAnalyzeSummary] = None
    requested_by_username: Optional[str] = None


class AnalysisDetailsResponse(BaseModel):
    id: int
    analysis_type: str
    source_kind: str
    source_url: str
    model_version: str
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    requested_by_username: Optional[str] = None
    items_count: int
    summary: Optional[PostCommentsAnalyzeSummary] = None
    items: List[AnalysisItemDetailsResponse]
