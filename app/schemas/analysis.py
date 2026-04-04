from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ProfileAnalyzeRequest(BaseModel):
    profile_url: str = Field(..., examples=["https://vk.com/id123456"])


class PostCommentsAnalyzeRequest(BaseModel):
    post_url: str = Field(..., examples=["https://vk.com/wall-12345_67890"])


class AnalysisItemResult(BaseModel):
    vk_user_id: int
    predicted_label: str
    bot_probability: float
    used_model_version: str
    missing_features_count: int
    timestamp: datetime


class PostCommentsAnalyzeSummary(BaseModel):
    total_users: int
    bots_count: int
    humans_count: int
    bots_ratio: float


class ProfileAnalyzeResponse(BaseModel):
    analysis_id: int
    analysis_type: str
    source_url: str
    model_version: str
    status: str
    result: AnalysisItemResult
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class PostCommentsAnalyzeResponse(BaseModel):
    analysis_id: int
    analysis_type: str
    source_url: str
    model_version: str
    status: str
    summary: PostCommentsAnalyzeSummary
    results: List[AnalysisItemResult]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AnalysisHistoryItem(BaseModel):
    id: int
    analysis_type: str
    source_url: str
    model_version: str
    status: str
    created_at: datetime
    results_count: int
    summary_json: Optional[Dict[str, Any]] = None
