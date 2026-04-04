from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


ANALYSIS_TYPE_SINGLE_PROFILE = "single_profile"
ANALYSIS_TYPE_POST_COMMENTS = "post_comments"

SOURCE_KIND_PROFILE_URL = "profile_url"
SOURCE_KIND_POST_URL = "post_url"

ANALYSIS_STATUS_PENDING = "pending"
ANALYSIS_STATUS_COMPLETED = "completed"
ANALYSIS_STATUS_FAILED = "failed"

REVIEW_STATUS_CONFIRMED = "confirmed"
REVIEW_STATUS_REJECTED = "rejected"
REVIEW_STATUS_NEEDS_CHECK = "needs_check"


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    requested_analyses: Mapped[List["Analysis"]] = relationship(
        back_populates="requested_by_user",
        foreign_keys="Analysis.requested_by_user_id",
    )
    analyst_reviews: Mapped[List["AnalystReview"]] = relationship(back_populates="analyst")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    version: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    algorithm: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_path: Mapped[str] = mapped_column(String(255), nullable=False)
    feature_columns: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    numeric_columns: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    categorical_columns: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    trained_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)

    analyses: Mapped[List["Analysis"]] = relationship(back_populates="model")


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_kind: Mapped[str] = mapped_column(String(32), default=SOURCE_KIND_PROFILE_URL, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default=ANALYSIS_STATUS_PENDING, nullable=False, index=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    requested_by_user_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id"),
        nullable=True,
        index=True,
    )
    model_version_id: Mapped[Optional[int]] = mapped_column(ForeignKey("model_versions.id"), nullable=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    summary_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    model: Mapped[Optional["ModelVersion"]] = relationship(back_populates="analyses")
    requested_by_user: Mapped[Optional["User"]] = relationship(
        back_populates="requested_analyses",
        foreign_keys=[requested_by_user_id],
    )
    items: Mapped[List["AnalysisItem"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
    )
    post_summary: Mapped[Optional["PostCommentsAnalysisSummary"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        uselist=False,
    )


class PostCommentsAnalysisSummary(Base):
    __tablename__ = "post_comments_analysis_summaries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(
        ForeignKey("analyses.id"),
        nullable=False,
        unique=True,
        index=True,
    )
    total_users: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    bots_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    humans_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    bots_ratio: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    avg_bot_probability: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    analysis: Mapped["Analysis"] = relationship(back_populates="post_summary")


class AnalysisItem(Base):
    __tablename__ = "analysis_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), nullable=False, index=True)
    item_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    vk_user_id: Mapped[int] = mapped_column(nullable=False, index=True)
    predicted_label: Mapped[str] = mapped_column(String(16), nullable=False)
    bot_probability: Mapped[float] = mapped_column(Float, nullable=False)
    missing_features_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    features_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    raw_features_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    feature_vector_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    missing_features: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    raw_profile_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    analysis: Mapped["Analysis"] = relationship(back_populates="items")
    analyst_review: Mapped[Optional["AnalystReview"]] = relationship(
        back_populates="analysis_item",
        cascade="all, delete-orphan",
        uselist=False,
    )


class AnalystReview(Base):
    __tablename__ = "analyst_reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_item_id: Mapped[int] = mapped_column(
        ForeignKey("analysis_items.id"),
        nullable=False,
        unique=True,
        index=True,
    )
    analyst_user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    review_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=REVIEW_STATUS_CONFIRMED,
        index=True,
    )
    confirmed_label: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    analysis_item: Mapped["AnalysisItem"] = relationship(back_populates="analyst_review")
    analyst: Mapped["User"] = relationship(back_populates="analyst_reviews")
