from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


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
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)
    model_version_id: Mapped[Optional[int]] = mapped_column(ForeignKey("model_versions.id"), nullable=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    summary_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    model: Mapped[Optional["ModelVersion"]] = relationship(back_populates="analyses")
    items: Mapped[List["AnalysisItem"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
    )


class AnalysisItem(Base):
    __tablename__ = "analysis_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), nullable=False, index=True)
    vk_user_id: Mapped[int] = mapped_column(nullable=False, index=True)
    predicted_label: Mapped[str] = mapped_column(String(16), nullable=False)
    bot_probability: Mapped[float] = mapped_column(Float, nullable=False)
    missing_features_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    features_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    missing_features: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    raw_profile_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)

    analysis: Mapped["Analysis"] = relationship(back_populates="items")
