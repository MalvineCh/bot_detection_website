from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import ModelVersion
from app.db.session import engine
from app.ml.pipeline import ModelManager
from app.services.auth_service import AuthService


def create_db_and_tables() -> None:
    Base.metadata.create_all(bind=engine)


def sync_model_version(db: Session, model_manager: ModelManager) -> ModelVersion:
    stmt = select(ModelVersion).where(ModelVersion.version == model_manager.version)
    model_record = db.scalar(stmt)

    if model_record is None:
        model_record = ModelVersion(
            version=model_manager.version,
            algorithm=model_manager.algorithm_name,
            dataset_path=str(model_manager.dataset_path),
            feature_columns=model_manager.metadata.feature_columns,
            numeric_columns=model_manager.metadata.numeric_columns,
            categorical_columns=model_manager.metadata.categorical_columns,
            is_active=True,
        )
        db.add(model_record)
    else:
        model_record.algorithm = model_manager.algorithm_name
        model_record.dataset_path = str(model_manager.dataset_path)
        model_record.feature_columns = model_manager.metadata.feature_columns
        model_record.numeric_columns = model_manager.metadata.numeric_columns
        model_record.categorical_columns = model_manager.metadata.categorical_columns
        model_record.is_active = True

    db.commit()
    db.refresh(model_record)
    return model_record


def seed_default_users(db: Session, auth_service: AuthService) -> None:
    """Создаёт минимальный набор пользователей для прототипа авторизации."""
    auth_service.seed_default_users(db)
