from __future__ import annotations

from sqlalchemy import inspect, select, text
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import (
    ANALYSIS_STATUS_COMPLETED,
    ANALYSIS_TYPE_POST_COMMENTS,
    SOURCE_KIND_POST_URL,
    SOURCE_KIND_PROFILE_URL,
    Analysis,
    AnalysisItem,
    ModelVersion,
    PostCommentsAnalysisSummary,
)
from app.db.session import SessionLocal, engine
from app.ml.pipeline import ModelManager
from app.services.auth_service import AuthService


def create_db_and_tables() -> None:
    Base.metadata.create_all(bind=engine)
    ensure_additive_schema_updates()
    backfill_database_state()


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


def ensure_additive_schema_updates() -> None:
    """Добавляет недостающие колонки в существующие таблицы без разрушительных миграций."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    dialect_name = engine.dialect.name

    schema_updates = {
        "analyses": {
            "source_kind": _column_type_by_dialect(dialect_name, "varchar32"),
            "error_message": _column_type_by_dialect(dialect_name, "text"),
            "requested_by_user_id": _column_type_by_dialect(dialect_name, "integer"),
            "completed_at": _column_type_by_dialect(dialect_name, "datetime"),
        },
        "analysis_items": {
            "item_index": _column_type_by_dialect(dialect_name, "integer"),
            "raw_features_json": _column_type_by_dialect(dialect_name, "json"),
            "feature_vector_json": _column_type_by_dialect(dialect_name, "json"),
            "predicted_at": _column_type_by_dialect(dialect_name, "datetime"),
        },
    }

    with engine.begin() as connection:
        for table_name, columns in schema_updates.items():
            if table_name not in existing_tables:
                continue

            existing_columns = {column["name"] for column in inspector.get_columns(table_name)}
            for column_name, column_type in columns.items():
                if column_name in existing_columns:
                    continue
                connection.execute(
                    text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")
                )


def backfill_database_state() -> None:
    """Заполняет новые поля значениями, выводимыми из уже сохранённых записей."""
    with SessionLocal() as db:
        analyses = db.scalars(select(Analysis)).all()
        for analysis in analyses:
            if not analysis.source_kind:
                if analysis.analysis_type == ANALYSIS_TYPE_POST_COMMENTS:
                    analysis.source_kind = SOURCE_KIND_POST_URL
                else:
                    analysis.source_kind = SOURCE_KIND_PROFILE_URL

            if analysis.status == ANALYSIS_STATUS_COMPLETED and analysis.completed_at is None:
                analysis.completed_at = analysis.created_at

            if (
                analysis.analysis_type == ANALYSIS_TYPE_POST_COMMENTS
                and analysis.summary_json
                and analysis.post_summary is None
            ):
                summary_json = analysis.summary_json
                db.add(
                    PostCommentsAnalysisSummary(
                        analysis_id=analysis.id,
                        total_users=int(summary_json.get("total_users", 0)),
                        bots_count=int(summary_json.get("bots_count", 0)),
                        humans_count=int(summary_json.get("humans_count", 0)),
                        bots_ratio=float(summary_json.get("bots_ratio", 0.0)),
                        avg_bot_probability=None,
                    )
                )

        items = db.scalars(select(AnalysisItem)).all()
        for item in items:
            if item.item_index is None:
                sibling_indexes = [
                    sibling.item_index
                    for sibling in item.analysis.items
                    if sibling.id != item.id and sibling.item_index is not None
                ]
                item.item_index = max(sibling_indexes, default=-1) + 1
            if item.raw_features_json is None:
                item.raw_features_json = item.features_json
            if item.feature_vector_json is None:
                item.feature_vector_json = item.features_json
            if item.missing_features is None:
                item.missing_features = []
            if item.predicted_at is None:
                item.predicted_at = item.analysis.completed_at or item.analysis.created_at

        db.commit()


def _column_type_by_dialect(dialect_name: str, type_key: str) -> str:
    if type_key == "varchar32":
        return "VARCHAR(32)"
    if type_key == "text":
        return "TEXT"
    if type_key == "integer":
        return "INTEGER"
    if type_key == "json":
        return "JSON" if dialect_name == "postgresql" else "TEXT"
    if type_key == "datetime":
        return "TIMESTAMP WITH TIME ZONE" if dialect_name == "postgresql" else "DATETIME"
    raise ValueError("Неизвестный тип колонки для автодобавления.")
