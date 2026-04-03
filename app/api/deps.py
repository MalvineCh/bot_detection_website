from typing import Callable, Generator, List, Optional

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import SessionLocal
from app.services.analysis_service import AnalysisService
from app.services.auth_service import AuthService


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_analysis_service(request: Request) -> AnalysisService:
    service = getattr(request.app.state, "analysis_service", None)
    if service is None:
        raise HTTPException(status_code=500, detail="Сервис анализа не инициализирован.")
    return service


def get_auth_service(request: Request) -> AuthService:
    service = getattr(request.app.state, "auth_service", None)
    if service is None:
        raise HTTPException(status_code=500, detail="Сервис авторизации не инициализирован.")
    return service


def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
) -> Optional[User]:
    """Возвращает текущего пользователя по идентификатору из сессии."""
    user_id = request.session.get("user_id")
    if user_id is None:
        return None

    user = db.get(User, user_id)
    if user is None or not user.is_active:
        request.session.clear()
        return None
    return user


def require_user(
    request: Request,
    db: Session = Depends(get_db),
) -> User:
    """Требует наличия аутентифицированного пользователя для API-эндпоинта."""
    user = get_current_user(request=request, db=db)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется аутентификация.",
        )
    return user


def require_role(allowed_roles: List[str]) -> Callable:
    """Создаёт зависимость для проверки роли пользователя."""

    def dependency(
        request: Request,
        db: Session = Depends(get_db),
    ) -> User:
        user = require_user(request=request, db=db)
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Недостаточно прав для выполнения операции.",
            )
        return user

    return dependency
