from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import User


ROLE_ADMIN = "admin"
ROLE_ANALYST = "analyst"
PBKDF2_ITERATIONS = 390000


def hash_password(password: str) -> str:
    """Формирует безопасный хэш пароля с солью для хранения в базе данных."""
    salt = secrets.token_hex(16)
    derived_key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return "pbkdf2_sha256${iterations}${salt}${digest}".format(
        iterations=PBKDF2_ITERATIONS,
        salt=salt,
        digest=derived_key.hex(),
    )


def verify_password(password: str, password_hash: str) -> bool:
    """Проверяет пароль пользователя относительно сохранённого хэша."""
    try:
        algorithm, iterations, salt, digest = password_hash.split("$", 3)
    except ValueError:
        return False

    if algorithm != "pbkdf2_sha256":
        return False

    derived_key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        int(iterations),
    )
    return hmac.compare_digest(derived_key.hex(), digest)


@dataclass
class AuthService:
    """Сервис минимальной сессионной авторизации для прототипа."""

    settings: Settings

    def authenticate_user(self, db: Session, username: str, password: str) -> Optional[User]:
        """Возвращает пользователя при успешной аутентификации."""
        stmt = select(User).where(User.username == username, User.is_active.is_(True))
        user = db.scalar(stmt)
        if user is None:
            return None
        if not verify_password(password, user.password_hash):
            return None
        return user

    def seed_default_users(self, db: Session) -> None:
        """Создаёт или обновляет минимальный набор пользователей прототипа."""
        self._upsert_user(
            db=db,
            username=self.settings.default_admin_username,
            password=self.settings.default_admin_password,
            role=ROLE_ADMIN,
        )
        self._upsert_user(
            db=db,
            username=self.settings.default_analyst_username,
            password=self.settings.default_analyst_password,
            role=ROLE_ANALYST,
        )
        db.commit()

    def _upsert_user(self, db: Session, username: str, password: str, role: str) -> None:
        stmt = select(User).where(User.username == username)
        user = db.scalar(stmt)
        if user is None:
            user = User(
                username=username,
                password_hash=hash_password(password),
                role=role,
                is_active=True,
            )
            db.add(user)
            return

        user.password_hash = hash_password(password)
        user.role = role
        user.is_active = True
