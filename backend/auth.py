"""Signed, expiring sessions that can be revoked in SQLite."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import bcrypt
import jwt

from backend.config import Settings
from backend.database import Registry
from backend.schemas import AuthenticationRequest, TokenResponse, User


class AuthService:
    def __init__(self, registry: Registry, settings: Settings) -> None:
        self.registry = registry
        self.settings = settings
        self._dummy_hash = bcrypt.hashpw(b"invalid demo account", bcrypt.gensalt())

    def _secret(self) -> str:
        configured = self.settings.jwt_secret
        if configured is None or len(configured.get_secret_value().encode()) < 32:
            raise RuntimeError("Set JWT_SECRET to a strong secret of at least 32 bytes")
        return configured.get_secret_value()

    def login(self, credentials: AuthenticationRequest) -> TokenResponse | None:
        password = credentials.password.encode()
        if len(password) > 72:
            return None
        secret = self._secret()
        with self.registry.connection() as connection:
            account = connection.execute(
                "SELECT * FROM users WHERE username = ?", (credentials.username.strip().lower(),)
            ).fetchone()
            password_hash = account["password_hash"] if account else self._dummy_hash
            if not bcrypt.checkpw(password, password_hash) or account is None:
                return None
            user = User.model_validate(dict(account))
            session_id = uuid4().hex
            expires_at = datetime.now(UTC) + timedelta(minutes=self.settings.session_minutes)
            epoch = int(expires_at.timestamp())
            connection.execute("DELETE FROM sessions WHERE expires_at <= ?", (int(datetime.now(UTC).timestamp()),))
            connection.execute(
                "INSERT INTO sessions (session_id, user_id, expires_at) VALUES (?, ?, ?)",
                (session_id, user.user_id, epoch),
            )
        token = jwt.encode(
            {"sub": user.user_id, "jti": session_id, "exp": epoch, "iss": "policy-evidence"},
            secret,
            algorithm="HS256",
        )
        return TokenResponse(access_token=token, user=user)

    def identify(self, token: str) -> tuple[User, str] | None:
        try:
            claims = jwt.decode(
                token,
                self._secret(),
                algorithms=["HS256"],
                issuer="policy-evidence",
                options={"require": ["sub", "jti", "exp", "iss"]},
            )
        except jwt.InvalidTokenError:
            return None
        with self.registry.connection() as connection:
            account = connection.execute(
                """
                SELECT u.user_id, u.username, u.role FROM users u
                JOIN sessions s ON s.user_id = u.user_id
                WHERE u.user_id = ? AND s.session_id = ? AND s.expires_at > ?
                """,
                (claims["sub"], claims["jti"], int(datetime.now(UTC).timestamp())),
            ).fetchone()
        return (User.model_validate(dict(account)), claims["jti"]) if account else None

    def logout(self, session_id: str) -> None:
        with self.registry.connection() as connection:
            connection.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
