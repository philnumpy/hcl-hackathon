"""Create the local registry and seed missing demo accounts."""

from secrets import token_urlsafe
from uuid import uuid4

import bcrypt

from backend.config import get_settings
from backend.database import Registry
from backend.schemas import Role


def main() -> None:
    registry = Registry(get_settings().database_path)
    registry.initialize()
    accounts: list[tuple[str, str]] = []
    with registry.connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        for role in Role:
            if connection.execute("SELECT 1 FROM users WHERE username = ?", (role.value,)).fetchone():
                continue
            password = token_urlsafe(20)
            connection.execute(
                "INSERT INTO users (user_id, username, password_hash, role) VALUES (?, ?, ?, ?)",
                (uuid4().hex, role.value, bcrypt.hashpw(password.encode(), bcrypt.gensalt()), role.value),
            )
            accounts.append((role.value, password))
    for username, password in accounts:
        print(f"{username}: {password}")
    print(f"Initialized {registry.path}. Save newly generated passwords before closing this terminal.")


if __name__ == "__main__":
    main()
