"""SQLite registry, authorization rules and audit storage."""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from backend.permissions import ROLE_PERMISSIONS
from backend.schemas import (
    AnswerResponse,
    AuditRecord,
    DocumentMetadata,
    FeedbackRequest,
    RetrievedChunk,
    Role,
    SourceDocument,
    User,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash BLOB NOT NULL,
    role TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    expires_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS category_permissions (
    role TEXT NOT NULL,
    category TEXT NOT NULL,
    PRIMARY KEY (role, category)
);
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    policy_id TEXT NOT NULL,
    category TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    source_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_category ON documents(category);
CREATE TABLE IF NOT EXISTS document_permissions (
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    allowed INTEGER NOT NULL CHECK (allowed IN (0, 1)),
    PRIMARY KEY (document_id, role)
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    passage INTEGER NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id, passage);
CREATE TABLE IF NOT EXISTS index_settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    profile TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
    query_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    created_at TEXT NOT NULL,
    document_ids TEXT NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_user ON audit(user_id, created_at);
"""


class Registry:
    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA)
            connection.executemany(
                "INSERT OR IGNORE INTO category_permissions (role, category) VALUES (?, ?)",
                [(role, category) for role, categories in ROLE_PERMISSIONS.items() for category in categories],
            )

    def documents(self, user: User) -> list[DocumentMetadata]:
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT d.metadata_json FROM documents d
                JOIN users u ON u.user_id = ? AND u.role = ?
                JOIN category_permissions cp ON cp.role = u.role AND cp.category = d.category
                LEFT JOIN document_permissions dp ON dp.document_id = d.document_id AND dp.role = u.role
                WHERE COALESCE(dp.allowed, 1) = 1
                ORDER BY d.policy_id, d.document_id
                """,
                (user.user_id, user.role),
            ).fetchall()
        return [DocumentMetadata.model_validate_json(row["metadata_json"]) for row in rows]

    def document_source(self, user: User, document_id: str) -> SourceDocument | None:
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT d.source_json FROM documents d
                JOIN users u ON u.user_id = ? AND u.role = ?
                JOIN category_permissions cp ON cp.role = u.role AND cp.category = d.category
                LEFT JOIN document_permissions dp ON dp.document_id = d.document_id AND dp.role = u.role
                WHERE d.document_id = ? AND COALESCE(dp.allowed, 1) = 1
                """,
                (user.user_id, user.role, document_id),
            ).fetchone()
        return SourceDocument.model_validate_json(row["source_json"]) if row else None

    def set_document_permission(self, document_id: str, role: Role, allowed: bool) -> bool:
        with self.connection() as connection:
            if not connection.execute("SELECT 1 FROM documents WHERE document_id = ?", (document_id,)).fetchone():
                return False
            connection.execute(
                """
                INSERT INTO document_permissions (document_id, role, allowed) VALUES (?, ?, ?)
                ON CONFLICT (document_id, role) DO UPDATE SET allowed = excluded.allowed
                """,
                (document_id, role, allowed),
            )
        return True

    def chunks(self, document_ids: Sequence[str]) -> list[RetrievedChunk]:
        if not document_ids:
            return []
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT payload FROM chunks
                WHERE document_id IN (SELECT value FROM json_each(?))
                ORDER BY document_id, passage
                """,
                (json.dumps(list(document_ids)),),
            ).fetchall()
        return [RetrievedChunk.model_validate_json(row["payload"]) for row in rows]

    def check_index_profile(self, profile: str) -> None:
        with self.connection() as connection:
            row = connection.execute("SELECT profile FROM index_settings WHERE id = 1").fetchone()
        if row and row["profile"] != profile:
            raise ValueError("Chunking or embedding settings differ from this index. Use fresh storage for a new profile.")

    def record_answer(self, user: User, response: AnswerResponse, error_code: str | None = None) -> None:
        record = AuditRecord(
            query_id=response.query_id,
            user=user,
            timestamp=datetime.now(UTC),
            response=response,
            retrieved_chunk_ids=[chunk.citation.chunk_id for chunk in response.evidence],
            error_code=error_code,
        )
        document_ids = {citation.document_id for citation in response.citations}
        document_ids.update(chunk.citation.document_id for chunk in response.evidence)
        document_ids.update(document.document_id for document in response.versions)
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO audit (query_id, user_id, created_at, document_ids, record) VALUES (?, ?, ?, ?, ?)",
                (response.query_id, user.user_id, record.timestamp.isoformat(), json.dumps(sorted(document_ids)),
                 record.model_dump_json()),
            )

    def audit_records(self, user: User, query_id: str | None = None, limit: int = 50) -> list[AuditRecord]:
        authorized_ids = {document.document_id for document in self.documents(user)}
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT document_ids, record FROM audit
                WHERE (user_id = ? OR ? = 'admin') AND (? IS NULL OR query_id = ?)
                ORDER BY created_at DESC LIMIT ?
                """,
                (user.user_id, user.role, query_id, query_id, limit),
            ).fetchall()
        return [
            AuditRecord.model_validate_json(row["record"])
            for row in rows
            if authorized_ids.issuperset(json.loads(row["document_ids"]))
        ]

    def save_feedback(self, user: User, feedback: FeedbackRequest) -> bool:
        records = self.audit_records(user, query_id=feedback.query_id, limit=1)
        if not records or records[0].user.user_id != user.user_id:
            return False
        with self.connection() as connection:
            connection.execute(
                "UPDATE audit SET record = json_set(record, '$.feedback', json(?)) WHERE query_id = ?",
                (feedback.model_dump_json(), feedback.query_id),
            )
        return True

    def save_review(self, user: User, query_id: str, comment: str) -> bool:
        if user.role is not Role.ADMIN or not self.audit_records(user, query_id=query_id, limit=1):
            return False
        with self.connection() as connection:
            connection.execute(
                "UPDATE audit SET record = json_set(record, '$.reviewer_comment', ?) WHERE query_id = ?",
                (comment, query_id),
            )
        return True
