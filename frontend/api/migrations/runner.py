"""Small transactional runner for repository-owned SQL migrations.

The repository has no Alembic setup. This runner intentionally supports the
single PostgreSQL DDL migration without introducing another migration package.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Engine, text

MIGRATION_DIR = Path(__file__).resolve().parent


def run_component02_migrations(engine: Engine) -> list[str]:
    """Apply each pending Component 02 SQL migration in its own transaction."""
    applied: list[str] = []
    migrations = sorted(MIGRATION_DIR.glob("[0-9][0-9][0-9]_*.sql"))
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(version VARCHAR(160) PRIMARY KEY, applied_at TIMESTAMP NOT NULL)"
        ))
    for migration in migrations:
        version = migration.stem
        with engine.begin() as connection:
            exists = connection.execute(
                text("SELECT 1 FROM schema_migrations WHERE version = :version"),
                {"version": version},
            ).scalar_one_or_none()
            if exists is not None:
                continue
            sql = migration.read_text(encoding="utf-8")
            for statement in (part.strip() for part in sql.split(";")):
                if statement:
                    connection.execute(text(statement))
            connection.execute(
                text("INSERT INTO schema_migrations (version, applied_at) VALUES (:version, :applied_at)"),
                {"version": version, "applied_at": datetime.now(timezone.utc)},
            )
            applied.append(version)
    return applied

