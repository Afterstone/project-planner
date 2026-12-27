"""Alembic environment for the synthetic training vertical."""

from __future__ import annotations

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import Connection
from sqlmodel import SQLModel

# Importing the table models registers them on SQLModel.metadata.
import project_planner.training.db as training_db  # noqa: F401

target_metadata = SQLModel.metadata


def _database_url() -> str:
    url = context.config.get_main_option("sqlalchemy.url")
    if not url:
        raise RuntimeError("Alembic configuration is missing sqlalchemy.url.")
    return url


def run_migrations_offline() -> None:
    """Run migrations without creating an engine."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_with_connection(connection: Connection) -> None:
    """Run migrations against an existing connection."""
    context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Create an engine for the configured URL and run migrations."""
    connectable = create_engine(_database_url(), poolclass=pool.NullPool, future=True)
    try:
        with connectable.connect() as connection:
            run_migrations_with_connection(connection)
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
