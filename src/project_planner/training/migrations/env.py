"""Alembic environment for the synthetic training vertical."""

from __future__ import annotations

from alembic import context
from sqlalchemy.engine import Connection
from sqlmodel import SQLModel

# Importing the table models registers them on SQLModel.metadata.
import project_planner.training.db as training_db

target_metadata = SQLModel.metadata
create_engine_for_url = training_db.create_engine_for_url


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
    is_sqlite = connection.dialect.name == "sqlite"
    if is_sqlite:
        # SQLite batch migrations recreate tables by dropping the original. With
        # foreign key enforcement enabled, dropping a referenced parent table
        # fails and leaves a stale _alembic_tmp_* table behind. PRAGMA changes
        # only take effect outside a transaction, so clear SQLAlchemy's implicit
        # autobegin before disabling enforcement.
        connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
        connection.commit()
    try:
        context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)
        with context.begin_transaction():
            context.run_migrations()
            if is_sqlite:
                violations = connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
                if violations:
                    raise RuntimeError(f"Migration introduced foreign key violations: {violations}")
    finally:
        if is_sqlite:
            if connection.in_transaction():
                connection.rollback()
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")
            connection.commit()


def run_migrations_online() -> None:
    """Create an engine for the configured URL and run migrations."""
    connectable = create_engine_for_url(_database_url())
    try:
        with connectable.connect() as connection:
            run_migrations_with_connection(connection)
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
