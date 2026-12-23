from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from orba.infrastructure.orm_models import Base
from orba.infrastructure.database import sqlite_url_from_path
from orba.infrastructure.runtime_paths import RuntimePaths

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url") or sqlite_url_from_path(RuntimePaths.discover().default_project.database_path)
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    supplied_connection = config.attributes.get("connection")
    if supplied_connection is not None:
        _migrate_connection(supplied_connection)
        return

    url = config.get_main_option("sqlalchemy.url")
    if not url:
        path = RuntimePaths.discover().default_project.database_path
        path.parent.mkdir(parents=True, exist_ok=True)
        url = sqlite_url_from_path(path)
    connectable = create_engine(url, poolclass=pool.NullPool)
    try:
        with connectable.connect() as connection:
            _migrate_connection(connection)
    finally:
        connectable.dispose()


def _migrate_connection(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
