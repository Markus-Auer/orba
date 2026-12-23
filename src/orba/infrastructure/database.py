from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from orba.infrastructure.runtime_paths import RuntimePaths


def resolve_default_database_path(
    base_directory: Path | str | None = None,
) -> Path:
    """Resolve managed storage; an injected base is a user-data directory."""
    if base_directory is not None:
        return (Path(base_directory).expanduser() / "analysis.sqlite3").resolve()
    return RuntimePaths.discover().default_project.database_path


def sqlite_url_from_path(db_path: Path | str) -> str:
    return f"sqlite:///{Path(db_path)}"


def create_sqlite_engine(db_path: Path | str) -> Engine:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    engine = create_engine(sqlite_url_from_path(db_path), future=True)
    _enable_sqlite_foreign_keys(engine)
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@contextmanager
def session_scope(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _enable_sqlite_foreign_keys(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
