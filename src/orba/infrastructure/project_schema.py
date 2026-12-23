"""The application's database contract and installed Alembic resources."""
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory

from orba.infrastructure.runtime_paths import RuntimePaths


EXPECTED_PROJECT_DATABASE_REVISION = "0009_automatic_occupancy"


class DefaultProjectInitializationError(RuntimeError):
    """Project initialization or its bundled migration resources are unavailable."""


def migration_config(migration_directory: Path | None = None) -> Config:
    directory = migration_directory or RuntimePaths.discover().migration_directory
    if not (directory / "env.py").is_file():
        raise DefaultProjectInitializationError("Project migration resources are unavailable. Repair the installation.")
    config = Config()
    config.set_main_option("script_location", str(directory).replace("%", "%%"))
    return config


def bundled_revisions(config: Config) -> set[str]:
    try:
        graph = ScriptDirectory.from_config(config)
        if graph.get_heads() == [EXPECTED_PROJECT_DATABASE_REVISION]:
            return {script.revision for script in graph.iterate_revisions(EXPECTED_PROJECT_DATABASE_REVISION, "base")}
    except Exception as error:
        raise DefaultProjectInitializationError("Project migration scripts are incomplete. Repair the installation.") from error
    raise DefaultProjectInitializationError("Migration head and project validation revision disagree. Repair the installation.")


def recovery_marker(path: Path) -> Path:
    return path.with_name(path.name + ".dnao-migration.json")
