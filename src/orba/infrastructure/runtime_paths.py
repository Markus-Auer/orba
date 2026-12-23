from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Protocol

from platformdirs import PlatformDirs


class UserDirectories(Protocol):
    user_data_path: Path
    user_state_path: Path
    user_log_path: Path


@dataclass(frozen=True)
class ProjectPaths:
    database_path: Path
    artifact_root: Path


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved runtime locations. Constructing this value creates no files."""

    user_data_directory: Path
    user_state_directory: Path
    user_log_directory: Path
    resource_directory: Path
    executable_directory: Path
    python_executable: Path | None
    platform_name: str
    frozen: bool
    bundle_directory: Path | None = None

    @classmethod
    def discover(
        cls,
        *,
        directories: UserDirectories | None = None,
        platform_name: str | None = None,
        executable: Path | str | None = None,
        frozen: bool | None = None,
        resource_directory: Path | None = None,
        bundle_directory: Path | None = None,
    ) -> RuntimePaths:
        directories = directories or PlatformDirs(
            "DNAO-Analysis", appauthor=False, roaming=False,
            version=None, ensure_exists=False,
        )
        is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
        # Resolving a venv interpreter symlink would select the system interpreter.
        executable_path = Path(executable or sys.executable).expanduser().absolute()
        if bundle_directory is None and is_frozen:
            raw_bundle = getattr(sys, "_MEIPASS", None)
            bundle_directory = Path(raw_bundle) if raw_bundle else None
        package_directory = resource_directory or Path(str(resources.files("orba")))
        return cls(
            directories.user_data_path.expanduser().resolve(),
            directories.user_state_path.expanduser().resolve(),
            directories.user_log_path.expanduser().resolve(),
            package_directory.resolve(),
            executable_path.resolve().parent if is_frozen else executable_path.parent,
            None if is_frozen else executable_path,
            platform_name or sys.platform,
            is_frozen,
            bundle_directory,
        )

    @property
    def migration_directory(self) -> Path:
        return self.resource_directory / "infrastructure" / "migrations"

    @property
    def default_project(self) -> ProjectPaths:
        return ProjectPaths(
            self.user_data_directory / "analysis.sqlite3",
            self.user_data_directory / "artifacts",
        )

    @property
    def sam_server_executable(self) -> Path:
        name = "dnao-sam-server.exe" if self.platform_name == "win32" else "dnao-sam-server"
        return self.executable_directory / "server" / name

    def project_paths(
        self, *, database_path: Path | None = None, artifact_root: Path | None = None,
    ) -> ProjectPaths:
        defaults = self.default_project
        return ProjectPaths(
            database_path.expanduser().resolve() if database_path is not None else defaults.database_path,
            artifact_root.expanduser().resolve() if artifact_root is not None else defaults.artifact_root,
        )
