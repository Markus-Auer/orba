from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DesktopRuntimeOptions:
    database_path: Path | None = None
    artifact_root: Path | None = None
    sam_server_executable: Path | None = None


def parse_runtime_options(argv: list[str]) -> tuple[DesktopRuntimeOptions, list[str]]:
    parser = argparse.ArgumentParser(prog="dnao-desktop")
    parser.add_argument("--db-path", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--sam-server-executable", type=Path)
    args, qt_arguments = parser.parse_known_args(argv)
    return DesktopRuntimeOptions(args.db_path, args.artifact_root, args.sam_server_executable), qt_arguments
