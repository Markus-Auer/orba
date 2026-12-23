from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from orba.infrastructure.runtime_paths import RuntimePaths


@dataclass(frozen=True)
class SamResourceDefaults:
    """Server-owned model resources supplied by its composition, never by the client layout."""

    sam_repo_path: Path | None = None
    checkpoint_path: Path | None = None
    model_config: str | None = None


def discover_packaged_server_defaults(
    runtime_paths: RuntimePaths, *, checkpoint_overridden: bool = False,
    config_overridden: bool = False,
) -> SamResourceDefaults:
    """Read optional, relocatable server defaults; never search the caller's CWD.

    Only fields still needed by the CLI are validated. Explicit resources must
    not depend on an unused packaged model component.
    """
    if not runtime_paths.frozen or (checkpoint_overridden and config_overridden):
        return SamResourceDefaults()
    model_directory = runtime_paths.executable_directory / "models"
    manifest = model_directory / "defaults.json"
    try:
        raw = manifest.read_text(encoding="utf-8")
    except FileNotFoundError:
        return SamResourceDefaults()
    values = json.loads(raw)
    if not isinstance(values, dict):
        raise ValueError("Packaged SAM defaults must be a JSON object")

    checkpoint = None
    if not checkpoint_overridden:
        name = values.get("checkpoint_path")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Packaged SAM defaults require checkpoint_path")
        relative = Path(name.replace("\\", "/"))
        if relative.is_absolute() or PureWindowsPath(name).drive:
            raise ValueError("Packaged checkpoint_path must be relative to models")
        checkpoint = (model_directory / relative).resolve()
        if not checkpoint.is_relative_to(model_directory.resolve()):
            raise ValueError("Packaged checkpoint_path must stay inside models")
        if not checkpoint.is_file():
            raise ValueError(f"Packaged SAM checkpoint is missing: {checkpoint}")

    config = None
    if not config_overridden:
        config = values.get("model_config")
        if not isinstance(config, str) or not config.strip():
            raise ValueError("Packaged SAM defaults require model_config")
        config = config.replace("\\", "/")
        if (Path(config).is_absolute() or PureWindowsPath(config).drive
                or ".." in Path(config).parts or not config.endswith(".yaml")):
            raise ValueError("Packaged model_config must be a SAM2 package YAML identifier")
    return SamResourceDefaults(checkpoint_path=checkpoint, model_config=config)


def resolve_server_resources(
    *, sam_repo_path: Path | None, checkpoint_path: Path | None,
    model_config: str | None, defaults: SamResourceDefaults,
) -> SamResourceDefaults:
    repo = sam_repo_path if sam_repo_path is not None else defaults.sam_repo_path
    checkpoint = checkpoint_path if checkpoint_path is not None else defaults.checkpoint_path
    config = model_config if model_config is not None else defaults.model_config
    if config is not None:
        path = Path(config).expanduser()
        config = str(path.resolve()) if path.is_absolute() else config.replace("\\", "/")
    return SamResourceDefaults(
        repo.expanduser().resolve() if repo is not None else None,
        checkpoint.expanduser().resolve() if checkpoint is not None else None,
        config,
    )
