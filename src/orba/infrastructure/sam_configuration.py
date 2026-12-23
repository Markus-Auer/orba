from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from orba.application.sam_startup import (
    InvalidLocalSamConfigurationError, LocalSamServerConfiguration,
)


def resolve_local_sam_configuration(
    configuration: LocalSamServerConfiguration, *, standalone: bool = False,
) -> LocalSamServerConfiguration:
    """Normalize overrides; source launch requires the existing development resources."""
    if configuration.backend == "sam3":
        checkpoint = configuration.model_checkpoint
        checkpoint = checkpoint.expanduser().resolve() if checkpoint else None
        if checkpoint is None or not checkpoint.is_file() or not os.access(checkpoint, os.R_OK):
            raise InvalidLocalSamConfigurationError("Choose a readable SAM 3.1 Multiplex checkpoint.")
        return replace(configuration, model_checkpoint=checkpoint, sam_repo_path=None, model_config=None)

    repo = configuration.sam_repo_path
    checkpoint = configuration.model_checkpoint
    config = configuration.model_config.strip() if configuration.model_config else None
    if repo is not None:
        repo = Path(repo).expanduser().resolve()
    if repo is not None or not standalone:
        if repo is None or not repo.is_dir() or not os.access(repo, os.R_OK):
            raise InvalidLocalSamConfigurationError("The SAM repository must be an existing readable directory.")
    if checkpoint is not None:
        checkpoint = Path(checkpoint).expanduser().resolve()
    if checkpoint is not None or not standalone:
        if checkpoint is None or not checkpoint.is_file() or not os.access(checkpoint, os.R_OK):
            raise InvalidLocalSamConfigurationError("The model checkpoint must be an existing readable file.")
    if not config and not standalone:
        raise InvalidLocalSamConfigurationError("A model config is required.")
    if config:
        path = Path(config).expanduser()
        if path.is_absolute():
            if not path.is_file() or not os.access(path, os.R_OK):
                raise InvalidLocalSamConfigurationError("The model config must be an existing readable file.")
            config = str(path.resolve())
        elif repo is not None:
            path = repo / "sam2" / path
            if not path.is_file() or not os.access(path, os.R_OK):
                raise InvalidLocalSamConfigurationError("The model config was not found inside the SAM repository.")
    return replace(configuration, sam_repo_path=repo, model_checkpoint=checkpoint, model_config=config)
