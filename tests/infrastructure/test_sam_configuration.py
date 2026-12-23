from __future__ import annotations

from pathlib import Path

import pytest

from orba.application.sam_startup import (
    InvalidLocalSamConfigurationError,
    LocalSamServerConfiguration,
    SamDevice,
)
from orba.application.segmentation_ports import (
    InvalidSegmentationConfigurationError,
    normalize_sam_server_url,
)


from orba.infrastructure.sam_configuration import resolve_local_sam_configuration

def test_local_configuration_normalizes_valid_paths(tmp_path: Path) -> None:
    repo = tmp_path / "SAM repo"
    config = repo / "sam2" / "configs" / "model.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("model: test")
    checkpoint = tmp_path / "model checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")

    result = resolve_local_sam_configuration(LocalSamServerConfiguration(
        sam_repo_path=repo,
        model_checkpoint=checkpoint,
        model_config="configs/model.yaml",
        device="cuda",
        port=8010,
    ))

    assert result.sam_repo_path == repo.resolve()
    assert result.model_checkpoint == checkpoint.resolve()
    assert result.device is SamDevice.CUDA
    assert result.server_url == "http://127.0.0.1:8010"


def test_local_configuration_resolves_absolute_model_config(tmp_path: Path) -> None:
    repo = tmp_path / "SAM repo"
    repo.mkdir()
    checkpoint = tmp_path / "model checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    config = tmp_path / "configs" / "model.yaml"
    config.parent.mkdir()
    config.write_text("model: test")

    result = resolve_local_sam_configuration(LocalSamServerConfiguration(
        sam_repo_path=repo,
        model_checkpoint=checkpoint,
        model_config=str(config),
    ))

    assert result.model_config == str(config.resolve())


def test_local_configuration_expands_tilde_paths(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    repo = tmp_path / "SAM repo"
    config = repo / "sam2" / "configs" / "model.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("model: test")
    checkpoint = tmp_path / "model checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")

    result = resolve_local_sam_configuration(LocalSamServerConfiguration(
        sam_repo_path=Path("~/SAM repo"),
        model_checkpoint=Path("~/model checkpoint.pt"),
        model_config="~/SAM repo/sam2/configs/model.yaml",
    ))

    assert result.sam_repo_path == repo.resolve()
    assert result.model_checkpoint == checkpoint.resolve()
    assert result.model_config == str(config.resolve())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sam_repo_path": "missing"}, "repository"),
        ({"model_checkpoint": "missing.pt"}, "checkpoint"),
        ({"model_config": "missing.yaml"}, "config"),
        ({"device": "auto"}, "CPU or CUDA"),
        ({"port": 0}, "between 1 and 65535"),
    ],
)
def test_local_configuration_rejects_invalid_input(
    tmp_path: Path, changes, message
) -> None:
    repo = tmp_path / "repo"
    config = repo / "sam2" / "model.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("model: test")
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    values = {
        "sam_repo_path": repo,
        "model_checkpoint": checkpoint,
        "model_config": "model.yaml",
        **changes,
    }

    with pytest.raises(InvalidLocalSamConfigurationError, match=message):
        resolve_local_sam_configuration(LocalSamServerConfiguration(**values))


