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


@pytest.mark.parametrize("changes", [{"port": 0}, {"port": True}, {"device": "auto"}, {"host": "0.0.0.0"}, {"backend": "mock"}])
def test_local_configuration_rejects_invalid_semantics(changes):
    with pytest.raises(InvalidLocalSamConfigurationError):
        LocalSamServerConfiguration(**changes)


def test_local_configuration_does_not_access_filesystem():
    configuration = LocalSamServerConfiguration(sam_repo_path=Path("/missing"), model_checkpoint=Path("/missing.pt"))
    assert configuration.sam_repo_path == Path("/missing")
    assert LocalSamServerConfiguration().server_url == "http://127.0.0.1:8008"


@pytest.mark.parametrize(
    "value",
    ["ftp://sam.test", "https://user:secret@sam.test", "not a url"],
)
def test_public_url_normalizer_reuses_run_validation(value: str) -> None:
    with pytest.raises(InvalidSegmentationConfigurationError):
        normalize_sam_server_url(value)


def test_public_url_normalizer_removes_trailing_slash() -> None:
    assert normalize_sam_server_url("HTTP://SAM.TEST:8008/") == (
        "http://sam.test:8008"
    )
