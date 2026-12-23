from __future__ import annotations

import sys
import json
import logging
import shutil
from contextlib import nullcontext
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest

from orba.infrastructure.sam_server import cli
from orba.infrastructure.sam_server.backends import (
    Sam2AutomaticMaskBackend, _sam2_config_name, build_backend,
)
from orba.infrastructure.runtime_paths import RuntimePaths
from orba.infrastructure.sam_server.configuration import (
    SamResourceDefaults, discover_packaged_server_defaults, resolve_server_resources,
)
from orba.presentation.cli import main as client_cli


def test_server_defaults_and_explicit_override_precedence(tmp_path):
    defaults = SamResourceDefaults(tmp_path / "repo", tmp_path / "default.pt", "configs/default.yaml")
    resolved = resolve_server_resources(sam_repo_path=None, checkpoint_path=None, model_config=None, defaults=defaults)
    assert resolved == defaults
    override = resolve_server_resources(sam_repo_path=None, checkpoint_path=tmp_path / "override.pt", model_config="configs\\override.yaml", defaults=defaults)
    assert override.sam_repo_path == defaults.sam_repo_path
    assert override.checkpoint_path == tmp_path / "override.pt"
    assert override.model_config == "configs/override.yaml"
    assert resolve_server_resources(sam_repo_path=None, checkpoint_path=None, model_config=None, defaults=SamResourceDefaults()) == SamResourceDefaults()


def test_absolute_config_inside_installed_package_becomes_hydra_name(tmp_path):
    package = tmp_path / "installed" / "sam2"
    assert _sam2_config_name(None, package / "configs" / "model.yaml", package_path=package) == "configs/model.yaml"
    external = tmp_path / "external.yaml"
    assert _sam2_config_name(None, external, package_path=package) == str(external)


@pytest.mark.parametrize("repository_override", [False, True])
def test_backend_uses_installed_import_or_explicit_repository_without_real_models(tmp_path, monkeypatch, repository_override):
    package_root = tmp_path / "sam2"
    package = ModuleType("sam2")
    package.__file__ = str(package_root / "__init__.py")
    generator_module = ModuleType("sam2.automatic_mask_generator")
    constructed = []
    generated = []

    class RecordingGenerator:
        def __init__(self, model, *, points_per_side):
            constructed.append((model, points_per_side))
            self.side = points_per_side
            self.predictor = SimpleNamespace(reset_predictor=lambda: None)

        def generate(self, image):
            assert backend._inference_lock.locked()
            generated.append(self.side)
            return []

    generator_module.SAM2AutomaticMaskGenerator = RecordingGenerator
    predictor_module = ModuleType("sam2.sam2_image_predictor")
    predictor_module.SAM2ImagePredictor = lambda model: ("predictor", model)
    builder_module = ModuleType("sam2.build_sam")
    calls = []
    builder_module.build_sam2 = lambda *args, **kwargs: calls.append((args, kwargs)) or "model"
    for name, module in (("sam2", package), ("sam2.automatic_mask_generator", generator_module),
                         ("sam2.build_sam", builder_module), ("sam2.sam2_image_predictor", predictor_module)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    original_path = list(sys.path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    backend = Sam2AutomaticMaskBackend(
        repo_path=tmp_path if repository_override else None,
        checkpoint_path=tmp_path / "model.pt", config_path=package_root / "configs" / "model.yaml",
        device="cpu", apply_postprocessing=False,
    )
    assert backend.model_loaded is True
    assert backend._point_predictor is None
    assert backend._point_predictor_factory(backend._model) == ("predictor", "model")
    grids = [32, 64, 64, 128, 16, 32]
    for side in grids:
        result = backend.segment(width=1, height=1, rgb_base64="AAAA", points_per_side=side)
        assert result.points_per_side == side
    assert generated == grids
    assert constructed == [("model", side) for side in (32, 64, 128, 16, 32)]
    assert calls == [(("configs/model.yaml", str(tmp_path / "model.pt")), {"device": "cpu", "apply_postprocessing": False})]
    assert sys.path == ([str(tmp_path), *original_path] if repository_override else original_path)


def test_unconfigured_backend_remains_unavailable():
    backend = build_backend(backend="sam2", checkpoint_path=None, device="cpu")
    assert backend.model_loaded is False
    assert "checkpoint" in backend.health_detail


@pytest.mark.parametrize("error_type", [FileNotFoundError, RuntimeError])
def test_model_loading_failure_keeps_backend_unavailable(tmp_path, monkeypatch, error_type):
    from orba.infrastructure.sam_server import backends

    def fail_to_load(**kwargs):
        raise error_type("configured model could not load")

    monkeypatch.setattr(backends, "Sam2AutomaticMaskBackend", fail_to_load)
    backend = build_backend(
        backend="sam2",
        checkpoint_path=tmp_path / "model.pt",
        model_config="configs/model.yaml",
        device="cpu",
    )
    assert backend.model_loaded is False
    assert backend.model_name == "unavailable"
    assert backend.health_detail == "configured model could not load"


def test_standalone_entry_point_resolves_supplied_resources(tmp_path, monkeypatch):
    backend_calls = []
    server_calls = []
    backend = object()
    app = object()
    monkeypatch.setattr(cli, "build_backend", lambda **kwargs: backend_calls.append(kwargs) or backend)
    monkeypatch.setattr(cli, "create_app", lambda value: app if value is backend else None)
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *a, **k: server_calls.append((a, k))))
    assert cli.main(["--port", "8012"], resource_defaults=SamResourceDefaults(checkpoint_path=tmp_path / "model.pt", model_config="configs/model.yaml")) == 0
    assert backend_calls[0]["sam_repo_path"] is None
    assert backend_calls[0]["checkpoint_path"] == tmp_path / "model.pt"
    assert server_calls == [((app,), {"host": "127.0.0.1", "port": 8012})]


def test_client_serve_command_forwards_advanced_arguments(tmp_path, monkeypatch):
    forwarded = []
    monkeypatch.setattr(cli, "main", lambda argv: forwarded.append(argv) or 0)
    assert client_cli(["sam", "serve", "--sam-repo-path", str(tmp_path), "--model-checkpoint", str(tmp_path / "model.pt"), "--model-config", "configs/model.yaml", "--device", "cuda", "--apply-postprocessing", "--host", "0.0.0.0", "--port", "8010"]) == 0
    args = forwarded[0]
    assert args[args.index("--sam-repo-path") + 1] == str(tmp_path)
    assert args[args.index("--model-checkpoint") + 1] == str(tmp_path / "model.pt")
    assert args[args.index("--model-config") + 1] == "configs/model.yaml"
    assert args[args.index("--device") + 1] == "cuda"
    assert args[args.index("--host") + 1] == "0.0.0.0"
    assert args[args.index("--port") + 1] == "8010"
    assert "--apply-postprocessing" in args


def test_sam3_cli_uses_only_the_explicit_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "sam3.1_multiplex.pt"
    backend_calls = []
    backend = object()
    monkeypatch.setattr(cli, "build_backend", lambda **kwargs: backend_calls.append(kwargs) or backend)
    monkeypatch.setattr(cli, "create_app", lambda loaded: loaded)
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *_args, **_kwargs: None))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert client_cli([
        "sam", "serve", "--backend", "sam3", "--model-checkpoint", str(checkpoint), "--device", "cuda",
    ]) == 0
    assert backend_calls == [{"backend": "sam3", "checkpoint_path": checkpoint, "device": "cuda"}]


def packaged_runtime(tmp_path, values=None):
    directory = tmp_path / "server with spaces"
    models = directory / "models"
    models.mkdir(parents=True)
    (models / "checkpoint.pt").write_bytes(b"test weights")
    (models / "defaults.json").write_text(json.dumps(values or {
        "checkpoint_path": "checkpoint.pt", "model_config": "configs/sam2.1/model.yaml",
    }), encoding="utf-8")
    return replace(RuntimePaths.discover(), frozen=True, executable_directory=directory)


def test_packaged_defaults_follow_server_when_relocated_from_unrelated_cwd(tmp_path, monkeypatch):
    runtime = packaged_runtime(tmp_path)
    moved = tmp_path / "relocated server"
    shutil.copytree(runtime.executable_directory, moved)
    outside = tmp_path / "other cwd"
    outside.mkdir()
    monkeypatch.chdir(outside)
    runtime = replace(runtime, executable_directory=moved)
    defaults = discover_packaged_server_defaults(runtime)
    assert defaults.checkpoint_path == moved / "models/checkpoint.pt"
    assert defaults.model_config == "configs/sam2.1/model.yaml"
    assert defaults.sam_repo_path is None
    assert not list(outside.iterdir())


def test_source_execution_ignores_adjacent_model_manifest(tmp_path):
    runtime = replace(packaged_runtime(tmp_path), frozen=False)
    assert discover_packaged_server_defaults(runtime) == SamResourceDefaults()


def test_absent_packaged_manifest_supplies_no_defaults(tmp_path):
    runtime = packaged_runtime(tmp_path)
    (runtime.executable_directory / "models/defaults.json").unlink()
    assert discover_packaged_server_defaults(runtime) == SamResourceDefaults()


@pytest.mark.parametrize("value", ["../outside.pt", "/outside.pt", "C:\\outside.pt", "C:outside.pt"])
def test_packaged_checkpoint_must_stay_inside_models(tmp_path, value):
    runtime = packaged_runtime(tmp_path, {"checkpoint_path": value, "model_config": "configs/model.yaml"})
    with pytest.raises(ValueError, match="relative|inside"):
        discover_packaged_server_defaults(runtime)


def test_missing_packaged_checkpoint_is_explicit(tmp_path):
    runtime = packaged_runtime(tmp_path)
    (runtime.executable_directory / "models/checkpoint.pt").unlink()
    with pytest.raises(ValueError, match="checkpoint is missing"):
        discover_packaged_server_defaults(runtime)


@pytest.mark.parametrize("value", ["[]", "{invalid json", '{"checkpoint_path": 12}'])
def test_invalid_needed_manifest_is_rejected(tmp_path, value):
    runtime = packaged_runtime(tmp_path)
    (runtime.executable_directory / "models/defaults.json").write_text(value)
    with pytest.raises(ValueError):
        discover_packaged_server_defaults(runtime)
    assert discover_packaged_server_defaults(
        runtime, checkpoint_overridden=True, config_overridden=True,
    ) == SamResourceDefaults()


@pytest.mark.parametrize("config", ["../model.yaml", "C:/model.yaml", "/model.yaml", 1, None])
def test_packaged_config_requires_package_yaml_identifier(tmp_path, config):
    runtime = packaged_runtime(tmp_path, {"checkpoint_path": "checkpoint.pt", "model_config": config})
    with pytest.raises(ValueError, match="model_config"):
        discover_packaged_server_defaults(runtime)


def test_overridden_packaged_field_is_not_validated(tmp_path):
    runtime = packaged_runtime(tmp_path, {"checkpoint_path": "../missing.pt", "model_config": "configs/model.yaml"})
    defaults = discover_packaged_server_defaults(runtime, checkpoint_overridden=True)
    assert defaults == SamResourceDefaults(model_config="configs/model.yaml")
    runtime = packaged_runtime(tmp_path / "second", {"checkpoint_path": "checkpoint.pt", "model_config": []})
    assert discover_packaged_server_defaults(runtime, config_overridden=True).model_config is None


def test_cli_bad_packaged_defaults_exposes_unavailable_backend_and_diagnostics(tmp_path, monkeypatch, caplog):
    runtime = packaged_runtime(tmp_path)
    (runtime.executable_directory / "models/defaults.json").write_text("invalid")
    monkeypatch.setattr(cli.RuntimePaths, "discover", lambda: runtime)
    backends = []
    monkeypatch.setattr(cli, "create_app", lambda backend: backends.append(backend) or object())
    monkeypatch.setattr(cli, "build_backend", lambda **kwargs: pytest.fail("Invalid defaults must not load a model"))
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *a, **k: None))
    with caplog.at_level(logging.ERROR):
        assert cli.main([]) == 0
    assert backends[0].model_loaded is False
    assert "resolve SAM server resources" in backends[0].health_detail
    assert caplog.records[-1].exc_info is not None


def test_cli_explicit_resources_bypass_malformed_manifest(tmp_path, monkeypatch):
    runtime = packaged_runtime(tmp_path)
    (runtime.executable_directory / "models/defaults.json").write_text("invalid")
    monkeypatch.setattr(cli.RuntimePaths, "discover", lambda: runtime)
    calls = []
    monkeypatch.setattr(cli, "build_backend", lambda **kwargs: calls.append(kwargs) or object())
    monkeypatch.setattr(cli, "create_app", lambda backend: object())
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *a, **k: None))
    checkpoint = tmp_path / "explicit.pt"
    assert cli.main(["--model-checkpoint", str(checkpoint), "--model-config", "configs/explicit.yaml"]) == 0
    assert calls[0]["checkpoint_path"] == checkpoint
    assert calls[0]["model_config"] == "configs/explicit.yaml"


def test_cli_help_does_not_discover_resources(monkeypatch):
    monkeypatch.setattr(cli.RuntimePaths, "discover", lambda: pytest.fail("Help must not discover models"))
    with pytest.raises(SystemExit) as error:
        cli.main(["--help"])
    assert error.value.code == 0
