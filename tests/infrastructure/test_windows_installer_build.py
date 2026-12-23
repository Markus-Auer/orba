"""Portable installer preflight/publication checks; no Windows compatibility claim."""
from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def helper():
    path = Path(__file__).resolve().parents[2] / "packaging/windows/installer_build.py"
    spec = importlib.util.spec_from_file_location("installer_build_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def pe_executable(path, subsystem):
    data = bytearray(256)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 60, 128)
    data[128:132] = b"PE\0\0"
    struct.pack_into("<H", data, 132, 0x8664)
    struct.pack_into("<H", data, 152, 0x20B)
    struct.pack_into("<H", data, 220, subsystem)
    path.write_bytes(data)


@pytest.fixture
def inputs(tmp_path, helper, monkeypatch):
    root = tmp_path / "checkout with spaces"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "LICENSE").write_bytes((Path(helper.__file__).resolve().parents[2] / "LICENSE").read_bytes())
    (root / "THIRD_PARTY_NOTICES.md").write_bytes(
        (Path(helper.__file__).resolve().parents[2] / "THIRD_PARTY_NOTICES.md").read_bytes())
    desktop = root / "dist/DNAO-Analysis"
    server = root / "dist/DNAO-SAM-Server"
    for bundle in (desktop, server):
        (bundle / "_internal").mkdir(parents=True)
        (bundle / "_internal/python311.dll").write_bytes(b"runtime")
        (bundle / "licenses/ORBA").mkdir(parents=True)
        (bundle / "licenses/ORBA/LICENSE").write_bytes((root / "LICENSE").read_bytes())
        (bundle / "licenses/ORBA/THIRD_PARTY_NOTICES.md").write_bytes((root / "THIRD_PARTY_NOTICES.md").read_bytes())
    pe_executable(desktop / "DNAO-Analysis.exe", 2)
    pe_executable(server / "dnao-sam-server.exe", 3)
    migrations = desktop / "_internal/orba/infrastructure/migrations"
    (migrations / "versions").mkdir(parents=True)
    (migrations / "env.py").write_text("# migrations")
    source = Path(helper.__file__).resolve().parents[2] / "src/orba/infrastructure/migrations/versions"
    for script in source.glob("*.py"):
        (migrations / "versions" / script.name).write_bytes(script.read_bytes())
    config = server / "_internal/sam2" / helper.DEFAULT_CONFIG
    config.parent.mkdir(parents=True)
    config.write_text("# config")
    (server / "licenses/SAM-2").mkdir(parents=True)
    (server / "licenses/SAM-2/LICENSE").write_text("Apache fixture")
    write_json(server / "models/defaults.json", {
        "checkpoint_path": "checkpoint.pt", "model_config": helper.DEFAULT_CONFIG,
    })
    (server / "models/checkpoint.pt").write_bytes(b"accepted model")
    desktop_info = root / "build/pyinstaller/windows/release/build-info.json"
    server_info = root / "build/pyinstaller/windows/sam-server/build-info.json"
    server_audit = server_info.with_name("bundle-audit.json")
    write_json(desktop_info, {
        "platform": "win32", "architecture": "AMD64", "project_version": "0.1.0", "variant": "release",
    })
    write_json(server_info, {
        "platform": "win32", "project_version": "0.1.0",
        "model": {"model_config": helper.DEFAULT_CONFIG, "sha256": helper.sha256(server / "models/checkpoint.pt")},
    })
    def audit(bundle, *, build_info):
        assert bundle == server
        assert build_info["model"]["model_config"] == helper.DEFAULT_CONFIG
        files = [path for path in bundle.rglob("*") if path.is_file()]
        return {"file_count": len(files), "bundle_bytes": sum(path.stat().st_size for path in files), "modules": ["sam2"]}
    monkeypatch.setattr(helper, "sam_tools", lambda root: SimpleNamespace(audit_bundle=audit))
    write_json(server_audit, audit(server, build_info=helper.read_json(server_info)))
    return root, desktop, server, desktop_info, server_info, server_audit


def test_accepted_artifacts_and_existing_sam_record_need_no_rebuild(helper, inputs, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    before = {path: helper.sha256(path) for directory in inputs[1:3] for path in directory.rglob("*") if path.is_file()}
    record = helper.validate_inputs(*inputs)
    assert record["project_version"] == "0.1.0"
    assert record["windows_version"] == "0.1.0.0"
    assert all(helper.sha256(path) == digest for path, digest in before.items())
    payload = helper.payload_files(inputs[1], inputs[2])
    assert {item["destination"] for item in payload if item["component"] == "sam\\model"} == {
        "server/models/checkpoint.pt", "server/models/defaults.json",
    }
    assert next(item for item in payload if item["destination"] == "server/dnao-sam-server.exe")["component"] == "sam"
    assert next(item for item in payload if item["destination"] == "DNAO-Analysis.exe")["component"] == "desktop"
    assert not any("server/DNAO-SAM-Server" in item["destination"] for item in payload)
    assert {item["destination"] for item in payload if item["destination"].endswith("licenses/ORBA/LICENSE")} == {
        "licenses/ORBA/LICENSE", "server/licenses/ORBA/LICENSE",
    }
    assert {item["destination"] for item in payload if item["destination"].endswith("licenses/ORBA/THIRD_PARTY_NOTICES.md")} == {
        "licenses/ORBA/THIRD_PARTY_NOTICES.md", "server/licenses/ORBA/THIRD_PARTY_NOTICES.md",
    }
    assert (inputs[2] / "licenses/SAM-2/LICENSE").read_text() == "Apache fixture"


@pytest.mark.parametrize("index,filename,match", [
    (1, "LICENSE", "ORBA license differs"),
    (2, "LICENSE", "ORBA license differs"),
    (1, "THIRD_PARTY_NOTICES.md", "Third-party notice differs"),
    (2, "THIRD_PARTY_NOTICES.md", "Third-party notice differs"),
])
def test_rejects_stale_licensing_text(helper, inputs, index, filename, match):
    (inputs[index] / "licenses/ORBA" / filename).write_text("outdated licensing text")
    with pytest.raises(ValueError, match=match):
        helper.validate_inputs(*inputs)


@pytest.mark.parametrize("index,key,value", [
    (3, "variant", "debug"), (3, "architecture", "ARM64"),
    (4, "platform", "linux"), (4, "project_version", "9.0.0"),
])
def test_rejects_wrong_build_records(helper, inputs, index, key, value):
    record = helper.read_json(inputs[index])
    record[key] = value
    write_json(inputs[index], record)
    with pytest.raises(ValueError):
        helper.validate_inputs(*inputs)


@pytest.mark.parametrize("index,relative", [
    (1, "DNAO-Analysis.exe"), (1, "_internal/python311.dll"),
    (1, "licenses/ORBA/LICENSE"), (2, "licenses/ORBA/LICENSE"),
    (1, "_internal/orba/infrastructure/migrations/env.py"),
    (2, "models/checkpoint.pt"), (2, "models/defaults.json"),
    (2, "_internal/sam2/configs/sam2.1/sam2.1_hiera_l.yaml"),
])
def test_rejects_missing_resources(helper, inputs, index, relative):
    (inputs[index] / relative).unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        helper.validate_inputs(*inputs)


def test_rejects_checkpoint_changed_since_build(helper, inputs):
    (inputs[2] / "models/checkpoint.pt").write_bytes(b"different weights")
    with pytest.raises(ValueError, match="does not match"):
        helper.validate_inputs(*inputs)


@pytest.mark.parametrize("checkpoint,config", [
    ("../outside.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
    ("C:\\model.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
    ("checkpoint.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
])
def test_rejects_wrong_or_escaping_defaults(helper, inputs, checkpoint, config):
    write_json(inputs[2] / "models/defaults.json", {"checkpoint_path": checkpoint, "model_config": config})
    with pytest.raises(ValueError, match="matching SAM2.1 large"):
        helper.validate_inputs(*inputs)


def test_rejects_staged_desktop_and_unrecorded_server_changes(helper, inputs):
    (inputs[1] / "server").mkdir()
    with pytest.raises(ValueError, match="pristine"):
        helper.validate_inputs(*inputs)
    (inputs[1] / "server").rmdir()
    (inputs[2] / "_internal/extra.dll").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="recorded audit"):
        helper.validate_inputs(*inputs)


def test_rejects_pe_architecture_and_debug_subsystem(helper, inputs):
    executable = inputs[1] / "DNAO-Analysis.exe"
    pe_executable(executable, 3)
    with pytest.raises(ValueError, match="debug"):
        helper.validate_inputs(*inputs)
    data = bytearray(executable.read_bytes())
    struct.pack_into("<H", data, 132, 0xAA64)
    executable.write_bytes(data)
    with pytest.raises(ValueError, match="x64"):
        helper.validate_inputs(*inputs)


@pytest.mark.parametrize("version", ["1.0rc1", "1.2", "65536.0.0", "01.2.3"])
def test_rejects_versions_that_cannot_be_windows_release_versions(helper, tmp_path, version):
    (tmp_path / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')
    with pytest.raises(ValueError):
        helper.project_version(tmp_path)


def test_rejects_incomplete_compiler_output(helper, tmp_path):
    (tmp_path / "setup.exe").write_bytes(b"exe")
    with pytest.raises(ValueError, match="Incomplete"):
        helper.verify_output(tmp_path, "setup")
    (tmp_path / "setup-2.bin").write_bytes(b"payload")
    with pytest.raises(ValueError, match="Incomplete"):
        helper.verify_output(tmp_path, "setup")
    (tmp_path / "setup-1.bin").write_bytes(b"payload")
    assert len(helper.verify_output(tmp_path, "setup")) == 3


@pytest.mark.parametrize("output,file_version,expected", [
    ("7.1.0\n", "7.1.0.0", "7.1.0"),
    (" \r\n7.1.0\r\n ", "0.0.0.0", "7.1.0"),
    ("6.7.3\n", "6.7.3.0", "6.7.3"),
])
def test_records_command_version_even_with_zero_file_version(helper, tmp_path, monkeypatch,
                                                            output, file_version, expected):
    executable = tmp_path / "ISCC.exe"
    executable.write_bytes(b"compiler")
    def probe(arguments, **kwargs):
        assert arguments == [str(executable), "--version"]
        assert kwargs["timeout"] == 30
        return SimpleNamespace(returncode=0, stdout=output, stderr="")
    monkeypatch.setattr(helper.subprocess, "run", probe)
    assert helper.compiler_details(executable, file_version) == {
        "path": str(executable), "version": expected, "version_source": "ISCC --version",
        "sha256": helper.sha256(executable),
    }


@pytest.mark.parametrize("output", [
    "", "7.1", "7.1.0-beta", "Inno Setup 7.1.0", "7.1.0 extra",
    "7.1.0\n6.7.3", "0.0.0.0", "6.2.9", "5.6.1",
])
def test_rejects_invalid_or_unsupported_command_versions(helper, tmp_path, monkeypatch, output):
    executable = tmp_path / "ISCC.exe"
    executable.write_bytes(b"compiler")
    monkeypatch.setattr(helper.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=output, stderr="",
    ))
    with pytest.raises(ValueError):
        helper.compiler_details(executable, "7.1.0.0")


@pytest.mark.parametrize("exit_code", [1, 2, 3221225477])
def test_failed_probe_cannot_be_rescued_by_version_output_or_metadata(helper, tmp_path, monkeypatch, exit_code):
    executable = tmp_path / "ISCC.exe"
    executable.write_bytes(b"compiler")
    monkeypatch.setattr(helper.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=exit_code, stdout="7.1.0\n", stderr="Compiler probe failed",
    ))
    with pytest.raises(ValueError, match=f"exit {exit_code}"):
        helper.compiler_details(executable, "7.1.0.0")


@pytest.mark.parametrize("error", [OSError("Cannot execute compiler"), subprocess.TimeoutExpired("ISCC.exe", 30)])
def test_probe_execution_errors_do_not_fall_back(helper, tmp_path, monkeypatch, error):
    executable = tmp_path / "ISCC.exe"
    executable.write_bytes(b"compiler")
    def probe(*args, **kwargs):
        raise error
    monkeypatch.setattr(helper.subprocess, "run", probe)
    with pytest.raises(type(error)):
        helper.compiler_details(executable, "6.3.3.0")


def test_legacy_inno6_unsupported_option_uses_validated_file_version(helper, tmp_path, monkeypatch):
    executable = tmp_path / "ISCC.exe"
    executable.write_bytes(b"legacy compiler")
    def probe(arguments, **kwargs):
        assert arguments == [str(executable), "--version"]
        return SimpleNamespace(returncode=1, stdout="Inno Setup 6 Command-Line Compiler\r\n",
                               stderr="Unknown option: --version\r\n")
    monkeypatch.setattr(helper.subprocess, "run", probe)
    record = helper.compiler_details(executable, "6.3.3.0")
    assert record["version"] == "6.3.3.0"
    assert record["version_source"] == "Windows file-version resource (legacy Inno Setup 6)"
    assert record["sha256"] == helper.sha256(executable)


@pytest.mark.parametrize("file_version", ["0.0.0.0", "6.2.0.0", "7.1.0.0", "6.3.3", "invalid"])
def test_legacy_fallback_rejects_unknown_unsupported_or_mismatched_metadata(helper, tmp_path, monkeypatch, file_version):
    executable = tmp_path / "ISCC.exe"
    executable.write_bytes(b"legacy compiler")
    monkeypatch.setattr(helper.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stdout="Inno Setup 6 Command-Line Compiler\n", stderr="Unknown option: --version\n",
    ))
    with pytest.raises(ValueError):
        helper.compiler_details(executable, file_version)


@pytest.mark.parametrize("banner,diagnostic,exit_code", [
    ("Inno Setup 7 Command-Line Compiler", "Unknown option: --version", 1),
    ("Inno Setup 6 Command-Line Compiler", "Compiler initialization failed", 1),
    ("Inno Setup 6 Command-Line Compiler", "Unknown option: --version", 2),
])
def test_only_recognized_legacy_option_rejection_can_fall_back(helper, tmp_path, monkeypatch,
                                                            banner, diagnostic, exit_code):
    executable = tmp_path / "ISCC.exe"
    executable.write_bytes(b"compiler")
    monkeypatch.setattr(helper.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=exit_code, stdout=banner + "\n", stderr=diagnostic + "\n",
    ))
    with pytest.raises(ValueError, match="--version failed"):
        helper.compiler_details(executable, "6.3.3.0")


def prepare_compiler(helper, inputs, monkeypatch, exit_code=0, incomplete=False):
    root = inputs[0]
    packaging = root / "packaging/windows"
    packaging.mkdir(parents=True)
    for name in ("dnao-installer.iss", "installer-readme.txt", "build-installer.ps1", "sam_server_build.py"):
        (packaging / name).write_text("fixture")
    executable = root / "ISCC.exe"
    executable.write_bytes(b"compiler")
    monkeypatch.setattr(helper, "compiler_details", lambda path, version: {"path": str(path), "version": version})
    monkeypatch.setattr(helper.platform, "platform", lambda: "Windows test fixture")
    def compile(arguments, **kwargs):
        output = Path(next(arg.split("=", 1)[1] for arg in arguments if arg.startswith("/DInstallerOutput=")))
        base = next(arg.split("=", 1)[1] for arg in arguments if arg.startswith("/DInstallerBase="))
        (output / (base + ".exe")).write_bytes(b"installer")
        if not incomplete:
            (output / (base + "-1.bin")).write_bytes(b"payload")
        return SimpleNamespace(returncode=exit_code)
    monkeypatch.setattr(helper.subprocess, "run", compile)
    return executable


@pytest.mark.parametrize("exit_code,incomplete", [(1, False), (0, True)])
def test_failed_build_never_replaces_published_output(helper, inputs, monkeypatch, exit_code, incomplete):
    compiler = prepare_compiler(helper, inputs, monkeypatch, exit_code, incomplete)
    published = inputs[0] / "dist/installer/0.1.0"
    published.mkdir(parents=True)
    (published / "previous.exe").write_bytes(b"accepted previous output")
    with pytest.raises(ValueError):
        helper.build(*inputs, compiler, "6.7.3.0")
    assert (published / "previous.exe").read_bytes() == b"accepted previous output"
    assert helper.read_json(inputs[0] / "build/installer/windows/0.1.0/installer-build-info.json")["status"] == "failed"


def test_successful_build_publishes_records_hashes_and_preserves_inputs(helper, inputs, monkeypatch):
    compiler = prepare_compiler(helper, inputs, monkeypatch)
    before = helper.payload_files(inputs[1], inputs[2])
    previous = inputs[0] / "dist/installer/0.1.0"
    previous.mkdir(parents=True)
    (previous / "old-build.exe").write_bytes(b"previous")
    published = helper.build(*inputs, compiler, "6.7.3.0")
    assert published == inputs[0] / "dist/installer/0.1.0"
    record = helper.read_json(published / "installer-build-info.json")
    assert record["input_files"] == before
    assert record["compiler"]["version"] == "6.7.3.0"
    assert "acceptance pending" in record["status"]
    for line in (published / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert helper.sha256(published / name) == digest
    assert helper.payload_files(inputs[1], inputs[2]) == before
    assert not (published / "old-build.exe").exists()
    assert not published.with_name("0.1.0.previous").exists()


def test_build_records_command_version_with_zero_file_metadata(helper, inputs, monkeypatch):
    actual_compiler_details = helper.compiler_details
    compiler = prepare_compiler(helper, inputs, monkeypatch)
    compile_installer = helper.subprocess.run
    def run(arguments, **kwargs):
        if arguments == [str(compiler), "--version"]:
            return SimpleNamespace(returncode=0, stdout="7.1.0\r\n", stderr="")
        return compile_installer(arguments, **kwargs)
    monkeypatch.setattr(helper, "compiler_details", actual_compiler_details)
    monkeypatch.setattr(helper.subprocess, "run", run)
    published = helper.build(*inputs, compiler, "0.0.0.0")
    record = helper.read_json(published / "installer-build-info.json")["compiler"]
    assert record == {
        "path": str(compiler), "version": "7.1.0", "version_source": "ISCC --version",
        "sha256": helper.sha256(compiler),
    }


@pytest.mark.parametrize("missing", [3, 4, 5])
def test_missing_build_records_do_not_clean_existing_outputs(helper, inputs, monkeypatch, missing):
    compiler = prepare_compiler(helper, inputs, monkeypatch)
    sentinels = []
    for relative in ("build/installer/windows/0.1.0/compiled", "dist/installer/0.1.0"):
        directory = inputs[0] / relative
        directory.mkdir(parents=True)
        sentinel = directory / "previous-output"
        sentinel.write_bytes(b"preserve on preflight failure")
        sentinels.append(sentinel)
    inputs[missing].unlink()
    with pytest.raises(FileNotFoundError):
        helper.build(*inputs, compiler, "6.7.3.0")
    assert all(path.read_bytes() == b"preserve on preflight failure" for path in sentinels)


def test_rejects_linked_user_resources_without_changing_them(helper, inputs, tmp_path):
    external = tmp_path / "external user resources"
    external.mkdir()
    sentinel = external / "custom.pt"
    sentinel.write_bytes(b"external model")
    try:
        (inputs[2] / "_internal/user-link").symlink_to(external, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"Creating a directory symlink is unavailable: {error}")
    with pytest.raises(ValueError, match="links/junctions"):
        helper.validate_inputs(*inputs)
    assert sentinel.read_bytes() == b"external model"


def test_publication_restores_previous_output_if_final_rename_fails(helper, tmp_path, monkeypatch):
    completed = tmp_path / "completed"
    published = tmp_path / "published"
    completed.mkdir()
    published.mkdir()
    (published / "old").write_text("previous")
    original = Path.rename
    def rename(path, target):
        if path == completed:
            raise OSError("simulated publication failure")
        return original(path, target)
    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError):
        helper.publish(completed, published)
    assert (published / "old").read_text() == "previous"
