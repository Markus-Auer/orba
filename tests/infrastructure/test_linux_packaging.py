"""Small real Debian fixtures; these are not application/inference acceptance."""
from __future__ import annotations

import importlib.util
import json
import os
import runpy
import shutil
import subprocess
import sys
import tarfile
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def linux_tools(monkeypatch):
    directory = ROOT / "packaging/linux"
    monkeypatch.syspath_prepend(str(directory))
    modules = []
    for name in ("build_tools", "deb_build"):
        spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        modules.append(module)
    return tuple(modules)


@pytest.fixture
def bundles(tmp_path, linux_tools):
    tools, deb = linux_tools
    result = {}
    for component, executable in (("desktop", "DNAO-Analysis"), ("sam", "dnao-sam-server")):
        bundle = tmp_path / f"{component} bundle"
        bundle.mkdir()
        # A real harmless ELF is sufficient to exercise inventory and dpkg.
        shutil.copy2(shutil.which("true") or "/bin/true", bundle / executable)
        (bundle / "_internal").mkdir()
        (bundle / "_internal/fixture.txt").write_text("runtime fixture")
        (bundle / "licenses/ORBA").mkdir(parents=True)
        shutil.copy2(ROOT / "LICENSE", bundle / "licenses/ORBA/LICENSE")
        shutil.copy2(ROOT / "THIRD_PARTY_NOTICES.md", bundle / "licenses/ORBA/THIRD_PARTY_NOTICES.md")
        if component == "sam":
            (bundle / "licenses/SAM-2").mkdir()
            (bundle / "licenses/SAM-2/LICENSE").write_text("SAM2 license fixture")
            models = bundle / "models"
            models.mkdir()
            (models / "checkpoint.pt").write_bytes(b"synthetic model; not scientific acceptance")
            tools.write_json(models / "defaults.json", {
                "checkpoint_path": "checkpoint.pt", "model_config": tools.DEFAULT_CONFIG,
            })
        record = {
            "component": component, "platform": "linux", "architecture": "x86_64",
            "build_environment": "wsl2",
            "os_release": {"ID": "ubuntu", "VERSION_ID": "22.04"},
            "project_version": deb.toml_project_version(), "source_revision": "fixture", "source_dirty": True,
            "source_fingerprint": tools.source_fingerprint(),
            "model": {"sha256": tools.sha256(bundle / "models/checkpoint.pt")} if component == "sam" else None,
        }
        info = tmp_path / component / "build-info.json"
        info.parent.mkdir()
        tools.write_json(info.parent / "elf-audit.json", {
            "elf_count": 1, "system_packages": {"libc6": "2.35", "libglib2.0-0": "2.72.4"},
        })
        record["elf_audit_sha256"] = tools.sha256(info.parent / "elf-audit.json")
        result[component] = bundle
        result[component + "_info"] = info
        result[component + "_record"] = record
    result["output"] = tmp_path / "packages with spaces"

    def refresh():
        for component in ("desktop", "sam"):
            record = result[component + "_record"]
            record["inventory"] = tools.inventory(result[component])
            record["bundle_bytes"] = sum(item.get("bytes", 0) for item in record["inventory"])
            tools.write_json(result[component + "_info"], record)

    result["refresh"] = refresh
    refresh()
    return result


def assemble(deb, bundles):
    if not shutil.which("dpkg-deb"):
        pytest.skip("dpkg-deb is needed for synthetic Debian package checks")
    return deb.assemble(
        bundles["desktop"], bundles["sam"], bundles["desktop_info"], bundles["sam_info"],
        bundles["output"], "Packaging Test <test@example.invalid>", "1~linux1",
        assembly_host={"build_environment": "wsl2"},
    )


def test_complete_package_dependencies_layout_modes_and_input_preservation(linux_tools, bundles, tmp_path):
    tools, deb = linux_tools
    before = {name: tools.inventory(bundles[name]) for name in ("desktop", "sam")}
    link = bundles["sam"] / "_internal/fixture-link"
    link.symlink_to("fixture.txt")
    # A packaging-only SAM rebuild must not force an unchanged desktop rebuild.
    bundles["sam_record"]["source_revision"] = "packaging-only-fix"
    bundles["refresh"]()
    before["sam"] = tools.inventory(bundles["sam"])
    manifest = assemble(deb, bundles)
    assert manifest["application_version"] == deb.toml_project_version()
    assert manifest["debian_version"] == f"{deb.toml_project_version()}-1~linux1"
    assert manifest["build_environments"] == {"desktop": "wsl2", "sam": "wsl2"}
    assert manifest["assembly_host"]["build_environment"] == "wsl2"
    assert manifest["native_acceptance"].startswith("pending")
    assert manifest["source_revision"] is None
    assert manifest["source_revisions"] == {"desktop": "fixture", "sam": "packaging-only-fix"}
    assert json.loads((bundles["output"] / "linux-build-manifest.json").read_text()) == manifest
    assert len(manifest["packages"]) == 4
    assert manifest["compressed_package_bytes"] == sum(p["bytes"] for p in manifest["packages"])
    payload_files = set()
    extracted = tmp_path / "installed payload"
    for item in manifest["packages"]:
        package = bundles["output"] / item["file"]
        assert item["sha256"] == tools.sha256(package)
        control = tools.run(["dpkg-deb", "--field", str(package)])
        assert "Architecture: amd64" in control
        assert f"Version: {deb.toml_project_version()}-1~linux1" in control
        if item["file"].startswith("dnao-analysis_"):
            for name in ("dnao-desktop", "dnao-sam-server", "dnao-sam-model"):
                assert f"{name} (= {deb.toml_project_version()}-1~linux1)" in control
        if item["file"].startswith("dnao-desktop_"):
            assert "libglib2.0-0t64" in control
        archive = subprocess.run(["dpkg-deb", "--fsys-tarfile", str(package)], check=True, capture_output=True).stdout
        with tarfile.open(fileobj=BytesIO(archive)) as stream:
            for entry in stream:
                assert entry.uid == entry.gid == 0
                if not entry.issym():
                    assert not entry.mode & 0o022
                if entry.isfile() or entry.issym():
                    assert entry.name not in payload_files
                    payload_files.add(entry.name)
        # No lifecycle hook can run as root or touch per-user data during removal.
        control_archive = subprocess.run(["dpkg-deb", "--ctrl-tarfile", str(package)], check=True, capture_output=True).stdout
        with tarfile.open(fileobj=BytesIO(control_archive)) as stream:
            assert {entry.name for entry in stream if entry.isfile()} == {"./control"}
        subprocess.run(["dpkg-deb", "--extract", str(package), str(extracted)], check=True)
    installed = extracted / "opt/dnao-analysis"
    assert (installed / "DNAO-Analysis").is_file()
    assert (installed / "server/dnao-sam-server").is_file()
    assert json.loads((installed / "server/models/defaults.json").read_text())["model_config"] == tools.DEFAULT_CONFIG
    assert (installed / "server/_internal/fixture-link").is_symlink()
    license_bytes = (ROOT / "LICENSE").read_bytes()
    notice_bytes = (ROOT / "THIRD_PARTY_NOTICES.md").read_bytes()
    for component in ("dnao-desktop", "dnao-sam-server", "dnao-sam-model", "dnao-analysis"):
        assert (extracted / "usr/share/doc" / component / "LICENSE").read_bytes() == license_bytes
        assert (extracted / "usr/share/doc" / component / "THIRD_PARTY_NOTICES.md").read_bytes() == notice_bytes
        assert "CC-BY-NC-4.0" in (extracted / "usr/share/doc" / component / "copyright").read_text()
    for bundle in (installed, installed / "server"):
        assert (bundle / "licenses/ORBA/LICENSE").read_bytes() == license_bytes
        assert (bundle / "licenses/ORBA/THIRD_PARTY_NOTICES.md").read_bytes() == notice_bytes
    assert (extracted / "usr/share/doc/dnao-sam-model/licenses/SAM-2/LICENSE").read_text() == "SAM2 license fixture"
    assert os.access(extracted / "usr/bin/dnao-analysis", os.X_OK)
    assert (extracted / "usr/share/applications/dnao-analysis.desktop").is_file()
    assert (extracted / "usr/share/icons/hicolor/scalable/apps/dnao-analysis.svg").is_file()
    assert not any("/home/" in name or "/var/" in name for name in payload_files)
    for name in ("desktop", "sam"):
        assert tools.inventory(bundles[name]) == before[name]


def test_oversized_runtime_becomes_dependent_cuda_package(linux_tools, bundles, monkeypatch, tmp_path):
    tools, deb = linux_tools
    internal = bundles["sam"] / "_internal"
    cuda = internal / "nvidia/cublas/lib/libcublas.so.12"
    cuda.parent.mkdir(parents=True)
    cuda.write_bytes(os.urandom(100_000))
    (internal / "runtime.bin").write_bytes(os.urandom(100_000))
    (internal / "libcublas.so.12").symlink_to("nvidia/cublas/lib/libcublas.so.12")
    bundles["refresh"]()
    monkeypatch.setattr(deb, "ASSET_LIMIT", 160_000)
    manifest = assemble(deb, bundles)
    assert len(manifest["packages"]) == 5
    destination = tmp_path / "combined"
    for item in manifest["packages"]:
        path = bundles["output"] / item["file"]
        assert item["bytes"] < 160_000
        if item["file"].startswith("dnao-sam-server_"):
            control = tools.run(["dpkg-deb", "--field", str(path)])
            assert f"dnao-sam-cuda (= {deb.toml_project_version()}-1~linux1)" in control
            assert f"Replaces: dnao-sam-cuda (<< {deb.toml_project_version()}-1~linux1)" in control
        subprocess.run(["dpkg-deb", "--extract", str(path), str(destination)], check=True)
    link = destination / "opt/dnao-analysis/server/_internal/libcublas.so.12"
    assert link.is_symlink() and link.read_bytes() == cuda.read_bytes()
    assert (destination / "usr/share/doc/dnao-sam-cuda/LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()
    assert "CC-BY-NC-4.0" in (destination / "usr/share/doc/dnao-sam-cuda/copyright").read_text()
    assert (destination / "usr/share/doc/dnao-sam-cuda/licenses/SAM-2/LICENSE").read_text() == "SAM2 license fixture"


@pytest.mark.parametrize("filename,match", [
    ("LICENSE", "incorrect ORBA license"),
    ("THIRD_PARTY_NOTICES.md", "incorrect ORBA third-party notice"),
])
def test_stale_notices_rejected_even_with_matching_inventory(linux_tools, bundles, filename, match):
    _, deb = linux_tools
    (bundles["sam"] / "licenses/ORBA" / filename).write_text("outdated licensing text")
    bundles["refresh"]()
    with pytest.raises(ValueError, match=match):
        assemble(deb, bundles)
    assert not bundles["output"].exists()


@pytest.mark.parametrize("defect", ["tampered", "version", "model", "symlink", "audit", "source"])
def test_invalid_inputs_never_publish_packages(linux_tools, bundles, defect):
    tools, deb = linux_tools
    if defect == "tampered":
        (bundles["desktop"] / "DNAO-Analysis").write_bytes(b"changed")
    elif defect == "version":
        bundles["sam_record"]["project_version"] = "9.0.0"
        bundles["refresh"]()
    elif defect == "model":
        tools.write_json(bundles["sam"] / "models/defaults.json", {"checkpoint_path": "checkpoint.pt"})
        bundles["refresh"]()
    elif defect == "audit":
        tools.write_json(bundles["sam_info"].parent / "elf-audit.json", {"system_packages": {}})
    elif defect == "source":
        bundles["sam_record"]["source_fingerprint"] = "old source"
        bundles["refresh"]()
    else:
        (bundles["sam"] / "_internal/escape").symlink_to("/etc/passwd")
    with pytest.raises(ValueError):
        assemble(deb, bundles)
    assert not bundles["output"].exists()


def test_unshippable_individual_package_does_not_publish_partial_set(linux_tools, bundles, monkeypatch):
    _, deb = linux_tools
    monkeypatch.setattr(deb, "ASSET_LIMIT", 1)
    with pytest.raises(ValueError, match="Oversized SAM"):
        assemble(deb, bundles)
    assert not bundles["output"].exists()


def test_elf_audit_uses_real_binary_and_rejects_missing_or_new_glibc(linux_tools, bundles, monkeypatch):
    tools, _ = linux_tools
    if not all(shutil.which(name) for name in ("readelf", "ldd", "dpkg-query")):
        pytest.skip("ELF audit tools unavailable")
    result = tools.elf_dependencies(bundles["desktop"])
    assert result["elf_count"] == 1
    assert "libc6" in result["system_packages"]
    original = tools.run

    def missing(argv, **kwargs):
        return "libmissing.so => not found" if argv[0] == "ldd" else original(argv, **kwargs)

    monkeypatch.setattr(tools, "run", missing)
    with pytest.raises(ValueError, match="Unresolved ELF dependency"):
        tools.elf_dependencies(bundles["desktop"])

    def newer(argv, **kwargs):
        return "Name: GLIBC_2.36" if argv[:2] == ["readelf", "--version-info"] else original(argv, **kwargs)

    monkeypatch.setattr(tools, "run", newer)
    with pytest.raises(ValueError, match="newer than 2.35"):
        tools.elf_dependencies(bundles["desktop"])


@pytest.mark.parametrize("kernel,expected", [
    ("5.15.0-generic", "native-linux"),
    ("6.6.87.2-microsoft-standard-WSL2", "wsl2"),
    ("4.19.128-microsoft-standard", "wsl2"),
])
def test_supported_build_hosts_record_environment(linux_tools, monkeypatch, kernel, expected):
    tools, _ = linux_tools
    monkeypatch.delenv("WSL_INTEROP", raising=False)
    monkeypatch.setattr(tools.platform, "release", lambda: kernel)
    monkeypatch.setattr(tools.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(tools.platform, "freedesktop_os_release", lambda: {"ID": "ubuntu", "VERSION_ID": "22.04"})
    monkeypatch.setattr(tools.sys, "version_info", (3, 11, 17))
    result = tools.check_host(require_python=True)
    assert result["kernel"] == kernel
    assert result["build_environment"] == expected


@pytest.mark.parametrize("kernel,ubuntu,architecture,python_version,error", [
    ("4.4.0-Microsoft", "22.04", "x86_64", (3, 11), "WSL2"),
    ("6.6-microsoft-standard-WSL2", "24.04", "x86_64", (3, 11), "Ubuntu 22.04"),
    ("6.6-microsoft-standard-WSL2", "22.04", "aarch64", (3, 11), "x86_64"),
    ("6.6-microsoft-standard-WSL2", "22.04", "x86_64", (3, 12), "CPython 3.11"),
])
def test_wsl_does_not_bypass_host_validation(linux_tools, monkeypatch, kernel, ubuntu, architecture, python_version, error):
    tools, _ = linux_tools
    monkeypatch.setattr(tools.platform, "release", lambda: kernel)
    monkeypatch.setattr(tools.platform, "machine", lambda: architecture)
    monkeypatch.setattr(tools.platform, "freedesktop_os_release", lambda: {"ID": "ubuntu", "VERSION_ID": ubuntu})
    monkeypatch.setattr(tools.sys, "version_info", python_version)
    with pytest.raises(ValueError, match=error):
        tools.check_host(require_python=True)


def test_build_tools_filter_windows_paths_and_reject_pe_binaries(linux_tools, tmp_path):
    tools, _ = linux_tools
    environment = {"PATH": "/usr/bin:/mnt/c/Windows/System32:/bin",
                   "LD_LIBRARY_PATH": "/usr/lib/wsl/lib:/usr/lib:/mnt/c/vendor/lib"}
    clean = tools.linux_environment(environment)
    assert clean["PATH"] == "/usr/bin:/bin"
    assert clean["LD_LIBRARY_PATH"] == "/usr/lib"
    assert "/mnt/c" in environment["PATH"]
    binary = tmp_path / "windows-tool"
    binary.write_bytes(b"MZfixture")
    binary.chmod(0o755)
    with pytest.raises(ValueError, match="Windows binary"):
        tools.run([str(binary)])


def test_linux_tool_validation_preserves_virtual_environment_interpreter(linux_tools, tmp_path, monkeypatch):
    tools, _ = linux_tools
    interpreter = tmp_path / "venv with spaces/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    calls = []
    monkeypatch.setattr(tools.subprocess, "run", lambda argv, **kwargs:
                        calls.append((argv, kwargs)) or SimpleNamespace(stdout="ok"))
    assert tools.run([str(interpreter), "-m", "pip", "check"]) == "ok"
    assert calls[0][0][0] == str(interpreter)


@pytest.mark.parametrize("contamination,value", [
    ("file", "libcuda.so.1"), ("file", "libdxcore.so"), ("file", "windows-helper.exe"),
    ("dependency", "/usr/lib/wsl/lib/libdxcore.so"),
    ("dependency", "/mnt/c/vendor with spaces/helper.so"),
    ("rpath", "/usr/lib/wsl/lib"), ("rpath", r"C:\Windows\System32"),
])
def test_elf_audit_rejects_windows_and_wsl_dependencies(linux_tools, bundles, monkeypatch, contamination, value):
    tools, _ = linux_tools
    original = tools.run
    if contamination == "file":
        (bundles["desktop"] / "_internal" / value).write_bytes(b"MZfixture")
    else:
        def contaminated(argv, **kwargs):
            if contamination == "dependency" and argv[0] == "ldd":
                return f"libhost.so => {value} (0x1234)"
            if contamination == "rpath" and argv[:2] == ["readelf", "-d"]:
                return f"(RUNPATH) Library runpath: [{value}]"
            return original(argv, **kwargs)
        monkeypatch.setattr(tools, "run", contaminated)
    with pytest.raises(ValueError, match="Windows|WSL|NVIDIA"):
        tools.elf_dependencies(bundles["desktop"])


@pytest.mark.parametrize("driver", [
    "/usr/lib/wsl/lib/libcuda.so.1",
    "/usr/lib/x86_64-linux-gnu/libcuda.so.999.0",
    None,
])
def test_elf_audit_records_only_external_cuda_driver_as_host_requirement(linux_tools, bundles, monkeypatch, driver):
    tools, _ = linux_tools
    original = tools.run

    def with_driver(argv, **kwargs):
        result = original(argv, **kwargs)
        if argv[0] == "ldd":
            result += f"\n\tlibcuda.so.1 => {driver + ' (0x1234)' if driver else 'not found'}"
        return result

    monkeypatch.setattr(tools, "run", with_driver)
    result = tools.elf_dependencies(bundles["sam"])
    expected = str(Path(driver).resolve()) if driver else None
    assert result["host_driver_dependencies"] == {"dnao-sam-server": {"libcuda.so.1": expected}}
    assert expected not in result["external_libraries"]
    assert "libc6" in result["system_packages"]
    assert not any("nvidia" in name or "cuda" in name for name in result["system_packages"])


@pytest.mark.parametrize("component", ["desktop", "sam-server"])
def test_linux_specs_preserve_runtime_boundaries(linux_tools, tmp_path, monkeypatch, component):
    tools, _ = linux_tools
    spec_path = ROOT / "packaging/linux" / f"dnao-{component}.spec"
    hooks = ModuleType("PyInstaller.utils.hooks")
    hooks.collect_data_files = lambda *args, **kwargs: []
    hooks.get_package_paths = lambda name: (str(tmp_path), str(tmp_path / "torch"))
    harness = tmp_path / "torch/testing/_internal/common_utils.py"
    harness.parent.mkdir(parents=True)
    harness.touch()
    collected_sources = [*tools.TORCH_TESTING_RUNTIME_SOURCES, "torch/testing/_internal/common_utils.py"]
    calls = []

    def analysis(scripts, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(pure=[], scripts=scripts, binaries=[],
                               datas=[(name, "unused", "DATA") for name in collected_sources])

    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", hooks)
    result = runpy.run_path(str(spec_path), init_globals={
        "SPECPATH": str(spec_path.parent), "Analysis": analysis,
        "PYZ": lambda *args, **kwargs: None, "EXE": lambda *args, **kwargs: None,
        "COLLECT": lambda *args, **kwargs: None,
    })
    exclusions = calls[0]["excludes"]
    if component == "desktop":
        assert {"torch", "sam2", "fastapi", "uvicorn"} <= set(exclusions)
        assert "logging.config" in calls[0]["hiddenimports"]
    else:
        assert {"PySide6", "sam2._C", "torch.testing._internal.common_utils"} <= set(exclusions)
        assert "torch" not in exclusions
        assert {item[0] for item in result["analysis"].datas} == set(tools.TORCH_TESTING_RUNTIME_SOURCES)
