"""Portable checks of artifact rejection; these do not verify a frozen runtime."""
from __future__ import annotations

import importlib.util
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def build_tools():
    path = Path(__file__).resolve().parents[2] / "packaging/windows/sam_server_build.py"
    spec = importlib.util.spec_from_file_location("sam_server_build_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def artifact(tmp_path, monkeypatch, build_tools):
    # Substitute the archive reader at its I/O boundary; use its documented TOC
    # shape to verify that the audit rejects bad archive and disk inventories.
    modules = {name: None for name in build_tools.REQUIRED_MODULES}
    class Reader:
        def __init__(self, filename):
            assert Path(filename).name == "dnao-sam-server.exe"
            self.toc = {"PYZ.pyz": (0, 0, 0, 0, "z")}
        def open_embedded_archive(self, name):
            return SimpleNamespace(toc=modules)
    readers = ModuleType("PyInstaller.archive.readers")
    readers.CArchiveReader = Reader
    monkeypatch.setitem(sys.modules, "PyInstaller.archive.readers", readers)
    files = [
        "dnao-sam-server.exe", "_internal/sam2/__init__.py",
        "_internal/sam2/utils/transforms.py", "_internal/sam2/" + build_tools.DEFAULT_CONFIG,
        "_internal/hydra/conf/__init__.py", "_internal/hydra/conf/hydra/job_logging/default.yaml",
        "_internal/torch/__init__.py", "_internal/torchvision/transforms/transforms.py",
        "_internal/enum.py", "_internal/torch/lib/torch_cpu.dll", "_internal/torch/lib/torch_cuda.dll",
        "_internal/torch/lib/cudart64_12.dll", "_internal/torchvision/_C.pyd",
        *("_internal/" + name for name in build_tools.TORCH_TESTING_RUNTIME_SOURCES),
    ]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    return tmp_path, modules


def test_bundle_audit_requires_disk_resources_and_archive_modules(build_tools, artifact):
    bundle, modules = artifact
    assert build_tools.audit_bundle(bundle)["file_count"] > 0
    del modules["sam2.modeling.backbones.hieradet"]
    with pytest.raises(ValueError, match="Missing bundled modules"):
        build_tools.audit_bundle(bundle)


@pytest.mark.parametrize("name", [
    "_internal/hydra/conf/__init__.py", "_internal/sam2/utils/transforms.py",
    "_internal/enum.py", "_internal/torch/lib/torch_cuda.dll", "_internal/torchvision/_C.pyd",
])
def test_bundle_audit_rejects_missing_resources_and_native_libraries(build_tools, artifact, name):
    bundle, _ = artifact
    (bundle / name).unlink()
    with pytest.raises(ValueError, match="Missing"):
        build_tools.audit_bundle(bundle)


@pytest.mark.parametrize("name", [
    "PySide6.QtCore", "pytest", "sam3.model_builder", "orba.infrastructure.sam_server.sam3_backend",
    "torch.testing._internal.common_utils", "foreign.tests",
    "torch.testing._internal.test_module", "torch.testing._internal.distributed.common_distributed",
    "mpmath.tests", "mpmath.tests.runtests", "mpmath.tests.nested.module",
    "jinja2.tests.runtests", "jinja2.tests.nested.module",
])
def test_bundle_audit_rejects_dependency_pollution(build_tools, artifact, name):
    bundle, modules = artifact
    modules[name] = None
    with pytest.raises(ValueError, match="Forbidden bundle contents"):
        build_tools.audit_bundle(bundle)


@pytest.fixture
def spec_analysis(tmp_path, monkeypatch, build_tools):
    # Evaluate the actual spec with only the PyInstaller build boundary stubbed.
    # No native executable is built, and no ML modules need to be installed.
    path = Path(__file__).resolve().parents[2] / "packaging/pyinstaller/dnao-sam-server.spec"
    sources = [
        *build_tools.TORCH_TESTING_RUNTIME_SOURCES,
        "torch/testing/_internal/common_utils.py",
        "torch/testing/_internal/test_module/__init__.py",
        "torch/testing/_internal/distributed/common_distributed.py",
        "torch/testing/_internal/distributed/test_suite/__init__.py",
        "mpmath/tests/runtests.py",
    ]
    for name in sources:
        source = tmp_path / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("# Import inventory fixture")
    hooks = ModuleType("PyInstaller.utils.hooks")
    hooks.collect_data_files = lambda *a, **k: []
    hooks.get_package_paths = lambda name: (str(tmp_path), str(tmp_path / "torch"))
    def analysis(*args, **kwargs):
        return SimpleNamespace(
            exclusions=kwargs["excludes"], datas=[(name, str(tmp_path / name), "DATA") for name in sources],
            pure=[], scripts=[], binaries=[],
        )
    with monkeypatch.context() as native:
        native.setattr(sys, "platform", "win32")
        native.setitem(sys.modules, "PyInstaller.utils.hooks", hooks)
        result = runpy.run_path(str(path), init_globals={
            "SPECPATH": str(path.parent), "Analysis": analysis,
            "PYZ": lambda *a, **k: None, "EXE": lambda *a, **k: None,
            "COLLECT": lambda *a, **k: None,
        })
    return result["analysis"]


def test_server_spec_excludes_mpmath_tests_without_excluding_runtime_package(spec_analysis):
    exclusions = spec_analysis.exclusions
    assert "sam3" in exclusions
    assert "orba.infrastructure.sam_server.sam3_backend" in exclusions
    assert "mpmath.tests" in exclusions
    assert "mpmath" not in exclusions
    assert "jinja2" not in exclusions
    assert "jinja2.tests" not in exclusions


def test_server_spec_preserves_torch_runtime_modules_and_sources(spec_analysis, build_tools):
    for name in build_tools.TORCH_TESTING_RUNTIME_MODULES:
        assert not any(name == prefix or name.startswith(prefix + ".") for prefix in spec_analysis.exclusions)
    collected = {item[0] for item in spec_analysis.datas}
    assert set(build_tools.TORCH_TESTING_RUNTIME_SOURCES) <= collected
    assert "torch.testing._internal.common_utils" in spec_analysis.exclusions
    assert "torch.testing._internal.test_module" in spec_analysis.exclusions
    assert "torch.testing._internal.distributed.common_distributed" in spec_analysis.exclusions
    assert "torch.testing._internal.distributed.test_suite" in spec_analysis.exclusions
    assert not any("common_utils" in name or "test_suite" in name or "tests" in Path(name).parts
                   for name in collected)


@pytest.mark.parametrize("module", [
    "torch.testing", "torch.testing._comparison", "torch.testing._creation", "torch.testing._utils",
    "torch.testing._internal", "torch.testing._internal.logging_tensor",
    "torch.testing._internal.distributed", "torch.testing._internal.distributed.fake_pg",
])
def test_bundle_audit_requires_torch_testing_runtime_inventory(build_tools, artifact, module):
    bundle, modules = artifact
    del modules[module]
    with pytest.raises(ValueError, match="Missing bundled modules"):
        build_tools.audit_bundle(bundle)


def test_bundle_audit_retains_torch_runtime_namespace_and_sources(build_tools, artifact):
    bundle, _ = artifact
    inventory = build_tools.audit_bundle(bundle)["modules"]
    assert set(build_tools.TORCH_TESTING_RUNTIME_MODULES) <= set(inventory)


@pytest.mark.parametrize("source", [
    "torch/testing/_internal/common_utils.py", "torch/testing/_internal/test_module/__init__.py",
    "torch/testing/_internal/distributed/common_distributed.py",
])
def test_bundle_audit_rejects_internal_test_harness_sources(build_tools, artifact, source):
    bundle, _ = artifact
    path = bundle / "_internal" / source
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Test harness fixture")
    with pytest.raises(ValueError, match="Forbidden bundle contents"):
        build_tools.audit_bundle(bundle)


def test_bundle_audit_retains_jinja_template_runtime_tests_module(build_tools, artifact):
    bundle, modules = artifact
    modules.update({"jinja2": None, "jinja2.tests": None})
    source = bundle / "_internal/jinja2/tests.py"
    source.parent.mkdir()
    source.write_text('"""Built-in template predicates, not a test suite."""')
    assert "jinja2.tests" in build_tools.audit_bundle(bundle)["modules"]


@pytest.mark.parametrize("package", ["mpmath", "jinja2"])
def test_bundle_audit_still_rejects_test_suite_directories(build_tools, artifact, package):
    bundle, _ = artifact
    source = bundle / "_internal" / package / "tests/runtests.py"
    source.parent.mkdir(parents=True)
    source.write_text("# Test-suite fixture")
    with pytest.raises(ValueError, match="Forbidden bundle contents"):
        build_tools.audit_bundle(bundle)


def test_bundle_audit_checks_recorded_dll_and_config_target_inventory(build_tools, artifact):
    bundle, _ = artifact
    info = {"config_target_modules": [], "sam2_configs": [build_tools.DEFAULT_CONFIG], "torch_dlls": ["extra.dll"]}
    with pytest.raises(ValueError, match="extra.dll"):
        build_tools.audit_bundle(bundle, build_info=info)
    info["config_target_modules"] = ["sam2.modeling.missing"]
    with pytest.raises(ValueError, match="sam2.modeling.missing"):
        build_tools.audit_bundle(bundle, build_info=info)


def test_bundle_audit_allows_optional_model_but_rejects_weights_inside_internal(build_tools, artifact):
    bundle, _ = artifact
    (bundle / "models").mkdir()
    (bundle / "models/checkpoint.pt").write_bytes(b"weights")
    assert build_tools.audit_bundle(bundle)["bundle_bytes"] > 0
    (bundle / "_internal/checkpoint.pt").write_bytes(b"weights")
    with pytest.raises(ValueError, match="Forbidden"):
        build_tools.audit_bundle(bundle)


def test_build_preflight_rejects_non_native_windows_before_importing_ml(build_tools, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(ValueError, match="native Windows x64 CPython 3.11"):
        build_tools.preflight(Path("missing checkout"), None, None)


@pytest.mark.parametrize("directory", ["dist/DNAO-SAM-Server", "build/pyinstaller/windows/sam-server"])
def test_checkpoint_input_cannot_be_deleted_by_selective_cleanup(build_tools, tmp_path, directory):
    checkpoint = tmp_path / directory / "checkpoint.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"original weights")
    with pytest.raises(ValueError, match="outside the SAM output directories"):
        build_tools.checkpoint_input(str(checkpoint), tmp_path)
    assert checkpoint.read_bytes() == b"original weights"


def test_external_checkpoint_input_is_preserved(build_tools, tmp_path):
    checkpoint = tmp_path / "models with spaces/model.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"weights")
    assert build_tools.checkpoint_input(str(checkpoint), tmp_path) == checkpoint
