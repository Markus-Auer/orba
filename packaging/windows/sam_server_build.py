"""Read-only build preflight and artifact audit used by the PowerShell wrapper.

No dependencies are installed here. Keep Python checks outside PowerShell so
paths do not have to cross its -c/native quoting boundary.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import struct
import subprocess
import sys
import tomllib
from importlib import import_module, metadata
from pathlib import Path, PurePosixPath, PureWindowsPath


SAM2_REVISION = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM2_ARCHIVE = f"https://github.com/facebookresearch/sam2/archive/{SAM2_REVISION}.zip"
DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
# Torch 2.11 imports the public testing API during initialization. Checkpoint
# utilities and torchvision's FSDP import also require two internal runtime helpers.
# Keep the remaining internal test harness excluded; do not collect it wholesale.
TORCH_TESTING_RUNTIME_MODULES = (
    "torch.testing", "torch.testing._comparison", "torch.testing._creation",
    "torch.testing._utils", "torch.testing._internal",
    "torch.testing._internal.logging_tensor", "torch.testing._internal.distributed",
    "torch.testing._internal.distributed.fake_pg",
)
TORCH_TESTING_RUNTIME_SOURCES = (
    "torch/testing/__init__.py", "torch/testing/_comparison.py",
    "torch/testing/_creation.py", "torch/testing/_utils.py",
    "torch/testing/_internal/__init__.py", "torch/testing/_internal/logging_tensor.py",
    "torch/testing/_internal/distributed/__init__.py",
    "torch/testing/_internal/distributed/fake_pg.py",
)
REQUIRED_MODULES = (
    "orba.infrastructure.sam_server.backends",
    "orba.infrastructure.sam_server.configuration",
    "fastapi", "uvicorn", "numpy", "sam2.build_sam",
    "sam2.automatic_mask_generator", "sam2.sam2_image_predictor", "sam2.modeling.backbones.hieradet",
    "hydra._internal.core_plugins.importlib_resources_config_source", "omegaconf",
    "torch", "torchvision", "iopath.common.file_io",
    *TORCH_TESTING_RUNTIME_MODULES,
)
FORBIDDEN_MODULES = (
    "orba.presentation", "orba.infrastructure.migrations",
    "sam3", "orba.infrastructure.sam_server.sam3_backend",
    "PySide6", "shiboken6", "PyQt5", "PyQt6", "pytest", "_pytest", "pytestqt",
    "tests", "torch.test", "sam2._C",
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def config_identifier(value: str) -> str:
    value = value.replace("\\", "/")
    if (not value.startswith("configs/") or not value.endswith(".yaml")
            or PureWindowsPath(value).drive or ".." in PurePosixPath(value).parts):
        raise ValueError("ModelConfig must be a SAM2 package identifier such as " + DEFAULT_CONFIG)
    return value


def checkpoint_input(value: str, root: Path) -> Path:
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError("ModelCheckpoint must be an existing readable file")
    if path.name.lower().startswith("sam3"):
        raise ValueError("Select a SAM2 checkpoint for SAM2 packaging.")
    for output in (root / "dist/DNAO-SAM-Server", root / "build/pyinstaller/windows/sam-server"):
        if path.is_relative_to(output.resolve()):
            raise ValueError("ModelCheckpoint must be outside the SAM output directories that the build cleans")
    return path


def preflight(root: Path, checkpoint: str | None, config: str | None) -> dict:
    if (sys.platform != "win32" or sys.implementation.name != "cpython"
            or sys.version_info[:2] != (3, 11) or struct.calcsize("P") != 8
            or platform.machine().lower() not in ("amd64", "x86_64")):
        raise ValueError("Required: native Windows x64 CPython 3.11 in the active environment.")
    if bool(checkpoint) != bool(config):
        raise ValueError("Supply both -ModelCheckpoint and -ModelConfig, or neither.")
    model_path = checkpoint_input(checkpoint, root) if checkpoint else None
    from packaging.requirements import Requirement

    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declarations = project["dependencies"] + project["optional-dependencies"]["packaging"]
    declarations += [
        line for line in (root / "packaging/windows/sam-server-constraints.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    versions = {}
    for declaration in declarations:
        requirement = Requirement(declaration)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        version = metadata.version(requirement.name)
        if not requirement.specifier.contains(version, prereleases=True):
            raise ValueError(f"{requirement.name}=={version} does not satisfy {declaration}")
        versions[requirement.name] = version
    package = importlib.util.find_spec("orba")
    expected = root / "src/orba/__init__.py"
    if package is None or package.origin is None or Path(package.origin).resolve() != expected:
        raise ValueError('Install this checkout with python -m pip install -e ".[packaging]".')
    if metadata.version(project["name"]) != project["version"]:
        raise ValueError("Installed project metadata is stale; reinstall this checkout.")
    for name in ("fastapi", "uvicorn", "numpy", "cv2", "PIL"):
        import_module(name)

    provenance = json.loads(metadata.distribution("SAM-2").read_text("direct_url.json") or "{}")
    if (provenance.get("url") != SAM2_ARCHIVE
            or provenance.get("dir_info", {}).get("editable")
            or not provenance.get("archive_info", {}).get("hashes", {}).get("sha256")):
        raise ValueError(f"Install non-editable SAM2 from {SAM2_ARCHIVE}; source provenance is required.")

    import torch
    import torchvision
    import sam2
    from hydra import compose
    from hydra.utils import get_class
    from omegaconf import OmegaConf
    from sam2.utils.transforms import SAM2Transforms

    if torch.version.cuda != "12.8":
        raise ValueError("The first server distribution requires the pinned CUDA 12.8 PyTorch wheels.")
    if importlib.util.find_spec("sam2._C") is not None:
        raise ValueError("Install SAM2 with SAM2_BUILD_CUDA=0; this bundle omits its optional extension.")
    boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    if torchvision.ops.nms(boxes, torch.tensor([1.0]), 0.5).tolist() != [0]:
        raise ValueError("torchvision CPU NMS preflight failed")
    # Exercise the real TorchScript transform, without loading a model/checkpoint.
    SAM2Transforms(1024, 0.0)

    sam_package = Path(sam2.__file__).resolve().parent
    configs = sorted(
        path.relative_to(sam_package).as_posix()
        for group in ("sam2", "sam2.1")
        for path in (sam_package / "configs" / group).glob("*.yaml")
    )
    if DEFAULT_CONFIG not in configs:
        raise ValueError("Installed SAM2 inference configs are missing")
    if config:
        config = config_identifier(config)
        if config not in configs:
            raise ValueError("ModelConfig must select a collected SAM2 inference config")
    targets = set()

    def visit(value):
        if isinstance(value, dict):
            if "_target_" in value:
                target = value["_target_"]
                get_class(target)
                targets.add(target.rsplit(".", 1)[0])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for name in configs:
        visit(OmegaConf.to_container(compose(config_name=name), resolve=True))

    model = None
    if model_path is not None:
        model = {"source": str(model_path), "sha256": sha256(model_path), "model_config": config}

    import _pyinstaller_hooks_contrib
    hook_root = Path(_pyinstaller_hooks_contrib.__file__).parent / "stdhooks"
    hooks = {}
    for name in ("sam2", "hydra", "torch", "torchvision", "uvicorn"):
        path = hook_root / f"hook-{name}.py"
        hooks[name] = {"path": str(path), "sha256": sha256(path)}
    torch_dlls = sorted(path.name for path in (Path(torch.__file__).parent / "lib").glob("*.dll"))
    if not torch_dlls:
        raise ValueError("PyTorch Windows DLL directory is empty")
    revision = dirty = None
    if shutil.which("git"):
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
        if result.returncode == 0:
            revision = result.stdout.strip()
            status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True)
            dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    driver = None
    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15,
            )
            driver = result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            # Optional diagnostics must not require a GPU on the build machine.
            pass
    cuda_available = torch.cuda.is_available()
    gpus = [
        {"name": torch.cuda.get_device_name(index),
         "capability": torch.cuda.get_device_capability(index)}
        for index in range(torch.cuda.device_count())
    ] if cuda_available else []
    sys.path.insert(0, str(root / "packaging"))
    from orba_license_notices import collect_license_files

    license_files = collect_license_files(
        root, list(versions), python_license=Path(sys.base_prefix) / "LICENSE.txt",
    )
    return {
        "python_version": sys.version, "python_executable": sys.executable,
        "platform": sys.platform, "windows_version": platform.version(),
        "architecture": platform.machine(), "project_version": project["version"],
        "source_revision": revision, "source_dirty": dirty, "dependencies": versions,
        "sam2_revision": SAM2_REVISION, "sam2_provenance": provenance,
        "cuda_build": torch.version.cuda, "cuda_available": cuda_available, "gpus": gpus,
        "cuda_architectures": torch.cuda.get_arch_list(), "nvidia_driver": driver,
        "hooks": hooks, "torch_dlls": torch_dlls, "sam2_configs": configs,
        "config_target_modules": sorted(targets), "model": model,
        "license_files": license_files,
    }


def audit_bundle(bundle: Path, *, build_info: dict | None = None) -> dict:
    """Inspect the actual embedded archive as well as on-disk resources."""
    from PyInstaller.archive.readers import CArchiveReader

    executable = bundle / "dnao-sam-server.exe"
    archive = CArchiveReader(str(executable))
    modules = set()
    for name, entry in archive.toc.items():
        if entry[-1] == "z":
            modules.update(archive.open_embedded_archive(name).toc)
    if not modules:
        raise ValueError("Executable contains no readable PYZ module archive")
    missing = set(REQUIRED_MODULES) - modules
    if build_info:
        missing.update(set(build_info["config_target_modules"]) - modules)
    if missing:
        raise ValueError(f"Missing bundled modules: {sorted(missing)}")
    pollution = sorted(
        name for name in modules
        if any(name == prefix or name.startswith(prefix + ".") for prefix in FORBIDDEN_MODULES)
        # jinja2.tests implements built-in template predicates and is imported
        # by jinja2.defaults at runtime; it is a module, not a test-suite package.
        or ("tests" in name.split(".") and name != "jinja2.tests")
        or (name.startswith("torch.testing._internal.") and name not in TORCH_TESTING_RUNTIME_MODULES)
    )
    files = [path for path in bundle.rglob("*") if path.is_file()]
    for path in files:
        name = path.relative_to(bundle).as_posix()
        module_name = name.removeprefix("_internal/").replace("/", ".")
        module_name = module_name.removesuffix(".py").removesuffix(".pyc").removesuffix(".__init__")
        if ("tests" in Path(name).parts
                or any(module_name == p or module_name.startswith(p + ".") for p in FORBIDDEN_MODULES)
                or (module_name.startswith("torch.testing._internal.")
                    and module_name not in TORCH_TESTING_RUNTIME_MODULES)):
            pollution.append(name)
        if any(part.lower().startswith(("sam3", "dnao-sam3", "server3")) for part in Path(name).parts):
            pollution.append(name)
        if path.suffix.lower() in (".pt", ".pth", ".ckpt", ".safetensors") and name != "models/checkpoint.pt":
            pollution.append(name)
    if pollution:
        raise ValueError(f"Forbidden bundle contents: {pollution}")
    internal = bundle / "_internal"
    required_files = [
        "sam2/__init__.py", "sam2/utils/transforms.py", "hydra/conf/__init__.py",
        "hydra/conf/hydra/job_logging/default.yaml", "torch/__init__.py",
        "torchvision/transforms/transforms.py", "enum.py",
        *TORCH_TESTING_RUNTIME_SOURCES,
    ]
    configs = build_info["sam2_configs"] if build_info else [DEFAULT_CONFIG]
    required_files += ["sam2/" + name for name in configs]
    required_files += ["torch/lib/" + name for name in (build_info or {}).get("torch_dlls", [])]
    missing_files = [name for name in required_files if not (internal / name).is_file()]
    if missing_files:
        raise ValueError(f"Missing bundled resources/DLLs: {missing_files}")
    for pattern in ("torch/lib/torch_cpu.dll", "torch/lib/torch_cuda.dll", "torch/lib/cudart64*.dll", "torchvision/_C.pyd"):
        if not list(internal.glob(pattern)):
            raise ValueError(f"Missing native library: {pattern}")
    return {"module_count": len(modules), "file_count": len(files),
            "bundle_bytes": sum(path.stat().st_size for path in files), "modules": sorted(modules)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("preflight")
    prepare.add_argument("root", type=Path)
    prepare.add_argument("--checkpoint")
    prepare.add_argument("--config")
    audit = subparsers.add_parser("audit")
    audit.add_argument("bundle", type=Path)
    audit.add_argument("--build-info", type=Path)
    args = parser.parse_args()
    if args.command == "preflight":
        result = preflight(args.root.resolve(), args.checkpoint, args.config)
    else:
        info = json.loads(args.build_info.read_text(encoding="utf-8")) if args.build_info else None
        result = audit_bundle(args.bundle.resolve(), build_info=info)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
