"""Linux-only build orchestration and artifact checks. Installs nothing.

Kept separate from the accepted Windows tooling intentionally. Build records
describe actual bundles; they are not evidence of native inference acceptance.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import stat
import struct
import subprocess
import sys
import sysconfig
import tomllib
from importlib import metadata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SAM2_REVISION = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM2_ARCHIVE = f"https://github.com/facebookresearch/sam2/archive/{SAM2_REVISION}.zip"
DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
TORCH_TESTING_RUNTIME_MODULES = (
    "torch.testing", "torch.testing._comparison", "torch.testing._creation",
    "torch.testing._utils", "torch.testing._internal", "torch.testing._internal.logging_tensor",
    "torch.testing._internal.distributed", "torch.testing._internal.distributed.fake_pg",
)
TORCH_TESTING_RUNTIME_SOURCES = tuple(
    name.replace(".", "/") + ("/__init__.py" if name in {
        "torch.testing", "torch.testing._internal", "torch.testing._internal.distributed",
    } else ".py") for name in TORCH_TESTING_RUNTIME_MODULES
)
SAM_REQUIRED = (
    "orba.infrastructure.sam_server.backends",
    "orba.infrastructure.sam_server.configuration",
    "fastapi", "uvicorn", "numpy", "sam2.build_sam", "sam2.automatic_mask_generator",
    "sam2.sam2_image_predictor", "sam2.modeling.backbones.hieradet", "omegaconf",
    "hydra._internal.core_plugins.importlib_resources_config_source",
    "torch", "torchvision", "iopath.common.file_io", *TORCH_TESTING_RUNTIME_MODULES,
)
DESKTOP_REQUIRED = (
    "orba.presentation.desktop.composition", "logging.config", "alembic",
    "sqlalchemy.dialects.sqlite", "PIL.PngImagePlugin", "PIL.TiffImagePlugin", "httpx",
)
COMMON_FORBIDDEN = ("pytest", "_pytest", "pytestqt", "tests", "sam3",
                    "orba.infrastructure.sam_server.sam3_backend")
SAM_FORBIDDEN = (
    "orba.presentation", "orba.infrastructure.migrations",
    "PySide6", "shiboken6", "PyQt5", "PyQt6", "torch.test", "sam2._C",
)
DESKTOP_FORBIDDEN = (
    "orba.infrastructure.sam_server", "torch", "torchvision", "sam2",
    "fastapi", "uvicorn",
)


def windows_path(value: str) -> bool:
    return bool(re.match(r"(?:[A-Za-z]:[\\/]|/mnt/[A-Za-z](?:/|$))", value))


def host_only_library_path(value: str) -> bool:
    return windows_path(value) or any(
        value == root or value.startswith(root + "/")
        for root in ("/usr/lib/wsl", "/mnt/wsl", "/mnt/wslg")
    )


def linux_environment(environment: dict | None = None) -> dict:
    """Keep WSL interoperability out of build-tool and library discovery."""
    result = dict(os.environ if environment is None else environment)
    result["PATH"] = os.pathsep.join(
        entry for entry in result.get("PATH", os.defpath).split(os.pathsep)
        if entry and not windows_path(str(Path(entry).resolve()))
    )
    if "LD_LIBRARY_PATH" in result:
        result["LD_LIBRARY_PATH"] = os.pathsep.join(
            entry for entry in result["LD_LIBRARY_PATH"].split(os.pathsep)
            if entry and not host_only_library_path(str(Path(entry).resolve()))
        )
    if any(host_only_library_path(entry) for entry in re.split(r"[:\s]+", result.get("LD_PRELOAD", ""))):
        raise ValueError("Remove Windows/WSL libraries from LD_PRELOAD before building.")
    return result


def run(argv: list[str], **kwargs) -> str:
    environment = linux_environment(kwargs.pop("env", None))
    executable = shutil.which(argv[0], path=environment["PATH"])
    if executable is None:
        raise FileNotFoundError(f"Linux build executable unavailable: {argv[0]}")
    # Resolve for validation only: executing a venv Python's resolved symlink
    # would bypass that venv and mix the independent build environments.
    executable = Path(executable).absolute()
    resolved = executable.resolve()
    with resolved.open("rb") as stream:
        if windows_path(str(resolved)) or resolved.suffix.lower() == ".exe" or stream.read(2) == b"MZ":
            raise ValueError(f"Use a Linux build executable, not a Windows binary: {resolved}")
    return subprocess.run([str(executable), *argv[1:]], check=True, text=True,
                          capture_output=True, env=environment, **kwargs).stdout.strip()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_fingerprint() -> str:
    """Identify application source even when both builds use a dirty checkout."""
    digest = hashlib.sha256()
    for path in sorted([ROOT / "pyproject.toml", ROOT / "LICENSE", ROOT / "THIRD_PARTY_NOTICES.md",
                        *(ROOT / "packaging/licenses/Qt").glob("*.txt"),
                        *(ROOT / "src").rglob("*.py")]):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def check_host(*, require_python: bool = False) -> dict:
    if sys.platform != "linux" or platform.machine().lower() != "x86_64" or struct.calcsize("P") != 8:
        raise ValueError("Required: Ubuntu 22.04 x86_64 build host.")
    kernel = platform.release()
    wsl = "microsoft" in kernel.lower() or "wsl" in kernel.lower() or "WSL_INTEROP" in os.environ
    wsl2 = wsl and ("wsl2" in kernel.lower() or "microsoft-standard" in kernel.lower())
    if wsl and not wsl2:
        raise ValueError("WSL builds require WSL2; WSL1/unidentified WSL kernels are unsupported.")
    release = platform.freedesktop_os_release()
    if release.get("ID") != "ubuntu" or release.get("VERSION_ID") != "22.04":
        raise ValueError("Build on Ubuntu 22.04 for the Ubuntu 22.04/24.04 glibc baseline.")
    if require_python and (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 11)):
        raise ValueError("Use native CPython 3.11 in the selected build environment.")
    if windows_path(str(ROOT)) or windows_path(str(Path(sys.executable).absolute())):
        raise ValueError("Keep the checkout and Linux Python environment on the Linux filesystem, not a Windows drive.")
    return {"os_release": release, "kernel": kernel, "glibc": platform.libc_ver(),
            "build_environment": "wsl2" if wsl2 else "native-linux"}


def inventory(directory: Path) -> list[dict]:
    """Hash regular files once per inventory; retain link identity and permission bits."""
    directory = directory.resolve(strict=True)
    entries = []
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory).as_posix()
        mode = stat.S_IMODE(path.lstat().st_mode)
        if path.is_symlink():
            target = os.readlink(path)
            if Path(target).is_absolute() or not path.resolve(strict=True).is_relative_to(directory):
                raise ValueError(f"Bundle symlink escapes its runtime: {relative} -> {target}")
            entries.append({"path": relative, "link": target, "mode": mode})
        elif path.is_file():
            entries.append({"path": relative, "bytes": path.stat().st_size,
                            "sha256": sha256(path), "mode": mode})
        elif not path.is_dir():
            raise ValueError(f"Unsupported bundle entry: {relative}")
    return entries


def preflight(component: str, checkpoint: Path | None) -> dict:
    host = check_host(require_python=True)
    from packaging.requirements import Requirement

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    declarations = project["dependencies"] + project["optional-dependencies"]["packaging"]
    if component == "desktop":
        declarations += project["optional-dependencies"]["desktop"]
    constraints = "desktop-constraints.txt" if component == "desktop" else "sam-server-constraints.txt"
    declarations += [line for line in (ROOT / "packaging/linux" / constraints).read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#")]
    versions = {}
    for declaration in declarations:
        requirement = Requirement(declaration)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        version = metadata.version(requirement.name)
        if not requirement.specifier.contains(version, prereleases=True):
            raise ValueError(f"{requirement.name}=={version} does not satisfy {declaration}")
        versions[requirement.name] = version
    spec = importlib.util.find_spec("orba")
    expected = ROOT / "src/orba/__init__.py"
    if spec is None or spec.origin is None or Path(spec.origin).resolve() != expected:
        raise ValueError("Install this checkout editable in the selected build environment.")
    if metadata.version(project["name"]) != project["version"]:
        raise ValueError("Installed application metadata is stale; reinstall this checkout.")
    for tool in ("ldd", "readelf", "objdump", "dpkg-query"):
        if shutil.which(tool) is None:
            raise ValueError(f"Missing build prerequisite: {tool}")
    run([sys.executable, "-m", "pip", "check"])
    sys.path.insert(0, str(ROOT / "packaging"))
    from orba_license_notices import collect_license_files

    record = {
        **host, "component": component, "architecture": "x86_64", "platform": "linux",
        "python_version": sys.version, "python_executable": sys.executable,
        "project_version": project["version"], "dependencies": versions,
        "source_revision": run(["git", "rev-parse", "HEAD"], cwd=ROOT),
        "source_dirty": bool(run(["git", "status", "--porcelain"], cwd=ROOT)),
        "source_fingerprint": source_fingerprint(),
        "requirements": run([sys.executable, "-m", "pip", "freeze", "--all", "--exclude-editable"]),
        "license_files": collect_license_files(
            ROOT, declarations,
            python_license=Path(sysconfig.get_path("stdlib")) / "LICENSE.txt",
            desktop=component == "desktop",
        ),
        "model": None,
    }
    import PIL.features
    if not PIL.features.check("libtiff"):
        raise ValueError("Pillow must include libtiff support.")
    if component == "desktop":
        from PySide6.QtCore import qVersion
        record["qt_version"] = qVersion()
        return record

    if checkpoint is None:
        raise ValueError("The complete Linux build requires --model-checkpoint (SAM2.1 large).")
    checkpoint = checkpoint.expanduser().resolve(strict=True)
    if checkpoint.name.lower().startswith("sam3"):
        raise ValueError("Select the SAM2.1 large checkpoint for SAM2 packaging.")
    if not checkpoint.is_file():
        raise ValueError("Checkpoint must be a readable regular file.")
    for output in (ROOT / "dist/linux", ROOT / "build/pyinstaller/linux"):
        if checkpoint.is_relative_to(output):
            raise ValueError("Checkpoint must be outside Linux output directories.")
    provenance = json.loads(metadata.distribution("SAM-2").read_text("direct_url.json") or "{}")
    if (provenance.get("url") != SAM2_ARCHIVE or provenance.get("dir_info", {}).get("editable")
            or not provenance.get("archive_info", {}).get("hashes", {}).get("sha256")):
        raise ValueError(f"Install non-editable SAM2 from {SAM2_ARCHIVE}.")
    import torch
    import torchvision
    import sam2
    from hydra import compose
    from hydra.utils import get_class
    from omegaconf import OmegaConf
    from sam2.utils.transforms import SAM2Transforms

    if torch.version.cuda != "12.8" or importlib.util.find_spec("sam2._C") is not None:
        raise ValueError("Use cu128 wheels and install SAM2 with SAM2_BUILD_CUDA=0.")
    boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    if torchvision.ops.nms(boxes, torch.tensor([1.0]), 0.5).tolist() != [0]:
        raise ValueError("torchvision CPU NMS check failed.")
    SAM2Transforms(1024, 0.0)
    package = Path(sam2.__file__).parent
    configs = sorted(path.relative_to(package).as_posix() for group in ("sam2", "sam2.1")
                     for path in (package / "configs" / group).glob("*.yaml"))
    if DEFAULT_CONFIG not in configs:
        raise ValueError("SAM2.1 large inference config is missing.")
    targets = set()

    def visit(value):
        if isinstance(value, dict):
            if "_target_" in value:
                get_class(value["_target_"])
                targets.add(value["_target_"].rsplit(".", 1)[0])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for name in configs:
        visit(OmegaConf.to_container(compose(config_name=name), resolve=True))
    import _pyinstaller_hooks_contrib
    hooks = Path(_pyinstaller_hooks_contrib.__file__).parent / "stdhooks"
    record.update({
        "sam2_revision": SAM2_REVISION, "sam2_provenance": provenance,
        "sam2_configs": configs, "config_target_modules": sorted(targets),
        "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "cuda_architectures": torch.cuda.get_arch_list(),
        "hooks": {name: sha256(hooks / f"hook-{name}.py")
                  for name in ("sam2", "torch", "torchvision", "hydra", "uvicorn")},
        "model": {"source": str(checkpoint), "sha256": sha256(checkpoint),
                  "model_config": DEFAULT_CONFIG},
    })
    if shutil.which("nvidia-smi"):
        try:
            record["nvidia_driver"] = run(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            record["nvidia_driver"] = None
    return record


def archive_modules(executable: Path) -> set[str]:
    from PyInstaller.archive.readers import CArchiveReader

    archive = CArchiveReader(str(executable))
    modules = set()
    for name, entry in archive.toc.items():
        if entry[-1] == "z":
            modules.update(archive.open_embedded_archive(name).toc)
    if not modules:
        raise ValueError("Executable has no readable PYZ archive.")
    return modules


def audit_resources(bundle: Path, component: str, record: dict) -> None:
    executable = bundle / ("DNAO-Analysis" if component == "desktop" else "dnao-sam-server")
    if executable.is_symlink() or not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f"Missing executable or executable permissions: {executable}")
    modules = archive_modules(executable)
    required = set(DESKTOP_REQUIRED if component == "desktop" else SAM_REQUIRED)
    required.update(record.get("config_target_modules", []))
    if required - modules:
        raise ValueError(f"Missing bundled modules: {sorted(required - modules)}")
    forbidden = COMMON_FORBIDDEN + (DESKTOP_FORBIDDEN if component == "desktop" else SAM_FORBIDDEN)

    def polluted(name):
        return (any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)
                or ("tests" in name.split(".") and name != "jinja2.tests")
                or (name.startswith("torch.testing._internal.") and name not in TORCH_TESTING_RUNTIME_MODULES))

    if any(polluted(name) for name in modules):
        raise ValueError("Forbidden modules in runtime archive.")
    for path in bundle.rglob("*"):
        name = path.relative_to(bundle).as_posix().removeprefix("_internal/")
        module = name.replace("/", ".").removesuffix(".py").removesuffix(".pyc").removesuffix(".__init__")
        sam3_payload = any(part.lower().startswith(("sam3", "dnao-sam3", "server3"))
                           for part in Path(name).parts)
        checkpoint = path.suffix.lower() in (".pt", ".pth", ".ckpt", ".safetensors")
        if polluted(module) or sam3_payload or (checkpoint and (component != "sam" or name != "models/checkpoint.pt")):
            raise ValueError(f"Forbidden runtime file: {name}")
    internal = bundle / "_internal"
    if component == "desktop":
        required_files = ["orba/infrastructure/migrations/env.py",
                          "PySide6/Qt/plugins/platforms/libqxcb.so",
                          "PySide6/Qt/plugins/imageformats/libqtiff.so"]
        source = ROOT / "src/orba/infrastructure/migrations/versions"
        for script in source.glob("*.py"):
            packaged = internal / "orba/infrastructure/migrations/versions" / script.name
            if not packaged.is_file() or packaged.read_bytes() != script.read_bytes():
                raise ValueError(f"Missing or incorrect desktop migration: {packaged}")
    else:
        required_files = [
            "sam2/__init__.py", "sam2/utils/transforms.py", "hydra/conf/__init__.py",
            "hydra/conf/hydra/job_logging/default.yaml", "torch/__init__.py",
            "torchvision/transforms/transforms.py", "enum.py", *TORCH_TESTING_RUNTIME_SOURCES,
            *("sam2/" + name for name in record["sam2_configs"]),
        ]
        for pattern in ("torch/lib/libtorch_cpu.so", "torch/lib/libtorch_cuda.so", "torchvision/_C.so"):
            if not list(internal.glob(pattern)):
                raise ValueError(f"Missing native library: {pattern}")
        for pattern in ("libcudart.so*", "libcublas.so*", "libcudnn.so*"):
            if not list(internal.rglob(pattern)):
                raise ValueError(f"Missing bundled CUDA library: {pattern}")
        defaults = json.loads((bundle / "models/defaults.json").read_text())
        if defaults != {"checkpoint_path": "checkpoint.pt", "model_config": DEFAULT_CONFIG}:
            raise ValueError("Bundled model defaults must select SAM2.1 large.")
        if sha256(bundle / "models/checkpoint.pt") != record["model"]["sha256"]:
            raise ValueError("Staged checkpoint hash differs from input.")
    for name in required_files:
        if not (internal / name).is_file():
            raise ValueError(f"Missing bundled resource: {name}")


def elf_dependencies(bundle: Path) -> dict:
    """Inspect every actual ELF, including plugins and lazily loaded CUDA libs.

    Preserve ldd output for diagnosis. Missing dependencies are never silently
    ignored. NVIDIA driver libraries must remain dynamically host-provided.
    """
    elf_files = []
    # WSL exposes driver shims through the loader cache even after cleaning
    # LD_LIBRARY_PATH. Do not collect those libraries into an Ubuntu bundle.
    wsl_libraries = {path.name for path in Path("/usr/lib/wsl/lib").glob("*.so*")}
    for path in sorted(bundle.rglob("*")):
        if path.name in ("libc.so.6", "ld-linux-x86-64.so.2") or path.name.startswith(("libcuda.so", "libnvidia-")):
            raise ValueError(f"Do not bundle glibc, its loader or NVIDIA drivers: {path}")
        if path.name in wsl_libraries or path.name.startswith(("libdxcore.so", "libd3d12", "libnvdxdlkernels.so", "libnvwgf2umx.so")):
            raise ValueError(f"Do not bundle WSL runtime libraries: {path}")
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                magic = stream.read(4)
                if magic[:2] == b"MZ":
                    raise ValueError(f"Windows binary in Linux bundle: {path}")
                if magic == b"\x7fELF":
                    elf_files.append(path)
    if not elf_files:
        raise ValueError("Bundle contains no ELF binaries.")
    search = sorted({str(path.parent) for path in elf_files})
    environment = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(search))
    libraries = {}
    external = set()
    host_driver_dependencies = {}
    for path in elf_files:
        header = run(["readelf", "-h", str(path)])
        if "ELF64" not in header or "Advanced Micro Devices X86-64" not in header:
            raise ValueError(f"Expected x86_64 ELF: {path}")
        versions = run(["readelf", "--version-info", str(path)])
        required_glibc = [tuple(map(int, match.split(".")))
                          for match in re.findall(r"Name: GLIBC_(\d+\.\d+(?:\.\d+)?)", versions)]
        if "GLIBC_ABI_DT_RELR" in versions or (required_glibc and max(required_glibc) > (2, 35)):
            raise ValueError(f"ELF requires glibc newer than 2.35: {path}")
        # Torch dependencies may include static tool executables, for which ldd
        # exits nonzero. Only dynamic ELF objects need library resolution.
        dynamic = run(["readelf", "-d", str(path)])
        for search_path in re.findall(r"\[(.*?)\]", dynamic):
            if (re.search(r"(?:^|:)[A-Za-z]:[\\/]", search_path)
                    or any(host_only_library_path(entry) for entry in search_path.split(":"))):
                raise ValueError(f"Windows/WSL library path in ELF: {path}\n{dynamic}")
        if "(NEEDED)" not in dynamic:
            continue
        dependencies = run(["ldd", str(path)], env=environment)
        consumer = path.relative_to(bundle).as_posix()
        libraries[consumer] = dependencies
        for line in dependencies.splitlines():
            requested = re.match(r"\s*(\S+)\s+=>", line)
            cuda_driver = requested is not None and requested[1] == "libcuda.so.1"
            if "not found" in line:
                # Only the CUDA driver ABI is host-owned and optional on CPU
                # machines. All user-space CUDA libraries must still resolve.
                if cuda_driver and re.fullmatch(r"\s*libcuda\.so\.1\s+=>\s+not found\s*", line):
                    host_driver_dependencies.setdefault(consumer, {})["libcuda.so.1"] = None
                    continue
                raise ValueError(f"Unresolved ELF dependency: {path}\n{dependencies}")
            match = re.search(r"(?:=>\s*)?(/.+?)\s+\(", line)
            if match:
                library = Path(match[1]).resolve()
                bundled = library.is_relative_to(bundle.resolve())
                if cuda_driver:
                    if bundled:
                        raise ValueError(f"Do not bundle the NVIDIA CUDA driver: {library}")
                    if not windows_path(str(library)):
                        # ldd resolves this portable SONAME through the host
                        # loader cache: a native NVIDIA driver or WSL's shim.
                        # Record it, but never derive a Debian dependency from
                        # it or exempt other WSL-only dependencies.
                        host_driver_dependencies.setdefault(consumer, {})["libcuda.so.1"] = str(library)
                        continue
                if host_only_library_path(str(library)):
                    raise ValueError(f"Windows/WSL runtime dependency: {library} (required by {consumer})")
                if not bundled:
                    external.add(str(library))
    # Resolve host dependencies to Debian packages; do not guess a static list
    # or require a system Python/PyTorch/Qt installation on the target.
    owners = {}
    for library in sorted(external):
        candidates = [library]
        if library.startswith("/usr/lib/"):
            candidates.append(library.removeprefix("/usr"))
        owner = None
        for candidate in candidates:
            try:
                result = run(["dpkg-query", "-S", candidate])
                owner = result.splitlines()[0].split(": ", 1)[0].removesuffix(":amd64")
                break
            except subprocess.CalledProcessError:
                continue
        if owner is None or not re.fullmatch(r"[a-z0-9][a-z0-9+.-]+", owner):
            raise ValueError(f"External library has no Debian package owner: {library}")
        owners[library] = owner
    packages = sorted(set(owners.values()))
    package_versions = {name: run(["dpkg-query", "-W", "-f=${Version}", name]) for name in packages}
    return {"elf_count": len(elf_files), "ldd": libraries,
            "external_libraries": owners, "system_packages": package_versions,
            "host_driver_dependencies": host_driver_dependencies}


def build(component: str, checkpoint: Path | None) -> None:
    record = preflight(component, checkpoint)
    work = ROOT / "build/pyinstaller/linux" / component
    name = "DNAO-Analysis" if component == "desktop" else "DNAO-SAM-Server"
    dist = ROOT / "dist/linux"
    bundle = dist / name
    # All inputs have been checked before replacing only this component's output.
    for output in (work, bundle):
        for ancestor in (output, *output.parents):
            if ancestor == ROOT:
                break
            if ancestor.is_symlink():
                raise ValueError(f"Refusing to clean a symlinked output path: {ancestor}")
    for output in (work, bundle):
        if output.exists():
            shutil.rmtree(output)
    work.mkdir(parents=True)
    write_json(work / "build-info.json", record)
    (work / "requirements-build.txt").write_text(record["requirements"] + "\n")
    spec_name = "dnao-desktop.spec" if component == "desktop" else "dnao-sam-server.spec"
    command = [sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm",
               "--workpath", str(work / "work"), "--distpath", str(dist),
               str(ROOT / "packaging/linux" / spec_name)]
    with (work / "build-transcript.txt").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=linux_environment(),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
        if process.wait():
            raise ValueError(f"PyInstaller failed; inspect {work / 'build-transcript.txt'}")
    for notice in record["license_files"]:
        target = bundle / notice["destination"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(notice["source"], target)
    if component == "sam":
        models = bundle / "models"
        models.mkdir()
        shutil.copy2(record["model"]["source"], models / "checkpoint.pt")
        write_json(models / "defaults.json", {"checkpoint_path": "checkpoint.pt", "model_config": DEFAULT_CONFIG})
    audit_resources(bundle, component, record)
    write_json(work / "elf-audit.json", elf_dependencies(bundle))
    manifest = inventory(bundle)
    record.update({"inventory": manifest, "bundle_bytes": sum(item.get("bytes", 0) for item in manifest),
                   "elf_audit_sha256": sha256(work / "elf-audit.json")})
    run([str(bundle / ("DNAO-Analysis" if component == "desktop" else "dnao-sam-server")), "--help"])
    write_json(work / "build-info.json", record)
    print(f"{component}: {bundle} ({record['bundle_bytes']} bytes)")
    print("Build/audit complete; native installed application acceptance is still required.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compile_parser = commands.add_parser("build")
    compile_parser.add_argument("component", choices=("desktop", "sam"))
    compile_parser.add_argument("--model-checkpoint", type=Path)
    args = parser.parse_args()
    try:
        build(args.component, args.model_checkpoint)
    except (ValueError, OSError, ImportError, subprocess.SubprocessError) as error:
        detail = str(error)
        if isinstance(error, subprocess.CalledProcessError):
            detail += f"\n{error.stdout or ''}{error.stderr or ''}"
        parser.exit(1, f"Linux build failed: {detail}\n")


if __name__ == "__main__":
    main()
