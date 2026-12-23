"""Validate existing onedir artifacts and compile their offline Windows installer.

The only packaging import is the existing SAM archive auditor. No ML framework,
application startup, dependency installation, or PyInstaller build is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import re
import shutil
import struct
import subprocess
import sys
import tomllib
from pathlib import Path


DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
APP_ID = "DNAO-Analysis.Windows.x64"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def project_version(root: Path) -> tuple[str, str]:
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    if not re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", version):
        raise ValueError("Installer version must be numeric major.minor.patch in pyproject.toml")
    if any(int(part) > 65535 for part in version.split(".")):
        raise ValueError("Windows version components must be at most 65535")
    return version, version + ".0"


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty required file: {path}")


def check_executable(path: Path, subsystem: int) -> None:
    """Check PE architecture and GUI/console mode without executing the artifact."""
    require_file(path)
    with path.open("rb") as stream:
        header = stream.read(64)
        if len(header) != 64 or header[:2] != b"MZ":
            raise ValueError(f"Not a Windows PE executable: {path}")
        stream.seek(struct.unpack_from("<I", header, 60)[0])
        pe = stream.read(94)
    if (len(pe) != 94 or pe[:4] != b"PE\0\0"
            or struct.unpack_from("<H", pe, 4)[0] != 0x8664
            or struct.unpack_from("<H", pe, 24)[0] != 0x20B):
        raise ValueError(f"Expected a Windows x64 PE executable: {path}")
    if struct.unpack_from("<H", pe, 92)[0] != subsystem:
        raise ValueError(f"Unexpected GUI/console mode (debug desktop is not supported): {path}")


def sam_tools(root: Path):
    path = root / "packaging/windows/sam_server_build.py"
    spec = importlib.util.spec_from_file_location("installer_sam_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_tree(directory: Path) -> None:
    if not directory.is_dir() or not any(directory.iterdir()):
        raise ValueError(f"Missing or empty required directory: {directory}")
    # Compile exactly the inspected files, not linked development/user resources.
    pending = [directory]
    while pending:
        path = pending.pop()
        if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & 0x400:
            raise ValueError(f"Bundle links/junctions are not supported: {path}")
        if path.is_dir():
            pending.extend(path.iterdir())


def validate_inputs(root: Path, desktop: Path, server: Path, desktop_info: Path,
                    server_info: Path, server_audit: Path) -> dict:
    version, windows_version = project_version(root)
    records = {}
    for name, path in (("desktop", desktop_info), ("server", server_info)):
        record = read_json(path)
        # The accepted SAM wrapper predates an architecture field; both PE
        # headers are checked below rather than requiring an artifact rebuild.
        architecture = record.get("architecture", "amd64" if name == "server" else "")
        if (record.get("platform") != "win32"
                or str(architecture).lower() not in ("amd64", "x86_64")
                or record.get("project_version") != version):
            raise ValueError(f"Expected Windows x64 build record for project {version}: {path}")
        records[name] = record
    if records["desktop"].get("variant") != "release":
        raise ValueError("Installer requires the release desktop build, not debug")
    recorded_audit = read_json(server_audit)
    for bundle, allowed in (
        (desktop, {"DNAO-Analysis.exe", "_internal", "licenses"}),
        (server, {"dnao-sam-server.exe", "_internal", "licenses", "models"}),
    ):
        check_tree(bundle)
        extra = {path.name for path in bundle.iterdir()} - allowed
        if extra:
            raise ValueError(f"Use a pristine onedir bundle; unexpected contents in {bundle}: {sorted(extra)}")
        for path in bundle.rglob("*"):
            relative = path.relative_to(bundle)
            if any(part.lower().startswith(("sam3", "dnao-sam3", "server3")) for part in relative.parts):
                raise ValueError(f"SAM3 material is excluded from release bundles: {path}")
            if (path.suffix.lower() in (".pt", ".pth", ".ckpt", ".safetensors")
                    and (bundle != server or relative.as_posix() != "models/checkpoint.pt")):
                raise ValueError(f"Unexpected checkpoint in release bundle: {path}")
        require_file(bundle / "_internal/python311.dll")
        license_file = bundle / "licenses/ORBA/LICENSE"
        require_file(license_file)
        if license_file.read_bytes() != (root / "LICENSE").read_bytes():
            raise ValueError(f"ORBA license differs from the checkout: {license_file}; "
                             "rebuild the bundle with the current license")
        notice_file = bundle / "licenses/ORBA/THIRD_PARTY_NOTICES.md"
        require_file(notice_file)
        if notice_file.read_bytes() != (root / "THIRD_PARTY_NOTICES.md").read_bytes():
            raise ValueError(f"Third-party notice differs from the checkout: {notice_file}; "
                             "rebuild the bundle with the current notice")
    check_executable(desktop / "DNAO-Analysis.exe", 2)
    check_executable(server / "dnao-sam-server.exe", 3)
    migrations = desktop / "_internal/orba/infrastructure/migrations"
    require_file(migrations / "env.py")
    source = Path(__file__).resolve().parents[2] / "src/orba/infrastructure/migrations"
    for script in (source / "versions").glob("*.py"):
        packaged = migrations / "versions" / script.name
        require_file(packaged)
        if packaged.read_bytes() != script.read_bytes():
            raise ValueError(f"Desktop migration differs from build source: {packaged}")
    check_tree(server / "licenses")
    require_file(server / "_internal/sam2" / DEFAULT_CONFIG)
    defaults = read_json(server / "models/defaults.json")
    if defaults.get("checkpoint_path") != "checkpoint.pt" or defaults.get("model_config") != DEFAULT_CONFIG:
        raise ValueError("Installer requires checkpoint.pt and the matching SAM2.1 large packaged config")
    if {path.name for path in (server / "models").iterdir()} != {"checkpoint.pt", "defaults.json"}:
        raise ValueError("models/ must contain only the validated checkpoint.pt and defaults.json")
    checkpoint = server / "models/checkpoint.pt"
    require_file(checkpoint)
    model = records["server"].get("model")
    if (not isinstance(model, dict) or model.get("model_config") != DEFAULT_CONFIG
            or model.get("sha256") != sha256(checkpoint)):
        raise ValueError("Bundled model does not match the SAM2.1 large model-bearing build record")
    audit = sam_tools(root).audit_bundle(server, build_info=records["server"])
    for key in ("file_count", "bundle_bytes", "modules"):
        if recorded_audit.get(key) != audit[key]:
            raise ValueError(f"Server bundle differs from its recorded audit ({key}); use the accepted artifact")
    return {
        "project_version": version, "windows_version": windows_version,
        "input_records": records, "server_audit": audit,
        "model_sha256": model["sha256"],
        "record_files": {str(path): sha256(path) for path in (desktop_info, server_info, server_audit)},
    }


def payload_files(desktop: Path, server: Path) -> list[dict]:
    """Inventory the same component boundaries used by dnao-installer.iss."""
    files = []
    for component, source, destination in (
        ("desktop", desktop, Path()), ("sam", server, Path("server")),
    ):
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            selected = "sam\\model" if component == "sam" and relative.parts[0] == "models" else component
            files.append({
                "component": selected, "source": str(path),
                "destination": (destination / relative).as_posix(),
                "size": path.stat().st_size, "sha256": sha256(path),
            })
    return files


def compiler_details(executable: Path, file_version: str = "0.0.0.0") -> dict:
    require_file(executable)
    result = subprocess.run([str(executable), "--version"], capture_output=True,
                            text=True, errors="replace", timeout=30)
    diagnostics = result.stdout + "\n" + result.stderr
    legacy = False
    if result.returncode == 0:
        version = result.stdout.strip()
        version_source = "ISCC --version"
    elif (result.returncode == 1
          and re.search(r"(?m)^Inno Setup 6 Command-Line Compiler\r?$", diagnostics)
          and re.search(r"(?m)^Unknown option: --version\r?$", diagnostics)):
        # Inno 6.3 predates --version. Its explicit unsupported-option response
        # identifies the product; only then use the wrapper's file-version value.
        version = file_version
        version_source = "Windows file-version resource (legacy Inno Setup 6)"
        legacy = True
    else:
        raise ValueError(f"Inno Setup --version failed (exit {result.returncode}): {executable}\n{diagnostics}")
    # Parse the entire output, never a version-looking substring in help/errors.
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:\.[0-9]+)?", version):
        raise ValueError(f"Invalid Inno Setup compiler version from {version_source}: {version!r}")
    parts = tuple(map(int, version.split(".")))
    if legacy and (len(parts) != 4 or parts[0] != 6):
        raise ValueError(f"Invalid legacy Inno Setup 6 file version: {version!r}")
    # A feature floor, not a release pin: x64os architecture identifiers need 6.3.
    if parts[:2] < (6, 3):
        raise ValueError("Inno Setup 6.3 or newer is required for native x64 architecture selection")
    return {"path": str(executable), "version": version,
            "version_source": version_source, "sha256": sha256(executable)}


def verify_output(directory: Path, base: str) -> list[Path]:
    executable = directory / f"{base}.exe"
    require_file(executable)
    slices = []
    for path in directory.iterdir():
        if path == executable:
            continue
        match = re.fullmatch(re.escape(base) + r"-([1-9][0-9]*)\.bin", path.name)
        if match is None:
            raise ValueError(f"Unexpected compiler output: {path}")
        require_file(path)
        slices.append((int(match[1]), path))
    slices.sort()
    if not slices or [index for index, _ in slices] != list(range(1, len(slices) + 1)):
        raise ValueError("Incomplete installer: expected contiguous numbered .bin payloads starting at 1")
    return [executable, *(path for _, path in slices)]


def publish(completed: Path, destination: Path) -> None:
    """Replace a published build only after compilation, verification and hashing."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    previous = destination.with_name(destination.name + ".previous")
    if previous.exists():
        raise ValueError(f"Previous interrupted publication needs review before rebuilding: {previous}")
    had_previous = destination.exists()
    if had_previous:
        destination.rename(previous)
    try:
        completed.rename(destination)
    except OSError:
        if had_previous:
            previous.rename(destination)
        raise
    if had_previous:
        shutil.rmtree(previous)


def build(root: Path, desktop: Path, server: Path, desktop_info: Path,
          server_info: Path, server_audit: Path, iscc: Path, compiler_version: str) -> Path:
    version, _ = project_version(root)
    work = root / "build/installer/windows" / version
    destination = root / "dist/installer" / version
    for path in (desktop, server, desktop_info, server_info, server_audit, iscc):
        if path.is_relative_to(root / "build/installer") or path.is_relative_to(root / "dist/installer"):
            raise ValueError(f"Installer inputs must be outside installer output directories: {path}")
    record = validate_inputs(root, desktop, server, desktop_info, server_info, server_audit)
    record["compiler"] = compiler_details(iscc, compiler_version)
    record["input_files"] = payload_files(desktop, server)
    record["build_python"] = sys.version
    record["build_windows"] = platform.platform()
    script = root / "packaging/windows/dnao-installer.iss"
    readme = root / "packaging/windows/installer-readme.txt"
    for path in (script, readme):
        require_file(path)
    record["installer_sources"] = {str(path): sha256(path) for path in (
        script, readme, Path(__file__), root / "packaging/windows/build-installer.ps1",
        root / "packaging/windows/sam_server_build.py",
    )}
    work.mkdir(parents=True, exist_ok=True)
    compiled = work / "compiled"
    if compiled.exists():
        shutil.rmtree(compiled)
    compiled.mkdir()
    marker = work / "dnao-installation.ini"
    # A Unicode INI allows Windows' INI APIs to stamp non-ASCII install paths.
    marker.write_text(f"[Installation]\nAppId={APP_ID}\nVersion={record['windows_version']}\n", encoding="utf-16")
    base = f"DNAO-Analysis-{version}-windows-x64-setup"
    arguments = [str(iscc), "/Qp", f"/DAppVersion={version}",
                 f"/DWindowsVersion={record['windows_version']}",
                 f"/DDesktopBundle={desktop}", f"/DServerBundle={server}",
                 f"/DOwnershipFile={marker}", f"/DInstallerOutput={compiled}",
                 f"/DInstallerBase={base}", str(script)]
    record["compiler_arguments"] = arguments
    build_record = work / "installer-build-info.json"
    record["status"] = "compiling"
    build_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    with (work / "compiler.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(arguments, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        record["status"] = "failed"
        build_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        raise ValueError(f"Inno Setup failed (exit {result.returncode}); inspect {work / 'compiler.log'}")
    try:
        outputs = verify_output(compiled, base)
    except (OSError, ValueError) as error:
        record["status"] = "failed"
        record["error"] = str(error)
        build_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        raise
    record["outputs"] = {path.name: {"sha256": sha256(path), "size": path.stat().st_size} for path in outputs}
    record["status"] = "compiled; native installation acceptance pending"
    build_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(build_record, compiled / build_record.name)
    checksum_files = [*outputs, compiled / build_record.name]
    (compiled / "SHA256SUMS").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in checksum_files), encoding="utf-8",
    )
    publish(compiled, destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--desktop", required=True, type=Path)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--desktop-info", required=True, type=Path)
    parser.add_argument("--server-info", required=True, type=Path)
    parser.add_argument("--server-audit", required=True, type=Path)
    parser.add_argument("--iscc", required=True, type=Path)
    parser.add_argument("--compiler-version", default="0.0.0.0",
                        help="Windows FileVersion fallback for legacy Inno Setup 6 only")
    args = parser.parse_args()
    try:
        if sys.platform != "win32" or sys.version_info < (3, 11):
            raise ValueError("Build the installer on native Windows with Python 3.11 or newer")
        paths = {name: path.resolve(strict=True) for name, path in vars(args).items() if name != "compiler_version"}
        output = build(paths["root"], paths["desktop"], paths["server"], paths["desktop_info"],
                       paths["server_info"], paths["server_audit"], paths["iscc"], args.compiler_version)
        print(f"Installer output: {output}\nNative installer acceptance remains pending.")
        return 0
    except (OSError, ValueError, KeyError, ImportError, subprocess.TimeoutExpired) as error:
        print(f"Installer build failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
