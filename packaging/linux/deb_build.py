"""Assemble a complete offline application as ordinary dependent Debian packages.

No installation, maintainer scripts, user-data cleanup, process scanning, or
downloads happen here. The caller installs the resulting set with apt.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from build_tools import ROOT, DEFAULT_CONFIG, check_host, inventory, run, sha256, source_fingerprint, write_json


ASSET_LIMIT = 2 * 1024 ** 3  # GitHub requires strictly less than 2 GiB.
INSTALL = Path("opt/dnao-analysis")
DESCRIPTIONS = {
    "dnao-analysis": "ORBA - complete desktop, local SAM and SAM2.1 large model",
    "dnao-desktop": "ORBA desktop application",
    "dnao-sam-server": "ORBA independent CPU/CUDA SAM2 runtime",
    "dnao-sam-model": "ORBA bundled SAM2.1 large checkpoint",
    "dnao-sam-cuda": "ORBA bundled CUDA user-space libraries",
}


def checked_record(bundle: Path, record_path: Path, component: str) -> tuple[dict, dict]:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (record.get("component") != component or record.get("platform") != "linux"
            or record.get("architecture") != "x86_64"
            or record.get("os_release", {}).get("VERSION_ID") != "22.04"
            or record.get("os_release", {}).get("ID") != "ubuntu"):
        raise ValueError(f"Not an Ubuntu 22.04 x86_64 {component} build record: {record_path}")
    license_file = bundle / "licenses/ORBA/LICENSE"
    if not license_file.is_file() or license_file.read_bytes() != (ROOT / "LICENSE").read_bytes():
        raise ValueError(f"Missing or incorrect ORBA license in bundle: {bundle}")
    notice_file = bundle / "licenses/ORBA/THIRD_PARTY_NOTICES.md"
    if not notice_file.is_file() or notice_file.read_bytes() != (ROOT / "THIRD_PARTY_NOTICES.md").read_bytes():
        raise ValueError(f"Missing or incorrect ORBA third-party notice in bundle: {bundle}")
    if not record.get("inventory") or inventory(bundle) != record["inventory"]:
        raise ValueError(f"Bundle differs from its audited build record: {bundle}")
    for entry in record["inventory"]:
        relative = Path(entry["path"])
        if any(part.lower().startswith(("sam3", "dnao-sam3", "server3")) for part in relative.parts):
            raise ValueError(f"SAM3 material is excluded from release bundles: {relative}")
        if (relative.suffix.lower() in (".pt", ".pth", ".ckpt", ".safetensors")
                and (component != "sam" or relative.as_posix() != "models/checkpoint.pt")):
            raise ValueError(f"Unexpected checkpoint in release bundle: {relative}")
    audit_path = record_path.parent / "elf-audit.json"
    if record.get("elf_audit_sha256") != sha256(audit_path):
        raise ValueError(f"ELF audit differs from its build record: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("elf_count") or not audit.get("system_packages"):
        raise ValueError(f"Missing ELF/system dependency audit: {record_path}")
    return record, audit


def dependencies(audit: dict, *, desktop: bool = False) -> list[str]:
    result = []
    for name, version in sorted(audit["system_packages"].items()):
        if not re.fullmatch(r"[a-z0-9][a-z0-9+.-]+", name) or not re.fullmatch(r"[0-9A-Za-z.+:~\-]+", version):
            raise ValueError("Invalid system dependency in ELF audit.")
        # The t64 transition in noble renamed this package while retaining ABI.
        if name == "libglib2.0-0":
            result.append(f"libglib2.0-0 (>= {version}) | libglib2.0-0t64 (>= {version})")
        else:
            result.append(f"{name} (>= {version})")
    if desktop:
        # Font data and GL drivers can be loaded dynamically, beyond ELF NEEDED.
        result += ["fontconfig", "fonts-dejavu-core", "libgl1", "libegl1", "libxcb-cursor0", "libxkbcommon-x11-0"]
    return result


def control(root: Path, name: str, version: str, maintainer: str, depends: list[str]) -> None:
    directory = root / "DEBIAN"
    directory.mkdir()
    size = sum(path.stat().st_size for path in root.rglob("*")
               if path.is_file() and not path.is_symlink())
    fields = [f"Package: {name}", f"Version: {version}", "Architecture: amd64",
              "Section: science", "Priority: optional", f"Maintainer: {maintainer}",
              f"Installed-Size: {(size + 1023) // 1024}"]
    if depends:
        fields.append("Depends: " + ", ".join(depends))
    # Size-dependent separation can move library files between these packages
    # on a later packaging revision. Declare that ownership transition to dpkg.
    if name in ("dnao-sam-server", "dnao-sam-cuda"):
        other = "dnao-sam-cuda" if name == "dnao-sam-server" else "dnao-sam-server"
        fields += [f"Breaks: {other} (<< {version})", f"Replaces: {other} (<< {version})"]
    fields += [f"Description: {DESCRIPTIONS[name]}",
               " Independent frozen runtimes; no system Python or CUDA Toolkit required.",
               " Application data and preferences remain in the invoking user's home."]
    (directory / "control").write_text("\n".join(fields) + "\n", encoding="utf-8")


def documentation(root: Path, name: str, version: str) -> None:
    directory = root / "usr/share/doc" / name
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "packaging/linux/README.md", directory / "README.md")
    shutil.copy2(ROOT / "packaging/linux/acceptance.md", directory / "acceptance.md")
    shutil.copy2(ROOT / "LICENSE", directory / "LICENSE")
    shutil.copy2(ROOT / "THIRD_PARTY_NOTICES.md", directory / "THIRD_PARTY_NOTICES.md")
    (directory / "copyright").write_text(
        "ORBA-authored software and documentation are licensed under CC-BY-NC-4.0\n"
        "to the extent the authors hold the necessary licensing rights.\n"
        "See the accompanying LICENSE file.\n"
        "Third-party notices are installed under /opt/dnao-analysis/licenses and\n"
        "/opt/dnao-analysis/server/licenses. SAM2 model notices accompany its runtime.\n"
        "Separate model and CUDA packages also carry the SAM runtime notices.\n"
        "Third-party components retain their applicable upstream licenses.\n",
        encoding="utf-8",
    )
    changelog = f"ORBA ({version})\n\n  Native Ubuntu packaging development build.\n"
    with (directory / "changelog.gz").open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
            compressed.write(changelog.encode())


def package(root: Path, name: str, version: str, output: Path) -> Path:
    # Ownership in the archive is root:root without running the builder as root.
    # Never propagate private build-environment modes to system-installed files.
    for path in [root, *root.rglob("*")]:
        if path.is_symlink():
            continue
        path.chmod(0o755 if path.is_dir() or os.access(path, os.X_OK) else 0o644)
    target = output / f"{name}_{version}_linux_amd64.deb"
    run(["dpkg-deb", "--root-owner-group", "-Zxz", "-z6", "--build", str(root), str(target)])
    return target


def add_launchers(desktop_root: Path, sam_root: Path) -> None:
    applications = desktop_root / "usr/share/applications"
    applications.mkdir(parents=True)
    shutil.copy2(ROOT / "packaging/linux/dnao-analysis.desktop", applications)
    icons = desktop_root / "usr/share/icons/hicolor/scalable/apps"
    icons.mkdir(parents=True)
    shutil.copy2(ROOT / "packaging/linux/dnao-analysis.svg", icons)
    for root, name, target in (
        (desktop_root, "dnao-analysis", "/opt/dnao-analysis/DNAO-Analysis"),
        (sam_root, "dnao-sam-server", "/opt/dnao-analysis/server/dnao-sam-server"),
    ):
        executable = root / "usr/bin" / name
        executable.parent.mkdir(parents=True, exist_ok=True)
        executable.write_text(f'#!/bin/sh\nexec "{target}" "$@"\n', encoding="utf-8")
        executable.chmod(0o755)


def move_cuda_libraries(sam_root: Path, cuda_root: Path) -> None:
    """Move whole native-library directories, never arbitrary binary slices.

    Preserve every installed path. Cross-package symlinks continue to resolve
    after apt installs the exact-version dependency set.
    """
    internal = sam_root / INSTALL / "server/_internal"
    destination = cuda_root / INSTALL / "server/_internal"
    nvidia = internal / "nvidia"
    if not nvidia.is_dir():
        raise ValueError("Oversized SAM package has no NVIDIA library tree to separate.")
    destination.mkdir(parents=True)
    shutil.move(str(nvidia), str(destination / "nvidia"))
    # CUDA wheels/hooks may create top-level symlinks pointing into nvidia/.
    for link in list(internal.iterdir()):
        if link.is_symlink() and "nvidia" in Path(os.readlink(link)).parts:
            shutil.move(str(link), str(destination / link.name))


def assemble(
    desktop: Path, sam: Path, desktop_info: Path, sam_info: Path,
    output: Path, maintainer: str, revision: str, *, assembly_host: dict | None = None,
) -> dict:
    """All input validation precedes output creation; never change input bundles."""
    desktop = desktop.resolve(strict=True)
    sam = sam.resolve(strict=True)
    client_record, client_audit = checked_record(desktop, desktop_info, "desktop")
    sam_record, sam_audit = checked_record(sam, sam_info, "sam")
    project_version = toml_project_version()
    if (client_record["project_version"] != project_version
            or sam_record["project_version"] != project_version
            or client_record.get("source_fingerprint") != source_fingerprint()
            or sam_record.get("source_fingerprint") != client_record.get("source_fingerprint")):
        raise ValueError("Desktop, SAM and checkout application sources/versions must match.")
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*(?:[+~][A-Za-z0-9.]+)?", project_version):
        raise ValueError("Application version is not supported as a Debian upstream version.")
    if not re.fullmatch(r"[1-9][0-9]*(?:[+~.][A-Za-z0-9]+)*", revision):
        raise ValueError("Invalid Debian revision (example: 1 or 1~linux1).")
    if not re.fullmatch(r"[^\r\n<>]+ <[^\s<>]+@[^\s<>]+>", maintainer):
        raise ValueError("Supply --maintainer 'Name <email>' on one line.")
    defaults = json.loads((sam / "models/defaults.json").read_text())
    if defaults != {"checkpoint_path": "checkpoint.pt", "model_config": DEFAULT_CONFIG}:
        raise ValueError("Distribution requires the model-bearing SAM2.1 large bundle.")
    if (sam_record.get("model") or {}).get("sha256") != sha256(sam / "models/checkpoint.pt"):
        raise ValueError("Bundled checkpoint hash differs from build record.")
    if (desktop / "server").exists() or (sam / "models").is_symlink():
        raise ValueError("Use independent pristine desktop and model-bearing SAM bundles.")
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output must be a new directory: {output}")
    for bundle in (desktop, sam):
        if output.resolve().is_relative_to(bundle):
            raise ValueError("Package output must be outside input bundles.")
    version = f"{project_version}-{revision}"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete set only after all packages satisfy the asset limit.
    with tempfile.TemporaryDirectory(prefix=".dnao-deb-", dir=output.parent) as temporary:
        work = Path(temporary)
        artifacts = work / "packages"
        artifacts.mkdir()
        roots = {name: work / name for name in DESCRIPTIONS}
        client_root, sam_root, model_root = (roots[name] for name in (
            "dnao-desktop", "dnao-sam-server", "dnao-sam-model"))
        shutil.copytree(desktop, client_root / INSTALL, symlinks=True)
        shutil.copytree(sam, sam_root / INSTALL / "server", symlinks=True,
                        ignore=lambda directory, names: ["models"] if Path(directory) == sam else [])
        shutil.copytree(sam / "models", model_root / INSTALL / "server/models", symlinks=True)
        # Model and CUDA packages are also distributed as separate archives.
        # Include the upstream server notices with their payloads.
        shutil.copytree(sam / "licenses", model_root / "usr/share/doc/dnao-sam-model/licenses")
        add_launchers(client_root, sam_root)
        required = ["dnao-desktop", "dnao-sam-server", "dnao-sam-model", "dnao-analysis"]
        depends = {
            "dnao-desktop": dependencies(client_audit, desktop=True),
            "dnao-sam-server": dependencies(sam_audit),
            "dnao-sam-model": [f"dnao-sam-server (= {version})"],
            "dnao-analysis": [f"{name} (= {version})" for name in required[:3]],
        }
        for name in required:
            roots[name].mkdir(parents=True, exist_ok=True)
            documentation(roots[name], name, version)
            control(roots[name], name, version, maintainer, depends[name])
        server_package = package(sam_root, "dnao-sam-server", version, artifacts)
        if server_package.stat().st_size >= ASSET_LIMIT:
            move_cuda_libraries(sam_root, roots["dnao-sam-cuda"])
            required.append("dnao-sam-cuda")
            depends["dnao-sam-cuda"] = dependencies(sam_audit)
            depends["dnao-sam-server"].append(f"dnao-sam-cuda (= {version})")
            shutil.rmtree(sam_root / "DEBIAN")
            control(sam_root, "dnao-sam-server", version, maintainer, depends["dnao-sam-server"])
            documentation(roots["dnao-sam-cuda"], "dnao-sam-cuda", version)
            shutil.copytree(sam / "licenses", roots["dnao-sam-cuda"] / "usr/share/doc/dnao-sam-cuda/licenses")
            control(roots["dnao-sam-cuda"], "dnao-sam-cuda", version, maintainer, depends["dnao-sam-cuda"])
            server_package.unlink()
            package(sam_root, "dnao-sam-server", version, artifacts)
        for name in required:
            if name != "dnao-sam-server":
                package(roots[name], name, version, artifacts)
        records = []
        for path in sorted(artifacts.glob("*.deb")):
            size = path.stat().st_size
            if size >= ASSET_LIMIT:
                raise ValueError(
                    f"{path.name}: {size} bytes exceeds GitHub's per-asset limit. "
                    "No distribution published. Further Debian library packages are required; "
                    "do not split a .deb into archive fragments."
                )
            records.append({"file": path.name, "bytes": size, "sha256": sha256(path)})
        manifest = {
            "application_version": project_version, "debian_version": version,
            "architecture": "amd64", "supported_ubuntu": ["22.04", "24.04"],
            "source_revision": (client_record["source_revision"]
                                if client_record["source_revision"] == sam_record["source_revision"] else None),
            "source_revisions": {"desktop": client_record["source_revision"], "sam": sam_record["source_revision"]},
            "source_fingerprint": client_record["source_fingerprint"],
            "source_dirty": client_record["source_dirty"] or sam_record["source_dirty"],
            "build_environments": {"desktop": client_record.get("build_environment", "unrecorded"),
                                   "sam": sam_record.get("build_environment", "unrecorded")},
            "assembly_host": assembly_host,
            "desktop_bundle_bytes": client_record["bundle_bytes"],
            "sam_bundle_bytes": sam_record["bundle_bytes"],
            "model_sha256": sam_record["model"]["sha256"], "model_config": DEFAULT_CONFIG,
            "packages": records, "compressed_package_bytes": sum(item["bytes"] for item in records),
            "native_acceptance": "pending; build success does not establish installation or inference",
        }
        write_json(artifacts / "linux-build-manifest.json", manifest)
        (artifacts / "SHA256SUMS").write_text(
            "".join(f"{item['sha256']}  {item['file']}\n" for item in records), encoding="utf-8",
        )
        for name, source in (("desktop-build-info.json", desktop_info), ("sam-build-info.json", sam_info),
                             ("desktop-elf-audit.json", desktop_info.parent / "elf-audit.json"),
                             ("sam-elf-audit.json", sam_info.parent / "elf-audit.json")):
            shutil.copy2(source, artifacts / name)
        artifacts.rename(output)
    return manifest


def toml_project_version() -> str:
    import tomllib
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop-bundle", type=Path, default=ROOT / "dist/linux/DNAO-Analysis")
    parser.add_argument("--sam-bundle", type=Path, default=ROOT / "dist/linux/DNAO-SAM-Server")
    parser.add_argument("--desktop-build-info", type=Path, default=ROOT / "build/pyinstaller/linux/desktop/build-info.json")
    parser.add_argument("--sam-build-info", type=Path, default=ROOT / "build/pyinstaller/linux/sam/build-info.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist/linux/deb")
    parser.add_argument("--maintainer", required=True, help="Name <email> for Debian metadata")
    parser.add_argument("--debian-revision", default="1~linux1", help="Packaging revision; application version stays unchanged")
    args = parser.parse_args()
    try:
        host = check_host()
        for executable in ("dpkg-deb", "xz"):
            if shutil.which(executable) is None:
                raise ValueError(f"Missing prerequisite: {executable}")
        manifest = assemble(args.desktop_bundle, args.sam_bundle, args.desktop_build_info,
                            args.sam_build_info, args.output_dir, args.maintainer, args.debian_revision,
                            assembly_host=host)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        detail = str(error)
        if isinstance(error, subprocess.CalledProcessError):
            detail += f"\n{error.stdout or ''}{error.stderr or ''}"
        parser.exit(1, f"Debian assembly failed: {detail}\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
