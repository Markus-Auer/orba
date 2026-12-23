"""Collect license texts for native runtime bundles from their build environment."""
from importlib import metadata
from pathlib import Path


NOTICE_PREFIXES = ("LICENSE", "LICENCE", "NOTICE", "COPYING", "COPYRIGHT", "AUTHORS")


def validate_project_metadata(project: dict) -> None:
    """Require installed ORBA metadata to match the checkout before freezing."""
    installed = metadata.metadata(project["name"])
    if (installed["Version"] != project["version"]
            or installed.get("License-Expression") != project["license"]
            or set(installed.get_all("License-File", [])) != set(project["license-files"])):
        raise ValueError("Installed project version or license metadata is stale; reinstall this checkout.")


def collect_license_files(root: Path, declarations: list[str], *,
                          python_license: Path, desktop: bool = False) -> list[dict]:
    from packaging.requirements import Requirement

    files = []

    def add(source: Path, destination: str) -> None:
        if not source.is_file():
            raise ValueError(f"Missing license notice: {source}")
        files.append({"source": str(source.resolve()), "destination": destination})

    # Use the current checkout's complete ORBA license and scope notice.
    # Dependency notices below retain their own paths and upstream contents.
    add(root / "LICENSE", "licenses/ORBA/LICENSE")
    add(root / "THIRD_PARTY_NOTICES.md", "licenses/ORBA/THIRD_PARTY_NOTICES.md")
    add(python_license, "licenses/Python/LICENSE.txt")
    if desktop:
        for name in ("GPL-2.0-only.txt", "GPL-3.0-only.txt", "LGPL-3.0-only.txt", "NOTICE.txt"):
            add(root / "packaging/licenses/Qt" / name, f"licenses/Qt/{name}")

    pending = list(declarations)
    visited = set()
    while pending:
        requirement = Requirement(pending.pop())
        if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
            continue
        distribution = metadata.distribution(requirement.name)
        name = distribution.metadata["Name"]
        if name.lower() in visited:
            continue
        visited.add(name.lower())
        pending.extend(distribution.requires or [])
        for file in distribution.files or []:
            if not file.parts or ".." in file.parts or file.is_absolute():
                continue
            in_metadata = file.parts[0].endswith((".dist-info", ".egg-info"))
            # Include every file in the PEP 639 license directory, even when
            # an upstream notice has a nonstandard filename. Also retain texts
            # stored directly in the package, such as OpenCV's third-party notices.
            if in_metadata and len(file.parts) > 2 and file.parts[1] == "licenses":
                relative = Path(*file.parts[1:])
            elif file.name.upper().startswith(NOTICE_PREFIXES) and (
                in_metadata or file.suffix.lower() in ("", ".txt", ".md", ".rst", ".html")
            ):
                relative = Path(*file.parts[1:]) if in_metadata else Path(*file.parts)
            else:
                continue
            add(Path(distribution.locate_file(file)), f"licenses/{name}/{relative.as_posix()}")
    return files
