"""Opt-in real installer lifecycle checks in a disposable native Windows user.

Does not launch the desktop or establish real-model/scientific acceptance.
See packaging/windows/README.md before explicitly selecting this file.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest


UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\DNAO-Analysis.Windows.x64_is1"


def assert_no_runtime_errors(log):
    raw = log.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    contents = raw.decode(encoding, errors="replace").lower()
    assert "runtime error" not in contents, f"Runtime failure; inspect {log}"
    assert "unknown constant" not in contents, f"Constant expansion failure; inspect {log}"


def user_folder(identifier):
    path = ctypes.create_unicode_buffer(32768)
    result = ctypes.windll.shell32.SHGetFolderPathW(None, identifier, None, 0, path)
    assert result == 0, "Cannot resolve native Windows shortcut directory"
    return Path(path.value)


@pytest.fixture
def installer(pytestconfig, tmp_path):
    explicit = any("test_windows_installer" in str(arg) for arg in pytestconfig.args)
    if not explicit and not os.environ.get("DNAO_INSTALLER_EXE"):
        pytest.skip("Native installer acceptance was not requested")
    if sys.platform != "win32":
        pytest.fail("Installer acceptance requires native Windows, not Linux/WSL")
    if os.environ.get("DNAO_INSTALLER_DISPOSABLE_USER") != "1":
        pytest.fail("Use a disposable Windows user and set DNAO_INSTALLER_DISPOSABLE_USER=1")
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY, 0,
                           winreg.KEY_READ | winreg.KEY_WOW64_64KEY):
            pytest.fail("This Windows user already has DNAO installed; use a fresh disposable user")
    except FileNotFoundError:
        pass
    value = os.environ.get("DNAO_INSTALLER_EXE")
    if not value:
        pytest.fail("Set DNAO_INSTALLER_EXE to the compiled offline setup executable")
    executable = Path(value).resolve(strict=True)
    record = json.loads((executable.parent / "installer-build-info.json").read_text(encoding="utf-8"))
    for name, details in record["outputs"].items():
        path = executable.parent / name
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == details["sha256"], path

    directory = tmp_path / "installed application with spaces"
    calls = []

    def run(components=None, *, success=True, tasks=None, env=None):
        log = tmp_path / f"setup-{len(calls)}.log"
        args = [str(executable), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-",
                f"/DIR={directory}", f"/LOG={log}"]
        if components is not None:
            args.append("/COMPONENTS=" + ",".join(components))
        if tasks is not None:
            args.append("/TASKS=" + ",".join(tasks))
        result = subprocess.run(args, cwd=tmp_path, timeout=1800, env=env)
        calls.append(log)
        assert_no_runtime_errors(log)
        if success:
            assert result.returncode == 0, f"Inspect {log} (exit {result.returncode})"
        else:
            assert result.returncode != 0, f"Expected refusal; inspect {log}"
        return result

    def uninstall(*, success=True, env=None):
        executable = directory / "unins000.exe"
        log = tmp_path / f"uninstall-{len(calls)}.log"
        result = subprocess.run([str(executable), "/VERYSILENT", "/SUPPRESSMSGBOXES",
                                 "/NORESTART", f"/LOG={log}"], cwd=tmp_path, timeout=300, env=env)
        calls.append(log)
        assert_no_runtime_errors(log)
        if success:
            assert result.returncode == 0, f"Inspect {log}"
        else:
            assert result.returncode != 0, f"Expected refusal; inspect {log}"

    yield directory, record, run, uninstall
    if (directory / "unins000.exe").exists():
        uninstall()


def assert_payload(directory, record, components):
    for entry in record["input_files"]:
        path = directory / entry["destination"]
        if entry["component"] in components:
            assert path.is_file(), path
            with path.open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"], path
        else:
            assert not path.exists(), path


def test_native_profile_resolution_and_same_version_repair(installer):
    directory, record, run, uninstall = installer
    run(["desktop"])
    retained = directory / "retained project.sqlite3"
    retained.write_bytes(b"retain across same-version repair and uninstall")
    logs_before = set(directory.glob("unins*.dat"))
    assert logs_before == {directory / "unins000.dat"}
    previous_log_size = (directory / "unins000.dat").stat().st_size

    # Neither lifecycle may continue with a missing, relative or nonexistent profile.
    for profile in (None, "", "relative-profile", "C:relative-profile",
                    str(directory.parent / "absent profile")):
        env = os.environ.copy()
        env.pop("USERPROFILE", None)
        if profile is not None:
            env["USERPROFILE"] = profile
        run(["desktop"], success=False, env=env)
        uninstall(success=False, env=env)
        assert_payload(directory, record, {"desktop"})
        assert (directory / "unins000.dat").stat().st_size == previous_log_size

    # The same version repairs in place and appends to the existing uninstall log.
    run(["desktop"])
    assert set(directory.glob("unins*.dat")) == logs_before
    assert (directory / "unins000.dat").stat().st_size > previous_log_size
    assert_payload(directory, record, {"desktop"})
    uninstall()
    assert retained.read_bytes() == b"retain across same-version repair and uninstall"
    assert not (directory / "DNAO-Analysis.exe").exists()
    assert not (directory / "unins000.dat").exists()


def test_native_component_transitions_and_retention(installer):
    directory, record, run, uninstall = installer
    all_components = {"desktop", "sam", "sam\\model"}
    shortcuts = user_folder(2) / "ORBA"
    desktop_shortcut = user_folder(0x10) / "ORBA.lnk"

    # No explicit components: exercise the recommended fresh-install default.
    run(tasks=["startmenu", "desktopicon"])
    assert_payload(directory, record, all_components)
    assert (shortcuts / "ORBA.lnk").is_file()
    assert (shortcuts / "SAM Server (CPU).lnk").is_file()
    assert desktop_shortcut.is_file()
    retained = directory / "retained project.sqlite3"
    retained.write_bytes(b"disposable retention sentinel; real project usability is manual acceptance")
    stale = directory / "_internal/stale-from-previous-build.dll"
    stale.write_bytes(b"stale managed file")

    # Protect an explicitly started installed server without taking ownership.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with (directory.parent / "server.log").open("wb") as log:
        process = subprocess.Popen([
            str(directory / "server/dnao-sam-server.exe"), "--device", "cpu",
            "--model-checkpoint", str(directory.parent / "absent.pt"),
            "--model-config", "configs/absent.yaml", "--port", str(port),
        ], stdout=log, stderr=subprocess.STDOUT, cwd=directory.parent,
            creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            run(["desktop"], success=False)
            assert process.poll() is None, "Installer must not stop the external process"
            assert stale.exists(), "Refusal must precede managed-folder cleanup"
            uninstall(success=False)
            assert process.poll() is None
        finally:
            process.terminate()
            process.wait(timeout=30)

    run(["desktop"], tasks=["startmenu"])
    assert_payload(directory, record, {"desktop"})
    assert not stale.exists()
    assert not (shortcuts / "SAM Server (CPU).lnk").exists()
    assert not desktop_shortcut.exists()
    assert retained.exists()

    run(["sam", "sam\\model"])
    assert_payload(directory, record, {"sam", "sam\\model"})
    assert not (shortcuts / "ORBA.lnk").exists()
    assert (shortcuts / "SAM Server (CPU).lnk").exists()

    run(["sam"])
    assert_payload(directory, record, {"sam"})
    assert not (shortcuts / "SAM Server (CPU).lnk").exists()
    assert (shortcuts / "SAM Server instructions.lnk").exists()

    run(sorted(all_components))
    assert_payload(directory, record, all_components)
    uninstall()
    assert retained.exists()
    assert not (directory / "DNAO-Analysis.exe").exists()
    assert not (directory / "server/dnao-sam-server.exe").exists()
    assert not (directory / "dnao-installation.ini").exists()

    # Normal reinstall chooses an empty destination, while retained files remain.
    retained.unlink()
    run()
    assert_payload(directory, record, all_components)
