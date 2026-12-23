"""Opt-in installed native Linux SAM check. Never counted as GUI/deb acceptance."""
from __future__ import annotations

import base64
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import pytest


def fetch(url, payload=None):
    request = Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=300 if payload is not None else 3) as response:
        return json.load(response)


def test_installed_native_sam_defaults_real_inference_and_shutdown(tmp_path):
    executable = os.environ.get("DNAO_LINUX_SAM_EXECUTABLE")
    explicit = any("test_linux_bundles" in str(argument) for argument in sys.argv)
    if not executable and not explicit:
        pytest.skip("Installed native Linux SAM acceptance was not requested")
    if sys.platform != "linux" or "microsoft" in platform.release().lower() or "WSL_INTEROP" in os.environ:
        pytest.fail("This acceptance check requires non-WSL native Linux")
    release = platform.freedesktop_os_release()
    if (platform.machine() != "x86_64" or release.get("ID") != "ubuntu"
            or release.get("VERSION_ID") not in ("22.04", "24.04")):
        pytest.fail("This acceptance check targets Ubuntu 22.04/24.04 x86_64")
    for name in ("DNAO_LINUX_SAM_EXECUTABLE", "DNAO_LINUX_SAM_REQUEST", "DNAO_LINUX_SAM_DEVICE"):
        if not os.environ.get(name):
            pytest.fail(f"Required acceptance input: {name}")
    device = os.environ["DNAO_LINUX_SAM_DEVICE"]
    assert device in ("cpu", "cuda")
    executable = Path(executable).resolve(strict=True)
    payload = json.loads(Path(os.environ["DNAO_LINUX_SAM_REQUEST"]).read_text())
    assert payload["mode"] == "RGB"
    assert len(base64.b64decode(payload["rgb_base64"], validate=True)) == payload["width"] * payload["height"] * 3
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("PYTHON", "CONDA", "CUDA_", "_PYI_", "PYINSTALLER_"))
                   and key not in ("VIRTUAL_ENV", "LD_LIBRARY_PATH", "LD_LIBRARY_PATH_ORIG", "QT_PLUGIN_PATH", "QML2_IMPORT_PATH")}
    environment["PATH"] = "/usr/bin:/bin"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    work = tmp_path / "unrelated working directory with spaces"
    work.mkdir()
    log_path = tmp_path / "native-sam.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [str(executable), "--device", device, "--host", "127.0.0.1", "--port", str(port)],
            cwd=work, env=environment, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        url = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(f"Server exited {process.returncode}; inspect {log_path}")
                try:
                    health = fetch(url + "/health")
                    assert health["service"] == "dna-origami-analysis-sam"
                    assert health["model_loaded"] is True, f"{health}; inspect {log_path}"
                    break
                except (HTTPError, URLError, TimeoutError):
                    time.sleep(0.5)
            else:
                pytest.fail(f"Readiness exceeded 300 seconds; inspect {log_path}")
            result = fetch(url + "/segment", payload)
            assert result["masks"], "Known AFM fixture must produce real masks"
            assert all(len(mask["contour_points"]) >= 3 for mask in result["masks"])
        finally:
            # Retain the process capability; never kill by port/PID discovery.
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=1)
    print(f"Native {device} inference log: {log_path}")
