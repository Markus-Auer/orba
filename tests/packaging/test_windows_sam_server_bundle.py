"""Opt-in native real-model acceptance; see packaging/windows/README.md.

Ordinary source-suite collection skips this hardware/artifact suite. Selecting
this file/directory explicitly requires all acceptance inputs and native Windows.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import pytest


@pytest.fixture(scope="module")
def acceptance(pytestconfig):
    explicit = any(
        "tests/packaging" in str(arg).replace("\\", "/")
        or "test_windows_sam_server_bundle" in str(arg)
        for arg in pytestconfig.args
    )
    if not explicit and not os.environ.get("DNAO_SAM_SERVER_EXE"):
        pytest.skip("Native SAM artifact acceptance was not requested")
    if sys.platform != "win32":
        pytest.fail("Artifact acceptance requires native Windows, not Linux/WSL")
    values = {}
    for name in ("DNAO_SAM_SERVER_EXE", "DNAO_SAM_CHECKPOINT", "DNAO_SAM_CONFIG",
                 "DNAO_SAM_REQUEST_JSON", "DNAO_SAM_DEVICE"):
        value = os.environ.get(name)
        if not value:
            pytest.fail(f"Required acceptance input: {name}")
        values[name] = value
    for name in ("DNAO_SAM_SERVER_EXE", "DNAO_SAM_CHECKPOINT", "DNAO_SAM_REQUEST_JSON"):
        path = Path(values[name]).resolve()
        if not path.is_file():
            pytest.fail(f"Missing acceptance input {name}: {path}")
        values[name] = path
    if values["DNAO_SAM_DEVICE"] not in ("cpu", "cuda"):
        pytest.fail("DNAO_SAM_DEVICE must explicitly select cpu or cuda")
    request = json.loads(values["DNAO_SAM_REQUEST_JSON"].read_text(encoding="utf-8"))
    assert request["mode"] == "RGB"
    assert len(base64.b64decode(request["rgb_base64"], validate=True)) == request["width"] * request["height"] * 3
    values["request"] = request
    return values


def build_helper():
    path = Path(__file__).resolve().parents[2] / "packaging/windows/sam_server_build.py"
    spec = importlib.util.spec_from_file_location("sam_server_build_acceptance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fetch(url, payload=None):
    request = Request(
        url, data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=300 if payload is not None else 3) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


@contextmanager
def running_server(executable, args, work, *, name):
    work.mkdir(parents=True, exist_ok=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log_path = work / f"{name}.log"
    # Remove development-environment paths. The frozen executable supplies its
    # own runtime; do not let acceptance borrow DLLs or Python from this venv.
    environment = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("PYTHON", "CONDA", "CUDA_PATH"))
        and key.upper() != "VIRTUAL_ENV"
    }
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    environment["PATH"] = os.pathsep.join([str(Path(system_root) / "System32"), system_root])
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [str(executable), *args, "--host", "127.0.0.1", "--port", str(port)],
            cwd=work, env=environment, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        url = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(f"Server exited {process.returncode}; inspect {log_path}")
                try:
                    status, health = fetch(url + "/health")
                    assert status == 200
                    break
                except (URLError, TimeoutError):
                    time.sleep(0.5)
            else:
                pytest.fail(f"Server readiness exceeded 300 seconds; inspect {log_path}")
            yield url, health
        finally:
            # Control only the child retained by this test, never a PID/port lookup.
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=1)


def model_args(acceptance):
    return ["--model-checkpoint", str(acceptance["DNAO_SAM_CHECKPOINT"]),
            "--model-config", acceptance["DNAO_SAM_CONFIG"],
            "--device", acceptance["DNAO_SAM_DEVICE"]]


def assert_inference(url, health, payload):
    assert health["service"] == "dna-origami-analysis-sam"
    assert health["api_version"] == 1
    assert health["available"] is True and health["model_loaded"] is True
    assert health["model_name"].startswith("sam2:")
    status, response = fetch(url + "/segment", payload)
    assert status == 200, response
    assert response["model_name"] == health["model_name"]
    assert response["metadata"] == {"width": payload["width"], "height": payload["height"]}
    assert response["masks"], "Use an AFM acceptance sample known to produce real masks"
    for mask in response["masks"]:
        assert mask["area_px"] > 0
        assert isinstance(mask["confidence"], (int, float))
        points = mask["contour_points"]
        assert len(points) >= 3
        assert all(len(point) == 2 and 0 <= point[0] < payload["width"]
                   and 0 <= point[1] < payload["height"] for point in points)


def test_frozen_help_and_collection(acceptance, tmp_path):
    executable = acceptance["DNAO_SAM_SERVER_EXE"]
    result = subprocess.run([str(executable), "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "--model-checkpoint" in result.stdout
    audit = build_helper().audit_bundle(executable.parent)
    assert audit["bundle_bytes"] > 0


def test_real_inference_from_unrelated_cwd(acceptance, tmp_path):
    with running_server(acceptance["DNAO_SAM_SERVER_EXE"], model_args(acceptance), tmp_path, name="real") as (url, health):
        assert_inference(url, health, acceptance["request"])


def test_relocated_bundle_and_optional_model_defaults(acceptance, tmp_path):
    directory = tmp_path / "relocated server with spaces"
    shutil.copytree(acceptance["DNAO_SAM_SERVER_EXE"].parent, directory)
    executable = directory / "dnao-sam-server.exe"
    with running_server(executable, model_args(acceptance), tmp_path / "other cwd", name="relocated") as (url, health):
        assert_inference(url, health, acceptance["request"])
    if (directory / "models/defaults.json").is_file():
        with running_server(executable, ["--device", acceptance["DNAO_SAM_DEVICE"]], tmp_path / "other cwd", name="defaults") as (url, health):
            assert_inference(url, health, acceptance["request"])


@pytest.mark.parametrize("invalid_resource", ["checkpoint", "config"])
def test_invalid_resources_remain_unavailable(acceptance, tmp_path, invalid_resource):
    args = model_args(acceptance)
    flag = "--model-checkpoint" if invalid_resource == "checkpoint" else "--model-config"
    args[args.index(flag) + 1] = str(tmp_path / "absent.pt") if invalid_resource == "checkpoint" else "configs/absent.yaml"
    with running_server(acceptance["DNAO_SAM_SERVER_EXE"], args, tmp_path, name=invalid_resource) as (url, health):
        assert health["service"] == "dna-origami-analysis-sam"
        assert health["api_version"] == 1
        assert health["available"] is False and health["model_loaded"] is False
        assert health["detail"] and health["model_name"] == "unavailable"
        status, response = fetch(url + "/segment", acceptance["request"])
        assert status == 503 and response["detail"]
