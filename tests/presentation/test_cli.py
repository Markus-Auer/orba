from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from PIL import Image
import pytest

from orba.application.sam_ports import SamMaskCandidate, SamSegmentationResponse, SamServerHealth
from orba.presentation.cli import main


def test_cli_init_register_segment_and_show(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / ".dnao" / "analysis.sqlite3"
    artifact_root = tmp_path / ".dnao" / "artifacts"
    image_path = tmp_path / "sample.png"
    Image.new("L", (40, 30), color=128).save(image_path)

    assert main(["--db-path", str(db_path), "--artifact-root", str(artifact_root), "init"]) == 0
    assert db_path.exists()

    assert main(["--db-path", str(db_path), "images", "register", str(image_path)]) == 0
    register_output = capsys.readouterr().out
    image_id = _extract_value(register_output, "Registered image")

    assert main(["--db-path", str(db_path), "images", "list"]) == 0
    assert image_id in capsys.readouterr().out

    assert main(
        [
            "--db-path",
            str(db_path),
            "--artifact-root",
            str(artifact_root),
            "segment",
            "run",
            image_id,
            "--strategy",
            "mock",
            "--sam-roi-mode",
            "full_image",
            "--visualize",
        ]
    ) == 0
    run_output = capsys.readouterr().out
    job_id = _extract_value(run_output, "Segmentation job")
    visualization_path = _extract_value(run_output, "Visualization")
    assert Path(visualization_path).exists()

    assert main(["--db-path", str(db_path), "segment", "show", job_id]) == 0
    show_output = capsys.readouterr().out
    assert "Status: completed" in show_output
    assert "Strategy: mock" in show_output
    assert "Candidates: 2" in show_output
    assert visualization_path in show_output


def test_cli_sam_segment_uses_gateway_and_persists_candidates(tmp_path: Path, capsys, monkeypatch) -> None:
    db_path = tmp_path / ".dnao" / "analysis.sqlite3"
    image_path = tmp_path / "sample.png"
    Image.new("L", (40, 30), color=128).save(image_path)
    monkeypatch.setattr("orba.presentation.cli.HttpSamGateway", lambda *args, **kwargs: FixedSamGateway())

    assert main(["--db-path", str(db_path), "init"]) == 0
    assert main(["--db-path", str(db_path), "images", "register", str(image_path)]) == 0
    image_id = _extract_value(capsys.readouterr().out, "Registered image")

    assert main(["--db-path", str(db_path), "segment", "run", image_id, "--strategy", "sam"]) == 0
    run_output = capsys.readouterr().out

    assert "Strategy: sam" in run_output
    assert "Candidates: 1" in run_output


def test_cli_sam_segment_can_disable_nms(tmp_path: Path, capsys, monkeypatch) -> None:
    db_path = tmp_path / ".dnao" / "analysis.sqlite3"
    image_path = tmp_path / "sample.png"
    Image.new("L", (40, 30), color=128).save(image_path)
    monkeypatch.setattr("orba.presentation.cli.HttpSamGateway", lambda *args, **kwargs: FixedSamGateway())

    assert main(["--db-path", str(db_path), "init"]) == 0
    assert main(["--db-path", str(db_path), "images", "register", str(image_path)]) == 0
    image_id = _extract_value(capsys.readouterr().out, "Registered image")

    assert main(
        [
            "--db-path",
            str(db_path),
            "segment",
            "run",
            image_id,
            "--strategy",
            "sam",
            "--disable-nms",
            "--nms-iou-threshold",
            "0.3",
            "--nms-mode",
            "bbox",
        ]
    ) == 0
    run_output = capsys.readouterr().out

    assert "Strategy: sam" in run_output
    assert "Candidates: 2" in run_output


@pytest.mark.parametrize(
    ("override", "maximum", "expected_minimum", "expected_areas"),
    [
        (None, None, 105, [105.0, 106.0]),
        (0.0, None, 0.0, [104.0, 105.0, 106.0]),
        (1.0, None, 1.0, [104.0, 105.0, 106.0]),
        (106.0, None, 106.0, [106.0]),
        (None, 105.0, 105, [105.0]),
        (None, 104.0, 105, []),
    ],
)
def test_cli_sam_persists_effective_minimum_for_cropped_scan(
    tmp_path: Path, capsys, monkeypatch, override, maximum, expected_minimum, expected_areas,
) -> None:
    db_path = tmp_path / "analysis.sqlite3"
    image_path = tmp_path / "afm-export.png"
    export = Image.new("RGBA", (640, 600))
    export.paste((128, 128, 128, 255), (16, 24, 528, 536))
    export.paste((255, 255, 0, 255), (560, 24, 568, 536))
    export.save(image_path)

    class CroppedScanGateway:
        def segment(self, prepared_input, *, points_per_side):
            assert prepared_input.prepared_width_px == 512
            assert prepared_input.prepared_height_px == 512
            return SamSegmentationResponse(
                model_name="test-sam",
                metadata={"points_per_side": points_per_side},
                masks=[
                    SamMaskCandidate(
                        contour_points=((x, 10), (x + 12, 10), (x + 12, 22), (x, 22)),
                        confidence=0.9,
                        area_px=area,
                    )
                    for x, area in [(10, 104.0), (40, 105.0), (70, 106.0)]
                ],
            )

    monkeypatch.setattr(
        "orba.presentation.cli.HttpSamGateway",
        lambda *_args: CroppedScanGateway(),
    )
    storage = ["--db-path", str(db_path)]
    assert main([*storage, "init"]) == 0
    assert main([*storage, "images", "register", str(image_path)]) == 0
    image_id = _extract_value(capsys.readouterr().out, "Registered image")
    command = [*storage, "segment", "run", image_id, "--strategy", "sam"]
    if override is not None:
        command.extend(["--min-area-px", str(override)])
    if maximum is not None:
        command.extend(["--max-area-px", str(maximum)])
    assert main(command) == 0
    job_id = _extract_value(capsys.readouterr().out, "Segmentation job")

    with sqlite3.connect(db_path) as connection:
        settings_json, = connection.execute(
            "SELECT settings_json FROM segmentation_jobs WHERE job_id = ?", (job_id,),
        ).fetchone()
        stored_areas = connection.execute(
            "SELECT area_px FROM segmentation_candidates WHERE job_id = ? ORDER BY area_px",
            (job_id,),
        ).fetchall()

    settings = json.loads(settings_json)
    assert settings["preprocessing_result"]["roi"] == {
        "x": 16, "y": 24, "width": 512, "height": 512,
    }
    assert settings["filtering"]["min_area_px"] == override
    assert settings["filtering"]["max_area_px"] == maximum
    assert settings["filtering_result"] == {
        "min_area_px": expected_minimum,
        "min_area_mode": "automatic" if override is None else "explicit",
        "automatic_min_area_fraction": 0.0004 if override is None else None,
    }
    assert [area for (area,) in stored_areas] == expected_areas


@pytest.mark.parametrize("image_mode", ["RGB", "RGBA"])
def test_cli_opaque_color_requires_explicit_full_image_and_records_settings(
    tmp_path: Path, capsys, monkeypatch, image_mode: str,
) -> None:
    db_path = tmp_path / "analysis.sqlite3"
    image_path = tmp_path / "color.png"
    source = Image.new("RGB", (40, 30))
    source.putdata([(0, 0, 0), (255, 0, 0), (0, 255, 0), (255, 255, 255)] * 300)
    source.convert(image_mode).save(image_path)
    original_bytes = image_path.read_bytes()
    prepared_inputs = []

    class RecordingGateway(FixedSamGateway):
        def segment(self, prepared_input, *, points_per_side):
            prepared_inputs.append(prepared_input)
            return super().segment(prepared_input, points_per_side=points_per_side)

    monkeypatch.setattr(
        "orba.presentation.cli.HttpSamGateway",
        lambda *_args: RecordingGateway(),
    )
    storage = ["--db-path", str(db_path)]
    assert main([*storage, "init"]) == 0
    assert main([*storage, "images", "register", str(image_path)]) == 0
    image_id = _extract_value(capsys.readouterr().out, "Registered image")
    command = [*storage, "segment", "run", image_id, "--strategy", "sam"]

    assert main(command) == 1
    failed_output = capsys.readouterr().out
    assert "opaque color" in failed_output
    assert "--sam-roi-mode full_image" in failed_output
    assert prepared_inputs == []

    assert main([*command, "--sam-roi-mode", "full_image"]) == 0
    job_id = _extract_value(capsys.readouterr().out, "Segmentation job")
    assert len(prepared_inputs) == 1
    expected_rgb = bytes([0] * 3 + [76] * 3 + [150] * 3 + [255] * 3) * 300
    assert prepared_inputs[0].rgb_bytes == expected_rgb
    with sqlite3.connect(db_path) as connection:
        settings_json = connection.execute(
            "SELECT settings_json FROM segmentation_jobs WHERE job_id = ?", (job_id,),
        ).fetchone()[0]
    settings = json.loads(settings_json)
    assert settings["preprocessing"]["roi_mode"] == "full_image"
    assert settings["preprocessing_result"]["source_mode"] == image_mode
    assert settings["preprocessing_result"]["roi"] == {"x": 0, "y": 0, "width": 40, "height": 30}
    assert image_path.read_bytes() == original_bytes


def test_cli_rejects_unknown_roi_mode_before_execution() -> None:
    with pytest.raises(SystemExit) as caught:
        main(["segment", "run", "image-1", "--sam-roi-mode", "unknown"])
    assert caught.value.code == 2


def test_cli_sam_health_reports_gateway_status(capsys, monkeypatch) -> None:
    monkeypatch.setattr("orba.presentation.cli.HttpSamGateway", lambda *args, **kwargs: FixedSamGateway())

    assert main(["sam", "health", "--sam-server-url", "http://sam.test"]) == 0

    output = capsys.readouterr().out
    assert "Reachable: True" in output
    assert "Compatible: True" in output
    assert "Model loaded: True" in output
    assert "Usable: True" in output
    assert "Model: test-sam" in output


def test_cli_init_works_outside_project_directory(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / ".dnao" / "analysis.sqlite3"
    outside_directory = tmp_path / "outside"
    outside_directory.mkdir()
    monkeypatch.chdir(outside_directory)

    assert main(["--db-path", str(db_path), "init"]) == 0
    assert db_path.exists()


def test_cli_init_defaults_to_managed_user_directory(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert main(["init"]) == 0

    assert (tmp_path / "user-data" / "DNAO-Analysis" / "analysis.sqlite3").is_file()
    assert (tmp_path / "user-data" / "DNAO-Analysis" / "artifacts").is_dir()


def _extract_value(output: str, label: str) -> str:
    prefix = f"{label}: "
    for line in output.splitlines():
        if line.startswith(prefix):
            return line.removeprefix(prefix)
    raise AssertionError(f"Could not find {label!r} in output:\n{output}")


class FixedSamGateway:
    def segment(self, prepared_input, *, points_per_side):
        return SamSegmentationResponse(
            model_name="test-sam",
            metadata={"points_per_side": points_per_side},
            masks=[
                SamMaskCandidate(
                    contour_points=((2, 2), (20, 2), (20, 15), (2, 15)),
                    confidence=0.9,
                    area_px=234.0,
                ),
                SamMaskCandidate(
                    contour_points=((3, 3), (21, 3), (21, 16), (3, 16)),
                    confidence=0.8,
                    area_px=234.0,
                )
            ],
        )

    def health(self):
        return SamServerHealth(
            reachable=True,
            compatible=True,
            model_loaded=True,
            usable=True,
            model_name="test-sam",
            detail="ok",
        )
