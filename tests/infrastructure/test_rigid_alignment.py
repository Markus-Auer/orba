from dataclasses import replace
from hashlib import sha256

import cv2
import numpy as np
import pytest
from PIL import Image

from orba.application.alignment_ports import AlignmentSettings, CancellationToken, AlignmentSourceError
from orba.domain.images import RegisteredImage
from orba.infrastructure.candidate_crops import SourcePixels, load_source, prepare_crop
from orba.infrastructure.rigid_alignment import masked_ncc, masked_ncc_surface, register_pair, render_thumbnail


def test_fft_masked_ncc_matches_direct_overlap():
    rng = np.random.default_rng(42)
    r, m = rng.normal(size=(2, 24, 24)).astype(np.float32)
    rm, mm = (rng.random((2, 24, 24)) > .3).astype(np.float32)
    surface, valid = masked_ncc_surface(r, m, rm, mm, 2)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            moved = cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (24, 24))
            moved_mask = cv2.warpAffine(mm, np.float32([[1, 0, dx], [0, 1, dy]]), (24, 24))
            assert valid[dy + 2, dx + 2]
            assert surface[dy + 2, dx + 2] == pytest.approx(masked_ncc(r, moved, rm, moved_mask), abs=1e-6)


@pytest.mark.parametrize("mode", ["L", "I;16", "I", "F", "RGB", "P", "RGBA"])
def test_native_decoding_and_changed_source(tmp_path, mode):
    path = tmp_path / ("source.tif" if mode in {"F", "I;16", "I"} else "source.png")
    values = np.linspace(-.5, 3, 400).reshape(20, 20).astype(np.float32)
    image = Image.fromarray(values if mode == "F" else (values * 1000).astype(np.uint16))
    if mode == "I":
        integer_values = np.arange(400, dtype=np.int32).reshape(20, 20) + 1_000_000_000
        image = Image.fromarray(integer_values)
    elif mode not in {"F", "I;16"}:
        image = image.convert(mode)
    image.save(path)
    registered = RegisteredImage.create(original_path=str(path), display_name="test", content_sha256=sha256(path.read_bytes()).hexdigest(),
                                        file_size_bytes=path.stat().st_size, width_px=20, height_px=20, image_format=path.suffix)
    source = load_source(registered, CancellationToken())
    if mode == "F":
        assert np.array_equal(source.values[..., 0], values)
    if mode == "I;16":
        assert source.values.max() > 255
    if mode == "I":
        assert np.array_equal(source.values[..., 0], integer_values)
    assert source.display.shape == (20, 20, 3)
    path.write_bytes(b"changed")
    with pytest.raises(AlignmentSourceError, match="changed"):
        load_source(registered, CancellationToken())


@pytest.mark.parametrize("orientation", [1, 3, 6])
def test_tiff_orientation_matches_existing_pillow_coordinates_or_rejects_dimensions(tmp_path, orientation):
    path = tmp_path / "oriented.tif"
    values = np.arange(16 * 12, dtype=np.uint8).reshape(12, 16)
    Image.fromarray(values).save(path, tiffinfo={274: orientation})
    registered = RegisteredImage.create(original_path=str(path), display_name="oriented", content_sha256=sha256(path.read_bytes()).hexdigest(),
                                        file_size_bytes=path.stat().st_size, width_px=16, height_px=12, image_format="tif")
    with Image.open(path) as image:
        image.load()
        decoded_size = image.size
        expected = np.array(image) if decoded_size == (16, 12) else None
    if decoded_size != (16, 12):
        with pytest.raises(AlignmentSourceError, match="dimensions"):
            load_source(registered, CancellationToken())
    else:
        source = load_source(registered, CancellationToken())
        assert np.array_equal(source.values[..., 0], expected)


def test_nonfinite_tiff_samples_remain_excluded_from_scoring(tmp_path):
    path = tmp_path / "nonfinite.tif"
    values = np.arange(400, dtype=np.float32).reshape(20, 20)
    values[0, :3] = (np.nan, np.inf, -np.inf)
    Image.fromarray(values).save(path)
    original = path.read_bytes()
    registered = RegisteredImage.create(original_path=str(path), display_name="nonfinite", content_sha256=sha256(original).hexdigest(),
                                        file_size_bytes=len(original), width_px=20, height_px=20, image_format="tif")
    source = load_source(registered, CancellationToken())
    assert not source.valid[0, :3].any()
    assert np.isfinite(source.values).all()
    assert path.read_bytes() == original


def pair(angle=180, *, symmetric=False, spots=True):
    rng = np.random.default_rng(7)
    base = np.full((80, 80), 5, np.float32)
    mask = np.zeros((80, 80), np.uint8)
    contour = ((16, 28), (63, 28), (63, 51), (16, 51))
    cv2.fillPoly(mask, [np.array(contour)], 1)
    if symmetric:
        base[mask > 0] = 40
    else:
        texture = cv2.GaussianBlur(rng.normal(0, 8, (80, 80)).astype(np.float32), (0, 0), 1)
        base[mask > 0] = (40 + texture)[mask > 0]
        base[31:43, 23:34] += 12
    if spots:
        cv2.circle(base, (25, 37), 2, 110, -1)
    transform = cv2.getRotationMatrix2D((39.5, 39.5), -angle, 1)
    moving = cv2.warpAffine(base, transform, (80, 80), borderValue=5)
    rotated = cv2.transform(np.array([contour], np.float32), transform)[0].round().astype(int)
    def source(values):
        return SourcePixels(values[..., None], np.ones((80, 80), bool), np.repeat(np.clip(values, 0, 255).astype(np.uint8)[..., None], 3, axis=2))
    settings = AlignmentSettings()
    return (prepare_crop(source(base), "r", contour, (), None, settings),
            prepare_crop(source(moving), "m", rotated, (), None, settings))


@pytest.mark.parametrize("angle", [0, 37, 90, 180, -73])
def test_combined_recovers_orientations_and_preserves_geometry(angle):
    reference, moving = pair(angle)
    before = moving.mask.copy()
    result = register_pair(reference, 0, moving, "job", AlignmentSettings(), CancellationToken())
    error = abs((result.final_angle + angle + 180) % 360 - 180)
    assert error <= 2.5, (result, error)
    assert np.array_equal(before, moving.mask)
    preview = render_thumbnail(moving, result, 100)
    assert len(preview.rgba) == 192 * 192 * 4


def test_symmetry_and_ablation_profiles():
    reference, moving = pair(180, symmetric=True, spots=False)
    result = register_pair(reference, 0, moving, "j", AlignmentSettings(), CancellationToken())
    assert result.quality == "ambiguous"
    assert result.texture_score is None
    reference, moving = pair(180)
    profiles = [AlignmentSettings.preset(p) for p in ("geometry", "texture", "combined")]
    results = [register_pair(reference, 0, moving, "j", p, CancellationToken()) for p in profiles]
    assert results[0].quality == "ambiguous"
    assert abs(abs(results[1].final_angle) - 180) < 2
    assert abs(abs(results[2].final_angle) - 180) < 2
    assert profiles[1].texture_bright_region_weight == profiles[2].texture_bright_region_weight
    with pytest.raises(ValueError):
        AlignmentSettings(bright_weight=1)


@pytest.mark.parametrize("perturbation", ["missing_spot", "extra_spot", "strong_spot", "noise", "partial_mask"])
def test_texture_orientation_survives_variable_features_and_damage(perturbation):
    reference, moving = pair(180)
    if perturbation == "missing_spot":
        moving = replace(moving, bright=np.zeros_like(moving.bright))
    elif perturbation == "extra_spot":
        bright = moving.bright.copy()
        bright[15:18, 15:18] += 1
        moving = replace(moving, bright=bright)
    elif perturbation == "strong_spot":
        bright = np.zeros_like(moving.bright)
        bright[15:19, 15:19] = 1000
        moving = replace(moving, bright=bright)
    elif perturbation == "noise":
        moving = replace(moving, texture=moving.texture + np.random.default_rng(42).normal(0, .2, moving.texture.shape).astype(np.float32))
    else:
        mask = moving.mask.copy()
        ys, xs = np.nonzero(mask)
        mask[:, :xs.min() + 4] = False
        moving = replace(moving, mask=mask, texture_support=moving.texture_support * mask)
    result = register_pair(reference, 0, moving, "j", AlignmentSettings(), CancellationToken())
    assert abs(abs(result.final_angle) - 180) < 3, result


def test_neighbor_boundary_roi_and_invalid_samples_are_separate_from_geometry():
    values = np.ones((50, 60, 1), np.float32) * 40
    valid = np.ones((50, 60), bool)
    valid[5, 5] = False
    source = SourcePixels(values, valid, np.ones((50, 60, 3), np.uint8) * 80)
    crop = prepare_crop(source, "a", ((0, 0), (25, 0), (25, 20), (0, 20)),
                        (((18, 5), (35, 5), (35, 25), (18, 25)),), (0, 0, 60, 50), AlignmentSettings())
    assert crop.mask[10, 22]
    assert not crop.valid[10, 22]
    assert not crop.valid[5, 5]
    assert any("boundary" in reason for reason in crop.reasons)
    with pytest.raises(ValueError, match="area"):
        prepare_crop(source, "bad", ((1, 1), (2, 2), (3, 3)), (), None, AlignmentSettings())


def test_rgb_channels_register_and_bright_detection_is_profile_independent():
    ref, moving = pair(180)
    ref = replace(ref, texture=np.repeat(ref.texture, 3, axis=2))
    moving = replace(moving, texture=np.repeat(moving.texture, 3, axis=2))
    result = register_pair(ref, 0, moving, "j", AlignmentSettings(), CancellationToken())
    assert abs(abs(result.final_angle) - 180) < 2
    values = np.random.default_rng(73).normal(40, 3, (70, 90, 3)).astype(np.float32)
    values[20:25, 20:25] = 250
    source = SourcePixels(values, np.ones((70, 90), bool), values.astype(np.uint8))
    contour = ((10, 10), (70, 10), (70, 55), (10, 55))
    without = prepare_crop(source, "a", contour, (), None, AlignmentSettings.preset("texture"))
    with_bright = prepare_crop(source, "a", contour, (), None, AlignmentSettings.preset("combined"))
    assert np.array_equal(without.texture, with_bright.texture)
    assert np.array_equal(without.texture_support, with_bright.texture_support)
    assert np.array_equal(without.bright, with_bright.bright)


@pytest.mark.parametrize('angle', [30, 45, 60, 90])
def test_display_mirror_keeps_aligned_rectangle_horizontal_and_swaps_features(angle):
    from orba.domain.alignment import CandidateAlignment
    _, crop = pair(angle)
    row = CandidateAlignment('m', 'job', crop.center, -angle, (3, -2))
    before = render_thumbnail(crop, row, 128, size=128)
    after = render_thumbnail(crop, row.mirrored(), 128, size=128)
    images = [np.frombuffer(buffer.rgba, np.uint8).reshape(128, 128, 4) for buffer in (before, after)]
    for pixels in images:
        ys, xs = np.nonzero(pixels[..., 3] > 128)
        assert xs.max()-xs.min() > 1.7*(ys.max()-ys.min())
    # Image moments are an independent oracle for horizontal reflection about t.
    yy, xx = np.indices((128, 128))
    centers = []
    for pixels in images:
        weights = pixels[..., 0].astype(float)*pixels[..., 3]
        centers.append(((weights*xx).sum()/weights.sum(), (weights*yy).sum()/weights.sum()))
    assert centers[1][0] == pytest.approx(2*(63.5+3)-centers[0][0], abs=.25)
    assert centers[1][1] == pytest.approx(centers[0][1], abs=.25)
    assert render_thumbnail(crop, row.mirrored().mirrored(), 128, size=128) == before
