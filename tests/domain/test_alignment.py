import math
from dataclasses import replace

import pytest

from orba.domain.alignment import CandidateAlignment, RigidTransform, reference_frame_change, wrap_angle


@pytest.mark.parametrize("first_reflected", [False, True])
@pytest.mark.parametrize("second_reflected", [False, True])
def test_reflected_composition_and_inverse_against_independent_matrix(first_reflected, second_reflected):
    import numpy as np
    first = RigidTransform(37, 3.25, -8.5, first_reflected)
    second = RigidTransform(-83, -4.5, 2.75, second_reflected)
    def matrix(transform):
        angle = math.radians(transform.angle)
        rotation = np.array([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]])
        result = np.eye(3)
        result[:2, :2] = rotation @ np.diag([-1 if transform.reflected else 1, 1])
        result[:2, 2] = [transform.x, transform.y]
        return result
    point = np.array([21.5, -17.25, 1])
    expected = matrix(first) @ matrix(second) @ point
    assert first.compose(second).apply(tuple(point[:2])) == pytest.approx(expected[:2])
    assert first.inverse().apply(first.apply(tuple(point[:2]))) == pytest.approx(point[:2])
    assert matrix(first.inverse()) == pytest.approx(np.linalg.inv(matrix(first)))


def test_manual_mirror_preserves_angle_and_complete_pose_until_reset():
    automatic = CandidateAlignment("a", "job", (12.25, 37.5), 29, (2, -3), automatic_reflected=True)
    manual = automatic.corrected(17, reflected=False)
    assert manual.final_angle == 46
    assert not manual.final_reflected
    toggled = manual.corrected(manual.manual_correction, reflected=True)
    twice = toggled.corrected(toggled.manual_correction, reflected=False)
    assert twice.effective_transform == manual.effective_transform
    recalculated = replace(automatic, automatic_angle=-81, automatic_reflected=False).preserve_orientation(toggled)
    assert recalculated.final_angle == toggled.final_angle
    assert recalculated.final_reflected
    reset = recalculated.corrected(0, reset=True)
    assert reset.final_angle == -81 and not reset.final_reflected
    assert reset.manual_reflection_override is None and not reset.manual_override


def test_reflected_frame_transfers_manual_orientation_and_translation():
    previous = CandidateAlignment("a", "job", (7.5, 19), 38, (3, -2)).corrected(21)
    frame = RigidTransform(-17, 4, 6, True)
    target = frame.compose(previous.effective_transform)
    rebased = previous.reframe(frame)
    assert rebased.effective_transform.apply((1, 9)) == pytest.approx(target.apply((1, 9)))
    estimate = CandidateAlignment("a", "job", previous.center, -9, automatic_reflected=False)
    retained = estimate.preserve_orientation(previous, frame)
    assert retained.final_angle == target.angle
    assert retained.final_reflected == target.reflected


def test_rigid_composition_inverse_and_clockwise_convention():
    first, second = RigidTransform(67, 4, -2), RigidTransform(-38, -7, 9)
    point = (11., -6.)
    assert first.compose(second).apply(point) == pytest.approx(first.apply(second.apply(point)))
    assert first.inverse().apply(first.apply(point)) == pytest.approx(point)
    assert RigidTransform(90).apply((1, 0)) == pytest.approx((0, 1))
    c, s = math.cos(math.radians(first.angle)), math.sin(math.radians(first.angle))
    assert c * c + s * s == pytest.approx(1)
    assert wrap_angle(540) == -180
    with pytest.raises(ValueError):
        RigidTransform(float("nan"))


def test_recalculation_and_reference_transfer_preserve_manual_intent():
    old = CandidateAlignment("a", "job", (21, 33), 40, (3, 7)).corrected(90)
    new = replace(old, automatic_angle=-12, manual_correction=0, manual_override=False)
    assert new.preserve_orientation(old).final_angle == pytest.approx(old.final_angle)
    bridge = CandidateAlignment("ref", "job", (100, 200), 22, (4, 9)).corrected(13)
    frame = reference_frame_change(bridge, -45)
    assert frame.compose(bridge.effective_transform).apply(bridge.center) == pytest.approx((0, 0))
    assert frame.compose(bridge.effective_transform).angle == pytest.approx(-45)
    transferred = new.preserve_orientation(old, frame)
    assert transferred.final_angle == pytest.approx(wrap_angle(old.final_angle + frame.angle))
    rebased = old.reframe(frame)
    assert rebased.effective_transform.apply((7, 9)) == pytest.approx(frame.compose(old.effective_transform).apply((7, 9)))
    assert rebased.manual_correction == old.manual_correction
    for _ in range(20):
        rebased = rebased.reframe(frame).reframe(frame.inverse())
    assert rebased.final_angle == pytest.approx(old.reframe(frame).final_angle)
    assert rebased.translation == pytest.approx(old.reframe(frame).translation)
    assert not old.corrected(0, reset=True).manual_override


@pytest.mark.parametrize("angle", [30, 45, 60, 90])
@pytest.mark.parametrize("reflected", [False, True])
def test_display_mirror_is_left_reflection_about_translated_center(angle, reflected):
    import numpy as np
    row = CandidateAlignment('a', 'job', (17.25, -9.5), angle-13, (3.5, -7.25),
                             automatic_reflected=reflected).corrected(13)
    mirrored = row.mirrored()
    theta = math.radians(angle)
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    linear = rotation @ np.diag([-1 if reflected else 1, 1])
    center, translation = np.array(row.center), np.array(row.translation)
    for point in ((17.25, -9.5), (8, 5), (29, -3)):
        old = linear @ (np.array(point)-center) + translation
        expected = translation + np.diag([-1, 1]) @ (old-translation)
        assert mirrored.effective_transform.apply(point) == pytest.approx(expected)
        assert mirrored.mirrored().effective_transform.apply(point) == pytest.approx(old)
    assert mirrored.effective_transform.apply(row.center) == pytest.approx(row.translation)
    assert mirrored.translation == row.translation
    rotated = mirrored.corrected(mirrored.manual_correction+90)
    assert rotated.final_angle == wrap_angle(mirrored.final_angle+90)
    assert rotated.final_reflected == mirrored.final_reflected
    estimate = replace(row, automatic_angle=-73, automatic_reflected=not reflected)
    retained = estimate.preserve_orientation(mirrored)
    assert retained.final_angle == mirrored.final_angle
    assert retained.final_reflected == mirrored.final_reflected
    reset = mirrored.corrected(0, reset=True)
    assert reset.final_angle == row.automatic_angle and reset.final_reflected == row.automatic_reflected
