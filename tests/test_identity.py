"""The likeness gate must notice another man, and must not mind a different photograph."""

import json

import numpy as np
import pytest

from gaussian_head_actor.raw import identity
from gaussian_head_actor.volumetric.train.data import SplitSpec

CUTS = [(k, a, b) for k, (a, b) in enumerate(SplitSpec().segments, 1)]


def _face():
    """Landmarks of a plain frontal face in a 720 px picture."""
    angle = np.linspace(0, 2 * np.pi, 468, endpoint=False)
    xy = np.zeros((478, 2))
    xy[:468] = np.column_stack((360 + 140 * np.cos(angle), 360 + 190 * np.sin(angle)))
    places = {
        33: (265, 300), 133: (325, 300), 145: (295, 310), 159: (295, 292), 70: (255, 275),
        107: (330, 272), 105: (290, 262), 263: (455, 300), 362: (395, 300), 374: (425, 310),
        386: (425, 292), 300: (465, 275), 336: (390, 272), 334: (430, 262), 61: (310, 440),
        291: (410, 440), 0: (360, 425), 17: (360, 458), 37: (345, 426), 267: (375, 426),
        84: (345, 456), 314: (375, 456), 98: (340, 390), 327: (380, 390), 2: (360, 398),
        4: (360, 380), 48: (335, 380), 278: (385, 380), 1: (360, 384), 13: (360, 441),
        14: (360, 442), 172: (262, 480), 397: (458, 480), 152: (360, 548), 168: (360, 300),
        129: (330, 384), 358: (390, 384),
    }  # fmt: skip
    for k, point in places.items():
        xy[k] = point
    return xy


def _photograph(xy, seed=0):
    rng = np.random.default_rng(seed)
    image = np.full((720, 720, 3), 40.0)
    y, x = np.mgrid[:720, :720]
    image[((x - 360) / 140) ** 2 + ((y - 360) / 190) ** 2 < 1] = (190, 150, 130)
    image[(x - 440) ** 2 + (y - 350) ** 2 < 9] = (60, 45, 40)  # a mole
    return np.uint8(np.clip(image + rng.normal(0, 3, image.shape), 0, 255))


def test_drift_reports_the_offset_of_each_take_on_calm_frames_only():
    basis = np.zeros((383, 40, 3))
    basis[0, :, 1] = 1.0
    calm = np.zeros(1152, bool)
    codes = np.zeros((1152, 383))
    codes[:, 0] = 50.0  # acting frames are not measured
    for take, a, _ in CUTS:
        calm[a : a + 10] = True
        codes[a : a + 10, 0] = 0.1 * take
    drift = identity.resting_drift(codes, calm, basis, CUTS)
    assert [t["frames"] for t in drift] == [10] * 5
    np.testing.assert_allclose([t["mean_mm"] for t in drift], [0.1, 0.2, 0.3, 0.4, 0.5])


def test_a_shorter_wider_jaw_is_found_at_any_size_and_place():
    photo = np.stack([_face()] * 9)
    same = identity.shape_errors(1.3 * photo + 40, photo)
    np.testing.assert_allclose(list(same.values()), 0, atol=1e-9)
    other = photo.copy()
    other[:, 172, 0] -= 3.5
    other[:, 397, 0] += 3.5
    assert identity.shape_errors(other, photo)["jaw"] == pytest.approx(3.57, abs=0.01)


def test_specks_are_counted_on_skin_but_moles_and_features_are_not():
    xy = _face()
    photo, render = _photograph(xy), _photograph(xy, 1)
    assert identity.specks(render, photo, xy)[1] == 0
    assert identity.specks(np.roll(render, 3, axis=(0, 1)), photo, xy)[1] == 0
    y, x = np.mgrid[:720, :720]
    for cx, cy in ((300, 500), (420, 505), (360, 441)):  # the last lies on the lips
        render[(x - cx) ** 2 + (y - cy) ** 2 < 12] = 20
    render[330:470, 318:320] = 20  # a strand of hair is no dot
    mask, count = identity.specks(render, photo, xy)
    assert count == 2
    assert mask[500, 300] and mask[505, 420] and not mask[441, 360]


def test_hair_behind_the_jaw_line_is_no_speck():
    xy = _face()
    photo, render = _photograph(xy), _photograph(xy, 1)
    y, x = np.mgrid[:720, :720]
    edge = np.flatnonzero(identity.skin_mask(xy, render.shape)[0][500])[0]
    # Dark hair with a black strand where the photographed jaw is wider.
    render[x < edge + 26] = 24
    render[(x - edge - 12) ** 2 + (y - 500) ** 2 < 12] = 2
    assert identity.specks(render, photo, xy)[1] == 0
    render[(x - edge - 60) ** 2 + (y - 500) ** 2 < 12] = 20
    assert identity.specks(render, photo, xy)[1] == 1


def test_measured_cases_fall_on_their_side_of_the_limits():
    # From the research capture: uncorrected codes, corrected codes, and the same with specks.
    wrong = [{"mean_mm": m, "p95_mm": p} for m, p in ((3.39, 7.11), (4.41, 10.36))]
    right = [{"mean_mm": m, "p95_mm": p} for m, p in ((0.31, 1.02), (0.47, 2.0))]
    assert not identity.judge(wrong, {"jaw": 3.52}, 0.0)["likeness"]
    assert not identity.judge(right, {"jaw": 3.52}, 0.0)["likeness"]
    assert all(identity.judge(right, {"jaw": 0.74}, 0.0).values())
    speckled = identity.judge(right, {"jaw": 0.74}, 10.0)
    assert speckled["likeness"] and not speckled["specks"]


def test_whole_comparison_separates_the_wrong_face_and_keeps_full_frames():
    held = SplitSpec().dyn_check()
    calm = np.zeros(1152, bool)
    for _, a, b in CUTS:
        calm[a : a + 40] = True
    face = _face()
    xy = np.stack([face] * 1152)
    xy[600:, 1, 0] += 20  # looks aside
    xy[700:, 14, 1] += 60  # and opens the mouth
    photo = _photograph(face)
    wide = face.copy()
    wide[172, 0], wide[397, 0] = 258, 462
    basis = np.zeros((383, 8, 3))
    basis[0, :, 1] = 3.0
    codes = np.zeros((1152, 383))

    def run(codes, seen):
        render = _photograph(face, 2)
        drawn = identity.soften(render)
        return identity.compare(
            lambda j: render,
            lambda j: photo,
            lambda image: seen if np.array_equal(image, drawn) else face,
            codes, basis, xy, calm, held,
        )  # fmt: skip

    report, sheet = run(codes, face)
    assert all(report["passed"].values())
    assert sheet.shape == (3 * 720, 4 * 720, 3)
    assert held[report["shape_frames"]].all() and len(set(report["plate"].values())) > 1
    json.dumps(report)
    codes[:, 0] = 1.0
    report, _ = run(codes, wide)
    assert not report["passed"]["drift"] and not report["passed"]["shape"]


def test_a_capture_without_calm_frontal_frames_is_refused():
    xy = np.stack([_face()] * 1152)
    with pytest.raises(ValueError, match="calm frontal frames"):
        identity.choose(xy, np.zeros(1152, bool), SplitSpec().dyn_check())
