# SPDX-License-Identifier: MIT
"""Small synthetic contact curves for moving upper lip registration."""

from types import SimpleNamespace as Box

import numpy as np
import pytest

from gaussian_head_actor.raw.measured_oral import upper_rim as rim
from gaussian_head_actor.volumetric.base_rig import (
    STICKY_LOWER_LIP_GRID,
    STICKY_UPPER_LIP_GRID,
)


def plate(inside=(187, 164, 144)):
    rgb = np.full((72, 96, 3), (176, 106, 108), "u1")
    rgb[20:24] = (119, 48, 49)
    rgb[24:34] = inside
    rgb[34:52] = (36, 12, 15)
    return rgb


def fixture():
    def line(n, height):
        x = np.linspace(15.5, 80.5, n, dtype="f")
        return np.stack((x, np.full_like(x, height)), axis=-1)

    pts = np.r_[STICKY_UPPER_LIP_GRID[38:57], STICKY_LOWER_LIP_GRID[38:57][::-1]]
    xy = np.vstack([line(19, 21.5), line(19, 51.5)])
    lip = np.stack([line(25, 33.5), line(25, 51.5)])
    return pts, xy, np.ones(len(pts), "f"), lip


def test_shadow_above_enamel_moves_only_the_interior_of_a_false_low_contour():
    ids, xy, sigma, lips = fixture()
    delta, strength, separation, height = rim._measure(plate(), xy, sigma, rim.lip_samples(ids), lips)
    assert 19 < height < 24
    assert separation > 9 and strength > 0.95
    assert np.all(delta[7:-7] < -9) and np.max(delta) == 0
    assert delta[0] == delta[-1] == 0


@pytest.mark.parametrize("inside", [(40, 14, 15), (213, 106, 116), (113, 51, 53)])
def test_dark_cavity_or_red_tissue_does_not_establish_a_tooth(inside):
    ids, xy, sigma, lips = fixture()
    _, strength, _, _ = rim._measure(plate(inside), xy, sigma, rim.lip_samples(ids), lips)
    assert strength == 0


def test_do_not_open_a_contact_or_use_occluded_grid_points():
    ids, xy, sigma, lips = fixture()
    indices = rim.lip_samples(ids)
    assert rim._measure(plate(), xy, sigma + 9, indices, lips) is None
    lips[1, :, 1] = lips[0, :, 1] + 3
    assert rim._measure(plate(), xy, sigma, indices, lips) is None


def test_release_is_local_and_respects_a_cut_and_a_real_acceleration():
    support = np.array([0, 0, 1, 0, 0, 0, 1, 0], dtype="f")
    linked = np.array([1, 1, 0, 1, 1, 1, 1], dtype=bool)
    height = np.array([20, 20, 21, 21, 21, 21, 22, 30], dtype="f")
    actual = rim._release(support, np.full(8, 8.0), height, linked)
    np.testing.assert_array_equal(actual, [0, 1, 1, 0, 0, 1, 1, 0])
    np.testing.assert_array_equal(rim._release(support, np.zeros(8), height, linked), support)


def sequence(monkeypatch):
    pts, xy, sigma, lip = fixture()
    n = 8
    measured = np.tile(lip, (n, 1, 1, 1))
    observed = {
        "lip_xy": measured,
        "lip_gap": np.full(n, 18, "f"),
        "lip_closed": np.array([False, False, True, False, False, False, False, False]),
    }
    seq = Box(
        size=n,
        dyn_size=7,
        check=np.array([False, True, False, False, False, False, False, False]),
        pts=pts,
        glr={"dyn_ok": np.array([True, True, True, True, False, True, True])},
        xy=np.tile(xy, (n, 1, 1)),
        sigma=np.tile(sigma, (n, 1)),
        observed=observed,
        meas=[{"take": np.array([1, 1, 1, 1, 1, 2, 2]), "frame": np.array([0, 1, 2, 3, 4, 0, 1])}],
    )

    def decode(seq, eligible, clips, source_ids):
        np.testing.assert_array_equal(eligible, [0, 3, 5, 6])
        assert source_ids == ["a", "b"]
        for i in eligible:
            yield i, plate() if i in (0, 3) else plate((32, 10, 12))

    monkeypatch.setattr(rim, "inventory", lambda path, cap: (["A", "B"], [], ["a", "b"]))
    monkeypatch.setattr(rim, "decode", decode)
    return Box(sequence=seq)


def test_disjoint_training_observations_preserve_checks_and_lower_lip(monkeypatch, tmp_path):
    cap = sequence(monkeypatch)
    target = cap.sequence.observed
    initial = target["lip_xy"]
    frozen = initial.copy()
    rim.prepare(cap, "raw.json", tmp_path)
    np.testing.assert_array_equal(initial, frozen)
    np.testing.assert_array_equal(target["lip_xy"][:, 1], initial[:, 1])
    np.testing.assert_array_equal(target["lip_xy"][..., 0], initial[..., 0])
    with np.load(tmp_path / "upper-rim.npz", allow_pickle=False) as record:
        np.testing.assert_array_equal(record["rows"], [0, 3])
        np.testing.assert_array_equal(record["upper"], target["lip_xy"][record["rows"], 0, :, 1])
        np.testing.assert_array_equal(record["previous"], initial[record["rows"], 0, :, 1])
    np.testing.assert_array_equal(np.flatnonzero(target["lip_gap"] != 18), [0, 3])


def test_invalid_geometry_fails_before_replacing_any_observation(monkeypatch, tmp_path):
    cap = sequence(monkeypatch)
    cap.sequence.observed["lip_xy"][0, 0, 2, 0] = np.nan
    with pytest.raises(ValueError, match="upper lip coordinates"):
        rim.prepare(cap, "raw.json", tmp_path)
    assert not (tmp_path / "upper-rim.npz").exists()
