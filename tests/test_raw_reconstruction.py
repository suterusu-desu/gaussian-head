"""Synthetic capture fixtures for coverage, camera adjacency and source indexing."""

import numpy as np
import pytest

from gaussian_head_actor.raw.orbits import complete_model, pairs_for
from gaussian_head_actor.raw.prediction import keyframes
from gaussian_head_actor.raw.prepare import matte, BACKGROUND
from gaussian_head_actor.raw.registration import drivers


def test_fine_foreground_and_flat_plate():
    rgb = np.full((160, 160, 3), 210, np.uint8)
    rgb[16:145, 48:110] = [173, 124, 113]
    rgb[30:100, 45:49] = 20
    rgb[30:100, 44] = 108
    result = matte(rgb)
    np.testing.assert_array_equal(result[77, 80], rgb[77, 80])
    np.testing.assert_array_equal(result[0, 0], BACKGROUND)
    assert np.all(result[77, 45] < result[77, 44])
    assert np.all(result[77, 44] < BACKGROUND)
    with pytest.raises(ValueError):
        matte(np.full_like(rgb, 210))


def test_orbit_wrap_and_unordered_sweep():
    az = [str(i) for i in range(240)]
    el = ["v" + str(i) for i in range(121)]
    h, v = pairs_for(az), pairs_for(el, az)
    assert ("0", "239") in h and len(h) == len(set(h)) == 240 * 9
    assert ("v0", "v120") not in v
    assert ("v22", "0") in v and ("v22", "236") in v


def test_select_registered_orbit_by_view_names_even_after_fragment(tmp_path):
    from types import SimpleNamespace

    names = ["a", "b", "c", "d"]
    models = {}

    def create(path, registered):
        path.mkdir(exist_ok=True)
        (path / "images.bin").touch()
        # Unregistered images can also be present in the database.
        images = {i: SimpleNamespace(name=n) for i, n in enumerate([*names, "unexpected"])}
        models[path] = SimpleNamespace(
            images=images, num_reg_images=lambda: len(registered), reg_image_ids=lambda: registered
        )

    create(tmp_path / "0", [0, 1, 2])
    create(tmp_path / "1", [0, 1, 2, 4])
    with pytest.raises(ValueError, match="No complete model"):
        complete_model(tmp_path, names, models.__getitem__)
    create(tmp_path / "2", [3, 0, 1, 2])
    assert complete_model(tmp_path, names, models.__getitem__) == tmp_path / "2"
    create(tmp_path, [0, 1, 2, 3, 4])
    assert complete_model(tmp_path, [*names, "unexpected"], models.__getitem__) == tmp_path


def test_high_speed_peak_is_a_keyframe():
    a = np.zeros((192, 729, 2))
    a[33:] = 4
    ids = keyframes(a)
    assert ids[0] == 0 and ids[-1] == 191 and 33 in ids and np.all(np.diff(ids) > 0)


def test_registration_retains_exact_held_ids(tmp_path):
    tracks, meas = tmp_path / "tracks", tmp_path / "measure"
    tracks.mkdir()
    meas.mkdir()

    def observation(name, ids):
        np.savez(meas / f"{name}.npz", camera=np.tile(np.eye(4), (len(ids), 1, 1)), K=np.eye(3), index=ids)

    observation("observations", np.arange(1152))
    for i, n in enumerate([192, 240, 240, 240, 240], 1):
        np.savez(tracks / f"temporal{i}.npz", e=np.full((n, 383), i), g=np.zeros((n, 2)), rest_e=np.zeros(383))
    for i in range(1, 5):
        observation(f"held{i}", np.array([0, 3, 8]))
        count = 9 if i == 4 else 1
        np.savez(
            tracks / f"stereo{i}.npz",
            e=np.full((count, 383), i),
            g=np.repeat(np.arange(count)[:, None], 2, axis=1),
            rest_e=np.zeros(383),
        )
    with np.load(drivers(tmp_path, "predicted")) as data:
        assert data["W"].shape == (1164, 4, 4)
        np.testing.assert_array_equal(data["g"][-3:, 0], [0, 3, 8])
        np.testing.assert_array_equal(data["e"][[0, 192, 432, 672, 912, 1152], 0], [1, 2, 3, 4, 5, 1])
