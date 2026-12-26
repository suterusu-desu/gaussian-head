"""Synthetic paired pose sets and exterior eyelid strips."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gaussian_hair")

from gaussian_head.mesh import fiber_release as release
from gaussian_head.mesh.fiber_finish import read_control


def save(folder, pose, v):
    path = folder / (pose + ".npz")
    np.savez(path, vertices=v)
    return path


def test_duplicate_pose_requires_identical_inputs_and_output_bytes(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, extra in [(a, "smile"), (b, "gaze")]:
        (root / "poses").mkdir(parents=True)
        save(root, "neutral", np.zeros((1, 3)))
        for pose in ("neutral", "blink", extra):
            save(root / "poses", pose, np.zeros((1, 3)))
    files, sets = release.union([a, b])
    assert set(files) == {"neutral", "blink", "smile", "gaze"}
    joint = tmp_path / "joint"
    joint.mkdir()
    for i, name in enumerate(files):
        save(joint, name, np.full((2, 3), i))
    receipt = joint / "clearance.json"
    receipt.write_text(json.dumps({"poses": {}}))
    with pytest.raises(ValueError, match="Incomplete"):
        release.split(joint, [a, b], sets)
    receipt.write_text(json.dumps({"poses": dict.fromkeys(files, 0)}))
    release.split(joint, [a, b], sets)
    for name in ("neutral.npz", "blink.npz"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    assert not (a / "gaze.npz").exists() and not (b / "smile.npz").exists()
    for root, names in zip((a, b), sets, strict=True):
        assert (
            sorted(json.loads((root / "clearance.json").read_text())["poses"]) == names
        )
    save(b / "poses", "blink", np.ones((1, 3)))
    with pytest.raises(ValueError, match="shared pose blink"):
        release.union([a, b])


def test_eligibility_checks_skull_camera_intermediate_and_companion_pose(tmp_path):
    base = np.zeros((5, 3))
    poses = {}
    for name, dz in [
        ("neutral", 0),
        ("blink25", 1),
        ("blink", 2),
        ("gaze", 1),
        ("gaze_blink", 2),
    ]:
        v = base.copy()
        v[:, 2] = dz
        if name == "blink25":
            v[1, 2] = 2.1
        if name == "gaze_blink":
            v[2, 1] = -3
            v[3, 2] = 0.9
            v[4, 1:] = [4, 0]
        poses[name] = save(tmp_path, name, v)
    axis = np.array([0.0, 0.6, 0.8])
    got = release.eligible_vertices(base, poses, axis)
    np.testing.assert_array_equal(got, [True, False, False, False, False])
    poses.pop("gaze")
    with pytest.raises(ValueError, match="open comparison"):
        release.eligible_vertices(base, poses, axis)


def test_reseat_retains_clean_root_and_drops_unreachable(monkeypatch):
    v = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.2],
            [1.0, 0.0, 0.2],
            [0.0, 1.0, 0.2],
        ]
    )
    surface = SimpleNamespace(
        vertices=v,
        tri=np.arange(6).reshape(2, 3),
        group=lambda _: np.ones(6),
        quad_udim_tiles=np.array([1001]),
    )
    slots = np.array(
        [[0.2, 0.2, 0.0], [0.2, 0.2, 0.2], [0.2, 0.2, 0.2], [5.0, 5.0, 0.2]]
    )
    h = np.array([0, 1, 1, 1])
    b = np.tile([0.6, 0.2, 0.2], (4, 1))
    row = np.full(4, "upper")
    monkeypatch.setattr(
        release, "lash_candidates", lambda *_: (slots, h, b, row, np.arange(4))
    )
    report = {}
    p, host, bar, _, t = release.reseat(
        surface, None, eligible=np.arange(6) < 3, report=report
    )
    np.testing.assert_array_equal(t, [0, 1, 2])
    np.testing.assert_array_equal(host, [0, 0, 0])
    np.testing.assert_allclose(p, np.einsum("ij,ijk->ik", bar, v[surface.tri[host]]))
    np.testing.assert_allclose(p[0], [0.2, 0.2, 0])
    assert report["rejected"] == [3] and len(report["offset_mm"]) == 2
    assert np.linalg.norm(p[1] - p[2]) >= 0.085


def test_fresh_lashes_replace_outdated_hosts_but_skin_guard_still_applies(tmp_path):
    path = tmp_path / "old.npz"
    verts = np.eye(3)
    tri = np.array([[0, 1, 2]])
    points = np.tile(verts[0], (3, 7, 1))
    data = {
        "host": np.zeros(3, int),
        "group": np.array(["stubble", "upper", "lower"]),
        "bary": np.tile(verts[0], (3, 1)),
        "colors": np.ones((3, 3)),
        "source": np.zeros(3, int),
        "support": np.ones(3),
        "ridge_extent_mm": np.ones(3),
        "radii": np.ones((3, 7)),
        "points": points,
    }
    old = release.archive(data, points, np.ones(3, bool))
    old["points"][7:] += 3
    np.savez(path, **old)
    with pytest.raises(ValueError, match="not registered"):
        read_control(path, verts, tri)
    new = tmp_path / "refit.npz"
    np.savez(new, **release.control_rows(path, data))
    np.testing.assert_array_equal(read_control(new, verts, tri)["points"], points)
    old["points"][:7] += 3
    np.savez(path, **old)
    np.savez(new, **release.control_rows(path, data))
    with pytest.raises(ValueError, match="not registered"):
        read_control(new, verts, tri)
