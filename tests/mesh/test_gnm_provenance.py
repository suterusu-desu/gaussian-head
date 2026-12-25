# SPDX-License-Identifier: MIT
"""Synthetic byte changes must break an assembled scene or a native exposure."""

import pytest

from gaussian_head.mesh.plates import VIEWS, WINDOWS, reference_windows
from gaussian_head.mesh.provenance import (
    exposure,
    fingerprint,
    inputs,
    require_inputs,
    verify_exposure,
)


def test_side_by_side_coordinates_and_v2_control_archives():
    area = [320, 180, 1550, 1190]
    plan = {"review_windows": {"front": {"side": area}}}
    extras = reference_windows(plan, "front")
    assert extras["v2-side"] == (tuple(area), "front-side-lit.png")
    assert sum(len(reference_windows({}, view)) for view in VIEWS) == 11
    for view in VIEWS:
        rows = reference_windows(plan, view)
        assert not set(rows) & set(WINDOWS.get(view, {}))
        for x, y, u, v in [a[0] for a in rows.values()] + list(
            WINDOWS.get(view, {}).values()
        ):
            assert 0 <= x < u <= 4096 and 0 <= y < v <= 4096
    for invalid in ({"../side": area}, {"temple": area}, {"side": [12, 0, 18, 40000]}):
        with pytest.raises(ValueError):
            reference_windows({"review_windows": {"front": invalid}}, "front")


def test_seal_detects_changed_inputs_and_ignores_unlinked_files(tmp_path):
    surface = tmp_path / "rest"
    atlas = tmp_path / "atlas"
    face = tmp_path / "fibers"
    hair = tmp_path / "groom.npz"
    (surface / "poses").mkdir(parents=True)
    atlas.mkdir()
    face.mkdir()
    poses = ("neutral", "jaw")
    files = [surface / "neutral.npz", atlas / "atlas.json", hair]
    for name in ("normal", "response", "wet", "albedo"):
        files.extend(atlas / f"{name}.{k}.png" for k in range(1001, 1008))
    files.extend(atlas / f"creases-{tag}.1001.png" for tag in "AB")
    for name in poses:
        files.extend([face / f"{name}.npz", surface / "poses" / f"{name}.npz"])
    for path in files:
        path.write_bytes(path.name.encode())

    def capture(order=poses):
        return inputs(surface, atlas, face, hair, order)

    original = capture()
    assert len(original) == len(files) == 37
    (atlas / "preview.png").write_bytes(b"not used")
    assert fingerprint(original) == fingerprint(capture(poses[::-1]))
    require_inputs(capture(), original)
    for file in files:
        file.write_bytes(b"stale")
        with pytest.raises(ValueError, match=file.name):
            require_inputs(capture(), original)
        file.write_bytes(file.name.encode())
    # Wrinkle fields are optional, but once present they belong to the scene.
    (surface / "strain").mkdir()
    for name in ("jaw.npz", "jaw.1001.png"):
        (surface / "strain" / name).write_bytes(b"folds")
    folded = capture()
    assert set(folded) - set(original) == {"strain/jaw.npz", "strain/jaw.1001.png"}
    with pytest.raises(ValueError, match="strain"):
        require_inputs(folded, original)
    for wrong in (("jaw",), ("neutral", "neutral"), ("neutral", "../pose")):
        with pytest.raises(ValueError):
            capture(wrong)


@pytest.mark.parametrize("passes", (True, False))
def test_stale_render_or_reopen_receipt(tmp_path, passes):
    stem = tmp_path / "neutral-front-left"
    png, exr = stem.with_suffix(".png"), stem.with_suffix(".exr")
    png.write_bytes(b"pixels")
    if passes:
        exr.write_bytes(b"passes")
    manifest = {"albedo.1001.png": "a" * 64}
    scene = {
        "inputs": manifest,
        "inputs_sha256": fingerprint(manifest),
        "blend_sha256": "b" * 64,
    }
    meta = {**scene, "output_sha256": exposure(stem, passes), "passes": passes}
    del meta["inputs"]
    verify_exposure(stem, meta, scene)
    verify_exposure(stem, meta)
    for key in ("inputs_sha256", "output_sha256"):
        with pytest.raises(ValueError):
            verify_exposure(stem, {k: v for k, v in meta.items() if k != key})
    for key in ("inputs_sha256", "inputs", "blend_sha256"):
        with pytest.raises(ValueError, match="reopened"):
            verify_exposure(stem, meta, {**scene, key: "f" * 64})
    for path in [exr, png] if passes else [png]:
        initial = path.read_bytes()
        path.write_bytes(b"later")
        with pytest.raises(ValueError, match="changed"):
            verify_exposure(stem, meta)
        path.write_bytes(initial)
