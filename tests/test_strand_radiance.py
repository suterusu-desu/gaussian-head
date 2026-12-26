# SPDX-License-Identifier: MIT
"""CPU-only synthetic fields for the optional silhouette radiance guard."""

import math

import numpy as np
import pytest

from gaussian_head_actor.raw.strand_radiance import _envelope, limit_radiance


def synthetic():
    base = {
        "c": np.full((7, 3), 0.23, np.float32),
        "H": np.zeros((7, 15, 3), np.float32),
        "o": np.full(7, 0.5, np.float32),
    }
    ids = np.array([0, 2, 3, 4, 6])
    repair = {"repair": ids, "x": np.zeros((5, 3), np.float32)}
    repair.update({name: data[ids] for name, data in base.items()})
    return base, repair


def test_lobe_gain_guard_is_static_and_preserves_material_ratios():
    base, repair = synthetic()
    repair["H"][1, 1] = [4.0, 2.0, 3.0]
    repair["c"][1] = [0.75, 0.26, -0.11]
    repair["c"][0] = [0.81, 0.87, 0.93]
    before = {k: v.copy() for k, v in repair.items()}
    result = limit_radiance(base, repair)
    for k, original in before.items():
        np.testing.assert_array_equal(repair[k], original)
        if k not in ("c", "H"):
            np.testing.assert_array_equal(result[k], original)
        else:
            np.testing.assert_array_equal(result[k][[0, 2, 3, 4]], original[[0, 2, 3, 4]])
    t = (1 - 0.23) / (0.75 - 0.23 + 4.0 * math.sqrt(3 / (4 * math.pi)))
    np.testing.assert_allclose(result["H"][1], t * repair["H"][1], atol=1e-6)
    np.testing.assert_allclose(result["c"][1], 0.23 + t * (repair["c"][1] - 0.23), atol=1e-6)
    np.testing.assert_allclose(_envelope(result["c"], result["H"])[1], 1.0, atol=1e-6)
    second = limit_radiance(base, result)
    for key in result:
        np.testing.assert_array_equal(second[key], result[key])


def test_envelope_is_invariant_to_rotation_and_bounds_premultiplied_gain():
    base, repair = synthetic()
    repair["H"][:, 0] = 6.0
    base["H"][2, 0] = 2.5
    repair["o"][:] = [0.15, 0.5, 0.0, 0.01, 0.7]
    result = limit_radiance(base, repair)
    old = _envelope(base["c"], base["H"])[repair["repair"]]
    allowed = np.maximum(np.maximum(1, old) * repair["o"], old * base["o"][repair["repair"]])
    assert (_envelope(result["c"], result["H"]) * result["o"] <= allowed + 1e-6).all()
    np.testing.assert_array_equal(result["H"][[2, 3]], repair["H"][[2, 3]])
    repair["H"][:, [0, 2]] = repair["H"][:, [2, 0]]
    base["H"][:, [0, 2]] = base["H"][:, [2, 0]]
    rotated = limit_radiance(base, repair)
    np.testing.assert_array_equal(result["H"][:, 0], rotated["H"][:, 2])


def test_supported_headroom_and_existing_bright_material_are_unchanged():
    base, repair = synthetic()
    repair["H"][0, 0] = 3.0
    base["H"][2, 0] = 6.0
    repair["H"][1, 0] = 6.5
    base["H"][3, 0] = 4.0
    repair["H"][2, 0] = 10.0
    repair["o"][2] *= 0.4
    result = limit_radiance(base, repair)
    for key in repair:
        np.testing.assert_array_equal(result[key], repair[key])


def test_reapplying_the_guard_preserves_a_bounded_fit_and_non_color_arrays():
    base, repair = synthetic()
    repair["H"][1:3] = 12.0
    repair["geometry"] = np.arange(15, dtype=np.float32).reshape(5, 3)
    before = {k: v.copy() for k, v in repair.items()}
    once = limit_radiance(base, repair)
    twice = limit_radiance(base, once)
    for key in repair:
        np.testing.assert_array_equal(repair[key], before[key])
        np.testing.assert_array_equal(once[key], twice[key])
        if key not in ("c", "H"):
            np.testing.assert_array_equal(once[key], before[key])


def test_only_unsupported_growth_in_the_complete_degree_three_basis():
    base, repair = synthetic()
    repair["H"][0, 14] = [0.0, -5.0, 4.0]
    repair["H"][3, 7] = [6.0, 0.0, 0.0]
    repair["H"][4, :3] = 0.1
    out = limit_radiance(base, repair)
    changed = np.flatnonzero(np.any(out["H"] != repair["H"], axis=(1, 2)))
    np.testing.assert_array_equal(changed, [0, 3])
    np.testing.assert_allclose(_envelope(out["c"], out["H"])[changed], 1.0, atol=1e-6)


def test_radiance_guard_handles_empty_and_rejects_bad_repairs():
    base, repair = synthetic()
    empty = limit_radiance(base, {k: v[:0] for k, v in repair.items()})
    assert empty["H"].shape == (0, 15, 3)
    for ids in ([-1], [1, 1], [8], [3, 2], [3.5]):
        with pytest.raises(ValueError, match="indices"):
            limit_radiance(base, {**repair, "repair": np.asarray(ids)})
    with pytest.raises(ValueError, match="tensor"):
        limit_radiance(base, {**repair, "H": repair["H"][:, :8]})
    repair["o"][0] = -0.1
    with pytest.raises(ValueError, match="opacity"):
        limit_radiance(base, repair)
    repair["H"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        limit_radiance(base, repair)


def test_new_fit_uses_dense_parents_and_preserves_source(tmp_path):
    import json

    torch = pytest.importorskip("torch")
    from gaussian_head_actor.raw.strand_radiance import calibrate
    from gaussian_head_actor.volumetric.context import AssetContext, file_sha256

    base, fit = synthetic()
    base["parents"] = np.asarray([2, 0, 3, 1, 1, 0, 3])
    field = tmp_path / "dense.pt"
    parent = tmp_path / "stage2.pt"
    original = tmp_path / "old.npz"
    actor = tmp_path / "source.json"
    torch.save({k: torch.from_numpy(v) for k, v in base.items()}, field)
    torch.save({"part_id": torch.tensor([0, 1, 1, 1])}, parent)
    fit["H"][0, 11, 1] = 6.0
    np.savez(original, **fit, version=1, rest=file_sha256(field))
    actor.write_text(json.dumps({"rest_field": field.name, "stage2": parent.name,
                                 "calibration": {"silhouette": original.name}}))
    fingerprint = file_sha256(original)
    config = calibrate(actor, tmp_path / "new")
    ctx = AssetContext.from_json(config)
    assert ctx.calibration["silhouette"] != original
    assert file_sha256(original) == fingerprint
    with np.load(ctx.calibration["silhouette"], allow_pickle=False) as current:
        assert current["H"][0, 11, 1] < 6.0
        np.testing.assert_array_equal(current["o"], fit["o"])
    with pytest.raises(FileExistsError):
        calibrate(actor, tmp_path / "new")
    torch.save({"part_id": torch.tensor([0, 1, 0, 1])}, parent)
    with pytest.raises(ValueError, match="articulated"):
        calibrate(actor, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    np.savez(original, **fit, version=1, rest="wrong")
    with pytest.raises(ValueError, match="rest volume"):
        calibrate(actor, tmp_path / "bad")
