"""The 729-point topology and both view/time axes must share one emphasis table."""
from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head_actor.raw.precision import anatomical_precision, build_landmark_weights


def groups():
    names = """eyelid_keepabove left_brow_region middle_brow_region right_brow_region
        eye_interiors upper_lip lower_lip upper_teeth_and_gums lower_teeth_and_gums tongue
        nose_region left_cheek_region right_cheek_region ears left_parotid_region right_parotid_region"""
    masks = {key: np.zeros(729, bool) for key in names.split()}
    masks["eyelid_keepabove"][:76] = True
    masks["left_brow_region"][80:93] = True
    masks["middle_brow_region"][92:101] = True
    masks["right_brow_region"][100:113] = True
    masks["ears"][125] = True
    masks["upper_lip"][126] = True
    masks["upper_teeth_and_gums"][127] = True
    return masks


def test_fitted_poses_require_the_matching_gmr_seeds_and_cameras(tmp_path):
    from gaussian_head_actor.raw.prediction import fit_inputs

    tracks = tmp_path / "tracks"
    tracks.mkdir()
    field = tmp_path / "field.npz"
    for name in ("field", "eyelid_keepabove", "subject", "aligned", "scene", "fit1", "fit2", "fit3", "fit4"):
        (tmp_path / (name + ".npz")).write_bytes(name.encode())
    np.savez(tmp_path / "glr729_landmarks.npz", preset="vit_large", refinement_steps=1)
    for name in ("initial1", "initial2", "initial3", "gmr1", "gmr2", "gmr3", "gmr4", "gmr5"):
        (tracks / (name + ".npz")).write_bytes(name.encode())
    assert not fit_inputs(tmp_path, field, tmp_path)
    output = tracks / "temporal1.npz"
    output.write_bytes(b"unbound")
    with pytest.raises(ValueError, match="lacks its input receipt"):
        fit_inputs(tmp_path, field, tmp_path, create=True)
    output.unlink()
    assert fit_inputs(tmp_path, field, tmp_path, create=True)
    output.write_bytes(b"current")
    assert fit_inputs(tmp_path, field, tmp_path)
    for path in (tracks / "initial2.npz", tmp_path / "fit2.npz", field):
        original = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="inputs changed"):
            fit_inputs(tmp_path, field, tmp_path)
        path.write_bytes(original)


def test_precisions_match_held_and_temporal_axes_and_gate_invalid_measurements():
    part = anatomical_precision(np.arange(729), groups())
    np.testing.assert_array_equal(part[:76], 3.5 * 6)
    np.testing.assert_array_equal(part[80:113], 1.8 * 2.5)
    assert part[125] == 0 and part[126] == 2.5 and part[127] == 3
    xy = np.ones((1, 4, 1, 729, 2))
    sig = np.full(xy.shape[:-1], 2.0)
    sig[..., :4] = (np.nan, 8.5, np.inf, -1.0)
    xy[..., 4:7, 1] = (np.nan, -0.1, 720)
    temporal = build_landmark_weights(xy, sig, part)
    held = build_landmark_weights(xy.swapaxes(1, 2), sig.swapaxes(1, 2), part)
    np.testing.assert_array_equal(held, temporal.swapaxes(1, 2))
    assert not temporal[..., :7].any()
    np.testing.assert_allclose(temporal[..., 7], 21 / 8)
    np.testing.assert_allclose(temporal[..., 100], 4.5 / 8)
    assert np.isfinite(held).all()


def test_empty_v4_masks_are_rejected():
    masks = groups()
    masks["eyelid_keepabove"][:] = False
    with pytest.raises(ValueError, match="76 lid"):
        anatomical_precision(np.arange(729), masks)


def test_landmarks_in_proxy_padding_carry_no_precision_but_real_portrait_rows_do():
    from gaussian_head_actor.raw.precision import sensor_sigmas

    xy = np.array([[89.9, 12], [90, 34], [629.9, 720], [629.9, 719.99], [630, 42]], "f")
    w = build_landmark_weights(xy, np.ones(5), np.ones(5), padded=True)
    np.testing.assert_array_equal(w, [0, .5, 0, .5, 0])
    np.testing.assert_array_equal(sensor_sigmas(xy, np.ones(5), size=(720, 960)), 1)
    with pytest.raises(ValueError, match="padding"):
        sensor_sigmas(xy, np.ones(5), size=(720, 960), padded=True)


def test_parent_reprojection_uses_the_same_76_margin_indices():
    torch = pytest.importorskip("torch")
    from gaussian_head_actor.volumetric.train.losses import build_glr_landmark_weights

    masks = groups()
    masks["eyelid_shrinkwrap"] = np.zeros(729, bool)
    rig = SimpleNamespace(G=masks, device="cpu")
    part = build_glr_landmark_weights(rig, torch.arange(729))
    assert (part[:76] == 3.0).all()
    assert part[76] == 0
    assert part[127] == 4
