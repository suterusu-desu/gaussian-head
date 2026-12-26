"""Synthetic full-frame studies, exposure masking and soft-tissue clearance."""

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.supplement import check_margin, motion_hold, sample_indices
from gaussian_head_actor.volumetric.tissue_contact import SurfaceContact
from gaussian_head_actor.volumetric.train.supplemental import AdditionalViews, exposure_loss, labels


def test_curl_exception_does_not_admit_cropped_heads():
    rgb = np.full((256, 192, 3), 204, "u1")
    rgb[22:230, 36:152] = 75
    rgb[180, 0] = 161
    with pytest.raises(ValueError, match="fringe"):
        check_margin(rgb)
    assert tuple(check_margin(rgb, face_only=True)) == (22, 26, 36, 40)
    rgb[160:181, 0] = 161
    with pytest.raises(ValueError, match="fringe"):
        check_margin(rgb, face_only=True)
    rgb[:, 0] = 204
    rgb[60:181, 12] = 70
    with pytest.raises(ValueError, match="clearance"):
        check_margin(rgb, face_only=True)


def test_motion_window_keeps_unilateral_closure_and_lateral_peak():
    xy = np.ones((240, 478, 2))
    xy[:, [159, 386], 1] = 6
    xy[156, 159, 1] = 1
    xy[157, [61, 291], 0] = 20
    i = np.arange(240)
    window = [210, 238]
    reserved = motion_hold(i, len(i), window)
    assert reserved.sum() == 28 and not reserved[238] and reserved[210]
    ids = sample_indices(xy, False, window)
    assert {156, 157} <= set(ids)
    xy[reserved] *= 500
    np.testing.assert_array_equal(sample_indices(xy, False, window), ids)


def test_rare_exposures_rotate_without_using_held_rows():
    a = AdditionalViews(None, None, None, 19)
    rows = dict(train=np.array([True, False, True, True]), hold=np.array([False, True, False, False]),
                valid=np.ones(4, bool), yaw=np.arange(4))
    a.clips["arc"] = ("orbit", rows, np.arange(4), [])
    a.focus["arc", "slide"] = [0, 2], []
    draws = [a.next_row()[2] for _ in range(24)]
    assert draws.count(1) == 0
    assert draws.count(0) == draws.count(2) == 11 and draws.count(3) == 2


def test_excluded_pixels_cannot_leak_into_spatial_bands():
    xy = np.full((478, 2), 32.)
    xy[33, 0], xy[263, 0] = 12., 52.
    rules = {"soft_skin": [[5, 20]], "exclude_oral": [[10, 20]]}
    assert labels(rules, 20) == set()
    y = torch.rand(64, 64, 3, requires_grad=True)
    target = torch.rand_like(y)
    w = torch.ones(64, 64)
    loss = exposure_loss(y, target, w, xy, labels(rules, 10))
    loss.backward()
    assert y.grad[32, 32].abs().max() == 0 and y.grad.abs().sum() > 0
    target[32, 32] += 1000
    assert loss == exposure_loss(y, target, w, xy, labels(rules, 10))


def test_lining_contact_preserves_surface_and_gradient():
    rest = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., -0.2]])
    groups = {k + "_region": np.zeros(4, bool) for k in (
        "left_cheek", "right_cheek", "chin", "upper_lip", "lower_lip", "left_parotid",
        "right_parotid", "left_infraorbital", "right_infraorbital", "left_orbital", "right_orbital")}
    groups["skin"] = groups["chin_region"] = groups["skin_exterior"] = np.arange(4) < 3
    groups["mouth_sock"] = np.arange(4) == 3
    groups["left_eye"] = groups["right_eye"] = groups["eyes"] = np.zeros(4, bool)
    contact = SurfaceContact(rest, np.array([[0, 1, 2]]), groups)
    assert torch.equal(contact.tuck(rest), rest)
    pose = rest.clone()
    pose[3, 2] = -5.
    fixed = contact.tuck(pose.requires_grad_())
    torch.testing.assert_close(fixed, rest)
    fixed.sum().backward()
    assert torch.isfinite(pose.grad).all()

def test_native_policy_is_bound_to_exact_manifest(tmp_path):
    import json

    from gaussian_head_actor.raw.supplement import clips, digest, supervision

    video = tmp_path / "input.mp4"
    video.write_bytes(b"synthetic")
    source = tmp_path / "studies.json"
    row = dict(id="one", path=video.name, sha256=digest(video), frames=144,
               bucket="motion", hold_frames=[74, 98], face_only=True)
    source.write_text(json.dumps(dict(fps=24, clips=[row])))
    assert clips(source)[0]["hold_frames"] == [74, 98]
    sidecar = source.with_suffix(".supervision.json")
    rules = dict(one=dict(wink=[[21, 45]]))
    sidecar.write_text(json.dumps(dict(manifest_sha256=digest(source), clips=rules)))
    assert supervision(source) == rules
    source.write_text(source.read_text() + " ")
    with pytest.raises(ValueError, match="different manifest"):
        supervision(source)
    row["hold_frames"] = [12, 145]
    source.write_text(json.dumps(dict(fps=24, clips=[row])))
    with pytest.raises(ValueError, match="reserve"):
        clips(source)


def test_parent_backward_records_only_actual_exposures(monkeypatch):
    from types import SimpleNamespace
    from gaussian_head_actor.volumetric.train import supplemental as module

    weights = torch.nn.Parameter(torch.ones(3))

    def render(e, g, W, K, res, deltas, **kwargs):
        assert res == (64, 76) and deltas is sentinel and e[200] == 6.6
        return {"rgb": weights.expand(76, 64, -1)}

    sentinel = object()
    v = AdditionalViews(None, None, None, 2)
    v.policy = {"one": {"twist": [[5, 21]]}}
    v.arch = SimpleNamespace(boundary=lambda *args: None)
    v.clips["one"] = True
    data = {k: np.ones(1) for k in ("lid_score", "lip_score", "gaze_valid", "closed", "upper_score", "lower_score")}
    data.update(f=np.array([12]), xy=np.zeros((1, 478, 2)), e=np.zeros((1, 383)), g=np.zeros((1, 2)),
                W=np.eye(4)[None], K=np.eye(3)[None])
    data["e"][0, 200] = 6.6
    monkeypatch.setattr(v, "next_row", lambda: ("one", data, 0, np.full((76, 64, 3), 210, "u1")))
    monkeypatch.setattr(module, "support", lambda *args: np.ones((76, 64)))
    model = SimpleNamespace(bg=torch.zeros(3), render=render)
    v.accumulate(model, 1, deltas=sentinel)
    assert weights.grad is None and not v.history
    v.accumulate(model, 2, deltas=sentinel)
    assert weights.grad.abs().min() > 0
    assert v.counts == {"twist": 1} and v.history == [(2, "one", 12)]
