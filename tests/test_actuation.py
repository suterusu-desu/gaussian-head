"""Synthetic two-eye and oral response checks without a subject or a GPU."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import actuation, eyelids_fit, pipeline
from gaussian_head_actor.volumetric.eyelids import margin_trust


def eyes():
    # Vertices have opposite sample order on the lower rim. The two axes
    # independently translate the central vertices of the two upper lids.
    xx = np.arange(5, dtype="f")
    top = np.column_stack((xx, xx * 0, xx * 0))
    v = np.vstack([top, top[::-1] + [0, 10, 0]] * 2)
    b = torch.zeros(200, len(v), 3)
    for i in range(2):
        b[i, 10 * i:10 * i + 5, 1] = torch.tensor([0., 2., 3., 2., 0.])
    pairs = [(np.arange(5), np.arange(5, 10)), (np.arange(10, 15), np.arange(15, 20))]
    return SimpleNamespace(
        V=torch.tensor(v, dtype=torch.float32), b=b, r=SimpleNamespace(eye_rims=pairs),
        hi=np.r_[0:5, 10:15], lo=np.r_[5:10, 15:20], lids=np.arange(20),
        face=np.arange(20), inner=[0], brow=[0],
        geometry=lambda e: (torch.einsum("i,ijk->jk", e, b),),
    )


def test_clearance_depends_on_the_individual_aperture():
    shape = eyes()
    bank = np.zeros((6, 383), "f")
    bank[4, 0], bank[5, 1] = 2., 2.
    bank[:, 200:] = 1.
    original = bank.copy()
    corrected = actuation.iris_clearance(shape, bank)
    assert 0 < corrected[4, 0] < 2 and corrected[4, 1] == 0
    assert 0 < corrected[5, 1] < 2 and corrected[5, 0] == 0
    assert np.array_equal(corrected[1:4], bank[1:4])
    assert np.array_equal(corrected[:, 2:], bank[:, 2:])
    assert np.array_equal(bank, original)
    assert np.isfinite(corrected).all()


def test_aperture_rejects_separate_contours():
    top = np.zeros((5, 3))
    with pytest.raises(ValueError, match="Disjoint"):
        actuation.aperture(top, top + 1)


def test_control_fit_keeps_raw_bank_and_contact_endpoint(monkeypatch):
    monkeypatch.setattr(eyelids_fit, "Shape", lambda net: eyes())
    monkeypatch.setattr(actuation, "smile_motion", lambda net, table, steps: table["jaw_surface"] + 1)
    original = dict(gaze_follow=np.zeros((6, 383), "f"), jaw_surface=np.zeros((2, 2, 182), "f"),
                    blink_arc=np.zeros((4, 200)), blink_contact=np.zeros((61, 200)),
                    blink=np.ones(383), blink_axis=np.linspace(0, 1, 4))
    result = actuation.final_controls(None, original)
    assert original.keys() - result.keys() == {"blink_arc", "blink_contact"}
    assert np.array_equal(original["blink"], result["blink"])
    assert np.array_equal(original["blink_axis"], result["blink_axis"])
    assert not original["jaw_surface"].any() and result["jaw_surface"].all()
    assert result["guard_lid_travel"]


def test_margin_travel_needs_both_descent_and_unsupported_closure():
    rest = torch.zeros((2, 21, 3))
    rest[:, 9:18, 1] = 8.
    pose = rest.clone()
    pose[:, :9, 1] = 8.
    # An ordinary closed eye keeps every component of the learned correction.
    assert torch.equal(margin_trust(pose, rest, torch.ones(2)), torch.ones(2))
    pose[0, :18, 1] += 2.
    assert torch.equal(margin_trust(pose, rest, torch.ones(2)), torch.tensor([0., 1.]))
    assert torch.equal(margin_trust(pose, rest, torch.zeros(2)), torch.ones(2))
    beyond = pose.clone()
    beyond[0, :18, 1] = 8.45
    assert torch.equal(margin_trust(beyond, rest, torch.ones(2)), torch.tensor([0., 1.]))
    # A change in eye size or the origin of the rig must not change the weight.
    weight = margin_trust(pose * 1.2 + 10., rest * 1.2 + 10., torch.ones(2))
    assert torch.equal(weight, torch.tensor([0., 1.]))
    # A downward look with a wide aperture is not a blink.
    pose[0, :9, 1] = 4.
    assert torch.equal(margin_trust(pose, rest, torch.ones(2)), torch.ones(2))


def test_extrapolation_weight_is_continuous_and_local():
    rest = torch.zeros((2, 21, 3))
    rest[:, 9:18, 1] = 10.
    pose = rest.clone()
    pose[0, :9, 1] = 8.5
    pose[0, 9:18, 1] += .8
    pose.requires_grad_()
    trust = margin_trust(pose, rest, torch.ones(2))
    assert trust[0].item() == pytest.approx(.75) and trust[1].item() == 1.
    grad, = torch.autograd.grad(trust[0], pose)
    assert torch.isfinite(grad).all() and grad[0].abs().sum() > 0 and not grad[1].any()


def test_independent_controller_stage_only_for_complete_heads():
    args = dict(gnm_model="model", vertex_groups_dir="groups", horizontal="h", vertical="v",
                landmarks="landmarks", mesh_tflite="tracking")
    legacy = pipeline.steps(args)
    assert "actuation" not in legacy and legacy["refine_eyes"][-1] == "final"
    full = pipeline.steps(dict(args, full_head=True))
    assert list(full)[-3:] == ["refine_eyes", "actuation", "playback"]
    assert full["actuation"][1] == full["refine_eyes"][-1] + "/actor.json"
    assert full["playback"][1] == full["actuation"][-1] + "/actor.json"
