"""Synthetic CPU controller calibration, including through-model pressure gradients."""

from types import SimpleNamespace as Obj

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.lower import _controller, balance_opening, bank, lower_controls
from gaussian_head_actor.raw.lower_contact import Bite, Crown, body, measure
from gaussian_head_actor.volumetric.base_rig import RegionalMLP
from gaussian_head_actor.volumetric.response import Dental, Map, neighborhood


def _capture():
    lengths = [192, 240, 240, 240, 240, 77, 56, 64, 42]
    stops = np.cumsum(lengths)
    ranges = list(zip(stops - lengths, stops))
    seq = Obj(ranges=ranges, check=np.zeros(stops[-1], bool))
    e = np.random.default_rng(65).normal(0., .04, (stops[-1], 383)).astype("f")
    for i, j in ((269, 271), (762, 766), (1094, 1096), (1322, 1261)):
        e[i, 200], e[j, 200] = 2.4, .1
    e[154:170, 202] = .86
    seq.check[0] = True
    e[0] = np.nan
    return Obj(e=e, sequence=seq)


def _fixture():
    points, faces, labels, groups = [], [], [], {}

    def grid(group, xs, ys, z, label):
        start = len(points)
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                k = len(points)
                points.append([5 + x, y, z(x, y)])
                if i and j:
                    a = k - len(xs)
                    faces.extend([[a - 1, a, k], [k, k - 1, a - 1]])
                    labels.extend([label, label])
        groups[group] = np.arange(start, len(points))

    grid("upper_lip", np.linspace(-19, 19, 19), np.linspace(70, 72, 5), lambda x, y: -96 + .012 * x**2, 4)
    grid("lower_lip", np.linspace(-19, 19, 19), np.linspace(73, 75, 5), lambda x, y: -96 + .012 * x**2, 5)
    grid("mouth_sock", [-20, -8, 0, 8, 20], [60, 73, 77, 85], lambda x, y: -81 + .015 * x**2, 8)
    grid("tongue", [-10, 0, 10], [73, 76, 80], lambda x, y: -76 + .02 * x**2, 11)
    grid("upper_teeth_and_gums", [-12, 0, 12], [68, 72], lambda x, y: -91 + .024 * x**2, 9)
    grid("lower_teeth_and_gums", [-12, 0, 12], [73, 79], lambda x, y: -89 + .024 * x**2, 10)
    grid("skin_exterior", [-36, -23, -16, -5, 0, 5, 16, 23, 36], [20, 40, 52, 60, 64, 69, 82, 100, 104, 110],
         lambda x, y: -108 + .045 * x**2 + .18 * max(0, y - 68), 0)
    v = np.asarray(points, "f")
    g = {k: np.isin(np.arange(len(v)), ids) for k, ids in groups.items()}
    g["nose_region"] = g["skin_exterior"] & (v[:, 1] < 55)
    g["teeth"] = g["upper_teeth_and_gums"] | g["lower_teeth_and_gums"]
    b = np.zeros((383, len(v), 3), dtype="f")
    b[200:350] = np.random.default_rng(22).normal(0., .012, b[200:350].shape)
    b[200, g["lower_teeth_and_gums"], 1] = 3.
    b[201, g["lower_lip"], 1] = 3.
    b[202, g["upper_lip"] | g["lower_lip"], 2] = -1.
    b[203, g["lower_teeth_and_gums"], 0] = 4.
    b[204, g["lower_lip"] | g["upper_lip"], 0] = 5.
    b[350, g["tongue"], 2] = 1.
    r = Obj(V_rest_np=v, V_rest=torch.from_numpy(v), G=g, F_np=np.asarray(faces),
            B_exp=torch.from_numpy(b.reshape(383, -1)), tri_part_np=np.asarray(labels),
            sticky_up=torch.tensor(groups["upper_lip"]), device="cpu",
            sticky_lo=torch.tensor(groups["lower_lip"]).reshape(5, 19).flip(1).flatten())
    arch = torch.tensor(groups["lower_teeth_and_gums"])
    centre = r.V_rest[arch].mean(0)
    ref = r.V_rest[arch] - centre
    a = Obj(r=r, x=r.V_rest[torch.tensor(faces)].mean(1), part=torch.tensor(labels), b=torch.arange(len(faces)),
            legacy=Obj(mlps=[None] * 3 + [RegionalMLP(150, 20), RegionalMLP(32, 8)]))
    n = Obj(A=a, arch=arch, arch_c=centre, arch_ref=ref, localfit=torch.linalg.pinv(ref),
            inc0=torch.tensor([5., 72., -89.]), axis=torch.tensor([1., 0., 0.]), maxilla=torch.tensor([0., -1.13, 0.]),
            archdelta=torch.zeros(4), upper=torch.tensor(groups["upper_teeth_and_gums"]),
            lip=r.sticky_up[:4], norm=torch.full((383,), 1.45), disp_scale=1.)
    n.adj, n.wt = neighborhood(r)
    n.oral_rest = r.V_rest[n.lip]
    n.drift = torch.nn.Linear(16, 5)
    torch.nn.init.zeros_(n.drift.weight)
    torch.nn.init.zeros_(n.drift.bias)
    n.articulate = lambda v: Dental.articulate(n, v)
    n.control_slices = [slice(0, 100), slice(100, 200), slice(0, 350), slice(200, 382)]
    n.control_pts = [r.sticky_up[:3]] * 4
    n.parts = [Obj(mapper=Map(sl.stop - sl.start + 9, 2, "cpu"), vertices=n.lip,
                   offset=torch.zeros(2, 12), wv=torch.ones(4, 1)) for sl in n.control_slices]
    keys = ["blink", "squeeze", "squint", "smile_eye", "up", "down", "wide", "right", "left", "high", "low", "jaw_mid", "jaw_full", "closed", "teeth", "grin", "laugh", "kiss", "oh", "wrath", "curl", "clench"]
    actions = {k: np.zeros(383, "f") for k in keys}
    actions.update(xr=np.zeros((68, 383), "f"), names=np.arange(68))
    actions["xr"][[25, 26], 203] = [1., -1.]
    actions["xr"][[53, 54], 204] = [1., -1.]
    for k, amp in (("jaw_mid", .8), ("jaw_full", 2.5), ("teeth", .4), ("grin", 1.), ("laugh", 1.9)):
        actions[k][200:202] = amp
    actions["kiss"][202] = .86
    return n, actions


def test_banks_use_take_relative_coordinates_and_reject_check_rows():
    cap = _capture()
    np.testing.assert_array_equal(bank(cap, 8, 37), cap.e[1322])
    np.testing.assert_array_equal(bank(cap, 7, 32), cap.e[1261])
    with pytest.raises(ValueError, match="Held-out"):
        bank(cap, 1, 0, 2)
    with pytest.raises(ValueError, match="interval"):
        bank(cap, 5, 239, 240)


def test_contact_is_differentiable_and_articulation_changes_height():
    net, actions = _fixture()
    crown = Crown(net)
    stop = Bite(net, crown)
    e = torch.from_numpy(np.stack([actions["closed"], actions["jaw_full"]])).requires_grad_()
    v = body(net, e)
    heights = measure(net, v)
    assert heights[1, 0] > heights[0, 0] + 4.
    loss = (heights[:, 0] + crown.violation(v) + stop.cost(v)).sum()
    grad, = torch.autograd.grad(loss, e)
    assert torch.isfinite(grad).all() and grad[:, 200].abs().min() > .1


def test_full_opening_fit_keeps_wet_gap_and_leaves_small_openings_alone():
    net, actions = _fixture()
    # The lower arch rises into the soft tissue while the lower lip stays down.
    actions["laugh"][200] = 0.
    actions.update(jaw_companion=np.zeros(182, "f"), signed_effort=True)
    initial = _controller(actions)
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        companion = balance_opening(net, initial, Crown(net), steps=12)
    finally:
        torch.set_num_threads(original)
    changed = _controller(dict(actions, jaw_companion=companion))
    before, after = [c(jaw=1., smile=1.)[0] for c in (initial, changed)]
    np.testing.assert_array_equal(before[:200], after[:200])
    np.testing.assert_array_equal(before[350:], after[350:])
    with torch.no_grad():
        pair = measure(net, body(net, torch.from_numpy(np.stack([before, after]))))
    assert pair[1, 0] > pair[0, 0] + 2.
    assert abs(pair[1, 2] - pair[0, 2]) < .3
    for q in (dict(jaw=.79, smile=1.), dict(jaw=1., smile=-1.),
              dict(jaw=1., smile=1., pucker=.7), dict(jaw=1., smile=1., tongue=1.)):
        np.testing.assert_array_equal(initial(**q)[0], changed(**q)[0])


def test_full_lower_fit_nonzero_and_scoped_to_mouth():
    net, actions = _fixture()
    cap = _capture()
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        fields = lower_controls(None, cap, actions, net=net, jaw_steps=1, bridge_steps=1, lateral_steps=2)
    finally:
        torch.set_num_threads(original)
    assert len(fields) == 9 and not set(actions).intersection(fields)
    assert fields["jaw_surface"].shape == (11, 6, 182)
    assert fields["purse_lower"].shape == (5, 3, 182)
    assert fields["lateral_axes"].shape == (16, 182)
    assert fields["jaw_companion"].shape == fields["lip_pressure"].shape == (182,)
    np.testing.assert_array_equal(fields["jaw_surface"][:, 0], 0.)
    np.testing.assert_array_equal(fields["lip_pressure"], cap.e[154:170, 200:382].mean(0))
    assert np.linalg.norm(fields["lateral_axes"], axis=1).min() > 1e-6
    assert np.linalg.norm(fields["jaw_companion"]) > 1e-5
    before, after = _controller(actions), _controller(dict(actions, **fields))
    for j in (0., .32, .85, 1.):
        np.testing.assert_array_equal(before(jaw=j)[0], after(jaw=j)[0])
        for p in (0., 1.):
            a = after(jaw=j, pucker=p, smile=.56)[0]
            b = after(jaw=j, pucker=p, smile=.56, jaw_x=-.77, mouth_x=.63)[0]
            np.testing.assert_array_equal(a[:200], b[:200])
            np.testing.assert_array_equal(a[382:], b[382:])
            assert np.linalg.norm(a - b) > 1e-5
