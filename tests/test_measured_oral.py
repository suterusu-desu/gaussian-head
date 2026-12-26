# SPDX-License-Identifier: MIT
"""Synthetic fixtures for full-view dental calibration and its installed runtime."""

from types import SimpleNamespace as Box

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.measured_oral import carrier, clearance, exposure, prepare
from gaussian_head_actor.raw.measured_oral.__main__ import calibrate, offsets
from gaussian_head_actor.volumetric.context import AssetContext
from gaussian_head_actor.volumetric.oral_field import configure, install
from gaussian_head_actor.volumetric.oral_field.reference import estimate
from gaussian_head_actor.volumetric.oral_field.runtime import signature


class Finish(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.contact = Box(upper_rim=torch.tensor([0]), lower_rim=torch.tensor([1]))

    def forward(self, net, vertices, result):
        return result


def fixture(path):
    def arch(y):
        return np.stack(np.meshgrid(np.linspace(-8, 8, 5), y, np.linspace(-2, 1, 4)), -1).reshape(-1, 3)

    high = arch(np.linspace(-8, 0, 5))
    low = arch(np.linspace(0.5, 7, 5))
    sides = [[19, 1, 7], [19, 4, 11], [19, 5, 6]]
    rest = np.vstack([np.zeros((2, 3)), high, low, sides]).astype("f")
    jaw = torch.arange(2 + len(high), len(rest) - 3)
    teeth = np.zeros(len(rest), bool)
    teeth[2:-3] = True
    rig = Box(F=torch.arange(len(rest) - 3, len(rest))[None], V_rest_np=rest, G={"teeth": teeth})
    pivot = torch.from_numpy(rest)[jaw].mean(0)
    net = Box(
        A=Box(r=rig),
        arch=jaw,
        arch_c=pivot,
        enamel_finish=Finish(),
        localfit=torch.linalg.pinv(torch.from_numpy(rest)[jaw] - pivot),
    )
    origin = estimate(net)
    net.inc0 = torch.from_numpy(origin)
    xyz = (
        np.array(
            [
                [0, -3, 0],
                [1, 1, 0],
                [1, 1, 8],
                [19, 2, 10],
                [1, -3, -6],
                [1, 2, -7],
                [17, 2, 12],
                [1, -55, 23],
            ],
            "f",
        )
        + origin
    )
    part = np.array([9, 10, 11, 8, 4, 5, 10, 0], np.int64)
    mask = part != 0
    net.A.x = torch.from_numpy(xyz)
    net.A.b = torch.zeros(len(xyz), dtype=torch.long)
    net.A.part = torch.from_numpy(part)
    profile = np.empty((2, 129, 4), "f")
    profile[0] = [-5.0, 1.0, 0.0, 1.0]
    profile[1] = [1.5, 5.0, 0.0, 1.0]
    crown = np.zeros((mask.sum(), 16), "f")
    crown[:2, :3] = origin + np.array([[1.0, -2.1, -0.75], [0.7, 2.0, -0.75]])
    crown[:2, 3:12] = np.diag([0.10, 0.24, 0.08]).ravel()
    crown[:2, 12:] = [0.81, 0.77, 0.74, 0.70]
    bundle = {
        "version": 2,
        "origin": origin,
        "mask": mask,
        "cloud": signature(xyz[mask], part[mask].astype("i")),
        "profile": profile,
        "crown": crown,
        "occlusion": np.zeros(mask.sum(), "f"),
        "irradiance": np.array([[0.7, 0.10, 0.04, 0.02, 0.08], [0.5, 0.08, 0.23, 0.02, 0.01]], "f"),
        "tint": np.zeros((2, 3, 5), "f"),
        "bounce": np.array([0.25, 5.0, 10.0, 15.0, 0.24], "f"),
        "wet_index": np.array([2]),
        "wet_rgb": np.array([[0.4, 0.18, 0.19]], "f"),
        "wet_weight": np.ones(1, "f"),
        "lining_layout": signature(xyz, part),
        "lining_index": np.array([3]),
        "lining_bary": np.array([[0.2, 0.5, 0.3]], "f"),
        "lining_face": rig.F.numpy().copy(),
        "lining_color": np.array([[0.22, 0.06, 0.05]], "f"),
        "lining_weight": np.array([1.0], "f"),
    }
    stage = Box(
        net=net,
        ctx=AssetContext(calibration={"oral_field": path}),
        control=Box(d={"jaw_surface": np.full((2, 2), 0.25, "f")}),
    )
    field = (
        net.A.x,
        torch.eye(3).repeat(len(xyz), 1, 1),
        torch.full((len(xyz),), 0.55),
        torch.full((len(xyz), 3), 0.73),
    )

    def pose(amount):
        sign, cos = float(np.sin(amount * 0.30)), float(np.cos(amount * 0.30))
        R = torch.tensor([[1.0, 0.0, 0.0], [0.0, cos, sign], [0.0, -sign, cos]])
        ctr = pivot + torch.tensor([0.0, 15.0 * amount, -1.0 * amount])
        v = torch.from_numpy(rest.copy())
        v[jaw] = (v[jaw] - pivot) @ R + ctr
        v[0, 1], v[1, 1] = -5.0 * amount, 17.0 * amount
        v[-1, 1] += 6.0 * amount
        return v, R, ctr

    return stage, bundle, field, pose


def test_visible_arch_support_is_continuous_through_closure_and_reversal(tmp_path):
    file = tmp_path / "rigid.npz"
    stage, bundle, field, pose = fixture(file)
    np.savez(file, **bundle)
    net = stage.net
    original = stage.control.d["jaw_surface"]
    configure(stage)
    assert stage.control.d["jaw_surface"] is original
    assert len(net.enamel_finish._forward_hooks) == 1
    hard = torch.from_numpy(bundle["crown"])
    first = None
    light = []
    for amount in [0.0, 0.15, 0.40, 0.55, 0.85, 1.0, 0.55, 0.0]:
        v, R, ctr = pose(amount)
        out = net.enamel_finish(net, v, field)
        x, C, o, c = out
        torch.testing.assert_close(x[0], hard[0, :3])
        torch.testing.assert_close(x[1], (hard[1, :3] - net.arch_c) @ R + ctr)
        torch.testing.assert_close(C[1], R.T @ hard[1, 3:12].reshape(3, 3) @ R)
        torch.testing.assert_close(o[:2], hard[:2, 12])
        torch.testing.assert_close(x[3], torch.from_numpy(bundle["lining_bary"])[0] @ v[-3:])
        assert torch.linalg.eigvalsh(C[3]).min() > 0
        torch.testing.assert_close(x[[2, 4, 5, 6, 7]], field[0][[2, 4, 5, 6, 7]])
        for a, b in zip(out, field, strict=True):
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a[-1], b[-1], rtol=0, atol=0)
        light.append(float(c[0, 1]))
        if first is None:
            first = out
    assert light[0] < light[5] and light[3] == light[6]
    for a, b in zip(first, out, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize(
    "bad",
    [
        "version",
        "jaw",
        "wall",
        "triangle",
        "bary",
        "color",
        "tint",
        "wet",
        "pressure",
        "sparse",
        "layout",
    ],
)
def test_reject_invalid_measurement_before_install(tmp_path, bad):
    file = tmp_path / "unsafe.npz"
    stage, package, _, _ = fixture(file)
    if bad == "version":
        package["version"] = 2.25
    elif bad == "jaw":
        package["jaw_surface"] = np.zeros(2)
    elif bad == "wall":
        package["lining_index"][0] = 7
    elif bad == "triangle":
        package["lining_face"][0, 0] += 1
    elif bad == "bary":
        package["lining_bary"][0, 0] = 0.4
    elif bad == "color":
        package["lining_color"][0, 0] = np.inf
    elif bad == "tint":
        package["tint"][1, 1, 1] = 0.9
    elif bad == "wet":
        package["wet_index"][0] = 0
    elif bad == "pressure":
        package["bounce"][2] = 17.0
    elif bad == "sparse":
        package["crown"][0, 12] = 0
    elif bad == "layout":
        stage.net.A.x[-1, 0] += 0.3
    np.savez(file, **package)
    with pytest.raises(ValueError):
        install(stage, file)
    assert not stage.net.enamel_finish._forward_hooks
    assert not hasattr(stage, "_fitted_oral")
    np.testing.assert_array_equal(stage.control.d["jaw_surface"], 0.25)


@pytest.mark.parametrize("lower", [False, True])
def test_estimate_margin_from_known_full_sensor_projection(lower):
    # 4 pixels/mm, a one-millimetre incisal displacement, dark interior.
    image = np.zeros((128, 128, 3), "u1")
    image[slice(68, None) if lower else slice(0, 68)] = [205, 185, 170]
    feature = np.zeros(31, "f")
    feature[22:] = np.eye(3).ravel()
    frame = {
        "raw": image,
        "K": np.array([[40, 0, 64], [0, 40, 64], [0, 0, 1]], "f"),
        "W": np.eye(4, dtype="f"),
        "metric": feature,
    }
    frame["W"][2, 3] = 10.0
    x = np.linspace(-7, 7, 53, dtype="f")
    positions = np.column_stack([x, np.zeros((len(x), 2), "f")])
    chart = {
        "x": x,
        "xyz": positions[None],
        "normal": np.tile([0.0, 0.0, 1.0], (len(x), 1)),
        "margin": np.zeros(len(x), "f"),
        "uniform": np.ones((1, len(x)), "f"),
    }
    n, lo, center, hi = exposure.margin(frame, chart, np.zeros(3, "f"), lower)
    assert n == len(x) and hi - lo < 0.05 and abs(center - 1.0) < 0.15


def test_registration_uses_independent_exposed_takes_only():
    names = [
        "group",
        "up_count",
        "up_n",
        "up_spread",
        "up_delta",
        "lo_count",
        "lo_n",
        "lo_spread",
        "lo_delta",
        "lip",
        "gap",
        "width",
        "top",
    ]
    d = np.zeros(116, [(name, "f") for name in names])
    d["group"] = np.repeat([1, 2, 3], [8, 8, 100])
    d["lip"], d["gap"], d["width"], d["top"] = 2.0, 16.0, 45.0, -6.0
    for prefix in ["up", "lo"]:
        d[prefix + "_count"], d[prefix + "_n"] = 90, 100
        d[prefix + "_delta"] = np.where(d["group"] == 3, 2.0, 1.0)
    np.testing.assert_allclose(offsets(d), [1.0 + 0.5 / 3] * 2)
    with pytest.raises(ValueError, match="incisal"):
        offsets(d[:16])


def test_wall_quadrature_reuses_only_low_dose_original_triangles():
    p = np.array([[22.0, 65.0, -70.0], [22.0, 62.0, -67.0], [22.0, 68.0, -67.0]])
    tag = np.array([8] * 7 + [0])
    dose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 15.0])
    lining = carrier.wall_layout(
        np.array([[0, 1, 2]]), p, tag, np.zeros(8, "i"), dose, np.zeros((8, 3), "f")
    )
    np.testing.assert_array_equal(lining["index"], np.arange(6))
    np.testing.assert_allclose(lining["bary"].sum(1), 1.0)
    with pytest.raises(ValueError, match="No usable"):
        carrier.wall_layout(
            np.array([[0, 1, 2]]), p, tag, np.zeros(8, "i"), dose + 1.0, np.zeros((8, 3), "f")
        )


def test_confirm_local_intrusion_with_independent_open_jaws():
    x = np.linspace(-20.0, 20.0, 161, dtype="f")
    group = np.repeat([0, 1], [12, 9])
    positions = np.broadcast_to(np.where(group[:, None] == 1, 1.25, -0.75), (len(group), len(x))).copy()
    excess = (x > -18.0) & (x < -13.0)
    positions[:, excess] -= 1.75
    strength = np.ones_like(positions)
    look = np.column_stack((0.35 * group, group * 0.0, np.ones_like(group)))
    shift = clearance.consensus(x, strength, positions, group, look)
    assert np.min(shift) < -1.65
    assert np.count_nonzero(shift[x > -10.0]) == 0
    # Neither an extended single take nor a second take at the same yaw
    # identifies an extra row independently.
    assert not clearance.consensus(x, strength, positions, group * 0, look).any()
    assert not clearance.consensus(x, strength, positions, group, look * 0.0).any()
    positions[group == 1, :] += np.where(excess, 1.75, 0.0)
    assert not clearance.consensus(x, strength, positions, group, look).any()


def test_detached_island_needs_angular_and_contiguous_gap_evidence():
    y = np.arange(-8.0, 1.0, 0.2, dtype="f")
    n = 35
    support = np.ones((len(y), n), "f")
    chart = {"y": y, "margin": np.zeros(n, "f"), "uniform": support}
    support[24:30, 5:11] = 0.0
    support[24, 23:29] = 0.0
    support[28, 23:29] = 0.0
    shift = np.zeros(n, "f")
    np.testing.assert_array_equal(clearance.primary(chart, shift), shift)
    shift[:] = -0.65
    result = clearance.primary(chart, shift)
    assert result[8] < -2.9
    np.testing.assert_array_equal(result[23:29], shift[23:29])


def test_reject_non_training_rows_and_stale_outputs(tmp_path):
    survey = Box(train=np.array([1, 2, 3]))
    with pytest.raises(ValueError, match="check frame"):
        next(prepare.Survey.samples(survey, [1, 4]))
    (tmp_path / "old").touch()
    with pytest.raises(ValueError, match="fresh"):
        calibrate(Box(output=tmp_path))


def opposed_fixture(path):
    from gaussian_head_actor.volumetric.oral_field.opposed import PRIOR

    stage, payload, state, pose = fixture(path)
    a = stage.net.A
    rim = a.r.F[0].clone()
    a.r.F = torch.stack([rim, rim.roll(1), rim.roll(2), torch.tensor([2, 3, 4])])
    a.b = torch.tensor([3, 3, 3, 0, 3, 1, 3, 3, 2])
    a.part = torch.cat([a.part, torch.tensor([8])])
    state = tuple(torch.cat([x, x[3:4]]) for x in state)
    a.x = state[0]
    payload.update(
        version=3,
        mask=np.r_[payload["mask"], False],
        lining_layout=signature(a.x.numpy(), a.part.numpy()),
        opposed=np.array(PRIOR, "f"),
        strain_index=np.array([5, 8]),
        strain_rim=rim.numpy(),
        strain_face=a.r.F[[1, 2]].numpy(),
        strain_shade=np.ones(2, "f"),
        strain_side=np.array([0, 1]),
        strain_arc=np.array([1.5, -3.0], "f"),
        strain_area=np.ones(2, "f"),
        strain_table=np.tile(np.array([0.31, 0.12, 0.11], "f"), (2, 33, 1)),
        strain_count=np.array([2]),
        strain_patch=np.array([8, 6]),
        strain_patch_face=a.r.F[[2, 3]].numpy(),
        strain_weight=np.ones(2, "f"),
        strain_anchor=np.full((2, 3), 1 / 3, "f"),
    )
    return stage, payload, state, pose


def test_opposed_contact_preserves_rig_rigid_frames_and_wide_activation(tmp_path):
    path = tmp_path / "opposed.npz"
    stage, payload, state, pose = opposed_fixture(path)
    np.savez(path, **payload)
    configure(stage)
    net = stage.net
    assert len(net.enamel_finish._forward_hooks) == 1
    module = stage._fitted_oral[0]
    previous = None
    for amount in (0.0, 0.08, 0.17, 1.0, 0.0):
        v, _, _ = pose(amount)
        if amount == 1.0:
            v[1, 1] = 21.0
            v[-3:] = torch.tensor([[-36, 1, 1], [0, 29, 1], [36, 1, 1]], dtype=v.dtype)
        ref = v.clone()
        center = v[net.arch].mean(0)
        rotation = net.localfit @ (v[net.arch] - center)
        shift = module.pressure(net.enamel_finish, net, v, center, rotation)
        assert (shift > 0.0) == (amount < 0.17)
        result = net.enamel_finish(net, v, state)
        x, cov, opacity, color = result
        torch.testing.assert_close(v, ref, rtol=0, atol=0)
        torch.testing.assert_close(x[0], module.xyz[0])
        moving = (module.xyz[1] - net.arch_c) @ rotation + center - shift * rotation[1]
        torch.testing.assert_close(x[1], moving)
        torch.testing.assert_close(cov[1], rotation.T @ module.shape[1] @ rotation)
        torch.testing.assert_close(opacity[:2], module.alpha)
        assert torch.linalg.eigvalsh(cov).min() > 0 and torch.isfinite(color).all()
        shift_norm = torch.linalg.vector_norm((x - state[0])[[6, 8]], dim=1)
        if amount == 1.0:
            assert (shift_norm > 0).all() and (shift_norm <= 1.9).all()
        else:
            assert not shift_norm.any()
        for src, dst in zip(state, result, strict=True):
            torch.testing.assert_close(src[7], dst[7], rtol=0, atol=0)
        if previous is None:
            previous = result
    for a, b in zip(previous, result, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize(
    "bad", ["coef", "unknown", "rim", "alias", "hard", "wrong-face", "side", "patch", "arc", "wall"]
)
def test_reject_opposed_payload_without_partial_installation(tmp_path, bad):
    file = tmp_path / "bad.npz"
    stage, payload, _, _ = opposed_fixture(file)
    if bad == "coef":
        payload["opposed"][4] = 0.0
    elif bad == "unknown":
        payload["strain_unexpected"] = np.zeros(3)
    elif bad == "rim":
        payload["strain_rim"][0] = 0
    elif bad == "alias":
        payload["strain_patch"][:] = 8
    elif bad == "hard":
        payload["strain_patch"][1] = 1
    elif bad == "wrong-face":
        payload["strain_patch_face"][0, 0] += 1
    elif bad == "side":
        payload["strain_side"][0] = 2
    elif bad == "patch":
        payload["strain_anchor"][1, 0] = 0.8
    elif bad == "arc":
        payload["strain_arc"][0] = np.nan
    elif bad == "wall":
        payload["strain_index"][1] = 3
    np.savez(file, **payload)
    with pytest.raises(ValueError):
        configure(stage)
    assert not stage.net.enamel_finish._forward_hooks
    assert not hasattr(stage, "_fitted_oral")
