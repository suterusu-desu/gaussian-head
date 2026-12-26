# SPDX-License-Identifier: MIT
"""Synthetic checks on brow transport, clearance and GNM carrier packets."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric import upper_material as material
from gaussian_head_actor.volumetric import upper_motion as upper
from gaussian_head_actor.volumetric.base_rig import SCLERA_SIDE_INDICES


def calibration():
    field = np.zeros((2, 135, 161, 3), "f")
    y = np.arange(-90, 45, dtype="f")
    field[0, :, :, 1] = (-6.0 * np.exp(-(((y + 22.0) / 8) ** 2)))[:, None]
    field[1, :, :, 1] = (4.0 * np.exp(-(((y + 24.0) / 11) ** 2)))[:, None]
    eyes = np.array([[34.0, 4.0, -75.0], [-26.0, 4.0, -75.0]], "f")
    return {
        "subject": np.array("4" * 64),
        "source": np.array("b" * 64),
        "version": np.array(1),
        "eyes": eyes,
        "motion": field,
        "irradiance": np.full((2, 190, 301), -0.18, "f"),
        "lids": np.array([[[-1.0, 0.74], [-1.0, 0.74]], [[0.55, -1.1], [0.55, -1.1]]], "f"),
    }


def test_identify_follows_roles_and_not_paths():
    d = {"subject": "b", "actions": "a", "calibration/general": "c"}
    ctx = SimpleNamespace(actor_hashes=d.copy)
    key = upper.identity(ctx)
    d["calibration/upper_motion"] = "e"
    assert upper.identity(ctx) == key
    d["actions"], d["subject"] = d["subject"], d["actions"]
    assert upper.identity(ctx) != key


@pytest.mark.parametrize(
    "bad", ("motion", "shape", "source", "subject", "lids", "eyes", "jump", "version", "extra")
)
def test_invalid_archive(bad):
    d = calibration()
    upper.validate(d, "4" * 64)
    if bad == "motion":
        d[bad][0, 1, 1, 1] = np.nan
    elif bad == "shape":
        d["irradiance"] = d["irradiance"][:1]
    elif bad in ("source", "subject"):
        d[bad] = np.array("z" * 64 if bad == "source" else "a" * 64)
    elif bad == "eyes":
        d[bad] = d[bad][::-1]
    elif bad == "lids":
        d[bad][1, 1, 0] = 8.0
    elif bad == "jump":
        d["motion"][0, 10, 2, 1] = 6.0
    else:
        d[bad] = np.array(7)
    with pytest.raises(ValueError):
        upper.validate(d, "4" * 64)


def test_separate_semantic_sides_and_full_squint():
    q = {
        "brow": -1.0,
        "brow_r": 0.64,
        "wide_l": 0.78,
        "blink_r": 0.6,
        "squint": 1.0,
        "jaw": 0.2,
        "gaze_y": 11.0,
    }
    base, signal = upper.semantic(q)
    assert base == {"squint_l": 1.0, "squint_r": 1.0, "jaw": 0.2, "gaze_y": 11.0, "blink_r": 0.6}
    np.testing.assert_allclose(signal, [-1.0, 0.64, 0.78, 0.0, 0.0, 0.6])
    assert upper.semantic({"brow": -1.0, "squint": 0.45})[0]["squint_l"] == 0.0
    assert upper.semantic({"brow": 0.0, "squint": 0.31})[0]["squint_l"] == pytest.approx(0.31)


def test_openxr_preserves_asymmetric_residuals_and_binocular_gaze():
    q = np.zeros(68, "f")
    q[[1, 12, 16, 17, 22, 23, 24, 28, 29, 57, 59]] = [
        0.9,
        0.75,
        0.8,
        0.7,
        0.9,
        0.24,
        0.44,
        0.2,
        1.0,
        0.4,
        0.7,
    ]
    source = q.copy()
    base, signal = upper.xr(q)
    np.testing.assert_allclose(signal, [0.4, -0.9, 0.7, 0.0, 0.75, 0.0])
    q[[1, 22, 57, 59]] = [0.0, 0.5, 0.0, 0.0]
    np.testing.assert_allclose(base, q)
    assert source[57] > 0.0
    for row in (np.zeros(67), np.full(68, np.nan)):
        with pytest.raises(ValueError):
            upper.xr(row)


class Controls:
    names = tuple(f"c{i}" for i in range(68))

    def __call__(self, q=None):
        q = q or {}
        out = np.zeros(612, "f")
        out[[17, 150, 420, 610]] = [
            q.get("brow", 0.0),
            q.get("wide", 0.0),
            q.get("jaw", 0.0),
            q.get("joy", 0.0),
        ]
        return out, np.zeros(2, "f")

    def openxr(self, w, gaze=None):
        packet = np.zeros(606, "f")
        packet[:68] = w
        return packet, np.array([[1.0, 2.0], [2.0, 3.0]], "f") if gaze is None else gaze


def test_packet_preserves_nominal_pca_and_clears_state_on_old_poses():
    ctrl = upper.Driver(Controls())
    packet, _ = ctrl(brow=1.0, wide=0.69, jaw=0.6, joy=0.83)
    buf = np.zeros(6, "f")
    carrier = ctrl.unpack(packet, buf)
    assert packet[17] == 1 and carrier[17] == 0.0
    assert carrier[420] == pytest.approx(0.6) and carrier[610] == pytest.approx(0.83)
    np.testing.assert_allclose(buf, [1.0, 1.0, 0.69, 0.69, 0.0, 0.0])
    raw = np.arange(383, dtype="f")
    assert ctrl.unpack(raw, buf) is raw
    assert not buf.any()
    packet, eyes = ctrl.openxr({"c1": 0.72, "c24": 0.5})
    assert eyes.shape == (2, 2)
    assert ctrl.unpack(packet, buf)[24] == 0.5 and buf[1] == pytest.approx(-0.72)
    for v in (1.1, -0.01, np.nan):
        packet[-1] = v
        with pytest.raises(ValueError):
            ctrl.unpack(packet, buf)
        assert not buf.any()


def scene():
    data = calibration()
    x = np.array(
        [
            [34.0, -17.0, -90.0],
            [-26.0, -17.0, -90.0],
            [34.0, 0.0, -88.0],
            [34.0, 8.0, -88.0],
            [34.0, 4.0, -87.0],
            [33.0, -40.0, -89.0],
            [3.0, -56.0, -72.0],
            [4.0, 43.0, -94.0],
        ],
        "f",
    )
    parts = np.array([0, 0, 2, 3, 7, 1, 0, 0])
    v = np.zeros((17821, 3), "f")
    v[: len(x)] = x
    for eye, indices in zip(data["eyes"], SCLERA_SIDE_INDICES.values(), strict=True):
        v[list(indices)] = eye
    names = ("skin_exterior", "eyelid_keepabove", "eye_interiors")
    groups = {k: np.zeros(len(v), bool) for k in names}
    groups["skin_exterior"][:5] = True
    groups["eye_interiors"][4] = True
    signal = torch.zeros(6)
    layer = material.Transport(data, signal, x, parts, v, groups)
    state = torch.from_numpy(x), torch.eye(3).repeat(len(x), 1, 1), torch.ones(len(x)), torch.ones(len(x), 3)
    return layer, state, torch.from_numpy(v)


def test_moving_brows_bound_to_cage_keep_eyes_hair_and_lower_face():
    layer, state, v = scene()
    layer.signal[:] = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    (x, c, a, color), posed = layer(state, v)
    assert x[0, 1] < state[0][0, 1] - 5.0
    assert torch.equal(x[1], state[0][1])
    assert x[2, 1] < state[0][2, 1] and x[3, 1] > state[0][3, 1]
    pivot = torch.tensor([34.0, 4.0, -75.0])
    torch.testing.assert_close((x[2:4] - pivot).norm(dim=1), (state[0][2:4] - pivot).norm(dim=1))
    torch.testing.assert_close(x[:5], posed[:5])
    assert torch.equal(x[4:], state[0][4:]) and torch.equal(posed[4:], v[4:])
    assert a is state[2] and (color[0] < 1.0).all()
    assert torch.equal(color[4:], state[3][4:]) and torch.equal(c[4:], state[1][4:])


def test_contact_returns_to_native_lids_and_pure_blink_is_identity():
    layer, state, v = scene()
    layer.signal[2:5] = 1.0
    (x, _, _, _), _ = layer(state, v)
    torch.testing.assert_close(x[2:4], state[0][2:4])
    layer.signal[:4] = 0.0
    moved, new_v = layer(state, v)
    assert all(torch.equal(a, b) for a, b in zip(moved, state, strict=True))
    assert torch.equal(v, new_v)


def test_jacobian_under_conflicting_controls_and_winks():
    layer, _, _ = scene()
    for a, b, left, right in product((-1.0, 0.0, 1.0), (-1.0, 0.0, 1.0), (0.0, 1.0), (0.0, 1.0)):
        v = torch.tensor([[max(a, 0.0), max(b, 0.0)], [max(-a, 0.0), max(-b, 0.0)], [left, right]])
        shift, j, gain = layer.volume.pose(v, torch.tensor([1.0 - left, 1.0 - right]))
        assert torch.isfinite(shift).all() and torch.isfinite(gain).all()
        assert (torch.linalg.det(j) > 0.0).all()


def test_orbital_binding_never_extends_to_the_lower_face_or_back_of_the_head():
    d = calibration()
    d["version"] = np.array(2)
    with pytest.raises(ValueError, match="irradiance"):
        upper.validate(d, "4" * 64)
    d["irradiance"] = np.zeros((2, 251, 301), "f")
    d["irradiance"][1, 205:240] = -0.12
    d["motion"][1, 100:130, :, 0] = -1.3
    upper.validate(d, "4" * 64)
    pos = np.array([[34, 30, -85], [30, 46, -90], [39, 30, -40], [19, 28, -85]], "f")
    b = material.bind(d, pos, np.array([True, True, True, False]), True)
    assert b["ids"].tolist() == [0]
    layer = material.Sites(b, "cpu")
    drive = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    shift, jac, gain = layer.pose(drive, torch.zeros(2))
    assert shift[0, 0] == pytest.approx(-1.3)
    assert 0.85 < gain.item() < 0.95 and torch.linalg.det(jac).item() > 0.0


def test_true_row_order_across_the_brow_and_lid_during_press_and_blink():
    """Check the moved centres directly, independently of the bounded covariance transform."""
    from gaussian_head_actor.raw.upper_cheek import compress

    data = calibration()
    data["version"] = np.array(2)
    data["irradiance"] = np.zeros((2, 251, 301), "f")
    y = np.arange(-90, 45, dtype="f")
    # This observed displacement would invert adjacent rows at the lid transition.
    press = 4.7 * np.exp(-(((y + 13.1) / 6.4) ** 2))
    data["motion"][1, :, :, 1] = press[:, None]
    data["motion"][1, :, :, 1] *= np.clip((-y[:, None] - 5) / 4, 0, 1)
    rows = np.arange(-22, 5, 0.125, dtype="f")
    pos = np.stack((np.full_like(rows, 34), rows + 4, np.full_like(rows, -88)), 1)
    raw = material.bind(data, pos, np.ones(len(pos), bool), False)
    data["motion"][1] = compress(data["motion"][1])
    upper.validate(data, "4" * 64)
    arrays = material.bind(data, pos, np.ones(len(pos), bool), False)

    def spacing(layer, close):
        weights = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.69]])
        v = torch.from_numpy(pos).clone()
        v[layer.ids] += layer.pose(weights, torch.tensor([close, 0.0]))
        return v[:, 1].diff().min().item()

    live = material.Sites(arrays, "cpu", independent=True)
    for close in (0.0, 0.5, 1.0):
        assert spacing(live, close) > 0.01
    # The untreated measurement alone folds the rows, even with independent contact.
    assert spacing(material.Sites(raw, "cpu", independent=True), 1.0) < 0.0
    assert spacing(material.Sites(raw, "cpu", independent=False), 1.0) < 0.0
