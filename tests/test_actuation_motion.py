"""Exercise the signed live controller on a synthetic bounded smile/jaw fit."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gaussian_head.raw.lower import _controller

from gaussian_head.raw.actuation_motion import _protect_lips, regularize_jaw


def _rig():
    groups = ("upper_lip", "lower_lip", "lower_teeth_and_gums")
    tags = {name: np.arange(15) // 5 == i for i, name in enumerate(groups)}
    x = 4 + np.tile(np.arange(-18, 19, 9), 3)
    mesh = np.column_stack((x, np.repeat([65, 75, 84], 5), np.full(15, -90)))
    basis = torch.zeros(383, 15, 3)
    basis[220, 2, 2] = 1.0
    return SimpleNamespace(B_exp=basis.flatten(1), V_rest_np=mesh, G=tags)


def _actions():
    names = (
        "jaw_mid jaw_full closed teeth grin laugh kiss oh clench curl right left low high "
        "smile_eye wrath squint wide blink squeeze up down"
    )
    data = {key: np.zeros(383, "f") for key in names.split()}
    j = np.array([0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    s = np.array([0.0, 0.15, 0.5, 0.75, 1.0])
    table = np.zeros((len(j), len(s), 182), "f")
    table[..., 0] = (0.8 + 3.6 * j[:, None] ** 5) * s  # clips during combined action
    table[..., 1] = s
    data.update(
        jaw_from_rest=True,
        signed_effort=True,
        jaw_knots=j,
        smile_knots=s,
        jaw_surface=table,
        jaw_companion=np.zeros(182, "f"),
        xr=np.zeros((68, 383), "f"),
        names=np.arange(68).astype(str),
    )
    data["jaw_mid"][202] = 0.3
    data["jaw_full"][202] = 0.5
    data["jaw_companion"][2] = 0.2
    data["xr"][30, 201] = 0.1
    return data


def test_live_sweeps_keep_extremes_and_reduce_acceleration():
    data = _actions()
    before = _controller(data)
    after = _controller({**data, **regularize_jaw(_rig(), data)})
    axis = np.linspace(0.0, 1.0, 81)
    for j in axis:
        for s in (-0.5, 0.0):
            np.testing.assert_array_equal(before(jaw=j, smile=s)[0], after(jaw=j, smile=s)[0])
    for j in (0.0, 1.0):
        np.testing.assert_allclose(before(jaw=j, smile=1.0)[0], after(jaw=j, smile=1.0)[0], atol=1e-6)

    def acceleration(ctrl, commands):
        poses = [ctrl(jaw=j, smile=s)[0] for j, s in commands]
        return np.linalg.norm(np.diff(poses, n=2, axis=0), axis=1).max()

    for sweep in (
        [(j, 1.0) for j in axis],
        [(1.0, s) for s in axis],
        [(0.5, s) for s in (-0.025, 0.0, 0.025)],
    ):
        assert acceleration(after, sweep) < 0.65 * acceleration(before, sweep)


def test_protects_inward_motion_without_changing_other_modes():
    delta = np.zeros((2, 1, 182))
    delta[:, 0, 0] = 0.1
    delta[1, 0, 20] = 0.4
    corrected = delta - _protect_lips(_rig(), delta)
    np.testing.assert_array_equal(corrected[0], delta[0])
    np.testing.assert_array_equal(corrected[..., 0], delta[..., 0])
    assert abs(corrected[1, 0, 20]) < 0.2


@pytest.mark.parametrize("error", ["signed", "axis", "neutral", "nonfinite"])
def test_rejects_invalid_calibration(error):
    data = _actions()
    if error == "signed":
        data["signed_effort"] = False
    elif error == "axis":
        data["jaw_knots"][2] = data["jaw_knots"][1]
    elif error == "neutral":
        data["jaw_surface"][1, 0, 0] = 1.0
    else:
        data["jaw_surface"][1, 1, 0] = np.nan
    with pytest.raises(ValueError):
        regularize_jaw(_rig(), data)
