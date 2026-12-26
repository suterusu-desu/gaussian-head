# SPDX-License-Identifier: MIT
"""Synthetic CPU calibration tests. No subject assets, renderer extension or GPU."""

from types import SimpleNamespace as Box

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.measured_oral import lining, opposed, posterior, pressure
from gaussian_head_actor.raw.measured_oral.__main__ import parser
from gaussian_head_actor.volumetric.oral_field.opposed import LOWER, UPPER


def test_mode_is_explicit():
    fields = ["--actor", "a", "--capture", "c", "--footage", "f", "--dense", "d", "--out", "o"]
    assert not parser().parse_args(fields).opposed
    assert parser().parse_args([*fields, "--opposed"]).opposed


def test_pressure_survey_observes_only_the_training_partition():
    size = 120
    train = np.flatnonzero(np.arange(size) % 7 != 0)
    group = np.repeat(np.arange(1, 5), 30)
    kind = np.where(group == 4, 2, 0)
    sequence = Box(check=~np.isin(np.arange(size), train), group=group, kind=kind)
    m = np.full((size, 31), np.nan, "f")
    m[train] = 0.0
    m[train, 13] = np.sin(train * 0.2) + 0.6
    m[train, 19] = -7.0
    m[train, 10] = 4.0
    layout = {"train": train, "metric": m, "inc0": np.zeros(3, "f")}
    labels = "row group kind top lip up_count lo_count up_spread lo_spread up_delta lo_delta width inc"
    table = np.zeros(len(train), [(k, "f") for k in labels.split()])
    table["row"], table["group"], table["kind"] = train, group[train], kind[train]
    table["top"], table["lip"], table["width"] = -5.0, 3.0, 43.0
    table["up_count"] = table["lo_count"] = 50
    selected = pressure.select(table, layout, sequence, 2, [0.0, 1.0])
    ids = selected["probes"]
    assert not np.any(sequence.check[ids])
    force = np.array([0.0, 0.55, 1.12, 1.75], "f")
    count = np.full(len(ids), 25)
    cost = np.abs(force[None] - np.maximum(0.0, 1.5 - m[ids, 13, None]))
    coef, target = pressure.fit(layout, sequence, selected, cost, count, force)
    assert np.isfinite(target).all() and target.shape == ids.shape
    assert (coef >= np.array(LOWER, "f")).all() and (coef <= np.array(UPPER, "f")).all()
    selected["probes"][0] = 0
    with pytest.raises(ValueError, match="training rows"):
        pressure.fit(layout, sequence, selected, cost, count, force)
    table["row"][0] = 0
    with pytest.raises(ValueError, match="unique training"):
        pressure.select(table, layout, sequence, 2, [0.0, 1.0])


def test_bite_score_prefers_the_observed_interval_over_closure():
    profile = np.zeros((2, 129, 4), "f")
    profile[:, :, 3] = 1.0
    profile[1, :, 0] = 3.0
    m = np.zeros(31, "f")
    m[22:] = np.eye(3).ravel()
    frame = {
        "W": np.eye(4, dtype="f"),
        "K": np.array([[40, 0, 64], [0, 40, 64], [0, 0, 1]], "f"),
        "metric": m,
        "raw": np.zeros((128, 128, 3), "u1"),
    }
    frame["W"][2, 3] = 10.0
    rays, q, length = pressure.lines(profile, np.zeros(3), frame)
    assert rays.shape == (*q.shape, 2) and np.allclose(length, 3.0)
    # The reference and the third sample have the same dark interval.
    intervals = np.array([2.0, 3.0, 2.5, 2.0, 1.0])
    light = np.where((q[None] > 0.0) & (q[None] < intervals[:, None, None]), 23.0, 180.0).astype("f")
    cost, n = pressure.score(np.repeat(light[..., None], 3, axis=-1), q, length)
    assert n == 30 and np.argmin(cost) == 2 and cost[-1] > cost[2]
    frame["K"][0, 2] = 0.0
    with pytest.raises(ValueError, match="original sensor"):
        pressure.lines(profile, np.zeros(3), frame)


def test_posterior_corroboration_is_side_specific_and_requires_extended_deficit():
    x = np.linspace(-21.0, 21.0, 191)
    y = np.linspace(-6.0, 1.0, 40)
    uniform = np.ones((len(y), len(x)))
    chart = {"x": x, "y": y, "uniform": uniform, "margin": np.zeros_like(x)}
    uniform[10, 135] = 0.0
    assert not posterior.uncovered(chart, np.ones_like(uniform)).any()
    uniform[:, x > 12] = 0.0
    assert not posterior.uncovered(chart, np.zeros_like(uniform)).any()
    result = posterior.uncovered(chart, np.ones_like(uniform))
    assert result[x > 12].min() > 0.98 and not result[x < 0].any()


def test_wet_rim_visibility_respects_intervening_tissue_and_full_sensor():
    triangle = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1]], "f")
    points = np.vstack([triangle * 2, triangle * 4])
    faces = np.arange(6).reshape(2, 3)
    pixels = np.full((7, 7, 3), 101, dtype="u1")
    frame = {"K": np.eye(3, dtype="f"), "W": np.eye(4, dtype="f"), "raw": pixels}
    hit, _ = lining.visible(points, faces, np.array([False, True]), frame)
    assert not hit.size
    hit, colors = lining.visible(points, faces, np.array([True, False]), frame)
    assert hit.size and (hit == 0).all() and np.all(colors == 101)


def test_quadrature_reproduces_interior_coordinates():
    chart = lining.simplex(17)
    np.testing.assert_allclose(chart.sum(1), 1.0)
    assert chart.min() > 0 and len(np.unique(chart, axis=0)) == len(chart)
    tri = np.tile(np.eye(3), (len(chart), 1, 1))
    np.testing.assert_allclose(lining.barycentric(chart, tri), chart, atol=1.0e-6)


def test_full_native_portrait_includes_last_sensor_line():
    height, width = 960, 720
    camera = np.eye(4, dtype="f")
    intrinsic = np.eye(3, dtype="f")
    original = np.empty((height, width, 3), "u1")
    frame = {"W": camera, "K": intrinsic, "raw": original, "row": 0}
    field = (torch.tensor([[6.0, 959.0, 1.0]]), torch.eye(3)[None], torch.ones(1), torch.ones(1, 3))
    stage = Box(field=lambda *a: field, A=Box(bg=torch.zeros(3), eps=0.065))
    cap = Box(e=[None], g=[None], torso=None)

    def integrate(points, bg, shape):
        assert len(points) == 1
        image = np.zeros((*shape, 3), "f")
        x, y = points[0, :2].astype(int)
        if 0 <= y < shape[0]:
            image[y, x] = 1.0
        return image, None, None

    result = opposed.render(Box(integrate=integrate), stage, cap, frame)
    assert result.shape == original.shape
    assert np.count_nonzero(result) == 3 and np.all(result[-1, 6] == 255)
