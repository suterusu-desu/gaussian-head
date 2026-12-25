# SPDX-License-Identifier: MIT
"""Synthetic checks of the spectral, microrelief, lip and eye optics ports."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix, diags

from gaussian_head.mesh import skin_optics as so
from gaussian_head.mesh._support import dermis, optics
from gaussian_head.mesh._support.micro import Micro, relief, slope_energy


def grid(n=41):
    ids = np.arange(n * n).reshape(n, n)
    quads = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), -1)
    pairs = so.edges(quads.reshape(-1, 4))
    i, j = np.r_[pairs, pairs[:, ::-1]].T
    a = coo_matrix((np.ones(len(i)), (i, j)), shape=(n * n, n * n)).tocsr()
    return pairs, diags(1 / np.asarray(a.sum(1)).ravel()) @ a, ids


def test_spectrum_broadcasts_and_keeps_scalar_results():
    mel = np.array([[0.04, 0.06], [0.08, 0.10]])
    out = dermis.spectrum(mel=mel, blood=0.02)
    assert out.shape == (2, 2, 3)
    np.testing.assert_allclose(out[1, 0], dermis.spectrum(mel=0.08, blood=0.02))
    assert np.all(np.diff(out.reshape(4, 3), axis=0) < 0)
    with pytest.raises(ValueError):
        dermis.spectrum(mel=np.array([0.1, 1.2]))


def test_chromophores_separate_dye_from_shading():
    red = 0.3
    basis = dermis.chromophore_basis(red)
    assert np.all(basis < 0) and basis[1, 1] < 1.5 * basis[0, 1]
    truth = np.array([[0.2, 0.0], [0.0, 0.3], [-0.15, 0.1]])
    dye, grey = dermis.chromophores(truth @ basis.T, red, noise=1e-4)
    np.testing.assert_allclose(dye, truth, atol=0.01)
    np.testing.assert_allclose(grey, 0, atol=0.01)
    dye, grey = dermis.chromophores(np.full((1, 3), -0.1), red)
    assert np.all(abs(dye) < 0.01) and grey[0] == pytest.approx(-0.1, abs=0.01)


def test_chromophore_gain_is_relative_and_bounded():
    q = np.array([[0.0, 0.0], [0.3, 0.0], [0.0, 0.3], [9.0, 9.0]])
    gain = dermis.chromophore_gain(q, 0.3, limit=0.3)
    np.testing.assert_allclose(gain[0], 1, atol=2e-3)
    assert gain[2, 0] > gain[2, 1] and np.all(gain[1] < 1)
    assert np.all(abs(np.log(gain)) <= 0.301)


def test_lean_keeps_slope_energy_once():
    slopes = np.random.default_rng(3).normal(0, 0.15, (96, 96, 2))
    mean, lost = dermis.lean(slopes, 1.5)
    total = (slopes**2).sum(-1).mean()
    assert (mean**2).sum(-1).mean() + lost.mean() == pytest.approx(total, rel=0.02)
    np.testing.assert_allclose(dermis.narrow(dermis.widen(0.4, 0.02), 0.02), 0.4)
    assert dermis.narrow(0.3, 1.0, floor=0.26) == pytest.approx(0.26)


def test_partition_total_lobe_survives_a_coarser_atlas():
    rng = np.random.default_rng(5)
    slopes = rng.normal(0, 0.09, (256, 256, 2))
    inside = np.ones((256, 256), bool)
    lobe = np.full((256, 256), 0.47)
    for sigma in (0.4, 1.0, 2.0):
        mean, rough, _ = so.partition(
            slopes, lobe, inside, window=24, texel_sigma=sigma
        )
        seen = (rough**4).mean() + (mean**2).sum(-1).mean()
        assert seen == pytest.approx(0.47**4, rel=0.03)


def test_microrelief_matches_the_source_statistics_and_tiles():
    height, cavity = relief(1024)
    assert slope_energy(height, 0.05) == pytest.approx(0.00865, rel=0.12)
    assert cavity.mean() == pytest.approx(0.12783, rel=0.05)
    step = np.abs(np.diff(height, axis=1)).mean()
    assert np.abs(height[:, 0] - height[:, -1]).mean() < 1.3 * step
    np.testing.assert_array_equal(height, relief(1024)[0])


def test_micro_lookup_is_anchored_and_band_limited():
    field = Micro(512)
    rng = np.random.default_rng(1)
    p = rng.uniform(-80, 80, (60000, 3))
    n = rng.normal(size=p.shape)
    n /= np.linalg.norm(n, axis=1)[:, None]
    h, cavity, lost = field(p, n)
    assert lost == 0 and abs(cavity.mean()) < 0.01
    assert h.std() == pytest.approx(field.height_mm, rel=0.12)
    np.testing.assert_allclose(field(p[::-1], n[::-1])[0], h[::-1], atol=1e-7)
    coarse, _, lost = field(p, n, footprint=0.8)
    assert coarse.std() < h.std() and 0 < lost <= field.variance


def test_clear_shadow_fills_a_line_and_keeps_a_broad_tone():
    pairs, adj, ids = grid()
    y, x = np.mgrid[:41, :41]
    base = np.log([0.30, 0.17, 0.11]) + 0.004 * (x - 20)[..., None]
    line = 0.5 * np.exp(-(((y - 20) / 1.6) ** 2))
    dark = base - line[..., None] * [0.8, 1.05, 1.1]
    zone = np.ones(41 * 41)
    out, weight = so.clear_shadow(dark.reshape(-1, 3), zone, pairs, adj, steps=5)
    inner = ids[20, 8:33]
    assert abs(out[inner] - base.reshape(-1, 3)[inner]).max() < 0.06
    assert weight[ids[4]].max() < 0.05
    kept, _ = so.clear_shadow(dark.reshape(-1, 3), 0 * zone, pairs, adj, steps=5)
    np.testing.assert_array_equal(kept, dark.reshape(-1, 3))


def test_lip_layer_keeps_the_measured_core_and_softens_the_edge():
    _, adj, _ = grid()
    y = np.repeat(np.arange(41) - 20.0, 41) * 0.4
    lip = (y > 0).astype(float)
    skin, rose = np.log([0.30, 0.17, 0.11]), np.log([0.21, 0.07, 0.06])
    tone = np.where(lip[:, None] > 0, rose, skin)
    zero = np.zeros(len(y))
    out, cover = so.lip_layer(tone, lip, y, zero, zero, adj)
    np.testing.assert_allclose(out[y > 3], tone[y > 3], atol=1e-6)
    np.testing.assert_allclose(out[y < -4], tone[y < -4], atol=1e-6)
    assert np.all(np.diff(cover.reshape(41, 41)[:, 20]) >= 0)
    green = out.reshape(41, 41, 3)[:, 20, 1]
    assert abs(np.diff(green)).max() < 0.75 * abs(rose[1] - skin[1])


def test_stroma_is_periodic_structure():
    density, height = optics.stroma(5)
    assert density.shape == height.shape == (160, 1024)
    seam = abs(density[:, 0] - density[:, -1]).mean()
    assert seam < 1.5 * abs(np.diff(density, axis=1)).mean()
    assert 0.22 < density.min() and density.max() < 2 and np.ptp(height) > 0.5


def test_capillaries_branch_outside_the_iris():
    fine, deep = optics.capillaries(512, 3)
    y, x = (np.indices(fine.shape) + 0.5) / 512 * 26.18 - 13.09
    inside = np.hypot(x, y) < 5.6
    assert not fine[inside].any() and fine.max() > 0.3 and deep.max() > 0.1
    clear = optics.vessel_transmission(np.zeros(2), np.zeros(2))
    np.testing.assert_array_equal(clear, 1)
    red, green, blue = optics.vessel_transmission(0.4, 0.2)
    assert red > green and abs(green - blue) < 0.12


def test_corneal_focus_bends_light_away_and_adds_none():
    image, axis = optics.corneal_focus(0.6)
    x, y = np.meshgrid(axis, axis)
    disc = np.hypot(x, y) < 1
    assert image[disc & (x > 0.3)].mean() > image[disc & (x < -0.3)].mean()
    # Light collected by the dome over the open disc of the same tilt.
    assert image.sum() * (axis[1] - axis[0]) ** 2 < 1.35 * np.pi
    k = optics.focus_slope()
    assert 0 < k <= 0.45
    assert abs((k * x[disc]).sum()) < 1e-9
