"""Synthetic full calibration and finite-difference tests for the oral optical operator."""

from types import SimpleNamespace as Obj

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.oral import _protocol, calibrate
from gaussian_head_actor.raw.oral_pigment import incisal_edges
from gaussian_head_actor.raw.oral_rays import Rays, project_rays, tone
from gaussian_head_actor.volumetric.context import file_sha256
from gaussian_head_actor.volumetric.loader import _extract_enamel_hashes
from gaussian_head_actor.volumetric.oral import SublingualFinish


def test_depth_order_and_occluder_transmission_jacobian():
    x = torch.tensor([[0., 0., 4.], [0., 0., 2.]])
    W = torch.eye(4)
    K = torch.tensor([[2., 0., .5], [0., 2., .5], [0., 0., 1.]])
    op = np.array([.6, .5])
    rgb = np.array([[.3, .2, .2], [.72, .80, .66]])
    bg = np.array([.06, .02, .01])
    rays = project_rays(x, torch.eye(3).repeat(2, 1, 1), torch.from_numpy(op), W, K, (0, 0, 1, 1), .09)
    np.testing.assert_array_equal(rays.index, [1, 0])
    a = rays.compose(op, rgb, bg)
    np.testing.assert_allclose(a.image[0], .5 * rgb[1] + .3 * rgb[0] + .2 * bg)
    gain = np.array([1., 1.2])
    jac, cover = a.design(np.arange(2), gain, 2)
    for k in range(2):
        shifted = op.copy()
        shifted[k] *= 1 + 1e-4
        b = rays.compose(shifted, rgb, bg)
        np.testing.assert_allclose((b.coverage - a.coverage) / 1e-4, cover[:, k].toarray().ravel(), atol=1e-6)
        np.testing.assert_allclose(tone(b.image - a.image) / 1e-4, jac[:, k].toarray().ravel(), atol=1e-6)
        shifted = rgb.copy()
        shifted[k] += 1.e-4 * gain[k]
        b = rays.compose(op, shifted, bg)
        np.testing.assert_allclose(tone(b.image - a.image) / 1e-4, jac[:, 2 + k].toarray().ravel(), atol=1e-6)


def test_isolated_sparse_pixels_and_supported_enamel_edges():
    rays = Rays((1, 4), np.array([0, 2, 2]), np.array([0, 0, 1]), np.ones(3))
    a = rays.compose(np.array([.8, .5]), np.ones((2, 3)), 0.)
    np.testing.assert_allclose(a.coverage, [.8, 0., .9, 0.])
    target = np.zeros((20, 24, 3), "f")
    target[:10] = .79
    alpha, weight = incisal_edges(target, np.ones((20, 24)))
    assert alpha[9, 12] == 1 and alpha[10, 12] == 0 and weight[10, 12] > .5
    assert incisal_edges(target, np.zeros((20, 24)))[1].sum() == 0.


def _sequence():
    lengths = np.array([192, 240, 240, 240, 240, 77, 56, 64, 42])
    ends = lengths.cumsum()
    return Obj(ranges=list(zip(ends - lengths, ends)), check=np.zeros(ends[-1], bool))


def test_protocol_tracks_local_held_take_indices_and_blocks_holdouts():
    seq = _sequence()
    photos, boost, views, wet = _protocol(seq)
    assert 1347 in wet and 1339 in boost and 1303 in photos
    assert len(views) == 41 and len(wet) == 30 and len(photos) == 14
    seq.check[1303] = True
    with pytest.raises(ValueError, match="held-out"):
        _protocol(seq)


def _fixture():
    points, faces, colors, groups = [], [], [], []

    def grid(tag, xs, ys, z, color):
        for a, y in enumerate(ys):
            for b, x in enumerate(xs):
                i = len(points)
                points.append([x + 5., y, z + .029 * x**2])
                if a and b:
                    j = i - len(xs)
                    faces.extend([[j - 1, i, j], [i - 1, i, j - 1]])
                    groups.extend([tag, tag])
                    colors.extend([color, color])

    grid(9, np.linspace(-9, 9, 21), np.linspace(66, 70, 8), -92., [.75, .69, .66])
    grid(10, np.linspace(-9, 9, 21), np.linspace(77, 80, 8), -89., [.66, .62, .63])
    grid(11, np.linspace(-11, 11, 23), np.linspace(71.5, 75.5, 6), -78., [.57, .23, .23])
    grid(0, np.linspace(-29, 29, 14), [99., 103.], -80., [.63, .38, .29])
    grid(8, np.linspace(-24, 24, 20), [64., 72., 74., 82.], -71., [.08, .04, .02])
    grid(4, np.linspace(-13, 13, 20), [70.5, 71.], -98., [.54, .15, .1])
    grid(5, np.linspace(-13, 13, 20), [74.6, 75., 75.5, 76.], -98., [.54, .15, .1])
    v, f, tags = torch.tensor(points, dtype=torch.float32), np.asarray(faces), torch.tensor(groups)
    x = v[f].mean(1)
    n = len(f)
    color = torch.tensor(colors)
    r = Obj(F_np=f, V_rest=v, V_rest_np=v.numpy(), B_exp=torch.zeros(383, 3 * len(v)))
    a = Obj(part=tags, b=torch.arange(n), x=x, c=color, I=torch.eye(3), r=r, face=torch.arange(n),
            low_order_H=torch.zeros(n, 15, 3), eps=.09, bg=torch.zeros(3))
    enamel = torch.where((tags == 9) | (tags == 10))[0]
    arch = torch.tensor(np.unique(f[tags.numpy() == 10]))
    ctr = v[arch].mean(0)
    lip = torch.tensor(np.unique(f[np.isin(tags, (4, 5))])[::9])
    net = Obj(A=a, lip=lip, enamel=enamel, arch=arch, arch_c=ctr, arch_ref=v[arch] - ctr,
              localfit=torch.linalg.pinv(v[arch] - ctr), maxilla=torch.zeros(3), lighting=torch.ones((len(enamel), 1)),
              dentfeat=lambda x: torch.zeros(1), oral_rest=v[lip], parts=[], norm=torch.ones(383),
              disp_scale=1., adj=torch.arange(len(v))[:, None], wt=torch.ones(len(v), 1, 1),
              articulate=lambda p: (p, None), torso=torch.ones(6))
    field = (x, torch.eye(3).repeat(n, 1, 1) * .28, torch.full((n,), .88), color)
    net.components = lambda e, g, w: ((*field[:3], torch.eye(3).repeat(n, 1, 1),
                                       torch.zeros_like(color), torch.ones(n, 1)), v)

    def render(e, g, w):
        result = net.cavity(v, *field)
        if hasattr(net, "enamel_finish"):
            result = net.enamel_finish(net, v, *result)
        return result, None, None, v, None

    net.field = render
    seq = _sequence()
    train = set(np.concatenate([_protocol(seq)[0], _protocol(seq)[2]]))
    seq.check[:] = True
    seq.check[list(train)] = False
    count = len(seq.check)
    K = np.array([[540., 0., 50.], [0., 540., 40.], [0., 0., 1.]], "f")
    W = np.eye(4, dtype="f")
    W[:3, 3] = [-5., -74., 360.]
    frame = np.zeros((80, 100, 3), "uint8")
    frame[23:33] = [215, 202, 181]
    frame[34:45] = [158, 66, 57]
    frame[45:55] = [184, 177, 159]

    def image(i):
        assert not seq.check[i]
        return frame

    seq.image = image
    cap = Obj(sequence=seq, e=np.zeros((count, 383), "f"), g=np.zeros((count, 2), "f"),
              W=np.repeat(W[None], count, 0), K=np.repeat(K[None], count, 0), torso=np.zeros((count, 6)))
    return net, cap


def test_oral_export_roundtrip_through_sublingual(tmp_path):
    net, cap = _fixture()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        spec, paths, flags = calibrate(net, cap, tmp_path)
        result = net.field(None, None, None)[0]
    finally:
        torch.set_num_threads(threads)
    assert all(torch.isfinite(x).all() for x in result)
    assert not flags and spec["cavity"] and isinstance(net.enamel_finish, SublingualFinish)
    assert torch.all(net.torso == 1.)
    hashes = _extract_enamel_hashes(spec["enamel"])
    for k, key in (("plate", "enamel_plate"), ("dye", "enamel_dye"), ("oral_calibration", "oral_calibration")):
        assert hashes[k] == file_sha256(paths[key])
    with np.load(paths["enamel_plate"]) as d:
        assert len(d["support"]) == (~cap.sequence.check).sum()
        assert np.abs(d["bias"]).max() > 1e-4
    with np.load(paths["enamel_dye"]) as d:
        np.testing.assert_allclose(tone(d["color"]), 0., atol=1.e-6)
        assert np.abs(d["color"]).max() > 1.e-4
    with np.load(paths["oral_calibration"]) as d:
        assert len(d["enamel"]) and len(d["blade"]) and "train" not in d
        np.testing.assert_allclose(d["weight"].sum(1), 1., atol=1.e-5)
        np.testing.assert_allclose(d["budget"].sum(1), 1., atol=1.e-5)
