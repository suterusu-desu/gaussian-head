# SPDX-License-Identifier: MIT
"""CPU controls for calibrated 3DGS optical thickness and matched body transport."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.silhouette import transfer
from gaussian_head_actor.volumetric.context import file_sha256
from gaussian_head_actor.volumetric.silhouette import (
    Body, Visibility, configure, direction_score, sheet_response,
)
from gaussian_head_actor.volumetric.silhouette.contour import distance_and_radius, fit, lobe
from gaussian_head_actor.volumetric.silhouette.evidence import (
    Evidence, optical_excess, sheet_model, transmission,
)
from gaussian_head_actor.volumetric.silhouette.refine import pack
from gaussian_head_actor.volumetric.skin_neck import Collar, _collar_rotation


def test_density_is_additive_even_beyond_saturation():
    a = torch.tensor([0.5, 0.6, 0.0, 0.5, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    pixel = torch.tensor([0, 0, 0, 1, 2, 2, 2, 2, 2, 2])
    tr = torch.tensor([[0.92, 0.4, 0.95]])
    excess, replay = optical_excess(a, pixel, tr)
    torch.testing.assert_close(replay, torch.tensor([[0.8, 0.5, 0.999999]]))
    assert excess[0] > 0 and excess[1] > excess[0] and not excess[2] and not excess[3]
    assert (excess[4:] > 2.0).all()
    other, replay2 = optical_excess(a.flip(0), pixel.flip(0), tr)
    torch.testing.assert_close(replay, replay2)
    torch.testing.assert_close(excess, other.flip(0))


def test_backing_change_is_not_a_material_change():
    bg, plate = torch.tensor([0.15, 0.16, 0.18]), torch.tensor([0.8, 0.81, 0.82])
    alpha = torch.tensor([0.0, 0.28, 1.0])[:, None]
    same = alpha * torch.tensor([0.1, 0.16, 0.12])
    photo, target = [same + (1.0 - alpha) * x for x in (plate, bg)]
    t, w = transmission(photo, target, plate, bg)
    torch.testing.assert_close(t, 1.0 - alpha[:, 0])
    assert (w > 0.99).all()
    photo[1, 2] += 0.3
    assert transmission(photo, target, plate, bg)[1][1] < 0.2


def test_area_law_preserves_filaments_and_respects_visibility_votes():
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(5, 1)
    s = torch.tensor([
        [1.0, 0.012, 2.0], [0.014, 0.012, 1.8], [1.0, 0.012, 2.0],
        [1.0, 0.012, 2.0], [1.0, 1.0, 1.0],
    ])
    supported = torch.ones(5)
    votes = torch.tensor([20, 20, 20, 1, 20])
    actual = Evidence(supported, supported, supported, supported, votes, votes)
    free = torch.tensor([1, 1, 0, 1, 1], dtype=torch.bool)
    i, inv, risk = sheet_model(q, s, torch.eye(4)[None], free, actual)
    assert i.tolist() == [0] and risk.item() > 0.999
    normal = torch.tensor([[0.0, 1.0, 0.0]])
    edge = torch.tensor([[0.0, 0.0, 1.0]])
    torch.testing.assert_close(sheet_response(normal, inv), torch.ones(1))
    assert sheet_response(edge, inv).item() < 1e-7


def test_extent_uses_covariance_gradient_and_pixel_centers():
    dist = np.mgrid[:20, :18][0].astype("f") - 10
    x = np.float32([[0, 0, 10], [0.25, 0.25, 10], [0.0, -15.0, 10]])
    K = np.float32([[20, 0, 9.5, 0], [0, 10, 10.5, 0], [0, 0, 1, 0]])
    axes = np.float32([np.diag([3.0, 0.2, 0.1])] * 3)
    d, s = distance_and_radius(x, axes, K, dist)
    np.testing.assert_allclose(d[:2], [0.0, 0.25])
    assert np.isnan(d[2]) and abs(float(s[0]) - 0.2) < 1e-6


def test_lobe_predicts_unseen_directions_and_excludes_absent_evidence():
    a = np.linspace(-np.pi, np.pi, 110, endpoint=False)
    v = np.float32(np.column_stack([np.sin(a), np.zeros_like(a), np.cos(a)]))
    d = 15.0 * v[None, :, 0]
    x = np.zeros((1, 3), "f")
    c = lobe(x, v[::2], d[:, ::2], np.zeros_like(d[:, ::2]))
    ray = torch.from_numpy(v[1::2])
    score = direction_score(ray, torch.from_numpy(c).expand(len(ray), -1))
    assert (score[ray[:, 0] > 0.5] > 0.7).all()
    assert (score[ray[:, 0] < -0.5] < -0.7).all()
    fallback = lobe(x, v, np.full_like(d, np.nan), np.zeros_like(d))
    np.testing.assert_allclose(fallback[0, 0], -1.3, atol=1e-5)


def test_contour_fit_reads_only_selected_training_frames():
    calls = []

    class Sequence:
        def __init__(self, plate):
            self.plate = plate

        def __getitem__(self, i):
            assert i in {0, 2}
            calls.append(i)
            photo = np.full((32, 32, 3), self.plate, np.uint8)
            photo[10:23, 10:23] = 79
            return photo

    f = dict(part=np.array([1]), x=np.float32([[1.0, 1.0, 1.0]]),
             q=np.float32([[1.0, 0.0, 0.0, 0.0]]), s=np.ones((1, 3), "f"))
    W = np.tile(np.eye(4, dtype="f"), (3, 1, 1))
    W[:, 2, 3] = 6.0
    K = np.tile(np.eye(3, dtype="f"), (3, 1, 1))
    fit(f, np.ones(1, "f"), W, K, Sequence(210), Sequence(0), np.array([0, 2]), np.zeros(3, "f"))
    assert calls == [0, 0, 2, 2]
    with pytest.raises(ValueError, match="visible foreground"):
        fit(f, np.ones(1, "f"), W, K, Sequence(210), Sequence(210), np.array([0, 2]), np.zeros(3, "f"))


def test_dense_transfer_requires_identical_fixed_data():
    a = {k: torch.arange(3) for k in "xqsocH"}
    a.update(part=torch.tensor([0, 1, 1]), parents=torch.tensor([1, 2, 3]))
    src = torch.tensor([0, 0, 1, 2, 0])
    b = {k: x[src] for k, x in a.items()}
    np.testing.assert_array_equal(transfer(a, b, src), [-1, 2, 3])
    b["x"][3] = 13
    with pytest.raises(ValueError, match="fixed x"):
        transfer(a, b, src)


def example():
    layer = Visibility(torch.tensor([0]), torch.eye(3)[None], torch.ones(1),
                       torch.tensor([1, 2]), torch.zeros(2, 16), torch.ones(2))
    x = torch.tensor([[1.0, 0.0, 1.0], [0.0, 160.0, 25.0], [22.0, 115.0, 20.0]])
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1)
    s = torch.ones_like(x)
    return layer, SimpleNamespace(
        x=x, q=q, s=s, part=torch.ones(3, dtype=torch.long), o=torch.ones(3),
        opa=torch.ones(3), c=torch.zeros_like(x), H=torch.zeros(3, 15, 3), low_order_H=torch.zeros(3, 15, 3),
        cov0=torch.eye(3).repeat(3, 1, 1), R=torch.eye(3).repeat(3, 1, 1),
    )


def test_pullback_tracks_torso_differential_at_partial_and_full_weight():
    layer, A = example()
    rig = Collar(A)
    pose = torch.tensor([14.0, -10.0, 7.0, 2.0, 4.0, -3.0])
    body = Body(layer, rig, pose)
    x = A.x[layer.terminal]
    camera = torch.tensor([230.0, 838.0, -1100.0])
    y, _ = rig(A.x, A.cov0, pose)
    r = _collar_rotation(pose) - rig.eye
    J = rig.eye + rig.weight[:, :, None] * r + ((x - rig.pivot) @ r.T + pose[3:])[:, :, None] * rig.gradient
    assert 0.0 < rig.weight[1] < 1.0
    expected = torch.linalg.solve(J, (camera - y[layer.terminal])[:, :, None]).squeeze(2)
    actual = body.pull_back(x, camera - x)
    torch.testing.assert_close(torch.nn.functional.normalize(actual), torch.nn.functional.normalize(expected))


def test_binding_checks_ownership_before_material_mutation(tmp_path):
    layer, A = example()
    rest = A.rest_path = tmp_path / "rest.pt"
    rest.write_bytes(b"rest volume")
    archive = tmp_path / "support.npz"
    stage = SimpleNamespace(net=SimpleNamespace(A=A), ctx=SimpleNamespace(calibration={"silhouette": archive}))
    idx = torch.tensor([0])
    repaired = [getattr(A, k)[idx] for k in "xqsocH"]
    repaired[3].fill_(0.47)
    data = pack(layer, idx, repaired, np.arange(3))
    np.savez(archive, version=1, rest=file_sha256(rest), **data)
    A.part[1] = 0
    with pytest.raises(ValueError, match="articulated"):
        configure(stage)
    assert A.o[0].item() == 1.0
    A.part[1] = 1
    rest.write_bytes(b"another volume")
    with pytest.raises(ValueError, match="Wrong rest"):
        configure(stage)
    rest.write_bytes(b"rest volume")
    configure(stage)
    assert A.opa[0] == A.o[0] == 0.47
    assert torch.equal(A.opa[1:], torch.ones(2))
    with pytest.raises(ValueError, match="already"):
        configure(stage)
