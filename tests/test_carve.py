"""CPU checks of the visual hull on a synthetic bust seen by two takes."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import field_cloud
from gaussian_head_actor.raw.carve import (
    BELOW_CUT,
    SUBJECT,
    below_cut,
    carve,
    matte_coverage,
    seed,
)
from gaussian_head_actor.raw.field_cloud import read_takes, reconstruct, write_npz
from gaussian_head_actor.volumetric import raster
from gaussian_head_actor.volumetric.train import freespace

SIZE, FOCAL, FAR = 160, 640.0, 900.0
HEAD, NECK = 60.0, 28.0
CUT = {"": 95.0, "v": 108.0}  # each take ends the neck elsewhere
STRAND = np.linspace((58.0, -12.0, 0.0), (84.0, -20.0, 6.0), 48)


def _camera(yaw, pitch):
    a, b = np.radians(yaw), np.radians(pitch)
    eye = FAR * np.array(
        [np.sin(a) * np.cos(b), -np.sin(b), -np.cos(a) * np.cos(b)]
    ) + (0, 20, 0)
    z = (np.array([0, 20, 0]) - eye) / FAR
    x = np.array([np.cos(a), 0, np.sin(a)])
    W = np.eye(4)
    W[:3, :3] = np.stack((x, np.cross(z, x), z))
    W[:3, 3] = -W[:3, :3] @ eye
    return W


def _neck(x, cut):
    """Signed distance of the neck, a cylinder with a flat end."""
    side = np.hypot(x[..., 0], x[..., 2]) - NECK
    return np.maximum(np.maximum(side, 30.0 - x[..., 1]), x[..., 1] - cut)


def _coverage(W, cut):
    """Antialiased coverage from the closest approach of each ray, in pixels."""
    v, u = np.mgrid[:SIZE, :SIZE] + 0.5
    ray = np.stack(((u - SIZE / 2) / FOCAL, (v - SIZE / 2) / FOCAL, np.ones_like(u)), 2)
    R, t = W[:3, :3], W[:3, 3]
    unit = ray / np.linalg.norm(ray, axis=2, keepdims=True)
    away = np.linalg.norm(np.cross(unit, t), axis=2) - HEAD
    for z in np.linspace(FAR - 110, FAR + 110, 74):
        away = np.minimum(away, _neck((ray * z - t) @ R, cut))
    p = STRAND @ R.T + t
    uv = p[:, :2] / p[:, 2:] * FOCAL + SIZE / 2
    near = np.hypot(u[..., None] - uv[:, 0], v[..., None] - uv[:, 1]).min(2)
    return np.maximum((0.5 - away * FOCAL / FAR).clip(0, 1), (0.9 - near).clip(0, 0.6))


@pytest.fixture(scope="module")
def bust():
    yaws, tilts = np.arange(0, 360, 9), np.arange(-60, 78, 6)
    W = np.stack([_camera(y, 0) for y in yaws] + [_camera(0, t) for t in tilts])
    takes = np.array([""] * len(yaws) + ["v"] * len(tilts))
    K = np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1]])
    alpha = np.stack([_coverage(w, CUT[t]) for w, t in zip(W, takes)])
    return {
        "W": W,
        "K": np.tile(K, (len(W), 1, 1)),
        "takes": takes,
        "alpha": torch.as_tensor((alpha * 255).round().astype(np.uint8)),
    }


def _carve(bust, alpha=None, takes=None, **options):
    alpha = bust["alpha"] if alpha is None else alpha
    takes = bust["takes"] if takes is None else takes
    return carve(alpha, bust["W"], bust["K"], takes, voxel=3.5, **options)


@pytest.fixture(scope="module")
def hull(bust):
    return _carve(bust)


def _inside(hull, x):
    return (hull.distance(torch.as_tensor(x, dtype=torch.float32)) <= 0).numpy()


def _solid(count=20000):
    x = np.random.default_rng(3).uniform(-120, 120, (count, 3))
    head = np.linalg.norm(x, axis=1) < HEAD
    return x, head, _neck(x, CUT[""]) < 0


# A point just off a round surface shows backdrop only to views along the surface.
# Tolerating 12% of them, 9 degrees apart, hides 10.8 + 4.5 degrees to each side,
# so the hull may swell by 1 / cos(15.3 degrees) - 1. The strand hides the backdrop
# behind it from a few more views, which keeps single voxels there.
@pytest.mark.parametrize(
    "share, swell, least", [(0.02, 0.0, 1.0), (0.12, 0.037, 0.999)]
)
def test_hull_holds_the_solid_and_little_more(bust, share, swell, least):
    hull = _carve(bust, share=share)
    x, head, neck = _solid()
    found = _inside(hull, x)
    assert found[head | neck].mean() > 0.995
    # The grid is 3.5 mm wide here and keeps every voxel a silhouette touches.
    kept = (hull.state == SUBJECT).nonzero()
    kept = (hull.origin + (kept + 0.5) * hull.voxel).numpy()
    margin = np.linalg.norm(kept, axis=1) < HEAD * (1 + swell) + 7
    margin |= _neck(kept, CUT["v"]) < NECK * swell + 9
    margin |= np.linalg.norm(kept[:, None] - STRAND, axis=2).min(1) < 9
    assert margin.mean() >= least


def test_strand_survives_frames_that_miss_it(bust, hull):
    assert _inside(hull, STRAND).mean() > 0.95
    alpha = bust["alpha"].clone()
    bare = np.stack([_coverage(bust["W"][j], CUT[""]) for j in (4, 20)])
    alpha[[4, 20]] = torch.as_tensor(np.where(bare == 0.6, 0, alpha[[4, 20]])).to(alpha)
    assert _inside(_carve(bust, alpha), STRAND).mean() > 0.95


@pytest.mark.parametrize("value", [0, 255])
def test_one_ruined_matte_changes_little(bust, hull, value):
    alpha = bust["alpha"].clone()
    alpha[7] = value
    other = _carve(bust, alpha)
    before, after = ((h.state == SUBJECT).sum().item() for h in (hull, other))
    assert abs(after / before - 1) < 0.02


def test_neck_between_two_cuts_is_kept(bust, hull):
    rng = np.random.default_rng(4)
    x = rng.uniform((-20, CUT[""] + 6, -20), (20, CUT["v"] - 3, 20), (300, 3))
    x = x[np.hypot(x[:, 0], x[:, 2]) < NECK - 2]
    assert _inside(hull, x).mean() > 0.95
    # Treating both orbits as one take loses it.
    naive = _carve(bust, takes=np.zeros(len(bust["W"])))
    assert _inside(naive, x).mean() < 0.3
    # Nothing is kept below the longer cut, and nothing in front of the neck.
    below, ahead = [0.0, CUT["v"] + 12, 0.0], [0.0, 85, -NECK - 14]
    assert not _inside(hull, [below, ahead]).any()
    # What lies below is unknown rather than empty, so it bounds no surface.
    i, j, k = ((torch.tensor(below) - hull.origin) / hull.voxel).long().tolist()
    assert hull.state[i, j, k] == BELOW_CUT


def test_cut_is_traced_only_along_the_neck():
    picture = np.zeros((120, 80), bool)
    picture[5:30, 20:60] = True  # head with a chin above the backdrop
    picture[30:50, 35:50] = True  # neck
    picture[50, 38:46] = True  # curved cut
    under = below_cut(picture)
    assert under[51:, 36:49].all() and under[50, 36]
    assert not under[:, :32].any() and not under[:, 53:].any()
    assert not (under & picture).any()
    assert not below_cut(np.zeros((8, 8), bool)).any()


def test_seeds_cover_bare_skin_but_not_the_cut(bust, hull):
    rng = np.random.default_rng(5)
    face = rng.normal(size=(6000, 3))
    face *= HEAD / np.linalg.norm(face, axis=1, keepdims=True)
    face = face[face[:, 2] < -10]
    stray = np.array([[0.0, -95, 0], [95, 40, 30]])
    points = np.concatenate((face, stray))
    colors = np.full(points.shape, 10, np.uint8)
    # A red top on a green head tells whether colors come from the right place.
    images = []
    for W, K, alpha in zip(bust["W"], bust["K"], bust["alpha"].numpy()):
        v, u = np.mgrid[:SIZE, :SIZE] + 0.5
        ray = np.stack(((u - 80) / FOCAL, (v - 80) / FOCAL, np.ones_like(u)), 2)
        ray = ray @ W[:3, :3]
        eye = -W[:3, :3].T @ W[:3, 3]
        a, b = (ray * ray).sum(2), ray @ eye
        depth = (-b - np.sqrt((b * b - a * (eye @ eye - HEAD**2)).clip(0))) / a
        top = eye[1] + depth * ray[..., 1] < -40
        images.append(np.where(top[..., None], [200, 20, 20], [20, 200, 20]))
    images = np.stack(images).astype(np.uint8)
    x, rgb = seed(hull, points, colors, images, bust["alpha"], bust["W"], bust["K"])
    assert x.dtype == points.dtype and rgb.dtype == np.uint8
    old = (rgb == 10).all(1)
    assert old.sum() == len(face)
    new, tone = x[~old], rgb[~old].astype(int)
    assert (np.linalg.norm(new, axis=1) > HEAD - 5).all()
    # The rim of the cut may gain a voxel or two, but its flat end stays bare.
    assert (new[:, 1] < CUT["v"] + 7).all()
    end = (new[:, 1] > CUT[""] - 8) & (np.hypot(new[:, 0], new[:, 2]) < NECK - 7)
    assert not end.any()
    back = np.random.default_rng(6).normal(size=(400, 3))
    back *= HEAD / np.linalg.norm(back, axis=1, keepdims=True)
    back = back[(back[:, 2] > 5) & (back[:, 1] < 20)]
    gap = np.linalg.norm(back[:, None] - x, axis=2).min(1)
    assert np.quantile(gap, 0.95) < 9
    red = tone[:, 0] > tone[:, 1]
    skin = np.linalg.norm(new, axis=1) < HEAD + 5
    assert red[skin & (new[:, 1] < -48)].all()
    assert not red[skin & (new[:, 1] > -32)].any()


def test_coverage_reads_alpha_or_restores_it_from_the_photograph():
    plate, dark = 205.0, np.array([38, 41, 46], np.float32)
    alpha = np.zeros((2, 720, 720, 1), np.float32)
    alpha[:, 200:500, 200:500] = 1.0
    alpha[:, 300:310, 500:600] = 0.4
    rgba = np.concatenate((np.zeros((2, 720, 720, 3)), alpha * 255), 3).astype(np.uint8)
    photo = np.rint((1 - alpha) * plate).repeat(3, 3).astype(np.uint8)
    matte = np.rint((1 - alpha) * dark).astype(np.uint8)
    direct = matte_coverage(rgba, photo, [1], dark / 255, "cpu")
    solved = matte_coverage(matte, photo, [1], dark / 255, "cpu")
    assert direct.dtype == solved.dtype == torch.uint8
    assert (direct.float() - solved.float()).abs().max() < 6


def _rasterize(x, q, s, o, c, W, K, width, height, **_):
    """Round splats without rotation, composited front to back in one camera."""
    p = x @ W[0, :3, :3].T + W[0, :3, 3]
    order = p[:, 2].argsort()
    uv = (p @ K[0].T)[:, :2] / p[:, 2:]
    size = K[0, 0, 0] * s.mean(1) / p[:, 2] + 0.3 + 0 * q.sum(1)
    v, u = torch.meshgrid(
        torch.arange(height) + 0.5, torch.arange(width) + 0.5, indexing="ij"
    )
    far = (torch.stack((u, v), -1)[None] - uv[:, None, None]).square().sum(-1)
    alpha = o[:, None, None] * torch.exp(-0.5 * far / size[:, None, None] ** 2)
    alpha = alpha[order]
    front = torch.cumprod(torch.cat((torch.ones_like(alpha[:1]), 1 - alpha))[:-1], 0)
    weight = alpha * front
    info = {
        "means2d": SimpleNamespace(absgrad=torch.ones(1, len(x), 2)),
        "radii": torch.ones(1, len(x)),
    }
    image = torch.einsum("nhw,nc->hwc", weight, c[order])
    return image[None], weight.sum(0)[None, ..., None], info


def test_training_moves_splats_that_lie_outside(monkeypatch):
    """Both training stages run for real, with a small rasterizer in place of gsplat."""
    for module in (raster, freespace, field_cloud):
        monkeypatch.setattr(module, "ensure_gsplat", lambda *_: (_rasterize, None))
    monkeypatch.setattr(field_cloud, "GROWTH", {2: 220, 3: 250})
    rng = np.random.default_rng(8)
    points = rng.normal(size=(260, 3)) * 14.0
    W = np.stack([_camera(yaw, 0) for yaw in range(0, 360, 45)])
    K = np.tile(np.array([[200.0, 0, 24], [0, 200, 24], [0, 0, 1]]), (8, 1, 1))
    images = np.full((8, 48, 48, 3), 205, np.uint8)
    images[:, 14:34, 14:34] = (150, 100, 80)
    colors = np.full(points.shape, 120, np.uint8)
    outside = lambda x: x[:, 0] > 12.0
    assert outside(torch.as_tensor(points)).sum() > 20
    first = reconstruct(
        W, K, points, colors, images, steps=4, holdout=(), outside=outside, device="cpu"
    )
    assert len(first["x"]) == 250
    # The last step after growth may still move a splat by a hair.
    assert first["x"][:, 0].max() < 12.5
    fit = freespace.train_freespace_3dgs(
        W,
        K,
        images,
        points,
        colors,
        init_cloud=first,
        holdout=(),
        epochs=1,
        device="cpu",
        error_budget=60,
        refine=(2, 8, 4),
        room=40,
        outside=outside,
    )
    assert len(fit["x"]) == 250 + 40
    assert fit["x"][:, 0].max() < 12.5


def test_takes_follow_the_frame_names(tmp_path):
    scene = tmp_path / "scene.npz"
    np.savez(scene, names=np.array(["0000.bmp", "0001.bmp", "v0000.bmp"]))
    assert read_takes(scene, 3).tolist() == ["", "", "v"]
    write_npz(scene, W=np.eye(4))
    assert read_takes(scene, 2).tolist() == ["", ""]
