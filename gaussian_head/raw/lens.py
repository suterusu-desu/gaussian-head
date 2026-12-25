"""Measure the lens of the performance clips against the neutral head.

The performances are clips of their own and need not share the lens of the orbit
that they were solved with. Landmarks of the face hardly show the difference: a
nearer camera narrows the jaw a little, and the expression absorbs it. Hair, ears
and neck lie deeper and move by many pixels. On frames with a resting face this
renders the neutral splats from several distances and lays the face of each render
over the face of the photograph. Two errors are left, of the whole picture and of
the outline of the face, and the distance with the smallest product of both wins.
The picture alone would follow hair that lies differently in the two clips, at the
cost of the jaw. All takes share one lens, and held-out frames are not used.

The gaze clip counts as one more take. Its camera stands still like those of the
performances, so it was solved with the lens of the orbit as well. The three
expression sweeps move the camera, and that already gave them a lens of their own.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FACTORS = np.geomspace(0.45, 1.4, 14)
# Outline of the face below the eyes, where the depth of a landmark shows.
OUTLINE = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152]
OUTLINE += [377, 400, 378, 379, 365, 397, 288, 361, 323, 454]


def nearer(W, K, center, factor, size=1.0, shift=(0.0, 0.0)):
    """Cameras at `factor` times their distance from `center`, with a lens to match.

    The center keeps its place and size in the picture, up to a correction of the
    size by `size` and of the place by `shift` pixels.
    """
    W, K = np.array(W, float), np.array(K, float)
    away = W[:, :3, :3] @ center
    x = away + W[:, :3, 3]
    lens = factor * np.diag(K)[:2]
    pixel = x[:, :2] / x[:, 2:] * np.diag(K)[:2] + shift
    z = x[:, 2:] * factor / np.reshape(size, (-1, 1))
    W[:, :3, 3] = np.concatenate((pixel * z / lens, z), 1) - away
    K[(0, 1), (0, 1)] = lens
    return W, K


def resting_views(turn, rest, takes, count=7):
    """Resting frames of each take, spread evenly over the directions of the head."""
    views = []
    for _, a, b in takes:
        ids = a + np.flatnonzero(rest[a:b])
        ids = ids[np.argsort(turn[ids], kind="stable")]
        pick = np.linspace(0, len(ids) - 1, min(count, len(ids))).round().astype(int)
        views.append(np.unique(ids[pick]))
    return views


def laid_over(render, photo, face, seen):
    """The render moved so that its face covers the face of the photograph."""
    import cv2

    A = cv2.estimateAffinePartial2D(face, seen, method=cv2.LMEDS)[0]
    if A is None:
        raise ValueError("The rendered face does not match the photograph")
    size = photo.shape[1], photo.shape[0]
    fill = tuple(int(v) for v in photo[2, 2])
    moved = cv2.warpAffine(render, A, size, flags=cv2.INTER_LINEAR, borderValue=fill)
    inside = cv2.warpAffine(np.ones(render.shape[:2], "u1"), A, size) > 0
    return moved, inside, A


def compare(draw, find, photos, views, W, K, center, factors):
    """Log error of each view (rows) at each factor, and the similarities.

    The error is the product of two mean squares, of the colors over the whole
    subject and of the distances between landmarks of the outline.
    """
    import cv2

    errors, moves = [], []
    for j in views:
        photo, seen = photos(j), find(photos(j))
        subject = np.abs(photo.astype(int) - photo[2, 2]).max(2) > 12
        region = cv2.dilate(subject.astype("u1"), np.ones((15, 15), "u1")) > 0
        misses, apart = [], []
        for factor in factors:
            w, k = nearer(W[j : j + 1], K, center, factor)
            render = draw(w[0], k, photo[2, 2])
            face = find(render)
            moved, inside, A = laid_over(render, photo, face, seen)
            miss = (face @ A[:, :2].T + A[:, 2] - seen)[OUTLINE]
            apart.append(np.square(miss).sum(1).mean())
            misses.append(((moved.astype(float) - photo) ** 2).mean(2))
            region &= inside
            moves.append(A)
        color = [miss[region].mean() for miss in misses]
        errors.append(np.log(color) + np.log(apart))
    return np.array(errors), np.reshape(moves, (len(views), len(factors), 2, 3))


def lowest(factors, errors):
    """Factor at the bottom of a curve of errors, from a parabola around its best sample."""
    i = int(np.argmin(errors))
    if i in (0, len(factors) - 1):
        raise ValueError("The lens lies outside the distances that were tried")
    x, y = np.log(factors[i - 1 : i + 2]), errors[i - 1 : i + 2]
    a, b, _ = np.polyfit(x - x[1], y, 2)
    return float(np.exp(x[1] - b / (2 * a)))


def measure(draw, find, photos, views, W, K, center, factors=FACTORS):
    """Shared factor of the distance, size and shift of each take, and the factor of each take alone."""
    curves = [
        compare(draw, find, photos, ids, W, K, center, factors)[0].mean(0)
        for ids in views
        if len(ids)
    ]
    # Every take counts the same, whatever the light in it adds to its errors.
    factor = lowest(factors, np.mean(curves, 0))
    alone = []
    for curve in curves:
        try:
            alone.append(lowest(factors, curve))
        except ValueError:
            alone.append(np.nan)
    moves = np.full((len(views), 3), np.nan)
    for row, ids in zip(moves, views):
        if len(ids):
            A = compare(draw, find, photos, ids, W, K, center, [factor])[1][:, 0]
            x = W[ids, :3, :3] @ center + W[ids, :3, 3]
            pixel = x[:, :2] / x[:, 2:] * np.diag(K)[:2] + K[:2, 2]
            shift = np.einsum("nij,nj->ni", A[:, :, :2], pixel) + A[:, :, 2] - pixel
            row[0] = np.median(np.hypot(A[:, 0, 0], A[:, 1, 0]))
            row[1:] = np.median(shift, 0)
    # A take without a resting face gets the correction of the others.
    moves = np.where(np.isnan(moves), np.nanmedian(moves, 0), moves)
    return factor, moves[:, 0], moves[:, 1:], np.array(alone)


def calibrate(data, out, cloud):
    """Give `aligned.npz` the lens of the performances and the cameras that go with it."""
    import torch

    from ..volumetric.train.data import SplitSpec
    from ..volumetric.train.freespace import _draw_freespace
    from .identity import soften, turn
    from .prediction import resting_frames, segments
    from .tracking import Landmarks

    paths = out / "aligned.npz", out / "fit4.npz"
    fits = []
    for path in paths:
        with np.load(path) as file:
            fits.append(dict(file))
    takes, gaze = segments(), fits[1]
    count = len(fits[0]["W"])
    # A second run starts from the solved cameras again.
    solved = [f.get("solved_W", f["W"]) for f in fits]
    W, K = np.concatenate(solved), fits[0].get("solved_K", fits[0]["K"])
    if not np.allclose(gaze.get("solved_K", gaze["K"]), K):
        raise ValueError("The gaze clip was not solved with the performances")
    with np.load(data["subject"]) as subject:
        vertices, rest = subject["v"], resting_frames(fits[0]["e"], subject["basis"])
    rest &= ~SplitSpec().dyn_check()
    # The lids move with a look up or down. Those frames carry an expression.
    still = gaze["valid"] & (gaze["u"][:, :383] == 0).all(1)
    still[SplitSpec.stereo_check(np.flatnonzero(gaze["valid"]))] = False
    rest = np.concatenate((rest, still))
    takes = [*takes, (len(takes) + 1, count, len(W))]
    anchors = np.loadtxt(data["landmarks"])
    corners = vertices[anchors[36:48, ::2].astype(int)] * anchors[36:48, 1::2, None]
    center = corners.sum(1).mean(0)
    with np.load(cloud) as file:
        splats = [torch.tensor(file[k], device="cuda") for k in "xqsocH"]

    def draw(w, k, ground):
        w, k = (torch.tensor(v, dtype=torch.float32, device="cuda") for v in (w, k))
        ground = torch.tensor(ground / 255.0, dtype=torch.float32, device="cuda")
        with torch.no_grad():
            picture = _draw_freespace(splats, w, k, ground).clamp(0, 1)
        return (picture * 255).round().byte().cpu().numpy()

    detector = Landmarks(data["mesh_tflite"])
    find = lambda im: detector.detect(soften(im))[0][:468]
    frames = np.load(out / "training.npy", "r"), np.load(out / "raw4.npy", "r")
    photos = lambda j: np.array(frames[0][j] if j < count else frames[1][j - count])
    with np.load(out / "features.npz") as features:
        xy = np.concatenate((features["xy"], gaze["xy"]))
    views = resting_views(turn(xy), rest, takes)
    factor, size, shift, alone = measure(draw, find, photos, views, W, K, center)
    moved, lens = np.array(W), nearer(W[:1], K, center, factor)[1]
    for (_, a, b), s, d in zip(takes, size, shift):
        moved[a:b] = nearer(W[a:b], K, center, factor, s, d)[0]
    # Frames between two gazes have no camera.
    empty = count + np.flatnonzero(~gaze["valid"])
    moved[empty] = W[empty]
    parts = np.split(moved, [count])
    for path, fit, old, new in zip(paths, fits, solved, parts):
        fit |= {"solved_W": old, "solved_K": K, "lens": np.array(factor)}
        fit |= {"W": new.astype(old.dtype), "K": lens.astype(K.dtype)}
        partial = path.with_suffix(".partial.npz")
        np.savez(partial, **fit)
        partial.replace(path)
    print(
        "lens",
        K[0, 0].round(1),
        "->",
        lens[0, 0].round(1),
        "factor",
        round(factor, 3),
        "of each take",
        alone.round(3),
        "size",
        size.round(3),
        flush=True,
    )


def main():
    from .tracking import read_config

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--out", type=Path, required=True, help="Folder of the solved capture"
    )
    parser.add_argument(
        "--cloud", type=Path, required=True, help="cloud.npz of the neutral head"
    )
    args = parser.parse_args()
    calibrate(read_config(args.config), args.out, args.cloud)


if __name__ == "__main__":
    main()
