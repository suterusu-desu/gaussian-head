"""Supplemental registration against the reconstructed, personalized rig.

Each independent performance exposure has its own pose. In contrast, each static
orbit contributes one expression from a subset of angles, then uses that same
expression at unseen angles. A whole-clip SfM solution is a geometric cross-check
only. It never seeds the cameras, expressions or gaze used for training.
"""

from __future__ import annotations

from gaussian_head_actor.limits import FACE_LIMIT
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from .parent_pose import load_track
from .pipeline import _write
from .precision import BROWS, anatomical_precision, sensor_sigmas
from .prediction import capture_offsets
from .supplement import describe, digest, motion_hold, read, safe_folder
from .supplement_margin import Margins, closure_flags
from .supplement_prediction import key_indices, prior_intrinsic, verify
from .sweep_fit import angles, correction, oriented, project, withheld


@dataclass
class Evidence:
    X: np.ndarray
    basis: np.ndarray
    K: np.ndarray
    xy: np.ndarray
    pose_weight: np.ndarray
    expression_weight: np.ndarray
    face: np.ndarray
    lid: np.ndarray
    lip: np.ndarray

    def views(self, indices):
        return Evidence(self.X, self.basis, self.K[indices], self.xy[indices],
                        self.pose_weight[indices], self.expression_weight[indices],
                        self.face[indices], self.lid[indices], self.lip[indices])

    def points(self, e):
        return self.X + (e @ self.basis.reshape(383, -1)).reshape(*e.shape[:-1], -1, 3)

    def cameras(self, X):
        return np.stack([oriented(X, target, camera, weight) for target, camera, weight in
                         zip(self.xy, self.K, self.pose_weight, strict=True)])

    def errors(self, W, e, arches=None):
        residual = np.linalg.norm(project(W, self.points(e), self.K) - self.xy, axis=2)

        def score(mask, minimum=10):
            return np.array([np.median(row[use]) if use.sum() >= minimum else 999.0
                             for row, use in zip(residual, mask, strict=True)])

        report = dict(score=score(self.face), lid_score=score(self.lid), lip_score=score(self.lip))
        # Lip alignment alone cannot validate the position of either dental arch.
        for name, mask in (arches or {}).items():
            if mask.sum() != 11:
                raise ValueError("Expected eleven GNM v4 markers per dental arch")
            report[name + "_score"] = score((self.expression_weight > 0) & mask, minimum=4)
        return report


def evidence(rig, folder, shape, offset):
    """Landmarks and weights of one study. `offset` is where the detector sees a resting face, in mm."""
    with np.load(folder / "glr.npz") as archive:
        lm = archive["lm"]
        xy = archive["xy"].astype(float)
        sigma = sensor_sigmas(xy, archive["sigma"].astype(float), size=shape[1::-1])
    if (xy.shape != (len(xy), 729, 2) or sigma.shape != xy.shape[:2]
            or not np.isfinite(xy).all() or (lm < 0).any() or (lm >= len(rig.V_rest_np)).any()):
        raise ValueError("Invalid GLR geometry")
    X = rig.V_rest_np[lm].astype(float)
    basis = np.ascontiguousarray(rig.B_exp_np[:, lm], dtype=float)
    groups = rig.G
    precision = anatomical_precision(lm, groups)
    # Isolate rigid features from jaw motion, lid closure and eyebrow lift.
    rigid = 1 / np.sqrt(1 + (np.linalg.norm(basis, axis=(0, 2)) / 4)**2)
    for name in ("tongue", "upper_teeth_and_gums", "lower_teeth_and_gums", "eye_interiors",
                 "eyelid_keepabove", "ears", "lower_lip", "upper_lip", *BROWS):
        rigid[groups[name][lm]] = 0.0
    rigid[X[:, 1] > 130] = 0.0
    visible = sigma < 8.5
    camera_weight = rigid * visible / np.maximum(1.0, sigma)**1.25
    # A single, sector-balanced vote for each cluster of near-duplicate views.
    weight = precision * visible / (1 + (sigma / 3)**2)
    face = visible & (X[:, 1] <= 128) & (X[:, 2] < -25) & (precision > 0)
    lid = visible & groups["eyelid_keepabove"][lm]
    lip = visible & (groups["upper_lip"][lm] | groups["lower_lip"][lm])
    K = np.tile(prior_intrinsic(shape).astype(float), (len(xy), 1, 1))
    return Evidence(X + offset, basis, K, xy, camera_weight, weight, face, lid, lip)


def refine(data, seed):
    """Alternate robust camera registration and regularized updates on admitted rows only."""
    limits = np.repeat([FACE_LIMIT, 12.0, 3.5], [350, 32, 1])
    seed = seed.astype(float).clip(-limits, limits)
    e = seed.copy()
    for step in range(7):
        X = data.points(e)
        W = data.cameras(X)
        de = correction(X, data.basis, W, data.K, data.xy, data.expression_weight,
                        angles(W)[0], e, seed, max(2.0, 7.0 - step))
        e = (e + 0.85 * de).clip(-limits, limits)
        if step >= 4 and np.max(np.abs(de)) < 0.0005:
            break
    return e


def fit_bite(data, W, e):
    """Resolve lower-face residuals lost when a jaw mode hits its legal bound.

    Clipping the step of a dominant mode can discard most of a wide opening.
    Re-solve over the other lower-face modes with saturated increments locked.
    Keep the camera, upper expression, tongue and individual bounds unchanged.
    """
    limits = FACE_LIMIT
    lower = slice(200, 350)
    if (np.abs(e[lower]) < limits - .01).all():
        return e
    basis = data.basis.copy()
    basis[:200] = 0
    basis[350:] = 0
    seed = e.copy()
    yaw = angles(W)[0]
    free = np.zeros(383, bool)
    free[lower] = True
    for radius in (5., 3., 2.):
        state = e.copy()
        for _ in range(12):
            de = correction(data.points(state), basis, W, data.K, data.xy, data.expression_weight,
                            yaw, state, seed, radius)
            target = state + np.where(free, de, 0.)
            hit = free & (np.abs(target) > limits)
            if not hit.any():
                e = target
                break
            state[hit] = np.copysign(limits, target[hit])
            basis[hit] = 0
            free[hit] = False
        else:
            raise ValueError("Unstable jaw fit")
    return e


def usable(yaw, elev, errors):
    return ((np.abs(yaw) < 55) & (np.abs(elev) < 32) & (errors["score"] < 5.5)
            & (errors["lid_score"] < 5) & (errors["lip_score"] < 5.5))


def orbit(data, keys, prior):
    # Lock the split from independent neutral PnP estimates. Remove any row
    # crossing a held boundary and restart from the reduced training set.
    yaw, elev = angles(data.cameras(data.X))
    train = ~withheld(yaw, 2.5) & (np.abs(yaw) < 55) & (np.abs(elev) < 32)
    for _ in range(5):
        if train.sum() < 20 or train[keys].sum() < 4:
            raise ValueError("Too few admitted orbit views")
        seed = np.median(prior[train[keys]], axis=0)
        e = refine(data.views(train), seed)
        W = data.cameras(data.points(e))
        e = fit_bite(data.views(train), W[train], e)
        yaw, elev = angles(W)
        errors = data.errors(W, e)
        good = usable(yaw, elev, errors)
        remove = train & (~good | withheld(yaw, 0.21))
        if not remove.any():
            break
        train[remove] = False
    else:
        raise ValueError("Unstable orbit split or expression")
    hold = good & withheld(yaw)
    if yaw[train].min() > -10 or yaw[train].max() < 10 or hold.sum() < 5:
        raise ValueError("Orbit lacks two-sided training or evaluation coverage")
    return dict(W=W, e=np.tile(e, (len(yaw), 1)), train=train, hold=hold, yaw=yaw, elev=elev, **errors)


def check_arc(folder, result):
    """Report disagreement with image-only multi-view motion. Never align the pose to it."""
    from scipy.spatial.transform import Rotation

    with np.load(folder / "stereo.npz") as stereo:
        M, registered = stereo["camera"], stereo["registered"]
    train = result["train"]
    if len(M) != len(train) or not registered.all():
        raise ValueError("Incomplete orbit reconstruction")
    rel = M[:, :3, :3].transpose(0, 2, 1) @ result["W"][:, :3, :3]
    delta = Rotation.from_matrix(rel)
    deviation = np.rad2deg((delta[train].mean().inv() * delta).magnitude())
    if np.percentile(deviation, 95) > 6.0:
        raise ValueError("Study disagrees with independent orbit trajectory")
    return deviation


def motion(data, prior, frames, count, workers, hold_frames=None):
    # The clips are independent performances. Neither their frame numbers nor
    # the expression speed in any other camera can define this camera's pose.
    def one(i):
        sample = data.views([i])
        e = refine(sample, prior[i])
        W = sample.cameras(sample.points(e))
        return W[0], fit_bite(sample, W, e)

    with ThreadPoolExecutor(workers) as pool:
        W, e = map(np.stack, zip(*pool.map(one, range(len(frames))), strict=True))
    yaw, elev = angles(W)
    errors = data.errors(W, e)
    good = usable(yaw, elev, errors)
    window = motion_hold(frames, count, hold_frames)
    train, hold = good & ~window, good & window
    if train.sum() < 16 or hold.sum() < 2:
        raise ValueError("Insufficient independent motion coverage")
    return dict(W=W, e=e, train=train, hold=hold, yaw=yaw, elev=elev, **errors)


def fill_gaze(frames, g, good, train, hold):
    """Fill occlusions from observed irises on the same side of the split."""
    gaze = np.zeros_like(g)
    for split in (train, hold):
        measured = good & split
        if measured.any():
            for k in range(2):
                gaze[split, k] = np.interp(frames[split], frames[measured], g[measured, k])
    return gaze


def iris(rig, rgb, xy, W, K, frames, train, hold, workers, widths):
    from .iris_pose import gaze_seed
    from .measure_contours import held_seam, organ

    def measure(i):
        pair = [organ(rgb[i], xy[i], k) for k in range(2)]
        return tuple(np.stack([p[key] for p in pair]) for key in (0, 1, 2, 4))

    with ThreadPoolExecutor(workers) as pool:
        parts = pool.map(measure, range(len(rgb)))
        edges, quality, centers, confidence = map(np.stack, zip(*parts, strict=True))
    detector_line = quality[:, :, 2] > 0
    quality = closure_flags(quality, widths)
    closed = quality[:, :, 2] > 0
    # A narrow, dark iris often carries little sclera contrast. Trust paired
    # arcs if their opening agrees independently with the projected GNM gap.
    depth = W[:, 2, :3] @ rig.J_rest_np[[3, 2]].T + W[:, 2, 3, None]
    scale = K[:, 0, 0, None] / depth
    opening = np.median(edges[:, :, 1, 6:-6, 1] - edges[:, :, 0, 6:-6, 1], axis=2)
    error = opening / scale + .8 - widths
    confidence_floor = np.where(~detector_line & ~closed & np.isfinite(error),
                                .45 * np.exp(-.5 * (error / .9)**2), 0)
    quality[:, :, 3] = np.maximum(quality[:, :, 3], confidence_floor)
    # When two edges merge into a single observed curve, its location is
    # still informative. Retain the signed GLR width of a partially open slit.
    for i, side in np.argwhere(closed | (detector_line & (widths <= 4.2))):
        line, strength = held_seam(rgb[i], xy[i], side)
        if strength > .4:
            edges[i, side] = line
            quality[i, side, 2:] = [1, strength]
    g, rms, support = gaze_seed(rig, W, K, centers, confidence, closed=closed)
    good = (train | hold) & (support > 0.4) & (rms < 4) & np.isfinite(g).all(1)
    return dict(g=fill_gaze(frames, g, good, train, hold), gaze_valid=good, closed=closed), edges, quality


def solve(rig, folder, clip, workers, margins_fit, rest, offset):
    rgb = np.load(folder / "raw.npy", mmap_mode="r")
    with np.load(folder / "tracked.npz") as track:
        frames, xy, margins = track["f"], track["xy"], track["margins"]
    with np.load(folder / "gmr.npz") as gmr:
        keys, prior, intrinsic = gmr["keyframes"], gmr["gmr"], gmr["K"]
    data = evidence(rig, folder, rgb.shape[1:], offset)
    if (len(rgb) != len(data.xy) or xy.shape != (len(rgb), 478, 2) or margins.min() < 4
            or not np.array_equal(keys, key_indices(len(rgb), clip["bucket"]))
            or not np.array_equal(intrinsic, data.K[0])
            or prior.shape != (len(keys), 383) or not np.isfinite(prior).all()):
        raise ValueError(f"Inconsistent observations in {clip['id']}")
    prior = prior - rest
    if clip["bucket"] == "orbit":
        result = orbit(data, keys, prior)
        result["arc_error_degrees"] = check_arc(folder, result)
    else:
        result = motion(data, prior, frames, clip["frames"], workers, clip.get("hold_frames"))
    train, hold = result["train"], result["hold"]
    lm = np.load(folder / "glr.npz")["lm"]
    widths = margins_fit.widths(lm, data.xy, result["yaw"])
    gaze, curves, quality = iris(rig, rgb, xy, result["W"], data.K, frames, train, hold, workers, widths)
    e = margins_fit.apply(result, curves, quality, data.K, widths, clip["bucket"] == "orbit")
    # Admission is deliberately fixed before fitting the visible aperture.
    # Report tissue-landmark residuals again on the actual delivered pose.
    result["e"] = e.astype("f")
    arches = {name: rig.G[name + "_teeth_and_gums"][lm] for name in ("upper", "lower")}
    result.update(data.errors(result["W"], result["e"], arches))
    return dict(f=frames, xy=xy, margins=margins, K=data.K, valid=train | hold, **gaze, **result)


def register(root, entries, work, workers, binding):
    import cv2
    import torch
    from ..volumetric.base_rig import OfficialGNMRig, upper_basis
    from ..volumetric.context import AssetContext

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    dest = safe_folder(root, "supplement")
    for clip in entries:
        folder = safe_folder(work, clip["id"])
        for stage in ("glr", "gmr"):
            verify(folder, stage)
    if dest.is_dir():
        # The subsequent validate() also checks the actor, sources, splits and pixels.
        for clip in entries:
            folder = work / clip["id"]
            with np.load(dest / clip["id"] / "registration.npz") as prior:
                if str(prior["prediction_sha256"]) != digest(folder / "gmr.json"):
                    raise ValueError("Supplement registration was fitted to different predictions")
        return
    ctx = AssetContext.from_json(root / "actor.json")
    rig = OfficialGNMRig(ctx, device="cpu")
    rig.B_exp = upper_basis(rig, ctx.subject)
    rig.B_exp_np = rig.B_exp.reshape(383, -1, 3).numpy()

    margins_fit = Margins(rig)
    # Landmarks and priors both see a resting face displaced from the mesh.
    rest = load_track(root / "capture/tracks", "stereo4")[2]
    offset = capture_offsets(root / "capture", rig.V_rest_np, rig.B_exp_np)[-1]
    rows = []
    with TemporaryDirectory(dir=root, prefix="register-") as temp:
        for clip in entries:
            folder = work / clip["id"]
            out = Path(temp) / clip["id"]
            out.mkdir()
            result = solve(rig, folder, clip, workers, margins_fit, rest, offset)
            np.savez(out / "registration.npz", **result, source_sha256=clip["sha256"],
                     rest_sha256=binding["rest_sha256"], prediction_sha256=digest(folder / "gmr.json"))
            try:
                os.link(folder / "raw.npy", out / "raw.npy")
            except OSError:
                shutil.copyfile(folder / "raw.npy", out / "raw.npy")
            row = describe(out, clip, binding["rest_sha256"])
            if row["files"]["raw.npy"] != read(folder / "measure.json")["files"]["raw.npy"]:
                raise ValueError("RGB changed while registering")
            print(clip["id"], "train", row["train"], "hold", row["hold"], "rejected", row["rejected"],
                  "median px (train/held)", round(row["median_px"], 2), round(row["held_median_px"], 2),
                  flush=True)
            rows.append(row)
        _write(Path(temp) / "manifest.json", dict(**binding, clips=rows))
        Path(temp).rename(dest)
