"""Use independent, calibrated performances without indexing them as primary flow frames."""

from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ...raw.arch_projection import ArchProjection
from ...raw.performance import signatures
from ...raw.supplement import digest, validate
from .backing import plate_color
from .losses import robust


def support(points, shape, lid_error, lip_error, gaze_valid, closed, upper_error, lower_error, boundary):
    """Sensor-space confidence from measurements only. Keep alternate hairstyles out of the face fit."""
    import cv2

    span = np.linalg.norm(points[33] - points[263])
    if not np.isfinite(span) or span < 32:
        raise ValueError("Insufficient measured eye span")
    xy = np.rint(points).astype("i")
    face = np.zeros(shape, "u1")
    cv2.fillConvexPoly(face, cv2.convexHull(xy[:468]), 1)
    rim = cv2.distanceTransform(face, cv2.DIST_L2, 3)
    interior = np.clip((rim / span - .035) / .075, 0, 1)
    weight = np.full(shape, .35, "f")
    def reliable(err):
        return 1. / (1. + (err / (.016 * span)) ** 2)

    for side, ids in enumerate(([33, 133, 159, 145], [263, 362, 386, 374])):
        pos = tuple(xy[ids].mean(0).round().astype(int))
        axes = (round(.255 * span), round(.145 * span))
        w = 3. * reliable(lid_error) if gaze_valid or closed[side] else 0.
        cv2.ellipse(weight, pos, axes, 0., 0., 360., float(w), -1)
    pos = tuple(xy[[61, 291, 13, 14]].mean(0).round().astype(int))
    axes = (round(.46 * span), round(.34 * span))
    cv2.ellipse(weight, pos, axes, 0., 0., 360., float(2.8 * reliable(lip_error)), -1)
    # The arch is rigid in its own jaw. Good lip alignment says nothing
    # about its support. In an oblique smile, upper incisors can fill the
    # entire aperture. Use the projected dental surfaces to decide ownership.
    if boundary is not None:
        if boundary.shape != (shape[1],) or not np.isfinite(boundary).all():
            raise ValueError("Invalid projected dental boundary")
        inside = np.zeros(shape, "u1")
        loop = xy[[78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]]
        cv2.fillPoly(inside, [loop], 1)
        row, col = np.nonzero(inside)
        lower = row > boundary[col]
        error = np.where(lower, lower_error, upper_error)
        weight[row, col] *= 1. / (1. + (error / (.013 * span)) ** 4)
    confidence = interior * weight
    if not np.isfinite(confidence).all() or confidence.sum() < 100:
        raise ValueError("No reliable facial support in exposure")
    return confidence


def detail_objective(y, target, weight):
    """Fit position with broad bands and sharpness with local energy, allowing subpixel phase error.

    Independent takes can differ in complexion, lighting, and the exact location
    of creases. Pixel differences alone encourage a blurred average across takes.
    """
    def mean(x, size):
        return F.avg_pool2d(x, size, 1, size // 2, count_include_pad=False)

    diff = y - target
    lum = torch.stack([y.mean(-1), target.mean(-1)])
    low = mean(lum, 5)
    base = mean(low, 15)
    contrast = low - base
    energy = mean((lum - low).abs(), 7)
    error = .52 * robust(diff, .035).mean(-1)
    error = error + .65 * robust(contrast[0] - contrast[1], .016)
    error = error + .85 * robust(energy[0] - energy[1], .005)
    return (weight * error).sum() / weight.sum().clamp_min(1.)


def training_order(rows, bucket, rng):
    """Alternate yaw sectors for arcs, retain physical frame order within motion pairs."""
    ids = np.flatnonzero(rows["train"])
    if bucket == "orbit":
        sectors = np.array_split(ids[np.argsort(rows["yaw"][ids])], min(4, len(ids)))
        for sector in sectors:
            rng.shuffle(sector)
        return [int(i) for group in zip_longest(*sectors) for i in group if i is not None]
    # Front-load examples with substantial lid or lip movement, while still
    # visiting every admitted frame once per cycle. No crossing held-out rows.
    features = signatures(rows["xy"][ids])[:, :3]
    change = np.linalg.norm(np.diff(features, axis=0), axis=1)
    change *= np.diff(ids) == 1
    candidates = np.flatnonzero(change > 0)
    ordered = []
    for i in sorted(candidates, key=lambda j: -change[j])[:max(1, len(ids) // 8)]:
        ordered.extend((int(ids[i]), int(ids[i + 1])))
    ordered.extend(map(int, rng.permutation(ids)))
    return list(dict.fromkeys(ordered))


class AdditionalViews:
    """Draw native sensors with the primary field. The supplemental cameras are fixed."""

    def __init__(self, root, seq, ctx, seed):
        self.clips = {}
        self.schedule = []
        self.rng = np.random.default_rng(seed + 601)
        self.history = []
        if root is None:
            return
        root = Path(root).resolve()
        if (Path(seq.paths.training_frames).resolve() != root / "capture/training.npy"
                or ctx.subject != root / "capture/subject.npz" or ctx.rest_mesh != root / "field/field.npz"):
            raise ValueError("Supplement must belong to this reconstruction")
        manifest = validate(root)
        self.arch = ArchProjection.from_context(ctx)
        self.sha = digest(root / "supplement/manifest.json")
        for entry in manifest["clips"]:
            key = entry["id"]
            folder = root / "supplement" / key
            with np.load(folder / "registration.npz", allow_pickle=False) as data:
                rows = dict(data)
            rgb = np.load(folder / "raw.npy", "r")
            self.clips[key] = entry["bucket"], rows, rgb, []
        print("Supplemental views", len(self.clips), "performances", flush=True)

    def next_row(self):
        if not self.schedule:
            self.schedule = list(self.clips)
            self.rng.shuffle(self.schedule)
        key = self.schedule.pop()
        bucket, rows, rgb, order = self.clips[key]
        if not order:
            order.extend(reversed(training_order(rows, bucket, self.rng)))
        j = order.pop()
        if not rows["train"][j] or rows["hold"][j] or not rows["valid"][j]:
            raise ValueError("Invalid supplemental training frame")
        return key, rows, j, rgb[j]

    def accumulate(self, net, step):
        if not self.clips or step % 6 != 0:
            return
        key, rows, j, image = self.next_row()
        weight = support(rows["xy"][j], image.shape[:2], rows["lid_score"][j], rows["lip_score"][j],
                         rows["gaze_valid"][j], rows["closed"][j], rows["upper_score"][j], rows["lower_score"][j],
                         self.arch.boundary(rows, j))
        device = net.A.bg.device

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)

        e, g, W, K = (tensor(rows[k][j]) for k in ("e", "g", "W", "K"))
        field = net.field(e, g, W, fade=False)[0]
        y, alpha = net.raster(field, W, K, image.shape[1::-1])[:2]
        pred = y + (1. - alpha) * (tensor(plate_color(image)) - net.A.bg)
        photo = torch.as_tensor(image.copy(), device=device).float() / 255.
        loss = detail_objective(pred, photo, tensor(weight))
        # Keep primary temporal pairs intact. Accumulate sequentially before
        # clipping so at most one rasterization graph has live saved tensors.
        (.55 * loss).backward()
        self.history.append((step, key, int(rows["f"][j])))

    def report(self, report):
        if self.clips:
            report.update(supplement_sha256=self.sha, supplement_frames=self.history)
