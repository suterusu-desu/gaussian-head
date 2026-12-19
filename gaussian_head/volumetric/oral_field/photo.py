# SPDX-License-Identifier: MIT
"""Metric rigid crown and optical density calibration on raw camera-matched observations."""

import hashlib
import io
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

from .optical import Optical, projection_args
from .sources import digest, smooth


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class Data:
    def __init__(self, out, evaluate=False):
        self.out = Path(out).resolve()
        self.work = self.out / "work"
        self.cache = self.work / ("check" if evaluate else "fit")
        self.layout = load(self.work / "layout.npz")
        self.engine = Optical(self.work)
        self.receipt = load(self.cache / "complete.npz")
        if bool(self.receipt["check"]) != evaluate:
            raise ValueError("Inconsistent calibration split")
        self.evaluation = bool(evaluate)
        self.count = int(self.receipt["count"])
        if (
            str(self.receipt.get("identity", "")) != digest(self.work / "identity.json")
            or self.receipt["sha256"].shape != (self.count,)
            or self.receipt["rows"].shape != (self.count,)
            or len(np.unique(self.receipt["rows"])) != self.count
        ):
            raise ValueError("Stale observation cache, prepare a fresh split")
        self.tag = self.layout["tag"]
        self.stats = self.receipt["stats"]
        self.soft = (self.tag != 9) & (self.tag != 10)

    def row(self, index):
        if not 0 <= index < self.count:
            raise ValueError("Bad calibration slot")
        # Check the exact bytes we decode. A moved reserved cache entry must not become
        # a valid training view just because its file name happens to match a slot.
        payload = (self.cache / f"v{index:04d}.npz").read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.receipt["sha256"][index]:
            raise ValueError("Cache split or slot mismatch")
        return load(io.BytesIO(payload))

    def train_only(self):
        if self.evaluation:
            raise ValueError("Reserved observations are exclusively for evaluation")


def arch_evidence(data):
    data.train_only()
    curve = data.layout["chart"]
    x = curve[0]
    prior = curve[4]
    raw = data.receipt["profile"]
    cross = ndimage.gaussian_filter(raw, (1.25, 1.05))
    y = np.linspace(-8.0, 8.0, cross.shape[1])
    pdf = cross / cross.sum(1, keepdims=True).clip(0.01)
    cdf = np.cumsum(pdf, axis=1)
    q = np.stack([np.interp([0.08, 0.25, 0.5, 0.75, 0.92], row, y) for row in cdf])
    # A probability quantile of raw enamel observations is more robust than the first bright
    # sample on a wet lip or tongue. Unsupported parts retain the native crown surface.
    support = smooth(cross.sum(1) / (np.median(cross.sum(1)) + 0.001)) * smooth((23.0 - np.abs(x)) / 6.0)
    q0 = np.clip(q[:, 0] - 0.12 - prior, -3.80, 0.35) * support
    regular = ndimage.gaussian_filter1d(q0, 2.0)
    return np.column_stack([x, prior, q, cross.sum(1), support, regular]).astype("f")


def anatomy(data, rigid):
    data.train_only()
    stats = data.stats
    tag = data.tag
    x, y, z = (data.layout["coord"] - data.layout["inc0"]).T
    curve = data.layout["chart"]
    shape = arch_evidence(data)
    contour = np.interp(x, shape[:, 0], shape[:, -1])
    roof = np.interp(x, curve[0], curve[4])
    front = np.interp(x, curve[0], curve[3])
    prior = np.zeros((len(tag), 10), "f")
    span = np.zeros_like(prior)
    up, lo = tag == 9, tag == 10
    span[up] = [0.48, 1.24, 0.32, 0.95, 2.8, 0.27, 0.27, 0.27, 0.29, 0.11]
    span[lo] = [0.60, 1.56, 0.54, 1.17, 3.8, 0.32, 0.32, 0.32, 0.23, 0.14]
    # A posterior from repeated bright rays limits changes on opaque exterior soft tissue.
    weight = smooth((stats[:, 1] / (stats[:, 0] + 0.42) - 0.012) / 0.35)
    donor = smooth((stats[:, 6] / (stats[:, 0] + 0.28) - 0.055) / 0.38)
    lip = data.soft
    near = np.isin(tag, (5, 8))
    weight *= lip
    span[:, 4] += weight * 1.95
    span[:, 5:8] += weight[:, None] * 0.18
    span[:, 8] += weight * 0.13
    span[:, 9] += weight * 0.09
    # Subject-derived shape correction in a physical jaw frame. Colour and density are
    # jointly fitted, with no new points or view-dependent movement of either arch.
    reach = smooth((7.0 - (y - roof)) / 4.0) * smooth((6.0 - (z - front)) / 4.0) * lo
    prior[:, 1] = rigid * reach * contour
    prior[:, 4] = rigid * (0.61 * reach - 1.35 * donor * near)
    prior[:, 3] = -0.05 * reach * rigid
    span[:, 4] += 1.9 * donor * near
    return prior, span, shape


def neighbours(data):
    # The graph never joins upper and lower arches. Distances are in canonical GNM mm.
    a, b, v = [], [], []
    for side in (9, 10):
        ids = np.flatnonzero(data.tag == side)
        points = data.layout["coord"][ids].copy()
        if hasattr(data, "template"):
            valid = data.template[ids, 12] > 0.0
            points[valid] = data.template[ids[valid], :3]
        dist, near = cKDTree(points).query(points, k=7, workers=1)
        w = np.exp(-0.5 * (dist[:, 1:] / 0.46) ** 2)
        w = w / np.maximum(w.sum(1, keepdims=True), 0.5)
        a.append(np.repeat(ids, 6))
        b.append(ids[near[:, 1:]].ravel())
        v.append(w.ravel())
    n = len(data.tag)
    adjacency = sparse.csr_matrix(
        (np.concatenate(v), (np.concatenate(a), np.concatenate(b))), shape=(n, n), dtype="f"
    )
    m = 0.5 * (adjacency + adjacency.T)
    return sparse.diags(np.asarray(m.sum(1)).ravel(), format="csr") - m


def exposure(metric):
    return float(smooth((metric[21] - 5.0) / 7.0))


def posed(data, row, D):
    q = exposure(row["metric"])
    if q < 1.0:
        D = D.copy()
        D[data.soft] *= q
    return D


def optical(data, row, D, ledger=False, labels=False):
    G = row["G"].copy()
    meta = projection_args(row)
    data.engine.transform(row, posed(data, row, D), G, meta)
    if "multiplier" in row:
        G[:, 6] *= row["multiplier"]
    tags = None
    num = 0
    if labels:
        tags = np.where(row["tag"] == 10, 0, np.where(row["tag"] == 9, 1, 2)).astype("i")
        num = 3
    img, mixture, hits = data.engine.integrate(G, row["bg"], row["mask"].shape, tags, num, ledger)
    return img, mixture, hits, G, meta


def photo(img, row, edge_strength):
    target = row["goal"]
    err = img - target
    w = row["mask"] * (
        0.16 + 0.84 * np.maximum(np.minimum(1.0, row["pressure"] * 1.5), 0.90 * row["lower_target"])
    )
    blur = lambda k: cv2.GaussianBlur(k, (5, 5), 0.9, borderType=cv2.BORDER_REFLECT)
    soft = blur(err)
    derivative = 0.72 * err / np.sqrt(err * err + 0.022**2) + 0.28 * blur(
        soft / np.sqrt(soft * soft + 0.025**2)
    )
    derivative *= w[:, :, None]
    for a, b in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
        contrast = err[a] - err[b] - 0.042 * (target[a] - target[b])
        g = 0.5 * edge_strength * contrast / np.sqrt(contrast * contrast + 0.024**2) * w[a][:, :, None]
        derivative[a] += g
        derivative[b] -= g
    return derivative.astype("f") * (3.0 / float(row["scale"])) ** 1.6, float(np.mean(abs(err)) * 255.0)


def step(data, row, D, gradient, force, edge_strength):
    engine = data.engine
    image, parts, hits, G, meta = optical(data, row, D, True, True)
    image_gradient, mae = photo(image, row, edge_strength)
    dG = engine.backward(G, row["bg"], hits, image_gradient)
    lower = parts[:, :, 0, 0]
    upper = parts[:, :, 1, 0]
    weight = row["lower_target"] * (1.0 - smooth((upper - 0.05) / 0.22))
    if force:
        # Penalize bright rays resolved on the wrong anatomical carrier, while making
        # red lip observations an explicit counterexample to increasing tooth opacity.
        target = row["goal"]
        red = smooth((target[:, :, 0] - target[:, :, 1] - 0.14) / 0.13) * smooth(
            (0.47 - target[:, :, 1]) / 0.17
        )
        dcover = -force * weight * smooth((0.84 - lower) / 0.47)
        dcover += force * 0.67 * red * row["mask"] * smooth((lower - 0.05) / 0.30)
        identity = G.copy()
        identity[:, 7] = row["tag"] == 10
        identity[:, 8:] = 0.0
        loss = np.zeros_like(image)
        loss[:, :, 0] = dcover * (3.0 / float(row["scale"])) ** 1.6
        dG[:, :7] += engine.backward(identity, np.zeros(3, "f"), hits, loss)[:, :7]
    q = exposure(row["metric"])
    if q < 1.0:
        soft = np.isin(row["tag"], (4, 5, 8, 11))
        dG[soft] *= q
    engine.transform(row, D, G, meta, dG, gradient)
    return mae, weight.sum(), (weight * lower).sum()


def train(data, epochs=10, rigid=0.78, ownership=0.30, edge=0.63, lr=0.033, initial=None):
    data.train_only()
    t0 = time.perf_counter()
    if initial is None:
        prior, span, shape = anatomy(data, rigid)
    else:
        prior, span, shape, _ = initial
    np.savetxt(
        data.out / "crown.csv",
        shape,
        delimiter=",",
        fmt="%.5f",
        comments="",
        header="x_mm,gnm_mm,q08,q25,q50,q75,q92,weight,support,delta_mm",
    )
    print("arch fit at centre", shape[len(shape) // 2].round(3), "training views", data.count, flush=True)
    laplace = neighbours(data)
    regular = np.array([0.024, 0.030, 0.018, 0.011, 0.004, 0.005, 0.005, 0.005, 0.006, 0.006], "f")
    rng = np.random.default_rng(31717)
    U = np.zeros_like(span)
    if initial is not None:
        U = np.arctanh(np.clip((initial[3] - prior) / np.maximum(span, 1.0e-7), -0.98, 0.98))
    A = np.zeros_like(U)
    B = np.zeros_like(U)
    n = 0
    log = []
    for epoch in range(epochs):
        order = rng.permutation(data.count)
        scores = []
        for start in range(0, len(order), 5):
            batch = order[start : start + 5]
            tan = np.tanh(U)
            D = np.ascontiguousarray(prior + span * tan)
            g = np.zeros_like(U)
            mix = 0.25 + 0.75 * np.cos(0.5 * np.pi * epoch / epochs)
            for j in batch:
                scores.append(step(data, data.row(int(j)), D, g, ownership * mix, edge))
            g *= span * (1.0 - tan * tan) / len(batch)
            g += 0.005 * U + (laplace @ U) * regular
            n += 1
            A = 0.90 * A + 0.10 * g
            B = 0.988 * B + 0.012 * g * g
            rate = lr * (0.1 + 0.90 * np.cos(0.5 * np.pi * (epoch + start / len(order)) / epochs) ** 1.55)
            U -= (rate * np.sqrt(1.0 - 0.988**n) / (1.0 - 0.90**n)) * A / (np.sqrt(B) + 0.00004)
        if not np.isfinite(U).all():
            raise FloatingPointError("Nonfinite oral calibration step")
        mae, count, correct = np.sum(scores, 0)
        log.append([epoch + 1, mae / len(scores), correct / max(0.0001, count)])
        print(
            "geometry",
            epoch + 1,
            "mae",
            round(log[-1][1], 4),
            "lower dose",
            round(log[-1][2], 4),
            "seconds",
            round(time.perf_counter() - t0, 1),
            flush=True,
        )
    D = prior + span * np.tanh(U)
    return D, np.array(log)
