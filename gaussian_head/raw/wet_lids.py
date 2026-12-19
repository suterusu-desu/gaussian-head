"""Build a per-eye anatomical support model and material sheets on the live field."""

from pathlib import Path

import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

from ..volumetric.context import file_sha256
from ..volumetric.controls import VolumetricController
from ..volumetric.eyelids import Lamina, Pin, Rim, Strand, Tension


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-8)


def _precision(x, ridge):
    K = np.exp(-0.5 * cdist(x, x, "sqeuclidean"))
    return np.linalg.inv(K + np.eye(len(x)) * ridge).astype("f")


def _clusters(x, count, iterations, seed):
    if count < 1 or len(x) < count or not np.isfinite(x).all():
        raise ValueError("Insufficient or non-finite training poses")
    if len(x) == count:
        return x.copy()
    return kmeans2(x, count, iter=iterations, minit="++", seed=seed)[0]


def coverage(V, rest):
    """Greedily cover the measured 3D aperture, displacement, and gaze in each eye."""
    n = _unit(V[:, :, 20] - V[:, :, 18:20].mean(2))
    q = V[:, :, :18] - rest[None, :, :18]
    gap = q[:, :, 2:7, 1].mean(2) - q[:, :, 11:16, 1].mean(2)
    feat = np.concatenate([gap[:, :, None] / 0.95, q.reshape(len(V), 2, 54) / 4.25, n * 5.2], 2)
    result = {}
    for side, suffix in enumerate(("", "1")):
        x = feat[:, side]
        chosen = [x.mean(0)]
        d2 = ((x - chosen[0]) ** 2).sum(1)
        while d2.max() > 0.32 and len(chosen) < 512:
            center = x[np.argmax(d2)]
            chosen.append(center)
            d2 = np.minimum(d2, ((x - center) ** 2).sum(1))
        anchors = np.asarray(chosen, dtype="f")
        result["anchors" + suffix] = anchors
        result["inv" + suffix] = _precision(anchors, 0.002)
    return result


def novelty(V, rest, W, pixel_counts):
    """Pose and view support on witnessed upper and lower margins separately."""
    center = V[:, :, 18:20].mean(2)
    n = _unit(V[:, :, 20] - center)
    camera = -np.einsum("nai,na->ni", W[:, :3, :3], W[:, :3, 3])
    view = _unit(camera[:, None] - center)
    local = np.arange(18)
    groups = [[], [], [], []]
    count = min(84, int((pixel_counts > 65).sum(0).min()))
    if count < 4:
        raise ValueError("Each eye needs at least four well-observed training poses")
    for g in range(4):
        s = g // 2
        eligible = pixel_counts[:, s] > 65
        weight = np.where(local // 9 == g % 2, 1.0, 0.31) * (0.65 + 0.35 * np.sin(np.pi * (local % 9) / 8.0))
        weight /= np.linalg.norm(weight)
        offset = (V[:, s, :18] - rest[s, :18]) * weight[:, None]
        pose = np.c_[offset.reshape(len(V), 54) / 1.75, n[:, s] * 4.7]
        for j, features in enumerate((pose, np.c_[pose, view[:, s] * 4.2])):
            anchors = _clusters(features[eligible], count, 21, 711).astype("f")
            groups[2 * j].append(anchors)
            groups[2 * j + 1].append(_precision(anchors, 0.005))
    return {k: np.stack(rows) for k, rows in zip(("pose", "P", "view", "R"), groups, strict=True)}


def distribution(V, expressions, gaze, pixel_counts):
    """Reduce open, approximately central views to smooth training-pose mixtures."""
    use = (np.abs(gaze[:, 0]) < 8.0) & (np.abs(gaze[:, 1]) < 9.0) & (pixel_counts.min(1) > 190)
    if use.sum() < 4:
        raise ValueError("Too few binocular, central training views to fit lid materials")
    p = V[use, :, :18]
    codes = np.c_[
        p[:, :, 2:7, 1].mean(2) * 2.0, p[:, :, 11:16, 1].mean(2) * 1.6, p[:, :, ::2].reshape(len(p), -1) * 0.3
    ]
    centers = _clusters(codes, min(32, len(p)), 32, 523720)
    logits = -0.5 * cdist(centers, codes, "sqeuclidean") / 0.93**2
    mix = np.exp(logits - logits.max(1, keepdims=True))
    mix /= mix.sum(1, keepdims=True)
    return (mix @ codes).astype("f"), (mix @ expressions[use, :383]).astype("f")


def pose(net, e, g, torso=None):
    """Set the same actuator and neck state used by this eager registered model."""
    a = net.A.x
    if hasattr(net, "tissue"):
        net.tissue.effort = a.new_tensor(e[383:583] if len(e) >= 583 else e[:200])
    if hasattr(net, "torso"):
        net.torso = a.new_zeros(6) if torso is None else a.new_tensor(torso)
    return a.new_tensor(e[:383]), a.new_tensor(g)


def field(net, cap, i):
    e, g = pose(net, cap.e[i], cap.g[i], None if cap.torso is None else cap.torso[i])
    w, k = (net.A.x.new_tensor(v[i]) for v in (cap.W, cap.K))
    values, _, _, V, _ = net.field(e, g, w)
    return values, V, w, k


def support(net):
    A = net.A
    q = net.lid_field.idx
    rest = net.lid_field.rest[:, :18].reshape(36, 3)
    # Use CPU distances at the same threshold during training on all devices.
    # A tensor-core matrix product can otherwise move borderline carriers.
    d, j = torch.cdist(A.x[q].cpu(), rest.cpu()).min(1)
    d, j = d.to(q.device), j.to(q.device)
    active = (d < 7.4) & ((A.part[q] == 0) | (A.part[q] == 2) | (A.part[q] == 3))
    ids = q[active]
    near = j[active]
    if min(int(((near // 18 == s) & (near % 18 < 9)).sum()) for s in range(2)) < 192:
        raise ValueError("Insufficient upper-lid carrier density for the tension field")
    return ids[torch.argsort(near // 18, stable=True)]


def archive(path, **data):
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError(f"Nonfinite calibration in {path.name}")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    return file_sha256(path)


def _sheet(net, ids, W, poses):
    vtx = net.lid_field.vertices
    material = []
    vertices = []
    for expr, gaze in poses:
        e, g = pose(net, expr, gaze)
        (x, cov, o, rgb), _, _, V, _ = net.field(e, g, W)
        material.append(
            torch.cat([x[ids] - net.A.x[ids], cov[ids].reshape(-1, 9), o[ids, None], rgb[ids]], 1)
            .cpu()
            .numpy()
        )
        vertices.append(V[vtx].cpu().numpy())
    return {"ids": ids.cpu().numpy(), "V": np.stack(vertices), "material": np.stack(material)}


@torch.no_grad()
def build_lids(net, cap, out, projection, actions=None):
    """Fit the coverage domain and the three live Gaussian response tables from scratch."""
    from .ocular_samples import probes

    A = net.A
    seq = cap.sequence
    controller = VolumetricController(Path(actions or A.ctx.actions), muscles=True)
    train = np.flatnonzero(~seq.check)
    vertices = []
    counts = np.zeros((len(train), 2), int)
    for j, i in enumerate(train):
        e, g = pose(net, cap.e[i], cap.g[i])
        V = net.correct(A.geometry(e, g), e)[0]
        vertices.append(V[net.lid_field.vertices])
        measurements = probes(seq, i, projection)
        if measurements is not None:
            counts[j] = np.bincount(measurements["eye"] % 2, minlength=2)
    V = torch.stack(vertices).cpu().numpy()
    rest = net.lid_field.rest.cpu().numpy()
    paths = {
        key: out / name
        for key, name in (
            ("ocular_sheets", "central-sheets.npz"),
            ("ocular_contact", "blink-contact.npz"),
            ("ocular_domain", "coverage-domain.npz"),
            ("ocular_novelty", "novelty.npz"),
            ("ocular_pitch", "vertical-pitch.npz"),
        )
    }
    domain = coverage(V, rest)
    cover = archive(paths["ocular_domain"], **domain)
    prior = archive(paths["ocular_novelty"], **novelty(V, rest, cap.W[train], counts))
    codes, expressions = distribution(V, cap.e[train], cap.g[train], counts)
    print(
        "lid training",
        len(train),
        "central sheets",
        len(codes),
        "coverage",
        len(domain["anchors"]),
        len(domain["anchors1"]),
        flush=True,
    )
    # Sample all three banks in a common measured frontal orientation.
    idx = train[np.argmax(cap.W[train, 2, 2])]
    W = A.x.new_tensor(cap.W[idx])
    ids = support(net)
    central = _sheet(net, ids, W, ((e, np.zeros(2, "f")) for e in expressions))
    sheets = archive(paths["ocular_sheets"], codes=codes, rest=A.x[ids].cpu().numpy(), **central)
    del central
    net.opening = Rim(net, amount=0.64)

    def commands(path, controls):
        samples = (controller(gaze_y=float(y), blink=float(b)) for y, b in controls)
        return archive(path, controls=np.array(controls, "f"), **_sheet(net, ids, W, samples))

    levels = (0.0, 0.15, 0.26, 0.36, 0.43, 0.49, 0.54, 0.58, 0.62, 0.66, 0.69, 0.72, 0.75, 0.79, 0.86, 1.0)
    seal = commands(paths["ocular_contact"], [(y, b) for y in (0.0, -14.0, 18.0) for b in levels])
    pitch = commands(
        paths["ocular_pitch"],
        [(y, 0.0) for y in (-29, -25, -22, -19, -16, -13, -10, -7, 7, 10, 13, 16, 19, 22, 25)],
    )
    net.planes = Tension(
        net,
        paths["ocular_sheets"],
        paths["ocular_novelty"],
        paths["ocular_contact"],
        paths["ocular_domain"],
        paths["ocular_pitch"],
    )
    net.lash_guard = Pin(net)
    net.lamina = Lamina(net, mode="lift")
    net.strands = Strand(net)
    span = {
        "wet/central-sheets.npz": sheets,
        "wet/blink-contact.npz": seal,
        "wet/coverage-domain.npz": cover,
        "steer/novelty.npz": prior,
    }
    spec = {
        "tension": {"span": span, "pitch": pitch},
        "lash_guard": True,
        "pin": True,
        "lamina": "lift",
        "strand": True,
    }
    return spec, paths
