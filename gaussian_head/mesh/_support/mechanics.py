"""Anatomical operators on registered rest-space samples in millimetres.

All targets, control responses and joint pivots come from the caller's model.
The operators return fields or previews. They never write DNA or edit a scene.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if not (np.isfinite(n).all() and (n > 1e-10).all()):
        raise ValueError("Singular anatomical frame")
    return v / n


def cheek_volume(points, triangles, compliance, volume, length=3.5):
    """Screened Poisson thickness. Signed volume is the area integral in mm³."""
    if (
        not np.isfinite(compliance).all()
        or np.any(compliance < 0)
        or not np.isfinite(volume)
        or not 0 < length <= 100
    ):
        raise ValueError("Invalid compartment")
    p = np.asarray(points, float)
    a, b, c = p[triangles].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
    lump = np.bincount(triangles.ravel(), np.repeat(area / 3, 3), minlength=len(p))
    # Flux across shared columns. The boundary is tethered at zero thickness.
    i, j = triangles.ravel(), np.roll(triangles, -1, axis=1).ravel()
    weight = np.repeat(area / 3, 3) / np.maximum(1e-8, ((p[i] - p[j]) ** 2).sum(1))
    w = coo_matrix((weight, (i, j)), shape=(len(p), len(p))).tocsr()
    w = w + w.T
    ids = np.flatnonzero((compliance > 0) & (lump > 0))
    if not len(ids):
        raise ValueError("No supported cheek area")
    out = np.zeros(len(p))
    mat = diags(lump + length**2 * np.asarray(w.sum(1)).ravel()) - length**2 * w
    out[ids] = spsolve(mat.tocsr()[ids][:, ids], (lump * compliance)[ids])
    return out * (volume / (lump @ out))


def ease(t):
    return smoothstep(0.0, 1.0, t)


def _ramp(x, lo, hi, width):
    return ease((x - lo) / width) * ease((hi - x) / width)


CHEEK_LIMITS = {"buccal": 7800.0, "malar": 1900.0, "transfer": 1400.0}
CHEEK_LENGTHS = {"buccal": 4.1, "malar": 3.7, "sheet": 3.5, "lower": 3.5}


def cheek_footprints(u, v, septum=0.0):
    """Compliance of the four cheek compartments (``head/cheek-volume.js``, MIT).

    ``u`` runs around the cheek from the nose to the ear and ``v`` upwards, in
    mm of the source template. ``septum`` in -1..1 slides the malar boundary by
    up to 7 mm. Every pocket follows it, so a volume change respects the border
    instead of being notched at a fixed height.
    """
    if not -1 <= septum <= 1:
        raise ValueError("The malar boundary runs from -1 to 1")
    h = v + 44 - 0.34 * u - 7 * septum
    guard = _ramp(v, -81, -8, 12) * _ramp(u, -32, 63, 15)

    def oval(cu, ru, ch, rh):
        return (
            guard * np.maximum(0, 1 - ((u - cu) / ru) ** 2 - ((h - ch) / rh) ** 2) ** 2
        )

    return {
        "buccal": oval(19, 41, -16, 27),
        "malar": oval(-1, 30, 12, 21),
        "sheet": oval(14, 32, 10, 19),
        "lower": oval(6, 31, -16, 22),
    }


def cheek_compartments(points, triangles, u, v, controls, support=1.0):
    """Thickness of one cheek in mm for controls in -1..1.

    Volumes are integrated over the skin itself. ``transfer`` moves fat from
    the lower to the upper superficial lobe: each is solved on its own for the
    same volume, so the two cancel exactly.
    """
    allowed = {"buccal", "malar", "transfer", "septum"}
    if set(controls) - allowed or any(not -1 <= x <= 1 for x in controls.values()):
        raise ValueError("Invalid cheek controls")
    weights = cheek_footprints(u, v, controls.get("septum", 0.0))
    amounts = {
        "buccal": controls.get("buccal", 0.0) * CHEEK_LIMITS["buccal"],
        "malar": controls.get("malar", 0.0) * CHEEK_LIMITS["malar"],
        "sheet": controls.get("transfer", 0.0) * CHEEK_LIMITS["transfer"],
        "lower": -controls.get("transfer", 0.0) * CHEEK_LIMITS["transfer"],
    }
    out = np.zeros(len(points))
    for name, volume in amounts.items():
        if volume:
            out += cheek_volume(
                points, triangles, weights[name] * support, volume, CHEEK_LENGTHS[name]
            )
    return out


def _pad(t):
    """Normalised cubic B-spline with unit half-width."""
    a = 2 * np.abs(t)
    return np.where(
        a >= 2,
        0,
        np.where(
            a >= 1, 0.25 * np.maximum(2 - a, 0) ** 3, 1 - 1.5 * a**2 + 0.75 * a**3
        ),
    )


# (vertical, forward) travel in mm at full strength, from ``head/lip-shape.js``.
# x: distance from the midline, d: height over the seam, both in mm. u and l
# run from the seam to the outer border of each lip. below: mm under that border.
LIP_PROFILES = {
    "upperCentrePad": lambda x, d, u, l, below: (
        -0.88 * _pad(x / 10) * _pad(d / 7),
        1.9 * _pad(x / 10) * _pad((u - 0.45) / 1.09),
    ),
    "upperWingPad": lambda x, d, u, l, below: (
        0.92 * _pad((x - 11) / 13) * _pad((u - 0.9) / 1.2),
        1.75 * _pad((x - 11) / 13) * _pad((u - 0.55) / 1.18),
    ),
    "lowerPairPad": lambda x, d, u, l, below: (
        -0.93 * _pad((x - 7.5) / 12) * _pad((l - 0.86) / 0.94),
        2.1 * _pad((x - 7.5) / 12) * _pad((l - 0.56) / 1.01),
    ),
    "lowerCleft": lambda x, d, u, l, below: (
        0.5 * _pad(x / 6.7) * _pad((l - 0.9) / 0.93),
        -1.25 * _pad(x / 6.7) * _pad((l - 0.56) / 0.9),
    ),
    "upperConvexity": lambda x, d, u, l, below: (
        0 * x,
        1.42 * _pad((u - 0.5) / 0.8) * (1 - 0.22 * ease((x - 5) / 7)),
    ),
    "lowerConvexity": lambda x, d, u, l, below: (0 * x, 1.7 * _pad((l - 0.53) / 0.76)),
    "lowerShelf": lambda x, d, u, l, below: (
        0.46 * (1 - ease((x - 7) / 13)) * _pad((l - 0.99) / 0.69),
        1.6 * (1 - ease((x - 7) / 13)) * _pad((l - 0.89) / 0.65),
    ),
    "lowerUndercut": lambda x, d, u, l, below: (
        0 * x,
        -1.55 * (1 - ease((x - 8) / 13)) * _pad((below - 3.4) / 6.5),
    ),
    "upperInnerRoll": lambda x, d, u, l, below: (
        -0.46 * _pad((u - 0.29) / 0.58),
        0.87 * _pad((u - 0.29) / 0.58),
    ),
    "lowerInnerRoll": lambda x, d, u, l, below: (
        0.57 * _pad((l - 0.25) / 0.5),
        1.12 * _pad((l - 0.25) / 0.5),
    ),
    "sealWing": lambda x, d, u, l, below: (
        1.75 * _pad((x - 14) / 11) * _pad(d / 10),
        0 * x,
    ),
    "bowNotch": lambda x, d, u, l, below: (
        -1.1 * _pad(x / 5.7) * _pad((u - 1) / 1.15),
        0 * x,
    ),
    "lipCornerTaper": lambda x, d, u, l, below: (
        -0.42 * d * _pad((x - 19) / 11) * _pad(d / 13),
        -0.75 * _pad((x - 19) / 11) * _pad(d / 10),
    ),
}


def limit_lip_profiles(controls):
    """Bound the joint travel of each lip, keeping the mix. Controls run -1 to 1."""
    if set(controls) - set(LIP_PROFILES) or not all(
        np.isfinite(v) for v in controls.values()
    ):
        raise ValueError("Invalid lip profile")
    out = {k: float(np.clip(v, -1, 1)) for k, v in controls.items()}
    for prefix, more in (("upper", ("bowNotch", "sealWing")), ("lower", ())):
        keys = [k for k in out if k.startswith(prefix) or k in more]
        span = 100 * np.sqrt(sum(out[k] ** 2 for k in keys))
        if span > 100:
            for k in keys:
                out[k] *= (100 + 20 * np.tanh((span - 100) / 20)) / span
    return out


def lip_profiles(x, d, upper, lower, controls):
    """Vertical and forward lip travel in mm.

    ``upper`` and ``lower`` are the heights of the two vermilion borders over
    and under the seam at each sample, in mm.
    """
    x, d = np.abs(np.asarray(x, float)), np.asarray(d, float)
    u = d / np.maximum(5, upper)
    low = -d / np.maximum(6, lower)
    below = -d - lower
    rise, out = np.zeros_like(d), np.zeros_like(d)
    for name, amount in limit_lip_profiles(controls).items():
        a, b = LIP_PROFILES[name](x, d, u, low, below)
        rise += amount * a
        out += amount * b
    weight = 1 - ease((x - 14) / 12)
    return rise * weight, out * weight


JAW_CONTROLS = ("maxilla", "midface", "arch_width", "mandible", "pitch", "bite")


def jaw_shape(points, left, right, *, dental=None):
    """Neutral jaw edits in the coordinates of the source template, in mm.

    Port of ``head/jaw.js`` (MIT): a change of the resting face, unlike
    :func:`jaw`, which opens the mandible. ``left`` and ``right`` hold controls
    in -1..1 and blend across the midline. ``dental`` is NaN on skin, 0 on the
    upper arch and 1 on the lower one.
    """
    for side in (left, right):
        if set(side) - set(JAW_CONTROLS) or any(
            not -1 <= v <= 1 for v in side.values()
        ):
            raise ValueError("Invalid jaw controls")
    x, y, z = np.asarray(points, float).T
    dental = np.full(len(x), np.nan) if dental is None else np.asarray(dental, float)
    arch = np.isfinite(dental)
    support = (
        ease((-y - 12) / 34)
        * ease((y + 135) / 34)
        * ease((z - 31) / 50)
        * ease((77 - abs(x)) / 30)
    )
    support = np.where(arch, 1, support)
    mandible = np.where(arch, np.nan_to_num(dental), ease((-y - 51) / 26))
    mouth = np.where(
        arch,
        1,
        ease((z - 72) / 37)
        * ease((-y - 33) / 20)
        * ease((y + 95) / 23)
        * ease((48 - abs(x)) / 21),
    )

    def read(side):
        v = np.array([side.get(k, 0.0) for k in JAW_CONTROLS])
        if v[4] > 0.4:
            v[4] = 0.4 + 0.27 * np.tanh((v[4] - 0.4) / 0.27)
        return v

    t = ease((x + 9) / 18)[:, None]
    maxilla, length, width, lower, angle, bite = (
        t * read(left) + (1 - t) * read(right)
    ).T
    # Both arches travel together. Only their relation at the incisors is bounded.
    relation = 0.55 * (lower - maxilla)
    front = (
        1.65 * (maxilla + lower)
        - 0.75 * np.tanh(relation)
        + mandible * 1.5 * np.tanh(relation + bite)
        + 2.25 * (1 - mouth) * (mandible * lower + (1 - mandible) * maxilla)
    )
    c, s = np.cos(0.046 * angle) - 1, np.sin(0.046 * angle)
    return support[:, None] * np.column_stack(
        (
            0.069 * width * x * mouth,
            -3.5 * length + c * (y + 36) - s * (z - 34),
            front + s * (y + 36) + c * (z - 34),
        )
    )


def folded(points, moved, tri):
    """True when a triangle turns over or collapses under the move."""
    a, b, c = np.asarray(points, float)[tri].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    a, b, c = np.asarray(moved, float)[tri].transpose(1, 0, 2)
    m = np.cross(b - a, c - a)
    size = (n * n).sum(1)
    live = size > 1e-16
    return bool(np.any((n * m).sum(1)[live] <= 1e-3 * size[live]))


def largest_safe(safe, steps=7):
    """Largest share of a move for which ``safe(share)`` holds, by bisection."""
    if safe(1.0):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(steps):
        t = 0.5 * (lo + hi)
        lo, hi = (t, hi) if safe(t) else (lo, t)
    return lo


def smoothstep(a, b, x):
    """Cubic step from 0 at ``a`` to 1 at ``b``. Runs backwards when ``b < a``."""
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def vertex_area(points, tri):
    """Normals and summed triangle areas, the sample weights of the fairing."""
    a, b, c = points[tri].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    size = np.linalg.norm(cross, axis=1)
    normal = np.zeros_like(points, float)
    area = np.zeros(len(points))
    for k in range(3):
        np.add.at(normal, tri[:, k], cross)
        np.add.at(area, tri[:, k], size)
    return unit(normal), area


def mls(points, normals, ids, sigma=2.5, *, area=None, block=512):
    """Quadratic moving least squares. Fit height without averaging tangential positions.

    Port of ``head/smoothing.js`` (Humanoit, MIT). A neighbour counts by its
    area, a Gaussian of its distance out to 2.9 sigma and a soft gate on normal
    agreement, so a dense patch or the far sheet of a fold cannot take over.
    """
    if not 0 < sigma < 50:
        raise ValueError("Invalid MLS scale")
    points = np.asarray(points, float)
    normals = np.asarray(normals, float)
    ids = np.asarray(ids, int)
    weight = np.ones(len(points)) if area is None else np.asarray(area, float)
    if weight.shape != (len(points),) or np.any(weight < 0):
        raise ValueError("Invalid sample area")
    tree = cKDTree(points)
    delta = np.zeros_like(points)
    for start in range(0, len(ids), block):
        part = ids[start : start + block]
        near = tree.query_ball_point(points[part], 2.9 * sigma)
        count = np.fromiter(map(len, near), int, len(part))
        row = np.repeat(np.arange(len(part)), count)
        j = np.concatenate(near).astype(int)
        n = unit(normals[part])
        d = points[j] - points[part[row]]
        align = (n[row] * normals[j]).sum(1)
        w = (
            weight[j]
            * np.exp(-0.5 * (d * d).sum(1) / sigma**2)
            * smoothstep(0.35, 0.8, align)
        )
        used = w > 0
        row, j, d, w = row[used], j[used], d[used], w[used]
        axis = np.eye(3)[abs(n).argmin(1)]
        t = unit(np.cross(n, axis))
        b = np.cross(n, t)
        x = (d * t[row]).sum(1) / sigma
        y = (d * b[row]).sum(1) / sigma
        h = (d * n[row]).sum(1)
        a = np.column_stack((np.ones_like(x), x, y, x * x, x * y, y * y))
        moment = np.zeros((len(part), 6, 6))
        rhs = np.zeros((len(part), 6))
        for k in range(6):
            rhs[:, k] = np.bincount(row, w * a[:, k] * h, len(part))
            for m in range(k, 6):
                moment[:, k, m] = moment[:, m, k] = np.bincount(
                    row, w * a[:, k] * a[:, m], len(part)
                )
        total = np.maximum(moment[:, 0, 0], 1e-30)
        moment /= total[:, None, None]
        rhs /= total[:, None]
        enough = np.bincount(row, minlength=len(part)) >= 7
        # A thin strip leaves the quadratic open. Skip it, do not invent a height.
        # This gate takes the place of the small ridge in the source.
        enough &= np.linalg.eigvalsh(moment)[:, 0] > 1e-7
        if enough.any():
            fit = np.linalg.solve(moment[enough], rhs[enough][:, :, None])[:, 0, 0]
            delta[part[enough]] = n[enough] * fit[:, None]
    return delta


def fair(points, tri, mask, strength, *, radii=(5.2, 7.5, 9.0), travel=0.65):
    """Smooth marked skin without shrinking it, in mm. ``strength`` runs 0 to 1.

    Three passes of growing radius build on one another, normals renewed each
    time, and the strength blends between neighbouring results. One pass moves
    a vertex by less than ``travel``.
    """
    p = np.asarray(points, float)
    mask = np.asarray(mask, float)
    t = np.broadcast_to(np.asarray(strength, float), (len(p),))
    if mask.shape != (len(p),) or np.any((mask < 0) | (mask > 1)):
        raise ValueError("The fairing mask must lie between 0 and 1")
    if np.any((t < 0) | (t > 1)) or not travel > 0 or not len(radii):
        raise ValueError("Invalid fairing strength")
    ids = np.flatnonzero(mask > 0)
    levels = [p]
    for sigma in radii:
        q = levels[-1]
        normal, area = vertex_area(q, tri)
        step = (mls(q, normal, ids, sigma, area=area) * normal).sum(1)
        step = mask * travel * np.tanh(step / travel)
        levels.append(q + step[:, None] * normal)
    at = t * len(radii)
    low = np.minimum(at.astype(int), len(radii) - 1)
    stack = np.stack(levels)
    row = np.arange(len(p))
    a, b = stack[low, row], stack[low + 1, row]
    return a + (at - low)[:, None] * (b - a)


def lip_profile(distance, centers, widths, amplitudes, limit):
    """Evaluate compact cubic B-spline pads and share a single travel budget."""
    if np.any(np.asarray(widths) <= 0) or np.any(np.asarray(limit) < 0):
        raise ValueError("Invalid lip section")
    t = 2 * abs((np.asarray(distance)[..., None] - centers) / widths)
    pads = np.where(
        t < 1, 1 - 1.5 * t * t + 0.75 * t**3, 0.25 * np.maximum(0, 2 - t) ** 3
    )
    d = pads * amplitudes
    return d.sum(-1) * np.minimum(
        1, np.asarray(limit) / np.maximum(abs(d).sum(-1), 1e-12)
    )


def precision(points, ids, targets, radii):
    """Wendland C2 interpolation with absolute offsets and zero pins in the same solve."""
    ids = np.asarray(ids)
    r = np.broadcast_to(np.asarray(radii, float), (len(ids),))
    offsets = np.asarray(targets, float)
    if (
        not 1 <= len(ids) <= 256
        or len(set(ids)) != len(ids)
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= len(points))
        or not np.all((r > 0) & (r <= 90))
        or offsets.shape != (len(ids), 3)
        or not np.isfinite(offsets).all()
    ):
        raise ValueError("Invalid precision handles")

    def kernel(rows):
        d = cdist(rows, points[ids]) / r
        return np.maximum(0, 1 - d) ** 4 * (1 + 4 * d)

    matrix = kernel(points[ids])
    if np.linalg.cond(matrix) > 1e9:
        raise ValueError("Indistinguishable handles")
    coeff = np.linalg.solve(matrix, offsets)
    return np.vstack(
        [kernel(points[i : i + 4096]) @ coeff for i in range(0, len(points), 4096)]
    )


def brow_muscles(
    points,
    actions,
    ends,
    shortening,
    stiffness,
    damping=0.04,
    *,
    limit=1.0,
    restraints=None,
    metric=False,
):
    """Project fibre contraction onto measured RigLogic unit responses [N,3,K].

    ``limit`` caps the recruitment of each action, for example by what the
    active muscles make available and what the pose already uses. ``restraints``
    lists ``(point, stiffness)`` pairs that resist any travel. With ``metric``
    a fibre pulls by its shortening in mm, as in ``head/brow-muscles.js``
    (Humanoit, MIT, damping 0.48 there), otherwise by strain.
    """
    from scipy.optimize import lsq_linear

    i, j = np.asarray(ends).T
    lines = points[j] - points[i]
    length = np.linalg.norm(lines, axis=1)
    if (
        damping <= 0
        or np.any(np.asarray(stiffness) <= 0)
        or not np.all(abs(np.asarray(shortening)) <= 1)
    ):
        raise ValueError("Invalid muscle compliance")
    w = np.sqrt(stiffness)
    a = np.einsum("nd,ndk->nk", unit(lines), actions[j] - actions[i])
    scale = np.ones_like(length) if metric else 1 / length
    a = a * scale[:, None]
    count = a.shape[1]
    blocks = [w[:, None] * a, np.eye(count) * np.sqrt(damping)]
    goal = [-w * shortening * length * scale, np.zeros(count)]
    if restraints is not None and len(restraints):
        ids, hold = zip(*restraints, strict=True)
        hold = np.asarray(hold, float)
        if np.any(hold < 0) or not np.isfinite(hold).all():
            raise ValueError("Invalid muscle compliance")
        rows = actions[np.asarray(ids, int)] * np.sqrt(hold)[:, None, None]
        blocks.append(rows.reshape(-1, count))
        goal.append(np.zeros(3 * len(hold)))
    cap = np.broadcast_to(np.asarray(limit, float), (count,))
    if np.any(cap < 0) or np.any(cap > 1) or not np.isfinite(cap).all():
        raise ValueError("Recruitment is limited to 0..1")
    x = np.zeros(count)
    open_ = cap > 1e-9
    if open_.any():
        result = lsq_linear(
            np.vstack(blocks)[:, open_], np.concatenate(goal), bounds=(0, cap[open_])
        )
        if not result.success:
            raise ValueError("Unsolved brow system")
        x[open_] = result.x
    return x


def transport(direction, rest, posed):
    """Carry a local support pad with two tangents. Ignore local scale and shear."""

    def basis(anchors):
        base, u, v = np.moveaxis(np.asarray(anchors), -2, 0)
        x = unit(u - base)
        z = unit(np.cross(x, v - base))
        return np.stack((x, np.cross(z, x), z), axis=-1)

    r = basis(posed) @ np.swapaxes(basis(rest), -1, -2)
    return (r @ np.asarray(direction)[..., None])[..., 0]


def jaw(points, condyles, lower_weights, angle, slide, *, arch_scale=1):
    """Rigid TMJ excursion plus weighted skin/gum transport in the dental frame."""
    left, right = np.asarray(condyles)
    axis = unit(left - right)
    center = (left + right) / 2
    lower = np.asarray(lower_weights, float)[:, None]
    if (
        not np.all((lower >= 0) & (lower <= 1))
        or not np.isfinite(angle)
        or not 0.85 <= arch_scale <= 1.15
        or not np.isfinite(slide).all()
    ):
        raise ValueError("Invalid jaw fit")
    q = points - center
    q = q + (q @ axis)[:, None] * axis * (arch_scale - 1)
    moved = Rotation.from_rotvec(axis * angle).apply(q) + slide
    return q + center + lower * (moved - q)


def ocular(globe, pivots, lids, offset, follow, opening, closure):
    """Seat the globe and all its pivots together. Fade only added aperture on closure."""
    offset = np.asarray(offset, float)
    follow = np.asarray(follow, float)[:, None]
    if (
        not 0 <= closure <= 1
        or not np.all((follow >= 0) & (follow <= 1))
        or not np.all(abs(offset) <= [1.65, 1.45, 1.8])
    ):
        raise ValueError("Invalid eye support")
    travel = follow * offset
    travel[:, 1] += np.asarray(opening) * (1 - closure)
    return globe + offset, pivots + offset, lids + travel


def guided_step(points, tri, normal, distance, support, section, protected, config):
    """Intersect signed surface and frontal depth support before *each* move."""
    allowed = {
        "mls",
        "buccal_mm3",
        "malar_mm3",
        "transfer_mm3",
        "septum",
        "lip_mm",
        "pins",
    }
    if set(config) - allowed:
        raise ValueError("Unknown guided operator")
    x, y, z = points.T
    eligible = (
        (support > 0.5)
        & (normal[:, 2] > 0.5)
        & np.isfinite(section)
        & (abs(section) < 2.8)
        & (distance * section > 0)
        & (z > -40)
        & (y < -13)
        & (y > -112)
    )
    eligible[protected] = False
    capacity = np.where(
        eligible, np.minimum(abs(distance), abs(section) * normal[:, 2]), 0
    )
    safe = np.minimum(0.6, capacity)
    smooth = float(config.get("mls", 0))
    septum = float(config.get("septum", 0))
    if not 0 <= smooth <= 1 or not 0 <= septum <= 1:
        raise ValueError("Outside fairing limits")
    cheek = (abs(x) > 20) & (abs(x) < 58) & (y > -66) & (y < -15)
    chin = (abs(x) < 22) & (y < -88)
    raw = np.zeros(len(points))
    if smooth:
        active = np.flatnonzero(eligible & (cheek | chin))
        raw += smooth * (mls(points, normal, active) * normal).sum(1)
    transfer = float(config.get("transfer_mm3", 0))
    for side in (-1, 1):
        for region, cx, cy, amount in (
            ("buccal", 39, -49, -transfer),
            ("malar", 33, -27, transfer),
        ):
            volume = float(config.get(region + "_mm3", 0)) + amount
            if volume:
                if not abs(volume) <= 1500:
                    raise ValueError("Invalid cheek volume")
                pocket = (
                    np.maximum(
                        0, 1 - ((side * x - cx) / 19) ** 2 - ((y - cy) / 18) ** 2
                    )
                    ** 2
                )
                pocket *= 1 - septum * np.exp(-(((y + 38) / 2.5) ** 2))
                raw += cheek_volume(points, tri, pocket * eligible * cheek, volume)
    lip = float(config.get("lip_mm", 0))
    if not abs(lip) <= 1.5:
        raise ValueError("Outside lip budget")
    raw += lip_profile(y + 72, [-5, 5], [4, 4], [lip, lip], safe) * np.clip(
        (23 - abs(x)) / 9, 0, 1
    )
    if config.get("pins"):
        ids, radii, strength = np.asarray(config["pins"], float).T
        if (
            not np.all(ids == np.floor(ids))
            or not np.all((ids >= 0) & (ids < len(points)))
            or not np.all((strength >= 0) & (strength <= 1))
        ):
            raise ValueError("Invalid guide pins")
        ids = ids.astype(int)
        targets = strength * np.sign(distance[ids]) * safe[ids]
        pins = precision(
            points, ids, (targets - raw[ids])[:, None] * normal[ids], radii
        )
        raw += (pins * normal).sum(1)
    d = np.sign(distance) * np.clip(np.sign(distance) * raw, 0, safe)
    if not np.isfinite(d).all():
        raise ValueError("Invalid guided displacement")
    return d[:, None] * normal
