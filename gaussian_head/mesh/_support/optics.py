"""Rest-space eye optics and image-space calibration. Forward axis is +X."""

import numpy as np

from .dermis import WAVE, matching, melanin


def rim_fit(samples):
    """Robust circle fit for a near-frontal view. Require support on both sides."""
    from scipy.optimize import least_squares

    a = np.asarray(samples, float)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 12 or not np.isfinite(a).all():
        raise ValueError("Insufficient rim data")

    def error(q):
        return np.linalg.norm(a - q[:2], axis=1) - q[2]

    center = np.median(a, axis=0)
    guess = [*center, np.median(np.linalg.norm(a - center, axis=1))]
    q = least_squares(error, guess, loss="soft_l1", f_scale=1.5).x
    good = abs(error(q)) < max(2, 0.06 * q[2])
    dx, dy = (a[good] - q[:2]).T
    sectors = np.unique(np.floor((np.arctan2(dy, dx) + np.pi) * 6 / np.pi) % 12)
    if good.sum() < 12 or len(sectors) < 6 or q[2] < 2 or np.ptp(dx) < 1.6 * q[2]:
        raise ValueError("Partial iris rim")
    return {
        "center": q[:2].tolist(),
        "radius": float(q[2]),
        "support": int(good.sum()),
        "sectors": len(sectors),
        "rms": float(np.sqrt(np.mean(error(q)[good] ** 2))),
    }


def iris_rim(rgb, inner, outer):
    """Sample outward limbal gradients away from upper and lower lash lines."""
    import cv2

    a, b = np.asarray(inner), np.asarray(outer)
    width = np.linalg.norm(a - b)
    center = 0.5 * (a + b)
    angles = np.linspace(-0.83, 0.83, 64)
    dirs = np.stack((np.cos(angles), np.sin(angles)), 1)
    dirs = np.vstack([dirs, -dirs])
    radii = np.linspace(0.115, 0.29, 88) * width
    uv = center + radii[None, :, None] * dirs[:, None, :]
    if width < 35 or np.any(uv < 0) or np.any(uv >= np.array(rgb.shape[:2][::-1]) - 1):
        raise ValueError("Insufficient eye support")
    rays = cv2.remap(
        rgb[:, :, 1], *(uv.astype("f4").transpose(2, 0, 1)), cv2.INTER_LINEAR
    )
    gradient = np.gradient(cv2.GaussianBlur(rays.astype("f4"), (0, 0), 1.6), axis=1)
    peaks = gradient.argmax(1)
    valid = (gradient.max(1) > 2) & (peaks > 2) & (peaks < 85)
    fit = rim_fit(uv[valid, peaks[valid]])
    if (
        np.linalg.norm(fit["center"] - center) > 0.12 * width
        or not 0.12 < fit["radius"] / width < 0.29
    ):
        raise ValueError("Unsupported iris relative to canthi")
    fit["radius_ratio"] = fit["radius"] / width
    fit["offset_ratio"] = ((fit["center"] - center) / width).tolist()
    return fit


def calibrate_pattern(uv, xyz, projection, fit):
    """Bind a measured rim to the globe's actual UV axes, including a mirrored chart."""
    st = uv.reshape(-1, 2) * [1, -1] + [-0.5, 0.5]
    xy = xyz.reshape(-1, 3)[:, [1, 2, 0]] @ projection[:, :3].T + projection[:, 3]
    local = np.linalg.norm(st, axis=1) < 0.13
    basis = np.column_stack((st[local], np.ones(local.sum())))
    model, _, rank, _ = np.linalg.lstsq(basis, xy[local], rcond=None)
    if rank < 3 or np.linalg.cond(model[:2]) > 3:
        raise ValueError("Insufficient forward iris chart")
    residual = np.asarray(fit["center"]) - model[2]
    offset = np.linalg.solve(model[:2].T, residual)
    offset *= min(1, 0.012 / max(1e-9, np.linalg.norm(offset)))
    fit.update(
        offset_uv=offset.tolist(),
        before_px=float(np.linalg.norm(residual)),
        after_px=float(np.linalg.norm(residual - offset @ model[:2])),
        samples=int(local.sum()),
    )
    return offset


def iris_texture(base, ratio, seed=11, pigment=0.17, offset=(0.0, 0.0)):
    """Periodic polar stroma, wavelength-dependent single scatter and branching vessels."""
    import cv2

    h, w = base.shape[:2]
    if w != h or not 0.12 < ratio < 0.29 or not 0 <= pigment <= 1:
        raise ValueError("Invalid calibrated iris")
    density, relief = stroma(seed)
    r = np.mgrid[:160, :1024][0]
    fibres = np.log(density)
    fibres -= fibres.mean(1, keepdims=True)
    cleft = np.clip(0.5 - relief, 0, 0.5) * 2
    scatter = (550 / WAVE) ** 4
    # The signed map already includes the identity's melanin. Apply spectral
    # *ratios* around it and vary optical path length with the local stroma.
    y, x = (np.indices((h, w), dtype="f4") + 0.5) / w - 0.5
    radius = np.hypot(x, y)
    native = np.median(base[(radius > 0.075) & (radius < 0.12)], axis=0) / 255

    def response(fraction):
        return np.maximum(
            ((1 - np.exp(-0.28 * scatter)) * np.exp(-0.4 * fraction * melanin(0.22)))
            @ matching(),
            0.0002,
        )

    concentrations = np.linspace(0, 1, 256)[:, None]
    gain = np.clip(response(concentrations) / response(0.17), 0.5, 1.6)
    pigment_index = np.rint(
        255 * np.clip(pigment + 0.026 * cleft - 0.019 * fibres, 0, 1)
    ).astype(int)
    color = native**2.2 * gain[pigment_index]
    light = np.exp(0.9 * fibres) * (1 - 0.76 * np.exp(-(((r - 157) / 14) ** 2)))
    polar = np.clip(255 * (color * light[..., None]) ** (1 / 2.2), 0, 255).astype("u1")
    if not np.linalg.norm(offset) <= 0.012001:
        raise ValueError("Pattern offset exceeds the optical budget")
    weight = np.clip((0.205 - radius) / 0.05, 0, 1)
    x -= np.float32(offset[0]) * weight
    y -= np.float32(offset[1]) * weight
    base = cv2.remap(
        base,
        (x + 0.5) * w - 0.5,
        (y + 0.5) * h - 0.5,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    radius = np.hypot(x, y)
    limbus = 0.154 * np.clip(ratio / 0.207, 0.87, 1.06)
    radial = (radius - 0.051) / (limbus - 0.051)
    iris = cv2.remap(
        polar,
        np.arctan2(y, x) * (1024 / (2 * np.pi)),
        np.clip(radial * 159, 0, 159).astype("f4"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )
    alpha = (np.clip(radial * 20, 0, 1) * np.clip((1.04 - radial) * 16, 0, 1))[
        ..., None
    ]
    rgb = base + alpha * 0.73 * (iris.astype("f4") - base)
    # The vessel plane is stated around a 6.04 mm iris. The chart gives its radius.
    fine, deep = capillaries(1024, seed)
    span = 26.18 * limbus / 6.04
    u, v = (((a / span + 0.5) * 1024 - 0.5).astype("f4") for a in (x, y))
    fine, deep = (cv2.remap(a, u, v, cv2.INTER_LINEAR) for a in (fine, deep))
    vein = vessel_transmission(0.25 * fine, 0.18 * deep) ** (1 / 2.2)
    return np.clip(rgb * vein, 0, 255).astype("u1")


def _smooth(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _bell(x):
    return np.exp(-np.square(x))


def turn_noise(seed):
    """Value noise in turns and radius. The lattice wraps, so no seam shows."""
    table = np.random.default_rng(seed).uniform(-1, 1, 65536)

    def read(turn, count, r):
        x = np.asarray(turn) * count
        i, j = np.floor(x).astype(int), np.floor(r).astype(int)
        u, v = _smooth(0, 1, x - i), _smooth(0, 1, r - j)
        a, b = (i % count) * 317, ((i + 1) % count) * 317
        low, high = j * 1571, (j + 1) * 1571
        first = (1 - u) * table[(low + a) & 65535] + u * table[(low + b) & 65535]
        second = (1 - u) * table[(high + a) & 65535] + u * table[(high + b) & 65535]
        return (1 - v) * first + v * second

    return read


def stroma(seed=7891, columns=1024, rows=160):
    """Iris structure from pupil margin to limbus, with no colour of its own.

    Port of ``stroma`` in Humanoit ``src/portrait/iris.js`` (MIT). Local changes of
    angular phase bend the fibres around the clefts of the collarette. Returns the
    relative pigment density and a relief in 0 to 1, both ``(rows, columns)``.
    """
    n = turn_noise(seed)
    r, x = np.mgrid[:rows, :columns]
    a, r = x / columns, r / (rows - 1)
    zero = np.zeros_like(a)
    collar = 0.285 + 0.089 * n(a, 22, zero + 5) + 0.064 * n(a, 52, zero + 1)
    collar += 0.03 * n(a, 127, zero + 4)
    pigment = 0.16 * n(a, 16, zero + 15) + 0.08 * n(a, 40, zero + 3)
    q = a + 0.004 * n(a, 17, r * 3) + 0.0018 * n(a, 53, r * 6)
    q += 0.0007 * n(a, 116, r * 9)
    band = r - collar
    cleft = _smooth(0.09, 0.76, n(q, 66, r * 7) + 0.18 * n(q, 183, r * 19))
    crypt = cleft * (0.25 + 0.75 * _bell(band / 0.21))
    ridge = _bell((band + 0.028 * n(q, 90, zero + 1)) / 0.057)
    bundles = n(q, 89, r * 4) + 0.5 * n(q, 163, r * 6)
    threads = n(q, 318, r * 6) + 0.56 * n(q, 478, r * 11) + 0.36 * n(q, 380, r * 25)
    fine = n(a, 641, r * 88)
    wave = 54 * r + 1.8 * n(a, 12, zero + 4) + n(a, 60, r * 3)
    groove = _smooth(0.4, 0.72, r) * (0.5 + 0.5 * np.cos(wave)) ** 5
    density = 0.97 + pigment + 0.24 * ridge + 0.19 * bundles + 0.155 * threads
    density += 0.07 * fine - 0.46 * crypt - 0.17 * groove
    density = np.maximum(0.23, density) * (1 - 0.38 * _bell(r / 0.086))
    relief = 0.44 + 0.28 * ridge + 0.32 * threads + 0.21 * bundles - 0.5 * crypt
    return density.astype("f4"), np.clip(relief, 0, 1).astype("f4")


def capillaries(size=2048, seed=7891, iris=6.04, extent=26.18):
    """Branching scleral vessels around the iris centre, in the frontal eye plane.

    Port of ``sclera`` in Humanoit ``src/portrait/iris.js`` (MIT). A broad defocused
    layer lies under finer meandering branches that arch where they meet the limbus.
    Returns optical coverage in 0 to 1 for the fine and the deep layer.
    """
    rng = np.random.default_rng(seed)
    scale, out = size / extent, np.zeros((2, size, size), "f4")

    def stroke(x, y, width, strength, deep):
        u, v = (x + extent / 2) * scale - 0.5, (y + extent / 2) * scale - 0.5
        radius = width * scale + (1.22 if deep else 0.47) * size / 1024
        reach = int(np.ceil(radius * 1.85))
        i0, i1 = max(0, int(u) - reach), min(size, int(u) + reach + 2)
        j0, j1 = max(0, int(v) - reach), min(size, int(v) + reach + 2)
        if i0 >= i1 or j0 >= j1:
            return
        dx, dy = np.arange(i0, i1) - u, np.arange(j0, j1) - v
        spot = np.exp(-(dx[None] ** 2 + dy[:, None] ** 2) / radius**2) * strength
        view = out[int(deep), j0:j1, i0:i1]
        np.maximum(view, spot, out=view)

    def grow(x, y, angle, width, limit, level, deep):
        step, phase = 0.032, rng.uniform(0, 2 * np.pi)
        sway, amplitude = (0.12, 65 / 255) if deep else (0.38, 174 / 255)
        drift, fork, heading = 0.0, 0.48 + rng.random(), angle
        for d in np.arange(0, limit, step):
            distance = np.hypot(x, y)
            if not iris * 1.028 <= distance <= iris * 2.4:
                return
            fade = 1 - d / limit
            taper = (0.46 + 0.54 * fade) * _smooth(0, 0.24, fade)
            alpha = amplitude * taper * min(1, width / 0.025)
            stroke(x, y, width * taper, alpha, deep)
            if not deep and distance < iris * 1.118 and fade > 0.1:
                sign = rng.choice([-1, 1])
                for k in range(33):
                    heading += sign * 0.085
                    x, y = x + np.cos(heading) * 0.021, y + np.sin(heading) * 0.021
                    stroke(x, y, width * taper * 0.78, alpha * (1 - k / 33), False)
                return
            drift = 0.86 * drift + (rng.random() - 0.5) * sway * 0.16
            heading += drift + 0.075 * (angle - heading)
            heading += sway * 0.043 * np.sin(7 * d + phase)
            x, y = x + step * np.cos(heading), y + step * np.sin(heading)
            if level and d > fork and fade > 0.19:
                turn = rng.choice([-1, 1]) * (0.29 + 0.72 * rng.random())
                reach = (limit - d) * (0.46 + 0.6 * rng.random())
                grow(x, y, heading + turn, width * 0.62, reach, level - 1, deep)
                fork = d + 0.75 + 1.75 * rng.random()

    for deep, count in ((True, 21), (False, 48)):
        for i in range(count):
            a = 2 * np.pi * (i + rng.random()) / count
            r = iris * (1.945 + 0.29 * rng.random())
            width = 0.059 + 0.031 * rng.random() if deep else 0.019
            width += 0 if deep else 0.024 * rng.random()
            angle = a + np.pi + (rng.random() - 0.5) * 0.61
            limit = 4 + rng.random() * 5
            grow(
                r * np.cos(a),
                r * np.sin(a),
                angle,
                width,
                limit,
                1 if deep else 2,
                deep,
            )
    return out[0], out[1]


def vessel_transmission(fine, deep):
    """Linear RGB transmission of the two layers.

    The source takes less blue than green out of a vessel, which reads as violet on
    a white base. Haemoglobin absorbs both alike here, so blue follows green.
    """
    fine, deep = np.asarray(fine)[..., None], np.asarray(deep)[..., None]
    encoded = 1 - fine * [0.15, 1.15, 1.05] - deep * [0.54, 1.20, 1.10]
    return np.clip(encoded, 0.05, 1) ** 2.2


def corneal_focus(tilt, *, depth=0.60, radius=1.39, index=1.336, rays=401, bins=48):
    """Irradiance on the iris behind a spherical cornea, by forward ray tracing.

    Lengths are in iris radii and ``tilt`` is the light's angle from the optical
    axis. The light travels towards +x as it descends, so its focus moves to +x,
    the side away from the lamp. The result is relative to an open iris at the same
    tilt. Reflection is not included, so the sum is an upper bound on the energy.
    """
    if not 0 <= tilt < 1.3 or index <= 1 or radius <= 1:
        raise ValueError("Expected an oblique light on a convex cornea")
    span = np.linspace(-1.35, 1.35, rays)
    x, y = np.meshgrid(span, span)
    inside = x * x + y * y < 1.0
    x, y = x[inside], y[inside]
    n = np.column_stack((x, y, np.sqrt(radius**2 - x * x - y * y))) / radius
    base = np.sqrt(radius**2 - 1)
    d = np.array([np.sin(tilt), 0, -np.cos(tilt)])
    c = -(n @ d)
    lit = c > 0.05
    k = np.sqrt(1 - (1 - c * c) / index**2)
    t = d / index + (c / index - k)[:, None] * n
    drop = depth + n[:, 2] * radius - base
    hit = np.column_stack((x, y)) + t[:, :2] * (drop / -t[:, 2])[:, None]
    flux = np.where(lit, c / n[:, 2], 0)
    edges = np.linspace(-1, 1, bins + 1)
    image, _, _ = np.histogram2d(hit[:, 1], hit[:, 0], (edges, edges), weights=flux)
    cell = (2 / bins) ** 2 / (span[1] - span[0]) ** 2
    return image / (cell * np.cos(tilt)), 0.5 * (edges[1:] + edges[:-1])


def focus_slope(depth=0.60, radius=1.39, index=1.336, tilts=(0.35, 0.6, 0.85)):
    """Concavity that makes a diffuse iris brighten as the refracted light would.

    A normal tilted inwards by ``k q`` adds ``-k q . L`` to the cosine. It is odd in
    ``q``, so it moves light across the iris towards the side away from the lamp and
    adds none in total. ``k`` is the least-squares match to the traced irradiance.
    """
    num = den = 0.0
    for tilt in tilts:
        image, axis = corneal_focus(tilt, depth=depth, radius=radius, index=index)
        x, y = np.meshgrid(axis, axis)
        use = (x * x + y * y < 0.62**2) & (image > 0)
        basis = x[use] * np.tan(tilt)
        num += (basis * (image[use] - image[use].mean())).sum()
        den += (basis * basis).sum()
    return float(np.clip(num / den, 0, 0.45))


def cap_normals(shell, globes):
    """Intersect sclera and corneal spheres at the limbus, smoothly blend normals."""
    centers = np.array([(g.min(0) + g.max(0)) / 2 for g in globes])
    radius = np.array([np.ptp(g[:, 1]) / 2 for g in globes])
    side = np.linalg.norm(shell[:, None] - centers, axis=2).argmin(1)
    rel = (shell - centers[side]) / radius[side, None]

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-10)

    rho = np.linalg.norm(rel[:, 1:], axis=1)
    rc, limbus = 0.65, 0.48
    offset = np.sqrt(1 - limbus**2) - np.sqrt(rc**2 - limbus**2)
    t = np.clip((limbus + 0.035 - rho) / 0.07, 0, 1) * np.clip(
        (rel[:, 0] - 0.7) * 10, 0, 1
    )
    t = (t * t * (3 - 2 * t))[:, None]
    cap = np.column_stack((np.sqrt(np.maximum(0, rc**2 - rho**2)), rel[:, 1:]))
    height = np.maximum(0, cap[:, 0] + offset - np.sqrt(np.maximum(0, 1 - rho**2)))
    return unit((1 - t) * unit(rel) + t * unit(cap)), height * t[:, 0] * radius[side]


def fit_film(points, triangles, indices, targets, stiffness=0.1):
    """Sparse cotangent restriction of the film with hard limbus or duct anchors."""
    from scipy.sparse import coo_matrix, diags, eye
    from scipy.sparse.linalg import spsolve

    mesh = np.asarray(points, float)
    ids = np.asarray(indices)
    if len(np.unique(ids)) != len(ids) or not len(ids) or stiffness <= 0:
        raise ValueError("Invalid film anchors")
    i, j, k = np.vstack([np.roll(triangles, a, axis=1) for a in range(3)]).T
    a, b = mesh[i] - mesh[k], mesh[j] - mesh[k]
    area = np.linalg.norm(np.cross(a, b), axis=1)
    if np.any(area < 1e-15):
        raise ValueError("Degenerate film triangle")
    adj = coo_matrix(
        (0.5 * (a * b).sum(1) / area, (i, j)), shape=(len(mesh), len(mesh))
    ).tocsr()
    adj = adj + adj.T
    lap = diags(np.asarray(adj.sum(1)).ravel()) - adj
    mat = (lap.T @ lap + stiffness * eye(len(mesh))).tocsr()
    free = np.setdiff1d(np.arange(len(mesh)), ids)
    d = np.zeros_like(mesh)
    d[ids] = targets - mesh[ids]
    if len(free):
        d[free] = spsolve(mat[free][:, free], -(mat[free][:, ids] @ d[ids]))
    return mesh + d


def horizon(points, normal, triangles, ids):
    """Two-ring horizon estimate for the preview, separate from path-traced visibility."""
    near = [set() for _ in points]
    for tri in triangles:
        for i in tri:
            near[i].update(tri)
    result = np.zeros(len(points))
    for i in ids:
        ring = set().union(*(near[j] for j in near[i])) - {i}
        if ring:
            d = points[list(ring)] - points[i]
            cos = (d @ normal[i]) / np.maximum(1e-12, np.linalg.norm(d, axis=1))
            result[i] = np.clip(3.15 * np.mean(np.maximum(0, cos - 0.035)), 0, 1)
    return result


def film_packet(neutral, mesh):
    """Solve an auxiliary optical surface without moving the approved wet margin."""
    eyes = [neutral[k].astype(float) for k in ("eyeLeft", "eyeRight")]
    film = neutral["eyeshell"].astype(float)
    ideal, rise = cap_normals(film, eyes)
    # Fix both the limbus and the central curvature. Extend the displacement
    # smoothly through the short transition with the native triangle adjacency.
    tri = mesh["eyeshell_tri"]
    peak = rise.max()
    if not 0.0003 < peak < 0.002:
        raise ValueError("Missing anterior corneal support")
    pins = np.flatnonzero((rise <= peak * 0.015) | (rise > peak * 0.28))
    target = film[pins].copy()
    target[:, 0] += rise[pins]
    fitted = fit_film(film, tri, pins, target)

    def normals(xyz):
        a, b, c = xyz[tri].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)
        n = np.zeros_like(xyz)
        for col in tri.T:
            np.add.at(n, col, area)
        return n / np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))

    delta = normals(fitted) - normals(film)
    shape = ideal + np.clip(1 - rise[:, None] / (0.3 * peak), 0, 1) * delta
    shape /= np.maximum(1e-10, np.linalg.norm(shape, axis=1, keepdims=True))
    # Only the native lower edge carries the narrow meniscus highlight.
    edge = neutral["eyeEdge"]
    centers = np.stack([(g.max(0) + g.min(0)) * 0.5 for g in eyes])
    which = np.linalg.norm(edge[:, None] - centers, axis=2).argmin(1)
    vertical = edge[:, 2] - centers[which, 2]
    meniscus = np.clip(-vertical / 0.002, 0, 1)
    return {
        "normal": shape.astype("f4"),
        "height": rise,
        "rest": neutral["eyeshell"],
        "meniscus": meniscus.astype("f4"),
    }
