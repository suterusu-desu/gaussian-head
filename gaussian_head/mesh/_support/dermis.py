"""Linear-light surface optics. All distances and diffusion widths in mm."""

import numpy as np

# Prahl/OMLC extinction samples (400..700 nm), via Humanoit skin/spectrum.
WAVE = np.arange(400.0, 701.0, 10.0)
OXY = np.array(
    [
        266232,
        466840,
        480360,
        246072,
        102580,
        62816,
        44480,
        33209.2,
        26629.2,
        23684.4,
        20932.8,
        20035.2,
        24202.4,
        39956.8,
        53236,
        43016,
        32613.2,
        44496,
        50104,
        14400.8,
        3200,
        1506,
        942,
        610,
        442,
        368,
        319.6,
        294,
        277.6,
        276,
        290,
    ]
)
DEOXY = np.array(
    [
        223296,
        303956,
        407560,
        528600,
        413280,
        103292,
        23388.8,
        16156.4,
        14550,
        16684,
        20862,
        25773.6,
        31589.6,
        39036.4,
        46592,
        53412,
        53788,
        45072,
        37020,
        28324.4,
        14677.2,
        9443.6,
        6509.6,
        5148.8,
        4345.2,
        3750.12,
        3226.56,
        2795.12,
        2407.92,
        2051.96,
        1794.28,
    ]
)
SIGMA = np.array([0.080, 0.220, 0.432, 0.753, 1.411, 2.722])
LOBE = np.array(
    [
        [0.233, 0.455, 0.649],
        [0.1, 0.336, 0.344],
        [0.118, 0.198, 0],
        [0.113, 0.007, 0.007],
        [0.358, 0.004, 0],
        [0.078, 0, 0],
    ]
)


def matching():
    """Wyman analytic observer and linear sRGB primaries, white-normalized."""

    def bell(m, a, b):
        return np.exp(-0.5 * ((WAVE - m) * np.where(WAVE < m, a, b)) ** 2)

    xyz = np.column_stack(
        (
            1.056 * bell(599.8, 0.0264, 0.0323)
            + 0.362 * bell(442, 0.0624, 0.0374)
            - 0.065 * bell(501.1, 0.049, 0.0382),
            0.821 * bell(568.8, 0.0213, 0.0247) + 0.286 * bell(530.9, 0.0613, 0.0322),
            1.217 * bell(437, 0.0845, 0.0278) + 0.681 * bell(459, 0.0385, 0.0725),
        )
    )
    rgb = (
        xyz
        @ np.array(
            [
                [3.2406, -1.5372, -0.4986],
                [-0.9689, 1.8758, 0.0415],
                [0.0557, -0.204, 1.057],
            ]
        ).T
    )
    return rgb / rgb.sum(0)


def melanin(pheo):
    pheo = np.asarray(pheo, float)[..., None]
    return (1 - pheo) * 6.6e10 * WAVE**-3.33 + pheo * 2.9e14 * WAVE**-4.75


def spectrum(mel=0.05, pheo=0.18, depth=0.08, blood=0.012, oxygen=0.76):
    """Linear sRGB of a two-path skin reflectance. The inputs broadcast."""
    args = [np.asarray(x, float) for x in (mel, pheo, depth, blood, oxygen)]
    if not all(np.all((x >= 0) & (x <= 1)) for x in args):
        raise ValueError("Invalid skin fractions")
    mel, _, depth, blood, oxygen = (x[..., None] for x in args)
    d = blood * (oxygen * OXY + (1 - oxygen) * DEOXY) * np.log(10) * 150 / 645000
    paths = 0.37 * np.exp(-0.42 * d) + 0.63 * np.exp(-2.4 * d)
    return (np.exp(-2 * depth * mel * melanin(args[1])) * paths) @ matching()


def base_melanin(red):
    return 0.036 + 0.145 * (1 - np.asarray(red, float)) ** 3


def spectral_gain(red, **settings):
    m = base_melanin(red)
    base = spectrum(mel=m)
    change = np.log(np.maximum(0.006, spectrum(**{"mel": m, **settings}) / base))
    mean = (change @ [0.27, 0.63, 0.10])[..., None]
    return np.exp(mean + 0.56 * (change - mean) / (1 + 0.64 * abs(mean)))


BLOOD = 0.012


def chromophore_basis(red):
    """Log-RGB change per e-fold of melanin and of blood around one swatch."""
    m, step = base_melanin(red), 0.05
    up, down = np.exp(step), np.exp(-step)
    pigment = spectral_gain(red, mel=m * up) / spectral_gain(red, mel=m * down)
    blood = spectral_gain(red, blood=BLOOD * up) / spectral_gain(
        red, blood=BLOOD * down
    )
    return np.log(np.column_stack((pigment, blood))) / (2 * step)


def chromophores(contrast, red, *, noise=0.02, spread=(0.35, 0.45), shading=0.30):
    """Split small log-RGB contrast into melanin, blood and a grey remainder.

    Relief shading and gloss scale the three bands together and land in the grey
    term. Dye leaves a coloured trace fixed by the absorption spectra. The prior
    widths keep a noisy or achromatic observation from turning into pigment.
    Returns ``(concentration (n, 2) in e-folds, grey (n,))``.
    """
    y = np.asarray(contrast, float)
    if y.ndim != 2 or y.shape[1] != 3 or not np.isfinite(y).all():
        raise ValueError("Expected finite log-RGB contrast")
    a = np.column_stack((chromophore_basis(red), np.ones(3)))
    prior = np.diag(1 / np.square([*spread, shading]))
    x = y @ np.linalg.solve(a.T @ a / noise**2 + prior, a.T / noise**2).T
    return x[:, :2], x[:, 2]


def chromophore_gain(concentration, red, *, limit=0.30, size=65):
    """Reflectance ratio for melanin and blood changes around measured pigment.

    The change is relative, so an even field returns exactly one and the measured
    hue stays authoritative. ``limit`` bounds the log excursion of any channel.
    """
    q = np.asarray(concentration, "f4")
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all() or limit <= 0:
        raise ValueError("Expected finite melanin and blood changes")
    m, span = base_melanin(red), 1.2
    axis = np.exp(np.linspace(-span, span, size))
    a, b = np.meshgrid(axis, axis, indexing="ij")
    table = np.log(spectral_gain(red, mel=m * a, blood=BLOOD * b))
    table = (limit * np.tanh(table / limit)).astype("f4")
    xy = (np.clip(q, -span, span) + span) * ((size - 1) / (2 * span))
    i = np.minimum(xy.astype("i4"), size - 2)
    f = xy - i
    out = np.zeros((len(q), 3), "f4")
    for u in (0, 1):
        for v in (0, 1):
            w = (f[:, 0] if u else 1 - f[:, 0]) * (f[:, 1] if v else 1 - f[:, 1])
            out += w[:, None] * table[i[:, 0] + u, i[:, 1] + v]
    return np.exp(out)


def diffusion(cosine, curvature):
    """Cylinder reference for preview. No SSS convolution in the Cycles albedo."""
    t = np.arange(-32, 33) / 8
    angle = SIGMA[:, None] * curvature * t
    w = np.exp(-0.5 * t * t) * (abs(angle) <= np.pi)
    w /= w.sum(1, keepdims=True)
    sample = np.maximum(0, np.cos(angle - np.arccos(np.clip(cosine, -1, 1))))
    return (w * sample).sum(1) @ LOBE


def variance_roughness(roughness, slopes, sigma):
    """Preserve unresolved slope variance when changing normal mip level."""
    from scipy.ndimage import gaussian_filter

    def filter_xy(v):
        return gaussian_filter(v, (sigma, sigma, 0), mode="reflect")

    variance = np.maximum(0, filter_xy(slopes**2) - filter_xy(slopes) ** 2).sum(-1)
    return np.minimum(1, (roughness**4 + variance) ** 0.25)


def lean(slopes, sigma):
    """Band-limit a slope map and return the variance that it can no longer show.

    Unlike :func:`variance_roughness`, the returned slopes are the filtered ones.
    Slope energy is then carried once, either by the normal or by the roughness.
    """
    from scipy.ndimage import gaussian_filter

    def blur(v):
        return gaussian_filter(v, (sigma, sigma, 0), mode="reflect")

    mean = blur(slopes)
    return mean, np.maximum(0, blur(slopes**2) - mean**2).sum(-1)


def widen(roughness, variance):
    """GGX roughness with unresolved 2D slope variance added to alpha squared."""
    return np.minimum(1, (np.asarray(roughness) ** 4 + variance) ** 0.25)


def narrow(roughness, variance, floor=0.26):
    """Remove slope variance already carried by the normal map from a total lobe.

    The apparent lobe of a distant patch stays at ``roughness``. Close up it
    breaks into facets with a sharper lobe, which is what a glint is.
    """
    return np.maximum(np.asarray(roughness) ** 4 - variance, floor**4) ** 0.25


def patch(points):
    """Periodic solid variation in bind coordinates, independent of UV islands."""
    p = np.asarray(points) / 64 * (2 * np.pi)
    return np.sin(p @ [[1, 3, 4], [2, -1, 7], [1, 2, -3]] + [1.0, 2.0, 4.0]) @ [
        0.5,
        0.32,
        0.18,
    ]


def collar_field(head, body, ring, samples, color, roughness):
    """Carry neck reflectance across the shared boundary in millimetre bind space.

    The studio stores no body UVs. Limit observations to the real upper neck,
    then extend the local angular variation through the field below the join.
    """
    from scipy.spatial import cKDTree

    points = np.vstack((head, body))
    seam = head[ring]
    if len(ring) != 92 or len(np.unique(ring)) != 92:
        raise ValueError("Expected the welded collar")
    depth = -samples[:, 2]
    valid = (
        (depth > 111)
        & (depth < 130)
        & (abs(samples[:, 1]) < 59)
        & (samples[:, 0] < -12)
        & (color[:, 0] > color[:, 2])
        & (color.min(1) > 0.012)
        & (color.max(1) < 0.92)
        & (roughness > 0.1)
        & (roughness < 0.95)
    )
    if valid.sum() < 32:
        raise ValueError("Insufficient measured neck samples")
    center = np.median(samples[valid, :2], axis=0)

    def direction(p):
        q = p[:, :2] - center
        return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-7)

    _, idx = cKDTree(direction(samples[valid])).query(direction(points), k=24)
    values = np.column_stack((color[valid], roughness[valid]))
    field = np.median(values[idx], axis=1)
    field[:, :3] *= 1 + 0.025 * patch(points)[:, None]
    # Complete the handoff on the head side. All triangles below it share
    # the same interpolated point attributes, including the common ring.
    distance = cKDTree(seam).query(head)[0]
    t = np.clip((42 - distance) / 34, 0, 1)
    mix = np.r_[t * t * (3 - 2 * t), np.ones(len(body))]
    if not np.isfinite(field).all():
        raise ValueError("Invalid cervical field")
    return {
        "mix": mix.astype("f4"),
        "surface": field.astype("f4"),
        "observations": int(valid.sum()),
    }


def vermilion(tissue, dye, coverage):
    """Thin Kubelka–Munk layer over the native tissue."""
    coat = np.clip(dye, 0.001, 0.985)
    t = (1 - np.clip(np.asarray(coverage), 0, 1))[..., None] ** [0.48, 0.84, 0.71]
    denom = 1 - (coat * t) ** 2
    r = coat * (1 - t * t) / denom
    transmission = (1 - coat**2) * t / denom
    return r + transmission**2 * tissue / np.maximum(0.001, 1 - tissue * r)


def lip_chart(rgb, left, right, size=(256, 64)):
    """Fit an appearance chart. Trace two banks around the local dark seam.

    Contact is excluded from both independent resamplings. No shape fitting.
    """
    import cv2
    from scipy.ndimage import gaussian_filter1d

    left, right = sorted(
        [np.asarray(left, float), np.asarray(right, float)], key=lambda a: a[0]
    )
    width, height = size
    span = right[0] - left[0]
    if span < 16 or height % 2 or height < 8:
        raise ValueError("Insufficient mouth support")
    u = np.linspace(0, 1, width, dtype="f4")
    x, y = (left[:, None] + (right - left)[:, None] * u).astype("f4")
    grid = np.linspace(-0.35, 0.35, height * 2, dtype="f4")
    rows = y + grid[:, None] * np.float32(span)
    if (
        x.min() < 0
        or x.max() >= rgb.shape[1] - 1
        or rows.min() < 0
        or rows.max() >= rgb.shape[0] - 1
    ):
        raise ValueError("Lip chart outside sensor")
    colors = (
        cv2.remap(rgb, np.broadcast_to(x, rows.shape), rows, cv2.INTER_LINEAR).astype(
            "f4"
        )
        / 255
    )
    red, green, blue = colors.transpose(2, 0, 1)
    pigment = (red + blue - 2 * green) / (red + green + blue + 0.05)
    contrast = pigment - np.median(pigment[:12], axis=0)
    seam = np.argmin(green + 3 * grid[:, None] ** 2, axis=0)
    seam = gaussian_filter1d(seam.astype(float), 4).clip(height * 0.6, height * 1.4)
    contours = []
    banks = []
    for sign in (-1, 1):
        d = sign * (np.arange(len(grid))[:, None] - seam)
        score = np.where((d > 1) & (d < height * 0.85), np.maximum(0, contrast), 0)
        cdf = score.cumsum(0) if sign > 0 else score[::-1].cumsum(0)
        edge = (cdf >= 0.9 * cdf[-1]).argmax(0)
        edge = edge if sign > 0 else len(grid) - 1 - edge
        edge = seam + sign * gaussian_filter1d(
            (sign * (edge - seam)).clip(4, height * 0.78), 4
        )
        contours.append(edge)
        v = np.linspace(0, 1, height // 2)[:, None]
        row = (1 - v) * (seam + sign * 2) + v * edge
        sample = cv2.remap(
            colors,
            np.broadcast_to(np.arange(width, dtype="f4"), row.shape),
            row.astype("f4"),
            cv2.INTER_LINEAR,
        )
        broad = cv2.GaussianBlur(sample, (0, 0), 3)
        spec = np.maximum(0, (sample - broad).min(2))
        clean = np.maximum(0, sample - spec[..., None])
        banks.append(clean[::-1] if sign < 0 else clean)
    chart = np.vstack(banks)
    if np.percentile(contrast, 90) < 0.01:
        raise ValueError("No supported vermilion")
    return chart, np.stack([contours[0], seam, contours[1]]) / (2 * height - 1)


def fit_lip_chart(chart, sections, x, y):
    """Horizontal registration and independent upper/lower material lookup."""
    import cv2

    if not (np.all(np.diff(sections, axis=0) > 0) and np.all(np.diff(x) > 0)):
        raise ValueError("Folded lip registration")
    u = np.interp(np.arange(chart.shape[1]), x, np.linspace(0, 1, len(x)))
    top, seam, bottom = sections
    v = np.where(y < seam, (y - top) / (seam - top), 1 + (y - seam) / (bottom - seam))
    return cv2.remap(
        chart,
        np.broadcast_to(u * (chart.shape[1] - 1), v.shape).astype("f4"),
        (v * (chart.shape[0] - 1) * 0.5).astype("f4"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
