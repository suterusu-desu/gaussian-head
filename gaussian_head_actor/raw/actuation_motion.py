"""Offline jaw/smile calibration for a bounded full-head GNM controller."""

import numpy as np
from gaussian_head_actor.raw.lower import gram
from gaussian_head_actor.volumetric.controls import _hermite, _hinge_amount, curve


def _smooth(n, width):
    """Discrete diffusion with fixed end poses and convex weights."""
    matrix = np.eye(n)
    variance = (width * (n - 1)) ** 2
    for i in range(int(np.ceil(2 * variance))):
        rate = min(0.25, (variance - 0.5 * i) / 2)
        matrix[1:-1] += rate * np.diff(matrix, n=2, axis=0)
    return matrix


def _protect_lips(rig, delta):
    """Project inward lip displacement away from enamel in the actor's GNM basis."""
    basis = rig.B_exp[200:382].reshape(182, -1, 3).numpy().astype(float)
    lips = rig.G["upper_lip"] | rig.G["lower_lip"]
    arch = rig.G["lower_teeth_and_gums"]
    # Penalize changing the visible lip outline or the rigid lower arch.
    metric = gram(basis[:, lips, :2], 12.0) + gram(basis[:, arch], 20.0) + np.eye(182)
    x, _, z = rig.V_rest_np.T
    # Canonical horizontal dental chart, in mm.
    radial = np.column_stack((x - 4.0, z + 49.0))
    radial /= np.linalg.norm(radial, axis=1)[:, None].clip(1.0)
    probes = []
    for group in ("upper_lip", "lower_lip"):
        for center in (-18, -9, 0, 9, 18):
            mask = rig.G[group] & (abs(x - 4.0 - center) < 5.5)
            if mask.any():
                probes.append((basis[:, mask][:, :, [0, 2]] * radial[None, mask]).sum(2).mean(1))
    if not probes:
        raise ValueError("No lip samples in the dental chart")
    normals = np.stack(probes, axis=1)
    inverse = np.linalg.solve(metric, normals)
    projector = np.linalg.solve(normals.T @ inverse + 0.0002 * np.eye(len(probes)), inverse.T)
    shift = delta @ normals
    # Differentiable negative part with zero response at zero shift.
    inward = 0.5 * (shift - np.hypot(shift, 0.025) + 0.025)
    return 1.27 * (inward @ projector)


def _ease(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def regularize_jaw(rig, actions):
    """Smooth the *deployed* lower response, then undo its additive terms.

    Run once on a CPU rig, after fitting smile_motion. The existing live driver
    consumes the new table without any additional state or temporal filtering.
    """
    d = actions
    if not d.get("jaw_from_rest") or not d.get("signed_effort"):
        raise ValueError("Expected a signed jaw response relative to rest")
    table = d["jaw_surface"]
    for axis, n in zip((d["jaw_knots"], d["smile_knots"]), table.shape[:2], strict=True):
        if axis.shape != (n,) or n < 2 or axis[0] != 0 or axis[-1] != 1 or not (np.diff(axis) > 0).all():
            raise ValueError("Invalid jaw or smile knots")
    if table.shape[2:] != (182,) or np.any(table[:, 0]) or not np.isfinite(table).all():
        raise ValueError("Expected a finite 182-channel jaw surface with a neutral smile axis")

    grid = np.linspace(0.0, 1.0, 81)
    poses = [np.zeros_like(d["jaw_mid"]), d["jaw_mid"], d["jaw_full"]]
    base = np.stack([curve(t, [0.0, 0.42, 1.0], poses)[200:382] for t in grid])
    hinge = np.array([[_hinge_amount(j, s) for s in grid] for j in grid])[:, :, None] * d["jaw_companion"]
    rows = np.stack([_hermite(t, d["jaw_knots"], table) for t in grid])
    offset = np.stack([_hermite(t, d["smile_knots"], rows.transpose(1, 0, 2)) for t in grid], axis=1)
    limit = np.r_[np.full(150, 3.5), np.full(32, 14.0)]
    deployed = np.clip(base[:, None] + offset + hinge, -limit, limit)
    j, s = grid[:, None], grid[None, :]
    jaw_filter, smile_filter = _smooth(len(grid), 0.046), _smooth(len(grid), 0.072)
    fitted = np.einsum("ij,kl,jlp->ikp", jaw_filter, smile_filter, deployed, optimize=True)
    # The pure jaw path bypasses this table. Preserve its value at zero smile.
    u = np.clip(s / 0.6, 0.0, 1.0)
    fitted += (base - jaw_filter @ base)[:, None] * (1 - u**3 * (10 - 15 * u + 6 * u * u))[:, :, None]
    delta = fitted - base[:, None] - hinge
    delta[:, 0] = 0.0
    delta[0, -1] = table[0, -1]

    # Match the two one-sided velocities at the frown/smile seam. At high
    # aperture the controller already eases both signed inputs through zero.
    slope = -(d["xr"][30] + d["xr"][31])[200:382] * (1.0 - 0.45 * j)
    mismatch = slope - delta[:, 1] / grid[1]
    blend = s * np.exp(-((s / 0.087) ** 1.25)) * np.clip((0.75 - s) / 0.18, 0.0, 1.0) ** 2
    blend *= grid[1] / blend[0, 1]
    delta += (0.86 * _ease((0.88 - j) / 0.26) * blend)[:, :, None] * mismatch[:, None]
    risk = 1.0 - _ease((j - 0.48) / 0.39) * _ease((s - 0.24) / 0.45)
    delta -= risk[:, :, None] * _protect_lips(rig, delta + base[:, None] + hinge - deployed)
    delta[:, 0] = 0.0
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite jaw response")
    return {"jaw_knots": grid, "smile_knots": grid.copy(), "jaw_surface": delta.astype("f")}
