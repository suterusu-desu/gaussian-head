"""Find static fixations in a tracked, forward-facing binocular performance."""

from __future__ import annotations

import numpy as np


def fixations(points, frames):
    """Find stable eye holds with an initial direct fixation for reference.

    Eye coordinates are relative to the two canthi, normalized to the
    outer-eye span. Only use the result as an initial condition for GNM.
    The lid measurements help reject blinks even if a detector reports a
    well-localized pupil on the closed seam.
    """
    p = np.asarray(points, dtype=float)
    f = np.asarray(frames)
    n = len(p)
    if (p.shape != (n, 478, 2) or f.shape != (n,) or n < 12 or not np.isfinite(p).all()
            or f.dtype.kind not in "iu" or np.any(f[1:] <= f[:-1])):
        raise ValueError("Expected ordered binocular landmark measurements")
    horizontal = p[:, 263] - p[:, 33]
    length = np.linalg.norm(horizontal, axis=1, keepdims=True)
    if np.any(length < 30):
        raise ValueError("Insufficient eye resolution")
    axis = horizontal / length
    perpendicular = np.column_stack((-axis[:, 1], axis[:, 0]))
    chart = np.stack((axis, perpendicular), 2) / length[:, None, :]
    midpoint = (p[:, [33, 362]] + p[:, [133, 263]]) * 0.5
    iris = (p[:, [468, 473]] - midpoint) @ chart
    aperture = ((p[:, [145, 374]] - p[:, [159, 386]]) @ chart)[:, :, 1]
    opening = np.median(aperture[:4], axis=0)
    if np.any(opening < 0.045):
        raise ValueError("Begin the gaze performance looking forward with both eyes open")
    # Remove fixed differences in the subject's orbital spacing.
    delta = iris - np.median(iris[:4], axis=0)
    signal = np.column_stack((delta.mean(1), aperture.mean(1)))
    reliable = (aperture > 0.43 * opening).all(1)
    reliable &= np.linalg.norm(delta[:, 0] - delta[:, 1], axis=1) < 0.049
    # A fixation must remain stationary both locally and across its duration.
    cuts = np.linalg.norm(np.diff(signal, axis=0), axis=1) > 0.022
    breaks = cuts | ~reliable[1:] | ~reliable[:-1]
    holds = []
    for ids in np.split(np.arange(n), np.flatnonzero(breaks) + 1):
        # A smooth saccade may never exceed the single-step threshold.
        # Measure its cumulative travel from each plateau's own start.
        while len(ids) >= 4:
            seed = np.median(signal[ids[:3]], axis=0)
            moved = np.linalg.norm(signal[ids] - seed, axis=1) > 0.019
            end = np.argmax(moved) if moved.any() else len(ids)
            if end < 4:
                ids = ids[1:]
                continue
            keep, ids = ids[:end], ids[end:]
            # In a vertical look the moving lid clips the iris. The change
            # in aperture estimates the hidden part of its displacement.
            u, v, height = np.median(signal[keep], axis=0)
            if abs(v) > 0.008 and v * (height - opening.mean()) < 0:
                v -= 0.75 * (height - opening.mean())
            # Approximate outer-canthal span / ocular radius, then solve
            # the exact gaze optically from the registered cameras later.
            seed = np.degrees(np.arcsin(np.clip(np.array([u, v]) * 8.0, -0.68, 0.68)))
            seed[abs(seed) < 3] = 0
            holds.append((int(f[keep[0]]), int(f[keep[-1]]), seed.tolist()))
    if (len(holds) < 4 or holds[0][0] != f[0] or np.linalg.norm(holds[0][2]) > 6
            or min(g[1] for _, _, g in holds) >= -8 or max(g[1] for _, _, g in holds) <= 8
            or max(abs(g[0]) for _, _, g in holds) < 15):
        raise ValueError("Need a direct fixation and stable upward, downward and lateral gaze holds")
    return holds
