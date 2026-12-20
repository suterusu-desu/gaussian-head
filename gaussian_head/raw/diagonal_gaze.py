# SPDX-License-Identifier: MIT
"""Learn missing down-diagonals as relative excursions around a common rest."""

import numpy as np


def down_follow(cap, prior):
    from .control_evidence import _measure

    if prior.shape != (6, 383) or not np.isfinite(prior).all():
        raise ValueError("Invalid live gaze controls")
    seq = cap.sequence
    ids = []
    for take in (5, 9):
        rows = seq.training(take)
        start, stop = seq.ranges[take - 1]
        if (rows < start).any() or (rows >= stop).any() or seq.check[rows].any():
            raise ValueError("Invalid gaze calibration split")
        ids.append(rows)
    rows = np.concatenate(ids)
    code = cap.e[rows, :200].astype(float)
    x, y = cap.g[rows].T
    _, _, lid, yaw, _, left, right = _measure(seq.hints[rows])
    brow = np.column_stack((left, right))
    shut = seq.observed["eye_closed"][rows].any(1)
    valid = ~shut & (lid > .115) & (abs(yaw) < .30)
    for step in (1, 2):
        # Stay within a contiguous performance, ignoring missing rows.
        near = rows[step:] - rows[:-step] <= step + 1
        valid[:-step] &= ~(near & shut[step:])
        valid[step:] &= ~(near & shut[:-step])
    neutral = valid & (abs(x) < 12) & (abs(y) < 10) & (lid > .19) & (lid < .245)
    valid &= lid > np.where(y > 5, .118, .17)
    if neutral.sum() < 4 or (valid & (abs(x) > 20) & (y > 12)).any():
        return prior
    rest = np.median(code[neutral], axis=0)
    reference = np.median(brow[neutral], axis=0)
    poses = []
    for region in ((y > 15) & (abs(x) < 15), (x < -31) & (abs(y) < 10),
                   (x > 26) & (abs(y) < 10)):
        use = valid & region
        if use.sum() < 3:
            return prior
        delta = code[use] - rest
        strain = np.linalg.norm(delta - np.median(delta, axis=0), axis=1)
        lift = np.linalg.norm(brow[use] - reference, axis=1)
        weight = 1. / (1. + (strain / 3.) ** 2 + (lift / .05) ** 2)
        poses.append(np.average(delta, axis=0, weights=weight))
    # A down diagonal must contain the absolute neutral response once.
    low, left, right = poses
    out = prior.copy()
    # The measured pitch axis already has its own clearance calibration.
    # Only unsupported cross terms need a single common neutral component.
    out[4:, :200] = np.clip([rest + low + left, rest + low + right], -3.49, 3.49)
    return out
