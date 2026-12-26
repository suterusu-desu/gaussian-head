"""Select expression evidence from full-head performances by measured anatomy."""

import numpy as np


def signatures(xy):
    """Use distances invariant under image scale and roll, including head yaw as a covariate."""
    def distance(a, b):
        return np.linalg.norm(xy[:, a] - xy[:, b], axis=1)

    span = distance(33, 263).clip(1.)
    return np.stack([distance(13, 14), distance(61, 291), distance(159, 145) + distance(386, 374),
                     distance(1, 33) - distance(1, 263)], axis=1) / span[:, None]


def performance(xy, split):
    """Use training rows only. Give smiles, rounded lips and jaw extremes in each view equal chances."""
    ids = np.flatnonzero(~split.dyn_check())
    gap, width, lid, turn = signatures(xy[ids]).T
    if not np.isfinite([gap, width, lid, turn]).all():
        raise ValueError("Missing full-head landmarks")
    oral, eyes = [], []
    for start, stop in split.segments:
        rows = np.flatnonzero((ids >= start) & (ids < stop))
        for value, floor in ((gap, .10), (width, .64), (-width, -.45)):
            active = rows[value[rows] > floor]
            if len(active) >= 6:
                oral.extend(ids[active[np.argsort(-value[active])[:24]]])
        for value in (lid, -lid):
            eyes.extend(ids[rows[np.argsort(-value[rows])[:15]]])
    if not oral:
        raise ValueError("Need visible mouth articulation in the moving performances")

    # Avoid seeding the rig from single-frame detector outliers or extreme foreshortening.
    def seed(score):
        return ids[np.argsort(-score)[:7]]

    front = np.abs(turn)
    return dict(oral=np.array(oral), eyes=np.array(eyes),
                blink=seed(-lid - .25 * gap - .1 * front),
                wide=seed(lid - .15 * front),
                grin=seed(width - abs(gap - .14) - .35 * front),
                vowel=seed(gap - .35 * abs(width - .52) - .2 * front))
