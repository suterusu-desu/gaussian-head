"""Find calibration poses in the training partition of complete head performances.

All indices exposed here address a compact, training-only table. No held or
rejected image, landmark, expression, quantile or time offset enters selection.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .performance import signatures


def full_head_evidence(cap):
    directory = Path(cap.sequence.paths.features_npz).parent
    marker = directory / "full_head.json"
    if not marker.is_file():
        return None
    if json.loads(marker.read_text()) != json.loads((directory / "sources.json").read_text()):
        raise ValueError("Full head marker does not match the prepared sources")
    root = directory.parent
    studies = {}
    if json.loads((root / "raw.json").read_text(encoding="utf-8-sig")).get("supplement"):
        from .supplement import validate

        for row in validate(root)["clips"]:
            folder = root / "supplement" / row["id"]
            with np.load(folder / "registration.npz", allow_pickle=False) as study:
                ids = np.flatnonzero(study["train"])
                if not len(ids) or study["hold"][ids].any() or not study["valid"][ids].all():
                    raise ValueError("Invalid supplemental controls split")
                item = {k: study[k][ids] for k in ("xy", "e", "g", "W", "K", "closed", "f")}
            item.update(rows=ids, rgb=np.load(folder / "raw.npy", mmap_mode="r"))
            studies[row["id"]] = item
    return ControlEvidence(cap, studies)


def _measure(x):
    gap, width, lid, yaw = signatures(x).T
    eye_axis = x[:, 263] - x[:, 33]
    span = np.linalg.norm(eye_axis, axis=1)
    if np.any(span < 10):
        raise ValueError("Insufficient face scale for control measurements")
    vertical = eye_axis[:, ::-1] * [-1, 1] / span[:, None] ** 2

    def distance(lower, upper):
        return ((x[:, lower].mean(1) - x[:, upper].mean(1)) * vertical).sum(1)

    corners = distance([13, 14], [61, 291])
    left = distance([362, 263], [285, 295, 282, 283])
    right = distance([33, 133], [53, 52, 65, 55])
    return gap, width, lid, yaw, corners, left, right


class ControlEvidence:
    """Collect static donors by anatomy. Preserve native cameras for RGB tracking."""

    def __init__(self, cap, studies):
        seq = cap.sequence
        self._cap = cap
        self._studies = studies
        self.receipt = {}
        data = []
        for k, (start, stop) in enumerate(seq.ranges[:5], 1):
            ids = seq.training(k)
            if (ids < start).any() or (ids >= stop).any() or seq.check[ids].any():
                raise ValueError("Invalid core controls split")
            data.append(
                (
                    f"take-{k}",
                    {
                        "xy": seq.hints[ids],
                        "e": cap.e[ids],
                        "g": cap.g[ids],
                        "W": cap.W[ids],
                        "K": cap.K[ids],
                        "closed": seq.observed["eye_closed"][ids],
                        "rows": ids,
                        "f": ids - start,
                    },
                )
            )
        if set(studies).intersection(key for key, _ in data):
            raise ValueError("Supplement ID shadows a primary take")
        data.extend(studies.items())
        self.names = [key for key, _ in data]
        self.take = np.repeat(np.arange(len(data)), [len(d["rows"]) for _, d in data])
        for k in ("xy", "e", "g", "W", "K", "closed", "rows", "f"):
            values = np.concatenate([d[k] for _, d in data])
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite training measurements in {k}")
            setattr(self, k, values)
        self.hints = self.xy
        self.sequence = self
        gap, width, eye, turn, rise, left, right = _measure(self.xy)
        self.gap, self.width, self.eye, self.turn = gap, width, eye, turn
        self.rise = rise
        self.shut = self.closed.all(1)
        self.open = ~self.closed.any(1)
        self.front = abs(turn) < 0.18
        # A near-frontal, relaxed open eye and closed lips define the subject's
        # reference. Restrict to the principal performances, excluding posed holds.
        self.neutral_cost = 2 * gap + abs(width - 0.54) + 2 * abs(rise) + abs(eye - 0.21)
        neutral = self.select(
            "neutral",
            self.neutral_cost + 0.002 * np.linalg.norm(self.g, axis=1),
            self.front & self.open & (self.take < 5) & (gap < 0.035),
            16,
        )
        self.neutral = neutral
        self.neutral_width = float(np.median(width[neutral]))
        self.brow = np.column_stack((left, right))
        self.brow -= np.median(self.brow[neutral], axis=0)
        self.lift = self.brow.mean(1)
        # Keep the two lids independent until the bilateral selection. A wink
        # and a down-gaze can have the same mean opening as a half blink.
        span = np.linalg.norm(self.xy[:, 33] - self.xy[:, 263], axis=1)
        lid = np.linalg.norm(self.xy[:, [159, 386]] - self.xy[:, [145, 374]], axis=2) / span[:, None]
        relative = lid / np.median(lid[neutral], axis=0).clip(0.025)
        self.bilateral = self.shut | (
            self.open
            & (abs(relative[:, 0] - relative[:, 1]) < 0.23)
            & (abs(self.g[:, 1]) < 12)
            & (abs(self.g[:, 0]) < 18)
        )
        self.blink = 1 - np.clip(relative.mean(1), 0, 1)
        self.blink[self.shut] = 1
        self.quiet = self.front & (gap < 0.035) & (abs(width - self.neutral_width) < 0.07) & (abs(rise) < 0.05)
        self._poses()

    def image(self, i):
        k, row = self.take[i], self.rows[i]
        if k < 5:
            return self._cap.sequence.image(row)
        return self._studies[self.names[k]]["rgb"][row]

    def record(self, key, rows):
        self.receipt[key] = [[self.names[self.take[i]], int(self.f[i])] for i in rows]
        return rows

    def select(self, key, distance, mask, count=6, minimum=2):
        ids = np.flatnonzero(mask)
        if len(ids) < minimum:
            raise ValueError(f"Insufficient training observations for {key}")
        # Prefer near frontals but allow a quarter-turn to show a deeper aperture.
        score = distance[ids] + 0.09 * abs(self.turn[ids])
        chosen = ids[np.argsort(score, kind="stable")[:count]]
        return self.record(key, chosen)

    def _poses(self):
        w, gap, eye, lift, rise = self.width, self.gap, self.eye, self.lift, self.rise
        mouth_cost = 2 * gap + abs(w - self.neutral_width) + abs(rise)
        pose = {"neutral": self.neutral}

        def add(name, score, mask, count=6):
            # Extreme profiles collapse the projected lip and eye widths.
            pose[name] = self.select(name, score, mask & (abs(self.turn) < 0.38), count)

        add("blink", abs(lift) + mouth_cost + eye, self.quiet & self.shut)
        add("lift", -lift + 0.28 * mouth_cost, self.quiet & self.open & (lift > 0.025))
        add("down", lift + 0.13 * mouth_cost, (gap < 0.05) & (w < 0.65) & (lift < 0))
        add(
            "squint",
            abs(eye - 0.085) + lift + 0.2 * mouth_cost,
            (eye < 0.16) & (eye > 0.025) & (gap < 0.08) & (w < 0.69),
        )
        add("squeeze", lift + eye + 0.1 * mouth_cost, self.shut & (gap < 0.08) & (w < 0.66))
        add("wide", -eye + 0.5 * abs(lift) + 0.002 * abs(self.g[:, 1]), self.open & self.front & (gap < 0.05))
        add("closed", -w - rise + gap, (gap < 0.035) & (rise > 0.018) & self.front)
        add("teeth", abs(gap - 0.095) - 0.25 * w - 0.3 * rise, (gap > 0.05) & (w > 0.63) & self.front)
        add("laugh", -gap - 0.25 * w - 0.3 * rise, (gap > 0.13) & (w > 0.68) & self.front)
        add("smile_l", -w + 0.5 * eye, (w > 0.66) & (self.turn < -0.10))
        add("smile_r", -w + 0.5 * eye, (w > 0.66) & (self.turn > 0.10))
        jaw = abs(w - self.neutral_width) + abs(rise)
        add("jaw_mid", abs(gap - 0.115) + 0.65 * jaw, (gap > 0.06) & (w > 0.42) & (w < 0.65))
        add("jaw_full", abs(gap - 0.26) + 0.65 * jaw, (gap > 0.14) & (w > 0.42) & (w < 0.65))
        add("clench", -w + 2 * gap + 2 * abs(rise), self.front & (gap < 0.035) & (rise < 0.025))
        # Match the purse interpolation by aperture instead of elapsed time.
        narrow = (w < 0.91 * self.neutral_width) & (rise < 0.06)
        for name, target in (
            ("hold", 0),
            ("shallow", 0.035),
            ("onset", 0.055),
            ("start", 0.065),
            ("front", 0.08),
            ("mid", 0.11),
            ("end", 0.115),
            ("out", 0.14),
            ("wide_lips", 0.16),
            ("deep", 0.20),
        ):
            add(name, 2.4 * abs(gap - target) + w, narrow, 4)
        self.pose = pose

    def mean(self, name, *, gaze=False):
        rows = self.pose[name]
        values = self.e[rows]
        weight = 1 / (0.75 + np.linalg.norm(values - np.median(values, axis=0), axis=1))
        if gaze:
            values = np.column_stack((values, self.g[rows]))
        return np.average(values, axis=0, weights=weight).astype("f")

    def quiet_pairs(self):
        """Rank still open/closed pairs from the same shot, rejecting camera drift."""
        options = []
        for take in np.unique(self.take[self.quiet & self.shut]):
            available = self.quiet & (self.take == take)
            oc = np.flatnonzero(available & self.shut)
            op = np.flatnonzero(available & self.open & self.bilateral & (self.blink < 0.15))
            if len(oc) < 3 or len(op) < 2:
                continue
            # Compare both brows relative to the nasal bridge and both outer
            # canthi. A quiet blink must not include a simultaneous squeeze.
            points = self.xy[:, [53, 52, 65, 55, 285, 295, 282, 283]]
            anchors = self.xy[:, [33, 263, 168]].mean(1, keepdims=True)
            delta = (points - anchors) / np.linalg.norm(self.xy[:, 33] - self.xy[:, 263], axis=1)[:, None, None]
            for block in np.split(oc, np.flatnonzero(np.diff(self.f[oc]) > 1) + 1):
                if len(block) < 3:
                    continue
                nearby = abs(self.f[op] - np.median(self.f[block])) <= 26
                local_open = op[nearby]
                if len(local_open) < 2:
                    continue
                difference = delta[local_open, None] - delta[None, block]
                cost = np.linalg.norm(difference, axis=3).mean(2)
                a = np.argsort(np.median(cost, axis=1))[:4]
                b = np.argsort(np.median(cost[a], axis=0))[:8]
                score = float(np.median(cost[a][:, b]))
                options.append((score, local_open[a], block[b]))
        if not options:
            raise ValueError("Need one quiet, sustained open and closed training performance")
        return [(a, b) for _, a, b in sorted(options, key=lambda entry: entry[0])]

    def blink_at(self, amount):
        """Sample measured lid gaps. Never cross a split boundary by frame offsets."""
        quiet = self.quiet & self.bilateral & (abs(self.lift) < 0.035)
        candidates = np.flatnonzero(quiet)
        if not len(candidates):
            raise ValueError("No quiet eyelid observations")
        error = abs(self.blink - amount)
        weights = error + abs(self.lift) + abs(self.rise)
        rows = self.select(f"blink_{amount:.3f}", weights, quiet, 5)
        # Sparse releases can jump past a target. Project between the nearest
        # real apertures using their measured travel, without inventing a time.
        if error[rows].min() > 0.06:
            left = candidates[self.blink[candidates] < amount]
            right = candidates[self.blink[candidates] > amount]
            if not len(left) or not len(right):
                raise ValueError("Insufficient observed eyelid travel")
            a, b = left[weights[left].argmin()], right[weights[right].argmin()]
            self.record(f"blink_{amount:.3f}", [a, b])
            t = (amount - self.blink[a]) / (self.blink[b] - self.blink[a])
            return (1 - t) * self.e[a, :200] + t * self.e[b, :200]
        return np.average(self.e[rows, :200], weights=1 / (0.025 + weights[rows]) ** 2, axis=0).astype("f")
