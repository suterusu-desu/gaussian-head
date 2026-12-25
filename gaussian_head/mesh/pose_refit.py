# SPDX-License-Identifier: MIT
"""Carry a registered set of evaluated poses onto another neutral of the same topology.

The source supplies a rest cage and posed cages in one registered frame. The
target supplies a refined neutral. Nothing here is an identity fit: the target
is returned bit for bit when the source does not move.

1. Offsets between the two neutrals turn with the local source rotation, so a
   longer chin swings with the jaw instead of sliding along it.
2. Eyes and dental arches move rigidly about their own centres.
3. Lids reproduce the source's *relative* aperture. A narrower eye travels less.
4. The hidden sockets are carried in directions about the globe.
5. Remaining contacts are settled on the displacement field. Sheets that face
   each other retreat, sheets that lie back to back part, folds are eased.

Distances are millimetres in an upright frame, +Y down and -Z anterior.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ._support.untangle import find_self_intersections, tri_tri_intersect_batch
from .projection import Rays, ramp
from .rig_contact import cycle, graph
from .surface import EYE_MARKERS, Refinement, normals, unit

RIGID = ("upper_teeth_and_gums", "lower_teeth_and_gums")


def rigid(a, b):
    """Proper rotation Q and offset with b close to a @ Q.T + offset."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    turn = vt.T @ flip @ u.T
    return turn, cb - turn @ ca


def rotations(rest, posed, edges, average, passes):
    """Smoothed local rotations from edge covariances, one per vertex."""
    a, b = edges
    x, y = rest[b] - rest[a], posed[b] - posed[a]
    weight = 1 / np.maximum((x * x).sum(1), 1e-8)
    product = (x[:, :, None] * y[:, None, :] * weight[:, None, None]).reshape(-1, 9)
    cov = np.stack(
        [np.bincount(a, product[:, k], minlength=len(rest)) for k in range(9)], 1
    )
    for _ in range(passes):
        cov = 0.5 * (cov + average @ cov)
    # A flat patch is rank two. The determinant fix below supplies its normal.
    u, _, vt = np.linalg.svd(cov.reshape(-1, 3, 3))
    v = np.swapaxes(vt, 1, 2)
    sign = np.sign(np.linalg.det(v @ np.swapaxes(u, 1, 2)))
    v[:, :, 2] *= sign[:, None]
    return v @ np.swapaxes(u, 1, 2)


def between(a, b):
    """Rotation vectors of the shortest turns taking unit vectors a to b."""
    axis = np.cross(a, b)
    sine = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sine, (a * b).sum(1))
    return axis * (angle / np.maximum(sine, 1e-12))[:, None]


def turn(vectors, spin):
    """Rodrigues rotation, exact identity for a zero rotation vector."""
    angle = np.linalg.norm(spin, axis=1)
    axis = spin / np.maximum(angle, 1e-12)[:, None]
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    dot = (axis * vectors).sum(1)[:, None]
    result = vectors * c + np.cross(axis, vectors) * s + axis * dot * (1 - c)
    return np.where(angle[:, None] > 0, result, vectors)


def along(values, passes):
    """Binomial smoothing along an open curve with its ends held."""
    result = np.asarray(values, float).copy()
    for _ in range(passes):
        result[1:-1] = 0.25 * (result[:-2] + result[2:]) + 0.5 * result[1:-1]
    return result


def separation(first, second, margin):
    """Smallest translations of triangles first that clear triangles second.

    Batched separating-axis test. Pairs already clear by margin return zero.
    """
    p, q = np.asarray(first, float), np.asarray(second, float)
    e, f = np.roll(p, -1, axis=1) - p, np.roll(q, -1, axis=1) - q
    na, nb = np.cross(e[:, 0], e[:, 1]), np.cross(f[:, 0], f[:, 1])
    axes = np.concatenate(
        (
            na[:, None],
            nb[:, None],
            np.cross(e[:, :, None], f[:, None, :]).reshape(len(p), 9, 3),
            np.cross(na[:, None], e),
            np.cross(nb[:, None], f),
        ),
        axis=1,
    )
    size = np.linalg.norm(axes, axis=2)
    valid = size > 1e-7
    axes = axes / np.maximum(size, 1e-30)[:, :, None]
    a = np.einsum("nij,nkj->nik", axes, p - p[:, :1])
    b = np.einsum("nij,nkj->nik", axes, q - p[:, :1])
    ahead = b.max(2) - a.min(2) + margin
    back = b.min(2) - a.max(2) - margin
    clear = (valid & ((ahead < 0) | (back > 0))).any(1)
    move = np.where(abs(ahead) < abs(back), ahead, back)
    best = np.argmin(np.where(valid, abs(move), np.inf), axis=1)
    rows = np.arange(len(p))
    result = axes[rows, best] * move[rows, best][:, None]
    result[clear | ~valid.any(1)] = 0
    return result


def refine_loop(refinement, ring):
    """Insert the subdivision's own edge points between consecutive ring vertices."""
    ids = np.asarray(ring)
    count = len(refinement.source.vertices)
    for step in refinement.steps:
        edges = np.sort(np.asarray(step.edges), axis=1)
        lookup = {tuple(e): count + i for i, e in enumerate(edges.tolist())}
        pairs = np.sort(np.c_[ids, np.roll(ids, -1)], axis=1).tolist()
        middle = [lookup[tuple(p)] for p in pairs]
        ids = np.c_[ids, middle].ravel()
        count += len(edges) + len(step.q)
    return ids


class Extension:
    """Harmonic or biharmonic interpolation from fixed vertices over a patch."""

    def __init__(self, edges, free, count, *, order=2):
        self.free = free
        used = np.zeros(count, bool)
        used[free] = True
        ring = (edges @ used.astype(float)) > 0
        ring = (edges @ (ring | used).astype(float)) > 0
        self.ids = np.flatnonzero(ring | used)
        local = edges[self.ids][:, self.ids]
        degree = np.asarray(local.sum(1)).ravel()
        lap = diags(degree) - local
        square = lap.tocsr()
        if order == 2:
            square = (lap @ diags(1 / np.maximum(degree, 1e-12)) @ lap).tocsr()
        inside = used[self.ids]
        self.known = self.ids[~inside]
        self.order = self.ids[inside]
        self.factor = splu(square[inside][:, inside].tocsc())
        self.couple = square[inside][:, ~inside]

    def __call__(self, values):
        """Return values with the free patch replaced. Other rows are the data."""
        result = values.copy()
        result[self.order] = self.factor.solve(-(self.couple @ values[self.known]))
        return result


@dataclass
class Eye:
    side: str
    rim: np.ndarray
    shell: np.ndarray
    ball: np.ndarray
    socket: np.ndarray
    lids: np.ndarray
    distance: np.ndarray
    lid: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    extend: Extension
    carry: Extension
    faces: np.ndarray
    lining: np.ndarray


@dataclass
class Options:
    turn_passes: int = 40
    lid_reach_mm: float = 15.0
    lid_gap_mm: float = 0.05
    lid_clearance_mm: float = 0.42
    shut_below: float = 0.07
    lip_gap_mm: float = 0.03
    lip_reach_mm: float = 6.0
    margin_mm: float = 0.02
    creep_below: int = 5000
    patch_mm: float = 5.0
    rounds: int = 8
    cycles: int = 4
    witness: int = 200000
    fixed: tuple = field(default_factory=lambda: RIGID)


def support(origin, directions, scenes):
    """Largest first-surface radius over several star-shaped shells, 0 if missed."""
    best = np.zeros(len(directions))
    for rays in scenes:
        hit, _, length = rays.cast(
            np.broadcast_to(origin, directions.shape), directions
        )
        best = np.where(hit >= 0, np.maximum(best, length), best)
    return best


class Patch:
    """Crossing repair on a small neighbourhood, faded to zero at its edge."""

    def __init__(self, owner, points, pairs):
        self.owner, self.points = owner, points
        option = owner.options
        seeds = np.unique(owner.tri[pairs])
        distance = cKDTree(points[seeds]).query(
            points, distance_upper_bound=option.patch_mm
        )[0]
        self.ids = np.flatnonzero(np.isfinite(distance))
        local = np.full(len(points), -1)
        local[self.ids] = np.arange(len(self.ids))
        faces = local[owner.tri]
        self.tri = faces[(faces >= 0).all(1)]
        self.average = owner.average[self.ids][:, self.ids]
        fade = 1 - ramp(distance[self.ids] / option.patch_mm * 1.6 - 0.6)
        self.free = owner.mobility[self.ids] * fade
        self.rest = owner.rest[self.ids]
        self.normal = owner.normal[self.ids]

    def solve(self):
        """Run each repair from the best state so far until none improves it."""
        now = self.points[self.ids].copy()
        pairs = crossings(now, self.tri)
        for _ in range(self.owner.options.cycles):
            before = len(pairs)
            if before and len(self.ids) < self.owner.options.creep_below:
                trial = self.creep(now)
                found = crossings(trial, self.tri)
                if len(found) < before:
                    now, pairs = trial, found
            for repair, limit in ((self.unfold, 14), (self.part, 8), (self.nudge, 6)):
                trial, found, stale = now, pairs, 0
                for step in range(limit):
                    if not len(found) or stale > 4:
                        break
                    trial = repair(trial, self.tri[found], step)
                    found = crossings(trial, self.tri)
                    stale = 0 if len(found) < len(pairs) else stale + 1
                    if len(found) < len(pairs):
                        now, pairs = trial, found
            if not len(pairs) or len(pairs) == before:
                break
        if len(pairs):
            now, pairs = self.shallow(now, pairs)
        self.points[self.ids] = now
        return len(pairs)

    def shallow(self, now, pairs):
        """Last resort: make a fold that nothing could part less deep.

        Widens and strengthens the easing until the fold no longer meets itself.
        The pose loses some of its local depth, so the least amount that works wins.
        """
        seeds = np.unique(self.tri[pairs])
        for passes in (12, 24, 48, 96, 192):
            trial = self.ease(now, seeds, passes)
            found = crossings(trial, self.tri)
            for step in range(6):
                if not len(found):
                    return trial, found
                trial = self.nudge(trial, self.tri[found], step)
                found = crossings(trial, self.tri)
            if len(found) < len(pairs):
                now, pairs = trial, found
        return now, pairs

    def comb(self):
        """Smooth skin that contact repair left folded, never at the price of contact.

        Short pushes at a tight corner can leave single faces turned over. Easing
        brings the faces back and wide pushes keep the sheets apart. A trial is
        kept only with fewer folded faces and no crossing.
        """
        best = self.points[self.ids].copy()
        pairs = crossings(best, self.tri)
        faces = folded(best, self.tri, self.normal)
        count = len(faces)
        if len(pairs) or not count:
            return 0
        for passes in (6, 12, 24, 48, 96):
            trial = self.ease(best, np.unique(self.tri[faces]), passes)
            pairs = crossings(trial, self.tri)
            for step in range(8):
                if not len(pairs):
                    break
                trial = self.nudge(trial, self.tri[pairs], 6 + 2 * step)
                pairs = crossings(trial, self.tri)
            left = folded(trial, self.tri, self.normal)
            if not len(pairs) and len(left) < len(faces):
                best, faces = trial, left
            if not len(faces):
                break
        self.points[self.ids] = best
        return count - len(faces)

    def creep(self, goal, steps=32):
        """Walk from the clean rest shape, meeting each contact while shallow."""
        path, fixed = goal - self.rest, np.zeros_like(goal)
        limit = 4 * len(crossings(goal, self.tri)) + 40
        for k in range(1, steps + 1):
            plain = self.rest + path * (k / steps)
            now = plain + fixed
            for step in range(8):
                pairs = crossings(now, self.tri)
                if not len(pairs):
                    break
                if len(pairs) > limit:
                    return goal
                now = self.nudge(now, self.tri[pairs], step)
            fixed = now - plain
        return goal + fixed

    def unfold(self, now, faces, step):
        """Ease skin that crosses its own close neighbours."""
        rest = self.rest[faces].mean(2)
        close = np.linalg.norm(rest[:, 0] - rest[:, 1], axis=1) < 1.2
        facing = unit(self.normal[faces].sum(2))
        close &= (facing[:, 0] * facing[:, 1]).sum(1) > 0
        chosen = faces[close] if close.any() else faces
        return self.ease(now, np.unique(chosen), 4 + step)

    def part(self, now, faces, step):
        """Separate two overlapping sheets by their measured depth."""
        rest = self.rest[faces].mean(2)
        gap = rest[:, 1] - rest[:, 0]
        still = unit(self.normal[faces].sum(2))
        toward = still[:, 0] - still[:, 1]
        held = np.sign((gap * toward).sum(1))
        good = np.linalg.norm(toward, axis=1) > 1.0
        if not good.any():
            return now
        live = normals(now, self.tri)
        facing = unit(live[faces].sum(2))
        axes = (held[:, None] * (facing[:, 0] - facing[:, 1]))[good]
        still = (held[:, None] * toward)[good]
        # Pair order is arbitrary, so bring every row to one common sense.
        order = np.sign(axes @ axes[0])
        order[order == 0] = 1
        axis = unit((axes * order[:, None]).sum(0)[None])[0]
        still = unit((still * order[:, None]).sum(0)[None])[0]
        first = np.where((order > 0)[:, None], faces[good, 0], faces[good, 1])
        sense = np.sign((live[first].sum(1) @ axis).sum()) or 1.0
        margin = self.owner.options.margin_mm
        face = unit(live[self.tri].sum(1)) @ axis * sense
        side = live @ axis * sense
        field = np.zeros(len(now))
        for sign, own, other in (
            (-1.0, side > 0.15, face < -0.1),
            (1.0, side < -0.15, face > 0.1),
        ):
            ids, sheet = np.flatnonzero(own), self.tri[other]
            if not len(ids) or not len(sheet):
                continue
            # Look from the far side of the partner, so depth is found once.
            reach = 1.5
            origin = now[ids] + sign * reach * axis
            hit, weight, length = Rays(now, sheet).cast(
                origin, np.broadcast_to(-sign * axis, origin.shape)
            )
            depth = reach - length + margin
            valid = (hit >= 0) & (length < reach + margin)
            there = np.einsum("nk,nkj->nj", weight[valid], self.rest[sheet[hit[valid]]])
            ahead = -sign * ((there - self.rest[ids[valid]]) @ still) > 0
            rows = ids[valid][ahead]
            field[rows] = sign * depth[valid][ahead]
        soft = field
        for _ in range(3 + step):
            mean = self.average @ soft
            soft = np.where(field != 0, 0.7 * field + 0.3 * mean, mean)
        return now + 0.55 * (soft * self.free)[:, None] * axis

    def nudge(self, now, faces, step):
        """Take the shortest exit from each shallow crossing."""
        for _ in range(3):
            shift = separation(
                now[faces[:, 0]], now[faces[:, 1]], self.owner.options.margin_mm
            )
            free = self.free[faces].min(2)
            share = free / np.maximum(free.sum(1), 1e-12)[:, None]
            push, count = np.zeros_like(now), np.zeros(len(now))
            for k, sign in ((0, 1), (1, -1)):
                rows = faces[:, k].ravel()
                value = np.repeat(sign * share[:, k, None] * shift, 3, axis=0)
                for column in range(3):
                    push[:, column] += np.bincount(rows, value[:, column], len(now))
                count += np.bincount(rows, minlength=len(now))
            push /= np.maximum(count, 1)[:, None]
            soft = push
            for _ in range(1 + step):
                mean = self.average @ soft
                soft = np.where(count[:, None] > 0, 0.7 * push + 0.3 * mean, mean)
            now = now + 1.1 * soft * self.free[:, None]
        return now

    def ease(self, now, seeds, passes):
        """Low-pass the displacement around seeds, toward the unfolded rest."""
        weight = np.zeros(len(now))
        weight[seeds] = 1
        for _ in range(2 + passes // 2):
            weight = np.maximum(weight, 0.85 * (self.average @ weight))
        weight = (0.6 * weight * self.free)[:, None]
        move = now - self.rest
        for _ in range(passes):
            move = move + weight * (self.average @ move - move)
        return self.rest + move


def folded(points, tri, rest_normal):
    """Faces turned against the mean normal of their own corners, but not at rest.

    ``rest_normal`` marks which faces the rest shape can judge: a sharp rim whose
    corner normals disagree at rest is not counted.
    """
    a, b, c = points[tri].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    turned = (face * normals(points, tri)[tri].sum(1)).sum(1) < 0
    even = np.linalg.norm(rest_normal[tri].sum(1), axis=1) > 1.5
    return np.flatnonzero(turned & even)


def crossings(points, tri):
    """Exact nonadjacent crossing pairs of one small triangle set, sorted."""
    corner = points[tri]
    low, high = corner.min(1), corner.max(1)
    reach = np.linalg.norm(high - low, axis=1) / 2
    # Octaves of size keep a few large triangles from widening every search.
    small = max(float(np.percentile(reach, 20)), 1e-3) if len(tri) else 1.0
    level = np.ceil(np.log2(np.maximum(reach, 1e-3) / small)).clip(0).astype(int)
    trees = {
        k: (np.flatnonzero(level == k), cKDTree(((low + high) / 2)[level == k]))
        for k in np.unique(level)
    }
    found = [np.empty((0, 2), int)]
    for i, (left, one) in trees.items():
        for j, (right, two) in trees.items():
            if j < i:
                continue
            span = small * (2.0**i + 2.0**j)
            if i == j:
                pair = one.query_pairs(span, output_type="ndarray")
            else:
                near = one.sparse_distance_matrix(two, span, output_type="coo_matrix")
                pair = np.c_[near.row, near.col]
            pair = np.c_[left[pair[:, 0]], right[pair[:, 1]]]
            a, b = pair.T
            pair = pair[((low[a] <= high[b]) & (low[b] <= high[a])).all(1)]
            a, b = tri[pair[:, 0]], tri[pair[:, 1]]
            pair = pair[~(a[:, :, None] == b[:, None]).any((1, 2))]
            if len(pair):
                a, b = corner[pair[:, 0]], corner[pair[:, 1]]
                hit = tri_tri_intersect_batch(
                    *a.transpose(1, 0, 2), *b.transpose(1, 0, 2)
                )
                found.append(pair[hit])
    return np.sort(np.concatenate(found), axis=1)


class PoseRefit:
    """Reusable factorizations for one target neutral and one source rest cage."""

    def __init__(self, cage, target, source_rest, *, options=None):
        """cage supplies topology only. target and source_rest are upright mm.

        cage: Surface at the control level. target: Surface at the refined level.
        source_rest: [cage vertices, 3] positions of the source neutral.
        """
        self.options = options or Options()
        self.refine = Refinement(cage, levels=self._levels(cage, target))
        if not np.array_equal(self.refine.quads, target.quads):
            raise ValueError("Target neutral is not a refinement of this cage")
        self.target = target
        self.rest = target.vertices.astype(float)
        self.source_cage = np.asarray(source_rest, float)
        self.source = self.refine.evaluate(self.source_cage)
        self.tri = target.tri
        self.edges = graph(target.quads, len(self.rest))
        self.average = (
            diags(1 / np.maximum(np.asarray(self.edges.sum(1)).ravel(), 1)) @ self.edges
        ).tocsr()
        self.normal = normals(self.rest, self.tri)
        g = {
            name: row > 0.5
            for name, row in zip(target.group_names, target.groups, strict=True)
        }
        self.group = g
        self.cage_group = {
            name: row > 0.5
            for name, row in zip(cage.group_names, cage.groups, strict=True)
        }
        self.cage_edges = graph(cage.quads, len(cage.vertices))
        self.cage_pairs = self.cage_edges.nonzero()
        self.cage_average = (
            diags(1 / np.maximum(np.asarray(self.cage_edges.sum(1)).ravel(), 1))
            @ self.cage_edges
        ).tocsr()
        self.eyes = [self._eye(side) for side in ("left", "right")]
        self.lip = self._lips()
        ids = np.flatnonzero(self.lip)
        low, high = self._overlap(self.rest, self.rest[ids][:, (0, 2)])
        self.lip_rest = np.nan_to_num(low - high + self.options.lip_gap_mm)
        self.mobility = np.ones(len(self.rest))
        for name in (*RIGID, "eyes"):
            self.mobility[g[name]] = 0

    @staticmethod
    def _levels(cage, target):
        ratio = len(target.quads) / len(cage.quads)
        level = round(np.log(ratio) / np.log(4))
        if 4**level != ratio:
            raise ValueError("Unexpected refinement ratio")
        return level

    # Preparation -----------------------------------------------------------

    def _eye(self, side):
        g, c = self.group, self.cage_group
        rim_cage = cycle(
            self.cage_edges, self.source_cage, c["eyelid_shrinkwrap"] & c[side]
        )
        rim = refine_loop(self.refine, rim_cage)
        on_rim = np.zeros(len(self.rest), bool)
        on_rim[rim] = True
        # Group weights blur across the loop, so cut the surface along it.
        cut = diags((~on_rim).astype(float))
        _, part = connected_components(cut @ self.edges @ cut, directed=False)
        inner = np.flatnonzero(g["eye_sockets"] & g[side] & ~on_rim)
        deep = inner[np.argmax(self.rest[inner, 2])]
        socket = part == part[deep]
        length = self.edges.astype(float)
        a, b = length.nonzero()
        length.data[:] = np.linalg.norm(self.rest[a] - self.rest[b], axis=1)
        outside = g["skin"] & ~socket
        keep = diags(outside.astype(float))
        distance, _, nearest = dijkstra(
            csr_matrix(keep @ length @ keep),
            indices=rim,
            min_only=True,
            return_predecessors=True,
        )
        lids = outside & (distance < self.options.lid_reach_mm) & ~on_rim
        shell = g["eye_exteriors"] & g[side]
        ball = g["eyes"] & g[side]
        # Split the loop at the canthi of the target neutral.
        x = self.rest[rim, 0]
        first, last = np.argmax(x), np.argmin(x)
        ids = np.arange(len(rim))
        one = np.roll(ids, -first)[: (last - first) % len(rim) + 1]
        two = np.roll(ids, -last)[: (first - last) % len(rim) + 1][::-1]
        if self.rest[rim[one], 1].mean() > self.rest[rim[two], 1].mean():
            one, two = two, one
        keep = diags((socket | on_rim).astype(float))
        _, _, behind = dijkstra(
            csr_matrix(keep @ length @ keep),
            indices=rim,
            min_only=True,
            return_predecessors=True,
        )
        lid = np.zeros(len(self.rest), int)
        side_of = np.zeros(len(self.rest), int)
        side_of[rim[one[1:-1]]], side_of[rim[two[1:-1]]] = -1, 1
        near = lids & (distance < 5.0) | on_rim
        lid[near] = side_of[nearest[near]]
        lid[socket] = side_of[behind[socket]]
        weights = self.edges.astype(float)
        weights.data[:] = 1 / np.maximum(length.data, 0.12)
        allowed = diags((lids | on_rim | (outside & (distance < 1e6))).astype(float))
        outer = csr_matrix(allowed @ weights @ allowed)
        allowed = diags((socket | on_rim).astype(float))
        inner = csr_matrix(allowed @ weights @ allowed)
        return Eye(
            side,
            rim,
            np.flatnonzero(shell),
            np.flatnonzero(ball),
            np.flatnonzero(socket),
            np.flatnonzero(lids),
            distance,
            lid,
            one,
            two,
            Extension(outer, np.flatnonzero(lids), len(self.rest)),
            self._rear(inner, socket, side),
            self.tri[shell[self.tri].all(1)],
            self.tri[(socket | on_rim)[self.tri].all(1)],
        )

    def _rear(self, edges, socket, side):
        """Keep the posterior cap of the socket still. The rest follows the lids."""
        centre = self._centre(self.rest, side)
        ray = unit(self.rest - centre)
        front = -ray[:, 2]
        return Extension(
            edges, np.flatnonzero(socket & (front > -0.35)), len(ray), order=1
        )

    @staticmethod
    def _centre(points, side):
        a, b = points[list(EYE_MARKERS[side][:2])]
        return (a + b) / 2

    # Steps -----------------------------------------------------------------

    def base(self, posed_cage, posed):
        """Source motion with inter-neutral offsets carried by local rotation."""
        turnv = rotations(
            self.source_cage,
            posed_cage,
            self.cage_pairs,
            self.cage_average,
            self.options.turn_passes,
        )
        spin = self.refine.evaluate(Rotation.from_matrix(turnv).as_rotvec())
        spin[np.linalg.norm(spin, axis=1) < 1e-7] = 0
        offset = self.rest - self.source
        result = self.rest + (posed - self.source) + (turn(offset, spin) - offset)
        report = {}
        for name in RIGID:
            ids = self.group[name]
            q, shift = rigid(self.source[ids], posed[ids])
            fit = self.source[ids] @ q.T + shift
            report[name] = float(np.linalg.norm(fit - posed[ids], axis=1).max())
            result[ids] = self.rest[ids] @ q.T + shift
        for eye in self.eyes:
            ids = eye.ball
            q, _ = rigid(self.source[ids], posed[ids])
            move = self._centre(posed, eye.side) - self._centre(self.source, eye.side)
            centre = self._centre(self.rest, eye.side)
            result[ids] = (self.rest[ids] - centre) @ q.T + centre + move
        return result, report

    @staticmethod
    def _angles(points):
        """Azimuth and downward elevation about an eye centre, in radians."""
        x, y, z = np.asarray(points).T
        return np.arctan2(x, -z), np.arctan2(y, np.hypot(x, z))

    def _aperture(self, eye, points, centre):
        """Opening angle above the lower rim at every upper rim vertex."""
        azimuth, down = self._angles(points[eye.rim] - centre)
        order = np.argsort(azimuth[eye.lower], kind="stable")
        across, low = azimuth[eye.lower][order], down[eye.lower][order]
        return np.interp(azimuth[eye.upper], across, low) - down[eye.upper]

    def _close(self, eye, azimuth, down, wanted, opened, closing):
        """Set the aperture in place, sharing the change between both lids.

        A registered blink usually drives the upper margin past the lower one.
        The shared line sits midway and is smoothed only as far as it is shut.
        """
        up, low = eye.upper, eye.lower
        a, b = np.argsort(azimuth[up]), np.argsort(azimuth[low])
        grid = np.linspace(azimuth[up].min(), azimuth[up].max(), 241)
        above = np.interp(grid, azimuth[up][a], down[up][a])
        below = np.interp(grid, azimuth[low][b], down[low][b])
        shut = np.interp(grid, azimuth[up][a], closing[a])
        middle = (above + below) / 2
        line = middle + shut * (along(middle, 1500) - middle)
        # In difference form, so an unmoved lid receives exactly no correction.
        here = np.interp(azimuth[up], azimuth[low][b], down[low][b]) - down[up]
        floor = self.options.lid_gap_mm / 13.0 * closing
        change = np.maximum(wanted, np.minimum(floor, opened)) - here
        fade = ramp(np.minimum(np.arange(241), np.arange(241)[::-1]) / 7.0)
        excess = along(np.interp(grid, azimuth[up][a], change[a]), 60) * fade
        rise = line - middle - excess / 2
        fall = line - middle + excess / 2
        down[up] += np.interp(azimuth[up], grid, rise)
        down[low[1:-1]] += np.interp(azimuth[low[1:-1]], grid, fall)

    def lids(self, eye, posed, result):
        """Retarget the wet rims, then the socket behind and the skin around them."""
        option = self.options
        centre0 = self._centre(self.rest, eye.side)
        centre = self._centre(result, eye.side)
        source0 = self._centre(self.source, eye.side)
        source1 = self._centre(posed, eye.side)
        moved = np.linalg.norm(posed[eye.rim] - self.source[eye.rim], axis=1).max()
        spun = np.linalg.norm(result[eye.shell] - self.rest[eye.shell], axis=1).max()
        if moved == 0 and spun == 0:
            # Neighbouring regions may still pull on the lid skin.
            return {"closure": 0.0}

        open_n = np.maximum(self._aperture(eye, self.rest, centre0), 0)
        open_s = np.maximum(self._aperture(eye, self.source, source0), 0)
        now_s = np.maximum(self._aperture(eye, posed, source1), 0)
        # The canthi have almost no aperture, so they follow the open middle.
        bar = open_s**2
        change = now_s - open_s
        ratio = along(bar * now_s / np.maximum(open_s, 1e-3), 60)
        ratio /= np.maximum(along(bar, 60), 1e-12)
        shut = option.shut_below
        closed = np.clip((ratio - shut) / (1 - shut), 0, 1)
        wanted = np.where(ratio < 1, closed * open_n, open_n + np.maximum(change, 0))
        rim = eye.rim
        shell0, shell1 = Rays(self.rest, eye.faces), Rays(result, eye.faces)
        ray0 = unit(self.rest[rim] - centre0)
        clear = np.linalg.norm(self.rest[rim] - centre0, axis=1)
        clear = clear - support(centre0, ray0, [shell0])
        azimuth, down = self._angles(result[rim] - centre)
        self._close(eye, azimuth, down, wanted, open_n, 1 - closed)
        flat = np.cos(down)
        ray = np.c_[flat * np.sin(azimuth), np.sin(down), -flat * np.cos(azimuth)]
        goal = ray * (support(centre, ray, [shell1]) + clear)[:, None]
        spin = np.zeros_like(self.rest)
        spin[rim] = between(ray0, unit(goal))
        spin = eye.carry(spin)
        # Socket: same directions about the globe, never closer than the shell.
        ids = eye.socket
        ray = unit(self.rest[ids] - centre0)
        keep = np.linalg.norm(self.rest[ids] - centre0, axis=1) - support(
            centre0, ray, [shell0]
        )
        ray = turn(ray, spin[ids])
        closing = float(np.clip(1 - np.median(ratio), 0, 1))
        front = ramp((-ray[:, 2] + 0.05) / 0.3)
        slim = keep - closing * front * np.maximum(keep - 0.55, 0)
        slim = np.maximum(slim, np.minimum(keep, option.lid_clearance_mm))
        result[ids] = centre + ray * (support(centre, ray, [shell1]) + slim)[:, None]
        # Skin: spread the rim correction, then stay outside shell and socket.
        correction = np.zeros_like(self.rest)
        correction[rim] = centre + goal - result[rim]
        correction = eye.extend(correction)
        result[rim] += correction[rim]
        result[eye.lids] += correction[eye.lids]
        self._drape(eye, result, centre0, centre, shell0, shell1)
        report = self._part(eye, result, centre)
        self._drape(eye, result, centre0, centre, shell0, shell1)
        return {
            "margin_mm": report,
            "closure": closing,
            "rim_mm": float(np.linalg.norm(correction[rim], axis=1).max()),
            "correction_mm": float(np.linalg.norm(correction, axis=1).max()),
        }

    def calm(self, eye, result, *, level_mm=0.03, rounds=60):
        """Even out vertex-to-vertex jumps the lid steps leave around the corners.

        Only skin whose displacement departs from its neighbours by more than
        ``level_mm`` moves. The wet rims stay where the aperture put them.
        """
        rim = self.rest[eye.rim]
        reach = np.linalg.norm(rim - rim.mean(0), axis=1).max() * 2
        near = np.linalg.norm(self.rest - rim.mean(0), axis=1) < reach
        base = (near & self.group["skin_exterior"]) * (self.mobility > 0)
        base = base.astype(float)
        base[eye.rim] = 0
        move = result - self.rest
        for _ in range(rounds):
            jump = self.average @ move - move
            weight = np.linalg.norm(jump, axis=1) / level_mm - 1
            weight = np.clip(weight, 0, 1) * base
            if not weight.any():
                break
            for _ in range(2):
                weight = np.maximum(weight, 0.8 * (self.average @ weight) * base)
            move += 0.7 * weight[:, None] * jump
        ids = np.flatnonzero(base)
        result[ids] = self.rest[ids] + move[ids]

    def _part(self, eye, result, centre):
        """Keep each lid on its own side of the surface swept by the closed line."""
        ids = np.flatnonzero(eye.lid)
        side = eye.lid[ids]
        azimuth, down = self._angles(result[eye.rim] - centre)
        a, b = np.argsort(azimuth[eye.upper]), np.argsort(azimuth[eye.lower])
        lo, hi = azimuth[eye.upper].min(), azimuth[eye.upper].max()
        grid = np.linspace(lo, hi, 241)
        above = np.interp(grid, azimuth[eye.upper][a], down[eye.upper][a])
        below = np.interp(grid, azimuth[eye.lower][b], down[eye.lower][b])
        line = along((above + below) / 2, 40)
        # Only a shut slit needs parting, and a canthus is one continuous sheet.
        shut = 1 - ramp((below - above - 0.05) / 0.06)
        shut *= ramp(np.linspace(0, np.pi, 241).clip(0) / 0.05 - 0.5)
        shut *= ramp(np.linspace(np.pi, 0, 241).clip(0) / 0.05 - 0.5)
        gap = self.options.lid_gap_mm / 2 / 13.0
        gap = gap * np.sqrt(np.sin(np.linspace(0, np.pi, 241)).clip(0))
        travel = 0.0
        for _ in range(4):
            local = result[ids] - centre
            azimuth, down = self._angles(local)
            radius = np.linalg.norm(local, axis=1)
            inside = (azimuth > lo) & (azimuth < hi) & (local[:, 2] < 0)
            room = side * (down - np.interp(azimuth, grid, line))
            lack = np.where(inside, np.interp(azimuth, grid, gap) - room, 0)
            lack = np.maximum(lack, 0) * np.interp(azimuth, grid, shut)
            if not lack.any():
                break
            field = np.zeros(len(result))
            field[ids] = lack * side
            soft = field
            for _ in range(3):
                mean = self.average @ soft
                soft = np.where(field != 0, field, 0.5 * (soft + mean))
            step = np.where(eye.lid[ids] * soft[ids] > 0, soft[ids], 0)
            move = step
            flat = np.cos(down + move)
            ray = np.c_[
                flat * np.sin(azimuth), np.sin(down + move), -flat * np.cos(azimuth)
            ]
            new = centre + ray * radius[:, None]
            new[move == 0] = result[ids][move == 0]
            travel = max(travel, float(np.linalg.norm(new - result[ids], axis=1).max()))
            result[ids] = new
        return travel

    def _lips(self):
        """Label the lip sheets by the nearer vermilion, over the slit's reach."""
        g = self.group
        starts = np.flatnonzero(g["upper_lip"] | g["lower_lip"])
        length = self.edges.astype(float)
        a, b = length.nonzero()
        length.data[:] = np.linalg.norm(self.rest[a] - self.rest[b], axis=1)
        distance, _, nearest = dijkstra(
            length,
            indices=starts,
            min_only=True,
            limit=self.options.lip_reach_mm,
            return_predecessors=True,
        )
        label = np.zeros(len(self.rest), int)
        near = np.isfinite(distance)
        label[near] = np.where(g["upper_lip"][nearest[near]], -1, 1)
        return label

    def _overlap(self, points, grid):
        """Depth in +Y by which the upper lip sheet passes the lower one."""
        up, down = (
            Rays(points, self.tri[(self.lip[self.tri] == side).all(1)])
            for side in (-1, 1)
        )
        low, high = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
        level = points[self.lip != 0, 1]
        for rays, start, sign, store in (
            (up, level.max() + 5, -1.0, low),
            (down, level.min() - 5, 1.0, high),
        ):
            origin = np.c_[grid[:, 0], np.full(len(grid), start), grid[:, 1]]
            hit, _, length = rays.cast(
                origin, np.broadcast_to([0, sign, 0], origin.shape)
            )
            store[hit >= 0] = start + sign * length[hit >= 0]
        return low, high

    def lips(self, result):
        """Rest the lips on each other where the source drives them through."""
        ids = np.flatnonzero(self.lip)
        side, travel = self.lip[ids], 0.0
        for _ in range(4):
            local = result[ids]
            low, high = self._overlap(result, local[:, (0, 2)])
            corner = np.minimum(
                local[:, 0] - local[:, 0].min(), local[:, 0].max() - local[:, 0]
            )
            weight = ramp((corner - 0.4) / 1.2)
            over = low - high + self.options.lip_gap_mm
            allowed = np.maximum(self.lip_rest, 0)
            both = np.isfinite(over)
            middle = np.where(both, (low + high) / 2, 0)
            bound = middle + side * self.options.lip_gap_mm / 2
            lack = np.where(both & (over > allowed), side * (bound - local[:, 1]), 0)
            # The far side of a sheet is not in contact, only its facing part is.
            lack = np.clip(lack, 0, np.maximum(np.where(both, over, 0), 0)) * weight
            if lack.max() < 1e-4:
                break
            field = np.zeros(len(result))
            field[ids] = lack * side
            soft = field
            for _ in range(6):
                mean = self.average @ soft
                soft = np.where(field != 0, field, 0.5 * (soft + mean))
            for _ in range(2):
                soft = 0.5 * (soft + self.average @ soft)
            soft *= self.mobility
            result[:, 1] += soft
            travel = max(travel, float(abs(soft).max()))
        return {"lip_mm": travel}

    def _drape(self, eye, result, centre0, centre, shell0, shell1):
        lining0, lining1 = Rays(self.rest, eye.lining), Rays(result, eye.lining)
        ids = eye.lids
        ray0 = self.rest[ids] - centre0
        length0 = np.linalg.norm(ray0, axis=1)
        inner0 = support(centre0, unit(ray0), [shell0, lining0])
        reach = eye.distance[ids]
        want = 0.12 + 0.95 * ramp(reach / 5.0)
        room = np.where(inner0 > 0, np.minimum(length0 - inner0, want), 0)
        for _ in range(3):
            ray = result[ids] - centre
            length = np.linalg.norm(ray, axis=1)
            inner = support(centre, unit(ray), [shell1, lining1])
            lack = np.where(
                (inner > 0) & (room > 0), np.maximum(inner + room - length, 0), 0
            )
            if not lack.any():
                return
            push = np.zeros(len(result))
            push[ids] = lack
            spread = push
            for _ in range(4):
                spread = np.maximum(push, 0.5 * (spread + self.average @ spread))
            result[ids] += unit(ray) * spread[ids][:, None]

    def ease(self, result, name, passes):
        """Low-pass the displacement on one free part, keeping its mean motion."""
        ids = self.group[name].astype(float)[:, None]
        move = result - self.rest
        for _ in range(passes):
            move = np.where(ids > 0, 0.5 * (move + self.average @ move), move)
        result[:] = self.rest + move

    # Contact ---------------------------------------------------------------

    def hits(self, points):
        """Exact nonadjacent crossing pairs over the whole refined surface."""
        found = find_self_intersections(
            points,
            self.tri,
            valid_mask=np.ones(len(self.tri), bool),
            welded_vid=np.arange(len(points)),
            witness_limit=self.options.witness,
        )
        return np.asarray(found["witness_pairs"], int).reshape(-1, 2)

    def settle(self, result):
        """Part the remaining crossings, one independent cluster at a time.

        The deep contacts are solved above by construction. A cluster keeps
        its best local state, so an unsolved one never disturbs the others.
        """
        start = result
        pairs = self.hits(result)
        history = [len(pairs)]
        for _ in range(self.options.rounds):
            if not len(pairs):
                break
            result = result.copy()
            points = result[self.tri[pairs]].mean((1, 2))
            link = cKDTree(points).query_pairs(2.0, output_type="ndarray")
            link = csr_matrix(
                (np.ones(len(link)), link.T), shape=(len(pairs), len(pairs))
            )
            _, cluster = connected_components(link, directed=False)
            for k in range(cluster.max() + 1):
                Patch(self, result, pairs[cluster == k]).solve()
            pairs = self.hits(result)
            history.append(len(pairs))
            if len(pairs) >= history[-2]:
                break
        combed = 0
        if not len(pairs) and len(history) > 1:
            result, combed = self.comb(result)
        return result, {
            "crossings": history,
            "remaining": len(pairs),
            "unfolded": combed,
            "travel_mm": float(np.linalg.norm(result - start, axis=1).max()),
        }

    def comb(self, result):
        """Unfold single faces left by the repair. Any new crossing undoes it all."""
        faces = folded(result, self.tri, self.normal)
        faces = faces[self.mobility[self.tri[faces]].min(1) > 0]
        if not len(faces):
            return result, 0
        trial, points = result.copy(), result[self.tri[faces]].mean(1)
        link = cKDTree(points).query_pairs(2.0, output_type="ndarray")
        link = csr_matrix((np.ones(len(link)), link.T), shape=(len(faces),) * 2)
        _, cluster = connected_components(link, directed=False)
        done = 0
        for k in range(cluster.max() + 1):
            pair = np.repeat(faces[cluster == k][:, None], 2, axis=1)
            done += Patch(self, trial, pair).comb()
        return (trial, done) if done and not len(self.hits(trial)) else (result, 0)

    def fit(self, posed_cage, *, settle=True):
        """Return posed target vertices and a record of every correction."""
        posed_cage = np.asarray(posed_cage, float)
        if (
            posed_cage.shape != self.source_cage.shape
            or not np.isfinite(posed_cage).all()
        ):
            raise ValueError("Pose does not correspond to the source rest cage")
        if np.array_equal(posed_cage, self.source_cage):
            return self.rest.copy(), {"identity": True, "remaining": 0}
        posed = self.source + self.refine.evaluate(posed_cage - self.source_cage)
        result, report = self.base(posed_cage, posed)
        report = {"arch_nonrigid_mm": report}
        self.ease(result, "tongue", 25)
        for eye in self.eyes:
            report[eye.side] = self.lids(eye, posed, result)
            if report[eye.side]["closure"] > 0:
                self.calm(eye, result)
        report.update(self.lips(result))
        if settle:
            result, contact = self.settle(result)
            report.update(contact)
        return result, report
