# SPDX-License-Identifier: MIT
"""Anatomical fit for the GNM v4 head control cage.

All distances below are millimetres in an upright (+Y down, -Z anterior)
adult fit frame. This is an authoring preset, not a general collision solver.
Keep every source vertex, quad, loop UV and semantic assignment. Validate each
pose and subdivision independently, including the displaced result.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from ._support.untangle import find_self_intersections
from .surface import EYE_MARKERS, cornea_axis, unit

# The coarser quads require more room inside the wet shell than their L2 limit.
CAGE_GLOBE_SCALE = 0.95


def graph(quads, size):
    edges = np.column_stack((quads.ravel(), np.roll(quads, 1, axis=1).ravel()))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = csr_matrix((np.ones(len(edges)), edges.T), shape=(size, size))
    return edges + edges.T


def cycle(adjacency, rest, mask):
    """Traverse one simple quad loop clockwise in the neutral frontal view."""
    nodes = np.flatnonzero(mask)
    if not len(nodes) or not np.all((adjacency @ mask)[nodes] == 2):
        raise ValueError("Expected a simple rim loop")
    ids = [nodes[np.argmax(rest[nodes, 0])]]
    while True:
        candidates = [j for j in adjacency[ids[-1]].indices if mask[j] and j not in ids]
        if not candidates:
            break
        ids.append(candidates[0])
    if len(ids) != len(nodes):
        raise ValueError("Disconnected rims")
    if rest[ids[1], 1] < rest[ids[-1], 1]:
        ids = [ids[0]] + ids[:0:-1]
    return np.asarray(ids)


def rings(adjacency, start, interior, count):
    """Follow corresponding rows of the quad grid, stopping before any poles."""
    interior = interior.copy()
    ids = start
    for _ in range(count):
        ids = np.asarray([j for i in ids for j in adjacency[i].indices if interior[j]])
        if len(ids) != len(start) or len(np.unique(ids)) != len(start):
            raise ValueError("Unsupported rim topology")
        interior[ids] = False
        yield ids


def eye_frame(sclera, pupils):
    """Fit the center of the exterior sclera and the posed pupil direction."""
    origin = sclera.mean(0)
    local = sclera - origin
    design = np.column_stack((2 * local, np.ones(len(local))))
    solution, _, rank, _ = np.linalg.lstsq(design, (local**2).sum(1), rcond=None)
    center = origin + solution[:3]
    radius = np.linalg.norm(sclera - center, axis=1).mean()
    optical = pupils.mean(0) - center
    if rank != 4 or radius <= 0 or np.linalg.norm(optical) < 0.5 * radius:
        raise ValueError("Invalid ocular landmarks")
    return center, optical / np.linalg.norm(optical), radius


def globe_radius(direction, axis, radius, limbus, rise):
    """Lid support only. The mesh retains the actual GNM cornea geometry."""
    if not 0 < limbus < 1 or not radius > 0 or not rise > 0:
        raise ValueError("Invalid corneal support")
    s = np.clip(((direction @ axis)[:, None] - limbus) / (1 - limbus), 0, 1)
    return radius + rise * s


def fit_globe(points, shell, globe, sclera, pupils, markers):
    """Preserve the posed shell exactly up to a single uniform dilation.

    The two poles measure the optical axis with the apex. The posterior
    sclera fit measures the centre of curvature, distinct from the midpoint
    of the marker pair. GNM's inner mesh extends outside its nominal shell.
    Size a chord allowance from the actor's inner surface and scleral radius.
    """
    if not shell[markers].all() or not sclera[markers[:2]].all():
        raise ValueError("Ocular markers do not match the GNM side")
    center, _, radius = eye_frame(points[sclera], points[pupils])
    axis = cornea_axis(points[markers])
    inner = (points[globe] - center) * CAGE_GLOBE_SCALE
    requested = np.quantile(np.linalg.norm(inner, axis=1), 0.95) + 0.044 * radius
    scale = max(1, requested / radius)
    points[globe] = center + inner
    points[shell] = center + scale * (points[shell] - center)
    apex, rim = points[markers[2:]] - center
    limbus = float(unit(rim) @ axis)
    wet_radius = radius * scale
    rise = np.linalg.norm(apex) - wet_radius
    return center, radius, axis, wet_radius, limbus, rise


def oral_frame(rest, upper):
    """Dental profile units, anchored by the rigid upper arch."""
    arch = rest[upper]
    scale = np.ptp(arch[:, 2]) / 60
    if not scale > 0:
        raise ValueError("Missing upper arch")
    return arch.mean(0) + scale * np.array([0.0, 4.25, 21.25]), scale


def blink_controls(value):
    """A scalar drives both lids. A pair follows OpenXR left, right order."""
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
        values = np.repeat(values, 2)
    if values.shape != (2,) or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Expected bilateral or left/right blink amounts in [0,1]")
    return tuple(float(v) for v in values)


def socket_supports(axis, blink):
    """Tighten the two socket arcs as the raised cornea rolls under a closing lid.

    Angles are measured in the upright skull frame. Only superior gaze
    reduces the long chord between the second and third interior loops.
    The outer lash carrier and both eye meshes are independent of this fit.
    """
    up = max(0, -axis[1])
    return (
        (0.26 * (1 - blink) + 0.027 * blink, 1.02),
        (0.8 - 0.34 * blink + 0.28 * up * max(0, 4 * blink - 3), 1.60 + 0.26 * blink),
        (1.4 - 0.23 * blink - 0.30 * up * blink, 1.26 + 0.68 * blink),
    )


ORAL_GROUPS = ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue")


def common_bind(vertices, triangles, average, components, samples):
    """Solve one bind correction on compact oral topology for all samples.

    Each local step is evaluated in the problem pose and pulled back to
    rest by subtracting that pose's *original* displacement. Subsequent
    calibrations can reopen earlier contacts, so check every sample again.
    """

    def collisions(pos):
        report = find_self_intersections(pos, triangles, witness_limit=10000)
        if not report["count"]:
            return np.empty((0, 2, 3), dtype=int)
        pairs = triangles[np.asarray(report["witness_pairs"], dtype=int)]
        if np.any(components[pairs[:, 0, 0]] != components[pairs[:, 1, 0]]):
            raise ValueError("Inter-component oral contact requires a new bind")
        return pairs

    def step(pos, ids):
        weights = np.zeros(len(pos))
        weights[ids] = 0.5
        weights += 0.22 * (average @ weights)
        return pos + weights[:, None] * (average @ pos - pos)

    bind = vertices.copy()
    for i, delta in enumerate(samples):
        if delta.shape != vertices.shape or not np.isfinite(delta).all():
            raise ValueError("Invalid oral calibration")
        start = bind
        for _ in range(20):
            hits = collisions(bind + delta)
            if not len(hits):
                break
            bind = step(bind + delta, np.unique(hits)) - delta
        if i:
            # Spread the mobile correction over its one-ring to preserve
            # orientation on a protruded tongue at the subdivision limit.
            changed = np.linalg.norm(bind - start, axis=1) > 1e-6
            if changed.any():
                bind = step(bind + delta, changed) - delta
    if any(len(collisions(bind + delta)) for delta in samples):
        raise ValueError("No common nonintersecting oral bind")
    return bind - vertices


class ContactFit:
    oral_delta = None

    def __init__(self, rest, surface):
        self.rest = rest
        self.triangles = surface.tri
        self.groups = dict(zip(surface.group_names, surface.groups > 0.5, strict=True))
        self.edges = graph(surface.quads, len(rest))
        self.laplacian = diags(np.asarray(self.edges.sum(axis=1)).ravel()) - self.edges
        self.average = diags(1 / self.laplacian.diagonal()) @ self.edges
        _, self.component = connected_components(self.edges, directed=False)
        if all(k in self.groups for k in ORAL_GROUPS):
            self.calibrate_oral()

    def calibrate_oral(self, *deltas):
        """Cache an actor-specific static correction using upright PCA deltas."""
        region = np.logical_or.reduce([self.groups[k] for k in ORAL_GROUPS])
        ids = np.flatnonzero(region)
        mask = region[self.triangles]
        if not len(ids) or np.any(mask.any(1) != mask.all(1)):
            raise ValueError("Oral support must cover whole components")
        tri = np.searchsorted(ids, self.triangles[mask.all(1)])
        center, size = oral_frame(self.rest, self.groups["upper_teeth_and_gums"])
        rest = (self.rest - center) / size
        base = rest.copy()
        self._profile(base, rest, 0, 0)
        vertices = self.rest[ids] + (base[ids] - rest[ids]) * size
        samples = [np.zeros_like(vertices), *(delta[ids] for delta in deltas)]
        correction = common_bind(
            vertices, tri, self.average[ids][:, ids], self.component[ids], samples
        )
        self.oral_delta = np.zeros_like(self.rest)
        self.oral_delta[ids] = correction
        return correction

    def _orbit(self, points, side, blink):
        groups = self.groups
        mask = groups[side]
        shell = mask & groups["eye_exteriors"]
        globe = mask & groups["eye_interiors"]
        center, radius, axis, wet_radius, limbus, rise = fit_globe(
            points,
            shell,
            globe,
            mask & groups["sclera_exteriors"],
            mask & groups["pupils"],
            np.asarray(EYE_MARKERS[side]),
        )
        scale = radius / 11.5

        def support(ray):
            return globe_radius(ray, axis, wet_radius, limbus, rise)

        rim = groups["eyelid_shrinkwrap"] & mask
        interior = mask & groups["eye_sockets"] & ~rim
        ring = cycle(self.edges, self.rest, rim)
        angle = np.arange(len(ring)) * 2 * np.pi / len(ring)
        circle = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        # The PCA blink alone leaves a central slit. Converge to a common
        # bowed seam with finite thickness, sliding along the cornea.
        p = points[ring].copy()
        closed = center[1] + scale * (
            4.75 - 0.012 * ((p[:, 0] - center[0]) / scale) ** 2 + 0.05 * np.sin(angle)
        )
        p[:, 1] = (1 - blink) * p[:, 1] + blink * closed
        p[:, 0] = np.clip(p[:, 0] - center[0], -11.2 * scale, 11.2 * scale) + center[0]
        ray = unit(p - center)
        for _ in range(4):
            depth2 = (support(ray).ravel() + 0.39 * scale) ** 2 - (
                (p[:, :2] - center[:2]) ** 2
            ).sum(1)
            p[:, 2] = center[2] - np.sqrt(np.maximum(depth2, 0.1))
            ray = unit(p - center)

        # Screened harmonic extension spreads the correction through the
        # eyelids without moving the brow or scalp.
        moving = mask & groups["eyelid_keepabove"] & ~rim & ~groups["eye_sockets"]
        lap = self.laplacian
        points[moving] += spsolve(
            lap[moving][:, moving] + 0.09 * eye(moving.sum()),
            -lap[moving][:, ring] @ (p - points[ring]),
        )
        points[ring] = p

        # The default closed socket cuts through the globe. Wrap three support
        # loops behind the wetline, then harmonically map the rest to a posterior
        # spherical cap. Radii include chord sag and Catmull-Clark shrinkage.
        equator = np.column_stack([circle, np.zeros(len(circle))])
        supports = socket_supports(axis, blink)
        for ids, (theta, offset) in zip(
            rings(self.edges, ring, interior, 3), supports, strict=True
        ):
            interior[ids] = False
            u = unit(np.cos(theta) * ray + np.sin(theta) * equator)
            points[ids] = center + u * (support(u) + offset * scale)
        disk = spsolve(lap[interior][:, interior], -lap[interior][:, ids] @ circle)
        rho = np.linalg.norm(disk, axis=1, keepdims=True)
        polar = np.pi * (1 - rho) + rho * (1.55 - 0.18 * blink)
        cap = np.column_stack(
            [np.sin(polar) * disk / np.maximum(rho, 1e-12), -np.cos(polar)]
        )
        points[interior] = center + cap * (14 * scale)
        outside = groups["skin"] & mask & ~groups["eye_sockets"]
        vector = points[outside] - center
        u = unit(vector)
        points[outside] = center + u * np.maximum(
            np.linalg.norm(vector, axis=1, keepdims=True),
            support(u) + (1.82 + blink * 0.26) * scale,
        )

        # Pull the first exterior support loop into contact as the crease closes.
        for i in ring:
            for j in self.edges[i].indices:
                if outside[j]:
                    points[j, 1] += blink**3 * (points[i, 1] - points[j, 1])

    def _oral(self, points, jaw, smile):
        center, size = oral_frame(self.rest, self.groups["upper_teeth_and_gums"])
        local = (points - center) / size
        rest = (self.rest - center) / size
        original = local.copy()
        self._profile(local, rest, jaw, smile)
        points += (local - original) * size
        if self.oral_delta is not None:
            points += self.oral_delta

    def _profile(self, points, rest, jaw, smile):
        groups = self.groups
        sock = groups["mouth_sock"]
        ring = cycle(self.edges, rest, (self.edges @ sock > 0) & ~sock)
        rows = list(rings(self.edges, ring, sock, 7))
        angle = np.arange(len(ring)) * 2 * np.pi / len(ring)
        x, y = np.cos(angle), np.sin(angle)
        scale = (np.abs(x) ** 3 + np.abs(y) ** 3) ** (1 / 3)
        x, y = x / scale, y / scale

        def section(width, height, depth, curve):
            # Rounded rectangle spanning the upper and mobile lower arch.
            lower = 0.5 + 0.5 * y
            return np.column_stack(
                [
                    x * width,
                    y * height + jaw * lower * (22 - (depth + 46) * 0.20),
                    depth + curve * x**2 + 7 * jaw * lower,
                ]
            )

        # Ease the lip backs and cheeks over the moving incisor arc.
        skin = groups["skin_exterior"]
        ids = np.flatnonzero(
            skin
            & (rest[:, 1] > -22)
            & (rest[:, 1] < 23)
            & (np.abs(rest[:, 0]) < 49)
            & (rest[:, 2] < -20)
        )
        sx, sy, sz = points[ids].T
        depth = -46.6 + 0.024 * sx * sx + np.clip((sy - 2) / 27, 0, 1) * (2 + 6 * jaw)
        delta = np.zeros_like(points)
        delta[ids, 2] = (
            np.clip(depth - sz, -3.5, 0)
            * np.clip((23 - rest[ids, 1]) / 8, 0, 1)
            * np.clip((rest[ids, 1] + 21) / 10, 0, 1)
        )
        for _ in range(3):
            delta = 0.5 * (delta + self.average @ delta)
        points[skin] += delta[skin]
        delta.fill(0)
        lip = groups["lower_lip"]
        delta[lip, 1] = (
            max(smile, 0) * 2.5 * np.clip(1 - (rest[lip, 0] / 21) ** 4, 0, 1)
        )
        for _ in range(3):
            delta = 0.65 * delta + 0.35 * self.average @ delta
        points[skin] += delta[skin]

        points[rows[0]] = 0.5 * (points[ring] + section(26, 7, -44, 19))
        points[rows[1]] = section(29, 15, -44.5, 20)
        points[rows[1], 2] += (y > 0) * (4 * x**2 + 2) * jaw
        for row, profile in zip(
            rows[2:],
            (
                (33, 23, -34, 18),
                (38, 25, -15, 13),
                (40, 25, 1, 10),
                (41, 20, 16, 6),
                (38, 12, 25, 3),
            ),
            strict=True,
        ):
            points[row] = section(*profile)

        # Add a *static* fit correction to the posed points. Do not reapply
        # jaw motion here: the PCA already includes it, plus independent tongue.
        for key, origin, factors, shift in (
            ("upper_teeth_and_gums", [0, 0, 0], [0.94, 0.98, 0.94], [0, -1.2, 1.8]),
            ("lower_teeth_and_gums", [0, 0, 0], [0.912, 0.98, 0.94], [0, 2.4, 2.5]),
            ("tongue", [0, 1, -1], [0.71, 0.94, 0.79], [0, -0.45, 1.0]),
        ):
            ids = groups[key]
            points[ids] += (rest[ids] - origin) * (np.asarray(factors) - 1) + shift

        # Precondition sharp mandibular folds on the bind cage only. Motion
        # deltas are untouched, including nonrigid PCA tongue articulation.
        lower = groups["lower_teeth_and_gums"]
        points[lower] += 0.1 * (self.average @ rest - rest)[lower]

    def _relax(self, points):
        """Only the skin can move here. Preserve the ocular and oral FK/PCA."""
        touched = np.zeros(len(points), bool)
        faces = self.triangles
        for _ in range(20):
            result = find_self_intersections(points, faces, witness_limit=10000)
            if not result["count"]:
                break
            hits = faces[np.asarray(result["witness_pairs"])]
            hits = hits[self.component[hits[:, 0, 0]] == self.component[hits[:, 1, 0]]]
            if len(hits):
                hits = hits[self.groups["skin"][hits].all((1, 2))]
            if not len(hits):
                break
            ids = np.unique(hits)
            touched[ids] = True
            weights = np.zeros(len(points))
            weights[ids] = 0.5
            weights += 0.22 * (self.average @ weights)
            weights[~self.groups["skin"]] = 0
            points += weights[:, None] * (self.average @ points - points)
            faces = self.triangles[(self.edges @ touched > 0)[self.triangles].any(1)]
        final = find_self_intersections(points, self.triangles)
        if final["count"]:
            raise ValueError(f"Unresolved cage contact {final['witness_pairs'][:5]}")
        return int(touched.sum())

    def _seal(self, points, frown):
        """Register both vermilion margins to a shared quadratic in frontal view.

        The two nearest support rings remain distinct even at the center. Leave
        the commissures free so the closed fold can turn around at each end.
        """
        sock = self.groups["mouth_sock"]
        start = cycle(self.edges, self.rest, (self.edges @ sock > 0) & ~sock)
        lip = self.groups["upper_lip"] | self.groups["lower_lip"]
        lip[start] = False
        rows = [start, *rings(self.edges, start, lip, 4)]
        inner = rows[1]
        seam = np.polyfit(points[inner, 0], points[inner, 1], 2)
        anchor, size = oral_frame(self.rest, self.groups["upper_teeth_and_gums"])
        for row, (ids, margin) in enumerate(
            zip(rows, (0.08, 0.012, 0.035, 0.18, 0.25), strict=True)
        ):
            margin *= size
            center = np.polyval(seam, points[ids, 0])
            sign = np.where(self.groups["upper_lip"][ids], -1, 1)
            before = points[ids, 1]
            if row > 2:
                margin = np.maximum(margin, (before - center) * sign)
            fade = np.clip(
                (20 - 2.2 * frown - np.abs((self.rest[ids, 0] - anchor[0]) / size))
                / 2.5,
                0,
                1,
            )
            points[ids, 1] = before + (center + margin * sign - before) * fade
        result = find_self_intersections(points, self.triangles)
        if result["count"]:
            raise ValueError(f"Closed lip contact failed {result['witness_pairs'][:5]}")

    def _isolate_blink(self, points, raw):
        # Blend out PCA cross-talk outside the periorbital support. Test
        # follicle motion separately on the actual refined scalp triangles.
        domain = self.groups["eye_sockets"] | self.groups["eyelid_keepabove"]
        weights = domain.astype(float)
        for degree in range(5, 0, -1):
            domain |= self.edges @ domain > 0
            weights = np.maximum(weights, domain * (degree / 6))
        skin = self.groups["skin"]
        points[skin] = (
            self.rest[skin] + (raw[skin] - self.rest[skin]) * weights[skin, None]
        )

    def solve_head_pose(
        self, raw, *, blink, jaw, smile, isolate_blink=False, seal_lips=False
    ):
        """Remove skull pose using the upper arch before fitting in the rest frame.

        Both inputs are in one mm coordinate system. The rest cage must be upright.
        The upper dentition follows the head rather than the mandible. A proper
        Procrustes fit avoids imposing scale or reflections on an expressive pose.
        """
        arch = self.groups["upper_teeth_and_gums"]
        center = self.rest[arch].mean(0)
        origin = raw[arch].mean(0)
        u, _, vt = np.linalg.svd((raw[arch] - origin).T @ (self.rest[arch] - center))
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            raise ValueError("Reflected registration")
        fitted, count = self.solve(
            (raw - origin) @ rotation + center,
            blink=blink,
            jaw=jaw,
            smile=smile,
            isolate_blink=isolate_blink,
            seal_lips=seal_lips,
        )
        return (fitted - center) @ rotation.T + origin, count

    def solve(self, raw, *, blink, jaw, smile, isolate_blink=False, seal_lips=False):
        """Fit upright GNM positions (+Y down, -Z anterior).

        Only a caller with the complete control vector can request a pure
        blink or a closed seam. A neutral jaw and smile do not rule out a
        simultaneous pucker, cheek inflation, lateral jaw or tongue gesture.
        """
        lids = blink_controls(blink)
        if isolate_blink and (not any(lids) or jaw or smile):
            raise ValueError("Blink isolation requires a pure blink expression")
        if seal_lips and jaw:
            raise ValueError("Cannot request a closed seam with jaw opening")
        points = raw.copy()
        if isolate_blink:
            self._isolate_blink(points, raw)
        for side, amount in zip(("left", "right"), lids, strict=True):
            self._orbit(points, side, amount)
        self._oral(points, jaw, smile)
        count = self._relax(points)
        if seal_lips:
            self._seal(points, -smile)
        return points, count
