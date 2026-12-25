"""One Catmull–Clark step on welded skin, preserving per-corner UV seams."""

import numpy as np


class QuadSubdivision:
    def __init__(self, quads, vertex_count):
        self.q = np.asarray(quads, dtype=np.int64)
        self.count = vertex_count
        q = self.q
        sides = np.stack((q, np.roll(q, -1, axis=1)), axis=-1)
        edges, index, owners = np.unique(
            np.sort(sides.reshape(-1, 2), axis=1),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        if np.any(owners > 2):
            raise ValueError("Nonmanifold skin edge")
        self.edges = edges
        self.boundary = owners == 1
        self.edge_ids = index.reshape(q.shape)
        self.degree = np.bincount(edges.ravel(), minlength=vertex_count)[:, None]
        self.valence = np.bincount(q.ravel(), minlength=vertex_count)[:, None]
        if np.any(self.valence == 0):
            raise ValueError("Subdivision input includes unused vertices")
        side = vertex_count + self.edge_ids
        face = vertex_count + len(edges) + np.arange(len(q))[:, None]
        self.children = np.stack(
            (q, side, np.broadcast_to(face, q.shape), np.roll(side, 1, axis=1)), axis=2
        ).reshape(-1, 4)

    def apply(self, values):
        p = np.asarray(values, dtype=float)
        f = p[self.q].mean(1)
        e = p[self.edges].mean(1)
        esum = np.zeros_like(e)
        np.add.at(esum, self.edge_ids.ravel(), np.repeat(f, 4, axis=0))
        smooth_e = (2 * e + esum) * 0.25
        smooth_e[self.boundary] = e[self.boundary]
        fsum, rsum = np.zeros_like(p), np.zeros_like(p)
        np.add.at(fsum, self.q.ravel(), np.repeat(f, 4, axis=0))
        np.add.at(rsum, self.edges.ravel(), np.repeat(e, 2, axis=0))
        n = self.degree
        smooth_p = (fsum / self.valence + 2 * rsum / n + (n - 3) * p) / n
        a, b = self.edges[self.boundary].T
        bsum = np.zeros_like(p)
        np.add.at(bsum, a, p[b])
        np.add.at(bsum, b, p[a])
        boundary = np.unique(np.r_[a, b])
        smooth_p[boundary] = 0.75 * p[boundary] + 0.125 * bsum[boundary]
        return np.vstack((smooth_p, smooth_e, f))


def subdivide_skin(data, positions, jacobian, shapes):
    base = data["basis"]
    faces = data["corners"][: 11144 * 4].reshape(-1, 4)
    unique, representatives, indices = np.unique(
        base[faces.ravel()], axis=0, return_index=True, return_inverse=True
    )
    original = faces.ravel()[representatives]
    subdivision = QuadSubdivision(indices.reshape(faces.shape), len(unique))
    canonical = subdivision.apply(unique)
    first = len(base)
    output = dict(data)
    output["basis"] = np.vstack((base, canonical))
    output["corners"] = np.r_[
        first + subdivision.children.ravel(), data["corners"][faces.size :]
    ]
    output["sizes"] = np.r_[
        np.full(len(subdivision.children), 4), data["sizes"][len(faces) :]
    ]
    # Linear face-varying interpolation gives each UDIM island its own edge data.
    uv = data["uv"][data["texcoords"][: faces.size]].reshape(-1, 4, 2)
    edge = (uv + np.roll(uv, -1, axis=1)) * 0.5
    child_uv = np.stack(
        (
            uv,
            edge,
            np.broadcast_to(uv.mean(1)[:, None], uv.shape),
            np.roll(edge, 1, axis=1),
        ),
        axis=2,
    ).reshape(-1, 2)
    output["texcoords"] = np.r_[
        len(data["uv"]) + np.arange(len(child_uv)), data["texcoords"][faces.size :]
    ]
    output["uv"] = np.vstack((data["uv"], child_uv))
    by_position = {tuple(p): i for i, p in enumerate(unique)}
    output["landmarks"] = first + np.array(
        [by_position[tuple(base[i])] for i in data["landmarks"]]
    )
    output["skin_faces"] = len(subdivision.children)
    for shape in shapes:
        idx = data[shape + "_idx"]
        full = np.zeros_like(base, dtype=float)
        if shape == "jawOpen":
            full[idx] = data[shape]
            output["open_reference"] = canonical + 0.08 * subdivision.apply(
                full[original]
            )
        full[idx] = np.einsum("nij,nj->ni", jacobian[idx], data[shape])
        delta = subdivision.apply(full[original])
        active = np.flatnonzero(np.any(delta != 0, axis=1))
        output[shape + "_idx"] = np.r_[idx, first + active]
        output[shape] = np.vstack((data[shape], delta[active]))
    jac = np.concatenate((jacobian, np.broadcast_to(np.eye(3), (len(canonical), 3, 3))))
    return output, np.vstack((positions, subdivision.apply(positions[original]))), jac
