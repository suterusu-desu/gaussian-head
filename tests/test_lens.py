"""The lens step has to find a camera that only the depth behind the face can show."""

import numpy as np
import pytest

from gaussian_head_actor.raw import lens

SIZE = 240
K = np.array([[1100.0, 0, 120], [0, 1100, 120], [0, 0, 1]])
CENTER = np.array([4.0, -6.0, -85.0])


def bust():
    """Face points near the center, and hair and ears that lie up to 130 mm deeper."""
    rng = np.random.default_rng(2)
    face = CENTER + rng.uniform((-45, -50, -15), (45, 60, 25), (60, 3))
    hair = rng.normal(size=(1500, 3))
    hair = hair / np.linalg.norm(hair, axis=1, keepdims=True) * (85, 100, 80)
    x = np.concatenate((face, hair[hair[:, 2] > -40]))
    return x, rng.uniform(60, 255, (len(x), 3)), len(face)


@pytest.fixture(autouse=True)
def outline(monkeypatch):
    # The synthetic face has fewer landmarks than the detector. These lie deepest.
    monkeypatch.setattr(lens, "OUTLINE", np.argsort(-bust()[0][:60, 2])[:15])


def cameras(yaws, distance=1450.0):
    W = np.tile(np.eye(4), (len(yaws), 1, 1))
    for w, yaw in zip(W, np.radians(yaws)):
        w[:3, :3] = [
            [np.cos(yaw), 0, np.sin(yaw)],
            [0, 1, 0],
            [-np.sin(yaw), 0, np.cos(yaw)],
        ]
        w[:3, 3] = (0, 0, distance) - w[:3, :3] @ CENTER + (6, -9, 0)
    return W


def project(x, W, k):
    p = x @ W[:3, :3].T + W[:3, 3]
    return p[:, :2] / p[:, 2:] * np.diag(k)[:2] + k[:2, 2], p[:, 2]


class Studio:
    """Draws the points as small dots, and remembers where the face went in each picture."""

    def __init__(self):
        self.x, self.color, self.face = bust()
        self.seen = {}

    def draw(self, W, k, ground=(40, 40, 40)):
        uv, depth = project(self.x, W, k)
        picture = np.full((SIZE, SIZE, 3), ground, float)
        v, u = np.mgrid[:SIZE, :SIZE]
        for i in np.argsort(-depth):
            a, b = uv[i].round().astype(int)
            box = np.s_[max(b - 6, 0) : b + 7, max(a - 6, 0) : a + 7]
            near = np.exp(
                -0.5 * ((u[box] - uv[i, 0]) ** 2 + (v[box] - uv[i, 1]) ** 2) / 4
            )
            picture[box] += near[..., None] * (self.color[i] - picture[box])
        picture = picture.round().astype("u1")
        self.seen[picture.tobytes()] = uv[: self.face]
        return picture

    def find(self, picture):
        return self.seen[picture.tobytes()]


def test_nearer_camera_keeps_the_face_in_place():
    W = cameras((-30, 0, 20))
    moved, k = lens.nearer(W, K, CENTER, 0.6)
    assert k[0, 0] == pytest.approx(660) and k[0, 2] == 120
    behind = CENTER + (0, 0, 100.0)
    for a, b in zip(W, moved):
        np.testing.assert_allclose(b[:3, :3], a[:3, :3])
        (p, z), (q, y) = project(CENTER[None], a, K), project(CENTER[None], b, k)
        np.testing.assert_allclose(p, q)
        assert y == pytest.approx(0.6 * z)
    # What lies deeper comes closer to the center of the picture.
    far, near = (
        project(behind[None] + (80, 0, 0), w[1], c)[0] for w, c in ((W, K), (moved, k))
    )
    shrink = (80 + 6) * (1100 / 1550 - 660 / (870 + 100))
    assert far[0, 0] - near[0, 0] == pytest.approx(shrink, abs=1e-6)


def test_lens_is_recovered_from_whole_pictures():
    studio = Studio()
    yaws = (-25, -8, 0, 12, 30, -20, 5, 18)
    solved = cameras(yaws)
    takes = [np.arange(5), np.arange(5, 8), np.arange(0)]
    size, shift = np.array([0.985, 1.01]), np.array([[2.0, -3.0], [-1.0, 1.5]])
    true, k = np.empty_like(solved), None
    for ids, s, d in zip(takes, size, shift):
        true[ids], k = lens.nearer(solved[ids], K, CENTER, 0.62, s, d)
    # One take has a pale backdrop, like the gaze clip.
    pale = [(40, 40, 40)] * 5 + [(200, 200, 200)] * 3
    pictures = [studio.draw(w, k, g) for w, g in zip(true, pale)]
    factor, sizes, shifts, alone = lens.measure(
        studio.draw, studio.find, pictures.__getitem__, takes, solved, K, CENTER,
        np.geomspace(0.45, 1.1, 7),
    )  # fmt: skip
    assert factor == pytest.approx(0.62, rel=0.03)
    np.testing.assert_allclose(alone, 0.62, rtol=0.05)
    np.testing.assert_allclose(sizes[:2], size, atol=0.004)
    np.testing.assert_allclose(shifts[:2], shift, atol=0.4)
    # The take without a resting face gets the correction of the others.
    np.testing.assert_allclose(sizes[2], np.median(sizes[:2]))
    fixed, lense = lens.nearer(solved[:5], K, CENTER, factor, sizes[0], shifts[0])
    for a, b in zip(fixed, true):
        assert (
            np.abs(project(studio.x, a, lense)[0] - project(studio.x, b, k)[0]).max()
            < 1.5
        )


def test_a_lens_outside_the_search_is_refused():
    with pytest.raises(ValueError, match="outside"):
        lens.lowest(np.array([0.5, 0.7, 1.0]), np.array([1.0, 2.0, 3.0]))
