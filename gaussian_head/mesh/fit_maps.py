"""Portable geometry maps from the actor's oracle mesh to the audited fit.

The same anatomical control indices and subdivision stencils are required.
Unlike the microdetail normal map this object-space field includes bind edits,
contact repair and solved relief. Do not reapply it to the evaluated portrait.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .bake import padding, unsigned, write
from .deform import digest
from .projection import interpolate, texels
from .surface import Refinement, Surface, normals, unit

SCALE = 1024


def encode_mm(values):
    q = np.rint(values * SCALE) + 32768
    if not np.isfinite(q).all() or np.any((q < 0) | (q > 65535)):
        raise ValueError("Fit is outside the signed 32 mm interval")
    return q.astype("u2")


def split_delta(source, normal, target):
    delta = target - source
    height = np.sum(delta * normal, axis=1)
    tangent = delta - height[:, None] * normal
    return height, tangent


def _read(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype != np.uint16:
        raise ValueError("Expected a 16-bit PNG")
    return a[:, :, ::-1] if a.ndim == 3 else a


def map_tile(s, source, normal, final, tile, size, folder):
    """Bake all channels at texel centres and verify after PNG serialization."""
    delta = (s.vertices - source).astype("f4")
    shape = (size, size)
    valid = np.zeros(shape, bool)
    vector = np.full((*shape, 3), 32768, "u2")
    depth = np.full(shape, 32768, "u2")
    orientation = np.full((*shape, 3), 32768, "u2")
    max_error = 0.0
    angular_error = 0.0
    for xy, ids, bc, _ in texels(s, tile, size):
        d = interpolate(delta, ids, bc)
        src = unit(interpolate(normal, ids, bc))
        dst = unit(interpolate(final, ids, bc))
        valid[xy] = True
        vector[xy] = encode_mm(d)
        depth[xy] = encode_mm((d * src).sum(1))
        orientation[xy] = unsigned(0.5 + 0.5 * dst)
        decoded = (vector[xy].astype("f4") - 32768) / SCALE
        err = np.linalg.norm(decoded - d, axis=1)
        max_error = max(max_error, float(err.max()))
        reconstructed = unit(orientation[xy].astype(float) * 2 / 65535 - 1)
        angle = 2 * np.arcsin(
            np.clip(np.linalg.norm(reconstructed - dst, axis=1) * 0.5, 0, 1)
        )
        angular_error = max(angular_error, float(np.rad2deg(angle).max()))
    if max_error > 0.00085 or angular_error > 0.002:
        raise ValueError("Fit map precision exceeded")
    extend = padding(valid, max(4, size // 256))
    channels = {}
    for label, values in (
        ("vector", vector),
        ("height", depth),
        ("actor-normal", orientation),
    ):
        path = folder / f"{label}.{tile}.png"
        extend(values)
        write(path, values)
        if not np.array_equal(values, _read(path)):
            raise ValueError(f"Readback mismatch on {path.name}")
        channels[label] = digest(path)
    h = (depth[valid].astype("f4") - 32768) / SCALE
    return {
        "size": size,
        "covered": int(valid.sum()),
        "signed_nonzero": int(np.count_nonzero(h)),
        "p05_p50_p95_mm": np.percentile(h, [5, 50, 95]).tolist(),
        "max_vector_error_mm": max_error,
        "max_normal_error_degrees": angular_error,
        "sha256": channels,
    }


def bake(cage, oracle, surface, output, *, skin_size=4096):
    output.mkdir(exist_ok=True, parents=True)
    registered = Surface.load(cage)
    ref = Refinement(registered)
    final = Surface.load(surface)
    expected = ref.build()
    if (
        not np.array_equal(expected.quads, final.quads)
        or not np.array_equal(expected.quad_udim_tiles, final.quad_udim_tiles)
        or not np.allclose(expected.quad_uvs, final.quad_uvs, rtol=0, atol=1e-6)
    ):
        raise ValueError("Actor and fitted topology differ")
    with np.load(oracle, allow_pickle=False) as a:
        if np.any(a["pose"]) or np.any(a["gaze"]):
            raise ValueError("Expected a neutral oracle reference")
        source = ref.evaluate(a["vertices"])
    n0 = normals(source, final.tri)
    n1 = normals(final.vertices, final.tri)
    h, t = split_delta(source, n0, final.vertices)
    error = float(abs(source + h[:, None] * n0 + t - final.vertices).max())
    if error > 1.0e-8:
        raise ValueError("Lost tangential displacement")
    np.savez(
        output / "correspondence.npz",
        source=source,
        source_normal=n0,
        height=h,
        tangent=t,
        final_normal=n1,
    )
    report = {
        "convention": "Actor XYZ in mm, +X image right, +Y down, -Z forward",
        "source": {str(p.resolve()): digest(p) for p in (cage, oracle, surface)},
        "vector": "XYZ displacement. Decode each component with (code - 32768) / 1024 mm",
        "height": "Dot of vector with interpolated unit source normal, same signed encoding",
        "actor-normal": "Fitted unit normal in actor axes, code * 2 / 65535 - 1",
        "scope": "Correspondence to neutral 3DGS mesh. Includes contact and bind corrections, not an optical measurement inside the body.",
        "vertex_max_mm": error,
        "tiles": {},
    }
    for tile in range(1001, 1008):
        size = (
            skin_size
            if tile == 1001
            else min(skin_size, 2048 if tile == 1006 else 1024)
        )
        data = map_tile(
            final, source, n0.astype("f4"), n1.astype("f4"), tile, size, output
        )
        report["tiles"][tile] = data
        print(tile, data["signed_nonzero"], data["max_vector_error_mm"], flush=True)
    (output / "fit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cage", "oracle", "surface", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--skin-size", type=int, choices=[1024, 2048, 4096], default=4096)
    cv2.setNumThreads(2)
    bake(**vars(p.parse_args()))
