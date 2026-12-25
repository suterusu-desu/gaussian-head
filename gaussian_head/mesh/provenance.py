# SPDX-License-Identifier: MIT
"""Bind external portrait inputs and the pixels of each native exposure."""

import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(surface, textures, fibers, groom, poses):
    """Use role names so a byte-identical project can be moved as a unit."""
    surface, textures, fibers = map(Path, (surface, textures, fibers))
    paths = {
        "neutral.npz": surface / "neutral.npz",
        "atlas.json": textures / "atlas.json",
        "groom.npz": Path(groom),
    }
    for name in ("albedo", "normal", "response", "wet"):
        for tile in range(1001, 1008):
            file = f"{name}.{tile}.png"
            paths[file] = textures / file
    for tag in ("A", "B"):
        file = f"creases-{tag}.1001.png"
        paths[file] = textures / file
    motion = surface / "skin-motion.npz"
    if motion.is_file():
        paths[motion.name] = motion
    film = textures / "film.npz"
    if film.is_file():
        paths["film.npz"] = film
    if "neutral" not in poses or len(set(poses)) != len(poses):
        raise ValueError("Missing neutral or duplicate pose")
    for pose in poses:
        if not pose.replace("_", "").isalnum():
            raise ValueError("Invalid pose name")
        paths[f"poses/{pose}.npz"] = surface / "poses" / f"{pose}.npz"
        if pose.startswith("steer_"):
            paths[f"poses/{pose}.json"] = surface / "poses" / f"{pose}.json"
        paths[f"fibers/{pose}.npz"] = fibers / f"{pose}.npz"
        for file in (f"strain/{pose}.npz", f"strain/{pose}.1001.png"):
            if (surface / file).is_file():
                paths[file] = surface / file
    return {key: digest(file) for key, file in paths.items()}


def fingerprint(manifest):
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(raw).hexdigest()


def require_inputs(actual, expected):
    if actual != expected:
        changes = sorted(
            k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k)
        )
        raise ValueError(f"Portrait inputs changed since assembly: {changes}")


def exposure(stem, passes):
    """Use the expected extensions, never paths supplied by a receipt."""
    return {
        ext: digest(stem.with_suffix("." + ext))
        for ext in (("png", "exr") if passes else ("png",))
    }


def verify_exposure(stem, meta, verification=None):
    key = meta.get("inputs_sha256")
    if (
        not isinstance(key, str)
        or len(key) != 64
        or any(c not in "0123456789abcdef" for c in key)
    ):
        raise ValueError("Missing portrait input fingerprint")
    if verification is not None and (
        key != verification.get("inputs_sha256")
        or key != fingerprint(verification.get("inputs"))
        or meta["blend_sha256"] != verification["blend_sha256"]
    ):
        raise ValueError("Rendered portrait differs from reopened scene")
    if meta.get("output_sha256") != exposure(stem, meta["passes"]):
        raise ValueError(f"Missing or changed render for {stem.name}")
