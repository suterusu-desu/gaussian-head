"""Re-extract lashes and qualify one facial groom across registered pose sets.

The neutral archive supplies only the previous brow/stubble controls. Refit both
lash banks from the new exterior strip before scoring in the three portraits.
The paired rig must use identical neutral and shared pose files. Both releases
use the same blink trajectory, strand order and union of collision tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from functools import partial
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .fiber_finish import finish
from .fibers import Nearest, archive, author, lash_candidates, run
from .rig import Registration
from .surface import Surface


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def union(surfaces):
    """Refuse ambiguous shared poses before any qualification or output."""
    files, sets = {}, []
    rest = digest(surfaces[0] / "neutral.npz")
    for surface in surfaces:
        poses = {p.stem: p for p in (surface / "poses").glob("*.npz")}
        if (
            digest(surface / "neutral.npz") != rest
            or not {"blink", "neutral"} <= poses.keys()
        ):
            raise ValueError(
                "Expected identical neutral meshes and sampled neutral and blink"
            )
        for name in files.keys() & poses.keys():
            if digest(files[name]) != digest(poses[name]):
                raise ValueError(f"Different surfaces for shared pose {name}")
        files.update(poses)
        sets.append(sorted(poses))
    return files, sets


def eligible_vertices(rest, files, axis):
    """Require actual host corners to recede on the camera and fitted skull axes."""
    axes = np.vstack(([0, 0, 1], axis))

    def vertices(name):
        with np.load(files[name], allow_pickle=False) as z:
            return z["vertices"]

    if not np.array_equal(rest, vertices("neutral")):
        raise ValueError("Sampled neutral disagrees with the rest mesh")
    sweep = [
        k for k in ("neutral", "blink25", "blink50", "blink75", "blink") if k in files
    ]
    pairs = list(pairwise(sweep))
    for closed, opened in (("gaze_blink", "gaze"), ("tongue_blink", "tongue_out")):
        if closed in files:
            if opened not in files:
                raise ValueError(f"Missing open comparison {opened}")
            pairs.extend([("neutral", closed), (opened, closed)])
    keep = np.ones(len(rest), bool)
    for before, after in pairs:
        keep &= (((vertices(after) - vertices(before)) @ axes.T) > 0).all(axis=1)
    return keep


def reseat(s, rng, *, eligible, report):
    """Keep every admissible sample. Search near the remaining lid stations."""
    p, h, b, k, t = lash_candidates(s, rng)
    tri = s.tri
    valid = eligible[tri].all(1) & (np.tile(s.quad_udim_tiles, 2) == 1001)
    bad = ~valid[h]
    keep = np.ones(len(h), bool)
    ids = np.flatnonzero(bad)
    report.update(sampled=len(h), ineligible=ids.tolist())
    if len(ids):
        lids = s.group("eyelid_keepabove") > 0.1
        pool = np.flatnonzero(
            valid & lids[tri].any(1) & (s.group("skin")[tri].min(1) > 0.5)
        )
        if not len(pool):
            raise ValueError("No receding exterior lid triangles")
        # A continuous nearest projection can collapse adjacent follicles onto
        # one corner. Search an interior lattice, prioritizing lateral spacing.
        bary = (
            np.array(
                [(i, j, 24 - i - j) for i in range(1, 23) for j in range(1, 24 - i)],
                float,
            )
            / 24
        )
        cloud = np.einsum("ij,kjl->kil", bary, s.vertices[tri[pool]]).reshape(-1, 3)
        scale = np.array([2.0, 1.0, 1.0])
        tree = cKDTree(cloud * scale)
        _, nearest, _ = Nearest(s.vertices, tri[pool]).nearest(p[ids])
        order = np.argsort(np.linalg.norm(nearest - p[ids], axis=1), kind="stable")
        taken = list(p[~bad])
        offsets = {}
        for i in ids[order]:
            candidates = np.array(tree.query_ball_point(p[i] * scale, 1.1), int)
            delta = cloud[candidates] - p[i]
            candidates = candidates[
                (np.linalg.norm(delta, axis=1) <= 1.0) & (np.abs(delta[:, 0]) < 0.4)
            ]
            if taken and len(candidates):
                spacing = cKDTree(taken).query(cloud[candidates])[0]
                candidates = candidates[spacing >= 0.085]
            if not len(candidates):
                keep[i] = False
                continue
            best = candidates[
                np.argmin(np.linalg.norm((cloud[candidates] - p[i]) * scale, axis=1))
            ]
            offsets[str(i)] = float(np.linalg.norm(cloud[best] - p[i]))
            h[i], b[i], p[i] = (
                pool[best // len(bary)],
                bary[best % len(bary)],
                cloud[best],
            )
            taken.append(p[i])
        report.update(offset_mm=offsets)
    report.update(rejected=np.flatnonzero(~keep).tolist())
    return p[keep], h[keep], b[keep], k[keep], t[keep]


def control_rows(control, fresh):
    """Preserve non-lash rows verbatim for the normal registration guard."""
    with np.load(control, allow_pickle=False) as z:
        n = len(z["group"])
        if not np.array_equal(z["offsets"], np.arange(n + 1) * 7):
            raise ValueError("Expected seven points per control fiber")
        skin = np.isin(z["group"], ("brow", "stubble"))
        eye = np.isin(fresh["group"], ("upper", "lower"))
        if not skin.any() or not eye.any():
            raise ValueError("Missing skin controls or new lash candidates")
        rows = {}
        for key, new in fresh.items():
            old = z[key].reshape(n, *new.shape[1:])
            rows[key] = np.concatenate([old[skin], new[eye]])
    return archive(rows, rows["points"], np.ones(len(rows["host"]), bool))


def split(folder, destinations, sets):
    """Duplicate shared samples byte-for-byte and restrict each pose receipt."""
    report = json.loads((folder / "clearance.json").read_text())
    if set(report["poses"]) != set().union(*sets):
        raise ValueError("Incomplete union qualification")
    for target, names in zip(destinations, sets, strict=True):
        for name in names:
            shutil.copyfile(folder / (name + ".npz"), target / (name + ".npz"))
        local = dict(report, poses={k: report["poses"][k] for k in names})
        (target / "clearance.json").write_text(
            json.dumps(local, indent=2), encoding="utf-8"
        )


def release(
    surface,
    registration,
    control,
    output,
    *,
    subject,
    paired=None,
    seed=589,
    trim_stubble=False,
    fine_shafts=False,
):
    cv2.setNumThreads(2)
    surfaces, destinations = [surface], [output]
    if paired:
        surfaces.append(paired[0])
        destinations.append(paired[1])
    files, sets = union(surfaces)
    if any(target.exists() for target in destinations):
        raise FileExistsError("Choose new output directories for both cohorts")
    for target in destinations:
        target.mkdir(parents=True, exist_ok=False)
    folder = output / "union"
    folder.mkdir()
    with np.load(subject, allow_pickle=False) as z:
        axis = Registration(z["R"], z["t"]).upright_axes[:, 2]
    s = Surface.load(surface / "neutral.npz")
    eligible = eligible_vertices(s.vertices, files, axis)
    report = {
        "seed": seed,
        "poses": sets,
        "subject": digest(subject),
        "control": digest(control),
        "trim_stubble": trim_stubble,
        "fine_shafts": fine_shafts,
    }
    fresh = author(
        s, registration, seed, lashes=partial(reseat, eligible=eligible, report=report)
    )
    path = folder / "inputs" / "control.npz"
    path.parent.mkdir()
    np.savez(path, **control_rows(control, fresh))
    report["refit"] = digest(path)
    (folder / "selection.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    run(
        surface,
        registration,
        folder,
        seed,
        make_strands=partial(
            finish,
            control=path,
            soften=True,
            trim_stubble=trim_stubble,
            fine=fine_shafts,
        ),
        cranial=axis,
        all_stations=True,
        pose_files=files.values(),
    )
    split(folder, destinations, sets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("surface", "registration", "control", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--paired", nargs=2, type=Path, metavar=("SURFACE", "OUTPUT"))
    parser.add_argument("--seed", type=int, default=589)
    parser.add_argument("--trim-stubble", action="store_true")
    parser.add_argument("--fine-shafts", action="store_true")
    release(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
