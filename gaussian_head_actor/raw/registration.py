"""Assemble capture tables and measure rendered residuals at the recorded cameras."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..volumetric.train.capture import RegisteredCapture
from ..volumetric.train.data import SplitSpec
from .parent_pose import closed_upper, load_track, moving_upper
from .prediction import segments


def review_ranges(split):
    """The RGB array places the orbit after the takes. Pose rows there are stereo."""
    takes = [
        {"name": f"Take {i}", "start": int(a), "count": int(b - a)}
        for i, (a, b) in enumerate(split.segments, 1)
    ]
    return dict(takes=takes, orbit_start=int(split.segments[-1][1]), fps=24)


def manifest(folder, driver, output, torso=None):
    """Write a relocatable descriptor. All derived observations belong to one run."""
    import os

    root, path = Path(folder).resolve(), Path(output).resolve()

    def rel(value):
        return Path(os.path.relpath(Path(value).resolve(), path.parent)).as_posix()

    names = dict(
        training_frames="training.npy",
        scene_npz="scene.npz",
        aligned_npz="aligned.npz",
        features_npz="features.npz",
        glr_landmarks_npz="glr729_landmarks.npz",
        measure_dir="measure",
        tracks_dir="tracks",
        motion_dir="motion",
    )
    data = {k: rel(root / v) for k, v in names.items()}
    data.update(review_ranges(SplitSpec()))
    data["driver"] = rel(driver)
    if (root / "neutral.npy").is_file():
        data["original_neutral"] = rel(root / "neutral.npy")
    if torso is not None:
        data["torso"] = rel(torso)
    data["held_mattes"] = [rel(root / f"matte{k}.npy") for k in range(1, 5)]
    data["held_fits"] = [rel(root / f"fit{k}.npz") for k in range(1, 5)]
    native = [root / f"native{k}.npy" for k in range(1, 5)]
    if any(p.is_file() for p in native):
        data["held_portraits"] = [rel(p) if p.is_file() else None for p in native]
    temp = path.with_suffix(".pending.json")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    cap = RegisteredCapture.from_json(temp)
    temp.replace(path)
    return cap


def drivers(root, source):
    """Join by retained source index, never by numbering in a previous solve."""
    tracks = root / "tracks"
    lookup = [
        np.load(root / "measure" / (name + ".npz"))
        for name in ("observations", "held1", "held2", "held3", "held4")
    ]
    W = np.concatenate([q["camera"] for q in lookup])
    K = np.concatenate([np.repeat(q["K"][None], len(q["camera"]), axis=0) for q in lookup])
    if source == "aligned":
        raw = np.load(root / "aligned.npz")
        values = [np.column_stack((raw["e"], raw["look"]))]
        holds = [np.load(root / f"fit{k}.npz")["u"].reshape(-1, 385) for k in range(1, 5)]
    else:

        def read(name):
            return np.column_stack(load_track(tracks, name)[:2])

        values = [read(f"temporal{k}") for k, _, _ in segments()]
        holds = [read(f"stereo{k}") for k in range(1, 5)]
        if source == "contact":
            dynamic = np.concatenate(values).astype("f", copy=False)
            frames, upper = moving_upper(root)
            dynamic[frames, :200] = upper
            values = [dynamic]
            holds[0] = holds[0].astype("f", copy=True)
            holds[0][0, :200] = closed_upper(root)
    for k, u in enumerate(holds, 1):
        rows = lookup[k]["index"]
        values.append(u[rows] if k == 4 else np.repeat(u, len(rows), axis=0))
    u = np.vstack(values)
    if u.shape != (len(W), 385) or not np.isfinite(u).all():
        raise ValueError("Invalid initial driver")
    result = root / (source + "_driver.npz")
    extras = {}
    if source == "contact":
        measured = np.zeros(len(u), dtype=bool)
        measured[frames] = True
        start = len(dynamic)
        measured[start:start + len(lookup[1]["index"])] = True
        extras["measured_margins"] = measured
        extras["neutral"] = "measured"
    np.savez(result, e=u[:, :383], g=u[:, 383:], W=W, K=K, **extras)
    return result


def residual(ctx, cap, workers):
    """Render at native size. Retain flow grids and camera poses, not a corpus of RGB copies."""
    import cv2
    import torch
    from ..volumetric.material import Material
    from .measure import pair

    seq = cap.sequence
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    actor = Material(ctx, source="mobile")
    bank = actor.P
    rows = []
    for key in ("e", "g"):
        u = [bank[key + "_dyn"].detach().cpu().numpy()]
        for k, m in enumerate(seq.meas[1:], 1):
            a = bank["stereo_" + key][k].detach().cpu().numpy()
            idx = m["index"]
            u.append(a[idx] if k == 4 else np.repeat(a[None], len(idx), axis=0))
        rows.append(np.concatenate(u))
    dest = seq.paths.motion_dir
    np.savez(dest / "parent.npz", e=rows[0], g=rows[1], W=seq.wpi, K=seq.kpi)
    E, G, W, K = [torch.as_tensor(x, device="cuda", dtype=torch.float32) for x in [*rows, seq.wpi, seq.kpi]]
    tmp = dest / "start.pending.npy"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(seq.size, 180, 180, 4))

    def sample(i, rgb):
        flow, trust, error = pair(rgb, seq.image(i))
        data = np.dstack([flow, trust, error])[2::4, 2::4]
        if not np.isfinite(data).all():
            raise ValueError(f"Bad flow at frame {i}")
        out[i] = data

    with torch.no_grad(), ThreadPoolExecutor(workers) as pool:
        jobs = []
        for i in range(seq.size):
            im = actor.draw(E[i], G[i], W[i], K[i], fade=False)[0]
            rgb = (im.clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy()
            jobs.append(pool.submit(sample, i, rgb))
            if len(jobs) >= workers * 2:
                jobs.pop(0).result()
            if i % 100 == 0:
                print("residual", i, "/", seq.size, flush=True)
        for job in jobs:
            job.result()
    out.flush()
    out = None
    tmp.replace(dest / "start.npy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    p = parser.add_mutually_exclusive_group()
    p.add_argument("--source", choices=("aligned", "predicted", "contact"), default="predicted")
    p.add_argument("--driver", type=Path)
    parser.add_argument("--torso", type=Path)
    parser.add_argument("--residual", type=Path, help="Actor configuration with the fitted mobile field")
    parser.add_argument("--workers", type=int, default=5)
    a = parser.parse_args()
    cap = manifest(a.capture, a.driver or drivers(a.capture, a.source), a.output, a.torso)
    print(cap.summary(), flush=True)
    if a.residual:
        from ..volumetric.context import AssetContext

        residual(AssetContext.from_json(a.residual), cap, a.workers)


if __name__ == "__main__":
    main()
