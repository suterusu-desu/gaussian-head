"""Measure capture motion, contours and render-to-source residuals for Gaussian fitting.

Examples:
    python -m gaussian_head_actor.raw.measure CAPTURE --only timing
    python -m gaussian_head_actor.raw.measure CAPTURE --only observations --gnm-model MODEL --vertex-groups-dir GROUPS
    python -m gaussian_head_actor.raw.measure CAPTURE --only residual --renders REPLAY/rgb.npy --label start
"""

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from .tracking import SEGMENTS

local = threading.local()


def solver():
    if not hasattr(local, "d"):
        local.d = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        local.d.setVariationalRefinementIterations(5)
        local.d.setFinestScale(1)
    return local.d


BORDER = np.stack(np.meshgrid(np.arange(720), np.arange(720)), -1).astype("f")


def pair(ref, tar):
    a = cv.cvtColor(ref, cv.COLOR_RGB2GRAY)
    b = cv.cvtColor(tar, cv.COLOR_RGB2GRAY)
    d = solver()
    f = d.calc(a, b, None)
    g = d.calc(b, a, None)
    z = BORDER + f
    v = cv.remap(g, z, None, cv.INTER_LINEAR, borderValue=500)
    err = cv.remap(b.astype("f"), z, None, cv.INTER_LINEAR, borderValue=-256) - a
    incons = np.sqrt(np.square(v + f).sum(-1))
    deviation = np.abs(err)
    trust = np.exp(-0.7 * incons**2 - (deviation / 21) ** 2)
    valid = (z[:, :, 0] > 0) & (z[:, :, 0] < 719) & (z[:, :, 1] > 0) & (z[:, :, 1] < 719)
    trust *= valid
    return f, trust, deviation


def read_rgb(path, count=None):
    rgb = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 4
        or rgb.shape[1:] != (720, 720, 3)
        or (count is not None and len(rgb) < count)
    ):
        raise ValueError(f"Expected 720px uint8 RGB frames at {path} (minimum {count})")
    return rgb


def residual_rows(root):
    # Keep only the registered held rows in the same order as CaptureSequence.
    rows = []
    for i in range(1, 5):
        rgb = read_rgb(root / f"matte{i}.npy")
        with np.load(root / "measure" / f"held{i}.npz") as held:
            ids = held["index"]
        if (
            ids.ndim != 1
            or not np.issubdtype(ids.dtype, np.integer)
            or np.any((ids < 0) | (ids >= len(rgb)))
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError(f"Invalid held{i} row IDs")
        rows.extend((rgb, j) for j in ids)
    return rows


def motion(root, workers=7, *, renders=None, label="start", segments=SEGMENTS):
    """Estimate forward flow on each take, or from each matched render to its source frame."""
    if workers < 1:
        raise ValueError("workers must be positive")
    start = time.perf_counter()
    dyn = segments[-1][1]
    cuts = {end - 1 for _, end in segments}
    source = read_rgb(root / "training.npy", dyn)
    memo = None
    n = dyn
    if renders is None:
        label = "timing"
    else:
        if not label or Path(label).name != label or label.lower() == "timing":
            raise ValueError("Choose a residual basename other than timing")
        memo = read_rgb(renders, dyn)
        held = residual_rows(root)
        n += len(held)
        if len(memo) not in (n, n + len(source) - dyn):
            raise ValueError(
                "Expected dynamic and registered held renders, optionally followed by neutral views"
            )
    dest = root / "motion"
    dest.mkdir(exist_ok=True)
    fname = dest / (label + ".npy")
    tmp = fname.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, 180, 180, 4))

    def sample(i, out=out):
        if memo is None:
            if i in cuts:
                out[i] = 0
                return
            a, b = source[i], source[i + 1]
        else:
            a = memo[i]
            if i < dyn:
                b = source[i]
            else:
                rgb, row = held[i - dyn]
                b = rgb[row]
        f, w, err = pair(a, b)
        q = np.dstack([f, w, err])[2::4, 2::4]
        if not np.isfinite(q).all():
            raise ValueError(f"Non-finite motion at frame {i}")
        out[i] = q

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(sample, range(n))):
            if (i + 1) % 192 == 0:
                print(label, i + 1, "sec", round(time.perf_counter() - start, 1), flush=True)
    out.flush()
    del sample
    del out
    tmp.replace(fname)
    print("done", fname, flush=True)
    return fname


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", type=Path)
    ap.add_argument("--only", choices=["timing", "observations", "residual"], required=True)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--gnm-model", type=Path)
    ap.add_argument("--vertex-groups-dir", type=Path)
    ap.add_argument("--scene", type=Path)
    ap.add_argument("--subject", type=Path)
    ap.add_argument(
        "--renders", type=Path, help="Replay rgb.npy in dynamic, registered held, optional neutral order"
    )
    ap.add_argument("--label", default="start", help="Residual flow file stem, e.g. start")
    args = ap.parse_args(argv)
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    if args.only == "observations":
        if not (args.gnm_model and args.vertex_groups_dir):
            ap.error("observations requires --gnm-model and --vertex-groups-dir")
        from .measure_contours import observations

        observations(args.capture, args.gnm_model, args.vertex_groups_dir, args.scene, args.subject)
    elif args.only == "residual":
        if not args.renders:
            ap.error("residual requires --renders")
        motion(args.capture, args.workers, renders=args.renders, label=args.label)
    else:
        motion(args.capture, args.workers)


if __name__ == "__main__":
    main()
