"""Bootstrap camera and 383-D pose estimates from unaligned foreground performances.

`detect` and `colmap` require no subject fit. Run `solve` after computing identity
and neutral cameras. These pose tables initialize the calibrated temporal fitter.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import local

import numpy as np

# Static capture protocol. Subsequent clips use per-frame adaptive windows.
SEGMENTS = ((0, 192), (192, 432), (432, 672), (672, 912), (912, 1152))
BOXES = (None, (360, 397, 780), (403, 387, 701), (298, 383, 613), (360, 306, 1050))
WINDOWS = ((360, 364, 710), (354, 368, 670), (370, 353, 738), (360, 378, 645))


def read_config(config):
    manifest = Path(config).expanduser().resolve()
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    root = (manifest.parent / Path(data.get("asset_root", ".")).expanduser()).resolve()

    def resolve(v):
        return (root / Path(v).expanduser()).resolve()

    for key in ("scene_npz", "subject", "landmarks", "gnm_model", "mesh_tflite"):
        if data.get(key):
            data[key] = resolve(data[key])
    for key in ("dynamic_raw", "held_raw"):
        if data.get(key):
            items = data[key]
            data[key] = [resolve(v) for v in items] if isinstance(items, list) else resolve(items)
    data.setdefault("segments", SEGMENTS)
    return data


def segments(data):
    rows = data.get("segments", SEGMENTS)
    if (
        len(rows) != 5
        or rows[0][0] != 0
        or any(
            type(a) is not int or type(b) is not int or b - a < 4 or (i and rows[i - 1][1] != a)
            for i, (a, b) in enumerate(rows)
        )
    ):
        raise ValueError("Expected five contiguous [start,stop) ranges of at least four frames")
    return rows


def frames(path, expected: int, *, held=False):
    if path.suffix.lower() == ".npy":
        data = np.load(path, "r", allow_pickle=False)
        if data.dtype != np.uint8 or data.shape != (expected, 720, 720, 3):
            raise ValueError(f"Expected {expected} frames of uint8 RGB 720x720 at {path}")
        return data
    import cv2

    from .framing import registration_frame

    source = cv2.VideoCapture(str(path))
    try:
        rgb = np.empty((expected, 720, 720, 3), dtype=np.uint8)
        for i in range(expected):
            ok, frame = source.read()
            if not ok or (not held and frame.shape != (720, 720, 3)):
                raise ValueError(f"Missing or invalid RGB frame {i} at {path}")
            if held:
                frame = registration_frame(frame)
            rgb[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if source.grab():
            raise ValueError(f"More than {expected} frames at {path}")
        return rgb
    finally:
        source.release()


def samples(count: int) -> np.ndarray:
    if count < 1:
        raise ValueError("Expected at least one frame")
    return np.unique(np.r_[0:count:3, count - 1])


class Landmarks:
    """Four LiteRT evaluations per frame. Each thread owns one interpreter."""

    def __init__(self, model):
        self.local = local()
        self.path = model

    def runner(self):
        if not hasattr(self.local, "run"):
            from ai_edge_litert.interpreter import Interpreter

            model = Interpreter(model_path=str(self.path), num_threads=1)
            model.allocate_tensors()
            (inp,) = model.get_input_details()
            (out,) = [v for v in model.get_output_details() if np.prod(v["shape"]) == 478 * 3]
            if tuple(inp["shape"]) != (1, 256, 256, 3) or inp["dtype"] != np.float32:
                raise ValueError("Expected a float32 256x256 face landmark detector")
            self.local.run = model, inp["index"], out["index"]
        return self.local.run

    def project(self, rgb, x, y, side, *, fixed=False):
        import cv2

        model, source, output = self.runner()
        scale = side / 256
        A = np.array([[scale, 0, x - side / 2], [0, scale, y - side / 2]])
        crop = cv2.warpAffine(
            rgb, A, (256, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )
        model.set_tensor(source, crop[None].astype("f") / 255)
        model.invoke()
        pts = model.get_tensor(output).reshape(478, 3)[:, :2]
        if fixed:
            return (pts - 128) * scale + [x, y]
        return pts * side / 256 + [x - side / 2, y - side / 2]

    def detect(self, rgb, box=None):
        if box is None:
            pts = np.stack([self.project(rgb, x, y, d, fixed=True) for x, y, d in WINDOWS])
            return np.median(pts, 0), np.std(pts, 0).mean(-1)
        x, y, side = box
        pts = self.project(rgb, x, y, side)
        lo, hi = np.percentile(pts[:468], [0.5, 99.5], axis=0)
        x, y = 0.55 * (lo + hi) * 0.5 + 0.45 * np.array([x, y])
        side = 0.42 * side + 0.58 * np.clip((hi - lo).max() * 1.52, 0.79 * side, 1.24 * side)
        batch = np.stack(
            [
                self.project(rgb, x + dx, y + dy, side * mult)
                for dx, dy, mult in ((0, 0, 1.0), (5, -4, 0.96), (-7, 6, 1.045))
            ]
        )
        return batch.mean(0), np.std(batch, 0).mean(-1)


def detect(data, out, workers=4):
    import cv2

    cv2.setNumThreads(1)
    detector = Landmarks(data["mesh_tflite"])
    rows = segments(data)
    source = data["dynamic_raw"]
    held = data["held_raw"]
    boxes = data.get("boxes", (None,) * len(rows) if data.get("full_head") else BOXES)
    if len(held) != 4 or len(boxes) != 5 or (isinstance(source, list) and len(source) != 5):
        raise ValueError("Expected five dynamic takes and four held clips")
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def extract(images, box=None):
            found = pool.map(partial(detector.detect, box=box), images)
            xy, sd = (np.stack(x).astype("f") for x in zip(*found, strict=True))
            if not np.isfinite(xy).all() or not np.isfinite(sd).all():
                raise ValueError("Nonfinite performance landmarks")
            return xy, sd

        for k, filename in enumerate(held, 1):
            f = samples(240)
            images = frames(filename, 240, held=True)[f]
            np.save(out / f"raw{k}.npy", images)
            xy, sd = extract(images)
            np.savez(out / f"tracked{k}.npz", xy=xy, sd=sd, f=f)
            print("held", k, len(f), flush=True)
        table = None if isinstance(source, list) else frames(source, rows[-1][1])
        result = []
        for i, (a, b) in enumerate(rows):
            images = frames(source[i], b - a) if table is None else table[a:b]
            result.append(extract(images, boxes[i]))
            print("dynamic", i + 1, len(images), flush=True)
        xy, sd = (np.concatenate(x) for x in zip(*result, strict=True))
        np.savez(out / "features.npz", xy=xy, sd=sd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument(
        "--only", choices=["all", "detect", "colmap", "solve", "dynamic", "held"], default="all"
    )
    parser.add_argument("--dense", action="store_true", help="Register all sweeps with the orbits on the GPU")
    parser.add_argument("--features", action="store_true",
                        help="With --dense, match between the clips with DINOv2 features too (needs timm)")
    args = parser.parse_args(argv)
    data = read_config(args.config)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.only in ("detect", "all"):
        detect(data, out, args.workers)
    if args.only in ("colmap", "all"):
        from .tracking_sfm import reconstruct, reconstruct_dense

        if args.dense:
            reconstruct_dense(out, features=args.features)
        else:
            for k in range(1, 4):
                reconstruct(out, k, args.workers)
    if args.only in ("solve", "all", "dynamic", "held"):
        from .tracking_solve import solve

        solve(data, out, args.device, args.workers, args.only)


if __name__ == "__main__":
    main()
