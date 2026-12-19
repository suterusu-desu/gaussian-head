"""Split guards, multiview capture sequences, and photometric/temporal training datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..raster import T
from .losses import bbox, percept, radius_loss

DEFAULT_NEUTRAL_CHECK = (242, 262, 282, 311, 329, 357, 31, 50, 94, 126, 168, 190)
DEFAULT_SEGMENTS = ((0, 192), (192, 432), (432, 672), (672, 912), (912, 1152))
DEFAULT_BLOCKS = (
    ((21, 33), (118, 135), (146, 154)),
    ((48, 64), (103, 108), (185, 200)),
    ((24, 41), (94, 110), (161, 173)),
    ((2, 13), (111, 124), (175, 189)),
    ((24, 35), (98, 113), (149, 158), (193, 207)),
)


@dataclass
class SplitSpec:
    """Strict train/validation separation for neutral orbits, dynamic takes, and stereo holds."""

    neutral_count: int = 361
    neutral_check: tuple[int, ...] = DEFAULT_NEUTRAL_CHECK
    segments: tuple[tuple[int, int], ...] = DEFAULT_SEGMENTS
    blocks: tuple[tuple[tuple[int, int], ...], ...] = DEFAULT_BLOCKS

    def dyn_check(self) -> np.ndarray:
        if not self.segments or len(self.segments) != len(self.blocks):
            raise ValueError("Each dynamic segment needs an explicit regression block list")
        previous = 0
        for start, end in self.segments:
            if start != previous or end <= start:
                raise ValueError("Expected positive contiguous segments starting at zero")
            previous = end
        total = self.segments[-1][1]
        mask = np.zeros(total, dtype=bool)
        for (start, end), blks in zip(self.segments, self.blocks):
            for a, b in blks:
                if not 0 <= a < b <= end - start:
                    raise ValueError("Regression block outside its clip")
                mask[start + a : start + b] = True
        return mask

    def neutral_train(self) -> np.ndarray:
        ids = np.asarray(self.neutral_check)
        if (self.neutral_count < 1 or len(np.unique(ids)) != len(ids)
                or np.any(ids < 0) or np.any(ids >= self.neutral_count)):
            raise ValueError("Invalid or duplicate neutral regression indices")
        return np.setdiff1d(np.arange(self.neutral_count), ids)

    @staticmethod
    def stereo_train(valid: np.ndarray) -> np.ndarray:
        return np.delete(valid, np.arange(3, len(valid), 8))

    @staticmethod
    def stereo_check(valid: np.ndarray) -> np.ndarray:
        return valid[3::8]


@dataclass
class CaptureDatasetPaths:
    """External directory layout for a calibrated multiview + dynamic capture dataset."""

    training_frames: Path
    scene_npz: Path
    aligned_npz: Path
    features_npz: Path
    glr_landmarks_npz: Path
    measure_dir: Path
    tracks_dir: Path
    motion_dir: Path
    held_mattes: list[Path] = field(default_factory=list)
    held_fits: list[Path] = field(default_factory=list)
    split: SplitSpec = field(default_factory=SplitSpec)
    held_portraits: list[Path | None] = field(default_factory=list)


def read_motion(path: Path, dyn_size: int) -> np.ndarray:
    """Load forward flow and confidence, tolerating one unused terminal slot."""
    return read_flow_grids(path, dyn_size - 1, terminal_slot=True)


def read_flow_grids(path: Path, count: int, *, terminal_slot: bool = False) -> np.ndarray:
    """Read a finite [dx, dy, confidence] grid per observation or transition."""
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if (data.ndim != 4 or len(data) not in (count, count + int(terminal_slot))
            or data.shape[1:3] != (180, 180) or data.shape[3] < 3
            or not np.issubdtype(data.dtype, np.floating)):
        raise ValueError(f"Expected {count} flow and confidence grids at 180 x 180")
    flow = data[:count, ..., :3]
    for start in range(0, len(flow), 64):
        block = np.asarray(flow[start:start + 64], dtype=np.float32)
        if not np.isfinite(block).all() or (block[..., 2] < 0).any() or (block[..., 2] > 1).any():
            raise ValueError("Expected finite motion and confidence in [0, 1]")
    return flow


def load_portraits(paths, held):
    """Keep native photographs indexed by their original take and frame."""
    if not paths:
        return {}
    result = {}
    for k, (path, proxy) in enumerate(zip(paths, held, strict=True), 1):
        if path is None:
            continue
        photo = np.load(path, mmap_mode="c", allow_pickle=False)
        if photo.shape != (len(proxy), 960, 720, 3) or photo.dtype != np.uint8:
            raise ValueError("Expected a full 720 by 960 RGB8 portrait for each held proxy")
        result[k] = photo
    return result


class CaptureSequence:
    """Unified camera, landmark, observation, and frame table for dynamic, held, and neutral views."""

    def __init__(self, paths: CaptureDatasetPaths):
        self.paths = paths
        self.split = paths.split
        self.source = np.load(paths.training_frames, "r")
        self.held = [None] + [np.load(p, "r") for p in paths.held_mattes]
        self.portraits = load_portraits(paths.held_portraits, self.held[1:])
        self.scene = np.load(paths.scene_npz)
        self.raw = np.load(paths.aligned_npz)
        self.glr = np.load(paths.glr_landmarks_npz)
        self.pts = self.glr["landmark_indices"].astype(int)

        meas_names = ["observations"] + [f"held{i}" for i in range(1, len(paths.held_mattes) + 1)]
        self.meas = [dict(np.load(paths.measure_dir / f"{s}.npz")) for s in meas_names]
        m = self.meas
        self.dyn_size = self.split.segments[-1][1]
        if len(m[0]["camera"]) != self.dyn_size:
            raise ValueError("Dynamic registration count disagrees with the capture split")
        for obs, images in zip(m[1:], self.held[1:], strict=True):
            ids = obs["index"]
            if (ids.shape != (len(obs["camera"]),) or not np.issubdtype(ids.dtype, np.integer)
                    or np.any((ids < 0) | (ids >= len(images))) or len(np.unique(ids)) != len(ids)):
                raise ValueError("Invalid or repeated held view index")
        self.size = sum(len(t["camera"]) for t in m)
        self.ranges = list(self.split.segments)
        self.fits = [None] + [dict(np.load(p)) for p in paths.held_fits]
        self.kind = np.repeat(np.arange(len(m)), [len(t["camera"]) for t in m])
        self.row = np.concatenate([np.arange(self.dyn_size)] + [t["index"] for t in m[1:]])
        self.wpi = np.concatenate([t["camera"] for t in m])
        self.kpi = np.concatenate([np.tile(t["K"][None], (len(t["camera"]), 1, 1)) for t in m])
        self.observed = {
            k: np.concatenate([t[k] for t in m])
            for k in (
                "eye_xy", "eye_closed", "eye_gap", "eye_span", "eye_conf",
                "iris_xy", "iris_conf", "glint_xy", "glint_conf",
                "lip_xy", "lip_gap", "lip_conf", "lip_closed", "check",
            )
        }
        self.check = self.observed["check"]
        if not np.array_equal(self.check[: self.dyn_size], self.split.dyn_check()):
            raise ValueError("Dynamic observation labels disagree with regression split")
        if not np.allclose(self.wpi[: self.dyn_size], self.raw["W"]):
            raise ValueError("Dynamic observation cameras differ from registration")

        self.group = np.zeros(self.size, dtype=int)
        self.xy = np.zeros((self.size, len(self.pts), 2), "f")
        self.sigma = np.zeros_like(self.xy[:, :, 0])
        start = self.dyn_size
        self.xy[:start] = self.glr["dyn_xy"]
        self.sigma[:start] = self.glr["dyn_sig"]
        self.hints = [np.load(paths.features_npz)["xy"]]
        for j, t in enumerate(m[1:], 1):
            stop = start + len(t["index"])
            sel = t["index"].astype(int)
            if not np.allclose(self.fits[j]["W"][sel], self.wpi[start:stop]):
                raise ValueError(f"Held observation cameras differ from fit {j}")
            self.ranges.append((start, stop))
            self.xy[start:stop] = self.glr[f"stereo{j}_xy"][sel]
            self.sigma[start:stop] = self.glr[f"stereo{j}_sig"][sel]
            self.hints.append(t["hints"])
            start = stop
        self.hints = np.concatenate(self.hints)
        for a, (st, sp) in enumerate(self.ranges):
            self.group[st:sp] = a + 1

    def image(self, i: int) -> np.ndarray:
        if i >= self.size:
            return self.source[self.dyn_size + (i - self.size)]
        if i < self.dyn_size:
            return self.source[i]
        return self.held[self.kind[i]][self.row[i]]

    def training(self, k: int) -> np.ndarray:
        a, b = self.ranges[k - 1]
        return np.flatnonzero(~self.check[a:b]) + a

    def data(self, tracks_npz: str | Path):
        p = Path(tracks_npz)
        if p.is_file():
            a = np.load(p)
            return a["e"], a["g"]
        a = np.load(self.paths.tracks_dir / str(tracks_npz) / "tracks.npz")
        return a["e"], a["g"]

    def cameras(self, tracks_npz: str | Path | None = None):
        if tracks_npz is None:
            return self.wpi, self.kpi
        p = Path(tracks_npz)
        path = p if p.is_file() else (self.paths.tracks_dir / str(tracks_npz) / "tracks.npz")
        a = np.load(path)
        return a["W"], a["K"]


class TrainingSamples:
    """Resident GPU observation bank + temporal flow and projected contact losses."""

    def __init__(self, S: CaptureSequence, driver: str | Path, dev: str | torch.device = "cuda"):
        self.S = S
        self.dev = torch.device(dev)
        self.neutral_count = S.split.neutral_count
        self.neutral = S.split.neutral_train() + S.size
        self.count = S.size + self.neutral_count
        e, g = S.data(driver)
        W, K = S.cameras(driver)
        self.e = T(np.vstack([e, np.zeros((self.neutral_count, 383), "f")]), device=self.dev)
        self.g = T(np.vstack([g, np.zeros((self.neutral_count, 2), "f")]), device=self.dev)
        self.W = T(np.vstack([W, S.scene["W"]]), device=self.dev)
        self.K = T(np.vstack([K, S.scene["K"]]), device=self.dev)

        support = S.observed
        self.box: list[list[tuple[slice, slice]]] = []
        for i, p in enumerate(S.hints):
            wide = np.linalg.norm(p[33] - p[263])
            px = np.clip(wide / 206.0, 0.65, 2.4)
            eyes = np.nan_to_num(support["eye_xy"][i].reshape(-1, 2))
            mouth = np.nan_to_num(support["lip_xy"][i].reshape(-1, 2))
            box1 = bbox(eyes, 26 * px, 34 * px)
            box2 = bbox(mouth, 55 * px, 52 * px)
            box3 = bbox(p[[4, 10, 152, 33, 263, 234, 454]], 8, 4)
            self.box.append([box1, box2, box3])

        self.images = torch.empty((self.count, 720, 720, 3), dtype=torch.uint8, device=self.dev)
        for j in range(0, self.count, 64):
            pics = np.stack([self.S.image(i) for i in range(j, min(self.count, j + 64))])
            self.images[j : j + len(pics)].copy_(torch.from_numpy(pics))

        self.observed = support
        timing_path = S.paths.motion_dir / "timing.npy"
        self.dis = None
        if timing_path.is_file():
            self.dis = T(read_motion(timing_path, S.dyn_size).astype("f"), device=self.dev)
        coords = torch.arange(2, 720, 4, dtype=torch.float32, device=self.dev)
        self.xx = torch.stack(torch.meshgrid(coords, coords, indexing="xy"), dim=-1)

        self.ids = []
        for k, (a, b) in enumerate(S.ranges):
            allowed = [i for i in range(a, b - 5) if not S.check[i : i + 6].any()] if k < 5 else S.training(k + 1)
            self.ids.append(np.asarray(allowed))

        y, x = torch.meshgrid(torch.arange(720, device=self.dev), torch.arange(720, device=self.dev), indexing="ij")
        self.yx = torch.stack([x, y], -1).float()
        self.eye = T(support["eye_xy"], device=self.dev)
        self.seal = T(support["eye_closed"], device=self.dev)
        self.tooth = T(support["lip_closed"], device=self.dev)
        self.lips = T(support["lip_xy"], device=self.dev)
        self.eyes_ok = T(support["eye_conf"], device=self.dev)
        if S.size > S.dyn_size:
            # Only the first held set is the calibrated closed-lid witness.
            first_held_end = S.ranges[len(S.split.segments)][1]
            self.seal[S.dyn_size:first_held_end] = 1.0

    def sample(self, rng: np.random.Generator) -> list[int]:
        k = int(rng.choice(10, p=[0.046, 0.067, 0.043, 0.043, 0.126, 0.154, 0.152, 0.143, 0.136, 0.09]))
        if k == 9:
            return [int(rng.choice(self.neutral))]
        ids = self.ids[k]
        if k < 5:
            if rng.random() < 0.38:
                m = self.observed
                choices = rng.choice(ids, 6)
                top = -1.0
                start = int(choices[0])
                for i in choices:
                    measure = np.max(np.abs(np.diff(m["eye_gap"][i : i + 6], axis=0))) * 2.5 + np.max(
                        np.abs(np.diff(m["lip_gap"][i : i + 6], axis=0))
                    )
                    if measure > top:
                        start = int(i)
                        top = float(measure)
            else:
                start = int(rng.choice(ids))
            return list(range(start, start + int(rng.integers(4, 7))))
        return [int(rng.choice(ids))]

    def target(self, i: int) -> torch.Tensor:
        return self.images[i].float() / 255.0

    def timing(self, i: int, last: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.dis is None:
            return y.new_zeros(())
        f = self.dis[i - 1]
        uv = (self.xx + f[:, :, :2]) * 2.0 / 719.0 - 1.0
        projected = F.grid_sample(y.permute(2, 0, 1)[None], uv[None], mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
        residual = projected - last[2::4, 2::4]
        confidence = f[:, :, 2]
        return (confidence * torch.sqrt(residual.square() + 0.00001).mean(2)).mean()

    def contact(self, i: int, p: torch.Tensor) -> torch.Tensor:
        if i >= self.S.size:
            return p.new_zeros(())
        center = self.eye[i].mean((1, 2))
        size = (self.eye[i, :, 0, -1, 0] - self.eye[i, :, 0, 0, 0]).abs().clamp_min(18.0)
        v = self.yx[2::4, 2::4, None] - center[None, None]
        dist = v.abs() / size[None, None, :, None]
        wd = (dist[:, :, :, 0] < 0.55) & (dist[:, :, :, 1] < 0.26)
        denom = wd.sum((0, 1)).clamp_min(1)
        eyes = ((wd * p[2::4, 2::4, 0:1]).sum((0, 1)) / denom * self.seal[i]).sum()
        center2 = self.lips[i].mean((0, 1))
        size2 = (self.lips[i, 0, -1, 0] - self.lips[i, 0, 0, 0]).abs().clamp_min(18.0)
        df = (self.yx[2::4, 2::4] - center2[None, None]).abs() / size2
        mask = (df[:, :, 0] < 0.69) & (df[:, :, 1] < 0.13)
        inside = p[2::4, 2::4, 6:10].sum(-1)
        oral = (mask * inside).sum() / mask.sum().clamp_min(1) * self.tooth[i]
        return 0.16 * eyes + 0.09 * oral

    def objective(self, i: int, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        target = self.target(i)
        if i >= self.S.size:
            return percept(y, target)
        eye, lip, whole = self.box[i]
        l1 = percept(y[eye], target[eye])
        l2 = percept(y[lip], target[lip])
        l3 = percept(y[whole], target[whole])
        high = radius_loss(y[whole], target[whole])
        return 0.34 * l1 + 0.34 * l2 + 0.32 * l3 + 0.73 * high + self.contact(i, p)

    def args(self, i: int):
        return self.e[i], self.g[i], self.W[i], self.K[i]

    def verify(self, i: int) -> None:
        if i < 0 or (self.S.check[i] if i < self.S.size else i not in self.neutral):
            raise ValueError(f"Non-training observation {i} requested during training")


class FineTrainingSamples(TrainingSamples):
    """Refined training bank with brow/chin focus ROIs and backward material velocity continuity."""

    def __init__(self, S: CaptureSequence, driver: str | Path, dev: str | torch.device = "cuda"):
        super().__init__(S, driver, dev=dev)
        self.special = []
        for p in S.hints:
            chin = bbox(p[[17, 152, 172, 397, 14, 61, 291]], 7, 17)
            brow = bbox(p[[10, 70, 300, 9, 105, 334]], 6, 17)
            self.special.append((brow, chin))

    def sample(self, rng: np.random.Generator) -> list[int]:
        r = rng.random()
        if r < 0.095:
            return [int(rng.choice(self.neutral))]
        if r < 0.265:
            j = int(rng.choice([0, 1, 2, 3, 4]))
            t = int(rng.choice(self.ids[j]))
            return list(range(t, t + 4))
        return super().sample(rng)

    def objective(self, i: int, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        z = self.target(i)
        if i >= self.S.size:
            return percept(y, z) + 2.0 * radius_loss(y, z)
        eye, lip, whole = self.box[i]
        brow, chin = self.special[i]
        loss = y.new_zeros(())
        for b, w in zip([eye, lip, whole, brow, chin], [0.305, 0.325, 0.245, 0.065, 0.060]):
            loss = loss + w * (percept(y[b], z[b]) + 2.15 * radius_loss(y[b], z[b]))
        return loss + 1.15 * self.contact(i, p)

    def continuity(self, i: int, prior: torch.Tensor, y: torch.Tensor, reverse: torch.Tensor) -> torch.Tensor:
        if self.dis is None:
            return y.new_zeros(())
        f = self.dis[i - 1]
        uv = (self.xx + f[:, :, :2]) * 2.0 / 719.0 - 1.0
        z = F.grid_sample(reverse.permute(2, 0, 1)[None], uv[None], align_corners=True)[0].permute(1, 2, 0)
        trust = f[:, :, 2] * z[:, :, 2].detach()
        err = ((z[:, :, :2] + f[:, :, :2]).square().sum(2) + 0.0625).sqrt()
        consistency = (trust * err / (1.0 + 0.1 * err)).mean()
        return 0.29 * self.timing(i, prior, y) + 0.0032 * consistency
