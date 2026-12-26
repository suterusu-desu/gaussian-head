"""Sparse compositing weights for selected full-resolution pixels."""

from __future__ import annotations

import math

import torch


class Transport:
    """Map gsplat intersections into a requested local, ordered Gaussian basis."""

    def __init__(self, A, ids):
        dev = A.x.device
        n = len(A.x)
        if (
            ids.dtype != torch.long
            or ids.ndim != 1
            or ids.device != dev
            or len(ids) == 0
            or int(ids.min()) < 0
            or int(ids.max()) >= n
            or len(ids.unique()) != len(ids)
        ):
            raise ValueError("Expected distinct Gaussian indices on the field device")
        self.local = torch.full((n,), -1, device=dev, dtype=torch.int32)
        self.local[ids] = torch.arange(len(ids), device=dev, dtype=torch.int32)
        if dev.type == "cuda":
            from ..volumetric.accel.device import Program

            i, f = torch.int32, torch.float32
            self.program = Program(dev, "transport")
            self.record = self.program.bind("exposure", i, i, i, i, f, f, f, i, i, f, i)
        elif dev.type != "cpu":
            raise ValueError("Expected a CPU reference field or CUDA field")

    @torch.no_grad()
    def __call__(self, meta, xy):
        """Return input row, local Gaussian index, visible weight and per-row count."""
        dev = self.local.device
        if xy.ndim != 2 or xy.shape[1] != 2 or xy.device != dev or xy.dtype not in (torch.long, torch.int32):
            raise ValueError("Expected device-aligned integer pixel coordinates [N,2]")
        xy = xy.int().contiguous()
        offsets = meta["isect_offsets"].contiguous()
        hits = meta["flatten_ids"].contiguous()
        u, c, o = [meta[key].contiguous() for key in ("means2d", "conics", "opacities")]
        n = len(self.local)
        if (
            offsets.ndim != 3
            or len(offsets) != 1
            or u.shape != (1, n, 2)
            or c.shape != (1, n, 3)
            or o.numel() != n
            or hits.ndim != 1
        ):
            raise ValueError("Expected unpacked, single-camera gsplat intersections")
        step = int(meta["tile_size"])
        width = offsets.shape[2]
        if step <= 0 or not offsets.numel():
            raise ValueError("Invalid tile geometry")
        if not len(xy) or not len(hits):
            empty = xy.new_empty((0,), dtype=torch.long)
            return empty, empty, u.new_empty(0), xy.new_zeros(len(xy))
        if dev.type == "cpu":
            return _reference(self.local, xy, offsets, hits, u, c, o, step)
        for limit in (64, 256, 1024, 4096):
            if len(xy) * limit > 2**31 - 1:
                raise ValueError("Oversized optical trace")
            count = xy.new_empty(len(xy))
            idx = xy.new_empty((len(xy), limit))
            alpha = u.new_zeros((len(xy), limit))
            params = xy.new_tensor([offsets.numel(), width, step, len(hits), limit, n])
            self.record(len(xy), xy, params, offsets, hits, u, c, o, self.local, idx, alpha, count)
            low, high = torch.aminmax(count)
            if int(low) < 0:
                raise ValueError("Invalid ray or gsplat tile index")
            if int(high) <= limit:
                row, col = torch.nonzero(alpha > 0, as_tuple=True)
                if len(row) != int(count.sum()):
                    raise RuntimeError("Incomplete optical trace")
                return row, idx[row, col].long(), alpha[row, col], count
        raise ValueError("Optical trace exceeds 4096 points per ray")


def _reference(local, xy, offsets, hits, u, c, o, step):
    """Scalar reference for CPU tests and small diagnostic crops."""
    height, width = offsets.shape[1:]
    ranges = offsets.flatten().tolist() + [len(hits)]
    rows = []
    indices = []
    weights = []
    counts = xy.new_zeros(len(xy))
    for row, (px, py) in enumerate(xy.tolist()):
        if not 0 <= px < width * step or not 0 <= py < height * step:
            raise ValueError("Invalid ray")
        cell = py // step * width + px // step
        lo, hi = ranges[cell : cell + 2]
        if not 0 <= lo <= hi <= len(hits):
            raise ValueError("Invalid tile range")
        transmission = 1.0
        for i in hits[lo:hi].tolist():
            if not 0 <= i < len(local):
                raise ValueError("Invalid Gaussian index")
            dx, dy = (u[0, i] - u.new_tensor([px + 0.5, py + 0.5])).tolist()
            xx, xy_c, yy = c[0, i].tolist()
            sigma = 0.5 * (xx * dx * dx + yy * dy * dy) + xy_c * dx * dy
            if sigma < 0:
                continue
            alpha = min(0.999, float(o.flatten()[i]) * math.exp(-sigma))
            if alpha < 1.0 / 255:
                continue
            t = transmission * (1.0 - alpha)
            if t <= 1e-4:
                break
            if local[i] >= 0:
                rows.append(row)
                indices.append(int(local[i]))
                weights.append(transmission * alpha)
                counts[row] += 1
            transmission = t
    return (
        torch.tensor(rows, dtype=torch.long),
        torch.tensor(indices, dtype=torch.long),
        u.new_tensor(weights),
        counts,
    )
