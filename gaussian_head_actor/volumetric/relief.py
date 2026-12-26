"""Smooth, optically observed 3D skin residual. Projective data never enter playback."""

import numpy as np
import torch


class Relief:
    @torch.no_grad()
    def __init__(self, A, path):
        with np.load(path, allow_pickle=False) as q:
            for k in ["ids", "landmarks"]:
                j = q[k]
                if (
                    j.ndim != 1
                    or not j.size
                    or j.dtype.kind != "i"
                    or j.min() < 0
                    or j.max() >= len(A.x)
                    or len(np.unique(j)) != len(j)
                ):
                    raise ValueError(k)
                setattr(
                    self, k, torch.as_tensor(j, dtype=torch.long, device=A.x.device)
                )
            n = len(self.ids)
            m = len(self.landmarks)
            for k, shape in {
                "center": (m, 3),
                "P": (m * 3, 8),
                "H": (720, 28),
                "basis": (28, n),
                "gate": (n,),
            }.items():
                if (
                    q[k].shape != shape
                    or q[k].dtype != np.float32
                    or not np.isfinite(q[k]).all()
                ):
                    raise ValueError(k)
                setattr(self, k, A.x.new_tensor(q[k]))
            self.scale = float(q["scale"])
            if (
                not 0.5 <= self.scale <= 2.0
                or not torch.all(A.part[self.ids] == 0)
                or not torch.all(A.part[self.landmarks] == 0)
            ):
                raise ValueError("skin required")
        self.tilt = A.x.new_tensor([2.5, 4.0])
        self.one = A.x.new_ones(1)

    def latent(self, x, W):
        d = (x[self.landmarks] - self.center).flatten()
        q = d @ self.P
        q = q * self.scale * torch.rsqrt(1.0 + q.square().sum() / 18.0)
        cam = -(W[:3, :3].T @ W[:3, 3])
        view = cam * torch.rsqrt(cam.square().sum().clamp_min(1.0e-6))
        v = view[:2] * self.tilt
        v = v * torch.rsqrt(1.0 + v.square().sum() / 3.0)
        h = d.square().mean().view(1)
        active = h / (0.18 + h)
        t = torch.cat([self.one, active, v, q])
        t = t * torch.rsqrt(t.square().sum())
        poly = (t[:, None] * t[None, :]).flatten()
        tri = (poly[:, None] * t[None, :4]).flatten()
        return torch.cat([poly, tri]) @ self.H * 3.0, active

    def delta(self, x, W):
        z, _h = self.latent(x, W)
        return (18.0 / 255.0) * self.gate * torch.tanh((z @ self.basis) / 18.0)

    def apply(self, x, W, c):
        dc = self.delta(x, W)
        return c.index_copy(0, self.ids, (c[self.ids] + dc[:, None]).clamp(0.0, 2.0))
