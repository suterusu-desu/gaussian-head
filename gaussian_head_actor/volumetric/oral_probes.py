# SPDX-License-Identifier: MIT
"""Keep blink-driven cheek displacements out of the oral response network.

The learned mouth driver sees a small set of 3D cheek landmarks in addition
to jaw controls. Some also carry blink blendshapes. Recompute only those
landmarks in the same expression with open lids. This leaves the face,
the physical GNM vertices, and the other three response networks intact.
The fixed-size signal travels with the pose, so a stored or out-of-order
frame never depends on the previous expression.
"""

from __future__ import annotations

import numpy as np
import torch


class OralProbes:
    def __init__(self, net, width):
        rig = net.A.r
        points = net.control_pts[3]
        indices = points.detach().cpu().numpy()
        affected = np.linalg.norm(rig.B_exp_np[:200, indices], axis=(0, 2)) > 1e-9
        self.vertices = indices[affected]
        self.width = width
        # Only rigid head vertices use the simple linear contraction. A
        # joint-animated or sliding vertex would need a different evaluator.
        if not np.allclose(rig.W_lbs_np[:2, self.vertices].sum(0), 1.0):
            raise ValueError("Oral probes must be head-bound")
        for lids in rig.eyelid_keepabove.values():
            if np.intersect1d(self.vertices, lids.detach().cpu().numpy()).size:
                raise ValueError("A sliding eyelid cannot be an oral probe")
        self.rest = rig.V_rest_np[self.vertices].copy()
        self.basis = np.ascontiguousarray(rig.B_exp_np[:, self.vertices])
        offsets = np.flatnonzero(affected)[:, None] * 3 + np.arange(3)
        self.offsets = torch.as_tensor(offsets.ravel(), dtype=torch.long, device=points.device)
        self.size = 1 + self.offsets.numel()

    def encode(self, pose, upper):
        if pose.shape != (self.width,):
            raise ValueError("Unexpected oral control width")
        out = np.zeros(self.width + self.size, dtype="f")
        out[:self.width] = pose
        if upper is not None:
            reference = pose[:383].copy()
            reference[:200] = upper
            xyz = self.rest + np.einsum("i,inj->nj", reference, self.basis)
            out[self.width:-1] = (xyz - self.rest).ravel()
            out[-1] = 1.0
        return out

    def load(self, pose, dest):
        """Called after splitting off the optional six laugh gains."""
        if pose.shape == (self.width + self.size,):
            extra = pose[self.width:]
            if not np.isfinite(extra).all() or extra[-1] not in (0.0, 1.0):
                raise ValueError("Invalid oral probe signal")
            dest[:] = extra
            return pose[:self.width]
        dest.fill(0.0)
        return pose

    def apply(self, xyz):
        values = torch.where(self.signal[-1] > 0.5, self.signal[:-1], xyz[self.offsets])
        return xyz.index_copy(0, self.offsets, values)
