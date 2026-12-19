"""Native portrait exposures for detail learning with the registered cameras."""

from __future__ import annotations

import numpy as np
import torch

from ...raw.framing import PORTRAIT_FROM_PROXY
from .backing import plate_color
from .losses import percept, radius_loss


class Portraits:
    """Only training observations, addressed by their original video indices.

    The square proxy remains the coordinate system for flow, aperture and
    landmark constraints. This path draws the *same field* on the calibrated
    portrait sensor to learn finer detail. No padded columns or upscaling.
    """

    def __init__(self, seq, device):
        self.frames = {}
        if not seq.portraits:
            return
        self.lift = torch.tensor(PORTRAIT_FROM_PROXY, device=device, dtype=torch.float32)
        for i in np.flatnonzero(~seq.check):
            take = seq.kind[i]
            if take in seq.portraits:
                image = seq.portraits[take][seq.row[i]]
                self.frames[int(i)] = (image, torch.as_tensor(plate_color(image), device=device))

    def __contains__(self, index):
        return int(index) in self.frames

    def draw(self, i, net, field, W, K):
        """Return prediction and original on the photographed pale backing."""
        image, plate = self.frames[int(i)]
        target = torch.as_tensor(image, device=K.device).to(K.dtype) / 255.0
        native = self.lift @ K
        height, width = image.shape[:2]
        rgb, alpha = net.raster(field, W, native, (width, height))[:2]
        return rgb + (1.0 - alpha) * (plate - net.A.bg), target

    def detail(self, i, net, field, W, K):
        prediction, target = self.draw(i, net, field, W, K)
        return percept(prediction, target) + 2.5 * radius_loss(prediction, target)
