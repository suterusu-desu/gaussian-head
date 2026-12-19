"""Geometry-preserving registration of full-head held studies."""

from __future__ import annotations

import numpy as np

# Pixel edges. The registration image has 90 extra columns at each side.
PORTRAIT_FROM_PROXY = ((4.0 / 3, 0.0, -120.0), (0.0, 4.0 / 3, 0.0), (0.0, 0.0, 1.0))


def registration_frame(frame: np.ndarray) -> np.ndarray:
    """Keep the complete exposure on the square fitting sensor.

    The portrait plate remains available at its original resolution. The
    registration grid has uniform scale on both axes. Its extra columns are
    sampled from the neutral studio margin, never from foreground pixels.
    """
    import cv2

    if frame.dtype != np.uint8:
        raise ValueError("Expected uint8 pixels")
    if frame.shape == (720, 720, 3):
        return frame
    if frame.shape != (960, 720, 3):
        raise ValueError("Expected a 720x720 or 720x960 held exposure")
    border = np.concatenate((frame[:, :2], frame[:, -2:]), axis=1)
    plate = np.rint(np.median(border, axis=(0, 1)))
    if plate.min() < 125 or np.ptp(plate) > 27:
        raise ValueError("Expected a light neutral margin around the portrait")
    result = np.empty((720, 720, 3), np.uint8)
    result[:] = plate
    result[:, 90:-90] = cv2.resize(frame, (540, 720), interpolation=cv2.INTER_AREA)
    return result


def sensor_intrinsics(K: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Lift the square proxy's pinhole to the original raster (pixel edges)."""
    if shape == (720, 720):
        return K.copy()
    if shape != (960, 720):
        raise ValueError("Invalid held plate dimensions")
    return np.asarray(PORTRAIT_FROM_PROXY, dtype=np.result_type(K, np.float32)) @ K
