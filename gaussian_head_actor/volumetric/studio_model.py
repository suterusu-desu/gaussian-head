"""One CUDA thread and one pending request keep dragging and scrubbing responsive."""

from __future__ import annotations

import time
import traceback
from threading import Condition

import numpy as np
import torch
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .raster import inspection_zoom, make_stage_cam
from .stage import VolumetricStage
from .studio_tracks import difference


def image(a):
    h, w = a.shape[:2]
    # Own the memory before the next render reuses the pinned readback buffer.
    rgb = np.ascontiguousarray(a)
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class Renderer(QThread):
    result = Signal(object)
    ready = Signal(object)
    error = Signal(str)

    def __init__(self, settings):
        super().__init__()
        self.params = settings
        self.pending = None
        self.mon = Condition()
        self.done = False

    def submit(self, request):
        with self.mon:
            self.pending = request
            self.mon.notify()

    def stop(self):
        with self.mon:
            self.done = True
            self.mon.notify()

    def next(self):
        with self.mon:
            while self.pending is None and not self.done:
                self.mon.wait()
            if self.done:
                return
            item = self.pending
            self.pending = None
            return item

    def run(self):
        try:
            self.loop()
        except Exception:  # noqa: BLE001 - signal errors to the main loop across the Qt thread boundary
            why = traceback.format_exc()
            print(why, flush=True)
            self.error.emit(why)

    @torch.no_grad()
    def loop(self):
        settings = self.params
        torch.set_num_threads(2)
        # Use the same unattenuated field for both paths. Portrait falloff is
        # applied once for a free camera and never to matched source frames.
        s = VolumetricStage(
            settings.ctx,
            graph=True,
            fade=False,
            base=0,
            integrate=True,
            torso="unified",
            accelerate=settings.accelerate,
            reuse=settings.reuse,
        )
        prev = None
        open_frame = None
        lens = None
        self.ready.emit({"count": len(s.A.x), "device": torch.cuda.get_device_name(s.device)})
        while True:
            request = self.next()
            if request is None:
                break
            start = time.perf_counter()
            num, k, i, q, locked, n, inspect, whole = request
            if whole:
                if lens is None:
                    lens = inspection_zoom(s.A.x, s.A.s, s.A.o)
                q = dict(q, zoom=lens)
            track = settings.tracks[k]
            raw = pose = None
            travel = {}
            if track.tracked:
                capture = settings.captures
                e, g, w, intr, pose = capture.pose(track, i)
                if locked:
                    n = capture.side
                    raw = capture.source(track, i)
                else:
                    w, intr = make_stage_cam(q["yaw"], q["pitch"], res=n, zoom=q["zoom"], device=None)
            else:
                e, g, w, intr = s.prepare(q, n)
                if getattr(s, "sagittal_slot", None) is not None:
                    travel["sagittal"] = s.net.sagittal.controls(q)
            if track.blink and inspect:
                ref = {key: v for key, v in q.items() if key not in ("blink", "blink_l", "blink_r")}
                if (ref, n, whole) != prev:
                    e0, g0, w0, k0 = s.prepare(ref, n)
                    if not (np.array_equal(w, w0) and np.array_equal(intr, k0)):
                        raise RuntimeError("Blink reference camera changed")
                    open_frame = s.read(s.render(e0, g0, w0, k0, n, presentation_base=None if whole else 3,
                                                 **travel)).copy()
                    prev = (ref, n, whole)
                raw = open_frame
            edge = None
            if whole:
                y, alpha = s.render(e, g, w, intr, n, torso=pose, return_alpha=True, **travel)
                edge = float(torch.stack([a.amax() for a in
                                          (alpha[:4], alpha[-4:], alpha[:, :4], alpha[:, -4:])]).amax())
            else:
                y = s.render(e, g, w, intr, n, torso=pose, presentation_base=None if locked else 3,
                             **travel)
            request = num, k, i, q, locked, n, inspect, whole, edge
            rendered = s.read(y)
            residual = None
            if inspect and raw is not None:
                residual = image(difference(raw, rendered, 6 if track.blink else 4))
            ms = (time.perf_counter() - start) * 1000.0
            payload = (request, image(rendered), None if raw is None else image(raw), residual, ms)
            self.result.emit(payload)
