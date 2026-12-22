"""Full volumetric Gaussian head inference stage with CUDA Graph and NVRTC acceleration."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .accel import capture, capture_plan, install_live
from .context import AssetContext
from .controls import VolumetricController
from .hooks import (
    Arc,
    Brow,
    BrowGlint,
    Canthus,
    Cranial,
    Elevation,
    Fibers,
    bind_lip_pressure,
    bind_pressure,
    protect_transport,
)
from .loader import restore_volumetric_model
from .material import Footprint, portrait
from .raster import T, ensure_gsplat, make_stage_cam
from .skin_neck import bind_body


class VolumetricStage:
    """Real-time volumetric 3DGS inference stage accepting rig controls and pinhole cameras."""

    def __init__(
        self,
        ctx: AssetContext | str | Path,
        checkpoint: str | Path | None = None,
        actions: str | Path | None = None,
        *,
        graph: bool = True,
        fade: bool = True,
        raw_eye: bool = False,
        integrate: bool = True,
        base: int = 3,
        surface_cache: bool = False,
        return_vertices: bool = False,
        torso: str | bool = "unified",
        isolate_mouth: bool = True,
        accelerate: bool = True,
        reuse: bool = True,
        device: str | torch.device = "cuda",
        verbose: bool = True,
    ):
        self.ctx = ctx if isinstance(ctx, AssetContext) else AssetContext.from_json(ctx)
        self.device = torch.device(device)
        self.verbose = bool(verbose)
        self.reuse = bool(reuse)
        if self.reuse and not accelerate:
            raise ValueError("Playback acceleration required when reuse=True")

        if self.device.type == "cuda":
            ensure_gsplat(self.ctx.gsplat_cuda_dir)

        actions_path = Path(actions) if actions is not None else self.ctx.actions
        if actions_path is None:
            raise ValueError("actions path must be provided or configured in AssetContext.actions")
        ckpt_path = Path(checkpoint) if checkpoint is not None else self.ctx.checkpoint
        if ckpt_path is None:
            raise ValueError("checkpoint path must be provided or configured in AssetContext.checkpoint")

        self.control = VolumetricController(actions_path)
        self.control.muscles = bool(self.control.d.get("frontalis", False))
        self.net = restore_volumetric_model(self.ctx, ckpt_path, device=self.device).eval()
        if bool(self.control.d.get("guard_lid_travel", False)):
            self.net.lid_field.support_domain = self.net.planes
        if bool(self.control.d.get("cranial_guard", False)):
            protect_transport(self.net)
        self.label = ckpt_path.parent.name
        self.A = self.net.A
        self.fade = bool(fade)
        self.A.presentation = int(base)

        if integrate:
            self.A.footprint = Footprint(self.A, leverage=bool(self.control.d.get("leverage", False)))
        if raw_eye:
            self.A.physical_eye = True
            self.net.raw_eye = True

        self.directional = bool(self.net.fmt.get("angular_integral"))
        self.packet = None
        if self.directional and (surface_cache or raw_eye):
            raise ValueError("Select the diffuse stage for a raw material cache")
        if return_vertices and (surface_cache or raw_eye):
            raise ValueError("Choose a single auxiliary field")

        self.return_vertices = bool(return_vertices)
        self.surface_cache = bool(surface_cache)
        if self.surface_cache:
            assert not self.fade and not raw_eye
            self.A.record_surface = True
            self.net.defer_aperture = True

        self.graph = None
        self.pressure = self.control.muscles and "pressure_codes" in self.control.d
        self.arc = "fiber_metric" in self.control.d
        if self.arc and not self.pressure:
            raise ValueError("fiber control requires calibrated pressure")
        self.cheek = "canthus_poses" in self.control.d
        if self.cheek and not self.arc:
            raise ValueError("canthus control requires actor fiber layout")

        width = (
            ((609 if self.cheek else 605) if self.arc else 603)
            if self.pressure
            else (601 if self.control.muscles else 401)
        )
        self.quiet = "quiet_brow" in self.control.d
        if self.quiet:
            if width != 609:
                raise ValueError("Missing independent brow drive")
            width += 4
        self.lips = "lip_pressure" in self.control.d
        if self.lips:
            if width != 613:
                raise ValueError("Missing separate brow and canthus drive")
            width += 1

        self.joy_slot = width if "joint_effort" in self.ctx.calibration else None
        self.probes = None
        if self.joy_slot is not None:
            width += 6
            if isolate_mouth:
                from .oral_probes import OralProbes

                probes = OralProbes(self.net, self.joy_slot - 18)
                if probes.vertices.size:
                    self.probes = probes
                    self.probe_slot = slice(width, width + probes.size)
                    width += probes.size

        self.sagittal_slot = None
        if "sagittal" in self.ctx.calibration:
            self.sagittal_slot = slice(width, width + 4)
            width += 4
        self.upper_slot = None
        if "upper_motion" in self.ctx.calibration:
            self.upper_slot = slice(width, width + 6)
            width += 6
        self.torso = torso
        if self.torso:
            if self.fade and not self.net.fmt.get("jaw_material", {}).get("anchor"):
                raise ValueError("Use the registered field before presentation")
            track = self.torso if isinstance(self.torso, str) else "unified"
            self.net.collar = bind_body(self.A, track)
            width += 6

        self.native = torch.empty(width, dtype=torch.float32, device=self.device)
        self.buf = torch.empty(width, dtype=torch.float32, pin_memory=(self.device.type == "cuda"))
        self.arr = self.buf.numpy()
        if self.torso:
            self.net.torso = self.native[-6:]

        self.e = self.native[:383]
        self.g = self.native[383:385]
        self.W = self.native[385:401].view(4, 4)

        # The measured lining verifies the entire rest layout. Do this before
        # the silhouette changes rest data on disjoint, non-articulated sites.
        if "oral_field" in self.ctx.calibration or "oral_fold" in self.ctx.calibration:
            from .oral_field import configure as configure_oral

            configure_oral(self)

        if "silhouette" in self.ctx.calibration:
            from .silhouette import configure as configure_silhouette

            configure_silhouette(self)

        if self.control.muscles:
            self.net.tissue.effort = self.native[401:601]
        if self.pressure:
            self.brow_hook = bind_pressure(self.net, self.control.d, self.native[601:603])
        if self.lips:
            self.lip_handle = bind_lip_pressure(self.net, self.control.d["lip_pressure"], self.native[613:614])
        if self.arc:
            self.bind_brow()
        if self.cheek:
            self.net.canthus = Canthus(
                self.net,
                self.control.d["canthus_poses"],
                self.native[605:609],
                aligned=bool(self.control.d.get("canthus_aligned", False)),
            )
        if "lock_indices" in self.control.d:
            self.load(*self.control(), make_stage_cam(0.0, 0.0, device=None)[0])
            self.net.loose_lock = Cranial(
                self.net,
                self.e,
                self.g,
                self.W,
                self.control.d["lock_indices"],
                self.control.d["lock_mix"],
            )
        if bool(self.control.d.get("brow_family", False)):
            self.net.brow_glint = BrowGlint(self.A)
        if "corner_motion" in self.ctx.calibration:
            from .corner_motion import configure as configure_corners

            configure_corners(self)
        if self.joy_slot is not None:
            from .joint_effort import configure as configure_effort

            configure_effort(self, self.native[self.joy_slot : self.joy_slot + 6])
            if self.probes is not None:
                self.probes.signal = self.native[self.probe_slot]
                self.control.probes = self.net.oral_probes = self.probes
        if "maxilla" in self.ctx.calibration:
            from .maxilla.runtime import install as install_maxilla

            install_maxilla(self, self.ctx.resolve_calibration("maxilla"))
        if "skin_support" in self.ctx.calibration:
            from .skin_support import SkinSupport

            self.net.skin_support = SkinSupport(self.A, self.ctx.resolve_calibration("skin_support"), ckpt_path)
        if "mandible" in self.ctx.calibration:
            from .mandible import Mandible

            if not hasattr(self.net, "recovery"):
                raise ValueError("Mandibular transport requires the final skin pass")
            self.net.mandible = Mandible.load(
                self.A, self.ctx.resolve_calibration("mandible"), ckpt_path, self.ctx.resolve_rest_field()
            )
        if "profile" in self.ctx.calibration:
            from .anterior import Anterior

            if not hasattr(self.net, "recovery"):
                raise ValueError("Profile transport requires the final skin pass")
            self.net.anterior = Anterior.load(
                self.A, self.ctx.resolve_calibration("profile"), ckpt_path, self.ctx.resolve_rest_field()
            )
        if "throat" in self.ctx.calibration:
            from .throat import Throat

            if not hasattr(self.net, "recovery"):
                raise ValueError("Throat calibration requires the final skin pass")
            self.net.throat = Throat.load(
                self.A, self.ctx.resolve_calibration("throat"), ckpt_path, self.ctx.resolve_rest_field()
            )
        if self.sagittal_slot is not None:
            from .sagittal import Sagittal

            if not hasattr(self.net, "mandible"):
                raise ValueError("Sagittal drive requires a mandibular calibration")
            self.net.sagittal = Sagittal.load(self, self.native[self.sagittal_slot], ckpt_path)
        if accelerate:
            self.deploy = install_live(self.net)
        if "blink_response" in self.control.d:
            from .blink_response import bind_blink_response

            bind_blink_response(self)
        if "ocular" in self.ctx.calibration:
            from .ocular import configure as configure_ocular

            configure_ocular(self)
        elif "measured_brow" in self.ctx.calibration:
            raise ValueError("Measured brow requires chief-ray ocular calibration")
        if self.upper_slot is not None:
            from .upper_motion import configure as configure_upper

            configure_upper(self, self.native[self.upper_slot])

        self.pixels: dict[tuple[int, ...], torch.Tensor] = {}
        if graph:
            self.capture()

    @torch.no_grad()
    def bind_brow(self) -> None:
        camera = make_stage_cam(0.0, 0.0, device=None)[0]

        def measure(brow: float):
            self.load(*self.control(brow=brow), camera)
            return self.net.field(self.e, self.g, self.W, fade=self.fade)

        f, _, _, neutral, _ = measure(0.0)
        fibers = Fibers(self.A, f, self.W, self.control.d["fiber_metric"], neutral)
        _, _, _, high, _ = measure(1.0)
        self.net.arc = Arc(self.A, neutral, high, self.native[603:605])
        self.net.fibers = fibers
        if self.quiet:
            if bool(self.control.d.get("carry_elevation", False)):
                self.load(*self.control(gaze_y=-29.0), camera)
                opened = self.net.field(self.e, self.g, self.W, fade=self.fade)[0]
                self.net.quiet_brow = Elevation(
                    fibers,
                    self.control.d["quiet_brow"],
                    self.native[609:613],
                    self.g,
                    opened,
                    self.W,
                    band=self.control.d.get("brow_transition"),
                )
            else:
                self.net.quiet_brow = Brow(fibers, self.control.d["quiet_brow"], self.native[609:613])
        self.load(*self.control(), camera)
        if self.verbose:
            print("brow anchors", len(self.net.arc.ids), "material", len(fibers.ids), flush=True)

    @torch.no_grad()
    def capture(self) -> None:
        self.load(*self.control(), make_stage_cam(0.0, 0.0, device=None)[0])

        def deform():
            output = self.net.field(self.e, self.g, self.W, fade=self.fade)
            if self.directional:
                record = (*output[0], *self.net.reflection.packet)
                return (*record, output[3]) if self.return_vertices else record
            if self.return_vertices or getattr(self.net, "raw_eye", False):
                return (*output[0], output[3])
            if self.surface_cache:
                return (*output[0], output[3], self.A.deformed_support, self.A.tangent_frame)
            return output[0]

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                deform()
            plan = capture_plan(self, deform) if self.reuse else None
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.cached = capture(self, deform, plan) if plan is not None else deform()
            if plan is not None and self.verbose:
                print("live field updates with reused storage", plan.used, flush=True)
        torch.cuda.current_stream(device=self.device).wait_stream(stream)
        torch.cuda.synchronize(device=self.device)
        self.graph = graph

        checks = [
            ({}, 0),
            ({"blink_l": 1.0, "smile": 0.95, "jaw": 0.62}, 33),
            ({"jaw": 1.0, "gaze_x": 27.0, "gaze_y": -13.0}, -23),
        ]
        if bool(self.control.d.get("blink_response", False)):
            # Rest and full contact both bypass the learned stroke correction.
            checks.insert(1, ({"blink_l": 0.25, "blink_r": 0.45, "gaze_y": -15.0}, 42))
        if self.upper_slot is not None:
            checks += [({"brow_l": 1., "brow_r": -.85, "wide_l": .64, "blink_r": .6}, -47),
                       ({"brow": -1., "squint": .82, "gaze_y": -9.}, 36)]
        if self.sagittal_slot is not None or self.upper_slot is not None:
            checks.append(({}, 0))  # Also verify clearing a nonzero displacement.
        for expr, yaw in checks:
            pose = np.array([16.0, 3.0, -2.0, 0.16, 0.28, 0.72], "f") if self.torso and yaw else None
            travel = None
            if self.sagittal_slot is not None and yaw:
                travel = np.array([1., 3., 2., 5.] if yaw > 0 else [-1., -3., -2., -1.], "f")
            self.load(*self.control(expr), make_stage_cam(yaw, 7.0, device=None)[0], pose, travel)
            graph.replay()
            eager = deform()
            err = [float((x - y).abs().max()) for x, y in zip(self.cached, eager)]
            if self.verbose:
                print("graph vs eager", yaw, err, flush=True)
            assert max(err) < 0.001, f"CUDA graph vs eager mismatch: {err}"
            if self.reuse:
                assert all(torch.equal(x, y) for x, y in zip(self.cached, eager)), f"Reuse graph not bit-exact: {err}"

    def load(self, e: np.ndarray, g: np.ndarray, W: np.ndarray, torso: np.ndarray | None = None,
             sagittal: np.ndarray | None = None) -> None:
        upper = getattr(self, "upper_slot", None)
        if upper is not None:
            if hasattr(self.net, "upper_motion"):
                e = self.control.unpack(e, self.arr[upper])
            else:
                self.arr[upper] = 0.
        drive = getattr(self, "sagittal_slot", None)
        if drive is not None and hasattr(self.net, "sagittal"):
            self.net.sagittal.write(self.arr[drive], sagittal)
        elif sagittal is not None:
            raise ValueError("This stage has no sagittal input")
        elif drive is not None:
            self.arr[drive] = 0.
        slot = getattr(self, "joy_slot", None)
        if slot is not None:
            # Old and OpenXR packets carry no extension. Clear stale gains.
            packet = self.arr[slot : slot + 6]
            width = slot - 2 - 16  # gaze and camera are separate inputs
            probes = getattr(self, "probes", None)
            if e.shape == (width + 6,) or (probes is not None and e.shape == (width + probes.size + 6,)):
                gain = e[-6:]
                if not np.isfinite(gain).all() or gain.min() < 0 or gain.max() > 1:
                    raise ValueError("Invalid laugh effort")
                packet[:] = gain
                e = e[:-6]
            else:
                packet.fill(0)
            if probes is not None:
                e = probes.load(e, self.arr[self.probe_slot])
        if torso is not None:
            if not self.torso:
                raise ValueError("This stage has no torso input")
            if torso.shape != (6,) or not np.isfinite(torso).all():
                raise ValueError("Expected a finite six-vector")
            self.arr[-6:] = torso
        elif self.torso:
            self.arr[-6:] = 0.0

        if self.control.muscles:
            if (
                e.shape not in ((383,), (583,))
                and not (self.pressure and e.shape == (585,))
                and not (self.arc and e.shape == (587,))
                and not (self.cheek and e.shape == (591,))
                and not (self.quiet and e.shape == (595,))
                and not (self.lips and e.shape == (596,))
            ):
                raise ValueError(f"Unsupported pose vector shape: {e.shape}")
            self.arr[401:601] = e[383:583] if len(e) >= 583 else e[:200]
            if self.pressure:
                self.arr[601:603] = e[583:585] if len(e) >= 585 else 0.0
            if self.arc:
                self.arr[603:605] = e[585:587] if len(e) >= 587 else self.arr[601:603]
            if self.cheek:
                self.arr[605:609] = e[587:591] if len(e) >= 591 else 0.0
            if self.quiet:
                self.arr[609:613] = e[591:595] if len(e) >= 595 else 0.0
            if self.lips:
                self.arr[613] = e[595] if len(e) == 596 else 0.0
            self.arr[:383] = e[:383]
        else:
            self.arr[:383] = e
        self.arr[383:385] = g
        self.arr[385:401] = W.reshape(-1)
        self.native.copy_(self.buf)

    @torch.no_grad()
    def field(self, e: np.ndarray, g: np.ndarray, W: np.ndarray, torso: np.ndarray | None = None,
              sagittal: np.ndarray | None = None):
        if g.ndim == 2:
            self.load(e, g[0], W, torso, sagittal)
            fld = self.net.field(self.e, T(g, device=self.device), self.W, fade=self.fade)[0]
            if self.directional:
                self.packet = self.net.reflection.packet
            return fld
        if self.graph is not None:
            self.load(e, g, W, torso, sagittal)
            self.graph.replay()
            if self.directional:
                self.packet = self.cached[4:7]
            return self.cached[:4]
        self.load(e, g, W, torso, sagittal)
        fld = self.net.field(self.e, self.g, self.W, fade=self.fade)[0]
        if self.directional:
            self.packet = self.net.reflection.packet
        return fld

    def raster(self, field, W: torch.Tensor, K: torch.Tensor, n: int | tuple[int, int], extra=None):
        return self.net.raster(field, W, K, n, extra, self.packet)

    @torch.no_grad()
    def render(
        self,
        e: np.ndarray,
        g: np.ndarray,
        W: np.ndarray,
        K: np.ndarray,
        n: int | tuple[int, int] = 800,
        tag: bool = False,
        extras=None,
        torso: np.ndarray | None = None,
        presentation_base: int | None = None,
        return_alpha: bool = False,
        sagittal: np.ndarray | None = None,
    ):
        x, cov, o, c = self.field(e, g, W, torso=torso, sagittal=sagittal)
        if presentation_base is not None and presentation_base > 0:
            c, o = portrait(x, self.W, self.A.bg, c, o, presentation_base)
        labels = self.A.tags if tag else extras
        rgb, alpha, mass, info = self.raster((x, cov, o, c), self.W, T(K, device=self.device), n, labels)
        if return_alpha and not (tag or extras is not None):
            return rgb, alpha
        return (rgb, alpha, mass) if tag or extras is not None else rgb

    def render_direct(self, drive, expression, opening, g, W, K, n=800, *, rest=None, **options):
        """Render an external GNM fit. Native poses and sliders bypass this adapter."""
        pose = drive.map(expression, opening, rest=rest)
        if pose.ndim != 1:
            raise ValueError("render_direct takes one performance frame")
        return self.render(pose, g, W, K, n, **options)

    def prepare(self, q: dict[str, Any], n: int = 800, zoom: float = 1.0, xr: bool = False):
        v = dict(q)
        yaw = v.pop("yaw", 0.0)
        pitch = v.pop("pitch", 0.0)
        f = v.pop("zoom", zoom)
        if getattr(self, "sagittal_slot", None) is not None:
            from .sagittal import CHANNELS

            for key in CHANNELS:
                v.pop(key, None)
        e, g = self.control.openxr(v) if xr else self.control(v)
        W, K = make_stage_cam(yaw, pitch, res=n, zoom=f, device=None)
        return e, g, W, K

    def draw(self, q: dict[str, Any], n: int = 800, zoom: float = 1.0, xr: bool = False):
        e, g, W, K = self.prepare(q, n, zoom, xr)
        if getattr(self, "sagittal_slot", None) is not None:
            return self.render(e, g, W, K, n, sagittal=self.net.sagittal.controls(q))
        return self.render(e, g, W, K, n)

    def read(self, rgb: torch.Tensor) -> np.ndarray:
        key = tuple(rgb.shape)
        if key not in self.pixels:
            self.pixels[key] = torch.empty(key, dtype=torch.uint8, pin_memory=(self.device.type == "cuda"))
        buf = self.pixels[key]
        buf.copy_((rgb.clamp(0.0, 1.0) * 255.0).round().byte())
        return buf.numpy()

    def picture(self, *args, **kwargs) -> np.ndarray:
        return self.read(self.draw(*args, **kwargs)).copy()

    def measure(self, schedule: list[dict[str, Any]], n: int, zoom: float = 1.0, images: bool = True) -> dict[str, Any]:
        for q in schedule[:6]:
            self.picture(q, n, zoom)
        torch.cuda.synchronize(device=self.device)
        t = time.perf_counter()
        ns = []
        for q in schedule:
            rgb = self.draw(q, n, zoom)
            if images:
                self.read(rgb)
            else:
                torch.cuda.synchronize(device=self.device)
            now = time.perf_counter()
            ns.append(1e3 * (now - t))
            t = now
        ms = np.asarray(ns)
        return dict(
            size=n,
            readback=images,
            frames=len(ms),
            fps=float(1000.0 / ms.mean()),
            ms=np.percentile(ms, [10, 50, 90, 95, 99, 100]).tolist(),
            graph=self.graph is not None,
            GPU=torch.cuda.get_device_name(self.device),
            GB=float(torch.cuda.max_memory_allocated(self.device) / 1e9),
        )
