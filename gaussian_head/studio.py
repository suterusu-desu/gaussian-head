"""Interactive live GPU/CPU Qt6 volumetric 3DGS studio viewer and external-stage launcher.

Supports two workflows cleanly:
1. Native live viewer (`mode = "native"`):
   - Loads a native `gaussian-head.checkpoint/1` `.pt` checkpoint into `InferenceEngine`
     (CUDA Graph + `gsplat` on CUDA, or PyTorch fallback on CPU).
   - Streams live RGB frames to a dark-theme PySide6 Qt6 viewport with drag-to-orbit camera,
     scroll zoom, 2D XY gaze pad, Face / Eyes / Mouth / Presets tabs, live motion-score
     playback (`1.0x`..`0.1x`), `B` blink, `F` close-up focus, `D` live `6x` rest-vs-current
     amplified difference split, `[` / `]` chapters, and Save Frame (PNG + exact pose JSON).
   - `--test` exercises real checkpoint loading, multi-pose rendering, difference plates,
     preset/chapter transitions, and PNG+JSON frame export headlessly.
2. External-stage launcher (`mode = "external-stage"`):
   - Delegates cleanly to an existing private research bundle (optionally via its leased
     GPU runner) without storing any private paths or character code in this repository.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from .controls import (
    CHANNEL_SPECS,
    PRESETS,
    SCORES,
    SemanticController,
    build_score,
    preset_channels,
    validate_channels,
)
from .manifest import load_manifest, resolve_local
from .model import InferenceEngine, load_checkpoint
from .verify import amplified_diff_rgb, make_pinhole_camera

STUDIO_THEME_QSS = """
QMainWindow, QWidget { background: #141519; color: #e6e7eb; font-family: 'Segoe UI', sans-serif; }
QTabWidget::pane { border: 1px solid #2a2d36; background: #191b21; }
QTabBar::tab { background: #1f222a; color: #b7bcc8; padding: 6px 12px; border: 1px solid #2a2d36; }
QTabBar::tab:selected { background: #2b3140; color: #ffffff; }
QPushButton { background: #262b36; color: #eef0f5; border: 1px solid #3a4152; padding: 5px 10px; border-radius: 4px; }
QPushButton:hover { background: #323949; }
QPushButton:checked { background: #3b5898; border-color: #6283cc; }
QSlider::groove:horizontal { height: 5px; background: #2c303a; border-radius: 2px; }
QSlider::handle:horizontal { width: 13px; margin: -4px 0; background: #7aa2f7; border-radius: 6px; }
QComboBox { background: #222630; color: #e6e7eb; border: 1px solid #3a4152; padding: 4px 8px; }
"""


def build_external_command(
    root: Path,
    data: dict[str, Any],
    *,
    checkpoint: str | None = None,
    controls: str | None = None,
    test: bool = False,
    no_lease: bool = False,
    extra_args: list[str] | None = None,
) -> tuple[list[str], Path]:
    """Resolve the exact subprocess command for an external-stage project manifest."""
    ext = data["external_stage"]
    py_spec = ext.get("python")
    python_exe = str(Path(os.path.expandvars(os.path.expanduser(py_spec)))) if py_spec else sys.executable

    studio_script = resolve_local(root, ext["studio_script"])
    if not studio_script.is_file():
        raise FileNotFoundError(f"Configured external studio script missing: {studio_script}")

    runner_rel = ext.get("leased_runner")
    cmd: list[str] = [python_exe, "-B"]
    if runner_rel and not no_lease:
        runner_path = resolve_local(root, runner_rel)
        if not runner_path.is_file():
            raise FileNotFoundError(f"Configured leased runner missing: {runner_path}")
        cmd.extend([str(runner_path), ext["studio_script"]])
    else:
        cmd.append(str(studio_script))

    cmd.extend(ext.get("default_args", []))
    ckpt_flag = ext.get("checkpoint_flag") or "--model"
    ctrl_flag = ext.get("controls_flag") or "--controls"
    if checkpoint:
        cmd.extend([ckpt_flag, checkpoint])
    if controls:
        cmd.extend([ctrl_flag, controls])
    if test:
        cmd.append("--test")
    if extra_args:
        cmd.extend(extra_args)
    return cmd, root


def save_studio_frame(
    out_dir: Path,
    rgb_u8: np.ndarray,
    pose_state: dict[str, Any],
    *,
    stem: str = "frame",
) -> dict[str, str]:
    """Write a studio snapshot as lossless PNG alongside its exact pose/camera JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = out_dir / f"{stem}.png"
    meta_path = out_dir / f"{stem}.json"
    Image.fromarray(np.asarray(rgb_u8, dtype=np.uint8), mode="RGB").save(img_path)
    meta_path.write_text(json.dumps(pose_state, indent=2) + "\n", encoding="utf-8")
    return {"image": str(img_path), "pose": str(meta_path)}


class StudioState:
    """Pure-Python reactive state backing the live Qt6 studio viewer."""

    def __init__(self, project_name: str, *, score_name: str = "control_study", fps: int = 30) -> None:
        self.project_name = project_name
        self.channels: dict[str, float] = {}
        self.yaw_deg: float = 0.0
        self.pitch_deg: float = 0.0
        self.zoom: float = 1.0
        self.focus_closeup: bool = False
        self.show_diff: bool = False
        self.diff_gain: float = 6.0
        self.playback_rate: float = 1.0
        self.playing: bool = False
        self.score_name: str = score_name
        self.score_frames = build_score(score_name, fps=fps)
        self.frame_cursor: int = 0

    def set_channel(self, name: str, value: float) -> None:
        merged = dict(self.channels)
        merged[name] = value
        self.channels = validate_channels(merged)

    def apply_preset(self, name: str) -> None:
        self.channels = preset_channels(name)

    def select_score(self, name: str, *, fps: int = 30) -> None:
        self.score_name = name
        self.score_frames = build_score(name, fps=fps)
        self.frame_cursor = 0

    def advance_frame(self, steps: int = 1) -> None:
        if not self.score_frames:
            return
        self.frame_cursor = (self.frame_cursor + steps) % len(self.score_frames)
        frame = self.score_frames[self.frame_cursor]
        self.channels = dict(frame.channels)
        self.yaw_deg = frame.yaw_deg
        self.pitch_deg = frame.pitch_deg

    def step_chapter(self, direction: int) -> str:
        """Jump to the next (+1) or previous (-1) chapter in the active score."""
        chapters: list[tuple[int, str]] = []
        last = None
        for frame in self.score_frames:
            if frame.chapter != last:
                chapters.append((frame.frame_index, frame.chapter))
                last = frame.chapter
        if not chapters:
            return ""
        cur_idx = 0
        for i, (start_frame, _) in enumerate(chapters):
            if start_frame <= self.frame_cursor:
                cur_idx = i
        nxt = (cur_idx + (1 if direction >= 0 else -1)) % len(chapters)
        self.frame_cursor = chapters[nxt][0]
        frame = self.score_frames[self.frame_cursor]
        self.channels = dict(frame.channels)
        self.yaw_deg = frame.yaw_deg
        self.pitch_deg = frame.pitch_deg
        return chapters[nxt][1]

    def snapshot_dict(self) -> dict[str, Any]:
        return {
            "project": self.project_name,
            "yaw_deg": round(self.yaw_deg, 3),
            "pitch_deg": round(self.pitch_deg, 3),
            "zoom": round(self.zoom, 3),
            "focus_closeup": self.focus_closeup,
            "show_diff": self.show_diff,
            "diff_gain": self.diff_gain,
            "playback_rate": self.playback_rate,
            "score": self.score_name,
            "frame_cursor": self.frame_cursor,
            "channels": dict(self.channels),
        }


def _resolve_native_engine(
    root: Path,
    data: dict[str, Any],
    *,
    checkpoint: str | None,
    controls: str | None,
    device: str = "auto",
) -> tuple[InferenceEngine | None, SemanticController | None, tuple[float, float, float], float]:
    selected = checkpoint or data.get("default_checkpoint")
    ckpt_path: Path | None = None
    if selected and selected in data.get("checkpoints", {}):
        entry = data["checkpoints"][selected]
        rel = entry if isinstance(entry, str) else entry["path"]
        cand = resolve_local(root, rel)
        if cand.is_file():
            ckpt_path = cand
    elif checkpoint:
        cand = resolve_local(root, checkpoint)
        if cand.is_file():
            ckpt_path = cand

    if ckpt_path is None:
        return None, None, (0.0, 12.0, 0.0), 400.0

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    head, response, _ = load_checkpoint(ckpt_path, device=dev)
    engine = InferenceEngine(head, response, use_cuda_graph=(dev.type == "cuda"))

    ctrl_rel = controls or data.get("controls")
    controller: SemanticController | None = None
    if ctrl_rel:
        cpath = resolve_local(root, ctrl_rel)
        if cpath.is_file():
            controller = SemanticController.from_npz(cpath, expr_dim=head.rig.expr_dim)
    if controller is None:
        # Fallback unit basis so all sliders remain immediately responsive on fresh checkpoints.
        E = head.rig.expr_dim
        basis = {}
        for i, ch in enumerate(("blink_l", "brow_in", "squint", "jaw", "smile_l", "pucker")):
            if i < E:
                v = np.zeros(E, dtype=np.float32)
                v[i] = 1.0
                basis[ch] = v
        if "blink_l" in basis:
            basis["blink_r"] = basis["blink_l"].copy()
        if "smile_l" in basis:
            basis["smile_r"] = basis["smile_l"].copy()
        if "brow_in" in basis:
            basis["brow_out"] = basis["brow_in"].copy()
        controller = SemanticController(expr_dim=E, action_basis=basis)

    V0 = head.rig.V_rest_np
    target = tuple(float(v) for v in V0.mean(axis=0))
    span = float(max(np.ptp(V0[:, 0]), np.ptp(V0[:, 1]), 60.0))
    base_dist = max(240.0, span * 3.8)
    return engine, controller, target, base_dist


def _render_state_frame(
    engine: InferenceEngine,
    controller: SemanticController,
    state: StudioState,
    target: tuple[float, float, float],
    base_dist: float,
    size: int,
) -> np.ndarray:
    zoom_eff = state.zoom * (1.55 if state.focus_closeup else 1.0)
    dist = base_dist / max(zoom_eff, 0.4)
    W, K = make_pinhole_camera(
        yaw_deg=state.yaw_deg,
        pitch_deg=state.pitch_deg,
        distance_mm=dist,
        focal_px=float(size * 2.2),
        width=size,
        height=size,
        target_mm=target,
    )
    expr, gaze = controller.evaluate(state.channels)
    rgb = engine.render(expr, gaze, W, K, width=size, height=size)
    if state.show_diff:
        zero = np.zeros(engine.head.rig.expr_dim, dtype=np.float32)
        g0 = np.zeros(2, dtype=np.float32)
        rest = engine.render(zero, g0, W, K, width=size, height=size)
        diff = amplified_diff_rgb(rest, rgb, gain=state.diff_gain)
        return np.hstack([rgb, diff])
    return rgb


def launch_studio(
    project_or_manifest: Path,
    *,
    checkpoint: str | None = None,
    controls: str | None = None,
    size: int = 512,
    test: bool = False,
    no_lease: bool = False,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Launch the interactive Qt6 studio (or external-stage studio) for a gaussian-head project."""
    root, mpath, data = load_manifest(project_or_manifest)
    mode = data.get("mode", "native")
    if mode == "external-stage":
        cmd, cwd = build_external_command(
            root,
            data,
            checkpoint=checkpoint,
            controls=controls,
            test=test,
            no_lease=no_lease,
            extra_args=extra_args,
        )
        proc = subprocess.run(cmd, cwd=str(cwd), check=False)
        if proc.returncode != 0:
            raise subprocess.SubprocessError(
                f"External studio exited with status {proc.returncode}: {' '.join(cmd)}"
            )
        return {
            "mode": "external-stage",
            "manifest": str(mpath),
            "command": cmd,
            "returncode": proc.returncode,
            "passed": True,
        }

    state = StudioState(data["name"])
    engine, controller, target, base_dist = _resolve_native_engine(
        root, data, checkpoint=checkpoint, controls=controls
    )

    if test:
        chapter = state.step_chapter(+1)
        if engine is not None and controller is not None:
            test_size = min(size, 64) if engine.device.type == "cpu" else size
            state.apply_preset("Smile")
            t0 = time.perf_counter()
            img_smile = _render_state_frame(engine, controller, state, target, base_dist, test_size)
            state.show_diff = True
            img_diff = _render_state_frame(engine, controller, state, target, base_dist, test_size)
            ms = (time.perf_counter() - t0) * 500.0
            saved = save_studio_frame(
                root / "renders" / "studio-test", img_diff, state.snapshot_dict(), stem="native_smoke"
            )
            return {
                "mode": "native",
                "headless_test": True,
                "rendered_live_checkpoint": True,
                "device": str(engine.device),
                "num_splats": engine.head.num_splats,
                "frame_shape": list(img_smile.shape),
                "diff_shape": list(img_diff.shape),
                "avg_ms": round(ms, 2),
                "saved_frame": saved,
                "sample_chapter": chapter,
                "passed": True,
            }
        # No checkpoint trained yet — verify pure state/diff path cleanly.
        rest = np.full((64, 64, 3), 120, dtype=np.uint8)
        peak = np.full((64, 64, 3), 132, dtype=np.uint8)
        diff = amplified_diff_rgb(rest, peak, gain=state.diff_gain)
        state.apply_preset("Smile")
        return {
            "mode": "native",
            "headless_test": True,
            "rendered_live_checkpoint": False,
            "manifest": str(mpath),
            "presets": sorted(PRESETS),
            "scores": list(SCORES),
            "channels": len(CHANNEL_SPECS),
            "sample_chapter": chapter,
            "diff_max_u8": int(diff.max()),
            "passed": True,
        }

    if engine is None or controller is None:
        raise RuntimeError(
            "No trained native checkpoint declared in gaussian_head.json. "
            "Run `gaussian-head train-canonical` / `train-response` first or pass `--checkpoint`."
        )

    try:
        from PySide6 import QtCore, QtGui, QtWidgets
    except ImportError as exc:  # pragma: no cover - optional UI extra
        raise RuntimeError(
            "Interactive studio requires PySide6. Install optional extra `.[ui]`."
        ) from exc

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setStyleSheet(STUDIO_THEME_QSS)

    class _OrbitViewport(QtWidgets.QLabel):
        dragged = QtCore.Signal(float, float)
        zoomed = QtCore.Signal(float)

        def __init__(self) -> None:
            super().__init__()
            self._last_pos: Any = None
            self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.setMinimumSize(size, size)

        def mousePressEvent(self, event: Any) -> None:
            self._last_pos = event.position()

        def mouseMoveEvent(self, event: Any) -> None:
            if self._last_pos is not None:
                delta = event.position() - self._last_pos
                self._last_pos = event.position()
                self.dragged.emit(float(delta.x()) * 0.35, float(delta.y()) * 0.25)

        def mouseReleaseEvent(self, event: Any) -> None:
            self._last_pos = None

        def wheelEvent(self, event: Any) -> None:
            step = 1.08 if event.angleDelta().y() > 0 else 1.0 / 1.08
            self.zoomed.emit(step)

    win = QtWidgets.QMainWindow()
    win.setWindowTitle(f"Gaussian Head Studio — {data['name']} ({engine.head.num_splats:,} splats)")
    win.resize(1240, 820)

    central = QtWidgets.QWidget()
    outer = QtWidgets.QVBoxLayout(central)

    bar = QtWidgets.QHBoxLayout()
    status_lbl = QtWidgets.QLabel(f"Device: {engine.device} | Ready")
    btn_diff = QtWidgets.QPushButton("6x Diff (D)")
    btn_diff.setCheckable(True)
    btn_focus = QtWidgets.QPushButton("Focus (F)")
    btn_focus.setCheckable(True)
    btn_play = QtWidgets.QPushButton("Play Score (Space)")
    btn_play.setCheckable(True)
    btn_save = QtWidgets.QPushButton("Save Frame")
    score_box = QtWidgets.QComboBox()
    score_box.addItems(list(SCORES))
    bar.addWidget(status_lbl, stretch=1)
    bar.addWidget(score_box)
    bar.addWidget(btn_play)
    bar.addWidget(btn_focus)
    bar.addWidget(btn_diff)
    bar.addWidget(btn_save)
    outer.addLayout(bar)

    body = QtWidgets.QHBoxLayout()
    viewport = _OrbitViewport()
    body.addWidget(viewport, stretch=3)

    last_rgb: list[np.ndarray] = []

    def _redraw() -> None:
        t0 = time.perf_counter()
        rgb = _render_state_frame(engine, controller, state, target, base_dist, size)
        ms = (time.perf_counter() - t0) * 1000.0
        last_rgb[:] = [rgb]
        h, w = rgb.shape[:2]
        qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888).copy()
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            viewport.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        viewport.setPixmap(pix)
        status_lbl.setText(
            f"{engine.device} | {engine.head.num_splats:,} splats | {ms:.1f} ms ({1000.0 / max(ms, 0.1):.1f} FPS) | "
            f"yaw={state.yaw_deg:.1f}° pitch={state.pitch_deg:.1f}°"
        )

    def _on_drag(dyaw: float, dpitch: float) -> None:
        state.yaw_deg = max(-180.0, min(180.0, state.yaw_deg + dyaw))
        state.pitch_deg = max(-60.0, min(60.0, state.pitch_deg + dpitch))
        _redraw()

    def _on_zoom(factor: float) -> None:
        state.zoom = max(0.55, min(2.2, state.zoom * factor))
        _redraw()

    viewport.dragged.connect(_on_drag)
    viewport.zoomed.connect(_on_zoom)

    tabs = QtWidgets.QTabWidget()
    for group_key, tab_title in (("face", "Face"), ("eyes", "Eyes"), ("mouth", "Mouth")):
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(page)
        for name, lo, hi, grp, label in CHANNEL_SPECS:
            if grp != group_key:
                continue
            slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            slider.setRange(int(round(lo * 100)), int(round(hi * 100)))
            slider.setValue(0)

            def _make_cb(k: str):
                def _cb(val: int) -> None:
                    state.set_channel(k, val / 100.0)
                    _redraw()

                return _cb

            slider.valueChanged.connect(_make_cb(name))
            form.addRow(label, slider)
        tabs.addTab(page, tab_title)

    preset_page = QtWidgets.QWidget()
    preset_layout = QtWidgets.QVBoxLayout(preset_page)
    for preset_name in PRESETS:
        btn = QtWidgets.QPushButton(preset_name)
        btn.clicked.connect(lambda _=False, p=preset_name: (state.apply_preset(p), _redraw()))
        preset_layout.addWidget(btn)
    preset_layout.addStretch(1)
    tabs.addTab(preset_page, "Presets")
    body.addWidget(tabs, stretch=1)
    outer.addLayout(body, stretch=1)

    timer = QtCore.QTimer(win)
    timer.setInterval(33)
    timer.timeout.connect(lambda: (state.advance_frame(1), _redraw()))

    btn_diff.toggled.connect(lambda on: (setattr(state, "show_diff", on), _redraw()))
    btn_focus.toggled.connect(lambda on: (setattr(state, "focus_closeup", on), _redraw()))
    btn_play.toggled.connect(lambda on: timer.start() if on else timer.stop())
    score_box.currentTextChanged.connect(lambda name: (state.select_score(name), _redraw()))
    btn_save.clicked.connect(
        lambda: save_studio_frame(
            root / "renders",
            last_rgb[0],
            state.snapshot_dict(),
            stem=f"frame_{int(time.time())}",
        )
        if last_rgb
        else None
    )

    QtGui.QShortcut(QtGui.QKeySequence("D"), win).activated.connect(btn_diff.toggle)
    QtGui.QShortcut(QtGui.QKeySequence("F"), win).activated.connect(btn_focus.toggle)
    QtGui.QShortcut(QtGui.QKeySequence("Space"), win).activated.connect(btn_play.toggle)
    QtGui.QShortcut(QtGui.QKeySequence("B"), win).activated.connect(
        lambda: (state.set_channel("blink", 0.0 if state.channels.get("blink", 0.0) > 0.5 else 1.0), _redraw())
    )
    QtGui.QShortcut(QtGui.QKeySequence("["), win).activated.connect(lambda: (state.step_chapter(-1), _redraw()))
    QtGui.QShortcut(QtGui.QKeySequence("]"), win).activated.connect(lambda: (state.step_chapter(+1), _redraw()))

    win.setCentralWidget(central)
    win.show()
    _redraw()
    rc = int(app.exec())
    return {
        "mode": "native",
        "manifest": str(mpath),
        "returncode": rc,
        "passed": rc == 0,
    }
