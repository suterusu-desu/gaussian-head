"""Live pose editing, frame stepping and free camera inspection."""

from __future__ import annotations

import json
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .scores import cases
from .studio_model import Renderer
from .studio_tracks import base
from .studio_view import Scrubber, StageView, button, label, row, rule

FIELDS = [
    [
        ("jaw", "Jaw opening", 0, 1),
        ("smile", "Smile", -1, 1),
        ("pucker", "Pucker", 0, 1),
        ("snarl", "Snarl", 0, 1),
        ("brow", "Brows", -1, 1),
        ("wide", "Eye widening", 0, 1),
        ("squint", "Squint", 0, 1),
        ("blink", "Blink", 0, 1),
    ],
    [
        ("blink_l", "Blink L", 0, 1),
        ("blink_r", "Blink R", 0, 1),
        ("squint_l", "Squint L", 0, 1),
        ("squint_r", "Squint R", 0, 1),
        ("brow_l", "Brow L", -1, 1),
        ("brow_r", "Brow R", -1, 1),
        ("wide_l", "Widen L", 0, 1),
        ("wide_r", "Widen R", 0, 1),
    ],
    [
        ("funnel", "Funnel", 0, 1),
        ("press", "Press", 0, 1),
        ("lips", "Lips together", 0, 1),
        ("mouth_x", "Mouth shift", -1, 1),
        ("jaw_x", "Jaw shift", -1, 1),
        ("grit", "Grit", 0, 1),
        ("tongue", "Tongue", 0, 1),
        ("nose", "Nose", 0, 1),
        ("puff", "Cheek puff", 0, 1),
        ("suck", "Cheek suck", 0, 1),
    ],
    [("yaw", "Yaw", -180, 180), ("pitch", "Pitch", -65, 65), ("zoom", "Zoom", 0.62, 1.78)],
]
GAZE = [("gaze_x", "Gaze X", -40, 40), ("gaze_y", "Gaze Y", -30, 25)]
PAIRS = ("brow", "blink", "wide", "squint")
PRESETS = [
    ("Rest", "rest"),
    ("Smile", "smile"),
    ("Laugh", "laugh"),
    ("Pucker", "pucker"),
    ("Raised brow", "lift"),
    ("Snarl", "anger"),
    ("Open", "wide"),
    ("Wink", "squeeze"),
    ("Grin", "grin"),
]


def scaled(k):
    if k.endswith("_mm"):
        return 100
    return 10 if k in ["yaw", "pitch", "gaze_x", "gaze_y"] else 1000


def readable(k, v):
    if k.endswith("_mm"):
        return f"{v:.1f} mm"
    if k == "zoom":
        return f"{v:.2f}×"
    if scaled(k) == 10:
        return f"{v:.1f}°"
    return f"{v:.0%}"


def mixed(a, b, t):
    def split(q):
        q = q.copy()
        for x in PAIRS:
            if x in q:
                v = q.pop(x)
                for suffix in ["_l", "_r"]:
                    q.setdefault(x + suffix, v)
        return q

    a, b = split(a), split(b)
    return {k: a.get(k, 0.0) * (1.0 - t) + b.get(k, 0.0) * t for k in a.keys() | b.keys()}


class Studio(QMainWindow):
    def __init__(self, opt):
        super().__init__()
        self.setWindowTitle("Gaussian Studio")
        self.failed = self.test_pass = False
        self.opt = opt
        self.busy = True
        self.shutting = False
        self.full = False
        self.live = False
        self.mode = 0
        self.q = base()
        self.num = 0
        self.playing = False
        self.isfree = True
        self.orbit = None
        self.locked = False
        self.frame_id = 0
        self.last = None
        self.tick0 = time.perf_counter()
        self.lap = self.tick0
        self.draws = 0
        self.anim = None
        self.setting = False
        self.faders = {}
        self.setMinimumSize(980, 650)
        self.resize(1480, 946)
        self.test_phase = -1
        main = QWidget()
        main.setObjectName("Main")
        self.setCentralWidget(main)
        layer = QVBoxLayout(main)
        layer.setContentsMargins(0, 0, 0, 0)
        layer.setSpacing(0)
        header = QHBoxLayout()
        header.setContentsMargins(22, 12, 18, 12)
        header.setSpacing(18)
        header.addWidget(label("Gaussian Studio", "Title"))
        self.modelname = label("3D GAUSSIANS", "Section")
        header.addWidget(self.modelname)
        header.addStretch()
        self.hardware = label("Loading", "Meta")
        self.speed = label("", "Accent")
        header.addWidget(self.hardware)
        header.addWidget(self.speed)
        self.save = button(
            "Save frame", self.export, "Save the current native RGB image and exact camera and pose"
        )
        self.diff = button("Difference", self.compare, "Show a matched residual  ·  D", True)
        self.diff.hide()
        header.addWidget(self.diff)
        self.save.setEnabled(False)
        self.focus_btn = button("Focus", self.focus, "Toggle the controls  ·  F", True)
        header.addWidget(self.save)
        header.addWidget(self.focus_btn)
        layer.addLayout(header)
        layer.addWidget(rule())
        mid = QHBoxLayout()
        mid.setContentsMargins(0, 0, 0, 0)
        mid.setSpacing(0)
        layer.addLayout(mid, 1)
        viewport = QVBoxLayout()
        viewport.setContentsMargins(0, 0, 0, 0)
        viewport.setSpacing(0)
        mid.addLayout(viewport, 1)
        self.view = StageView()
        self.view.rotate.connect(self.turn)
        self.view.dolly.connect(self.zoom)
        self.view.recenter.connect(self.home)
        viewport.addWidget(self.view, 1)
        viewport.addWidget(rule())
        self.build_transport(viewport)
        self.rail = QWidget()
        self.rail.setObjectName("Rail")
        self.rail.setFixedWidth(352)
        controls = QVBoxLayout(self.rail)
        controls.setContentsMargins(19, 17, 19, 18)
        controls.setSpacing(13)
        self.build_controls(controls)
        mid.addWidget(self.rail)
        for key, slot in [
            ("Space", self.toggle),
            ("Left", lambda: self.step(-1)),
            ("Right", lambda: self.step(1)),
            ("R", self.clear),
            ("F", self.focus_btn.click),
            ("H", self.whole.click),
            ("B", self.do_blink),
            ("D", self.compare_key),
            ("]", lambda: self.chapter(1)),
            ("[", lambda: self.chapter(-1)),
            ("Escape", lambda: self.focus_btn.click() if self.full else self.pause()),
        ]:
            QShortcut(QKeySequence(key), self, activated=slot)
        self.timer = QTimer(self)
        self.timer.setInterval(8)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.worker = Renderer(opt)
        self.worker.ready.connect(self.ready)
        self.worker.result.connect(self.show_frame)
        self.worker.error.connect(self.error)
        self.timer.start()
        self.worker.start()
        self.update_controls()
        self.request()

    @property
    def track(self):
        return self.opt.tracks[self.mode]

    def build_transport(self, parent):
        layout = QVBoxLayout()
        layout.setContentsMargins(20, 11, 20, 14)
        layout.setSpacing(6)
        self.caption = label("Live controls", "Accent")
        self.hint = label("Drag to orbit    ·    Scroll to zoom    ·    Double-click to center", "Meta")
        self.counter = label("", "Value")
        layout.addLayout(row(self.caption, 1, self.hint))
        self.scrub = Scrubber(0, self.track.count - 1, 0, True)
        self.scrub.valueChanged.connect(self.seek)
        self.scrub.sliderPressed.connect(self.pause)
        self.scrub.marks = list(self.track.marks)
        layout.addWidget(self.scrub)
        self.go = button("Play", self.toggle, "Play or pause  ·  Space")
        self.go.setFixedWidth(72)
        self.go.setObjectName("Go")
        self.prev = button("‹", lambda: self.step(-1), "Previous frame  ·  Left")
        self.next = button("›", lambda: self.step(1), "Next frame  ·  Right")
        self.menu = QComboBox()
        self.menu.addItems([t.title for t in self.opt.tracks])
        self.menu.setMinimumWidth(193)
        self.menu.currentIndexChanged.connect(self.change_track)
        self.rates = QComboBox()
        self.rates.addItems(["1.0×", "0.5×", "0.25×", "0.1×"])
        self.rates.setMinimumWidth(68)
        for select in (self.menu, self.rates):
            select.setFocusPolicy(Qt.NoFocus)
        self.rates.currentIndexChanged.connect(self.retime)
        layout.addLayout(row(self.go, self.prev, self.next, self.menu, self.rates, 1, self.counter))
        parent.addLayout(layout)

    def add_control(self, lay, field):
        k, title, a, b = field
        n = scaled(k)
        reset = base().get(k, 0.0)
        sl = Scrubber(round(a * n), round(b * n), round(reset * n))
        sl.setToolTip("Right-click to reset")
        val = label(readable(k, reset), "Value")
        val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        val.setMinimumWidth(59)
        cap = label(title)
        cap.setMinimumWidth(95)
        lay.addLayout(row(cap, (sl, 1), val, gap=6))
        self.faders[k] = (sl, val)
        sl.valueChanged.connect(lambda v: self.adjust(k, v / n))

    def build_controls(self, lay):
        self.reset = button("Reset", self.clear, "Rest pose  ·  R")
        self.recall = button("Match capture", self.relock, "Compare at the original camera")
        self.recall.hide()
        lay.addLayout(row(label("POSE", "Section"), 1, self.recall, self.reset))
        self.pad = QWidget()
        grid = QGridLayout(self.pad)
        grid.setSpacing(6)
        grid.setContentsMargins(0, 0, 0, 0)
        for i, (title, key) in enumerate(PRESETS):
            p = button(title, lambda checked=False, k=key: self.preset(k))
            grid.addWidget(p, i // 3, i % 3)
        lay.addWidget(self.pad)
        lay.addWidget(rule())
        self.tabs = []
        self.pages = QStackedWidget()
        for j, (title, group) in enumerate(zip(["Face", "Eyes", "Mouth", "Camera"], FIELDS)):
            tab = button(title, lambda checked=False, w=j: self.open_page(w), "", True)
            self.tabs.append(tab)
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            pg = QWidget()
            line = QVBoxLayout(pg)
            line.setSpacing(10)
            line.setContentsMargins(0, 5, 4, 5)
            for field in group:
                self.add_control(line, field)
                if field[0] == "smile" and "joint_effort" in self.opt.ctx.calibration:
                    self.add_control(line, ("joy", "Laugh effort", 0, 1))
                    self.faders["joy"][0].setToolTip("Add range to an open smile. Right-click to reset.")
            if j == 2 and "sagittal" in self.opt.ctx.calibration:
                from .sagittal import CHANNELS, LIMITS

                line.addWidget(rule())
                line.addWidget(label("CHIN AND THROAT", "Section"))
                names = ("Chin down", "Chin back", "Throat down", "Throat back")
                for k, name, (lo, hi) in zip(CHANNELS, names, LIMITS):
                    self.add_control(line, (k, name, lo, hi))
            if j == 3:
                self.whole = button("Inspect whole head", self.fit_head,
                                    "Fixed wide lens, no portrait falloff  ·  H", True)
                self.whole.setChecked(self.opt.whole_head)
                line.addWidget(self.whole)
                line.addWidget(button("Center camera", self.home))
                line.addWidget(label("Drag on the portrait to turn the head.", "Meta"))
            line.addStretch()
            sc.setWidget(pg)
            self.pages.addWidget(sc)
        lay.addLayout(row(*[(p, 1) for p in self.tabs], gap=5))
        lay.addWidget(self.pages, 1)
        self.open_page(0)
        lay.addWidget(rule())
        self.flash = button("Blink", self.do_blink, "Close and reopen both eyes  ·  B")
        self.look = button("Center", self.center_eyes, "Center gaze")
        lay.addLayout(row(label("GAZE", "Section"), 1, self.look, self.flash))
        for field in GAZE:
            self.add_control(lay, field)
        self.footer = label("Right-click a slider to reset it.", "Meta")
        lay.addWidget(self.footer)

    def open_page(self, i):
        self.pages.setCurrentIndex(i)
        for j, b in enumerate(self.tabs):
            b.setChecked(i == j)

    def focus(self):
        self.full = self.focus_btn.isChecked()
        self.rail.setVisible(not self.full)
        self.focus_btn.setText("Controls" if self.full else "Focus")

    def compare_key(self):
        if self.track.blink or self.locked:
            self.diff.click()

    def compare(self):
        self.request()

    def fit_head(self):
        if self.locked:
            self.locked = False
        self.update_controls()
        self.request()

    def chapter(self, step):
        if self.track.tracked:
            return
        marks = self.track.marks
        if not marks:
            return
        self.pause()
        if step > 0:
            j = next((x for x in marks if x > self.frame_id), marks[0])
        else:
            j = next((x for x in reversed(marks) if x < self.frame_id), marks[-1])
        self.seek(j)

    def request(self):
        if self.shutting:
            return
        available = self.locked or self.track.blink
        self.diff.setVisible(available)
        whole = self.whole.isChecked() and not self.locked
        self.faders["zoom"][0].setEnabled(not whole)
        self.num += 1
        req = (
            self.num,
            self.mode,
            self.frame_id,
            dict(self.q),
            self.locked,
            self.opt.size,
            available and self.diff.isChecked(),
            whole,
        )
        self.worker.submit(req)

    def update_controls(self):
        self.setting = True
        try:
            for k, (sl, txt) in self.faders.items():
                v = self.q.get(k, 0.0)
                if k in PAIRS:
                    a = self.q.get(k + "_l", v)
                    b = self.q.get(k + "_r", v)
                    v = (a + b) * 0.5
                elif k[:-2] in PAIRS:
                    v = self.q.get(k, self.q.get(k[:-2], 0.0))
                if k == "yaw":
                    v = (v + 180.0) % 360.0 - 180.0
                sl.setValue(round(v * scaled(k)))
                txt.setText(readable(k, v))
                if k in PAIRS and abs(a - b) > 0.005:
                    txt.setText("L ≠ R")
            self.scrub.setValue(self.frame_id)
            fps = self.track.fps
            t = self.frame_id / fps
            position = f"{self.frame_id + 1} / {self.track.count}"
            if self.track.stereo is not None or self.track.neutral:
                self.counter.setText(f"View {position}")
            else:
                self.counter.setText(f"{t:05.2f} s  ·  {position}")
            if self.track.tracked:
                name = "Training view" if self.locked else "Captured pose · Free view"
                source = self.opt.captures.source_video(self.track, self.frame_id)
                if source is not None:
                    name += f"  ·  {source[0]} f{source[1]}"
            else:
                name = "Live controls" if self.isfree else self.track.score.labels[self.frame_id]
            self.caption.setText(name)
        finally:
            self.setting = False

    def change_track(self, k):
        self.pause()
        self.frame_id = 0
        self.mode = k
        self.diff.setChecked(False)
        self.orbit = None
        self.q = base()
        self.locked = self.track.tracked
        self.isfree = False
        self.setting = True
        self.scrub.marks = self.track.marks
        self.scrub.setMaximum(self.track.count - 1)
        self.setting = False
        for item in (self.pad, self.flash, self.look, *self.tabs[:3]):
            item.setEnabled(not self.track.tracked)
        for name, *_ in GAZE:
            self.faders[name][0].setEnabled(not self.track.tracked)
        self.recall.setVisible(self.track.tracked)
        self.reset.setText("Live" if self.track.tracked else "Reset")
        self.open_page(3 if self.track.tracked else 0)
        self.hint.setText(
            "Drag to detach the camera    ·    Double-click to match"
            if self.track.tracked
            else "Drag to hold a view    ·    Double-click to follow"
            if self.track.hold_view
            else "Drag to orbit    ·    Scroll to zoom    ·    Double-click to center"
        )
        self.seek(0)

    def pause(self):
        self.playing = False
        self.anim = None
        self.go.setText("Play")

    def toggle(self):
        if self.playing:
            self.pause()
        else:
            self.anim = None
            self.playing = True
            self.go.setText("Pause")
            self.retime()
            self.seek(self.frame_id)

    def retime(self, *_):
        self.tick0 = time.perf_counter()
        self.tick_index = self.frame_id
        self.factor = [1.0, 0.5, 0.25, 0.10][self.rates.currentIndex()]

    def step(self, d):
        self.pause()
        self.seek((self.frame_id + d) % self.track.count)

    def seek(self, i):
        if self.setting:
            return
        self.frame_id = i
        self.isfree = False
        if not self.track.tracked:
            self.q = self.track.controls(i)
            if self.orbit:
                self.q.update(self.orbit)
        self.update_controls()
        self.request()

    def tick(self):
        t = time.perf_counter()
        if not self.live:
            return
        if self.playing:
            t = (t - self.tick0) * self.factor
            i = (self.tick_index + int(t * self.track.fps)) % self.track.count
            if i != self.frame_id:
                self.seek(i)
        elif self.anim is not None:
            then, steps = self.anim
            elapsed = t - then
            a = steps[0][1]
            for stop, b in steps[1:]:
                if elapsed < stop:
                    u = max(0.0, elapsed / stop)
                    self.q = mixed(a, b, u * u * (3.0 - 2.0 * u))
                    break
                elapsed -= stop
                a = b
            else:
                self.q = steps[-1][1]
                self.anim = None
            self.update_controls()
            self.request()
        elif t - self.lap > 1.25 and self.draws:
            self.speed.setText(f"{self.last[-1]:.1f} ms" if self.last else "")
            self.draws = 0
            self.lap = t

    def manual(self):
        if not self.track.tracked:
            self.pause()
            self.isfree = True
        self.locked = False

    def relock(self):
        if self.track.tracked:
            self.q = base()
            self.locked = True
            self.whole.setChecked(False)
            self.update_controls()
            self.request()

    def camera(self, **change):
        if self.track.hold_view and not self.isfree:
            self.q.update(change)
            self.orbit = {k: self.q[k] for k in base()}
        else:
            self.manual()
            self.q.update(change)
        self.update_controls()
        self.request()

    def home(self):
        if self.track.tracked:
            return self.relock()
        self.orbit = None
        if self.track.hold_view and not self.isfree:
            return self.seek(self.frame_id)
        self.manual()
        self.q.update(base())
        self.update_controls()
        self.request()

    def adjust(self, k, v):
        if self.setting:
            return
        if k == "zoom":
            self.whole.setChecked(False)
        if k in base():
            return self.camera(**{k: v})
        if self.track.tracked:
            return
        self.manual()
        if k in PAIRS:
            self.q.pop(k + "_l", None)
            self.q.pop(k + "_r", None)
        self.q[k] = v
        self.update_controls()
        self.request()

    def turn(self, dx, dy):
        self.camera(
            yaw=(self.q["yaw"] + dx + 180.0) % 360.0 - 180.0,
            pitch=max(-65.0, min(65.0, self.q["pitch"] + dy)),
        )

    def zoom(self, steps):
        z = self.last[0][3]["zoom"] if self.whole.isChecked() and self.last else self.q["zoom"]
        self.adjust("zoom", max(0.62, min(1.78, z * 1.08**steps)))

    def center_eyes(self):
        if self.track.tracked:
            return
        self.manual()
        self.q.update(gaze_x=0.0, gaze_y=0.0)
        self.update_controls()
        self.request()

    def do_blink(self):
        if self.track.tracked:
            return
        self.manual()
        z = self.q.copy()
        a = dict(z, blink_l=1.0, blink_r=1.0)
        self.anim = (time.perf_counter(), [(0.0, z), (0.09, a), (0.055, a), (0.175, z)])

    def clear(self):
        self.orbit = None
        if self.track.tracked:
            self.menu.setCurrentIndex(0)
        self.manual()
        self.q = base()
        self.frame_id = 0
        self.update_controls()
        self.request()

    def preset(self, key):
        if self.track.tracked:
            self.menu.setCurrentIndex(0)
        self.manual()
        a = {k: self.q[k] for k in base()}
        a.update(cases()[key])
        self.anim = (time.perf_counter(), [(0.0, self.q.copy()), (0.32, a)])

    def ready(self, attrs):
        self.hardware.setText(attrs["device"])
        self.modelname.setText(f"{attrs['count']:,} GAUSSIANS")
        self.lap = time.perf_counter()
        self.live = True
        if self.playing:
            self.retime()

    def error(self, s):
        self.live = False
        self.pause()
        self.view.info = s[-630:]
        self.view.update()
        self.failed = True
        if self.opt.test:
            self.close()
        else:
            QMessageBox.critical(self, "Could not render the actor", s[-1400:])

    def show_frame(self, data):
        if self.shutting:
            return
        request, y, z, residual, ms = data
        _num, k, _i, q, locked, _n, inspect, whole, edge = request
        if k != self.mode or locked != self.locked:
            return
        if whole != (self.whole.isChecked() and not self.locked):
            return
        if inspect != ((self.track.blink or locked) and self.diff.isChecked()):
            return
        self.draws += 1
        t = time.perf_counter()
        elapsed = t - self.lap
        if elapsed > 0.56:
            if self.draws > 2:
                self.speed.setText(f"{self.draws / elapsed:.1f} fps   ·   {ms:.1f} ms")
            else:
                self.speed.setText(f"{ms:.1f} ms")
            self.lap = t
            self.draws = 0
        self.last = data
        if whole:
            self.faders["zoom"][1].setText(readable("zoom", q["zoom"]))
            status = "Edge contact" if edge >= 0.5 / 255 else "Whole head"
            self.hint.setText(f"{status}   ·   H to return to portrait")
        elif locked:
            self.hint.setText("Drag to detach   ·   H for whole head")
        else:
            self.hint.setText("Drag to orbit   ·   Scroll to zoom   ·   H for whole head")
        self.save.setEnabled(True)
        self.view.rendered = y
        self.view.reference = z
        self.view.residual = residual
        self.view.blink_pair = self.track.blink
        self.view.update()
        if self.opt.test:
            QTimer.singleShot(0, self.check)

    def export(self):
        if not self.last:
            return
        req, y, _z, _residual, _ms = self.last
        _, k, i, q, locked, _n, inspect, whole, edge = req
        out = self.opt.out
        try:
            out.mkdir(parents=True, exist_ok=True)
            path = out / time.strftime("frame-%Y%m%d-%H%M%S-")
            path = path.with_name(path.name + str(time.time_ns() % 1000000000))
            if not y.save(str(path.with_suffix(".png"))):
                raise OSError("Could not write PNG")
            track = self.opt.tracks[k]
            source = self.opt.captures.source_video(track, i) if track.tracked else None
            info = {
                **self.opt.actor_record,
                "model": str(self.opt.ctx.checkpoint),
                "actions": str(self.opt.ctx.actions),
                "size": y.width(),
                "motion": track.title,
                "index": i,
                "controls": q,
                "tracked": track.tracked,
                "descriptor": str(self.opt.captures.path) if track.tracked else None,
                "source_index": self.opt.captures.source_index(track, i) if track.tracked else None,
                "source_video": source[0] if source is not None else None,
                "source_video_frame": source[1] if source is not None else None,
                "stereo_group": track.stereo,
                "driver_index": track.start + i if track.tracked and not track.neutral else None,
                "matched": locked,
                "inspection": inspect,
                "accelerate": self.opt.accelerate,
                "reuse": self.opt.reuse,
                "integrate": True,
                "base": None if locked or whole else 3,
                "whole_head": whole,
                "edge_alpha": edge,
                "torso": "unified",
            }
            path.with_suffix(".json").write_text(json.dumps(info, indent=2))
            self.footer.setText("Saved native RGB and pose.")
            self.footer.setToolTip(str(path.parent))
            print("saved", path)
        except (OSError, TypeError, ValueError) as e:
            if self.opt.test:
                raise
            QMessageBox.warning(self, "Could not save the frame", str(e))

    def closeEvent(self, event):
        self.shutting = True
        self.timer.stop()
        self.worker.stop()
        self.worker.wait()
        event.accept()

    def check(self):
        """Run the offscreen playback test only when its requested pose has arrived."""
        if self.shutting or not self.last or self.anim:
            return
        req = self.last[0]
        if req[0] != self.num and not self.playing:
            return
        if self.test_phase < 0:
            self.exercise = self.exercise_studio()
        self.test_phase += 1
        print(
            "phase",
            self.test_phase,
            "track",
            self.mode,
            "frame",
            req[2],
            "matched",
            req[4],
            "ms",
            round(self.last[-1], 2),
            flush=True,
        )
        try:
            next(self.exercise)
        except StopIteration:
            self.test_pass = True
            self.close()

    def exercise_studio(self):
        def grab(name):
            if not self.grab().save(str(self.opt.out / (name + ".png"))):
                raise OSError(name)

        def require(ok, message):
            if not ok:
                raise RuntimeError(f"Studio test phase {self.test_phase}: {message}")

        require(self.last[1].width() == self.opt.size and self.last[2] is None, "rest frame")
        grab("rest")
        if not self.whole.isChecked():
            self.whole.click()
            yield
        require(self.last[0][7] and self.last[0][8] < 0.5 / 255, "whole head edge clearance")
        grab("whole-head")
        self.whole.click()
        yield
        require(self.last[0][8] is None, "portrait restored")
        if "joint_effort" in self.opt.ctx.calibration:
            for key in ("jaw", "smile", "joy"):
                self.faders[key][0].setValue(1000)
            yield
            require(self.q.get("joy") == 1.0, "laugh effort slider")
            grab("effort")
            self.clear()
            yield
            require(self.faders["joy"][0].value() == 0, "laugh effort reset")
        if "sagittal" in self.opt.ctx.calibration:
            self.open_page(2)
            self.faders["chin_back_mm"][0].setValue(300)
            self.faders["neck_down_mm"][0].setValue(-100)
            yield
            require(self.q.get("chin_back_mm") == 3. and self.q.get("neck_down_mm") == -1.,
                    "independent chin and throat")
            self.clear()
            yield
            require(self.faders["chin_back_mm"][0].value() == 0, "chin travel reset")
        self.preset("lift")
        yield
        require(self.q["brow"] == 1.0, "raised brow")
        self.faders["blink"][0].setValue(500)
        yield
        require(self.q.get("blink") == 0.5, "blink slider")
        grab("half")
        self.open_page(1)
        self.faders["blink_l"][0].setValue(1000)
        self.turn(-23.0, -4.0)
        self.zoom(1)
        yield
        require(self.faders["blink_r"][0].value() == 500, "independent eyelid")
        grab("rotate")
        self.clear()
        self.preset("grin")
        yield
        require(self.q["smile"] == 1.0, "grin preset")
        self.export()
        self.focus_btn.click()
        self.do_blink()
        yield
        require(self.full, "focus view")
        grab("focus")
        self.focus_btn.click()
        self.resize(1024, 670)
        self.menu.setCurrentIndex(1)
        self.rates.setCurrentIndex(1)
        self.open_page(2)
        self.seek(522)
        self.toggle()
        while self.last[0][1] != 1 or self.last[0][2] < 528:
            yield
        self.pause()
        grab("small")
        self.open_page(0)
        self.resize(1480, 946)
        self.menu.setCurrentIndex(2)
        self.seek(952)
        yield
        require(
            not self.locked and self.last[2] is None and self.q["yaw"] == 24.0 and self.q["jaw"] > 0.75,
            "moving jaw cue",
        )
        grab("study")
        self.menu.setCurrentIndex(3)
        self.seek(952)
        yield
        require(self.q["yaw"] == 0.0 and self.q["pitch"] == 0.0, "fixed camera")
        grab("study-fixed")
        self.turn(38.0, -15.0)
        self.seek(1320)
        yield
        require(
            self.q["yaw"] == 38.0 and self.q["pitch"] == -15.0 and self.q["pucker"] > 0.98,
            "sustained pucker on orbit",
        )
        grab("study-orbit")
        self.home()
        yield
        require(self.q["yaw"] == 0.0 and self.q["pitch"] == 0.0, "camera return")
        self.menu.setCurrentIndex(4)
        self.seek(202)
        yield
        require(self.q["jaw"] > 0.99 and self.q["yaw"] == 24.0 and self.last[2] is None, "held jaw")
        grab("sustained")
        self.menu.setCurrentIndex(5)
        self.compare_key()
        self.seek(36)
        yield
        _, y, z, residual, _ = self.last
        require(z is not None and z != y and residual is not None and self.q["blink"] == 0.5, "half blink")
        grab("half-residual")
        self.chapter(1)
        yield
        require(
            self.frame_id == 155 and self.q["yaw"] == -30.0 and self.last[1] == self.last[2],
            "matched rest reference",
        )
        self.seek(229)
        self.turn(12.0, 0.0)
        yield
        require(
            abs(self.q["yaw"] + 18.0) < 0.001 and self.q["blink"] == 1.0 and self.last[3] is not None,
            "oblique blink",
        )
        grab("blink-oblique")
        for k, t in enumerate(self.opt.tracks):
            if not t.tracked:
                continue
            self.menu.setCurrentIndex(k)
            self.step(-1)
            yield
            _, y, z, _, _ = self.last
            require(
                self.frame_id == t.count - 1
                and z is not None
                and z.width() == self.opt.captures.side
                and z.size() == y.size(),
                "source frame and native render",
            )
            self.seek(t.count // 2)
            self.compare_key()
            yield
            require(self.last[3] is not None, "source difference")
            grab(f"capture-{k}-difference")
            # Retain a lossless native frame for comparison to batch replay.
            name = f"capture-{k}-frame-{self.frame_id}.png"
            require(self.last[1].save(str(self.opt.out / name)), "native comparison frame")
            self.turn(24.0, 8.0)
            self.step(1)
            yield
            require(
                self.last[2] is None and self.last[3] is None and self.last[0][3]["yaw"] == 24.0,
                "free camera detaches from reference",
            )
            self.home()
            yield
            require(self.last[2] is not None and self.last[3] is not None, "matched camera restored")
            self.compare_key()
            yield
            grab(f"capture-{k}")
        self.menu.setCurrentIndex(0)
        self.clear()
        yield
        require(self.q == base() and self.mode == 0, "reset")
