"""Standard control schedules, turnaround trajectories, and blink sweeps.

Angles are in degrees; facial controls are normalized semantic channels.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator


def interp(a: dict[str, float], b: dict[str, float], n: int, linear: bool = False):
    keys = set(a) | set(b)
    for t in np.arange(1, n + 1) / n:
        s = t if linear else t * t * t * (10 + t * (-15 + 6 * t))
        yield {k: float(a.get(k, 0.0) * (1.0 - s) + b.get(k, 0.0) * s) for k in keys}


class Score:
    def __init__(self, fps: int = 60):
        self.fps = fps
        self.seq: list[dict[str, float]] = []
        self.last: dict[str, float] = {}
        self.parts: dict[str, int] = {}
        self.title = "rest"
        self.labels: list[str] = []

    def chapter(self, name: str) -> "Score":
        self.title = name
        self.parts[name] = len(self.seq)
        return self

    def then(self, duration: float, replace: bool = False, linear: bool = False, **kwargs: float) -> "Score":
        a = self.last
        b = {} if replace else a.copy()
        b.update(kwargs)
        for v in interp(a, b, int(round(self.fps * duration)), linear):
            self.seq.append(v)
            self.labels.append(self.title)
        self.last = {k: float(v) for k, v in b.items() if v != 0.0}
        return self

    def rest(self, t: float = 0.45) -> "Score":
        return self.then(t, True)

    def hold(self, t: float = 0.30) -> "Score":
        return self.then(t)

    def blink(self, side: str = "", effort: float = 0.0) -> "Score":
        kw = {"blink" + side: 1.0, "squint" + side: effort}
        self.then(0.10, **kw).hold(0.055)
        self.then(0.185, **{k: 0.0 for k in kw})
        return self

    def part(self, label: str) -> slice:
        idx = [i for i, s in enumerate(self.labels) if s == label]
        return slice(min(idx), max(idx) + 1)


def play(fps: int = 60) -> Score:
    s = Score(fps)
    s.chapter("Lower lid").hold(0.4).then(0.58, squint=0.75).hold().then(0.62, yaw=-27, pitch=5).hold(0.16).rest(0.62)
    s.chapter("Closure").then(0.25, blink=0.78, linear=True).hold(0.36).then(0.14, blink=1.0).hold(0.21).then(0.32, blink=0.0, linear=True).hold(0.34)
    s.chapter("Brow").then(0.45, brow=1.0, wide=0.8).hold(0.42).then(0.40, brow=0.28, wide=0.14).then(0.34, brow=-0.9, nose=1.0).hold(0.30).rest()
    s.chapter("Smile").then(0.50, smile=1.0).hold(0.50).then(0.72, smile=-0.90).hold(0.35)
    s.chapter("Open and reverse").then(0.54, jaw=1.0).hold(0.35).then(0.42, smile=0.68).hold(0.52).then(0.43, smile=-0.95).hold(0.31)
    s.chapter("Rounded lips").then(0.53, pucker=1.0).hold().then(0.54, smile=0.0, jaw=0.19).hold(0.34)
    s.chapter("Gaze").then(0.19, gaze_y=-23.0).hold(0.37).then(0.17, gaze_x=21.0, gaze_y=-15.0).hold(0.22).then(0.17, gaze_x=-5.0, gaze_y=-8.0).hold(0.34)
    s.then(0.14, gaze_x=-28.0, gaze_y=6.0).hold(0.25).then(0.14, gaze_x=27.0, gaze_y=4.0).hold(0.30).then(0.20, gaze_x=0.0, gaze_y=0.0)
    s.chapter("Held lips").blink().hold(0.27).then(0.75, yaw=-34.0, pitch=7.0).then(1.10, yaw=32.0, pitch=-7.0).then(0.76, yaw=0.0, pitch=0.0).rest(0.45)
    s.chapter("Open jaw").hold(0.28).then(0.53, jaw=0.97).hold(0.15).then(0.26, jaw=0.79).hold(0.25)
    s.chapter("Held jaw 79%").then(0.48, smile=1.0, linear=True).hold(0.55).then(0.64, yaw=34.0, pitch=-7.0).hold(0.65)
    s.then(0.88, yaw=-19.0, pitch=4.0).hold(0.55)
    s.chapter("Held smile").then(0.58, jaw=0.3, linear=True).hold(0.28).then(0.37, jaw=0.0).hold(0.41).then(0.61, yaw=0.0, pitch=0.0).rest(0.53)
    s.chapter("Effort").then(0.31, snarl=1.0).hold(0.38).then(0.20, blink=1.0, squint=0.84).hold(0.18).then(0.24, snarl=0.0, jaw=0.72).hold(0.29).rest(0.38)
    s.chapter("Asymmetry").then(0.25, blink_l=1.0, squint_l=1.0, smile=0.39, mouth_x=0.40).hold(0.45).then(0.38, blink_l=0.0, squint_l=0.0, mouth_x=0.0, smile=0.0)
    s.then(0.25, blink_r=1.0, squint_r=1.0, smile=0.39, mouth_x=-0.40).hold(0.45).rest(0.41)
    s.chapter("Bite").then(0.26, jaw=0.87, smile=0.23).hold(0.21).then(0.25, jaw=0.59, smile=1.0, squint=0.47).hold(0.18)
    s.then(0.25, snarl=0.95, squint=0.7).hold(0.20).then(0.22, blink=1.0, snarl=0.0, pucker=0.93, jaw=0.11).hold(0.13)
    s.then(0.24, pucker=0.0, smile=1.0, jaw=0.52, squint=0.81).hold(0.31).rest(0.5)
    s.chapter("Release").hold(0.25).blink().hold(0.6)
    return s


def rotate(fps: int = 60) -> Score:
    s = Score(fps)
    s.chapter("Neutral orbit").hold(0.35).then(9.0, yaw=360.0, linear=True).hold(0.25)
    s.last = {}
    s.chapter("Above and below").then(1.1, pitch=-46.0, yaw=18.0).then(1.85, pitch=47.0, yaw=-26.0).rest(0.92)
    for name, values in [
        ("Closure", dict(blink=1.0)),
        ("Grin", dict(jaw=0.79, smile=1.0)),
        ("AA", dict(jaw=1.0)),
        ("Pucker", dict(jaw=0.25, pucker=1.0)),
    ]:
        s.chapter(name).then(0.42, **values).then(0.97, yaw=-66.0, pitch=-11.0).then(2.16, yaw=66.0, pitch=13.0, linear=True).then(0.97, yaw=0.0, pitch=0.0).rest()
    return s


def cases() -> dict[str, dict[str, float]]:
    return {
        "rest": {},
        "lid": dict(squint=0.75),
        "blink": dict(blink=1.0),
        "wink": dict(blink_l=1.0),
        "squeeze": dict(blink_l=1.0, squint_l=1.0),
        "squeeze_r": dict(blink_r=1.0, squint_r=1.0),
        "lift": dict(brow=1.0, wide=0.9),
        "furrow": dict(nose=0.86, brow=-0.98),
        "smile": dict(smile=1.0),
        "frown": dict(smile=-1.0),
        "wide": dict(jaw=1.0),
        "mid": dict(jaw=0.42),
        "open": dict(jaw=0.79),
        "laugh": dict(jaw=1.0, smile=0.68),
        "grin": dict(jaw=0.79, smile=1.0),
        "bite": dict(jaw=0.54, smile=1.0),
        "pucker": dict(pucker=1.0),
        "round": dict(jaw=1.0, pucker=1.0),
        "anger": dict(snarl=1.0),
        "grimace": dict(grit=1.0),
        "up": dict(gaze_y=-24.0),
        "down": dict(gaze_y=20.0),
        "left": dict(gaze_x=-29.0),
        "right": dict(gaze_x=32.0),
        "tongue": dict(jaw=0.68, tongue=0.75),
    }


def sustained(fps: int = 60, yaw: float = 24.0, pitch: float = -12.0) -> Score:
    """Benchmark gestures with uninterrupted camera and independent jaw aperture."""
    z = Score(fps)
    z.last = dict(yaw=yaw, pitch=pitch, smile=-1.0)
    z.chapter("Downturned corners").hold(0.92)
    z.chapter("Open").then(0.73, jaw=0.61, linear=True).then(0.48, jaw=1.0, linear=True).hold(0.79)
    z.chapter("Reverse").then(0.44, smile=1.0, linear=True).hold(0.31)
    z.then(0.42, smile=-1.0, linear=True).hold(1.35)
    z.chapter("Round").then(0.47, pucker=1.0, linear=True).hold(0.62)
    z.chapter("Lower lid").then(0.45, squint=0.75).hold(0.20).then(0.41, squint=0.0)
    z.chapter("Sealed lids").then(0.24, blink=1.0, linear=True).hold(0.31).then(0.32, blink=0.0, linear=True)
    z.chapter("Release").then(0.58, smile=0.0, pucker=0.0, jaw=0.0).hold(0.48)
    return z


_REVERSAL_EXACT = (
    (16.216, -1.0), (16.294, -0.59), (16.346, 0.0), (16.371, 0.24),
    (16.436, 0.65), (16.526, 1.0), (17.029, 1.0), (17.069, 0.91),
    (17.101, 0.65), (17.146, 0.18), (17.167, 0.0), (17.223, -0.40),
    (17.378, -1.0),
)

_REVERSAL_BALANCED = (
    (16.21609, -1.0), (16.29422, -0.59), (16.33121, 0.0), (16.37150, 0.24),
    (16.44009, 0.65), (16.52944, 1.0), (17.01925, 1.0), (17.053, 0.91),
    (17.09329, 0.65), (17.15700, 0.18), (17.18583, 0.0), (17.22203, -0.40),
    (17.378, -1.0),
)


def retime(score: Score, *, exact: bool = False) -> Score:
    """Apply smooth PCHIP timing to the open-jaw smile/frown reversal interval."""
    t, v = np.asarray(_REVERSAL_EXACT if exact else _REVERSAL_BALANCED).T
    curve = PchipInterpolator(np.r_[16.0, t, 17.55], np.r_[-1.0, v, -1.0])
    frames = np.arange(len(score.seq))
    times = frames / score.fps
    ids = frames[(times >= 16.05) & (times <= 17.50)]
    if not len(ids) or any(score.seq[i].get("jaw") != 1.0 for i in ids):
        raise ValueError("Expected the 39 s open-jaw hold score")
    for i, val in zip(ids, curve(times[ids])):
        score.seq[i] = dict(score.seq[i], smile=float(np.clip(val, -1.0, 1.0)))
    return score


def alma(fps: int = 60, first_read: bool = False, *, reversal: str = "balanced") -> Score:
    """39-second comprehensive facial control study (squint, lids, brow, jaw-held reversal, gaze, blink, orbit)."""
    s = Score(fps)

    def to(end: float, linear: bool = False, **values: float) -> Score:
        n = round(end * fps) - len(s.seq)
        assert n > 0
        return s.then(n / fps, linear=linear, **values)

    s.chapter("Turn")
    to(0.10)
    to(1.40, yaw=32.0)
    to(2.89, yaw=17.0, pitch=-5.0)
    s.chapter("Squint")
    to(3.17)
    to(3.53, True, squint=0.75)
    to(3.67, True, squint=1.0)
    to(3.96)
    to(4.44, True, squint=0.0)
    s.chapter("Lids")
    to(5.14, blink=0.01)
    to(5.43, True, blink=0.78)
    to(5.60, True, blink=1.0)
    to(5.92)
    to(6.16, True, blink=0.36)
    to(6.40, True, blink=0.0)
    to(6.92)
    s.chapter("Brow lift")
    to(7.25)
    to(7.75, True, brow=1.0, wide=0.77)
    to(7.93)
    to(8.55, True, brow=0.45, wide=0.10)
    to(8.83, True, brow=-0.07, wide=0.0)
    s.chapter("Nose")
    to(9.15)
    to(9.63, True, nose=0.72)
    to(10.11)
    to(10.71, True, nose=0.0, brow=0.0)
    to(11.40, pitch=-12.0, yaw=24.0)
    s.chapter("Closed smile")
    to(11.84)
    to(12.26, True, smile=0.91)
    to(12.74)
    to(13.30, True, smile=-1.0)
    a = sustained(fps)
    for i in range(round(6.55 * fps)):
        k = min(i, a.parts["Lower lid"] - 1)
        title = a.labels[k]
        if not i or title != s.labels[-1]:
            s.chapter(title)
        s.seq.append(a.seq[k])
        s.labels.append(title)
    s.last = s.seq[-1].copy()
    to(20.39)
    to(21.24, yaw=-4.0, pitch=0.0)
    s.chapter("Held mouth")
    to(23.26)
    if first_read:
        to(23.82, gaze_x=16.0, gaze_y=4.0)
        to(24.82, gaze_x=7.0, gaze_y=20.0)
        to(25.17)
        to(25.62, gaze_x=-7.0, gaze_y=1.0)
        to(26.14, gaze_x=-3.0, gaze_y=-21.0)
        to(26.49)
        to(27.20, gaze_x=20.0, gaze_y=-6.0)
        to(27.85, gaze_x=8.0, gaze_y=-5.0)
        to(28.42, gaze_x=-3.0, gaze_y=3.0)
        to(29.05)
    else:
        knots = np.asarray(
            [
                [23.26, 0.0, 0.0], [23.61, 0.0, 0.0], [23.88, -3.0, -11.0],
                [24.04, 0.0, -21.0], [24.19, 6.0, -23.0], [24.35, 13.0, -17.0],
                [24.50, 21.0, -9.0], [24.58, 23.0, -1.0], [24.66, 20.0, 10.0],
                [24.81, 8.0, 20.0], [24.97, -2.0, 20.0], [25.12, -13.0, 19.0],
                [25.28, -21.0, 15.0], [25.44, -23.0, 12.0], [25.59, -24.0, 5.0],
                [25.66, -24.0, -1.0], [25.82, -22.0, -10.0], [25.98, -16.0, -18.0],
                [26.13, -3.0, -21.0], [26.36, 8.0, -21.0], [26.52, 18.0, -12.0],
                [26.67, 21.0, -4.0], [26.83, 9.0, 4.0], [26.98, 0.0, 11.0],
                [27.14, -6.0, 12.0], [27.29, -14.0, 5.0], [27.45, -13.0, -3.0],
                [27.60, -6.0, -12.0], [27.76, 5.0, -15.0], [27.91, 8.0, -5.0],
                [28.14, -2.0, 2.0], [28.38, -3.0, 3.0], [29.05, -3.0, 3.0],
            ]
        )
        curve = PchipInterpolator(knots[:, 0], knots[:, 1:], axis=0)
        for end in range(len(s.seq) + 1, round(29.05 * fps) + 1):
            gx, gy = curve(end / fps)
            s.then(1.0 / fps, gaze_x=float(gx), gaze_y=float(gy))
    s.chapter("Blink during hold")
    to(29.38, True, blink=1.0)
    to(29.67)
    to(30.34, True, blink=0.0)
    to(31.09)
    s.chapter("Orbit during hold")
    to(32.87, yaw=-18.0)
    to(34.42, yaw=25.0)
    to(36.89, yaw=-2.0)
    to(37.46)
    s.chapter("Return")
    to(38.5, smile=0.0, jaw=0.0, pucker=0.0, gaze_x=0.0, gaze_y=0.0, yaw=0.0)
    to(39.0)
    if reversal == "legacy":
        return s
    if reversal not in ("measured", "balanced"):
        raise ValueError(f"Unknown reversal timing: {reversal!r}")
    return retime(s, exact=(reversal == "measured"))


def laugh_effort(fps: int = 60) -> Score:
    """Exercise the calibrated extension without altering the comparison scores."""
    s = Score(fps)
    s.chapter("Open smile").hold(0.32).then(0.62, jaw=1.0).then(0.56, smile=1.0).hold()
    s.chapter("Laugh effort").then(0.65, joy=1.0, linear=True).hold(0.25).blink().hold(0.2)
    s.chapter("Hold and turn").then(0.75, yaw=-36.0, pitch=-18.0).hold(0.35)
    s.then(1.2, yaw=36.0, pitch=-18.0).hold(0.35).then(0.68, yaw=0.0, pitch=0.0)
    s.chapter("Opposing gesture").then(0.36, pucker=0.45).hold(0.12).then(0.36, pucker=0.0)
    s.chapter("Release").then(0.65, joy=0.0, linear=True).hold(0.25).rest(0.72).hold(0.32)
    return s


def closure(fps: int = 60) -> Score:
    """Fixed-camera reversible blink sweeps across 0 deg and +/-30 deg yaw."""
    q = Score(fps)
    for pose, controls in [
        ("Blink", {}),
        ("Gaze up", dict(gaze_y=-23.0)),
        ("Raised brow", dict(brow=1.0, wide=0.71)),
        ("Gaze right", dict(gaze_x=32.0, gaze_y=-13.0)),
        ("Wink", dict(smile=0.64)),
    ]:
        for yaw in (0, -30, 30):
            q.last = dict(controls, yaw=yaw, zoom=0.94)
            q.chapter(f"{pose}   ·   {yaw:+d}°").hold(0.25)
            k = "blink_l" if pose == "Wink" else "blink"
            for t in (0.5, 1.0, 0.5, 0.0):
                q.then(20 / 60, linear=True, **{k: t}).hold(0.25)
    return q
