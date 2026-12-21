"""Frame-independent actor-calibrated semantic and OpenXR-68 controller."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .corner_motion import add_companion, corner_command, validate_corners

CHANNELS = (
    "jaw", "smile", "pucker", "blink_l", "blink_r", "squint_l", "squint_r",
    "brow_l", "brow_r", "wide_l", "wide_r", "nose", "snarl", "gaze_x", "gaze_y",
    "mouth_x", "jaw_x", "tongue", "lips", "puff", "suck", "press", "funnel", "grit",
)
PAIRS = ("blink", "squint", "brow", "wide")
NAMES = CHANNELS + PAIRS


def lerp(a, b, w):
    return a + w * (b - a)


def _ease_f(x: float) -> float:
    u = max(0.0, min(1.0, float(x)))
    return u * u * (3.0 - 2.0 * u)


def curve(x, xs, vals):
    j = min(max(np.searchsorted(xs, x, side="right") - 1, 0), len(xs) - 2)
    dx = xs[j + 1] - xs[j]
    u = np.clip((x - xs[j]) / dx, 0.0, 1.0)

    def tangent(i):
        a, b = max(i - 1, 0), min(i + 1, len(xs) - 1)
        return dx * 0.88 * (vals[b] - vals[a]) / (xs[b] - xs[a])

    return lerp(vals[j], vals[j + 1], u * u * (3.0 - 2.0 * u)) + u * (1.0 - u) * ((1.0 - u) * tangent(j) - u * tangent(j + 1))


def _hermite(x, axis, points):
    i = max(0, min(len(axis) - 2, int(np.searchsorted(axis, x, side="right") - 1)))
    lo, hi = axis[i : i + 2]
    d = hi - lo
    t = (x - lo) / d
    a, b = points[i], points[i + 1]

    def slope(k):
        x0, y0 = max(0, k - 1), min(len(axis) - 1, k + 1)
        return (points[y0] - points[x0]) * (d / (axis[y0] - axis[x0]))

    return a + (b - a) * (t * t * (3.0 - 2.0 * t)) + t * (1.0 - t) * ((1.0 - t) * slope(i) - t * slope(i + 1))


def _smooth_signed(s: float) -> float:
    width = 0.24 if s < 0.0 else 0.68
    x = abs(s) / width
    if x >= 1.0:
        return s
    return s * (1.0 - (1.0 - x) ** 2.5)


def _coupling_apply(D: dict, e: np.ndarray, j: float, s: float) -> np.ndarray:
    if s <= 0.0:
        return e
    col = _hermite(j, D["jaw_knots"], D["jaw_surface"])
    delta = _hermite(s, D["smile_knots"], col)
    out = e.copy()
    if "jaw_from_rest" in D:
        a = curve(j, [0.0, 0.42, 1.0], [np.zeros_like(D["jaw_mid"]), D["jaw_mid"], D["jaw_full"]])
        out[200:382] = a[200:382] + delta
    else:
        out[200:382] += delta
    return out


def _signed_smile(j: float, s: float, *, release: bool = False) -> float:
    start = s
    if release:
        if s <= 0.0:
            return _smooth_signed(s)
        # Keep the positive pose path. A compact change of speed gives zero
        # slope at the join and unit slope at full effort for every aperture.
        start -= s * (1.0 - s) ** 2 / (1.0 + 8.0 * s)
    return lerp(start, _smooth_signed(s), _ease_f((j - 0.55) / 0.36))


def _hinge_amount(j: float, s: float, p: float = 0.0, tongue: float = 0.0) -> float:
    if s <= 0.0 or j <= 0.79 or p >= 0.70 or tongue >= 1.0:
        return 0.0
    t = (j - 0.79) / 0.21
    opening = t * t * (2.0 - t)
    smile = s * s * (2.0 - s)
    free = (1.0 - _ease_f(p / 0.70)) * (1.0 - _ease_f(tongue))
    return opening * smile * free


def _hinge_apply(e: np.ndarray, axis: np.ndarray, j: float, s: float, p: float = 0.0, tongue: float = 0.0) -> np.ndarray:
    amount = _hinge_amount(j, s, p, tongue)
    if amount == 0.0:
        return e
    y = e.copy()
    y[200:382] += axis * amount
    return y


def _purse_apply(D: dict, e: np.ndarray, j: float, s: float, p: float) -> np.ndarray:
    if p <= 0.0:
        return e
    curves = _hermite(j, D["purse_knots"], D["purse_lower"])
    target = curves[0] + max(0.0, -s) * curves[1] + max(0.0, s) * curves[2]
    z = e.copy()
    z[200:382] += p * (target - e[200:382])
    return z


def _gaze_follow_apply(B: np.ndarray, x: float, y: float) -> np.ndarray:
    up, dn, left, right, dl, dr = B
    h = _ease_f(-y / 29.0)
    d = _ease_f(y / 24.0)
    l = _ease_f(-x / 40.0)
    r = _ease_f(x / 35.0)
    side = l * left + r * right
    ul = (up + 0.32 * left).clip(-3.49, 3.49)
    ur = (up + 0.32 * right).clip(-3.49, 3.49)
    top = (1.0 - l - r) * up + l * ul + r * ur
    bottom = (1.0 - l - r) * dn + l * dl + r * dr
    return (1.0 - h - d) * side + h * top + d * bottom


def _blink_follow_combine(D: dict, sl: slice, z: np.ndarray, x: float, y: float, blink: float, squint: float, brow: float) -> np.ndarray:
    h = _ease_f((-y - 3.0) / 11.0) * (1.0 - _ease_f((-y - 18.0) / 8.0))
    k = _ease_f((abs(x) - 4.0) / 16.0)
    lateral = 1.0 - _ease_f((abs(x) - 23.0) / 12.0)
    active = h * (0.54 + 0.46 * k) * lateral
    contact = 1.0 - _ease_f((blink - 0.49) / 0.285)
    z = z + (active * contact * (1.0 - squint) * (1.0 - abs(brow) ** 2)) * D["blink_follow"][sl]
    finish = float(D.get("lash_finish", 0.45))
    onset = finish * _ease_f((blink - 0.63) / 0.16) * (1.0 - squint) * (1.0 - abs(brow))
    end = (1.0 - squint) * D["blink"][sl] + squint * D["squeeze"][sl]
    return z + onset * (end - z) if blink < 1.0 else z


def _squint_combine(D: dict, sl: slice, z: np.ndarray, sq: float, close: float) -> np.ndarray:
    if sq <= 0.0:
        return z
    partial = D["squint_partial"][sl]
    contact = D["squint_contact"][sl]
    if "squint_open" in D:
        # A squeeze raises the lower rim. Only a blink asks for contact.
        effort = lerp(partial, D["squint_open"][sl], sq)
    else:
        effort = lerp(partial, contact, _ease_f((sq - 0.70) / 0.30))
    return z + sq * ((1.0 - close) * (effort - D["squint"][sl]) + close * (contact - D["squeeze"][sl]))


_CONTACT_AXIS = (0.40, 0.48, 0.55, 0.61, 0.665, 0.71, 0.76, 0.815, 0.875, 0.935, 1.0)
_CONTACT_GRID = tuple(0.4 + j * 0.01 for j in range(61))


def _blink_contact_combine(D: dict, sl: slice, z: np.ndarray, blink: float, squint: float, brow: float, wide: float, gx: float, gy: float, q: dict) -> np.ndarray:
    if blink <= _CONTACT_AXIS[0] or blink >= 1.0:
        return z
    weight = (1.0 - _ease_f(squint / 0.65)) * (1.0 - _ease_f(abs(brow) / 0.72)) * (1.0 - _ease_f(wide / 0.62))
    weight *= 1.0 - _ease_f((abs(gy) - 5.0) / 12.0)
    weight *= 1.0 - _ease_f((abs(gx) - 10.0) / 20.0)
    weight *= 1.0 - _ease_f(0.83 * max(q["snarl"], q["grit"], q["nose"], max(0.0, q["smile"])))
    if weight <= 0.0:
        return z
    table = D["blink_contact"]
    knots_x = _CONTACT_GRID if len(table) == len(_CONTACT_GRID) else _CONTACT_AXIS
    if table.shape != (len(knots_x), 200):
        raise ValueError("Expected 61x200 blink_contact")
    j = int(np.searchsorted(knots_x, blink, side="right") - 1)
    width = knots_x[j + 1] - knots_x[j]
    t = (blink - knots_x[j]) / width
    knots = table[:, sl]

    def slope(k):
        if k == 0 or k + 1 == len(knots_x):
            return 0.0
        return 0.88 * width * (knots[k + 1] - knots[k - 1]) / (knots_x[k + 1] - knots_x[k - 1])

    offset = knots[j] + _ease_f(t) * (knots[j + 1] - knots[j])
    offset = offset + t * (1.0 - t) * ((1.0 - t) * slope(j) - t * slope(j + 1))
    return z + weight * offset


def _lateral_pair(u: float, rate: float):
    x = u * (1.0 + rate * (1.0 - u * u))
    a = abs(x)
    fade = a * a * (2.0 - a)
    return 0.5 * (fade + x), 0.5 * (fade - x)


def _lateral_steer(e: np.ndarray, axes: np.ndarray, jaw_x: float, mouth_x: float) -> np.ndarray:
    if jaw_x == 0.0 and mouth_x == 0.0:
        return e
    u, v = _lateral_pair(jaw_x, 0.025)
    x, y = _lateral_pair(mouth_x, 0.20)
    d = u * axes[0] + v * axes[1] + x * axes[2] + y * axes[3]
    if len(axes) > 4 and jaw_x and mouth_x:
        d += u * (x * axes[4] + y * axes[5]) + v * (x * axes[6] + y * axes[7])
    out = e.copy()
    out[200:382] += d
    return out


def _lateral_shift(e: np.ndarray, table: np.ndarray, jaw_x: float, mouth_x: float, pucker: float) -> np.ndarray:
    if jaw_x == 0.0 and mouth_x == 0.0:
        return e
    y = _lateral_steer(e, table[:8], jaw_x, mouth_x)
    if pucker <= 0.0:
        return y
    z = _lateral_steer(e, table[8:], jaw_x, mouth_x)
    t = pucker * pucker * (3.0 - 2.0 * pucker)
    out = e.copy()
    out[200:382] = y[200:382] + t * (z[200:382] - y[200:382])
    return out


def _fold_lift_adjusted(e: np.ndarray, left: float, right: float, donor: np.ndarray) -> np.ndarray:
    if e.shape != (583,) or donor.shape != (200,):
        raise ValueError("expected 583, 200")
    a = max(0.0, min(float(left), 1.0))
    b = max(0.0, min(float(right), 1.0))
    bilateral = 2.0 * a * b / max(1.0e-8, a + b)
    act = _ease_f((bilateral - 0.48) / 0.52)
    output = e.copy()
    if act > 0.0:
        output[383:] = (1.0 - act) * output[383:] + act * donor
    return output


def canthus_native(q: dict) -> np.ndarray:
    def unit(k):
        return min(1.0, max(0.0, float(q.get(k, 0.0))))

    j = max(unit("jaw"), 0.51 * unit("tongue"))
    s = unit("smile") * (1.0 - unit("pucker")) * (1.0 - unit("snarl")) * (1.0 - unit("grit"))
    sq = q.get("squint", 0.0)
    return np.asarray([s, j, q.get("squint_l", sq), q.get("squint_r", sq)], np.float32).clip(0.0, 1.0)


def quiet_brow_command(q: dict) -> np.ndarray:
    blink = []
    share = []
    for side in ("_l", "_r"):
        b = q["blink" + side]
        h = abs(q["brow" + side])
        sq = q["squint" + side]
        blink.append(b)
        z = (1.0 - sq) ** 2 * (1.0 - h) ** 2 * (1.0 - 0.82 * q["snarl"]) * (1.0 - 0.28 * max(q["smile"], 0.0))
        share.append((1.0 - (1.0 - b) ** 5) * z)
    return np.asarray(blink + share, "f")


def lip_pressure_command(q: dict) -> np.ndarray:
    def unit(k):
        return min(1.0, max(0.0, float(q.get(k, 0.0))))

    p = unit("pucker")
    j = max(unit("jaw"), 0.51 * unit("tongue"))
    active = _ease_f((p - 0.37) / 0.63) * _ease_f((j - 0.06) / 0.54)
    active *= (1.0 - unit("snarl")) * (1.0 - unit("grit"))
    return np.asarray([active], dtype="f")


class VolumetricController:
    """Actor-calibrated semantic + OpenXR-68 driver emitting up to 596-D pose + 2-D gaze."""

    def __init__(self, actions_path: str | Path, muscles: bool = False):
        self.muscles = muscles
        self.path = Path(actions_path)
        with np.load(self.path, allow_pickle=False) as obj:
            self.d = dict(obj)
        self.xr = self.d["xr"]
        self.names = self.d["names"].tolist()
        self.zero = np.zeros(383, "f")
        if self.xr.shape != (68, 383):
            raise ValueError("Expected 68-channel mapping")
        if "signed_release" in self.d:
            flag = self.d["signed_release"]
            if flag.shape != () or flag.dtype.kind != "b":
                raise ValueError("Expected a boolean signed_release switch")
            if flag and not (self.d.get("signed_effort") and self.d.get("jaw_from_rest") and "jaw_surface" in self.d):
                raise ValueError("Signed release requires an actor-calibrated jaw and smile")
        if "grin_bridge" in self.d:
            knots = np.asarray(self.d.get("jaw_knots"))
            bridge = self.d["grin_bridge"]
            if (knots.ndim != 1 or knots.dtype.kind != "f" or len(knots) < 2 or
                    knots[0] != 0 or knots[-1] != 1 or not (np.diff(knots) > 0).all() or
                    "jaw_companion" not in self.d or bridge.shape != (len(knots), 182) or
                    bridge.dtype.kind != "f" or not np.isfinite(bridge).all() or np.any(bridge[[0, -1]])):
                raise ValueError("Expected a finite grin_bridge with fixed endpoints on the jaw axis")
        for key in ("squint_open", "smile_pressure"):
            if key in self.d:
                v = self.d[key]
                if v.shape != (200,) or v.dtype.kind != "f" or not np.isfinite(v).all():
                    raise ValueError(f"Expected 200 finite coefficients for {key}")
        validate_corners(self.d)
        self.both = self.xr[:-1] + self.xr[1:]

    def __call__(self, values=None, **motions):
        return self._solve(values, motions)[:2]

    def _solve(self, values, motions, other_gaze=None, *, isolate=False):
        """Solve the body once. A blinking oral driver needs a second, open lid margin only."""
        q = {k: 0.0 for k in CHANNELS}
        vals = {} if values is None else dict(values)
        vals.update(motions)
        for k in vals:
            if k not in NAMES:
                raise KeyError(k)
            if not np.isfinite(vals[k]):
                raise ValueError(k)
        for name in PAIRS:
            if name in vals:
                for s in ("_l", "_r"):
                    q[name + s] = float(vals[name])
        for name in CHANNELS:
            if name in vals:
                q[name] = float(vals[name])
        for k in CHANNELS:
            if k in ("gaze_x", "gaze_y"):
                q[k] = float(np.clip(q[k], -43 if k == "gaze_x" else -32, 43 if k == "gaze_x" else 26))
            elif k in ("smile", "mouth_x", "jaw_x", "brow_l", "brow_r"):
                q[k] = max(-1.0, min(q[k], 1.0))
            else:
                q[k] = max(0.0, min(q[k], 1.0))
        D = self.d
        O = self.xr
        pos = lambda t: max(t, 0.0)
        j = max(q["jaw"], 0.51 * q["tongue"])
        depression, companion = corner_command(D, self.both[30], q, j)
        release = bool(D.get("signed_release", False))
        if bool(D.get("signed_effort", False)):
            q["smile"] = _signed_smile(j, q["smile"], release=release)
        s = q["smile"]
        p = q["pucker"]
        a = curve(j, [0.0, 0.42, 1.0], [self.zero, D["jaw_mid"], D["jaw_full"]])
        b = curve(j, D.get("smile_axis", [0.0, 0.56, 0.79, 1.0]), [D["closed"], D["teeth"], D["grin"], D["laugh"]])
        e = lerp(a, b, pos(s))
        e = e + pos(-s) * depression * (1.0 - j if release else 1.0 - 0.45 * j)
        if "jaw_surface" in D:
            e = _coupling_apply(D, e, j, s)
        if "jaw_companion" in D:
            e = _hinge_apply(e, D["jaw_companion"], j, s, p, q["tongue"])
        if "grin_bridge" in D and s > 0.0 and 0.0 < j < 1.0:
            # The bridge already carries jaw dependence. Keep the same
            # smile, pucker and tongue gates as the free hinge.
            e = _hinge_apply(e, _hermite(j, D["jaw_knots"], D["grin_bridge"]), 1.0, s, p, q["tongue"])
        if "purse_lower" in D:
            e = _purse_apply(D, e, j, s, p)
        else:
            e = lerp(e, lerp(D["kiss"], D["oh"], j**1.25), p)
        e = lerp(e, D["clench"], q["grit"])
        e = lerp(e, D["curl"], q["snarl"])
        gaze = q["gaze_x"], q["gaze_y"]
        probe = np.empty_like(e[:200]) if isolate and (q["blink_l"] or q["blink_r"]) else None
        for i, side in enumerate(("_l", "_r")):
            if not i or other_gaze is not None:
                gx, gy = gaze if not i else other_gaze
                # The original separate right-eye OpenXR solve receives jaw but no tongue.
                aperture = j if not i else q["jaw"]
                if "gaze_follow" in D:
                    follow = _gaze_follow_apply(D["gaze_follow"], gx, gy)
                else:
                    follow = ((pos(gx) / 37) * D["right"] + (pos(-gx) / 42) * D["left"]
                              + (pos(gy) / 25) * D["low"] + (pos(-gy) / 30) * D["high"])
                smile = D["smile_eye"][:200] * pos(s) * (1.0 - 0.33 * aperture)
                if "smile_pressure" in D and s > 0.0:
                    strength = _ease_f(s) * (0.64 + 0.36 * aperture)
                    smile = lerp(smile, D["smile_pressure"] * s, strength)
            sl = slice(100 * i, 100 * i + 100)
            bl = q["blink" + side]
            sq = q["squint" + side]
            w = q["wide" + side]
            h = q["brow" + side]
            z = smile[sl] * (1.0 - p) + follow[sl]
            z = lerp(z, D["wrath"][sl], q["snarl"])
            z = lerp(z, D["squint"][sl], sq)
            z = z + D["wide"][sl] * w * (1.0 - sq)
            end = lerp(D["blink"][sl], D["squeeze"][sl], sq)
            before = z
            if "up_closed" in D:
                open_brow = lerp(D["up"][sl], D["up_squint"][sl], sq)
                if "squint_contact" in D:
                    open_brow = open_brow + sq * _ease_f((sq - 0.70) / 0.30) * (D["up_squeeze"][sl] - D["up_squint"][sl])
                closed_brow = lerp(D["up_closed"][sl], D["up_squeeze"][sl], sq)

            def margin(amount):
                close = curve(amount, [0.0, 0.50, 0.78, 1.0], D["blink_axis"]) if "blink_axis" in D else 1.0 - (1.0 - amount) ** 1.55
                posn = lerp(before, end, close)
                if "blink_arc" in D:
                    posn = posn + (1.0 - sq) * (1.0 - abs(h)) * curve(amount, (0.0, 0.54, 0.78, 1.0), D["blink_arc"][:, sl])
                if "blink_follow" in D:
                    posn = _blink_follow_combine(D, sl, posn, gx, gy, amount, sq, h)
                if "squint_contact" in D:
                    posn = _squint_combine(D, sl, posn, sq, close)
                if "blink_contact" in D:
                    posn = _blink_contact_combine(D, sl, posn, amount, sq, h, w, gx, gy, q)
                lift = lerp(open_brow, closed_brow, close) if "up_closed" in D else D["up"][sl]
                return posn + pos(h) * lift + pos(-h) * D["down"][sl]

            e[sl] = margin(bl)
            if probe is not None:
                probe[sl] = margin(0.0) if bl else e[sl]

        def additions(pose):
            count = len(pose)
            both, xr = self.both[:, :count], O[:, :count]
            pose = pose + q["nose"] * both[55] + q["puff"] * both[2] + q["suck"] * both[6]
            tongue = q["tongue"] * xr[63]
            if other_gaze is not None:
                tongue[100:200] = 0.0
            pose = pose + q["lips"] * xr[50] + tongue + q["press"] * both[38] + q["funnel"] * (both[34] + both[36])
            if "lateral_axes" in D:
                # Calibrated lateral steering acts only on 200:382.
                if count > 200:
                    pose = _lateral_shift(self.bound(pose), D["lateral_axes"], q["jaw_x"], q["mouth_x"], q["pucker"])
            else:
                pose = pose + pos(q["mouth_x"]) * xr[53] + pos(-q["mouth_x"]) * xr[54] + pos(q["jaw_x"]) * xr[25] + pos(-q["jaw_x"]) * xr[26]
            return add_companion(self.bound(pose), companion)

        shape = additions(e)
        if probe is not None:
            probe = additions(probe)
        if self.muscles:
            effort = np.zeros(200, "f")
            for i, side in enumerate(("_l", "_r")):
                sl = slice(100 * i, 100 * i + 100)
                h = q["brow" + side]
                effort[sl] = D["up"][sl] * pos(h) + D["down"][sl] * pos(-h)
            shape = np.concatenate([shape, np.clip(effort, -3.5, 3.5)])
            if "lift_peak" in D:
                shape = _fold_lift_adjusted(shape, q["brow_l"], q["brow_r"], D["lift_peak"])
            if "pressure_codes" in D:
                shape = np.concatenate([shape, np.asarray([q["brow_l"], q["brow_r"]], "f")])
                if "fiber_metric" in D:
                    shape = np.concatenate([shape, shape[-2:]])
                if "canthus_poses" in D:
                    shape = np.concatenate([shape, canthus_native(q)])
                    if "quiet_brow" in D:
                        shape = np.concatenate([shape, quiet_brow_command(q)])
                        if "lip_pressure" in D:
                            shape = np.concatenate([shape, lip_pressure_command(q)])
        return shape, np.asarray(gaze if other_gaze is None else (gaze, other_gaze), dtype="f"), probe

    def bound(self, e: np.ndarray) -> np.ndarray:
        if not np.isfinite(e).all():
            raise ValueError("non-finite pose")
        out = np.clip(e, -3.5, 3.5).astype("f")
        out[350:382] = np.clip(e[350:382], -14.0, 14.0)
        return out

    def openxr(self, weights, gaze=None):
        return self._openxr(weights, gaze)[:2]

    def _openxr(self, weights, gaze=None, *, isolate=False):
        if isinstance(weights, dict):
            v = np.zeros(68, "f")
            for key, t in weights.items():
                v[self.names.index(key)] = t
        else:
            v = np.asarray(weights, dtype="f")
        if v.shape != (68,) or not np.isfinite(v).all():
            raise ValueError("Expected 68 finite weights")
        w = np.clip(v, 0.0, 1.0)

        def consume(i):
            a = float(w[i])
            w[i] = 0
            return a

        def common(i):
            a = float(w[i : i + 2].min())
            w[i : i + 2] -= a
            return a

        left, right = consume(12), consume(13)
        gl = (37 * consume(16) - 42 * consume(18), 25 * consume(14) - 30 * consume(20))
        gr = (37 * consume(17) - 42 * consume(19), 25 * consume(15) - 30 * consume(21))
        if gaze is not None:
            gl = gr = gaze
        g = gl
        jaw = consume(24)
        smile = common(32)
        pucker = common(40)
        sq = (consume(28), consume(29))
        actor = {}
        if "up_closed" in self.d:
            for i, side in enumerate(("_l", "_r")):
                actor["wide" + side] = consume(59 + i)
                b = min(w[22 + i], w[57 + i])
                actor["brow" + side] = float(b)
                w[22 + i] -= b
                w[57 + i] -= b
        actor.update(jaw=jaw, smile=smile, pucker=pucker, blink_l=left, blink_r=right,
                     squint_l=sq[0], squint_r=sq[1], gaze_x=g[0], gaze_y=g[1], tongue=consume(63))
        separate = None if np.allclose(gl, gr, atol=1.0e-6) else gr
        e, g, probe = self._solve(actor, {}, separate, isolate=isolate)
        residual = w @ self.xr
        pose = self.bound(e[:383] + residual)
        if self.muscles:
            brow = w[[0, 1, 22, 23, 57, 58]] @ self.xr[[0, 1, 22, 23, 57, 58], :200]
            pose = np.concatenate([pose, np.clip(e[383:583] + brow, -3.5, 3.5)])
            if "pressure_codes" in self.d:
                command = e[583:585] + np.maximum(w[22:24], w[57:59]) - w[:2]
                pose = np.concatenate([pose, np.clip(command, -1.0, 1.0)])
                if "fiber_metric" in self.d:
                    pose = np.concatenate([pose, np.clip(e[583:585] - w[:2], -1.0, 1.0)])
                if "canthus_poses" in self.d:
                    pose = np.concatenate([pose, e[587:591]])
                if "quiet_brow" in self.d:
                    share = e[593:595] * (1.0 - np.maximum(w[22:24], np.maximum(w[57:59], w[:2]))) ** 2
                    pose = np.concatenate([pose, e[591:593], share])
                    if "lip_pressure" in self.d:
                        pose = np.concatenate([pose, e[595:596]])
        if probe is not None:
            probe = np.clip(probe + residual[:200], -3.5, 3.5)
        return pose, g, probe
